// src/kernels/hip_stubs/head_topk_hip.cu - HIP (gfx1201) native BF16 WMMA fused linear top-k over i8p head bit planes.
//
// Matches include/basalt/kernels/head_topk.hpp: scores row-scaled int8 head rows (held as i8p bit planes, widened
// exactly to BF16) against BF16 activations, keeping each column's top 16 (score, id) pairs (lower id wins ties).
#include "basalt/kernels/head_topk.hpp"
#include "basalt/kernels/i8p.cuh"
#include "basalt/log.hpp"

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace basalt::kernels::head_topk {
namespace {

constexpr int kRowsPerBlock = 64;     // 4 waves x 16 rows/wave
constexpr int kColTile = 16;          // matches gfx12 16x16x16 WMMA natively
constexpr int kTileK = 128;           // matches i8p::kTile (128 bytes/row)
constexpr int kMergeFanIn = 32;
constexpr int kMaxChunk = 128;
constexpr int kThreads = 128;         // 4 wave32s

using s8 = short __attribute__((ext_vector_type(8)));
using f8 = float __attribute__((ext_vector_type(8)));

struct Map {
    int first, block, per;
    __device__ __forceinline__ int row(int c) const {
        const int g = first + c;
        return (g / per) * block + (block - per) + g % per;
    }
};

__device__ __forceinline__ int head_row(const int32_t* __restrict__ ids, int pos) {
    return ids != nullptr ? ids[pos] : pos;
}

__device__ __forceinline__ uint32_t ordered_score_bits(float v) {
    if (v == 0.0f) v = 0.0f;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) != 0 ? ~b : (b ^ 0x80000000u);
}

__device__ __forceinline__ uint64_t order_key(float v, int32_t id) {
    return ((uint64_t) ordered_score_bits(v) << 32) | (uint32_t) (0xffffffffu - (uint32_t) id);
}

__device__ __forceinline__ float score_of(uint64_t key) {
    const uint32_t o = (uint32_t) (key >> 32);
    return __uint_as_float((o & 0x80000000u) != 0 ? (o ^ 0x80000000u) : ~o);
}

__device__ __forceinline__ int32_t id_of(uint64_t key) {
    return key == 0 ? -1 : (int32_t) (0xffffffffu - (uint32_t) key);
}

__device__ __forceinline__ short i8_to_bf16_bits(int8_t q) {
    const __hip_bfloat16 bf = __float2bfloat16((float) q);
    return *reinterpret_cast<const short*>(&bf);
}

__device__ __forceinline__ s8 unpack_i8x8_to_bf16x8(int v0, int v1) {
    s8 out;
    out[0] = i8_to_bf16_bits((int8_t) (v0 & 0xff));
    out[1] = i8_to_bf16_bits((int8_t) ((v0 >> 8) & 0xff));
    out[2] = i8_to_bf16_bits((int8_t) ((v0 >> 16) & 0xff));
    out[3] = i8_to_bf16_bits((int8_t) ((v0 >> 24) & 0xff));
    out[4] = i8_to_bf16_bits((int8_t) (v1 & 0xff));
    out[5] = i8_to_bf16_bits((int8_t) ((v1 >> 8) & 0xff));
    out[6] = i8_to_bf16_bits((int8_t) ((v1 >> 16) & 0xff));
    out[7] = i8_to_bf16_bits((int8_t) ((v1 >> 24) & 0xff));
    return out;
}

__device__ __forceinline__ f8 wmma_bf16_16x16x16(s8 a, s8 b, f8 c) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#else
    (void) a; (void) b;
    return c;
#endif
}

// Warp-level selection of top-16 uint64_t keys (descending) from 2 keys per lane (64 keys total).
__device__ __forceinline__ void warp_top16_64(uint64_t k0, uint64_t k1, uint64_t* out16) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int r = 0; r < kTop; ++r) {
        uint64_t best = k0 >= k1 ? k0 : k1;
        int best_lane = lane;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const uint64_t ok = __shfl_xor(best, o, 32);
            const int ol = __shfl_xor(best_lane, o, 32);
            if (ok > best || (ok == best && ol < best_lane)) {
                best = ok;
                best_lane = ol;
            }
        }
        if (lane == 0) out16[r] = best;
        if (lane == best_lane) {
            if (k0 >= k1) k0 = 0;
            else k1 = 0;
        }
    }
}

__global__ __launch_bounds__(kThreads) void topk_wmma_kernel(const uint16_t* __restrict__ hidden, Map map,
                                                             const uint8_t* __restrict__ planes,
                                                             const float* __restrict__ row_scales,
                                                             const int32_t* __restrict__ row_ids, int valid_rows,
                                                             uint64_t* __restrict__ partial_keys, int producer_groups,
                                                             int columns) {
    __shared__ __attribute__((aligned(16))) uint16_t x_smem[kColTile][kTileK];
    __shared__ float scores[kColTile][kRowsPerBlock];

    const int producer = (int) blockIdx.x;
    const int col_begin = (int) blockIdx.y * kColTile;
    const int live_cols = min(kColTile, columns - col_begin);
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_in_tile = lane & 15;       // A row index / B col index / D col index
    const int k_half = lane >> 4;          // 0: k[0..7], 1: k[8..15]; D rows 8*k_half .. +7
    const int row_begin = producer * kRowsPerBlock;

    const int my_pos = row_begin + warp * 16 + r_in_tile;
    const int my_head = my_pos < valid_rows ? head_row(row_ids, my_pos) : -1;
    const uint8_t* my_row_ptr = planes + (int64_t) (my_head >= 0 ? my_head : 0) * kHidden;

    f8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int k0 = 0; k0 < kHidden; k0 += kTileK) {
        // Cooperatively stage 16 x 128 BF16 activations (256 x 16-byte loads, 2 per thread).
#pragma unroll
        for (int item = tid; item < kColTile * (kTileK / 8); item += kThreads) {
            const int c = item / (kTileK / 8);
            const int k8 = item - c * (kTileK / 8);
            uint4 v = {0, 0, 0, 0};
            if (c < live_cols) {
                v = *reinterpret_cast<const uint4*>(hidden + (int64_t) map.row(col_begin + c) * kHidden + k0 + k8 * 8);
            }
            *reinterpret_cast<uint4*>(&x_smem[c][k8 * 8]) = v;
        }
        __syncthreads();

        const uint8_t* tile_ptr = my_row_ptr + k0;
        // 4 blocks of 32 values per 128-byte i8p tile; 2 WMMA k-steps of 16 per block.
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t top_w = *reinterpret_cast<const uint32_t*>(tile_ptr + 64 + 8 * j + 4 * 0);
            const uint32_t top_w1 = *reinterpret_cast<const uint32_t*>(tile_ptr + 64 + 8 * j + 4 * 1);
            const uint32_t low_w = *reinterpret_cast<const uint32_t*>(tile_ptr + 96 + 8 * j + 4 * 0);
            const uint32_t low_w1 = *reinterpret_cast<const uint32_t*>(tile_ptr + 96 + 8 * j + 4 * 1);

#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int p = 2 * h + k_half;
                const uint32_t nib_w = *reinterpret_cast<const uint32_t*>(tile_ptr + 16 * j + 4 * p);
                const uint32_t tw = h == 0 ? top_w : top_w1;
                const uint32_t lw = h == 0 ? low_w : low_w1;
                int v0, v1;
                q80p::codes(nib_w, tw, lw, p, v0, v1);
                const s8 a = unpack_i8x8_to_bf16x8(v0, v1);
                const uint4 bx = *reinterpret_cast<const uint4*>(&x_smem[r_in_tile][j * 32 + h * 16 + k_half * 8]);
                const s8 b = __builtin_bit_cast(s8, bx);
                acc = wmma_bf16_16x16x16(a, b, acc);
            }
        }
        __syncthreads();
    }

    // Write warp's 16 cols x 16 rows (scaled) to LDS. Lane l holds col r_in_tile, rows 8*k_half + i.
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int lr = warp * 16 + k_half * 8 + i;
        const int pos = row_begin + lr;
        const int h_id = pos < valid_rows ? head_row(row_ids, pos) : -1;
        const float sc = h_id >= 0 ? row_scales[h_id] : 0.0f;
        scores[r_in_tile][lr] = acc[i] * sc;
    }
    __syncthreads();

    // Each wave reduces its assigned live columns to top-16 keys.
    for (int c = warp; c < live_cols; c += 4) {
        const int lr0 = lane * 2;
        const int lr1 = lr0 + 1;
        const int h0 = row_begin + lr0 < valid_rows ? head_row(row_ids, row_begin + lr0) : -1;
        const int h1 = row_begin + lr1 < valid_rows ? head_row(row_ids, row_begin + lr1) : -1;
        const uint64_t k0 = h0 >= 0 ? order_key(scores[c][lr0], h0) : 0;
        const uint64_t k1 = h1 >= 0 ? order_key(scores[c][lr1], h1) : 0;
        uint64_t* dst = partial_keys + ((int64_t) (col_begin + c) * producer_groups + producer) * kTop;
        warp_top16_64(k0, k1, dst);
    }
}

// Block top-16 reduction over `n_keys` uint64_t keys (up to 512 = 32 fan-in * 16).
__device__ __forceinline__ void block_top16(uint64_t* smem_keys, int n_keys, uint64_t* out16) {
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int kWarps = 8;
    __shared__ uint64_t wbest[kWarps];
    __shared__ int widx[kWarps];

#pragma unroll
    for (int r = 0; r < kTop; ++r) {
        uint64_t best = 0;
        int best_i = -1;
        for (int i = tid; i < n_keys; i += blockDim.x) {
            const uint64_t k = smem_keys[i];
            if (k > best || (k == best && k != 0 && (best_i < 0 || i < best_i))) {
                best = k;
                best_i = i;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const uint64_t ok = __shfl_xor(best, o, 32);
            const int oi = __shfl_xor(best_i, o, 32);
            if (ok > best || (ok == best && oi >= 0 && (best_i < 0 || oi < best_i))) {
                best = ok;
                best_i = oi;
            }
        }
        if (lane == 0) {
            wbest[warp] = best;
            widx[warp] = best_i;
        }
        __syncthreads();
        if (tid == 0) {
            uint64_t gb = 0;
            int gi = -1;
            for (int w = 0; w < kWarps; ++w) {
                const uint64_t k = wbest[w];
                const int idx = widx[w];
                if (k > gb || (k == gb && idx >= 0 && (gi < 0 || idx < gi))) {
                    gb = k;
                    gi = idx;
                }
            }
            out16[r] = gb;
            if (gi >= 0) smem_keys[gi] = 0;
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256) void reduce_kernel(const uint64_t* __restrict__ input_keys,
                                                     uint64_t* __restrict__ output_keys, int input_groups,
                                                     int output_groups) {
    __shared__ uint64_t buf[kMergeFanIn * kTop];
    const int out_g = (int) blockIdx.x;
    const int col = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int n_keys = kMergeFanIn * kTop;
    for (int i = tid; i < n_keys; i += blockDim.x) {
        const int local_p = i / kTop;
        const int rank = i - local_p * kTop;
        const int in_g = out_g * kMergeFanIn + local_p;
        buf[i] = in_g < input_groups ? input_keys[((int64_t) col * input_groups + in_g) * kTop + rank] : 0;
    }
    __syncthreads();
    uint64_t* dst = output_keys + ((int64_t) col * output_groups + out_g) * kTop;
    block_top16(buf, n_keys, dst);
}

__global__ __launch_bounds__(256) void final_merge_kernel(const uint64_t* __restrict__ input_keys, int input_groups,
                                                          Map map, float* __restrict__ out, int stride) {
    __shared__ uint64_t buf[kMergeFanIn * kTop];
    __shared__ uint64_t top16[kTop];
    const int col = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int n_keys = input_groups * kTop;
    for (int i = tid; i < n_keys; i += blockDim.x) {
        buf[i] = input_keys[(int64_t) col * input_groups * kTop + i];
    }
    __syncthreads();
    block_top16(buf, n_keys, top16);
    float* o = out + (int64_t) map.row(col) * stride;
    if (tid == 0) o[0] = o[1] = 0.0f;
    if (tid < kTop) {
        const uint64_t k = top16[tid];
        o[2 + 2 * tid] = __int_as_float(id_of(k));
        o[3 + 2 * tid] = score_of(k);
    }
}

struct Groups {
    int producer, merge, secondary;
};

Groups groups_for(int64_t rows) {
    Groups g;
    g.producer = (int) ((rows + kRowsPerBlock - 1) / kRowsPerBlock);
    g.merge = (g.producer + kMergeFanIn - 1) / kMergeFanIn;
    g.secondary = g.merge > kMergeFanIn ? (g.merge + kMergeFanIn - 1) / kMergeFanIn : 0;
    return g;
}

void check(const char* what) {
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        basalt::log::error("basalt", "%s: %s", what, hipGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace

size_t scratch_bytes(int64_t rows, int max_columns) {
    const Groups g = groups_for(rows);
    const int c = max_columns < kMaxChunk ? max_columns : kMaxChunk;
    return ((size_t) g.producer + g.merge + g.secondary) * c * kTop * sizeof(uint64_t);
}

void run(const uint16_t* x, int columns, int block, int per, const uint8_t* planes, const float* row_scales,
         const int32_t* row_ids, int64_t rows, float* out, int stride, void* scratch, void* stream) {
    if (!x || !planes || !row_scales || !out || !scratch || columns <= 0 || rows <= 0) {
        basalt::log::error("basalt", "head_topk::run: invalid arguments");
        std::exit(1);
    }
    const hipStream_t s = static_cast<hipStream_t>(stream);
    const Groups g = groups_for(rows);
    for (int first = 0; first < columns; first += kMaxChunk) {
        const int n = columns - first < kMaxChunk ? columns - first : kMaxChunk;
        uint64_t* partial = static_cast<uint64_t*>(scratch);
        uint64_t* merged = partial + (size_t) g.producer * n * kTop;
        uint64_t* secondary = merged + (size_t) g.merge * n * kTop;
        const Map map{first, block, per};
        const dim3 grid((unsigned) g.producer, (unsigned) ((n + kColTile - 1) / kColTile));
        topk_wmma_kernel<<<grid, kThreads, 0, s>>>(x, map, planes, row_scales, row_ids, (int) rows, partial,
                                                   g.producer, n);
        check("head_topk::run (wmma)");
        const uint64_t* final_in = partial;
        int final_groups = g.producer;
        if (g.producer > kMergeFanIn) {
            reduce_kernel<<<dim3((unsigned) g.merge, (unsigned) n), 256, 0, s>>>(partial, merged, g.producer, g.merge);
            check("head_topk::run (reduce1)");
            final_in = merged;
            final_groups = g.merge;
            if (g.secondary != 0) {
                reduce_kernel<<<dim3((unsigned) g.secondary, (unsigned) n), 256, 0, s>>>(merged, secondary, g.merge, g.secondary);
                check("head_topk::run (reduce2)");
                final_in = secondary;
                final_groups = g.secondary;
            }
        }
        final_merge_kernel<<<dim3((unsigned) n), 256, 0, s>>>(final_in, final_groups, map, out, stride);
        check("head_topk::run (final)");
    }
}

}  // namespace basalt::kernels::head_topk
