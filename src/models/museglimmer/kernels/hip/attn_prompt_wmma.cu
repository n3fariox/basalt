// src/models/museglimmer/kernels/hip/attn_prompt_wmma.cu - a prompt chunk's attention (kernels.hpp attn_prompt) on RDNA4's
// WMMA (gfx12): attn_prompt.cu's arithmetic (fp16 queries, keys, values and probabilities, fp32 sums, a base-2 online
// softmax over a fixed grid of key tiles) with the products turned so that no fragment needs a shuffle.
//
// gfx12: lane l holds row l % 16 of A and column l % 16 of B at inner index (l / 16) * 8 .. + 7, and of the result column
// l % 16 at rows (l / 16) * 8 .. + 7. Scores are K . Q^T: a lane gets its query row's scores for 8 keys, which are its
// piece of the probabilities as the B of V^T . P^T; that gives it 8 output dims of the same query row. A row's softmax
// takes two lanes.
//
// A block takes the query heads of one key/value head over a run of positions, 16 (position, head) rows a wave; its waves
// share each tile of keys (rows of dims) and values (transposed: a dim's keys side by side) in shared memory, read and
// converted to fp16 a tile ahead.
#include "basalt/models/museglimmer/kernels.hpp"
#include "models/museglimmer/kernels/kv_fp4.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

typedef _Float16 hf8 __attribute__((ext_vector_type(8)));
typedef float ff8 __attribute__((ext_vector_type(8)));

constexpr int HD = kHeadDim, KS = HD / 16;
constexpr int kKeys = 32, NK = kKeys / 16;   // keys a tile
constexpr int kWaves = 8, kBlock = 32 * kWaves;
constexpr int kPieces = kKeys * (HD / 8) / kBlock;   // 8-value pieces of a tile's keys (and of its values) a thread reads
constexpr float kLog2e = 1.4426950408889634f;

__device__ __forceinline__ ff8 mma(uint4 a, const uint4& b, ff8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(hf8, a), __builtin_bit_cast(hf8, b), c);
}
__device__ __forceinline__ uint4 to_h8(const float (&v)[8]) {
    hf8 h;
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = (_Float16) v[i];
    return __builtin_bit_cast(uint4, h);
}

// Values c * 8 .. + 7 of head h of a cell (its first byte at `cell`) as fp16, the values attn_prompt.cu's converters give.
template <KvType KF>
__device__ __forceinline__ uint4 kv_piece(const uint8_t* cell, int n_kv, int h, int c) {
    if constexpr (KF == KvType::F16) {
        return *reinterpret_cast<const uint4*>(cell + (h * HD + 8 * c) * 2);
    } else if constexpr (KF == KvType::N4) {
        return kv4_decode8(*reinterpret_cast<const uint32_t*>(cell + h * (HD / 2) + 4 * c),
                           cell[n_kv * (HD / 2) + h * (HD / kKvGroup4) + (c >> 1)]);
    } else {
        const uint2 w = *reinterpret_cast<const uint2*>(cell + h * HD + 8 * c);
        hf8 o;
        if constexpr (KF == KvType::F8) {
#pragma unroll
            for (int i = 0; i < 8; ++i)
                o[i] = __builtin_bit_cast(_Float16, (uint16_t) __nv_cvt_fp8_to_halfraw(
                                                        (__nv_fp8_storage_t) (((i < 4 ? w.x : w.y) >> (8 * (i & 3))) & 0xff), __NV_E4M3).x);
        } else {
            const float s = (float) reinterpret_cast<const _Float16*>(cell + n_kv * HD)[h * (HD / kKvGroup) + 8 * c / kKvGroup];
#pragma unroll
            for (int i = 0; i < 8; ++i) o[i] = (_Float16) ((float) (int8_t) ((i < 4 ? w.x : w.y) >> (8 * (i & 3))) * s);
        }
        return __builtin_bit_cast(uint4, o);
    }
}

template <KvType KF>
__global__ void __launch_bounds__(kBlock) attn_prompt_wmma_kernel(AttnPrompt a, int rows) {
    __shared__ __attribute__((aligned(16))) uint4 ks[kKeys][HD / 8];        // [key][dims / 8]
    __shared__ __attribute__((aligned(16))) _Float16 vs[NK][HD][16];        // [keys / 16][dim][key % 16]
    const LayerShape sh = a.sh;
    const int G = sh.n_head / sh.n_kv, W = sh.window;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, r = lane & 15, hk = lane >> 4;
    const int h = blockIdx.x, per = 16 * kWaves / G, first = blockIdx.y * per, last = min(first + per, rows) - 1;
    const int kmax = (int) a.pos0 + last, kmin = W > 0 ? max(0, (int) a.pos0 + first - W + 1) : 0;
    const int t0 = kmin / kKeys, t1 = kmax / kKeys;
    const int64_t cb = kv_cell_bytes(KF, sh.n_kv, HD), kcs = a.kv.cs ? a.kv.cs : cb, vcs = a.kv.vcs ? a.kv.vcs : cb;
    const int cap = (int) (a.kv.cap < (1ll << 30) ? a.kv.cap : (1ll << 30));
    // the next tile, a thread's pieces of its keys and values (keys outside the block's: zeros)
    uint4 kq[kPieces], vq[kPieces];
    const auto load = [&](int tile) {
#pragma unroll
        for (int i = 0; i < kPieces; ++i) {
            const int x = tid + i * kBlock, key = tile * kKeys + x / (HD / 8), c = x % (HD / 8);
            if (key < kmin || key > kmax) {
                kq[i] = vq[i] = uint4{0, 0, 0, 0};
                continue;
            }
            const int cell = key % cap;
            kq[i] = kv_piece<KF>(static_cast<const uint8_t*>(a.kv.k) + cell * kcs, sh.n_kv, h, c);
            vq[i] = kv_piece<KF>(static_cast<const uint8_t*>(a.kv.v) + cell * vcs, sh.n_kv, h, c);
        }
    };
    const auto store = [&] {
#pragma unroll
        for (int i = 0; i < kPieces; ++i) {
            const int x = tid + i * kBlock, key = x / (HD / 8), c = x % (HD / 8);
            ks[key][c] = kq[i];
            const hf8 v = __builtin_bit_cast(hf8, vq[i]);
#pragma unroll
            for (int j = 0; j < 8; ++j) vs[key >> 4][c * 8 + j][key & 15] = v[j];
        }
    };
    // this lane's row: a position's heads side by side
    const int rr = wave * 16 + r, row = first + rr / G, head = h * G + rr % G;
    const bool ok = row <= last;
    const int rs = ok ? row : last, pos = (int) a.pos0 + rs, lo = W > 0 ? pos - W + 1 : 0;
    const bool work = first + wave * 16 / G <= last;   // any row in this wave
    const float* q = a.q + ((size_t) rs * sh.n_head + head) * HD + hk * 8;
    uint4 qf[KS];
#pragma unroll
    for (int s = 0; s < KS; ++s) {
        const float4 q0 = *reinterpret_cast<const float4*>(q + s * 16), q1 = *reinterpret_cast<const float4*>(q + s * 16 + 4);
        qf[s] = to_h8({q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w});
    }
    ff8 o[KS];   // dims s * 16 + hk * 8 .. + 7
#pragma unroll
    for (int s = 0; s < KS; ++s) o[s] = ff8{0, 0, 0, 0, 0, 0, 0, 0};
    float m = -INFINITY, l = 0.f;
    load(t0);
    for (int tile = t0; tile <= t1; ++tile) {
        __syncthreads();
        store();
        __syncthreads();
        if (tile < t1) load(tile + 1);
        if (!work) continue;
        float v[NK][8], mx = -INFINITY;
#pragma unroll
        for (int kb = 0; kb < NK; ++kb) {
            ff8 s = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int d = 0; d < KS; ++d) s = mma(ks[kb * 16 + r][d * 2 + hk], qf[d], s);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int key = tile * kKeys + kb * 16 + hk * 8 + j;
                v[kb][j] = key < lo || key > pos ? -INFINITY : s[j] * kLog2e;
                mx = fmaxf(mx, v[kb][j]);
            }
        }
        mx = fmaxf(mx, __shfl_xor(mx, 16));
        const float mn = fmaxf(m, mx), corr = mn == -INFINITY ? 1.f : exp2f(m - mn);
        float sum = 0.f;
        uint4 p[NK];
#pragma unroll
        for (int kb = 0; kb < NK; ++kb) {
            float e[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                e[j] = v[kb][j] == -INFINITY ? 0.f : exp2f(v[kb][j] - mn);
                sum += e[j];
            }
            p[kb] = to_h8(e);
        }
        l = l * corr + sum;
        m = mn;
        if (__ballot(corr != 1.f))   // a row's maximum moved
#pragma unroll
            for (int d = 0; d < KS; ++d) o[d] *= corr;
#pragma unroll
        for (int kb = 0; kb < NK; ++kb)
#pragma unroll
            for (int d = 0; d < KS; ++d) o[d] = mma(*reinterpret_cast<const uint4*>(&vs[kb][d * 16 + r][hk * 8]), p[kb], o[d]);
    }
    if (!work) return;
    const float inv = 1.f / (l + __shfl_xor(l, 16));
    if (!ok) return;
    float* out = a.out + ((size_t) row * sh.n_head + head) * HD + hk * 8;
    const float* gt = a.gate + (size_t) row * a.ld_gate + (size_t) head * HD + hk * 8;
#pragma unroll
    for (int d = 0; d < KS; ++d)
#pragma unroll
        for (int j = 0; j < 8; ++j) out[d * 16 + j] = o[d][j] * inv * (1.0f / (1.0f + expf(-gt[d * 16 + j])));
}

}  // namespace

void attn_prompt(const AttnPrompt& a, int rows, void* stream) {
    if (rows <= 0) return;
    const int G = a.sh.n_kv > 0 ? a.sh.n_head / a.sh.n_kv : 0;
    if (a.sh.hd != HD || G < 1 || a.sh.n_head % a.sh.n_kv || G > kMaxGroup || 16 % G)
        throw std::invalid_argument("museglimmer attn_prompt: unsupported shape");
    const int per = 16 * kWaves / G;
    const dim3 grid((unsigned) a.sh.n_kv, (unsigned) ((rows + per - 1) / per));
    const cudaStream_t st = (cudaStream_t) stream;
    switch (a.kv_type) {
        case KvType::F16: attn_prompt_wmma_kernel<KvType::F16><<<grid, kBlock, 0, st>>>(a, rows); break;
        case KvType::F8: attn_prompt_wmma_kernel<KvType::F8><<<grid, kBlock, 0, st>>>(a, rows); break;
        case KvType::I8: attn_prompt_wmma_kernel<KvType::I8><<<grid, kBlock, 0, st>>>(a, rows); break;
        case KvType::N4: attn_prompt_wmma_kernel<KvType::N4><<<grid, kBlock, 0, st>>>(a, rows); break;
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer attn_prompt: ") + cudaGetErrorString(e));
}

}  // namespace basalt::models::museglimmer
