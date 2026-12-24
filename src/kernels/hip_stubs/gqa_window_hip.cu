// src/kernels/hip_stubs/gqa_window_hip.cu - a block drafter's attention (gqa_attn.hpp gqa_window_attn, gqa_window_attn_segs) on
// RDNA4's WMMA (gfx12): fp16 queries, keys, values and probabilities, fp32 sums, a base-2 online softmax over 32-key tiles.
//
// gfx12: lane l holds row l % 16 of A and column l % 16 of B at inner index (l / 16) * 8 .. + 7, and of the result column
// l % 16 at rows (l / 16) * 8 .. + 7. Scores are K . Q^T, so a lane gets its query row's scores for 8 keys: its piece of
// the probabilities as the B of V^T . P^T, which gives it 8 output dims of the same row. Nothing is shuffled.
//
// A block takes 128 (position, head) rows of one segment and one key/value head, 16 a wave; its waves share each tile of
// keys and (transposed) values in shared memory. One pass, no partial sums to merge (`scratch` is not read). The tiles
// lie at multiples of 32 positions and an empty tile changes nothing, so a row's bits do not depend on its place, its
// window's width or the other segments.
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/kv_cells.cuh"
#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace basalt::kernels {
namespace {

typedef _Float16 hf8 __attribute__((ext_vector_type(8)));
typedef float ff8 __attribute__((ext_vector_type(8)));

constexpr int kKeys = 32, NK = kKeys / 16;   // keys a tile
constexpr int kWaves = 8, kBlock = 32 * kWaves, kRows = 16 * kWaves;

struct WinSeg {
    const uint16_t *kc = nullptr, *vc = nullptr;
    KvInt8 q8 = {};
    const int32_t* pos_dev = nullptr;
    int64_t cap = 0;
    int pos0 = 0, T = 0, tail = 0;   // tail: the window's end past pos0
    int window = 0, min_pos = 0, row0 = 0, block0 = 0;
    bool causal = false, block = false;
};
template <int N>
struct WinSegs {
    int n = 0;
    WinSeg s[N];
};

__device__ __forceinline__ ff8 mma(uint4 a, const uint4& b, ff8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(hf8, a), __builtin_bit_cast(hf8, b), c);
}
__device__ __forceinline__ uint4 to_h8(const float (&v)[8]) {
    hf8 h;
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = (_Float16) v[i];
    return __builtin_bit_cast(uint4, h);
}

// Values c * 8 .. + 7 of head h of a cell as fp16 (int8: code x scale, rounded to fp16)
template <int HD, bool I8>
__device__ __forceinline__ uint4 kv_piece(const uint16_t* f16, const int8_t* codes, const uint16_t* scales, int64_t cs, int64_t cell,
                                          int n_kv, int h, int c) {
    if constexpr (I8) {
        const uint2 w = *reinterpret_cast<const uint2*>(kv_head(codes, cs, cell, n_kv, h, HD) + 8 * c);
        const float s = (float) __builtin_bit_cast(_Float16, kv_head(scales, cs, cell, n_kv, h, HD / 64)[c / 8]);
        hf8 o;
#pragma unroll
        for (int i = 0; i < 8; ++i) o[i] = (_Float16) ((float) (int8_t) ((i < 4 ? w.x : w.y) >> (8 * (i & 3))) * s);
        return __builtin_bit_cast(uint4, o);
    } else {
        return *reinterpret_cast<const uint4*>(kv_head(f16, cs, cell, n_kv, h, HD) + 8 * c);
    }
}

template <int HD, bool I8, int N>
__global__ void __launch_bounds__(kBlock) window_wmma_kernel(const float* q_all, int n_head, int n_kv, float scale, const WinSegs<N> segs,
                                                             float* out_all, uint16_t* out16_all) {
    constexpr int KS = HD / 16, kPieces = kKeys * (HD / 8) / kBlock;   // 8-value pieces of a tile a thread reads
    __shared__ __attribute__((aligned(16))) uint4 ks[kKeys][HD / 8];    // [key][dims / 8]
    __shared__ __attribute__((aligned(16))) _Float16 vs[NK][HD][16];    // [keys / 16][dim][key % 16]
    int si = 0;
    while (si + 1 < segs.n && (int) blockIdx.y >= segs.s[si + 1].block0) ++si;
    const WinSeg g = segs.s[si];
    const int G = n_head / n_kv, h = blockIdx.x, first = ((int) blockIdx.y - g.block0) * kRows, rows = g.T * G;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, r = lane & 15, hk = lane >> 4;
    const int p0 = g.pos_dev ? *g.pos_dev : g.pos0;
    // this lane's row (a position's heads side by side) and the keys it sees, [lo, hi)
    const int rr = first + wave * 16 + r;
    const bool ok = rr < rows, work = first + wave * 16 < rows;
    const int rs = ok ? rr : rows - 1, t = rs / G, head = h * G + rs % G;
    const int lo = max(g.min_pos, (g.block ? p0 : p0 + t) - g.window + 1), hi = g.causal ? p0 + t + 1 : p0 + g.tail;
    // the block's: its first row's start to its last row's end
    const int tl = min(first + kRows, rows) - 1;
    const int kmin = max(g.min_pos, (g.block ? p0 : p0 + first / G) - g.window + 1), kend = g.causal ? p0 + tl / G + 1 : p0 + g.tail;
    const int t0 = kmin / kKeys, t1 = (kend - 1) / kKeys;
    uint4 kq[kPieces], vq[kPieces];   // the next tile: a thread's pieces of its keys and values (outside the window: zeros)
    const auto load = [&](int tile) {
#pragma unroll
        for (int i = 0; i < kPieces; ++i) {
            const int x = tid + i * kBlock, key = tile * kKeys + x / (HD / 8), c = x % (HD / 8);
            if (key < kmin || key >= kend) {
                kq[i] = vq[i] = uint4{0, 0, 0, 0};
                continue;
            }
            const int64_t cell = (uint32_t) key % (uint32_t) g.cap;
            kq[i] = kv_piece<HD, I8>(g.kc, g.q8.k, g.q8.ks, g.q8.cs, cell, n_kv, h, c);
            vq[i] = kv_piece<HD, I8>(g.vc, g.q8.v, g.q8.vs, g.q8.cs, cell, n_kv, h, c);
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
    const size_t at = ((size_t) (g.row0 + t) * n_head + head) * HD + hk * 8;
    uint4 qf[KS];
#pragma unroll
    for (int s = 0; s < KS; ++s) {
        const float4 q0 = *reinterpret_cast<const float4*>(q_all + at + s * 16), q1 = *reinterpret_cast<const float4*>(q_all + at + s * 16 + 4);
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
                v[kb][j] = key < lo || key >= hi ? -INFINITY : s[j] * scale;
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
#pragma unroll
    for (int d = 0; d < KS; ++d)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float y = o[d][j] * inv;
            if (out_all) out_all[at + d * 16 + j] = y;
            if (out16_all) reinterpret_cast<__nv_bfloat16*>(out16_all)[at + d * 16 + j] = __float2bfloat16(y);
        }
}

[[noreturn]] void refuse(const char* what) {
    log::error("basalt", "gqa_window_attn: %s", what);
    std::exit(1);
}

template <int HD, int N>
void launch(const float* q, int n_head, int n_kv, const GqaWindowSeg* segs, int n_seg, float* out, uint16_t* out16, cudaStream_t s) {
    WinSegs<N> d;
    d.n = n_seg;
    int row = 0, blocks = 0;
    for (int k = 0; k < n_seg; ++k) {
        const GqaWindowSeg& g = segs[k];
        WinSeg& w = d.s[k];
        w.kc = g.k_cache, w.vc = g.v_cache, w.q8 = g.q8, w.pos_dev = g.pos_dev;
        w.cap = g.cap;
        w.pos0 = (int) g.pos0;
        w.T = g.T;
        w.tail = g.pos_dev ? g.T : (int) (g.hi - g.pos0);
        w.window = (int) std::min<int64_t>(g.window, 1 << 30);
        w.min_pos = (int) g.min_pos;
        w.causal = g.causal, w.block = g.block && !g.causal;
        w.row0 = row, w.block0 = blocks;
        row += g.T;
        blocks += (g.T * (n_head / n_kv) + kRows - 1) / kRows;
    }
    const dim3 grid((unsigned) n_kv, (unsigned) blocks);
    const float scale = 1.4426950408889634f / sqrtf((float) HD);
    if (segs[0].q8.k) window_wmma_kernel<HD, true, N><<<grid, kBlock, 0, s>>>(q, n_head, n_kv, scale, d, out, out16);
    else window_wmma_kernel<HD, false, N><<<grid, kBlock, 0, s>>>(q, n_head, n_kv, scale, d, out, out16);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) refuse(cudaGetErrorString(e));
}

}  // namespace

size_t gqa_decode_scratch_floats(int64_t, int, int, int) { return 16; }   // one pass: nothing is kept between kernels
void gqa_warmup() {}

void gqa_window_attn_segs(const float* q, int n_head, int n_kv, int head_dim, const GqaWindowSeg* segs, int n_seg, float*, int64_t,
                          float* out, void* stream, bool, uint16_t* out16) {
    if (n_seg < 1 || n_seg > kWindowSegsMax || n_kv < 1 || n_head % n_kv || n_head / n_kv > kGqaMaxGroup ||
        (head_dim != 128 && head_dim != 256))
        refuse("invalid arguments");
    for (int k = 0; k < n_seg; ++k) {
        const GqaWindowSeg& g = segs[k];
        if (g.T < 1 || g.window <= 0 || g.pos0 < 0 || g.cap <= 0 || g.cap > INT32_MAX || (!g.pos_dev && g.hi < g.pos0 + g.T) ||
            g.hi > (1 << 30) || g.min_pos < 0 || g.min_pos > g.pos0 || (g.q8.k != nullptr) != (segs[0].q8.k != nullptr))
            refuse("invalid segment");
        if (g.q8.k && (g.q8.fp4 || g.q8.k8v5)) refuse("an NVFP4 or K8V5 cache has no HIP kernel");
    }
    const auto run = [&]<int HD>() {
        // the segments travel in the launch's arguments: the shortest table that holds them
        const cudaStream_t s = (cudaStream_t) stream;
        if (n_seg == 1) launch<HD, 1>(q, n_head, n_kv, segs, n_seg, out, out16, s);
        else if (n_seg <= 8) launch<HD, 8>(q, n_head, n_kv, segs, n_seg, out, out16, s);
        else launch<HD, kWindowSegsMax>(q, n_head, n_kv, segs, n_seg, out, out16, s);
    };
    if (head_dim == 128) run.template operator()<128>();
    else run.template operator()<256>();
}

void gqa_window_attn(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, int n_head, int n_kv, int head_dim, int64_t pos0,
                     int T, int64_t hi, int64_t window, int64_t cap, float* scratch, int64_t scratch_cells, float* out, void* stream,
                     bool block, KvInt8 q8, int64_t min_pos) {
    GqaWindowSeg g;
    g.k_cache = k_cache, g.v_cache = v_cache, g.pos0 = pos0, g.T = T, g.hi = hi, g.window = window, g.cap = cap;
    g.block = block, g.q8 = q8, g.min_pos = min_pos;
    gqa_window_attn_segs(q, n_head, n_kv, head_dim, &g, 1, scratch, scratch_cells, out, stream);
}

}  // namespace basalt::kernels
