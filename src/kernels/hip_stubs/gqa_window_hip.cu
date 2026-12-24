// src/kernels/hip_stubs/gqa_window_hip.cu - HIP (gfx1201) implementation of the block drafters' sliding-window GQA
// attention (gqa_decode_scratch_floats, gqa_warmup, gqa_window_attn_segs).
//
// Supports head_dim 128 and 256, FP16 and int8 (non-FP4) KV caches, causal and bidirectional/block sliding windows,
// ring buffer wrap (`cap`), device-resident positions (`pos_dev`), `wide` split counts, and optional BF16 `out16`.
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/log.hpp"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int kChunk = 32;
constexpr int kDecSplits = 64;
constexpr int kMaxSegs = kWindowSegsMax;
constexpr float kNeg = -1e30f;

struct WinRange {
    int64_t pos0 = 0, hi = 0, window = 0, cap = 0, min_pos = 0;
    int causal = 0, base = 0, block = 0;
    const int32_t* pos_dev = nullptr;
};

struct WinSegs {
    int n = 1;
    int row0[kMaxSegs + 1] = {};
    const __half* kc[kMaxSegs] = {};
    const __half* vc[kMaxSegs] = {};
    KvInt8 q8[kMaxSegs] = {};
    WinRange r[kMaxSegs];
};
static_assert(sizeof(WinSegs) <= 32764, "WinSegs must fit kernel launch parameters");

__device__ __forceinline__ int seg_of(const int* row0, int n, int row) {
    int k = 0;
    while (k + 1 < n && row >= row0[k + 1]) ++k;
    return k;
}

__device__ __forceinline__ int64_t row_pos0(const WinRange& r) { return r.pos_dev ? (int64_t) *r.pos_dev : r.pos0; }

__device__ __forceinline__ int64_t row_hi(const WinRange& r, int t) {
    return r.causal ? row_pos0(r) + t + 1 : (r.pos_dev ? row_pos0(r) + r.hi : r.hi);
}

__device__ __forceinline__ int64_t row_lo(const WinRange& r, int t) {
    return r.window > 0 ? max(r.min_pos, row_pos0(r) + (r.block ? 0 : t) - r.window + 1) : 0;
}

__device__ __forceinline__ int64_t row_base(const WinRange& r, int64_t p0) {
    if (!r.pos_dev || r.window <= 0) return (int64_t) r.base;
    return max(r.min_pos, p0 - r.window + 1) / kChunk;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    return v;
}

template <int HD>
__device__ __forceinline__ float block_sum(float v, float* smem) {
    constexpr int kWarps = HD / 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) s += smem[w];
    __syncthreads();
    return s;
}

// Block (split b, kv_head hk, row r): reads each K/V cell in the split once and updates all query heads in group hk.
// Handles G <= 16 in tiles of up to 4 query heads per pass to keep register pressure low and avoid spills.
template <int HD, bool I8>
__global__ __launch_bounds__(HD) void gqa_window_split_kernel(const float* __restrict__ q, int n_head, int n_kv,
                                                              const WinSegs segs, int gx, float scale_log2,
                                                              float* __restrict__ part) {
    __shared__ float rsmem[HD / 32];
    const int b = (int) blockIdx.x;
    const int hk = (int) blockIdx.y;
    const int row = (int) blockIdx.z;
    const int d = (int) threadIdx.x;
    const int G = n_head / n_kv;
    const int h0 = hk * G;

    const int k = seg_of(segs.row0, segs.n, row);
    const int t = row - segs.row0[k];
    const WinRange r = segs.r[k];
    const int64_t p0 = row_pos0(r);
    const int64_t lo = row_lo(r, t);
    const int64_t hi = row_hi(r, t);
    const int64_t base = row_base(r, p0);
    const int64_t n_row_chunks = (hi + kChunk - 1) / kChunk - base;
    const int64_t total_chunks = max((int64_t) 0, n_row_chunks);

    const KvInt8 q8 = segs.q8[k];
    const __half* kc = segs.kc[k];
    const __half* vc = segs.vc[k];
    const int64_t cs_f16 = q8.cs > 0 ? (q8.cs / 2) : ((int64_t) n_kv * HD);
    const int64_t cs_code = q8.cs > 0 ? q8.cs : ((int64_t) n_kv * HD);
    const int64_t cs_scale = q8.cs > 0 ? (q8.cs / 2) : ((int64_t) n_kv * (HD / 64));

    const int64_t q_row_base = (int64_t) row * n_head * HD;

    for (int g0 = 0; g0 < G; g0 += 4) {
        const int gn = min(4, G - g0);
        float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float m[4] = {kNeg, kNeg, kNeg, kNeg};
        float l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
        for (int g = 0; g < 4; ++g) {
            if (g < gn) qv[g] = q[q_row_base + (int64_t) (h0 + g0 + g) * HD + d];
        }

        for (int64_t ci = b; ci < total_chunks; ci += gx) {
            const int64_t c0 = (base + ci) * kChunk;
            const int64_t p_start = max(lo, c0);
            const int64_t p_end = min(hi, c0 + kChunk);
            if (p_start >= p_end) continue;

            for (int64_t p = p_start; p < p_end; ++p) {
                const int64_t cell = p % r.cap;
                float kv, vv;
                if constexpr (I8) {
                    const int64_t coff = cell * cs_code + (int64_t) hk * HD + d;
                    const int64_t soff = cell * cs_scale + (int64_t) hk * (HD / 64) + (d >> 6);
                    kv = __half2float(__float2half((float) q8.k[coff] * __half2float(reinterpret_cast<const __half*>(q8.ks)[soff])));
                    vv = __half2float(__float2half((float) q8.v[coff] * __half2float(reinterpret_cast<const __half*>(q8.vs)[soff])));
                } else {
                    const int64_t off = cell * cs_f16 + (int64_t) hk * HD + d;
                    kv = __half2float(kc[off]);
                    vv = __half2float(vc[off]);
                }
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    if (g < gn) {
                        const float dot = block_sum<HD>(qv[g] * kv, rsmem) * scale_log2;
                        const float mn = fmaxf(m[g], dot);
                        const float alpha = m[g] == kNeg ? 0.0f : exp2f(m[g] - mn);
                        const float w = exp2f(dot - mn);
                        l[g] = fmaf(l[g], alpha, w);
                        a[g] = fmaf(a[g], alpha, w * vv);
                        m[g] = mn;
                    }
                }
            }
        }

#pragma unroll
        for (int g = 0; g < 4; ++g) {
            if (g < gn) {
                float* pb = part + (((int64_t) row * n_head + (h0 + g0 + g)) * gx + b) * (HD + 2);
                if (d == 0) {
                    pb[0] = m[g];
                    pb[1] = l[g];
                }
                pb[2 + d] = a[g];
            }
        }
    }
}

template <int HD>
__global__ __launch_bounds__(HD) void gqa_window_merge_kernel(const float* __restrict__ part, int n_head, int gx,
                                                              float* __restrict__ out, uint16_t* __restrict__ out16,
                                                              const WinSegs segs) {
    const int h = (int) blockIdx.x;
    const int row = (int) blockIdx.y;
    const int d = (int) threadIdx.x;
    const int k = seg_of(segs.row0, segs.n, row);
    const int t = row - segs.row0[k];
    const WinRange r = segs.r[k];
    const float* p = part + ((int64_t) row * n_head + h) * gx * (HD + 2);
    const int64_t base = row_base(r, row_pos0(r));
    const int64_t chunks = (row_hi(r, t) + kChunk - 1) / kChunk - base;
    const int used = (int) max((int64_t) 1, min((int64_t) gx, chunks));

    float m = kNeg;
    for (int b = 0; b < used; ++b) m = fmaxf(m, p[(int64_t) b * (HD + 2)]);
    float l = 0.0f, a = 0.0f;
    for (int b = 0; b < used; ++b) {
        const float* pb = p + (int64_t) b * (HD + 2);
        const float w = exp2f(pb[0] - m);
        l = fmaf(pb[1], w, l);
        a = fmaf(pb[2 + d], w, a);
    }
    const float o = l > 0.0f ? (a / l) : 0.0f;
    const int64_t i = ((int64_t) row * n_head + h) * HD + d;
    if (out) out[i] = o;
    if (out16) {
        const __hip_bfloat16 bf = __float2bfloat16(o);
        out16[i] = *reinterpret_cast<const uint16_t*>(&bf);
    }
}

int decode_splits(int64_t n_chunks) { return (int) std::max<int64_t>(1, std::min<int64_t>(kDecSplits, n_chunks)); }

void check(const char* what) {
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        basalt::log::error("basalt", "%s: %s", what, hipGetErrorString(e));
        std::exit(1);
    }
}

template <int HD>
void launch_win_segs(const float* q, int n_head, int n_kv, const WinSegs& segs, float* scratch, int n_chunks, float* out,
                     hipStream_t s, bool wide, uint16_t* out16) {
    const int gx = decode_splits(wide ? std::max(1, n_chunks / 4) : n_chunks);
    const int total_rows = segs.row0[segs.n];
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    const bool i8 = segs.q8[0].k != nullptr;
    const dim3 grid((unsigned) gx, (unsigned) n_kv, (unsigned) total_rows);
    if (i8) {
        gqa_window_split_kernel<HD, true><<<grid, HD, 0, s>>>(q, n_head, n_kv, segs, gx, scale_log2, scratch);
    } else {
        gqa_window_split_kernel<HD, false><<<grid, HD, 0, s>>>(q, n_head, n_kv, segs, gx, scale_log2, scratch);
    }
    check("gqa_window_attn_segs (split)");
    gqa_window_merge_kernel<HD><<<dim3((unsigned) n_head, (unsigned) total_rows), HD, 0, s>>>(scratch, n_head, gx, out, out16, segs);
    check("gqa_window_attn_segs (merge)");
}

}  // namespace

size_t gqa_decode_scratch_floats(int64_t max_cells, int T, int n_head, int head_dim) {
    const int64_t chunks = (max_cells + kChunk - 1) / kChunk + 1;
    return (size_t) T * n_head * decode_splits(chunks) * (head_dim + 2);
}

void gqa_warmup() {}

void gqa_window_attn(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, int n_head, int n_kv, int head_dim,
                     int64_t pos0, int T, int64_t hi, int64_t window, int64_t cap, float* scratch, int64_t scratch_cells,
                     float* out, void* stream, bool block, KvInt8 q8, int64_t min_pos) {
    GqaWindowSeg seg;
    seg.k_cache = k_cache;
    seg.v_cache = v_cache;
    seg.pos0 = pos0;
    seg.T = T;
    seg.hi = hi;
    seg.window = window;
    seg.cap = cap;
    seg.block = block;
    seg.q8 = q8;
    seg.min_pos = min_pos;
    gqa_window_attn_segs(q, n_head, n_kv, head_dim, &seg, 1, scratch, scratch_cells, out, stream, false, nullptr);
}

void gqa_window_attn_segs(const float* q, int n_head, int n_kv, int head_dim, const GqaWindowSeg* segs, int n_seg,
                          float* scratch, int64_t scratch_cells, float* out, void* stream, bool wide, uint16_t* out16) {
    if (n_seg < 1 || n_seg > kMaxSegs || n_kv < 1 || n_head % n_kv || n_head / n_kv > kGqaMaxGroup ||
        (head_dim != 128 && head_dim != 256) || !q || !scratch || (!out && !out16)) {
        basalt::log::error("basalt", "gqa_window_attn_segs: invalid arguments");
        std::exit(1);
    }
    const int n_chunks = (int) ((scratch_cells + kChunk - 1) / kChunk) + 1;
    WinSegs d;
    d.n = n_seg;
    for (int k = 0; k < n_seg; ++k) {
        const GqaWindowSeg& g = segs[k];
        if (g.T < 1 || g.window <= 0 || g.pos0 < 0 || g.cap <= 0 || g.hi < g.pos0 + g.T || g.min_pos < 0 ||
            g.min_pos > g.pos0 || g.q8.fp4 || g.q8.k8v5 || (g.q8.k != nullptr) != (segs[0].q8.k != nullptr)) {
            basalt::log::error("basalt", "gqa_window_attn_segs: invalid segment");
            std::exit(1);
        }
        d.row0[k + 1] = d.row0[k] + g.T;
        d.kc[k] = reinterpret_cast<const __half*>(g.k_cache);
        d.vc[k] = reinterpret_cast<const __half*>(g.v_cache);
        d.q8[k] = g.q8;
        WinRange& r = d.r[k];
        r.pos0 = g.pos0;
        r.hi = g.pos_dev ? g.T : g.hi;
        r.window = g.window;
        r.cap = g.cap;
        r.min_pos = g.min_pos;
        r.causal = g.causal ? 1 : 0;
        r.block = g.block && !g.causal ? 1 : 0;
        r.pos_dev = g.pos_dev;
        const int64_t lo = g.pos_dev ? 0 : std::max<int64_t>(g.min_pos, g.pos0 - g.window + 1);
        r.base = (int) (lo / kChunk);
        const int used = g.pos_dev ? n_chunks : (int) ((g.hi + kChunk - 1) / kChunk) - r.base;
        if (used > n_chunks) {
            basalt::log::error("basalt", "gqa_window_attn_segs: the window passes its scratch");
            std::exit(1);
        }
    }
    const hipStream_t s = static_cast<hipStream_t>(stream);
    if (head_dim == 128) launch_win_segs<128>(q, n_head, n_kv, d, scratch, n_chunks, out, s, wide, out16);
    else launch_win_segs<256>(q, n_head, n_kv, d, scratch, n_chunks, out, s, wide, out16);
}

}  // namespace basalt::kernels
