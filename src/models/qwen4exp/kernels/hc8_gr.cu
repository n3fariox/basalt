// src/models/qwen4exp/kernels/hc8_gr.cu - the hyper-connection read on the matrices' 8-bit copies (int8, one f16 scale per 32
// values of a row; hc_fused.hpp) for every caller that does not run hc_fused_read: fused_gr_read, fused_gr_read_multi
// and gr_read hand such matrices here.  Two kernels, with R' = R + bo_prev * 2 sigmoid(inj_prev / hc) when a write
// is pending (else R) and rs[c] = rsqrt(mean(R'[c]^2) + eps):
//
//   down : lo[k] = silu((q_down[k] . xn) / hc),  inject[c] = q_inject[c] . xn,  xn = R' * w_norm * rs, and rs
//   up   : mixed[d] = mean_c xn[c,d] * sigmoid(q_up[c*n_embd + d] . lo), and R' into R_out
//
// Every token's values come from the same operations in the same order whatever the token count.
#include "basalt/models/qwen4exp/kernels/fused_gr.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"

#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

constexpr int MT = kHc8MaxT;
constexpr int TILE = 8;   // tokens a CTA takes; a wider window runs its tiles side by side (grid z)
constexpr int MAX_HC = 4;
constexpr int MAX_LR = 512;
constexpr int G8 = 32;
constexpr int DOWN_ROWS = 4;      // rows per cluster (even)
constexpr int DOWN_THREADS = 256;   // two halves of one stream's columns
constexpr int UP_THREADS = 256;

// C: the per-token arrays' capacity.  The kernel arguments are copied into every graph launch, so a narrow window's
// launches take the 4-token form (about 600 bytes, not 5 KB).
template <int C>
struct Hc8GrC {
    const float* R[C];
    float* R_out[C];
    const float* bo[C];
    const float* inj_prev[C];
    float* lo[C];
    float* rs[C];
    float* inj_out[C];
    float* mixed[C];
    float* part[C];   // the HIP split read's partials (hc8_down3 / hc8_up5), or null
    void* xq[C];      // the HIP split read's q8_1 rows of mixed (n / 32 blocks a token), or null
    const float* w_norm;
    const int8_t* qd;
    const uint16_t* sd;
    const int8_t* qu;
    const uint16_t* su;
    const int8_t* qi;
    const uint16_t* si;
    int sd_row, su_row, si_row;
    int T, n, hc, lr, ninj;
    int t_base;   // the launch's first token; tile z takes tokens t_base + z * TT ..
    bool apply;
    float eps;
};
using Hc8Gr = Hc8GrC<MT>;
#if defined(BASALT_HIP)
constexpr int kHc8Narrow = 4;
using Hc8GrN = Hc8GrC<kHc8Narrow>;
Hc8GrN hc8_narrow(const Hc8Gr& p) {   // the first kHc8Narrow tokens' pointers and every scalar
    Hc8GrN q{};
    for (int t = 0; t < kHc8Narrow; ++t) {
        q.R[t] = p.R[t]; q.R_out[t] = p.R_out[t]; q.bo[t] = p.bo[t]; q.inj_prev[t] = p.inj_prev[t]; q.lo[t] = p.lo[t];
        q.rs[t] = p.rs[t]; q.inj_out[t] = p.inj_out[t]; q.mixed[t] = p.mixed[t]; q.part[t] = p.part[t]; q.xq[t] = p.xq[t];
    }
    q.w_norm = p.w_norm; q.qd = p.qd; q.sd = p.sd; q.qu = p.qu; q.su = p.su; q.qi = p.qi; q.si = p.si;
    q.sd_row = p.sd_row; q.su_row = p.su_row; q.si_row = p.si_row;
    q.T = p.T; q.n = p.n; q.hc = p.hc; q.lr = p.lr; q.ninj = p.ninj; q.t_base = p.t_base; q.apply = p.apply; q.eps = p.eps;
    return q;
}
#endif

struct Hc8Q81 { half2 ds; int8_t qs[32]; };   // block_q8_1
thread_local bool t_hc8_wrote_xq = false;
__device__ __forceinline__ float s8(uint32_t w, int j) { return (float) (int) (int8_t) (w >> (8 * j)); }
__device__ __forceinline__ float f16f(uint16_t h) { return __half2float(__ushort_as_half(h)); }

// The pending write's weight for stream c of token t: R' = R + bo * w.
template <class P>
__device__ __forceinline__ float pend_w(const P& p, int t, int c) {
    return 2.0f / (1.0f + expf(-p.inj_prev[t][c] / (float) p.hc));
}

// A warp's P values summed over its 32 lanes as a reduce-scatter: lane l ends with the total of value index (l >> (5 -
// log2 P)).  Each total is the same tree as the full butterfly (pairs at lane distance 16, 8, 4, 2, 1, and a + b is b + a),
// so the bits do not depend on P.
template <int P>
__device__ __forceinline__ float warp_reduce_scatter(float (&v)[P], int lane) {
    static_assert(P >= 1 && P <= 32 && (P & (P - 1)) == 0, "a power of two up to 32");
    int o = 16;
#pragma unroll
    for (int m = P; m > 1; m >>= 1, o >>= 1) {
        const bool upper = (lane & o) != 0;
#pragma unroll
        for (int i = 0; i < m / 2; ++i) {
            const float send = upper ? v[i] : v[i + m / 2];
            const float keep = upper ? v[i + m / 2] : v[i];
            v[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
        }
    }
    float x = v[0];
#pragma unroll
    for (; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}
__host__ __device__ constexpr int pow2_at_least(int x) { return x <= 1 ? 1 : 2 * pow2_at_least((x + 1) / 2); }
__host__ __device__ constexpr int log2_of(int p) { return p <= 1 ? 0 : 1 + log2_of(p / 2); }

// A cluster of MAX_HC CTAs takes DOWN_ROWS rows of [q_down; q_inject]: CTA c the columns of stream c (its dot products,
// unscaled, and the stream's sum of squares), then CTA c finishes the rows r with r % MAX_HC == c from all the streams'
// partials in the cluster's shared memory, scaling each stream's by its rsqrt.  So each CTA moves one stream's
// activations once, and nothing goes through global memory or atomics.  A thread takes 4-column slices, consecutive
// threads consecutive slices (every load coalesced).  Cluster 0 writes rs.
// Stream c's share of DOWN_ROWS rows of [q_down; q_inject] for TT tokens: the rows' dot products (unscaled) and the
// stream's sum of squares into part ([DOWN_ROWS + 1][TT]), through red ([DOWN_THREADS / 32][DOWN_ROWS + 1][TT]).
template <int TT>
__device__ void hc8_down_stream(const Hc8Gr& p, int c, int grp, float (*red)[DOWN_ROWS + 1][TT], float (*part)[TT]) {
    constexpr int NW = DOWN_THREADS / 32;
    const int D = p.n * p.hc, nrows = p.lr + p.ninj, ns = p.n / 4;
    const int8_t* q[DOWN_ROWS];
    const uint16_t* s[DOWN_ROWS];
#pragma unroll
    for (int r = 0; r < DOWN_ROWS; ++r) {
        const int k = min(grp * DOWN_ROWS + r, nrows - 1);
        if (k < p.lr) { q[r] = p.qd + (size_t) k * D; s[r] = p.sd + (size_t) k * p.sd_row; }
        else { q[r] = p.qi + (size_t) (k - p.lr) * D; s[r] = p.si + (size_t) (k - p.lr) * p.si_row; }
    }
    const int t0 = p.t_base + (int) blockIdx.z * TT;
    float acc[DOWN_ROWS + 1][TT], wt[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        wt[t] = (p.apply && c < p.hc) ? pend_w(p, t0 + t, c) : 0.0f;
#pragma unroll
        for (int r = 0; r <= DOWN_ROWS; ++r) acc[r][t] = 0.0f;
    }
    if (c < p.hc) {
        for (int sl = threadIdx.x; sl < ns; sl += DOWN_THREADS) {
            const int cn = 4 * sl, col0 = c * p.n + cn, g = col0 / G8;
            const float4 wn = *reinterpret_cast<const float4*>(p.w_norm + col0);
            float wq[DOWN_ROWS][4];
#pragma unroll
            for (int r = 0; r < DOWN_ROWS; ++r) {
                const uint32_t w = *reinterpret_cast<const uint32_t*>(q[r] + col0);
                const float sc = f16f(s[r][g]);
                wq[r][0] = s8(w, 0) * wn.x * sc; wq[r][1] = s8(w, 1) * wn.y * sc;
                wq[r][2] = s8(w, 2) * wn.z * sc; wq[r][3] = s8(w, 3) * wn.w * sc;
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                {
                    float4 v = *reinterpret_cast<const float4*>(p.R[t0 + t] + col0);
                    if (p.apply) {
                        const float4 b = *reinterpret_cast<const float4*>(p.bo[t0 + t] + cn);
                        v.x = fmaf(b.x, wt[t], v.x); v.y = fmaf(b.y, wt[t], v.y);
                        v.z = fmaf(b.z, wt[t], v.z); v.w = fmaf(b.w, wt[t], v.w);
                    }
                    float sq = v.x * v.x;
                    sq = fmaf(v.y, v.y, sq); sq = fmaf(v.z, v.z, sq); sq = fmaf(v.w, v.w, sq);
                    acc[DOWN_ROWS][t] += sq;
#pragma unroll
                    for (int r = 0; r < DOWN_ROWS; ++r) {
                        float d = wq[r][0] * v.x;
                        d = fmaf(wq[r][1], v.y, d); d = fmaf(wq[r][2], v.z, d); d = fmaf(wq[r][3], v.w, d);
                        acc[r][t] += d;
                    }
                }
            }
        }
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    {   // the rows' dot products (value r * TT + t), then the sums of squares (value t), as reduce-scatters
        constexpr int P1 = pow2_at_least(DOWN_ROWS * TT), P2 = pow2_at_least(TT);
        static_assert(P1 <= 32, "a warp holds every row's dot products");
        float v1[P1], v2[P2];
#pragma unroll
        for (int i = 0; i < P1; ++i) v1[i] = i < DOWN_ROWS * TT ? acc[i / TT][i % TT] : 0.0f;
#pragma unroll
        for (int i = 0; i < P2; ++i) v2[i] = i < TT ? acc[DOWN_ROWS][i] : 0.0f;
        constexpr int S1 = 5 - log2_of(P1), S2 = 5 - log2_of(P2);
        const float t1 = warp_reduce_scatter<P1>(v1, lane), t2 = warp_reduce_scatter<P2>(v2, lane);
        const int i1 = lane >> S1, i2 = lane >> S2;
        if ((lane & ((1 << S1) - 1)) == 0 && i1 < DOWN_ROWS * TT) red[warp][i1 / TT][i1 % TT] = t1;
        if ((lane & ((1 << S2) - 1)) == 0 && i2 < TT) red[warp][DOWN_ROWS][i2] = t2;
    }
    __syncthreads();
    if (threadIdx.x < (DOWN_ROWS + 1) * TT) {
        const int r = threadIdx.x / TT, t = threadIdx.x % TT;
        float v = 0.0f;
        for (int w = 0; w < NW; ++w) v += red[w][r][t];
        part[r][t] = v;
    }
}
// Row r of the group from every stream's partials (stream cc's at parts(cc)): lo (silu of the sum / hc) or the injection.
template <int TT, class Parts>
__device__ __forceinline__ void hc8_down_finish(const Hc8Gr& p, int grp, int r, int t, Parts parts) {
    const int k = grp * DOWN_ROWS + r, t0 = p.t_base + (int) blockIdx.z * TT;
    float v = 0.0f;
    for (int cc = 0; cc < p.hc; ++cc) {
        const float* rp = parts(cc);
        v = fmaf(rsqrtf(rp[DOWN_ROWS * TT + t] / (float) p.n + p.eps), rp[r * TT + t], v);
    }
    if (k < p.lr) {
        const float x = v / (float) p.hc;
        p.lo[t0 + t][k] = x / (1.0f + expf(-x));
    } else {
        p.inj_out[t0 + t][k - p.lr] = v;
    }
}
#if !defined(BASALT_HIP)
// A cluster of MAX_HC CTAs: CTA c takes stream c's partials, then finishes the rows r with r % MAX_HC == c from all the
// streams' partials in the cluster's shared memory.  So each CTA moves one stream's activations once, and nothing goes
// through global memory or atomics.  Cluster 0 writes rs.
template <int TT>
__device__ void hc8_down(const Hc8Gr& p, int c, int grp) {
    namespace cg = cooperative_groups;
    constexpr int NW = DOWN_THREADS / 32;
    __shared__ float red[NW][DOWN_ROWS + 1][TT];   // the rows' dot products, then the sum of squares
    __shared__ float part[DOWN_ROWS + 1][TT];
    cg::cluster_group cl = cg::this_cluster();
    const int nrows = p.lr + p.ninj, t0 = p.t_base + (int) blockIdx.z * TT;
    hc8_down_stream<TT>(p, c, grp, red, part);
    cl.sync();
    for (int i = threadIdx.x; i < DOWN_ROWS * TT; i += DOWN_THREADS) {
        const int r = i / TT, t = i % TT, k = grp * DOWN_ROWS + r;
        if (r % MAX_HC != c || k >= nrows) continue;
        hc8_down_finish<TT>(p, grp, r, t, [&](int cc) { return (const float*) cl.map_shared_rank(&part[0][0], cc); });
    }
    if (grp == 0 && c < p.hc && threadIdx.x < TT)
        p.rs[t0 + threadIdx.x][c] = rsqrtf(part[DOWN_ROWS][threadIdx.x] / (float) p.n + p.eps);
    cl.sync();   // the other CTAs have read this one's partials
}
template <int TT>
__global__ void __cluster_dims__(MAX_HC, 1, 1) __launch_bounds__(DOWN_THREADS) hc8_down_kernel(Hc8Gr p) {
    hc8_down<TT>(p, blockIdx.x, blockIdx.y);
}
#else
// HIP (no clusters): one block takes the MAX_HC streams' partials of its row group in turn, into its own shared
// memory, then finishes every row of the group; the same operations as the cluster's (grid: blockIdx.y the group, as
// there, blockIdx.x 0).
template <int TT>
__global__ void __launch_bounds__(DOWN_THREADS) hc8_down_kernel(Hc8Gr p) {
    constexpr int NW = DOWN_THREADS / 32;
    __shared__ float red[NW][DOWN_ROWS + 1][TT];
    __shared__ float part[MAX_HC][DOWN_ROWS + 1][TT];
    const int grp = blockIdx.y, nrows = p.lr + p.ninj, t0 = p.t_base + (int) blockIdx.z * TT;
    for (int c = 0; c < MAX_HC; ++c) {
        hc8_down_stream<TT>(p, c, grp, red, part[c]);
        __syncthreads();   // red is taken again by the next stream
    }
    for (int i = threadIdx.x; i < DOWN_ROWS * TT; i += DOWN_THREADS) {
        const int r = i / TT, t = i % TT, k = grp * DOWN_ROWS + r;
        if (k >= nrows) continue;
        hc8_down_finish<TT>(p, grp, r, t, [&](int cc) { return (const float*) &part[cc][0][0]; });
    }
    if (grp == 0)
        for (int i = threadIdx.x; i < p.hc * TT; i += DOWN_THREADS) {
            const int c = i / TT, t = i % TT;
            p.rs[t0 + t][c] = rsqrtf(part[c][DOWN_ROWS][t] / (float) p.n + p.eps);
        }
}
#endif

// One warp per output column d: the hc rows c*n + d as 16-byte chunks spread over the lanes, loaded before lo is staged in
// shared memory; a lane reads its chunk's lo values in a rotated order so the lanes of a phase hit distinct banks.  Then
// lane t writes token t's mixed value and, with a pending write, R' of that column (only this warp touches those values,
// so R_out may be R).
__device__ __forceinline__ uint32_t pick4(const uint4& w, int j) {
    return j == 0 ? w.x : j == 1 ? w.y : j == 2 ? w.z : w.w;
}
template <int TT>
__device__ void hc8_up(const Hc8Gr& p, int blk) {
    constexpr int MAXCH = MAX_HC * MAX_LR / 16 / 32;   // chunks per lane at most
    constexpr int P = pow2_at_least(MAX_HC * TT);
    __shared__ __align__(16) float slo[TT * MAX_LR];
    const int lr = p.lr, U = lr / 16, nch = p.hc * U;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int d = blk * (UP_THREADS / 32) + warp;
    uint4 w[MAXCH];
    float sc[MAXCH];
    float xr[MAX_HC], xb = 0.0f, xw[MAX_HC], xs[MAX_HC];   // lane t: token t's R, bo, w_norm and rs for this column
    const int t0 = p.t_base + (int) blockIdx.z * TT;
    if (d < p.n && lane < TT) {
        const float* R = p.R[t0];
        const float* bo = p.bo[t0];
        const float* rs = p.rs[t0];
#pragma unroll
        for (int tt = 1; tt < TT; ++tt)
            if (tt == lane) { R = p.R[t0 + tt]; bo = p.bo[t0 + tt]; rs = p.rs[t0 + tt]; }
        if (p.apply) xb = bo[d];
#pragma unroll
        for (int c = 0; c < MAX_HC; ++c) {
            const size_t i = (size_t) min(c, p.hc - 1) * p.n + d;
            xr[c] = R[i]; xw[c] = p.w_norm[i]; xs[c] = rs[min(c, p.hc - 1)];
        }
    }
    if (d < p.n) {
#pragma unroll
        for (int j = 0; j < MAXCH; ++j) {
            const int idx = lane + 32 * j;
            if (idx < nch) {
                const int c = idx / U, k = idx - c * U;
                const size_t row = (size_t) c * p.n + d;
                w[j] = reinterpret_cast<const uint4*>(p.qu + row * lr)[k];
                sc[j] = f16f(p.su[row * p.su_row + (16 * k) / G8]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TT; ++t)
        for (int i = threadIdx.x; i < lr; i += blockDim.x) slo[t * lr + i] = p.lo[t0 + t][i];
    __syncthreads();
    if (d >= p.n) return;
    float part[P];   // value c * TT + t
#pragma unroll
    for (int i = 0; i < P; ++i) part[i] = 0.0f;
#pragma unroll
    for (int j = 0; j < MAXCH; ++j) {
        const int idx = lane + 32 * j;
        if (idx < nch) {
            const int c = idx / U, k = idx - c * U;
            float qf[16];   // in the lane's rotated order
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                const uint32_t ww = pick4(w[j], (jj + lane) & 3);
#pragma unroll
                for (int b = 0; b < 4; ++b) qf[4 * jj + b] = s8(ww, b);
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float* lt = slo + t * lr + 16 * k;
                float v = 0.0f;
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    const float4 l = *reinterpret_cast<const float4*>(lt + 4 * ((jj + lane) & 3));
                    v = fmaf(qf[4 * jj], l.x, v);
                    v = fmaf(qf[4 * jj + 1], l.y, v);
                    v = fmaf(qf[4 * jj + 2], l.z, v);
                    v = fmaf(qf[4 * jj + 3], l.w, v);
                }
#pragma unroll
                for (int cc = 0; cc < MAX_HC; ++cc)
                    if (cc == c) part[cc * TT + t] = fmaf(sc[j], v, part[cc * TT + t]);
            }
        }
    }
    constexpr int SH = 5 - log2_of(P);
    const float tot = warp_reduce_scatter<P>(part, lane);   // value lane >> SH
    float g[MAX_HC];
#pragma unroll
    for (int c = 0; c < MAX_HC; ++c) g[c] = __shfl_sync(0xffffffffu, tot, ((c * TT + min(lane, TT - 1)) << SH) & 31);
    if (lane < TT) {
        const int t = lane;
        float m = 0.0f;
#pragma unroll
        for (int c = 0; c < MAX_HC; ++c) {
            if (c < p.hc) {
                float v = xr[c];
                if (p.apply) {
                    v = fmaf(xb, pend_w(p, t0 + t, c), v);
                    p.R_out[t0 + t][(size_t) c * p.n + d] = v;
                }
                const float xn = v * xw[c] * xs[c];
                m = fmaf(xn, 1.0f / (1.0f + expf(-g[c])), m);
            }
        }
        float* mixed = p.mixed[t0];
#pragma unroll
        for (int tt = 1; tt < TT; ++tt) if (tt == t) mixed = p.mixed[t0 + tt];
        mixed[d] = m / (float) p.hc;
    }
}
template <int TT>
__global__ void __launch_bounds__(UP_THREADS) hc8_up_kernel(Hc8Gr p) { hc8_up<TT>(p, blockIdx.x); }

#if defined(BASALT_HIP)
// The RDNA split read (FusedGrArgs::part given): the down projection a block per (stream, 4 rows) writing each stream's
// unscaled dot products and sum of squares, then the up kernel finishing lo, rs and the injection from them in every
// block (block 0 writes them out) and taking 8 columns over the streams, every global load issued at entry.  Windows
// go in tiles of 4 tokens, so every token's values are the same operations whatever the window's width.
// down3: block (c, grp) takes stream c's columns of RB rows; writes the unscaled dots part[c*nrows + k] and (grp 0)
// the stream's sum of squares part[hc*nrows + c].  128 threads, a thread 16-column chunks.
template <int TT, int RB, class P>
__global__ void __launch_bounds__(128) hc8_down3_kernel(P p) {
    float* const* part = p.part;
    constexpr int NT = 128, NW = NT / 32;
    const int D = p.n * p.hc, nrows = p.lr + p.ninj, cps = p.n / 16;
    const int c = blockIdx.x, r0 = blockIdx.y * RB, t0 = p.t_base + (int) blockIdx.z * TT;
    float acc[RB][TT], sq[TT], wt[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        sq[t] = 0.0f;
        wt[t] = p.apply ? pend_w(p, t0 + t, c) : 0.0f;
#pragma unroll
        for (int r = 0; r < RB; ++r) acc[r][t] = 0.0f;
    }
    for (int ch = threadIdx.x; ch < cps; ch += NT) {
        const int cn = ch * 16, col0 = c * p.n + cn;
        uint4 wq[RB]; float ws[RB];
#pragma unroll
        for (int r = 0; r < RB; ++r) {
            const int k = min(r0 + r, nrows - 1);
            const bool dn = k < p.lr;
            const int kk = dn ? k : k - p.lr;
            const int8_t* q = (dn ? p.qd : p.qi) + (size_t) kk * D;
            wq[r] = *reinterpret_cast<const uint4*>(q + col0);
            ws[r] = f16f((dn ? p.sd : p.si)[(size_t) kk * (dn ? p.sd_row : p.si_row) + col0 / G8]);
        }
        float wn[16];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 w4 = *reinterpret_cast<const float4*>(p.w_norm + col0 + 4 * i);
            wn[4 * i] = w4.x; wn[4 * i + 1] = w4.y; wn[4 * i + 2] = w4.z; wn[4 * i + 3] = w4.w;
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            float v[16];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float4 x = *reinterpret_cast<const float4*>(p.R[t0 + t] + col0 + 4 * i);
                if (p.apply) {
                    const float4 b = *reinterpret_cast<const float4*>(p.bo[t0 + t] + cn + 4 * i);
                    x.x = fmaf(b.x, wt[t], x.x); x.y = fmaf(b.y, wt[t], x.y); x.z = fmaf(b.z, wt[t], x.z); x.w = fmaf(b.w, wt[t], x.w);
                }
                v[4 * i] = x.x; v[4 * i + 1] = x.y; v[4 * i + 2] = x.z; v[4 * i + 3] = x.w;
            }
            float s2 = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) s2 = fmaf(v[i], v[i], s2);
            sq[t] += s2;
#pragma unroll
            for (int i = 0; i < 16; ++i) v[i] *= wn[i];
#pragma unroll
            for (int r = 0; r < RB; ++r) {
                const uint32_t wv[4] = {wq[r].x, wq[r].y, wq[r].z, wq[r].w};
                float d = 0.0f;
#pragma unroll
                for (int i = 0; i < 16; ++i) d = fmaf(s8(wv[i >> 2], i & 3), v[i], d);
                acc[r][t] = fmaf(d, ws[r], acc[r][t]);
            }
        }
    }
    __shared__ float red[NW][RB + 1][TT];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int t = 0; t < TT; ++t)
#pragma unroll
        for (int r = 0; r <= RB; ++r) {
            float a = r < RB ? acc[r][t] : sq[t];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (lane == 0) red[warp][r][t] = a;
        }
    __syncthreads();
    if (threadIdx.x < (RB + 1) * TT) {
        const int r = threadIdx.x / TT, t = threadIdx.x % TT;
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) v += red[w][r][t];
        float* pt = part[t0 + t];
        if (r < RB) { if (r0 + r < nrows) pt[c * nrows + r0 + r] = v; }
        else if (blockIdx.y == 0) pt[p.hc * nrows + c] = v;
    }
}
// up5: a block takes 32 columns d over the hc streams (128 rows of q_up, 2 lanes a row, 16-byte chunks k = j + 2 m),
// with every global load issued at entry: the weights, the partials (into shared memory in one pass) and the
// epilogue's R, w_norm, bo and pending weight (items (t, dd, c), c fastest, strided over the block); lo, rs and the
// injection finished from the partials (block 0 writes them out), the streams summed by shuffles, and with p.xq each
// token's 32 mixed values quantized to its q8_1 block as native_quantize_q8_1 does (one warp, lane = column).
constexpr int UP5_DB = 32, UP5_LPR = 2, UP5_THREADS = UP5_DB * MAX_HC * UP5_LPR;
template <int TT, class P>
__global__ void __launch_bounds__(UP5_THREADS) hc8_up5_kernel(P p) {
    float* const* part = p.part;
    constexpr int DB = UP5_DB, LPR = UP5_LPR, NT = UP5_THREADS, MAXK = (MAX_LR / 16 + LPR - 1) / LPR;
    constexpr int PMAX = MAX_HC * (MAX_LR + MAX_HC) + MAX_HC, EPT = (TT * DB * MAX_HC + NT - 1) / NT;
    static_assert(NT % (DB * MAX_HC) == 0 || EPT == 1, "an epilogue item's stream lanes stay in one warp");
    __shared__ __align__(16) float slo[TT][MAX_LR];
    __shared__ float spart[TT][PMAX];
    __shared__ float sg[TT][MAX_HC][DB];
    __shared__ float smix[TT][DB];
    const int nrows = p.lr + p.ninj, t0 = p.t_base + (int) blockIdx.z * TT, U = p.lr / 16, np = p.hc * nrows + p.hc;
    const int rr = threadIdx.x / LPR, j = threadIdx.x % LPR, c = rr / DB, dd = rr % DB, d = blockIdx.x * DB + dd;
    const bool live = c < p.hc && d < p.n;
    uint4 w[MAXK];
    float sc[MAXK];
    if (live) {
        const size_t row = (size_t) c * p.n + d;
#pragma unroll
        for (int m = 0; m < MAXK; ++m) {
            const int k = j + LPR * m;
            if (k < U) {
                w[m] = reinterpret_cast<const uint4*>(p.qu + row * p.lr)[k];
                sc[m] = f16f(p.su[row * p.su_row + (16 * k) / G8]);
            }
        }
    }
    // epilogue item e = threadIdx.x + NT * q: token e / (DB * MAX_HC), column (e / MAX_HC) % DB, stream e % MAX_HC
    float er[EPT], ewn[EPT], ebo[EPT], epw[EPT];
#pragma unroll
    for (int q = 0; q < EPT; ++q) {
        const int e = threadIdx.x + NT * q, et = e / (DB * MAX_HC), ed = (e / MAX_HC) % DB, ec = e % MAX_HC;
        const int edc = blockIdx.x * DB + ed;
        er[q] = ewn[q] = ebo[q] = epw[q] = 0.0f;
        if (et < TT && ec < p.hc && edc < p.n) {
            const size_t i = (size_t) ec * p.n + edc;
            er[q] = p.R[t0 + et][i];
            ewn[q] = p.w_norm[i];
            if (p.apply) { ebo[q] = p.bo[t0 + et][edc]; epw[q] = p.inj_prev[t0 + et][ec]; }
        }
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        const float* pt = part[t0 + t];
#pragma unroll 4
        for (int i = threadIdx.x; i < np; i += NT) spart[t][i] = pt[i];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < TT * p.lr; i += NT) {
        const int t = i / p.lr, k = i % p.lr;
        float v = 0.0f;
        for (int cc = 0; cc < p.hc; ++cc)
            v = fmaf(rsqrtf(spart[t][p.hc * nrows + cc] / (float) p.n + p.eps), spart[t][cc * nrows + k], v);
        const float x = v / (float) p.hc, l = x / (1.0f + expf(-x));
        slo[t][k] = l;
        if (blockIdx.x == 0) p.lo[t0 + t][k] = l;
    }
    if (blockIdx.x == 0)
        for (int i = threadIdx.x; i < TT * (p.ninj + p.hc); i += NT) {
            const int t = i / (p.ninj + p.hc), k = i % (p.ninj + p.hc);
            if (k < p.ninj) {
                float v = 0.0f;
                for (int cc = 0; cc < p.hc; ++cc)
                    v = fmaf(rsqrtf(spart[t][p.hc * nrows + cc] / (float) p.n + p.eps), spart[t][cc * nrows + p.lr + k], v);
                p.inj_out[t0 + t][k] = v;
            } else {
                p.rs[t0 + t][k - p.ninj] = rsqrtf(spart[t][p.hc * nrows + k - p.ninj] / (float) p.n + p.eps);
            }
        }
    __syncthreads();
    float g[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) g[t] = 0.0f;
    if (live) {
#pragma unroll
        for (int m = 0; m < MAXK; ++m) {
            const int k = j + LPR * m;
            if (k < U) {
                const uint32_t wv[4] = {w[m].x, w[m].y, w[m].z, w[m].w};
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    float v = 0.0f;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float4 l = *reinterpret_cast<const float4*>(&slo[t][16 * k + 4 * q]);
                        v = fmaf(s8(wv[q], 0), l.x, v); v = fmaf(s8(wv[q], 1), l.y, v);
                        v = fmaf(s8(wv[q], 2), l.z, v); v = fmaf(s8(wv[q], 3), l.w, v);
                    }
                    g[t] = fmaf(sc[m], v, g[t]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        float v = g[t];
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (j == 0) sg[t][c][dd] = v;
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < EPT; ++q) {
        const int e = threadIdx.x + NT * q, et = e / (DB * MAX_HC), ed = (e / MAX_HC) % DB, ec = e % MAX_HC;
        const int edc = blockIdx.x * DB + ed;
        float m = 0.0f;
        if (et < TT && ec < p.hc && edc < p.n) {
            float v = er[q];
            if (p.apply) {
                v = fmaf(ebo[q], 2.0f / (1.0f + expf(-epw[q] / (float) p.hc)), v);
                p.R_out[t0 + et][(size_t) ec * p.n + edc] = v;
            }
            const float xn = v * ewn[q] * rsqrtf(spart[et][p.hc * nrows + ec] / (float) p.n + p.eps);
            m = xn * (1.0f / (1.0f + expf(-sg[et][ec][ed])));
        }
        // the streams in order c = 0, 1, 2, 3 (a + b, then + c, then + d)
        const float m1 = __shfl_down_sync(0xffffffffu, m, 1), m2 = __shfl_down_sync(0xffffffffu, m, 2),
                    m3 = __shfl_down_sync(0xffffffffu, m, 3);
        if (et < TT && ec == 0 && edc < p.n) {
            const float mv = (((m + m1) + m2) + m3) / (float) p.hc;
            p.mixed[t0 + et][edc] = mv;
            smix[et][ed] = mv;
        }
    }
    if (p.xq[t0] == nullptr) return;
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int t = warp; t < TT; t += NT / 32) {   // DB == 32: the block's columns are one q8_1 block of each token
        const float xi = smix[t][lane];
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 32));
            sum += __shfl_xor_sync(0xffffffffu, sum, o, 32);
        }
        const float d = q8_1_finite(amax / 127.0f);
        Hc8Q81* y = reinterpret_cast<Hc8Q81*>(p.xq[t0 + t]) + blockIdx.x;
        y->qs[lane] = q8_1_quant(xi, d, amax);
        if (lane == 0) y->ds = q8_1_ds(d, sum);
    }
}
#endif

}  // namespace

bool hc8_gr_wrote_xq(bool clear) {
    const bool w = t_hc8_wrote_xq;
    if (clear) t_hc8_wrote_xq = false;
    return w;
}

bool hc8_gr_read_multi(const FusedGrArgs* a, int n_tok, int64_t n_embd, int64_t hc, void* stream) {
    t_hc8_wrote_xq = false;
    if (!hc8_enabled() || n_tok < 1 || a == nullptr) return false;
    Hc8View vd, vu, vi;
    if (!hc8_view(a[0].w_down, vd)) return false;
    const bool inj = a[0].w_inject != nullptr;
    const int64_t D = n_embd * hc;
    const bool have = hc8_view(a[0].w_up, vu) && (!inj || hc8_view(a[0].w_inject, vi));
    if (!have) {
        if (vd.owned || vu.owned) {
            basalt::log::error("basalt", "hc8_gr_read: a read's matrices are not all 8-bit copies");
            std::exit(1);
        }
        return false;
    }
    if (n_tok > MT || hc < 1 || hc > MAX_HC || vd.cols != D || vu.rows != D || vu.cols != vd.rows || vd.rows > MAX_LR ||
        (inj && (vi.rows != hc || vi.cols != D)) || n_embd % G8 != 0) {
        basalt::log::error("basalt", "hc8_gr_read: unsupported geometry (%d tokens, n_embd %lld, hc %lld, lr %d)", n_tok,
                     (long long) n_embd, (long long) hc, vd.rows);
        std::exit(1);
    }
    Hc8Gr p{};
    for (int t = 0; t < n_tok; ++t) {
        const FusedGrArgs& x = a[t];
        if (!x.R || !x.w_norm || !x.lo || !x.rs || !x.mixed || (inj && !x.inject_out) || x.apply != a[0].apply ||
            (x.apply && (!x.bo_prev || !x.inj_prev || !x.R_out)) || x.w_down != a[0].w_down || x.w_up != a[0].w_up ||
            x.w_inject != a[0].w_inject || x.w_norm != a[0].w_norm) {
            basalt::log::error("basalt", "hc8_gr_read: invalid arguments for token %d", t);
            std::exit(1);
        }
        p.R[t] = x.R; p.R_out[t] = x.R_out; p.bo[t] = x.bo_prev; p.inj_prev[t] = x.inj_prev;
        p.lo[t] = x.lo; p.rs[t] = x.rs; p.inj_out[t] = x.inject_out; p.mixed[t] = x.mixed;
    }
    p.w_norm = a[0].w_norm;
    p.qd = vd.q; p.sd = vd.s; p.sd_row = vd.srow;
    p.qu = vu.q; p.su = vu.s; p.su_row = vu.srow;
    if (inj) { p.qi = vi.q; p.si = vi.s; p.si_row = vi.srow; }
    p.T = n_tok; p.n = (int) n_embd; p.hc = (int) hc; p.lr = vd.rows; p.ninj = inj ? (int) hc : 0;
    p.apply = a[0].apply; p.eps = a[0].eps;
    cudaStream_t st = (cudaStream_t) stream;
#if defined(BASALT_HIP)
    bool split = a[0].part != nullptr && p.lr % 16 == 0 && p.n % 16 == 0 && p.hc * (p.lr + p.ninj) + p.hc <= kHc8PartFloats;
    for (int t = 0; t < n_tok; ++t) split = split && a[t].part != nullptr;
    if (split) {
        const bool want_xq = a[0].xq != nullptr && p.n % UP5_DB == 0;
        for (int t = 0; t < n_tok; ++t) { p.part[t] = a[t].part; p.xq[t] = want_xq ? a[t].xq : nullptr; }
        constexpr int ST = 4, RB = 4;
        const unsigned groups = (unsigned) ((p.lr + p.ninj + RB - 1) / RB), ucols = (unsigned) ((p.n + UP5_DB - 1) / UP5_DB);
        t_hc8_wrote_xq = want_xq;
        auto launch = [&](const auto& q) {
            const int sfull = n_tok / ST, srest = n_tok % ST;
            auto qq = q;
            if (sfull > 0) {
                qq.t_base = 0;
                hc8_down3_kernel<ST, RB><<<dim3((unsigned) qq.hc, groups, (unsigned) sfull), 128, 0, st>>>(qq);
                hc8_up5_kernel<ST><<<dim3(ucols, 1, (unsigned) sfull), UP5_THREADS, 0, st>>>(qq);
            }
            qq.t_base = sfull * ST;
            const dim3 dg((unsigned) qq.hc, groups), ug(ucols);
            switch (srest) {
                case 0: break;
                case 1: hc8_down3_kernel<1, RB><<<dg, 128, 0, st>>>(qq); hc8_up5_kernel<1><<<ug, UP5_THREADS, 0, st>>>(qq); break;
                case 2: hc8_down3_kernel<2, RB><<<dg, 128, 0, st>>>(qq); hc8_up5_kernel<2><<<ug, UP5_THREADS, 0, st>>>(qq); break;
                default: hc8_down3_kernel<3, RB><<<dg, 128, 0, st>>>(qq); hc8_up5_kernel<3><<<ug, UP5_THREADS, 0, st>>>(qq); break;
            }
        };
        if (n_tok <= kHc8Narrow) launch(hc8_narrow(p));
        else launch(p);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            basalt::log::error("basalt", "hc8_gr_read (split): %s", cudaGetErrorString(e));
            std::exit(1);
        }
        return true;
    }
    constexpr unsigned kDownX = 1;   // one block takes every stream of its row group
#else
    constexpr unsigned kDownX = MAX_HC;   // a cluster: a CTA a stream
#endif
    const unsigned rows = (unsigned) ((p.lr + p.ninj + DOWN_ROWS - 1) / DOWN_ROWS);
    const unsigned cols = (unsigned) ((n_embd + UP_THREADS / 32 - 1) / (UP_THREADS / 32));
    // whole tiles of 8 tokens side by side in one launch pair, then the rest: every token's values are the same
    // operations whatever its tile or the window's width
    const int full = n_tok / TILE, rest = n_tok % TILE;
    if (full > 0) {
        p.t_base = 0;
        hc8_down_kernel<TILE><<<dim3(kDownX, rows, (unsigned) full), DOWN_THREADS, 0, st>>>(p);
        hc8_up_kernel<TILE><<<dim3(cols, 1, (unsigned) full), UP_THREADS, 0, st>>>(p);
    }
    p.t_base = full * TILE;
    const dim3 down_grid(kDownX, rows), up_grid(cols);
    switch (rest) {
        case 0: break;
        case 1: hc8_down_kernel<1><<<down_grid, DOWN_THREADS, 0, st>>>(p); hc8_up_kernel<1><<<up_grid, UP_THREADS, 0, st>>>(p); break;
        case 2: hc8_down_kernel<2><<<down_grid, DOWN_THREADS, 0, st>>>(p); hc8_up_kernel<2><<<up_grid, UP_THREADS, 0, st>>>(p); break;
        case 3: hc8_down_kernel<3><<<down_grid, DOWN_THREADS, 0, st>>>(p); hc8_up_kernel<3><<<up_grid, UP_THREADS, 0, st>>>(p); break;
        case 4: hc8_down_kernel<4><<<down_grid, DOWN_THREADS, 0, st>>>(p); hc8_up_kernel<4><<<up_grid, UP_THREADS, 0, st>>>(p); break;
        case 5: hc8_down_kernel<5><<<down_grid, DOWN_THREADS, 0, st>>>(p); hc8_up_kernel<5><<<up_grid, UP_THREADS, 0, st>>>(p); break;
        case 6: hc8_down_kernel<6><<<down_grid, DOWN_THREADS, 0, st>>>(p); hc8_up_kernel<6><<<up_grid, UP_THREADS, 0, st>>>(p); break;
        default: hc8_down_kernel<7><<<down_grid, DOWN_THREADS, 0, st>>>(p); hc8_up_kernel<7><<<up_grid, UP_THREADS, 0, st>>>(p); break;
    }
    static_assert(TILE == 8, "one instantiation per token count below a tile");
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "hc8_gr_read: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

}  // namespace basalt::kernels
