// src/models/qwen4exp/kernels/qsa_prompt_union_gfx12.cuh - union_attn_kernel's work (int8 KV) on RDNA4 (gfx12) WMMA.
//
// One CTA per (tile, KV head) as in union_attn_kernel, eight waves: wave w takes the 16 columns (query, head) of the
// tile's queries 2 (w % 4) and 2 (w % 4) + 1 and the output dims 128 (w / 4) .. + 127.  A stage of N keys:
//   S^T [key x column] = K Q^T: A = the stage's K (FP16 in LDS, dequantized from the int8 codes as the port does), B =
//     the wave's queries (FP16, in registers; both waves of a column pair compute the full product);
//   gfx12's accumulator layout (lane l: column l % 16, rows (l / 16) * 8 + i) keeps a column in one lane pair, so the
//     online softmax is per lane (one shuffle for the stage's maximum), and P = exp2(S scale - max) is the B operand
//     of O^T [dim x column] += V^T P as it stands; V is dequantized transposed into LDS for the A operand.
// No warp holds a query's whole output (the port's MMA columns are its heads), so the rows' amax for the o-projection's
// int8 plane goes through LDS.  The scores, P and the products round as the port's (FP16 operands, FP32 sums); the
// sums' order differs.  The CTA's next stage's codes load into registers under the current stage's products.
#pragma once

#include "qsa_prompt_union_common.cuh"

namespace basalt::kernels {
namespace {

namespace ugfx12 {
typedef _Float16 h8 __attribute__((ext_vector_type(8)));
typedef float f8 __attribute__((ext_vector_type(8)));
constexpr int N = 32;        // keys a stage
constexpr int KS = 256 + 8;  // K row stride (halves)
constexpr int VS = N + 8;    // V^T row stride (halves)
}  // namespace ugfx12

template <bool GATE, bool BF>
__global__ void __launch_bounds__(256) union_attn_gfx12_kernel(const void* __restrict__ q, QsaAttnPools p,
                                                              const UnionTile* __restrict__ tiles, int n_q,
                                                              int n_kv_heads, int page_size, float* __restrict__ attn,
                                                              const void* __restrict__ qfull, uint16_t* __restrict__ o16,
                                                              RowQ rq) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    using namespace ugfx12;
    __shared__ __align__(16) _Float16 ks[N * KS];
    __shared__ __align__(16) _Float16 vt[256 * VS];
    __shared__ __align__(16) float sx[2 * 4 * (N / 16) * 256];   // the partial scores of each wave
    __shared__ unsigned smask[N / 4];
    __shared__ unsigned qamax[UQ];
    const int group = (int) gridDim.x - 1 - (int) blockIdx.x, head = blockIdx.y;
    const UnionTile& tile = tiles[group];
    const int count = tile.count;
    if (count == UFALLBACK) return;
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5;
    const int cg = wave & 3, hd = wave >> 2, n = lane & 15, half = lane >> 4;
    const int qloc = cg * 2 + (n >> 3), h = n & 7;   // the lane's column: query qloc of the tile, head h of the KV head
    const int qi = group * UQ + qloc;
    const int n_head = n_kv_heads * UHEADS;
    const bool live = qi < n_q && ((tile.live >> qloc) & 1u);
    const int end = count * 4;
    if (t < UQ) qamax[t] = 0u;
    __syncthreads();

    // the column's query as B fragments over the wave's dim half: dims hd * 128 + k * 16 + half * 8 .. + 7
    h8 qb[8];
    {
        const size_t at = ((size_t) (qi < n_q ? qi : 0) * n_head + head * UHEADS + h) * 256 + hd * 128 + half * 8;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float f[8] = {};
            if (qi < n_q) {
                if constexpr (BF) {
                    const uint4 r = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(q) + at + k * 16);
                    const unsigned w[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) { f[2 * j] = bf_lo(w[j]); f[2 * j + 1] = bf_hi(w[j]); }
                } else {
                    const float4 a = *reinterpret_cast<const float4*>(static_cast<const float*>(q) + at + k * 16);
                    const float4 b = *reinterpret_cast<const float4*>(static_cast<const float*>(q) + at + k * 16 + 4);
                    f[0] = a.x; f[1] = a.y; f[2] = a.z; f[3] = a.w; f[4] = b.x; f[5] = b.y; f[6] = b.z; f[7] = b.w;
                }
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) qb[k][j] = (_Float16) f[j];
        }
    }

    // the loads: thread t stages key t % 32's codes at dims 16 (t / 32) and 16 (t / 32 + 8), K and V
    const int lkey = t & 31, c0 = t >> 5;
    uint4 kc[2], vc[2];
    unsigned ksc = 0u, vsc = 0u;   // the two pieces' scales, low and high half (an array here went to scratch)
    unsigned memb = 0u;
    auto load = [&](int start) {
        const int e = start / 4 + lkey / 4, r = lkey & 3;
        if (t < N / 4) memb = start / 4 + t < count ? tile.blocks[start / 4 + t].membership : 0u;
        long long row = -1;
        if (e < count) {
            const UnionBlock b = tile.blocks[e];
            if ((b.membership >> (8 * r)) & 0xffu) {
                const int cell = b.id * 4 + r;
                const int page = __ldg(p.page_table + cell / page_size);
                row = ((long long) page * n_kv_heads + head) * page_size + (cell % page_size);
            }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c16 = c0 + 8 * i;
            if (row >= 0) {
                kc[i] = *reinterpret_cast<const uint4*>(p.k_q + (size_t) row * 256 + c16 * 16);
                vc[i] = *reinterpret_cast<const uint4*>(p.v_q + (size_t) row * 256 + c16 * 16);
                const unsigned sh = 16 * i, keep = 0xffffu << (16 - sh);
                ksc = (ksc & keep) | ((unsigned) p.k_scale[(size_t) row * 4 + c16 / 4] << sh);
                vsc = (vsc & keep) | ((unsigned) p.v_scale[(size_t) row * 4 + c16 / 4] << sh);
            } else {
                kc[i] = vc[i] = make_uint4(0, 0, 0, 0);
                ksc = vsc = 0u;   // row is the thread's for both pieces
            }
        }
    };
    // the codes times their per-64 scale in FP16 (a saved inf or NaN scale reads as 0): K rows, V transposed
    auto store = [&]() {
        const auto scale_of = [](unsigned short bits) {
            const _Float16 s = __builtin_bit_cast(_Float16, bits);
            return (bits & 0x7c00u) == 0x7c00u ? (_Float16) 0.0f : s;
        };
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c16 = c0 + 8 * i;
            const _Float16 sk = scale_of((unsigned short) (ksc >> (16 * i))), sv = scale_of((unsigned short) (vsc >> (16 * i)));
            const unsigned kw[4] = {kc[i].x, kc[i].y, kc[i].z, kc[i].w}, vw[4] = {vc[i].x, vc[i].y, vc[i].z, vc[i].w};
            const auto code = [](const unsigned (&w)[4], int j) { return (_Float16) (int) (int8_t) (w[j >> 2] >> (8 * (j & 3))); };
            h8 a, b;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                a[j] = code(kw, j) * sk;
                b[j] = code(kw, 8 + j) * sk;
            }
            *reinterpret_cast<h8*>(ks + lkey * KS + c16 * 16) = a;
            *reinterpret_cast<h8*>(ks + lkey * KS + c16 * 16 + 8) = b;
#pragma unroll
            for (int j = 0; j < 16; ++j) vt[(c16 * 16 + j) * VS + lkey] = code(vw, j) * sv;
        }
        if (t < N / 4) smask[t] = memb;
    };

    f8 o[8];
#pragma unroll
    for (int d = 0; d < 8; ++d) o[d] = f8{};
    float mx = -INFINITY, sum = 0.0f;
    constexpr float scale = 1.4426950408889634f / 16.0f;   // log2(e) / sqrt(256)
    if (end > 0) load(0);
    for (int start = 0; start < end; start += N) {
        store();
        __syncthreads();
        if (start + N < end) load(start + N);
        bool mine = false;
#pragma unroll
        for (int w = 0; w < N / 4; ++w) mine |= (smask[w] & (0x03030303u << (cg * 2))) != 0u;
        // the wave's half of the dims, then the other half from the wave with the same columns (the block barrier
        // is every wave's, a wave with nothing in the stage included)
        f8 s[N / 16];
        if (mine) {
#pragma unroll
            for (int kt = 0; kt < N / 16; ++kt) {
                f8 acc = {};
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const h8 a = *reinterpret_cast<const h8*>(ks + (kt * 16 + n) * KS + hd * 128 + k * 16 + half * 8);
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, qb[k], acc);
                }
                s[kt] = acc;
                *reinterpret_cast<f8*>(sx + ((hd * 4 + cg) * (N / 16) + kt) * 256 + lane * 8) = acc;
            }
        }
        __syncthreads();
        if (mine) {
#pragma unroll
            for (int kt = 0; kt < N / 16; ++kt)
                s[kt] += *reinterpret_cast<const f8*>(sx + (((1 - hd) * 4 + cg) * (N / 16) + kt) * 256 + lane * 8);
            float m = -INFINITY;
#pragma unroll
            for (int kt = 0; kt < N / 16; ++kt)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int key = kt * 16 + half * 8 + i;
                    if (!((smask[key >> 2] >> (8 * (key & 3) + qloc)) & 1u)) s[kt][i] = -INFINITY;
                    m = fmaxf(m, s[kt][i]);
                }
            m = fmaxf(m, __shfl_xor(m, 16, 32));
            const float prev = mx;
            mx = fmaxf(mx, m);
            const float smx = mx == -INFINITY ? 0.0f : mx * scale;
            const float alpha = ex2(__fmaf_rn(prev, scale, -smx));
            h8 pb[N / 16];
            float ts = 0.0f;
#pragma unroll
            for (int kt = 0; kt < N / 16; ++kt)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float pr = ex2(__fmaf_rn(s[kt][i], scale, -smx));
                    ts += pr;
                    pb[kt][i] = (_Float16) pr;
                }
            sum = __fmaf_rn(sum, alpha, ts);
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                o[d] *= alpha;
#pragma unroll
                for (int kt = 0; kt < N / 16; ++kt) {
                    const h8 a = *reinterpret_cast<const h8*>(vt + (hd * 128 + d * 16 + n) * VS + kt * 16 + half * 8);
                    o[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, pb[kt], o[d]);
                }
            }
        }
        __syncthreads();
    }
    const float l = sum + __shfl_xor(sum, 16, 32);
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    float pmax = 0.0f;
    if (live) {
        const int hh = head * UHEADS + h;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            const int d0 = hd * 128 + d * 16 + half * 8;
            const size_t at = ((size_t) qi * n_head + hh) * 256 + d0;
            if constexpr (GATE) {
                const size_t gat = ((size_t) qi * n_head + hh) * 512 + 256 + d0;
                float g[8];
                if constexpr (BF) {
                    const uint4 r = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(qfull) + gat);
                    const unsigned w[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) { g[2 * j] = bf_lo(w[j]); g[2 * j + 1] = bf_hi(w[j]); }
                } else {
                    const float4 a = *reinterpret_cast<const float4*>(static_cast<const float*>(qfull) + gat);
                    const float4 b = *reinterpret_cast<const float4*>(static_cast<const float*>(qfull) + gat + 4);
                    g[0] = a.x; g[1] = a.y; g[2] = a.z; g[3] = a.w; g[4] = b.x; g[5] = b.y; g[6] = b.z; g[7] = b.w;
                }
                h8 out;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const __half v = __float2half_rn(o[d][i] * inv * (1.0f / (1.0f + expf(-g[i]))));
                    pmax = fmaxf(pmax, fabsf(__half2float(v)));
                    out[i] = __builtin_bit_cast(_Float16, __half_as_ushort(v));
                }
                *reinterpret_cast<h8*>(o16 + at) = out;
            } else {
                float4* dst = reinterpret_cast<float4*>(attn + at);
                dst[0] = make_float4(o[d][0] * inv, o[d][1] * inv, o[d][2] * inv, o[d][3] * inv);
                dst[1] = make_float4(o[d][4] * inv, o[d][5] * inv, o[d][6] * inv, o[d][7] * inv);
            }
        }
    }
    if constexpr (GATE) {
        if (rq.codes == nullptr) return;
        atomicMax(&qamax[qloc], __float_as_uint(pmax));   // non-negative floats order as their bits
        __syncthreads();
        if (t < UQ && group * UQ + t < n_q) rq.pamax[(size_t) (group * UQ + t) * n_kv_heads + head] = __uint_as_float(qamax[t]);
        if (!rowq_last(rq, group * UQ, n_kv_heads)) return;
        const int qe = group * UQ + wave;
        if (qe < n_q) rowq_emit(rq, o16, qe, n_kv_heads, lane, 32);
    }
#endif
}

}  // namespace
}  // namespace basalt::kernels
