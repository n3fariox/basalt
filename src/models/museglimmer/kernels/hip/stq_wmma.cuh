// src/models/museglimmer/kernels/hip/stq_wmma.cuh - the kernels of stq_wmma.hpp. The format (stq_pair_common.cuh): a half
// tile is 16 rows x 16 inputs in N / 2 words read as a ring; state s ends at bit ((s + 1) N) >> 3 and hashes to two
// weights.
//
// gfx12's fragments: lane l holds row l % 16 of A (tokens) and column l % 16 of B (weight rows) at k (l / 16) * 8 .. + 7,
// and of D column l % 16 at rows (l / 16) * 8 .. + 7. In that order a lane's four states end exactly N / 2 bits apart, so
// a half tile takes one 16-byte read a lane (20 above N = 52), one variable alignment and constant shifts: no shared
// memory for the weights.
//
// The FP32 accumulators run in the units of the 128-input block at hand: from one block to the next they are multiplied by
// the ratio of its scale to the next one's, a power of two (exact).
#pragma once

#include "models/museglimmer/kernels/hip/stq_wmma.hpp"
#include "models/museglimmer/kernels/stq_pair_common.cuh"

#include <cuda_runtime.h>

namespace basalt::models::museglimmer::stq_detail {

typedef _Float16 hf8 __attribute__((ext_vector_type(8)));
typedef float ff8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ ff8 wmma_f16(uint4 a, const uint32_t (&b)[4], ff8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(hf8, a), __builtin_bit_cast(hf8, b), c);
}

/// A lane's words of a half tile: words h - 3 .. h (h the word its last state ends in), and the one before them above
/// N = 52.
struct HalfWords {
    uint4 q;
    uint32_t before;
};

template <int N>
struct LaneBits {
    static constexpr int W = N / 2;
    static constexpr bool kWide = 3 * N / 2 + 16 > 96;
    // the words h may be for the two row-0 / row-8 lanes, the only ones whose windows start before the ring's word 0
    static constexpr int kH0 = (((13 * N) >> 3) - 1) >> 5, kH1 = (((16 * N) >> 3) - 1) >> 5;
    int off;
    uint32_t sh;

    __device__ __forceinline__ explicit LaneBits(int lane) {
        const int r = lane & 15, g = r & 7, hi = r >> 3, hk = lane >> 4;
        const int e = ((16 * g + 13 + 2 * hi + hk) * N) >> 3, h = (e - 1) >> 5;
        off = h - 3;
        sh = (uint32_t) (((h + 1) << 5) - e);
    }
    __device__ __forceinline__ HalfWords load(const uint32_t* half) const {
        HalfWords w;
        w.q = *static_cast<const uint4*>(__builtin_assume_aligned(half + off, 4));
        w.before = kWide ? half[off - 1] : 0u;
        return w;
    }
    /// load for the matrix's first half tile: nothing before the trellis is read (words() replaces the word before it).
    __device__ __forceinline__ HalfWords load_first(const uint32_t* half) const {
        const auto at = [&](int i) { return half[i < 0 ? 0 : i]; };
        return HalfWords{uint4{at(off), at(off + 1), at(off + 2), at(off + 3)}, kWide ? at(off - 1) : 0u};
    }
    template <int O>
    static __device__ __forceinline__ uint32_t win(const uint32_t (&y)[4]) {
        constexpr int i = O >> 5, b = O & 31;
        if constexpr (b == 0) return y[i];
        else if constexpr (b <= 16) return y[i] >> b;
        else return __builtin_amdgcn_alignbit(y[i + 1], y[i], b);
    }
    /// {p.lo + p.hi, q.lo + q.hi} of a state's two masked products, in fp16
    static __device__ __forceinline__ uint32_t weights(uint32_t state) {
        constexpr PairRow p = pair_row(N);
        constexpr uint32_t m1 = pair_mask1_rot3(p);
        const uint32_t v = (state & 0xffffu) * p.mult;
        const uint32_t h0 = v & p.mask0, h1 = __builtin_amdgcn_alignbit(v, v, 29) & m1;
        uint32_t o;
        asm("v_fma_mixlo_f16 %0, %1, 1.0, %1 op_sel:[0,0,1] op_sel_hi:[1,0,1]\n\t"
            "v_fma_mixhi_f16 %0, %2, 1.0, %2 op_sel:[0,0,1] op_sel_hi:[1,0,1]"
            : "=&v"(o) : "v"(h0), "v"(h1));
        return o;
    }
    /// The lane's eight weights over 4096 (row lane % 16, inputs (lane / 16) * 8 .. + 7).
    __device__ __forceinline__ void decode(const HalfWords& w, uint32_t (&b)[4]) const {
        uint32_t x0 = w.q.x, x1 = w.q.y, x2 = w.q.z, xb = w.before;
        const uint32_t x3 = w.q.w, last = __builtin_amdgcn_readlane(x3, 31);   // lane 31's last state ends the ring
        if constexpr (kWide && kH0 <= 3 && kH1 >= 3) xb = off == 0 ? last : xb;
        if constexpr (kH0 <= 2 && kH1 >= 2) x0 = off == -1 ? last : x0;
        if constexpr (kH0 <= 1 && kH1 >= 1) x1 = off == -2 ? last : x1;
        if constexpr (kH0 <= 0) x2 = off == -3 ? last : x2;
        const uint32_t y[4] = {__builtin_amdgcn_alignbit(x2, x3, sh), __builtin_amdgcn_alignbit(x1, x2, sh),
                               __builtin_amdgcn_alignbit(x0, x1, sh), kWide ? __builtin_amdgcn_alignbit(xb, x0, sh) : 0u};
        b[0] = weights(win<3 * N / 2>(y));
        b[1] = weights(win<N>(y));
        b[2] = weights(win<N / 2>(y));
        b[3] = weights(win<0>(y));
    }
};

/// a / b of two powers of two
__device__ __forceinline__ float pow2_ratio(float a, float b) {
    return __uint_as_float(__float_as_uint(a) - __float_as_uint(b) + 0x3f800000u);
}

constexpr int kSliceWaves = 4;   // a decode block's waves, each a slice of K (the same slices for every T)

// Decode: a block takes 32 rows of a matrix and NG groups of 16 tokens; its waves split K and add up in shared memory.
template <int N, int NG>
__global__ void __launch_bounds__(32 * kSliceWaves) stq_rows_slice_kernel(StqRowsArgs a) {
    constexpr int Z = NG == 1 ? 2 : 1;   // tiles a step
    __shared__ float part[kSliceWaves][32 * kTokTile * NG];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, r = lane & 15, hk = lane >> 4;
    const LaneBits<N> L(lane);
    const int bands = a.rows / 32, m = blockIdx.x / bands, band = blockIdx.x % bands;
    const int P = pad_rows(a.T), nb = a.K / kHad, kt_n = a.K / 16, tok0 = blockIdx.y * kTokTile * NG;
    const int b0 = wave * nb / kSliceWaves, b1 = (wave + 1) * nb / kSliceWaves;
    const uint32_t* w = a.w[m] + (size_t) (a.row0 / 32 + band) * kt_n * N;
    const _Float16* x = a.hi + ((size_t) m * kt_n * P + tok0 + r) * 16 + hk * 8;
    const float* inv = a.inv + (size_t) m * nb * P + tok0 + hk * 8;
    const int ng = (P - tok0) / kTokTile < NG ? (P - tok0) / kTokTile : NG;   // the last block's groups of tokens
    ff8 acc[2][NG];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int g = 0; g < NG; ++g) acc[h][g] = ff8{0, 0, 0, 0, 0, 0, 0, 0};
    struct Step {
        HalfWords w[Z][2];
        uint4 x[Z][NG];
    } s[2];
    const auto load = [&](int kt, Step& st, bool first) {
#pragma unroll
        for (int z = 0; z < Z; ++z) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t* half = w + (size_t) (kt + z) * N + h * (N / 2);
                st.w[z][h] = first && z == 0 && h == 0 ? L.load_first(half) : L.load(half);
            }
#pragma unroll
            for (int g = 0; g < NG; ++g)
                st.x[z][g] = *reinterpret_cast<const uint4*>(x + ((size_t) (kt + z) * P + (g < ng ? g : 0) * kTokTile) * 16);
        }
    };
    const auto run = [&](const Step& st) {
#pragma unroll
        for (int z = 0; z < Z; ++z)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint32_t b[4];
                L.decode(st.w[z][h], b);
#pragma unroll
                for (int g = 0; g < NG; ++g) acc[h][g] = wmma_f16(st.x[z][g], b, acc[h][g]);
            }
    };
    const int k0 = b0 * 8, k1 = b1 * 8;
    if (k0 < k1) {
        load(k0, s[0], true);
        load(k0 + Z, s[1], false);
        float4 u[NG][2];   // the block at hand's scales of the lane's tokens
        const auto scales = [&](int b, float4 (&v)[NG][2]) {
#pragma unroll
            for (int g = 0; g < NG; ++g)
#pragma unroll
                for (int i = 0; i < 2; ++i)
                    v[g][i] = *reinterpret_cast<const float4*>(inv + (size_t) b * P + (g < ng ? g : 0) * kTokTile + 4 * i);
        };
        scales(b0, u);
        for (int b = b0; b < b1; ++b) {
            float4 next[NG][2];
            const bool more = b + 1 < b1;
            if (more) scales(b + 1, next);
#pragma unroll
            for (int i = 0; i < 8; i += 2 * Z) {
                const int kt = b * 8 + i;
                run(s[0]);
                if (more || i + 2 * Z < 8) load(kt + 2 * Z, s[0], false);
                run(s[1]);
                if (more || i + 2 * Z < 8) load(kt + 3 * Z, s[1], false);
            }
#pragma unroll
            for (int g = 0; g < NG; ++g)
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float cur = (&u[g][j >> 2].x)[j & 3];
                    const float f = more ? pow2_ratio(cur, (&next[g][j >> 2].x)[j & 3]) : cur * 4096.f;
                    acc[0][g][j] *= f;
                    acc[1][g][j] *= f;
                }
            if (more)
#pragma unroll
                for (int g = 0; g < NG; ++g) u[g][0] = next[g][0], u[g][1] = next[g][1];
        }
    }
#pragma unroll
    for (int g = 0; g < NG; ++g)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h) part[wave][(g * kTokTile + hk * 8 + j) * 32 + h * 16 + r] = acc[h][g][j];
    __syncthreads();
    float* out = a.out + (size_t) m * a.T * a.ld_y + band * 32;
    for (int i = tid; i < 32 * kTokTile * NG; i += 32 * kSliceWaves) {
        const int t = tok0 + (i >> 5);
        if (t >= a.T) break;
        float v = part[0][i];
#pragma unroll
        for (int k = 1; k < kSliceWaves; ++k) v += part[k][i];
        out[(size_t) t * a.ld_y + (i & 31)] = v;
    }
}

constexpr int kBandWaves = 8, kPromptGroups = 8, kStageTiles = 4;

// Prompt: a block takes 128 tokens, a wave 32 rows over the whole of K; the tokens' tiles go through shared memory once for
// the block's waves, 64 inputs a step, their reads a step ahead.
template <int N>
__global__ void __launch_bounds__(32 * kBandWaves) stq_rows_band_kernel(StqRowsArgs a) {
    constexpr int NG = kPromptGroups, kTok = NG * kTokTile, kQ = kStageTiles * kTok * 2 / (32 * kBandWaves);
    __shared__ __attribute__((aligned(16))) uint4 xs[kStageTiles][kTok][2];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, r = lane & 15, hk = lane >> 4;
    const LaneBits<N> L(lane);
    const int bands = a.rows / 32, blocks = (bands + kBandWaves - 1) / kBandWaves;
    const int m = blockIdx.x / blocks, band = (blockIdx.x % blocks) * kBandWaves + wave;
    const bool live = band < bands;   // a last block's waves past the rows only stage
    const int P = pad_rows(a.T), kt_n = a.K / 16, nb = a.K / kHad, tok0 = blockIdx.y * kTok;
    const int tokens = P - tok0 < kTok ? P - tok0 : kTok;
    const uint32_t* w = a.w[m] + (size_t) (a.row0 / 32 + (live ? band : 0)) * kt_n * N;
    const uint4* x = reinterpret_cast<const uint4*>(a.hi) + ((size_t) m * kt_n * P + tok0) * 2;
    const float* inv = a.inv + (size_t) m * nb * P + tok0 + hk * 8;
    ff8 acc[2][NG];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int g = 0; g < NG; ++g) acc[h][g] = ff8{0, 0, 0, 0, 0, 0, 0, 0};
    HalfWords wq[kStageTiles][2];
    uint4 xq[kQ];
    const auto load = [&](int kt, bool first) {
#pragma unroll
        for (int i = 0; i < kQ; ++i) {
            const int c = tid + i * 32 * kBandWaves, z = c / (2 * kTok), e = c % (2 * kTok);   // tile z, token e / 2, half e % 2
            xq[i] = e < 2 * tokens ? x[(size_t) (kt + z) * P * 2 + e] : uint4{0, 0, 0, 0};
        }
#pragma unroll
        for (int z = 0; z < kStageTiles; ++z)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t* half = w + (size_t) (kt + z) * N + h * (N / 2);
                wq[z][h] = first && z == 0 && h == 0 ? L.load_first(half) : L.load(half);
            }
    };
    load(0, true);
    for (int kt = 0; kt < kt_n; kt += kStageTiles) {
        __syncthreads();   // the last step's reads of the stage are done
#pragma unroll
        for (int i = 0; i < kQ; ++i) {
            const int c = tid + i * 32 * kBandWaves;
            xs[c / (2 * kTok)][(c % (2 * kTok)) >> 1][c & 1] = xq[i];
        }
        __syncthreads();
        uint32_t b[kStageTiles][2][4];
#pragma unroll
        for (int z = 0; z < kStageTiles; ++z)
#pragma unroll
            for (int h = 0; h < 2; ++h) L.decode(wq[z][h], b[z][h]);
        if (kt + kStageTiles < kt_n) load(kt + kStageTiles, false);
        if (!live) continue;
#pragma unroll
        for (int z = 0; z < kStageTiles; ++z)
#pragma unroll
            for (int g = 0; g < NG; ++g) {
                const uint4 xv = xs[z][g * kTokTile + r][hk];
#pragma unroll
                for (int h = 0; h < 2; ++h) acc[h][g] = wmma_f16(xv, b[z][h], acc[h][g]);
            }
        if ((kt & 7) == 8 - kStageTiles) {   // a 128-input block's end
            const int bl = kt >> 3;
            const bool more = bl + 1 < nb;
#pragma unroll
            for (int g = 0; g < NG; ++g) {
                if (g * kTokTile >= tokens) continue;
                const float* i0 = inv + (size_t) bl * P + g * kTokTile;
                const float* i1 = more ? i0 + P : i0;
                const float4 c0 = reinterpret_cast<const float4*>(i0)[0], c1 = reinterpret_cast<const float4*>(i0)[1];
                const float4 n0 = reinterpret_cast<const float4*>(i1)[0], n1 = reinterpret_cast<const float4*>(i1)[1];
                const float cv[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
                const float nv[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float f = more ? pow2_ratio(cv[j], nv[j]) : cv[j] * 4096.f;
                    acc[0][g][j] *= f;
                    acc[1][g][j] *= f;
                }
            }
        }
    }
    if (!live) return;
    float* out = a.out + (size_t) m * a.T * a.ld_y + band * 32 + r;
#pragma unroll
    for (int g = 0; g < NG; ++g)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int t = tok0 + g * kTokTile + hk * 8 + j;
            if (t >= a.T) continue;
            out[(size_t) t * a.ld_y] = acc[0][g][j];
            out[(size_t) t * a.ld_y + 16] = acc[1][g][j];
        }
}

template <int N>
void launch_stq_rows_n(const StqRowsArgs& a, bool prompt, cudaStream_t st) {
    const unsigned bands = (unsigned) (a.rows / 32);
    const auto tiles = [&](int per) { return (unsigned) ((a.T + per - 1) / per); };
    if (prompt) {
        const dim3 grid((unsigned) a.n_mat * ((bands + kBandWaves - 1) / kBandWaves), tiles(kPromptGroups * kTokTile));
        stq_rows_band_kernel<N><<<grid, 32 * kBandWaves, 0, st>>>(a);
    } else if (a.T <= kTokTile) {
        stq_rows_slice_kernel<N, 1><<<dim3((unsigned) a.n_mat * bands, 1), 32 * kSliceWaves, 0, st>>>(a);
    } else {
        stq_rows_slice_kernel<N, 4><<<dim3((unsigned) a.n_mat * bands, tiles(4 * kTokTile)), 32 * kSliceWaves, 0, st>>>(a);
    }
}

}  // namespace basalt::models::museglimmer::stq_detail
