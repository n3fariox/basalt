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
// the ratio of its scale to the next one's, a power of two (exact). A prompt's ratios are worked out once (stq_scale_steps).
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

constexpr int kBandWaves = 8, kPromptGroups = 8;   // row waves a prompt block (32 rows each), groups of 16 tokens a wave

// Prompt: a wave takes 32 rows and 128 tokens over the whole of K, a block kBandWaves x TW of them. Each 16-input tile of
// the tokens, and with TW > 1 of the decoded weights, goes through shared memory once for the block, two tiles in turn: a
// step uses one while the next is stored, so it takes one barrier. A shared fragment's 32 pieces lie in lane order: other
// orders cost twice the shared memory cycles.
template <int N, int TW>
__global__ void __launch_bounds__(32 * kBandWaves * TW) stq_rows_band_kernel(StqRowsArgs a) {
    constexpr int NG = kPromptGroups, WV = kBandWaves * TW, kTok = NG * kTokTile, kHalves = 2 * kBandWaves;
    static_assert(NG * TW == WV);   // each wave stages one group of tokens
    constexpr bool kShared = TW > 1;
    constexpr int DW = kShared ? 1 : 2;   // half tiles a wave decodes a step
    __shared__ __attribute__((aligned(16))) uint4 xs[2][WV][32];
    __shared__ __attribute__((aligned(16))) uint4 ws[kShared ? 2 : 1][kShared ? kHalves : 1][32];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, r = lane & 15, hk = lane >> 4;
    const int rw = wave % kBandWaves, tw = wave / kBandWaves;
    const LaneBits<N> L(lane);
    const int bands = a.rows / 32, blocks = (bands + kBandWaves - 1) / kBandWaves;
    const int m = blockIdx.x / blocks, band0 = (blockIdx.x % blocks) * kBandWaves, band = band0 + rw;
    const int P = pad_rows(a.T), kt_n = a.K / 16, nb = a.K / kHad, tok0 = blockIdx.y * kTok * TW, tokw = tok0 + tw * kTok;
    const bool live = band < bands && tokw < P;       // the waves past the rows or tokens only stage
    const bool staged = tok0 + wave * kTokTile < P;   // the wave's group of tokens to stage
    const bool decodes = !kShared || wave < kHalves;
    const uint4* x = reinterpret_cast<const uint4*>(a.hi) + ((size_t) m * kt_n * P + tok0 + wave * kTokTile + r) * 2 + hk;
    const float* step = a.inv + (size_t) m * nb * P + tokw + hk * 8;
    const int dband = kShared ? band0 + wave / 2 : band, dhalf = kShared ? wave & 1 : 0;
    const uint32_t* w = a.w[m] + (size_t) (a.row0 / 32 + (dband < bands ? dband : 0)) * kt_n * N + dhalf * (N / 2);
    ff8 acc[2][NG];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int g = 0; g < NG; ++g) acc[h][g] = ff8{0, 0, 0, 0, 0, 0, 0, 0};
    uint4 xq = {0, 0, 0, 0};
    HalfWords wq[DW];
    const auto load_x = [&](int kt) {
        if (staged) xq = x[(size_t) kt * P * 2];
    };
    const auto load_w = [&](int kt) {
        if (!decodes) return;
#pragma unroll
        for (int h = 0; h < DW; ++h) {
            const uint32_t* half = w + (size_t) kt * N + h * (N / 2);
            wq[h] = kt == 0 && dhalf == 0 && h == 0 ? L.load_first(half) : L.load(half);
        }
    };
    const auto store = [&](int buf) {
        xs[buf][wave][lane] = xq;
        if constexpr (kShared)
            if (decodes) {
                uint32_t b[4];
                L.decode(wq[0], b);
                ws[buf][wave][lane] = uint4{b[0], b[1], b[2], b[3]};
            }
    };
    load_x(0);
    load_w(0);
    store(0);
    load_x(1);
    if (kShared) load_w(1);
    for (int kt = 0; kt < kt_n; ++kt) {
        const int buf = kt & 1;
        __syncthreads();   // tile kt is stored, tile kt - 1 no longer read
        if (kt + 1 < kt_n) {
            store(buf ^ 1);
            if (kt + 2 < kt_n) {
                load_x(kt + 2);
                if (kShared) load_w(kt + 2);
            }
        }
        uint32_t b[2][4];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            if constexpr (kShared) {
                const uint4 v = ws[buf][rw * 2 + h][lane];
                b[h][0] = v.x, b[h][1] = v.y, b[h][2] = v.z, b[h][3] = v.w;
            } else {
                L.decode(wq[h], b[h]);
            }
        }
        if (!kShared && kt + 1 < kt_n) load_w(kt + 1);
        if (!live) continue;
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            const uint4 xv = xs[buf][tw * NG + g][lane];
#pragma unroll
            for (int h = 0; h < 2; ++h) acc[h][g] = wmma_f16(xv, b[h], acc[h][g]);
        }
        if ((kt & 7) == 7)   // a 128-input block's end
#pragma unroll
            for (int g = 0; g < NG; ++g) {
                if (tokw + g * kTokTile >= P) continue;
                const float4* s = reinterpret_cast<const float4*>(step + (size_t) (kt >> 3) * P + g * kTokTile);
                const float4 s0 = s[0], s1 = s[1];
                const ff8 f = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
                acc[0][g] *= f;
                acc[1][g] *= f;
            }
    }
    if (!live) return;
    float* out = a.out + (size_t) m * a.T * a.ld_y + band * 32 + r;
#pragma unroll
    for (int g = 0; g < NG; ++g)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int t = tokw + g * kTokTile + hk * 8 + j;
            if (t >= a.T) continue;
            out[(size_t) t * a.ld_y] = acc[0][g][j];
            out[(size_t) t * a.ld_y + 16] = acc[1][g][j];
        }
}

/// The prompt product's launches. A block of 4 x 128 tokens decodes each weight once for all of them but fills a whole
/// workgroup processor (32 of them), so it takes the rows that come out even; the rest go in blocks of 128 tokens.
template <int N>
void launch_stq_rows_prompt(const StqRowsArgs& a, cudaStream_t st) {
    constexpr int kEven = 2048;   // rows: 8 blocks by 4 of 512 tokens
    const auto go = [&](auto kernel, int tw, int first, int rows) {
        if (rows <= 0) return;
        StqRowsArgs q = a;
        q.row0 += first, q.out += first, q.rows = rows;
        const unsigned per = (unsigned) (kPromptGroups * kTokTile * tw), bands = (unsigned) (rows / 32);
        const dim3 grid((unsigned) a.n_mat * ((bands + kBandWaves - 1) / kBandWaves), ((unsigned) a.T + per - 1) / per);
        kernel<<<grid, 32 * kBandWaves * tw, 0, st>>>(q);
    };
    const int even = a.T > 1024 ? a.rows / kEven * kEven : 0;
    go(stq_rows_band_kernel<N, 4>, 4, 0, even);
    go(stq_rows_band_kernel<N, 1>, 1, even, a.rows - even);
}

template <int N>
void launch_stq_rows_n(const StqRowsArgs& a, bool prompt, cudaStream_t st) {
    const unsigned bands = (unsigned) (a.rows / 32);
    const auto tiles = [&](int per) { return (unsigned) ((a.T + per - 1) / per); };
    if (prompt) {
        launch_stq_rows_prompt<N>(a, st);
    } else if (a.T <= kTokTile) {
        stq_rows_slice_kernel<N, 1><<<dim3((unsigned) a.n_mat * bands, 1), 32 * kSliceWaves, 0, st>>>(a);
    } else {
        stq_rows_slice_kernel<N, 4><<<dim3((unsigned) a.n_mat * bands, tiles(4 * kTokTile)), 32 * kSliceWaves, 0, st>>>(a);
    }
}

}  // namespace basalt::models::museglimmer::stq_detail
