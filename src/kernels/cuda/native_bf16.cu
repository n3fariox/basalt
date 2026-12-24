#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"
#include "mmvf_pair.cuh"

#include <cuda_runtime.h>
#include <limits>
#include <stdexcept>
#include <string>

namespace basalt::kernels {
namespace {

// The FP32-activation MMVF implementation below is adapted from llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d, ggml/src/ggml-cuda/{mmvf.cu,common.cuh}.
// Scope: ordinary contiguous BF16 matrix, one FP32 activation vector, no fusion/ids/channels.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
template <int BLOCK_SIZE>
__global__ void bf16_f32_mmvf_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                    float* __restrict__ y, int n_in) {
    const int t = threadIdx.x;
    const uint16_t* row = w + (size_t) blockIdx.x * n_in;
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(row);
    const float2* inputs2 = reinterpret_cast<const float2*>(x);
    // the weights are constant data: the row's first pair is staged and the rest pulled into L2 before pdl_wait, so its
    // bytes arrive during the previous kernel's tail (as in bf16_f32_mmvf_pair_kernel)
    const int npairs = n_in / 2;
    const uint32_t first_weight = t < npairs ? weights2[t] : 0u;
    for (int pair = t + BLOCK_SIZE; pair < npairs; pair += BLOCK_SIZE)
#if defined(BASALT_HIP)
        basalt_prefetch_l2(weights2 + pair);
#else
        asm volatile("prefetch.global.L2 [%0];" ::"l"(weights2 + pair));
#endif
    pdl_wait();
    __shared__ float partials[32];
    if constexpr (BLOCK_SIZE > 32) {
        if (t < 32) partials[t] = 0.0f;
        __syncthreads();
    }
    float acc = 0.0f;
    for (int pair = t; pair < npairs; pair += BLOCK_SIZE) {
        const uint32_t weight = pair == t ? first_weight : weights2[pair];
        const float2 input = inputs2[pair];
        // Match the two ordered multiply-adds in ggml_cuda_mad, not a pair sum followed by one add.
        acc = __fmaf_rn(f32_from_bf16((uint16_t) weight), input.x, acc);
        acc = __fmaf_rn(f32_from_bf16((uint16_t) (weight >> 16)), input.y, acc);
    }
    acc = mmvf_warp_sum(acc);
    if constexpr (BLOCK_SIZE > 32) {
        // All lanes have the same reduced value; one store avoids a same-value shared-memory race.
        if ((t & 31) == 0) partials[t / 32] = acc;
        __syncthreads();
        if (t < 32) acc = mmvf_warp_sum(partials[t]);
    }
    if (t == 0) y[blockIdx.x] = acc;
}

// the same kernel for up to 8 activation rows a token tile (blockIdx.y: tile, tokens 8 y ..) and R weight rows a block
// (blockIdx.x: rows R x ..): each weight row is read once per tile and each activation row once per block, and every
// (row, token) keeps its own accumulator with exactly the single-row kernel's order (pairs, two ordered FMAs, the same
// warp and block reductions), so each output is bit-identical to a bf16_f32_mmvf_kernel launch of its own.
template <int BLOCK_SIZE, int NT, int R, int Pairs = 0, bool Full = false>
__global__ void bf16_f32_mmvf_multi_kernel(const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
                                          float* __restrict__ y, int64_t ldy, int n_in, int n_tok, int n_out) {
    pdl_wait();
    const int t = threadIdx.x;
    const int r0 = blockIdx.x * R, k0 = blockIdx.y * NT;
    x += (size_t) k0 * ldx;
    y += (size_t) k0 * ldy;
    n_tok = Full ? NT : min(n_tok - k0, NT);
    float acc[R][NT];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int k = 0; k < NT; ++k) acc[r][k] = 0.0f;
    // A full set of pairs per thread allows the next loads to run ahead of the two FMAs.
    const int end = Pairs ? t + Pairs * BLOCK_SIZE : n_in / 2;
    for (int pair = t; pair < end; pair += BLOCK_SIZE) {
        float2 in[NT];
#pragma unroll
        for (int k = 0; k < NT; ++k)
            in[k] = k < n_tok ? reinterpret_cast<const float2*>(x + (size_t) k * ldx)[pair] : make_float2(0.f, 0.f);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (!Pairs && r0 + r >= n_out) break;
            const uint32_t weight = reinterpret_cast<const uint32_t*>(w + (size_t) (r0 + r) * n_in)[pair];
            const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                acc[r][k] = __fmaf_rn(w0, in[k].x, acc[r][k]);
                acc[r][k] = __fmaf_rn(w1, in[k].y, acc[r][k]);
            }
        }
    }
    constexpr int P = R * NT;
    float* flat = &acc[0][0];
    const float sum = mmvf_block_scatter<BLOCK_SIZE, P>(*reinterpret_cast<float(*)[P]>(flat));
    if (t < P) {
        const int r = t / NT, k = t % NT;
        if (k < n_tok && r0 + r < n_out) y[(size_t) k * ldy + r0 + r] = sum;
    }
}


// bf16_f32_mmvf_multi_kernel<256, 8, *> for n_in == 2048 (four pairs a thread), bit for bit: a block keeps its tile's
// eight activation rows in registers and walks RB weight rows four at a time (each activation row is read once for RB
// rows, not once for four), and a group's 32 (row, token) sums leave the warps as one reduce-scatter and a second-stage
// tree over the eight warps' partials, the arithmetic of the two mmvf_warp_sums of the original (its zero lanes included).
// x is the launch before's output: no __restrict__, so its loads stay below pdl_wait.
template <int RB>
__global__ void __launch_bounds__(256, 2) bf16_f32_mmvf_x2048_kernel(const float* x, int64_t ldx,
                                                                      const uint16_t* __restrict__ w, float* __restrict__ y,
                                                                      int64_t ldy, int n_tok, int n_out) {
    constexpr int NT = 8, PPT = 4, BS = 256, N_IN = 2048;
    pdl_wait();
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int k0 = blockIdx.y * NT;
    x += (size_t) k0 * ldx;
    y += (size_t) k0 * ldy;
    n_tok = min(n_tok - k0, NT);
    float2 in[PPT][NT];
#pragma unroll
    for (int ii = 0; ii < PPT; ++ii)
#pragma unroll
        for (int k = 0; k < NT; ++k)
            in[ii][k] = k < n_tok ? reinterpret_cast<const float2*>(x + (size_t) k * ldx)[t + ii * BS] : make_float2(0.f, 0.f);
    __shared__ float partials[2][32][9];   // [group parity][item][warp], a row of nine: no bank conflicts either way
    const int rbase = blockIdx.x * RB;
#pragma unroll 1
    for (int g = 0; g < RB / 4; ++g) {
        const int r0 = rbase + g * 4;
        float acc[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) acc[i] = 0.0f;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r0 + r >= n_out) break;
            uint32_t wd[PPT];
#pragma unroll
            for (int ii = 0; ii < PPT; ++ii) wd[ii] = reinterpret_cast<const uint32_t*>(w + (size_t) (r0 + r) * N_IN)[t + ii * BS];
#pragma unroll
            for (int ii = 0; ii < PPT; ++ii) {
                const float w0 = f32_from_bf16((uint16_t) wd[ii]), w1 = f32_from_bf16((uint16_t) (wd[ii] >> 16));
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    acc[r * NT + k] = __fmaf_rn(w0, in[ii][k].x, acc[r * NT + k]);
                    acc[r * NT + k] = __fmaf_rn(w1, in[ii][k].y, acc[r * NT + k]);
                }
            }
        }
        float* const pb = &partials[g & 1][0][0];
        pb[lane * 9 + warp] = mmvf_reduce_scatter<32>(acc, lane);   // lane l: item l's total over this warp
        __syncthreads();
        if (warp == 0) {
            // the original's second warp sum over partials[0..31] (warps 0..7, then zeros): each of the first eight is
            // added to a zero first, then the xor tree 4, 2, 1
            float q[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) q[i] = pb[lane * 9 + i] + 0.0f;
            const float e = ((q[0] + q[4]) + (q[2] + q[6])) + ((q[1] + q[5]) + (q[3] + q[7]));
            const int r = lane >> 3, k = lane & 7;
            if (k < n_tok && r0 + r < n_out) y[(size_t) k * ldy + r0 + r] = e;
        }
    }
}

// Same x-stationary 2048-column tile as bf16_f32_mmvf_x2048_kernel for two weights sharing x:
// blocks [0, b0_count) cover (w0, y0, n0) and blocks [b0_count, b0_count + b1_count) cover (w1, y1, n1), so no block
// ever straddles the boundary and the inner loop has no per-row branch.
template <int RB>
__global__ void __launch_bounds__(256, 2) bf16_f32_mmvf_pair_x2048_kernel(const float* x, int64_t ldx,
                                                                           const uint16_t* __restrict__ w0,
                                                                           float* __restrict__ y0, int64_t ldy0, int n0,
                                                                           const uint16_t* __restrict__ w1,
                                                                           float* __restrict__ y1, int64_t ldy1, int n1,
                                                                           int b0_count, int n_tok) {
    constexpr int NT = 8, PPT = 4, BS = 256, N_IN = 2048;
    pdl_wait();
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int k0 = blockIdx.y * NT;
    const bool hi = (int) blockIdx.x >= b0_count;
    const uint16_t* const __restrict__ w = hi ? w1 : w0;
    const int64_t ldy = hi ? ldy1 : ldy0;
    float* const __restrict__ y = (hi ? y1 : y0) + (size_t) k0 * ldy;
    const int rbase = (hi ? (int) blockIdx.x - b0_count : (int) blockIdx.x) * RB;
    const int n_out = hi ? n1 : n0;
    x += (size_t) k0 * ldx;
    n_tok = min(n_tok - k0, NT);
    float2 in[PPT][NT];
#pragma unroll
    for (int ii = 0; ii < PPT; ++ii)
#pragma unroll
        for (int k = 0; k < NT; ++k)
            in[ii][k] = k < n_tok ? reinterpret_cast<const float2*>(x + (size_t) k * ldx)[t + ii * BS] : make_float2(0.f, 0.f);
    __shared__ float partials[2][32][9];
#pragma unroll 1
    for (int g = 0; g < RB / 4; ++g) {
        const int r0 = rbase + g * 4;
        if (r0 >= n_out) break;
        float acc[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) acc[i] = 0.0f;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r0 + r >= n_out) break;
            uint32_t wd[PPT];
#pragma unroll
            for (int ii = 0; ii < PPT; ++ii) wd[ii] = reinterpret_cast<const uint32_t*>(w + (size_t) (r0 + r) * N_IN)[t + ii * BS];
#pragma unroll
            for (int ii = 0; ii < PPT; ++ii) {
                const float a = f32_from_bf16((uint16_t) wd[ii]), b = f32_from_bf16((uint16_t) (wd[ii] >> 16));
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    acc[r * NT + k] = __fmaf_rn(a, in[ii][k].x, acc[r * NT + k]);
                    acc[r * NT + k] = __fmaf_rn(b, in[ii][k].y, acc[r * NT + k]);
                }
            }
        }
        float* const pb = &partials[g & 1][0][0];
        pb[lane * 9 + warp] = mmvf_reduce_scatter<32>(acc, lane);
        __syncthreads();
        if (warp == 0) {
            float q[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) q[i] = pb[lane * 9 + i] + 0.0f;
            const float e = ((q[0] + q[4]) + (q[2] + q[6])) + ((q[1] + q[5]) + (q[3] + q[7]));
            const int r = lane >> 3, k = lane & 7;
            if (k < n_tok && r0 + r < n_out) y[(size_t) k * ldy + r0 + r] = e;
        }
    }
}

// mmvf_pair_block as a launch of its own
template <int BLOCK_SIZE, int NT, int R>
__global__ void bf16_f32_mmvf_pair_kernel(const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w0,
                                         float* __restrict__ y0, int64_t ldy0, int n0, const uint16_t* __restrict__ w1,
                                         float* __restrict__ y1, int64_t ldy1, int n1, int n_in, int n_tok) {
    mmvf_pair_block<BLOCK_SIZE, NT, R>(x, ldx, w0, y0, ldy0, n0, w1, y1, ldy1, n1, n_in, n_tok);
}

// mmvf_inflight_block as a launch of its own
template <int BS, int PPT, int NT, int R>
__global__ void __launch_bounds__(BS, NT * PPT > 24 ? 1 : 2)
    bf16_f32_mmvf_xs_kernel(const float* x, int64_t ldx, const uint16_t* __restrict__ w0, float* __restrict__ y0,
                            int64_t ldy0, int n0, const uint16_t* __restrict__ w1, float* __restrict__ y1, int64_t ldy1,
                            int n1, int b0_count, int n_tok) {
    mmvf_inflight_block<BS, PPT, NT, R>(x, ldx, w0, y0, ldy0, n0, w1, y1, ldy1, n1, b0_count, n_tok);
}

int sm_count() {
    static int sms[64] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return 1;
    if (sms[dev] == 0) {
        int v = 0;
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);
        sms[dev] = v > 0 ? v : 1;
    }
    return sms[dev];
}

// bf16_f32_mmvf_xs_kernel for n_in 384, 768, 3072 (gfx1201: 2560 too) and a window of up to 32 tokens (false: another shape, or x/w not
// aligned for its pair loads). Tile width NT and rows a block R: one token a row a block; few rows (<= sm_count):
// two-token tiles of four rows, more blocks for the same x; then wider tiles as the rows grow, and nine tokens as one
// tile where a second tile would read the weights again.
#if defined(BASALT_HIP)
constexpr bool kInflight2560 = true;
#else
constexpr bool kInflight2560 = false;   // measured on gfx1201 only
#endif

bool mmvf_xs(const float* x, int64_t ldx, const uint16_t* w0, float* y0, int64_t ldy0, int n0, const uint16_t* w1,
             float* y1, int64_t ldy1, int n1, int64_t n_in, int n_tok, cudaStream_t st) {
    if ((n_in != 384 && n_in != 768 && n_in != 3072 && (n_in != 2560 || !kInflight2560)) || n_tok < 1 || n_tok > 32 || (ldx & 1) != 0 || !x || !w0 || !y0 ||
        !w1 || !y1 || (reinterpret_cast<uintptr_t>(x) & 7u) != 0 || (reinterpret_cast<uintptr_t>(w0) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(w1) & 3u) != 0)
        return false;
    using Fn = void (*)(const float*, int64_t, const uint16_t*, float*, int64_t, int, const uint16_t*, float*, int64_t,
                        int, int, int);
    Fn fn = nullptr;
    int nt = 1, r = 1;
#define XS(BS, PPT, NT_, R_) (fn = bf16_f32_mmvf_xs_kernel<BS, PPT, NT_, R_>, nt = NT_, r = R_)
    if (n_in == 384) {
        if (n_tok == 1) XS(192, 1, 1, 8);
        else if (n_tok == 2) XS(192, 1, 2, 8);
        else if (n_tok <= 4) XS(192, 1, 4, 8);
        else if (n_tok == 9) XS(192, 1, 9, 3);
        else XS(192, 1, 8, 4);
    } else if (n_in == 768) {
        if (n_tok == 1) XS(192, 2, 1, 8);
        else if (n_tok == 2) XS(192, 2, 2, 8);
        else if (n_tok <= 4) XS(192, 2, 4, 4);
        else if (n_tok == 9) XS(192, 2, 9, 3);
        else XS(192, 2, 8, 4);
    } else if (n_in == 2560) {   // a few tokens and rows a block: 32 sums at once slow gfx1201 fourfold
        if (n_tok == 1) XS(256, 5, 1, 4);
        else if (n_tok <= 4) XS(256, 5, 2, 4);
        else XS(256, 5, 4, 2);
    } else {
        const int n_out = n0 + n1, sms = sm_count();
        if (n_tok == 1) XS(256, 6, 1, 1);
        else if (n_tok == 2) XS(256, 6, 2, 2);
        else if (n_out <= sms) XS(256, 6, 2, 4);
        else if (n_out <= 4 * sms) {
            if (n_tok <= 4) XS(256, 6, 4, 4);
            else if (n_tok <= 8) XS(256, 6, 4, 8);
            else XS(256, 6, 5, 6);
        } else if (n_tok <= 4) XS(256, 6, 4, 2);
        else if (n_tok == 9) XS(256, 6, 9, 3);
        else XS(256, 6, 8, 2);
    }
#undef XS
    const int b0 = (n0 + r - 1) / r, b1 = (n1 + r - 1) / r;
    launch_pdl(fn, dim3((unsigned) (b0 + b1), (unsigned) ((n_tok + nt - 1) / nt)), dim3(n_in >= 2560 ? 256 : 192), 0, st,
               x, ldx, w0, y0, ldy0, n0, n1 > 0 ? w1 : w0, n1 > 0 ? y1 : y0, n1 > 0 ? ldy1 : ldy0, n1, b0, n_tok);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf xs launch: ") + cudaGetErrorString(e));
    return true;
}

}  // namespace

void bf16_gemv_fp32_mmvf_multi(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                               int64_t n_in, int64_t n_out, int n_tok, void* stream) {
    if (n_out > 0 && n_out <= std::numeric_limits<int>::max() &&
        mmvf_xs(x, ldx, w, y, ldy, (int) n_out, w, y, ldy, 0, n_in, n_tok, (cudaStream_t) stream))
        return;
    if (n_tok == 1 && ldy >= n_out) { bf16_gemv_fp32_mmvf(x, w, y, n_in, n_out, stream); return; }
    if (n_tok < 1 || n_in <= 0 || (n_in & 1) != 0 || n_out <= 0 || (ldx & 1) != 0 || x == nullptr ||
        w == nullptr || y == nullptr || (reinterpret_cast<uintptr_t>(x) & 7u) != 0)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf_multi: even n_in/ldx, aligned pointers");
    const cudaStream_t st = (cudaStream_t) stream;
    // a window wider than one tile: tiles of 8 tokens side by side, two or four weight rows a block (each activation
    // row read once per block)
    const unsigned tiles = (unsigned) ((n_tok + 7) / 8);
    const int rows = tiles >= 4 ? 4 : 2;   // a window of up to 16 tokens: two weight rows a block, so a block reads each activation row once for both
    if (tiles >= 2 && n_in == 2048 && mmvf_block_size(n_in) == 256) {
        // one block a tile of eight tokens and RB weight rows (2 blocks/SM -> wave = 2 * sm_count):
        // pick the smallest RB that keeps the grid to one wave, else RB = 32
        const int64_t wave = 2 * (int64_t) sm_count();
        const int rb = ((n_out + 7) / 8) * (int64_t) tiles <= wave ? 8
                     : ((n_out + 15) / 16) * (int64_t) tiles <= wave ? 16 : 32;
        const dim3 g2((unsigned) ((n_out + rb - 1) / rb), tiles);
        if (rb == 32) launch_pdl(bf16_f32_mmvf_x2048_kernel<32>, g2, dim3(256), 0, st, x, ldx, w, y, ldy, n_tok, (int) n_out);
        else if (rb == 16) launch_pdl(bf16_f32_mmvf_x2048_kernel<16>, g2, dim3(256), 0, st, x, ldx, w, y, ldy, n_tok, (int) n_out);
        else launch_pdl(bf16_f32_mmvf_x2048_kernel<8>, g2, dim3(256), 0, st, x, ldx, w, y, ldy, n_tok, (int) n_out);
        const cudaError_t r2 = cudaGetLastError();
        if (r2 != cudaSuccess)
            throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_multi launch: ") + cudaGetErrorString(r2));
        return;
    }
    const dim3 grid((unsigned) ((n_out + rows - 1) / rows), tiles);
#define MMVF_M(N) case N: \
    if (tiles >= 4) launch_pdl(bf16_f32_mmvf_multi_kernel<N, 8, 4>, grid, dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, \
                               n_tok, (int) n_out); \
    else if (tiles > 1) launch_pdl(bf16_f32_mmvf_multi_kernel<N, 8, 2>, grid, dim3(N), 0, st, x, ldx, w, y, ldy, \
                                   (int) n_in, n_tok, (int) n_out); \
    else if (n_tok <= 4) launch_pdl(bf16_f32_mmvf_multi_kernel<N, 4, 2>, grid, dim3(N), 0, st, x, ldx, w, y, ldy, \
                                    (int) n_in, n_tok, (int) n_out); \
    else launch_pdl(bf16_f32_mmvf_multi_kernel<N, 8, 2>, grid, dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, \
                    (int) n_out); \
    break
    // The latent projections have complete pairs of output rows. Keep the single-token
    // reduction geometry and specialize the longer dot only on a full token tile.
    if (n_tok == 4 && n_in == 3072 && n_out == 768 && mmvf_block_size(n_in) == 256)
        launch_pdl(bf16_f32_mmvf_multi_kernel<256, 4, 2, 6, true>, grid, dim3(256), 0, st, x, ldx, w, y, ldy,
                   3072, n_tok, (int) n_out);
    else if (n_tok <= 4 && n_in == 768 && n_out == 3072 && mmvf_block_size(n_in) == 192)
        launch_pdl(bf16_f32_mmvf_multi_kernel<192, 4, 2, 2>, grid, dim3(192), 0, st, x, ldx, w, y, ldy, 768, n_tok, (int) n_out);
    else switch (mmvf_block_size(n_in)) {
        MMVF_M(32); MMVF_M(64); MMVF_M(96); MMVF_M(128);
        MMVF_M(160); MMVF_M(192); MMVF_M(224); MMVF_M(256);
    }
#undef MMVF_M
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_multi launch: ") + cudaGetErrorString(result));
}

void bf16_gemv_fp32_mmvf(const float* x, const uint16_t* w, float* y,
                         int64_t n_in, int64_t n_out, void* stream) {
    if (n_in <= 0 || (n_in & 1) != 0 || n_in > std::numeric_limits<int>::max() ||
        n_out <= 0 || n_out > std::numeric_limits<int>::max())
        throw std::invalid_argument("bf16_gemv_fp32_mmvf: require positive even n_in and positive n_out <= INT_MAX");
    if (x == nullptr || w == nullptr || y == nullptr ||
        (reinterpret_cast<uintptr_t>(x) & 7u) != 0 ||
        (reinterpret_cast<uintptr_t>(w) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(y) & 3u) != 0)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf: null or misaligned pointer");
    const cudaStream_t st = (cudaStream_t) stream;
#define MMVF_CASE(N) case N: \
    launch_pdl(bf16_f32_mmvf_kernel<N>, dim3((unsigned) n_out), dim3(N), 0, st, x, w, y, (int) n_in); break
    switch (mmvf_block_size(n_in)) {
        MMVF_CASE(32);
        MMVF_CASE(64);
        MMVF_CASE(96);
        MMVF_CASE(128);
        MMVF_CASE(160);
        MMVF_CASE(192);
        MMVF_CASE(224);
        MMVF_CASE(256);
    }
#undef MMVF_CASE
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf launch: ") + cudaGetErrorString(result));
}



void bf16_gemv_fp32_mmvf_cols(const float* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out, int ncols,
                              void* stream) {
    // columns contiguous: the existing multi-row kernel (weight read once, each output bitwise its one-row call),
    // up to 8 rows per launch
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = ncols - c0 < 8 ? ncols - c0 : 8;
        if (nc == 1) bf16_gemv_fp32_mmvf(x + (size_t) c0 * n_in, w, y + (size_t) c0 * n_out, n_in, n_out, stream);
        else bf16_gemv_fp32_mmvf_multi(x + (size_t) c0 * n_in, n_in, w, y + (size_t) c0 * n_out, n_out, n_in, n_out, nc,
                                       stream);
    }
}

void bf16_gemv_fp32_mmvf_pair(const float* x, int64_t ldx, const uint16_t* w0, float* y0, int64_t ldy0, int64_t n0,
                              const uint16_t* w1, float* y1, int64_t ldy1, int64_t n1, int64_t n_in, int n_tok,
                              void* stream) {
    if (n_tok < 1 || n_in <= 0 || (n_in & 1) != 0 || n0 < 1 || n1 < 1 || n0 + n1 > std::numeric_limits<int>::max() ||
        (ldx & 1) != 0 || !x || !w0 || !w1 || !y0 || !y1 || (reinterpret_cast<uintptr_t>(x) & 7u) != 0 ||
        (reinterpret_cast<uintptr_t>(w0) & 3u) != 0 || (reinterpret_cast<uintptr_t>(w1) & 3u) != 0)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf_pair: even n_in/ldx, aligned pointers, rows in both");
    const cudaStream_t st = (cudaStream_t) stream;
    if (mmvf_xs(x, ldx, w0, y0, ldy0, (int) n0, w1, y1, ldy1, (int) n1, n_in, n_tok, st)) return;
    const int n_out = (int) (n0 + n1);
    const unsigned tiles = (unsigned) ((n_tok + 7) / 8);
    if (tiles >= 2 && n_in == 2048 && mmvf_block_size(n_in) == 256) {
        const int64_t wave = 2 * (int64_t) sm_count();
        auto pair_blocks = [&](int rb) -> int64_t {
            return ((n0 + rb - 1) / rb + (n1 + rb - 1) / rb) * (int64_t) tiles;
        };
        const int rb = pair_blocks(8) <= wave ? 8 : pair_blocks(16) <= wave ? 16 : 32;
        const int b0_count = (int) ((n0 + rb - 1) / rb);
        const int b1_count = (int) ((n1 + rb - 1) / rb);
        const dim3 g2((unsigned) (b0_count + b1_count), tiles);
        if (rb == 32)
            launch_pdl(bf16_f32_mmvf_pair_x2048_kernel<32>, g2, dim3(256), 0, st, x, ldx, w0, y0, ldy0, (int) n0,
                       w1, y1, ldy1, (int) n1, b0_count, n_tok);
        else if (rb == 16)
            launch_pdl(bf16_f32_mmvf_pair_x2048_kernel<16>, g2, dim3(256), 0, st, x, ldx, w0, y0, ldy0, (int) n0,
                       w1, y1, ldy1, (int) n1, b0_count, n_tok);
        else
            launch_pdl(bf16_f32_mmvf_pair_x2048_kernel<8>, g2, dim3(256), 0, st, x, ldx, w0, y0, ldy0, (int) n0,
                       w1, y1, ldy1, (int) n1, b0_count, n_tok);
        const cudaError_t r2 = cudaGetLastError();
        if (r2 != cudaSuccess)
            throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_pair launch: ") + cudaGetErrorString(r2));
        return;
    }
    // one tile: as few rows a block as keep the launch to one wave; wider windows: the multi kernel's choice
    const int sms = sm_count();
    const int rows = tiles >= 4 ? 4 : tiles > 1 ? 2 : n_out <= sms ? 1 : n_out <= 2 * sms ? 2 : 4;
    const dim3 grid((unsigned) ((n_out + rows - 1) / rows), tiles);
    const int ni = (int) n_in, n0i = (int) n0, n1i = (int) n1;
#define MMVF_P(N, NT, R) launch_pdl(bf16_f32_mmvf_pair_kernel<N, NT, R>, grid, dim3(N), 0, st, x, ldx, w0, y0, ldy0, n0i, \
                                    w1, y1, ldy1, n1i, ni, n_tok)
#define MMVF_PR(N, NT) \
    if (rows == 4) MMVF_P(N, NT, 4); \
    else if (rows == 2) MMVF_P(N, NT, 2); \
    else MMVF_P(N, NT, 1);
#define MMVF_PC(N) case N: \
    if (n_tok == 1) { MMVF_PR(N, 1) } \
    else if (n_tok <= 4) { MMVF_PR(N, 4) } \
    else { MMVF_PR(N, 8) } \
    break
    switch (mmvf_block_size(n_in)) {
        MMVF_PC(32); MMVF_PC(64); MMVF_PC(96); MMVF_PC(128);
        MMVF_PC(160); MMVF_PC(192); MMVF_PC(224); MMVF_PC(256);
    }
#undef MMVF_PC
#undef MMVF_PR
#undef MMVF_P
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_pair launch: ") + cudaGetErrorString(result));
}

}  // namespace basalt::kernels
