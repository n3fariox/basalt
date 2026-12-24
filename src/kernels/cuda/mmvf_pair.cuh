// src/kernels/cuda/mmvf_pair.cuh - the BF16 matrix-vector products' block reduction and the two-matrix block, shared by
// native_bf16.cu and the router kernel that also picks and plans (router_plan.cu).
#pragma once
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_runtime.h>
#include <cstdint>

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
__device__ __forceinline__ float mmvf_warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    return value;
}


// P (a power of two, at most 32) items a lane, each summed over the warp by mmvf_warp_sum's xor tree: the tree's first steps run
// per item while the items outnumber the lanes' halves, then every step halves the items (each lane keeps one half, sends the
// other to its xor partner, and adds what comes back), a shuffle an item instead of five.  Every sum adds the same two partial
// values in the same tree, so each item is bit-identical to mmvf_warp_sum's.  Lane l ends with item (l & (P - 1)).
template <int P>
__device__ __forceinline__ float mmvf_warp_scatter(float (&a)[P]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int off = 16; off >= P; off >>= 1)
#pragma unroll
        for (int i = 0; i < P; ++i) a[i] += __shfl_xor_sync(0xffffffffu, a[i], off, 32);
#pragma unroll
    for (int half = P / 2; half >= 1; half >>= 1) {
        const bool up = (lane & half) != 0;
#pragma unroll
        for (int i = 0; i < half; ++i) {
            const float mine = up ? a[i + half] : a[i];
            const float other = up ? a[i] : a[i + half];
            a[i] = mine + __shfl_xor_sync(0xffffffffu, other, half, 32);
        }
    }
    return a[0];
}

// Reduce one warp's contribution per item. An odd stride puts adjacent items in
// different banks. The final warp supplies the unused lanes' zeros in registers.
template <int Block, int P>
__device__ __forceinline__ float mmvf_block_scatter(float (&values)[P]) {
    static_assert(P <= 32 && (P & (P - 1)) == 0, "the items of a block reduce as one warp's scatter");
    float sum = mmvf_warp_scatter<P>(values);
    if constexpr (Block > 32) {
        constexpr int warps = Block / 32;
        __shared__ float partial[P][warps | 1];
        const int t = threadIdx.x, lane = t & 31;
        if (lane < P) partial[lane][t >> 5] = sum;
        __syncthreads();
        if (t < P) {
            // Each lane adds one item's warp sums. The first two XOR stages
            // pair each of the at most eight warps with zero.
            static_assert(warps <= 8);
            float q[8] = {};
#pragma unroll
            for (int i = 0; i < warps; ++i) q[i] = partial[t][i] + 0.f;
            sum = ((q[0] + q[4]) + (q[2] + q[6])) + ((q[1] + q[5]) + (q[3] + q[7]));
        }
    }
    return sum;
}

// bf16_f32_mmvf_multi_kernel over two matrices of the same input width as one: rows [0, n0) are w0's into y0, rows
// [n0, n0 + n1) w1's into y1, R rows a block.  Each (row, token) keeps the single-row kernel's order exactly, so every
// output is bit-identical to its own bf16_f32_mmvf_kernel launch.
template <int BLOCK_SIZE, int NT, int R>
__device__ __forceinline__ void mmvf_pair_block(const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w0,
                                         float* __restrict__ y0, int64_t ldy0, int n0, const uint16_t* __restrict__ w1,
                                         float* __restrict__ y1, int64_t ldy1, int n1, int n_in, int n_tok) {
    const int t = threadIdx.x;
    const int r0 = blockIdx.x * R, k0 = blockIdx.y * NT;
    x += (size_t) k0 * ldx;
    n_tok = min(n_tok - k0, NT);
    const int n_out = n0 + n1;
    const uint32_t* wr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int g = min(r0 + r, n_out - 1);
        wr[r] = reinterpret_cast<const uint32_t*>(g < n0 ? w0 + (size_t) g * n_in : w1 + (size_t) (g - n0) * n_in);
    }
    // the weights are constant data: each row's first pair is staged and the rest are pulled into L2 before pdl_wait, so
    // the rows' bytes arrive during the previous kernel's tail
    const int npairs = n_in / 2;
    uint32_t first_weight[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        first_weight[r] = t < npairs ? wr[r][t] : 0u;
        for (int pair = t + BLOCK_SIZE; pair < npairs; pair += BLOCK_SIZE)
#if defined(BASALT_HIP)
            basalt_prefetch_l2((wr[r] + pair));
#else
            asm volatile("prefetch.global.L2 [%0];" ::"l"(wr[r] + pair));
#endif
    }
    pdl_wait();
    float acc[R][NT];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int k = 0; k < NT; ++k) acc[r][k] = 0.0f;
    for (int pair = t; pair < npairs; pair += BLOCK_SIZE) {
        float2 in[NT];
#pragma unroll
        for (int k = 0; k < NT; ++k)
            in[k] = k < n_tok ? reinterpret_cast<const float2*>(x + (size_t) k * ldx)[pair] : make_float2(0.f, 0.f);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r0 + r >= n_out) break;
            const uint32_t weight = pair == t ? first_weight[r] : wr[r][pair];
            const float a = f32_from_bf16((uint16_t) weight), b = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                acc[r][k] = __fmaf_rn(a, in[k].x, acc[r][k]);
                acc[r][k] = __fmaf_rn(b, in[k].y, acc[r][k]);
            }
        }
    }
    constexpr int P = R * NT;
    float* flat = &acc[0][0];
    const float sum = mmvf_block_scatter<BLOCK_SIZE, P>(*reinterpret_cast<float(*)[P]>(flat));
    if (t < P) {
        const int r = t / NT, k = t % NT;
        const int g = r0 + r;
        if (g < n_out && k < n_tok) {
            if (g < n0) y0[(size_t) (k0 + k) * ldy0 + g] = sum;
            else y1[(size_t) (k0 + k) * ldy1 + (g - n0)] = sum;
        }
    }
}

// A warp's P values summed over its 32 lanes as a reduce-scatter: lane l ends with the total of value index (l >> (5 -
// log2 P)), each total the same tree as the full butterfly of mmvf_warp_sum (pairs at lane distance 16, 8, 4, 2, 1, and
// a + b is b + a), so the bits are those of P separate mmvf_warp_sums for a shuffle an item instead of five.
template <int P>
__device__ __forceinline__ float mmvf_reduce_scatter(float (&v)[P], int lane) {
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

// bf16_f32_mmvf_kernel<BS> for n_in == 2 BS PPT (PPT pairs a thread), bit for bit, over a window of a few tokens: a
// block holds its tile's NT activation rows and R weight rows' words in registers, every word in flight at once (a row
// past n_out reads the last row again, its sums never stored); the R NT (row, token) sums, padded to P (a power of two),
// leave the warps as one reduce-scatter (lane l: item l >> SH) and warp 0 adds the NW warps' partials in the original's
// second mmvf_warp_sum tree (its zero lanes included).  One group of rows a block avoids serializing groups on x reuse.
// Two weights sharing x as one launch: blocks [0, b0_count) cover (w0, y0, n0), the rest (w1, y1, n1).  The block's
// rows are bulk-prefetched into L2 before pdl_wait (constant data); x is the launch before's output: no __restrict__,
// its loads stay below pdl_wait.
template <int BS, int PPT, int NT, int R>
__device__ __forceinline__ void mmvf_inflight_block(const float* x, int64_t ldx, const uint16_t* __restrict__ w0, float* __restrict__ y0,
                                                    int64_t ldy0, int n0, const uint16_t* __restrict__ w1, float* __restrict__ y1,
                                                    int64_t ldy1, int n1, int b0_count, int n_tok) {
    constexpr int N_IN = 2 * BS * PPT, NW = BS / 32, S = NW + 1;
    constexpr int P = R * NT <= 1 ? 1 : R * NT <= 2 ? 2 : R * NT <= 4 ? 4 : R * NT <= 8 ? 8 : R * NT <= 16 ? 16 : 32;
    constexpr int SH = P == 32 ? 0 : P == 16 ? 1 : P == 8 ? 2 : P == 4 ? 3 : P == 2 ? 4 : 5;
    static_assert((NW == 6 || NW == 8) && R * NT <= 32, "6 or 8 warps, a warp's items");
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const bool hi = (int) blockIdx.x >= b0_count;
    const uint16_t* const __restrict__ w = hi ? w1 : w0;
    const int64_t ldy = hi ? ldy1 : ldy0;
    const int n_out = hi ? n1 : n0;
    const int r0 = (hi ? (int) blockIdx.x - b0_count : (int) blockIdx.x) * R;
    if (t == 0) {
        const uintptr_t base = reinterpret_cast<uintptr_t>(w + (size_t) r0 * N_IN);
        const uintptr_t end = reinterpret_cast<uintptr_t>(w + (size_t) min(r0 + R, n_out) * N_IN);
        const uintptr_t lo = (base + 15) & ~(uintptr_t) 15;
        const uintptr_t hi_end = end & ~(uintptr_t) 15;
        if (hi_end > lo)
#if defined(BASALT_HIP)
            basalt_prefetch_l2(reinterpret_cast<const void*>(lo));
#else
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(lo), "r"((uint32_t) (hi_end - lo)) : "memory");
#endif
    }
    pdl_wait();
    const int k0 = blockIdx.y * NT;
    float* const __restrict__ y = (hi ? y1 : y0) + (size_t) k0 * ldy;
    x += (size_t) k0 * ldx;
    n_tok = min(n_tok - k0, NT);
    float2 in[PPT][NT];
#pragma unroll
    for (int ii = 0; ii < PPT; ++ii)
#pragma unroll
        for (int k = 0; k < NT; ++k)
            in[ii][k] = k < n_tok ? reinterpret_cast<const float2*>(x + (size_t) k * ldx)[t + ii * BS] : make_float2(0.f, 0.f);
    uint32_t wd[R][PPT];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int ii = 0; ii < PPT; ++ii)
            wd[r][ii] = reinterpret_cast<const uint32_t*>(w + (size_t) min(r0 + r, n_out - 1) * N_IN)[t + ii * BS];
    float acc[P];
#pragma unroll
    for (int i = 0; i < P; ++i) acc[i] = 0.0f;
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int ii = 0; ii < PPT; ++ii) {
            const float a = f32_from_bf16((uint16_t) wd[r][ii]), b = f32_from_bf16((uint16_t) (wd[r][ii] >> 16));
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                acc[r * NT + k] = __fmaf_rn(a, in[ii][k].x, acc[r * NT + k]);
                acc[r * NT + k] = __fmaf_rn(b, in[ii][k].y, acc[r * NT + k]);
            }
        }
    __shared__ float partials[P][S];   // [item][warp], a row of NW + 1: no bank conflicts either way
    const float v = mmvf_reduce_scatter<P>(acc, lane);
    if ((lane & ((1 << SH) - 1)) == 0) partials[lane >> SH][warp] = v;
    __syncthreads();
    if (warp == 0 && lane < R * NT) {
        // the original's second warp sum over its 32 partials (warps 0..NW-1, then zeros): each partial added to a zero
        // first, then the xor tree 4, 2, 1 (with six warps the seventh and eighth are zeros, and q + 0 is q)
        float q[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) q[i] = i < NW ? partials[lane][i] + 0.0f : 0.0f;
        const float e = NW == 8 ? ((q[0] + q[4]) + (q[2] + q[6])) + ((q[1] + q[5]) + (q[3] + q[7]))
                                : ((q[0] + q[4]) + q[2]) + ((q[1] + q[5]) + q[3]);
        const int r = lane / NT, k = lane % NT;
        if (k < n_tok && r0 + r < n_out) y[(size_t) k * ldy + r0 + r] = e;
    }
}

}  // namespace
}  // namespace basalt::kernels
