// Adapted from topk-moe.cu/common.cuh in llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d; finite F32, 512-expert/10-output path.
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
// One token's expert pick by one warp, shared by native_router.cu's kernels and router_plan.cu.
#pragma once
#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace basalt::kernels {
namespace {
__device__ __forceinline__ float route_warp_sum(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value += __shfl_xor_sync(0xffffffffu, value, mask, 32);
    return value;
}
__device__ __forceinline__ float route_warp_max(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, mask, 32));
    return value;
}
// a float's bits as an unsigned key in the floats' order
__device__ __forceinline__ uint32_t ordered_bits(float v) {
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) != 0 ? ~b : (b | 0x80000000u);
}
// the float of ordered_bits' key
__device__ __forceinline__ float ordered_float(uint32_t k) { return __uint_as_float((k & 0x80000000u) != 0 ? k ^ 0x80000000u : ~k); }
// REG = experts / 32 (16: 512 experts, 8: 256), KT = experts picked
// one token's selection by one warp (`lane` its lane)
template <int REG, int KT, bool NORM>
__device__ __forceinline__ int route_row(const float* __restrict__ logits, int32_t* __restrict__ ids,
                                         float* __restrict__ weights, int lane) {
    float values[REG];
#pragma unroll
    for (int i = 0; i < REG; ++i) values[i] = logits[lane + i * 32];
    __syncwarp();
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < REG; ++i) maximum = max(maximum, values[i]);
    // the warp's largest logit as one integer reduction over the ordered bits (a lane's maximum is never a NaN; +0 and -0
    // subtract alike below)
    maximum = ordered_float(__reduce_max_sync(0xffffffffu, ordered_bits(maximum)));
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < REG; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / route_warp_sum(sum);
    // the lane's experts sorted once, largest probability first and the lower expert first on a tie: a key holds the
    // value's ordered bits over the expert's complement, so the picks below only pop the winning lane's head
    unsigned long long key[REG];
#pragma unroll
    for (int i = 0; i < REG; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
        key[i] = (unsigned long long) ordered_bits(values[i]) << 32 | (uint32_t) ~(lane + i * 32);
    }
#pragma unroll
    for (int k = 2; k <= REG; k <<= 1) {
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
#pragma unroll
            for (int i = 0; i < REG; ++i) {
                const int l = i ^ j;
                if (l > i) {
                    const unsigned long long a = key[i], b = key[l];
                    const bool swap = (i & k) == 0 ? a < b : a > b;
                    key[i] = swap ? b : a;
                    key[l] = swap ? a : b;
                }
            }
        }
    }
    float selected = 0.0f, selected_sum = 0.0f;
    int mine = 0;   // lane < KT: the expert of rank `lane`
    for (int rank = 0; rank < KT; ++rank) {
        // the warp's largest value, the lowest expert on a tie: two integer reductions on the heads' ordered bits (a value
        // here is a softmax probability or -FLT_MAX, never a NaN or a denormal, so the bits order as the floats)
        const uint32_t head = (uint32_t) (key[0] >> 32);
        const uint32_t top = __reduce_max_sync(0xffffffffu, head);
        const int expert = (int) __reduce_min_sync(0xffffffffu, head == top ? ~(uint32_t) key[0] : 0xffffffffu);
        const float best = ordered_float(top);
        if ((expert & 31) == lane) {
#pragma unroll
            for (int i = 0; i + 1 < REG; ++i) key[i] = key[i + 1];
            key[REG - 1] = 0ull;   // below every value: a drained lane never wins
            ids[rank] = expert;
            // Deliberately accumulate by WINNING EXPERT lane, not output rank.
            // Multiple selected experts in one lane add in selection order.
            selected_sum += best;
        }
        if (rank == lane) { selected = best; mine = expert; }
    }
    selected_sum = max(route_warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < KT) weights[lane] = NORM ? selected * inverse_selected_sum : selected;   // !NORM: the softmax probabilities as they are
    return mine;
}
}  // namespace
}  // namespace basalt::kernels
