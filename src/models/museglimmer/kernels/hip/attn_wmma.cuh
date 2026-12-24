// src/models/museglimmer/kernels/hip/attn_wmma.cuh - what the decode and the prompt attention share on RDNA4's WMMA (gfx12):
// the fp16 product and a cache's values as its fragments.
//
// gfx12: lane l holds row l % 16 of A and column l % 16 of B at inner index (l / 16) * 8 .. + 7, and of the result column
// l % 16 at rows (l / 16) * 8 .. + 7.
#pragma once

#include "basalt/models/museglimmer/kernels.hpp"
#include "models/museglimmer/kernels/kv_fp4.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace basalt::models::museglimmer::attn_wmma {

typedef _Float16 hf8 __attribute__((ext_vector_type(8)));
typedef float ff8 __attribute__((ext_vector_type(8)));
constexpr int HD = kHeadDim;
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

}  // namespace basalt::models::museglimmer::attn_wmma
