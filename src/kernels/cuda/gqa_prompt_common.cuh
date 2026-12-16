// src/kernels/cuda/gqa_prompt_common.cuh - what the prompt kernels of gqa_attn.cu share: the unsigned mma, the packing
// and copy helpers, the exponential and the warp and quad reductions.
#pragma once

#include "gqa_common.cuh"
#include "gqa_mma.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {
namespace {

__device__ __forceinline__ void mma16832_u8s8(int (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                              unsigned b1) {
#if defined(BASALT_HIP)
    do { int _d[4]; basalt_mma_m16n8k32_u8s8(_d, (a0), (a1), (a2), (a3), (b0), (b1), (c[0]), (c[1]), (c[2]), (c[3])); (c[0]) = _d[0]; (c[1]) = _d[1]; (c[2]) = _d[2]; (c[3]) = _d[3]; } while (0);
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ unsigned pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
#if defined(BASALT_HIP)
    basalt_cp_async_zfill<16>(const_cast<void*>(basalt_lds_ptr(static_cast<unsigned>((smem_u32(dst))))), (src), static_cast<int>((ok ? 16 : 0)));
#else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(ok ? 16 : 0));
#endif
}
__device__ __forceinline__ void cp8(void* dst, const void* src, bool ok) {
#if defined(BASALT_HIP)
    basalt_cp_async_zfill<8>(const_cast<void*>(basalt_lds_ptr(static_cast<unsigned>((smem_u32(dst))))), (src), static_cast<int>((ok ? 8 : 0)));
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(ok ? 8 : 0));
#endif
}
__device__ __forceinline__ float h2f(uint16_t u) { return __half2float(__ushort_as_half(u)); }
__device__ __forceinline__ float ex2(float x) {   // 2^x, -inf -> 0
    float y;
#if defined(BASALT_HIP)
    (y) = __builtin_amdgcn_exp2f((x));
#else
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
#endif
    return y;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

}  // namespace
}  // namespace basalt::kernels
