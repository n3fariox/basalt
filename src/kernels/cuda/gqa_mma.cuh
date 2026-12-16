// src/kernels/cuda/gqa_mma.cuh - the tensor-core helpers of gqa_attn.cu: shared-memory addresses, ldmatrix and the
// mma wrappers.
#pragma once

#include <cuda_runtime.h>

namespace basalt::kernels {
namespace {

// ---------------------------------------------------------------- prompt: shared helpers
__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm_x2(unsigned& r0, unsigned& r1, const void* p) {
#if defined(BASALT_HIP)
    do { uint32_t _r[2]; basalt_ldmatrix_b16_lds<2, false>(_r, static_cast<unsigned>((smem_u32(p)))); (r0) = _r[0]; (r1) = _r[1]; } while (0);
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(smem_u32(p)));
#endif
}
__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
#if defined(BASALT_HIP)
    do { uint32_t _r[4]; basalt_ldmatrix_b16_lds<4, false>(_r, static_cast<unsigned>((smem_u32(p)))); (r0) = _r[0]; (r1) = _r[1]; (r2) = _r[2]; (r3) = _r[3]; } while (0);
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
#endif
}
__device__ __forceinline__ void ldsm_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
#if defined(BASALT_HIP)
    do { uint32_t _r[4]; basalt_ldmatrix_b16_lds<4, true>(_r, static_cast<unsigned>((smem_u32(p)))); (r0) = _r[0]; (r1) = _r[1]; (r2) = _r[2]; (r3) = _r[3]; } while (0);
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
#endif
}
__device__ __forceinline__ void mma16816(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
#if defined(BASALT_HIP)
    do { float _d[4]; basalt_mma_m16n8k16_f16(_d, (a0), (a1), (a2), (a3), (b0), (b1), (c[0]), (c[1]), (c[2]), (c[3])); (c[0]) = _d[0]; (c[1]) = _d[1]; (c[2]) = _d[2]; (c[3]) = _d[3]; } while (0);
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ void mma16816_h(unsigned (&c)[2], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                           unsigned b1) {
#if defined(BASALT_HIP)
    do { uint32_t _d[2]; basalt_mma_m16n8k16_f16f16(_d, (a0), (a1), (a2), (a3), (b0), (b1), (c[0]), (c[1])); (c[0]) = _d[0]; (c[1]) = _d[1]; } while (0);
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ void mma16832_s8(int (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                            unsigned b1) {
#if defined(BASALT_HIP)
    do { int _d[4]; basalt_mma_m16n8k32_s8(_d, (a0), (a1), (a2), (a3), (b0), (b1), (c[0]), (c[1]), (c[2]), (c[3])); (c[0]) = _d[0]; (c[1]) = _d[1]; (c[2]) = _d[2]; (c[3]) = _d[3]; } while (0);
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void ldsm_x2_t(unsigned& r0, unsigned& r1, const void* p) {
#if defined(BASALT_HIP)
    do { uint32_t _r[2]; basalt_ldmatrix_b16_lds<2, true>(_r, static_cast<unsigned>((smem_u32(p)))); (r0) = _r[0]; (r1) = _r[1]; } while (0);
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(smem_u32(p)));
#endif
}

}  // namespace
}  // namespace basalt::kernels
