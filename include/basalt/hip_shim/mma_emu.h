// include/basalt/hip_shim/mma_emu.h - wave32 emulation of the PTX mma.sync shapes the CUDA kernels use.
//
// Each function takes and returns the per-lane fragments in exactly the PTX register layout, so a CUDA call
// site swaps its asm for the call and keeps its fragment loads. Lane L is (g = L / 4, t = L % 4):
//   A (row-major, 16 rows):  a0 = (row g,   k-slot 0)  a1 = (row g+8, k-slot 0)
//                            a2 = (row g,   k-slot 1)  a3 = (row g+8, k-slot 1)   (k16 s8: slot 0 only)
//   B (col-major, 8 cols):   b0 = (col g, k-slot 0)    b1 = (col g, k-slot 1)
//   C/D:                     d0, d1 = row g, cols 2t, 2t+1;  d2, d3 = row g+8, the same cols
// and lane t' of a row group holds the t'-th packed word of every k-slot. The product reads the eight words
// of a row/column with shuffles: 16 shuffles and 32 packed dot products per call instead of one instruction.
// It is correct (integers exactly; floats up to summation order, which PTX leaves unspecified too) but slow:
// gfx12 WMMA has a different fragment layout and is the follow-up for speed.
//
// Requires a full, converged wave32 (the same precondition as mma.sync's .aligned).
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

#if defined(__HIPCC__)

namespace basalt::hip_mma {

__device__ __forceinline__ uint32_t lane_word(uint32_t v, int src) {
    return static_cast<uint32_t>(__shfl(static_cast<int>(v), src, 32));
}

__device__ __forceinline__ int dot_s8(uint32_t a, uint32_t b, int c) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, static_cast<int>(a), true, static_cast<int>(b), c, false);
#else
    int r = c;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        r += static_cast<int>(static_cast<int8_t>(a >> (8 * i))) * static_cast<int>(static_cast<int8_t>(b >> (8 * i)));
    return r;
#endif
}

__device__ __forceinline__ int dot_u8s8(uint32_t a, uint32_t b, int c) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(false, static_cast<int>(a), true, static_cast<int>(b), c, false);
#else
    int r = c;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        r += static_cast<int>((a >> (8 * i)) & 0xffu) * static_cast<int>(static_cast<int8_t>(b >> (8 * i)));
    return r;
#endif
}

__device__ __forceinline__ float dot_f16(uint32_t a, uint32_t b, float c) {
    const __half2 x = __builtin_bit_cast(__half2, a), y = __builtin_bit_cast(__half2, b);
    c = fmaf(__low2float(x), __low2float(y), c);
    return fmaf(__high2float(x), __high2float(y), c);
}

__device__ __forceinline__ float dot_bf16(uint32_t a, uint32_t b, float c) {
    c = fmaf(__uint_as_float(a << 16), __uint_as_float(b << 16), c);
    return fmaf(__uint_as_float(a & 0xffff0000u), __uint_as_float(b & 0xffff0000u), c);
}

// E4M3 (OCP fn: bias 7, no infinities, S.1111.111 NaN), decoded exactly
__device__ __forceinline__ float e4m3_value(uint32_t c) {
    const uint32_t e = (c >> 3) & 15u, m = c & 7u;
    float v;
    if (e == 0) v = static_cast<float>(m) * 0.001953125f;   // m / 8 * 2^-6
    else if (e == 15 && m == 7) v = __uint_as_float(0x7fc00000u);
    else v = __uint_as_float(((e + 120u) << 23) | (m << 20));
    return (c & 0x80u) ? -v : v;
}

__device__ __forceinline__ float dot_e4m3(uint32_t a, uint32_t b, float c) {
#pragma unroll
    for (int i = 0; i < 4; ++i) c = fmaf(e4m3_value((a >> (8 * i)) & 0xffu), e4m3_value((b >> (8 * i)) & 0xffu), c);
    return c;
}

// tf32 operands are fp32 bit patterns whose low 13 mantissa bits the hardware ignores.
__device__ __forceinline__ float dot_tf32(uint32_t a, uint32_t b, float c) {
    return fmaf(__uint_as_float(a & 0xffffe000u), __uint_as_float(b & 0xffffe000u), c);
}

// The generic core: SLOTS k-slots, each one packed word per lane of the row/column's four-lane group.
template <int SLOTS, typename Acc, typename Dot>
__device__ __forceinline__ void mma_core(Acc (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2],
                                         const Acc (&c)[4], Dot dot) {
    const int lane = static_cast<int>(threadIdx.x) & 31, g = lane >> 2, t = lane & 3;
    Acc r0 = c[0], r1 = c[1], r2 = c[2], r3 = c[3];
#pragma unroll
    for (int s = 0; s < SLOTS; ++s) {
        // every lane publishes its slot-s words; lane (g, t) gathers rows g / g+8 and columns 2t / 2t+1
        const uint32_t alo = a[s == 0 ? 0 : 2], ahi = a[s == 0 ? 1 : 3], bw = b[s];
#pragma unroll
        for (int tp = 0; tp < 4; ++tp) {
            const uint32_t rlo = lane_word(alo, g * 4 + tp), rhi = lane_word(ahi, g * 4 + tp);
            const uint32_t c0 = lane_word(bw, (2 * t) * 4 + tp), c1 = lane_word(bw, (2 * t + 1) * 4 + tp);
            r0 = dot(rlo, c0, r0);
            r1 = dot(rlo, c1, r1);
            r2 = dot(rhi, c0, r2);
            r3 = dot(rhi, c1, r3);
        }
    }
    d[0] = r0; d[1] = r1; d[2] = r2; d[3] = r3;
}

}  // namespace basalt::hip_mma

// mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
__device__ __forceinline__ void basalt_mma_m16n8k32_s8(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                                       uint32_t a3, uint32_t b0, uint32_t b1, int c0 = 0, int c1 = 0,
                                                       int c2 = 0, int c3 = 0) {
    const uint32_t a[4] = {a0, a1, a2, a3}, b[2] = {b0, b1};
    const int c[4] = {c0, c1, c2, c3};
    basalt::hip_mma::mma_core<2>(d, a, b, c, basalt::hip_mma::dot_s8);
}

// mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 (A unsigned, B signed)
__device__ __forceinline__ void basalt_mma_m16n8k32_u8s8(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                                         uint32_t a3, uint32_t b0, uint32_t b1, int c0 = 0, int c1 = 0,
                                                         int c2 = 0, int c3 = 0) {
    const uint32_t a[4] = {a0, a1, a2, a3}, b[2] = {b0, b1};
    const int c[4] = {c0, c1, c2, c3};
    basalt::hip_mma::mma_core<2>(d, a, b, c, basalt::hip_mma::dot_u8s8);
}

// mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32: the s8 fragment layout (four codes a word), the products summed
// in FP32 (the hardware's accumulation order and its intermediate precision are not reproduced)
__device__ __forceinline__ void basalt_mma_m16n8k32_e4m3(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                                         uint32_t a3, uint32_t b0, uint32_t b1, float c0, float c1,
                                                         float c2, float c3) {
    const uint32_t a[4] = {a0, a1, a2, a3}, b[2] = {b0, b1};
    const float c[4] = {c0, c1, c2, c3};
    basalt::hip_mma::mma_core<2>(d, a, b, c, basalt::hip_mma::dot_e4m3);
}

// mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32
__device__ __forceinline__ void basalt_mma_m16n8k16_s8(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0,
                                                       int c0 = 0, int c1 = 0, int c2 = 0, int c3 = 0) {
    const uint32_t a[4] = {a0, a1, 0u, 0u}, b[2] = {b0, 0u};
    const int c[4] = {c0, c1, c2, c3};
    basalt::hip_mma::mma_core<1>(d, a, b, c, basalt::hip_mma::dot_s8);
}

// mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
__device__ __forceinline__ void basalt_mma_m16n8k16_f16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                                        uint32_t a3, uint32_t b0, uint32_t b1, float c0, float c1,
                                                        float c2, float c3) {
    const uint32_t a[4] = {a0, a1, a2, a3}, b[2] = {b0, b1};
    const float c[4] = {c0, c1, c2, c3};
    basalt::hip_mma::mma_core<2>(d, a, b, c, basalt::hip_mma::dot_f16);
}

// mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16: the products summed in FP32, rounded once to each FP16 output
// (PTX leaves the f16 accumulation's internal precision unspecified). c / d: two packed half2 words per lane,
// word 0 = row g cols 2t, 2t+1; word 1 = row g+8 the same cols.
__device__ __forceinline__ void basalt_mma_m16n8k16_f16f16(uint32_t (&d)[2], uint32_t a0, uint32_t a1, uint32_t a2,
                                                           uint32_t a3, uint32_t b0, uint32_t b1, uint32_t c0,
                                                           uint32_t c1) {
    const uint32_t a[4] = {a0, a1, a2, a3}, b[2] = {b0, b1};
    const __half2 h0 = __builtin_bit_cast(__half2, c0), h1 = __builtin_bit_cast(__half2, c1);
    const float c[4] = {__low2float(h0), __high2float(h0), __low2float(h1), __high2float(h1)};
    float r[4];
    basalt::hip_mma::mma_core<2>(r, a, b, c, basalt::hip_mma::dot_f16);
    d[0] = __builtin_bit_cast(uint32_t, __floats2half2_rn(r[0], r[1]));
    d[1] = __builtin_bit_cast(uint32_t, __floats2half2_rn(r[2], r[3]));
}

// mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
__device__ __forceinline__ void basalt_mma_m16n8k16_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                                         uint32_t a3, uint32_t b0, uint32_t b1, float c0, float c1,
                                                         float c2, float c3) {
    const uint32_t a[4] = {a0, a1, a2, a3}, b[2] = {b0, b1};
    const float c[4] = {c0, c1, c2, c3};
    basalt::hip_mma::mma_core<2>(d, a, b, c, basalt::hip_mma::dot_bf16);
}

// mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
__device__ __forceinline__ void basalt_mma_m16n8k8_tf32(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                                        uint32_t a3, uint32_t b0, uint32_t b1, float c0, float c1,
                                                        float c2, float c3) {
    const uint32_t a[4] = {a0, a1, a2, a3}, b[2] = {b0, b1};
    const float c[4] = {c0, c1, c2, c3};
    basalt::hip_mma::mma_core<2>(d, a, b, c, basalt::hip_mma::dot_tf32);
}

// ldmatrix.sync.aligned.m8n8.{x1,x2,x4}[.trans].shared.b16: lanes 8i..8i+7 give the row addresses of matrix i;
// lane L receives matrix i's row L/4, 16-bit columns 2(L%4) and 2(L%4)+1 (transposed: column L/4, rows
// 2(L%4) and 2(L%4)+1). Addresses are generic pointers to shared memory.
template <int N, bool TRANS>
__device__ __forceinline__ void basalt_ldmatrix_b16(uint32_t (&r)[N], const void* row_ptr) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const uintptr_t mine = reinterpret_cast<uintptr_t>(row_ptr);
#pragma unroll
    for (int i = 0; i < N; ++i) {
        if constexpr (!TRANS) {
            const uintptr_t row = static_cast<uintptr_t>(__shfl(static_cast<unsigned long long>(mine), i * 8 + (lane >> 2), 32));
            r[i] = *reinterpret_cast<const uint32_t*>(row + 4 * (lane & 3));
        } else {
            const uintptr_t r0 = static_cast<uintptr_t>(__shfl(static_cast<unsigned long long>(mine), i * 8 + 2 * (lane & 3), 32));
            const uintptr_t r1 = static_cast<uintptr_t>(__shfl(static_cast<unsigned long long>(mine), i * 8 + 2 * (lane & 3) + 1, 32));
            const uint32_t lo = *reinterpret_cast<const uint16_t*>(r0 + 2 * (lane >> 2));
            const uint32_t hi = *reinterpret_cast<const uint16_t*>(r1 + 2 * (lane >> 2));
            r[i] = lo | (hi << 16);
        }
    }
}

// The same, from a 32-bit shared-window address (what __cvta_generic_to_shared returns and PTX takes).
__device__ __forceinline__ const void* basalt_lds_ptr(unsigned lds_address) {
    return (const void*) (__attribute__((address_space(3))) const char*) (uintptr_t) lds_address;
}
template <int N, bool TRANS>
__device__ __forceinline__ void basalt_ldmatrix_b16_lds(uint32_t (&r)[N], unsigned lds_address) {
    basalt_ldmatrix_b16<N, TRANS>(r, basalt_lds_ptr(lds_address));
}

#endif  // __HIPCC__
