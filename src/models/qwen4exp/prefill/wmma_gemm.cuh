// src/models/qwen4exp/prefill/wmma_gemm.cuh - Y[t, n] = beta Y[t, n] + sum_k X[t, k] W[n, k] on RDNA4's WMMA (gfx12).
//
// X (T x K) and W (N x K) are 16-bit rows (FP16 or BF16), K contiguous; Y is FP32 with row stride ldy. A block of 256
// threads (8 waves) takes 128 tokens x 128 outputs, K in steps of 32 through LDS; each wave a 64 x 32 tile as 4 x 2
// 16x16x16 WMMAs with FP32 accumulators. The gfx12 fragments (checked on a 9070 XT): lane l holds row l % 16 of A
// (16 x 16, row-major) at k (l / 16) * 8 .. + 7, column l % 16 of B at the same k, and of D column l % 16 at rows
// (l / 16) * 8 .. + 7 - so both operands' fragments are one 16-byte read of a K-contiguous row.
// Needs K % 8 == 0 and X, W 16-byte aligned (wmma_gemm_ok); the sums' order differs from the scalar kernel's.
#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>

namespace basalt::prefill::wmma {

constexpr int kBM = 128, kBN = 128, kBK = 32, kThreads = 256, kPad = 8, kLd = kBK + kPad;

typedef _Float16 h8 __attribute__((ext_vector_type(8)));
typedef short s8 __attribute__((ext_vector_type(8)));
typedef float f8 __attribute__((ext_vector_type(8)));

inline bool wmma_gemm_ok(const void* X, const void* W, int64_t K) {
    return K % 8 == 0 && ((uintptr_t) X & 15) == 0 && ((uintptr_t) W & 15) == 0;
}

template <bool BF16>
__device__ __forceinline__ f8 mma(uint4 a, uint4 b, f8 c) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    if constexpr (BF16)
        return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(s8, a), __builtin_bit_cast(s8, b), c);
    else
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(h8, a), __builtin_bit_cast(h8, b), c);
#else
    (void) a; (void) b;
    return c;   // gfx12 only (the host chooses this kernel there)
#endif
}

template <bool BF16>
__global__ void __launch_bounds__(kThreads) gemm_xwt_wmma(const uint16_t* __restrict__ X, const uint16_t* __restrict__ W,
                                                          float* __restrict__ Y, int64_t T, int64_t N, int64_t K,
                                                          int64_t ldy, float beta) {
    __shared__ __attribute__((aligned(16))) uint16_t As[kBM * kLd];
    __shared__ __attribute__((aligned(16))) uint16_t Bs[kBN * kLd];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 1, wn = wave >> 1;   // a wave's 64 x 32 tile
    const int64_t t0 = (int64_t) blockIdx.y * kBM, n0 = (int64_t) blockIdx.x * kBN;
    // this thread's two 16-byte chunks of each tile: row c / 4, k (c % 4) * 8
    uint4 ra[2], rb[2];
    auto load = [&](int64_t k0) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = tid + j * kThreads, r = c >> 2, kc = (c & 3) * 8;
            const int64_t kk = k0 + kc, t = t0 + r, n = n0 + r;
            ra[j] = t < T && kk < K ? *reinterpret_cast<const uint4*>(X + t * K + kk) : uint4{0, 0, 0, 0};
            rb[j] = n < N && kk < K ? *reinterpret_cast<const uint4*>(W + n * K + kk) : uint4{0, 0, 0, 0};
        }
    };
    auto store = [&]() {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = tid + j * kThreads, r = c >> 2, kc = (c & 3) * 8;
            *reinterpret_cast<uint4*>(As + r * kLd + kc) = ra[j];
            *reinterpret_cast<uint4*>(Bs + r * kLd + kc) = rb[j];
        }
    };
    f8 acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    load(0);
    for (int64_t k0 = 0; k0 < K; k0 += kBK) {
        __syncthreads();   // the previous step's reads of the tiles are done
        store();
        __syncthreads();
        if (k0 + kBK < K) load(k0 + kBK);   // the next tile's loads in flight under this one's products
#pragma unroll
        for (int ks = 0; ks < kBK; ks += 16) {
            const int kf = ks + (lane >> 4) * 8;
            uint4 a[4], b[2];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = *reinterpret_cast<const uint4*>(As + (wm * 64 + i * 16 + (lane & 15)) * kLd + kf);
#pragma unroll
            for (int j = 0; j < 2; ++j) b[j] = *reinterpret_cast<const uint4*>(Bs + (wn * 32 + j * 16 + (lane & 15)) * kLd + kf);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) acc[i][j] = mma<BF16>(a[i], b[j], acc[i][j]);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int64_t n = n0 + wn * 32 + j * 16 + (lane & 15);
            if (n >= N) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int64_t t = t0 + wm * 64 + i * 16 + (lane >> 4) * 8 + e;
                if (t >= T) continue;
                float* y = Y + t * ldy + n;
                *y = beta != 0.0f ? fmaf(beta, *y, acc[i][j][e]) : acc[i][j][e];   // beta 0 never reads Y
            }
        }
}

inline void gemm_xwt(bool bf16, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                     float beta, hipStream_t s) {
    const dim3 grid((unsigned) ((N + kBN - 1) / kBN), (unsigned) ((T + kBM - 1) / kBM));
    if (bf16) gemm_xwt_wmma<true><<<grid, kThreads, 0, s>>>(X, W, Y, T, N, K, ldy, beta);
    else gemm_xwt_wmma<false><<<grid, kThreads, 0, s>>>(X, W, Y, T, N, K, ldy, beta);
}

}  // namespace basalt::prefill::wmma
