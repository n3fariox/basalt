// src/models/museglimmer/kernels/hip/blas_bf16.cu - the BF16 product behind hip_shim/cublas_v2.h's cublasGemmEx (the
// drafter's context from a prompt chunk): the WMMA product of wmma_gemm.cuh, then the tensor scale over its FP32 sums.
#include <cuda_runtime.h>

#include <cublas_v2.h>

#include "models/qwen4exp/prefill/wmma_gemm.cuh"

namespace {

__global__ void __launch_bounds__(256) scale_rows_kernel(float* y, int64_t ld, int cols, const float* alpha, float value) {
    const float a = alpha ? *alpha : value;
    float* row = y + (int64_t) blockIdx.x * ld;
    for (int i = threadIdx.x; i < cols; i += 256) row[i] *= a;
}

}  // namespace

cublasStatus_t cublasGemmEx(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k, const void* alpha,
                            const void* A, cudaDataType at, int lda, const void* B, cudaDataType bt, int ldb, const void* beta, void* C,
                            cudaDataType ct, int ldc, cublasComputeType_t, cublasGemmAlgo_t) {
    const bool device = h->mode == CUBLAS_POINTER_MODE_DEVICE;
    // a device beta cannot be looked at here: the one caller with device scalars passes zero (PromptPath::zero_)
    if (ta != CUBLAS_OP_T || tb != CUBLAS_OP_N || at != CUDA_R_16BF || bt != CUDA_R_16BF || ct != CUDA_R_32F || lda != k || ldb != k ||
        !basalt::prefill::wmma::wmma_gemm_ok(B, A, k) || (!device && *static_cast<const float*>(beta) != 0.f))
        return CUBLAS_STATUS_NOT_SUPPORTED;
    float* y = static_cast<float*>(C);
    basalt::prefill::wmma::gemm_xwt(true, static_cast<const uint16_t*>(B), static_cast<const uint16_t*>(A), y, n, m, k, ldc, 0.f, h->stream);
    const float value = device ? 1.f : *static_cast<const float*>(alpha);
    if (device || value != 1.f)
        scale_rows_kernel<<<(unsigned) n, 256, 0, h->stream>>>(y, ldc, m, device ? static_cast<const float*>(alpha) : nullptr, value);
    return CUBLAS_STATUS_SUCCESS;
}
