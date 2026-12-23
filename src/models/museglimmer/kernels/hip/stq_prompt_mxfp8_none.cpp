// src/models/museglimmer/kernels/hip/stq_prompt_mxfp8_none.cpp - gfx12 has no FP8 matrix product: the MXFP8 prompt modes
// (stq_prompt_mxfp8.cu) are not in a HIP build, whose prompts run StqPromptMode::Fp16. A call names itself and stops.
#include <cuda_runtime.h>

#include "basalt/models/museglimmer/stq_dense.hpp"

#include <stdexcept>

namespace basalt::models::museglimmer::stq_detail {

[[noreturn]] static void none() { throw std::runtime_error("museglimmer: the MXFP8 prompt modes are not in a HIP build"); }

void stq_prompt_mxfp8_prepare_device() {}
void stq_prompt_mxfp8_gemm(const StqDenseMat&, const void*, bool, float*, int64_t, int, const StqPromptScratch&, cudaStream_t) { none(); }
void stq_prompt_mxfp8_swiglu(const StqDenseMat&, const StqDenseMat&, const void*, bool, float*, uint16_t*, int, const StqPromptScratch&,
                             cudaStream_t) { none(); }
void stq_prompt_mxfp8_mlp(const StqDenseMat&, const StqDenseMat&, const StqDenseMat&, const void*, bool, const float*, float, float*,
                          int64_t, int, const StqPromptScratch&, cudaStream_t) { none(); }

}  // namespace basalt::models::museglimmer::stq_detail
