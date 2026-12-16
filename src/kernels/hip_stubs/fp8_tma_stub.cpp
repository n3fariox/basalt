// fp8_tma_stub.cpp - HIP (gfx1201) stand-ins for fp8_tma (src/kernels/cuda/fp8_gemm.cu): the CUDA build's kernels are sm_90+ TMA / mbarrier / block-scaled tensor-core
// code with no RDNA4 form. Queries say "not available" so the engine takes its other routes; a product that is still
// asked for stops the run with an error naming it (no silent wrong results).
#include "basalt/log.hpp"

#include <cstdint>
#include <cstdlib>
#include "basalt/kernels/fp8_gemm.hpp"

namespace basalt::kernels {
namespace {
[[noreturn]] void missing(const char* what) {
    basalt::log::error("basalt", "%s has no HIP kernel (FP8 W8A8 on a HIP build)", what);
    std::exit(1);
}
}  // namespace
void fp8_a8_quantize_bf16(const std::uint16_t*, int, int, std::uint8_t*, float*, void*) { missing("fp8_a8_quantize_bf16"); }
void fp8_a8_quantize_f32(const float*, int, int, std::uint8_t*, float*, void*) { missing("fp8_a8_quantize_f32"); }
void fp8_a8_gemm_bf16(const Fp8A8Gemm&, std::uint16_t*, void*) { missing("fp8_a8_gemm_bf16"); }
void fp8_a8_gemm_f32(const Fp8A8Gemm&, float*, void*) { missing("fp8_a8_gemm_f32"); }
void fp8_a8_swiglu_bf16(const Fp8A8Gemm&, std::uint16_t*, void*) { missing("fp8_a8_swiglu_bf16"); }
void fp8_a8_shared_down_f32(const Fp8A8Gemm&, const float*, const float*, float*, void*) { missing("fp8_a8_shared_down_f32"); }
}  // namespace basalt::kernels
