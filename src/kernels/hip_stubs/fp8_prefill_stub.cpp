// fp8_prefill_stub.cpp - HIP (gfx1201) stand-ins for prefill_fp8 (src/prefill/fp8_gemm.cu): the CUDA build's kernels are sm_90+ TMA / mbarrier / block-scaled tensor-core
// code with no RDNA4 form. Queries say "not available" so the engine takes its other routes; a product that is still
// asked for stops the run with an error naming it (no silent wrong results).
#include "basalt/log.hpp"

#include <cstdint>
#include <cstdlib>
#include "basalt/prefill/fp8_gemm.hpp"

namespace basalt::prefill::fp8 {
namespace {
[[noreturn]] void missing(const char* what) {
    basalt::log::error("basalt", "prefill fp8: %s has no HIP kernel (an FP8 weight on a HIP build)", what);
    std::exit(1);
}
}  // namespace
size_t act_bytes(int64_t, int64_t) { return 0; }
float* act_scales(void*, int64_t, int64_t) { return nullptr; }
void quantize(const float*, int64_t, int64_t, int64_t, void*, void*) { missing("quantize"); }
void rms_norm_quantize(const float*, const float*, float, int64_t, int64_t, void*, float*, void*) { missing("rms_norm_quantize"); }
void rms_norm_quantize(const uint16_t*, const float*, float, int64_t, int64_t, void*, uint16_t*, void*) { missing("rms_norm_quantize"); }
void gemm(const uint8_t*, int64_t, int64_t, const float*, const void*, int64_t, void*, int64_t, Epilogue, void*) { missing("gemm"); }
void gemm_segmented(const Segment*, int, int64_t, const void*, int64_t, Epilogue, void*) { missing("gemm_segmented"); }
}  // namespace basalt::prefill::fp8
