// fp4_dense_stub.cpp - HIP (gfx1201) stand-ins for fp4_dense (src/prefill/fp4_dense.cu): the CUDA build's kernels are sm_90+ TMA / mbarrier / block-scaled tensor-core
// code with no RDNA4 form. Queries say "not available" so the engine takes its other routes; a product that is still
// asked for stops the run with an error naming it (no silent wrong results).
#include "basalt/log.hpp"

#include <cstdint>
#include <cstdlib>
#include "basalt/prefill/fp4_dense.hpp"

namespace basalt::prefill::fp4_dense {
namespace {
[[noreturn]] void missing(const char* what) {
    basalt::log::error("basalt", "prefill fp4 dense: %s has no HIP kernel (an NVFP4 dense weight on a HIP build)", what);
    std::exit(1);
}
}  // namespace
size_t act_bytes(int64_t, int64_t) { return 0; }
void quantize(const float*, int64_t, int64_t, int64_t, void*, float*, void*) { missing("quantize"); }
void quantize_amax(const uint16_t*, const float*, int64_t, int64_t, int64_t, void*, float*, void*) { missing("quantize_amax"); }
void rms_norm_quantize(const float*, const float*, float, int64_t, int64_t, void*, float*, float*, void*) { missing("rms_norm_quantize"); }
void rms_norm_quantize(const uint16_t*, const float*, float, int64_t, int64_t, void*, float*, uint16_t*, void*) { missing("rms_norm_quantize"); }
void product(const void*, const float*, int64_t, int64_t, const void*, const float*, int64_t, float*, int64_t, bool, void*) { missing("product"); }
void product_bf16(const void*, const float*, int64_t, int64_t, const void*, const float*, int64_t, uint16_t*, int64_t, void*) { missing("product_bf16"); }
void product_add_bf16(const void*, const float*, int64_t, int64_t, const void*, const float*, int64_t, uint16_t*, int64_t, void*) { missing("product_add_bf16"); }
void swiglu(const void*, const void*, const float*, const float*, int64_t, int64_t, const void*, const float*, int64_t, uint16_t*, int64_t, void*, float*) { missing("swiglu"); }
void rms_norm_quantize_static(const float*, const float*, float, int64_t, int64_t, const float*, void*, float*, void*) { missing("rms_norm_quantize_static"); }
void swiglu_quantize_static(const void*, const void*, const float*, const float*, int64_t, int64_t, const void*, const float*, int64_t, const float*, void*, float*, void*) { missing("swiglu_quantize_static"); }
}  // namespace basalt::prefill::fp4_dense
