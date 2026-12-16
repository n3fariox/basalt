// q8_gemm_stub.cpp - HIP (gfx1201) stand-ins for prefill_q8 (src/prefill/q8_gemm.cu): the CUDA build's kernels are sm_90+ TMA / mbarrier / block-scaled tensor-core
// code with no RDNA4 form. Queries say "not available" so the engine takes its other routes; a product that is still
// asked for stops the run with an error naming it (no silent wrong results).
#include "basalt/log.hpp"

#include <cstdint>
#include <cstdlib>
#include "basalt/prefill/q8_gemm.hpp"

namespace basalt::prefill::q8 {
namespace {
[[noreturn]] void missing(const char* what) {
    basalt::log::error("basalt", "prefill q8: %s has no HIP kernel", what);
    std::exit(1);
}
}  // namespace
size_t act_bytes(int64_t, int64_t) { return 0; }
float* act_scales(void*, int64_t, int64_t) { return nullptr; }
size_t scale_plane_bytes(int64_t, int64_t) { return 0; }
void transpose_scales(const uint16_t*, int64_t, int64_t, uint16_t*, void*) { missing("transpose_scales"); }
void quantize(const float*, int64_t, int64_t, int64_t, void*, void*) { missing("quantize"); }
void quantize_h(const uint16_t*, bool, int64_t, int64_t, int64_t, void*, void*) { missing("quantize_h"); }
void from_q8_0(const void*, int64_t, int64_t, int64_t, int8_t*, uint16_t*, void*) { missing("from_q8_0"); }
void gemm_segmented(const Segment*, int, int64_t, const void*, int64_t, Epilogue, void*) { missing("gemm_segmented"); }
void gemm(const int8_t*, const uint16_t*, int64_t, int64_t, const void*, int64_t, float*, int64_t, Epilogue, void*) { missing("gemm"); }
}  // namespace basalt::prefill::q8
