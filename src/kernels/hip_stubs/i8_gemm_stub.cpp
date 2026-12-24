// i8_gemm_stub.cpp - HIP (gfx1201) stand-ins for prefill_i8 (src/prefill/i8_gemm.cu): the CUDA build's kernels are sm_90+ TMA / mbarrier / block-scaled tensor-core
// code with no RDNA4 form. Queries say "not available" so the engine takes its other routes; a product that is still
// asked for stops the run with an error naming it (no silent wrong results).
#include "basalt/log.hpp"

#include <cstdint>
#include <cstdlib>
#include "basalt/prefill/i8_gemm.hpp"

namespace basalt::prefill::i8 {
namespace {
[[noreturn]] void missing(const char* what) {
    basalt::log::error("basalt", "prefill i8: %s has no HIP kernel (an INT8 weight plane on a HIP build)", what);
    std::exit(1);
}
}  // namespace
size_t plane_bytes(int64_t rows, int64_t cols) {
    const size_t codes = (size_t) rows * (size_t) cols;
    return ((codes + 15u) & ~size_t(15u)) + (size_t) rows * sizeof(float);
}
float* plane_scales(void* p, int64_t rows, int64_t cols) {
    const size_t codes = (size_t) rows * (size_t) cols;
    return reinterpret_cast<float*>(static_cast<uint8_t*>(p) + ((codes + 15u) & ~size_t(15u)));
}
void quantize(const void*, In, int64_t, int64_t, int64_t, void*, void*) { missing("quantize"); }
void quantize_into(const void*, In, int64_t, int64_t, int64_t, int8_t*, float*, void*) { missing("quantize_into"); }
void gemm_segmented(const Segment*, int, int64_t, const void*, int64_t, Epilogue, void*, void*, size_t, const float*) { missing("gemm_segmented"); }
Route route(const Segment*, int, int64_t, int64_t, Epilogue, size_t) { return Route{}; }
void gemv_segmented(const Segment*, int, int64_t, const void*, int64_t, Epilogue, void*, const float*) { missing("gemv_segmented"); }
void gemm(const void*, int64_t, int64_t, const void*, int64_t, float*, int64_t, Epilogue, void*) { missing("gemm"); }
}  // namespace basalt::prefill::i8
