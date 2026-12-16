// mxfp8_stub.cpp - HIP (gfx1201) stand-ins for the parts of prefill_mxfp8 (moe_mxfp8.cu) that moe_mxfp8_hip.cu does not
// port: they are reached only for MXFP8 experts, and a run that asks for one stops with an error naming it.
#include "basalt/prefill/moe_mxfp8.hpp"

#include <stdexcept>

namespace basalt::prefill::mxfp8 {

void quantize_rows(const float*, const int32_t*, int64_t rows, int64_t, int64_t, void*, void*) {
    if (rows <= 0) return;
    throw std::runtime_error("mxfp8::quantize_rows not ported to HIP");
}

void swiglu_clamped_quantize(const float*, const float*, int64_t rows, int64_t, float, void*, void*) {
    if (rows <= 0) return;
    throw std::runtime_error("mxfp8::swiglu_clamped_quantize not ported to HIP");
}

void quantize_range(const float*, int64_t, int64_t, void*, int64_t, const int32_t*, const int32_t*, int64_t, void*) {
    throw std::runtime_error("mxfp8::quantize_range not ported to HIP");
}

void write_table(const BlobTable&, unsigned long long*, void*) {
    throw std::runtime_error("mxfp8::write_table not ported to HIP");
}

}  // namespace basalt::prefill::mxfp8
