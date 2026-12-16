// hc_fp8_mix_stub.cpp - HIP (gfx1201) stand-ins for model_qwen4exp_hc_fp8_mix (hc_fp8_mix.cu): the CUDA build's kernels are sm_90+ TMA / mbarrier / block-scaled tensor-core
// code with no RDNA4 form. Queries say "not available" so the engine takes its other routes; a product that is still
// asked for stops the run with an error naming it (no silent wrong results).
#include "basalt/log.hpp"

#include <cstdint>
#include <cstdlib>
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"

namespace basalt::kernels {
void hc_fp8_mix_register(const void*, const std::uint8_t*, const std::uint16_t*) {}
bool hc_fp8_mix_has(const void*) { return false; }
bool hc_fp8_mix_read(const HcFusedArgs&, void*) { return false; }
}  // namespace basalt::kernels
