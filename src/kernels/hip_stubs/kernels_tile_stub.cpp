// kernels_tile_stub.cpp - HIP (gfx1201) stand-ins for kernels_tile (moe_tile.cu, head_topk.cu, q8_mma.cu, gqa_attn.cu): the CUDA build's kernels are sm_90+ TMA / mbarrier / block-scaled tensor-core
// code with no RDNA4 form. Queries say "not available" so the engine takes its other routes; a product that is still
// asked for stops the run with an error naming it (no silent wrong results).
#include "basalt/log.hpp"

#include <cstdint>
#include <cstdlib>
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/head_topk.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/kernels/q8_mma.hpp"

namespace basalt::kernels {
namespace {
[[noreturn]] void missing(const char* what) {
    basalt::log::error("basalt", "%s has no HIP kernel", what);
    std::exit(1);
}
}  // namespace
// the block drafters' attention (DFlash 2, DMTP)
size_t gqa_decode_scratch_floats(int64_t, int, int, int) { return 0; }
void gqa_warmup() {}
void gqa_window_attn_segs(const float*, int, int, int, const GqaWindowSeg*, int, float*, int64_t, float*, void*, bool, uint16_t*) {
    missing("gqa_window_attn_segs (a block drafter)");
}
namespace moe {
bool tile_layout_ok(const NativeExpertLayout&) { return false; }
size_t tile_row_bytes(int64_t n_embd) { return (size_t) n_embd * 2; }
void gate_up_tile(const Experts&, const TilePlan&, const float*, int, uint16_t*, uint16_t*, void*) { missing("moe::gate_up_tile"); }
void down_tile(const Experts&, const TilePlan&, const uint16_t*, float*, void*) { missing("moe::down_tile"); }
void rows_xh(const NativeExpertLayout&, const float*, int, uint16_t*, const void*, void*, int, void*) { missing("moe::rows_xh"); }
void gate_up_layout(const NativeExpertLayout&, int, const TilePlan&, const uint16_t*, uint16_t*, void*) { missing("moe::gate_up_layout"); }
void down_layout(const NativeExpertLayout&, int, const TilePlan&, const uint16_t*, float*, void*) { missing("moe::down_layout"); }
void warm_layout(const NativeExpertLayout&, int, const TilePlan&, uint16_t*, uint16_t*, float*, void*) { missing("moe::warm_layout"); }
}  // namespace moe
namespace head_topk {
size_t scratch_bytes(int64_t, int) { return 0; }
void run(const uint16_t*, int, int, int, const uint8_t*, const float*, const int32_t*, int64_t, float*, int, void*, void*) { missing("head_topk::run"); }
}  // namespace head_topk
namespace q8mma {
bool takes(Table, int64_t, int) { return false; }
void run(Table, const Seg*, int, int64_t, const uint16_t*, int, void*) { missing("q8mma::run"); }
}  // namespace q8mma
}  // namespace basalt::kernels
