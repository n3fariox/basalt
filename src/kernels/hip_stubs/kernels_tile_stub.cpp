// kernels_tile_stub.cpp - HIP (gfx1201) stand-ins for the remaining kernels_tile entry points (moe_tile.cu, q8_mma.cu).
// gqa_window_attn_segs / gqa_decode_scratch_floats live in gqa_window_hip.cu, and head_topk lives in head_topk_hip.cu.
#include "basalt/log.hpp"

#include <cstdint>
#include <cstdlib>
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/kernels/q8_mma.hpp"

namespace basalt::kernels {
namespace {
[[noreturn]] void missing(const char* what) {
    basalt::log::error("basalt", "%s has no HIP kernel", what);
    std::exit(1);
}
}  // namespace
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
namespace q8mma {
bool takes(Table, int64_t, int) { return false; }
void run(Table, const Seg*, int, int64_t, const uint16_t*, int, void*) { missing("q8mma::run"); }
}  // namespace q8mma
}  // namespace basalt::kernels
