#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

// Experimental FP16 paged attention: 16 query heads, 2 KV heads, width 256.
// Each group of eight query heads shares a KV tile. No gathered KV buffers.
// Scratch is caller-owned, four-byte aligned and disjoint from every input/output.
// max_ids is in [1,2051]; width comes from device step[kStepWidth] on each replay.
std::size_t qsa_paged_hip_scratch_bytes(int max_ids);

// Pools are [physical_page][kv_head][page_size][256], stored as FP16 bits.
// ids[max_ids] selects logical cells through page_table[logical_pages].
// All selected pages must be resident. Invalid width, ids or page mappings produce
// NaNs instead of an unchecked cache access. Pointers/spans must otherwise be valid.
// Query/output are F32 [16][256]. The scale is 1/sqrt(256). No output gating.
// Requires an explicit stream; no allocations, host transfers or synchronization.
// The experimental 35B HIP decode adapter supplies the page bounds and scratch.
void qsa_paged_hip(const float* query, const uint16_t* key_pool, const uint16_t* value_pool,
                   const int32_t* page_table, int logical_pages, int physical_pages, int page_size,
                   const int32_t* ids, const int32_t* step, int max_ids,
                   void* scratch, std::size_t scratch_bytes, float* output, void* stream);

} // namespace basalt::kernels
