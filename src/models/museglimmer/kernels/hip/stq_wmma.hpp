// src/models/museglimmer/kernels/hip/stq_wmma.hpp - the dense STQ-Trellis (PAIR1) products on RDNA4's WMMA (gfx12): what
// stq_dense.cu and stq_prompt.cu launch in a HIP build in place of their mma.sync kernels.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::models::museglimmer::stq_detail {

/// Rows of a stage's activations a WMMA reads at once: the activations' and scales' row stride is a multiple of it.
constexpr int kTokTile = 16;
#if defined(__HIPCC__)
__host__ __device__
#endif
constexpr int pad_rows(int T) { return (T + kTokTile - 1) & ~(kTokTile - 1); }

/// u[m][t][r] = sum_k W_m[row0 + r][k] x_m[t][k] for r < rows, before the output Hadamard. `hi` is tile-major
/// [n_mat][K / 16][pad_rows(T)][16] fp16 (k in order), `inv` [n_mat][K / 128][pad_rows(T)] its scales, `out`
/// [n_mat][T][ld_y].
struct StqRowsArgs {
    const uint32_t* w[2] = {nullptr, nullptr};
    const _Float16* hi = nullptr;
    const float* inv = nullptr;
    float* out = nullptr;
    int64_t ld_y = 0;
    int K = 0, T = 0, row0 = 0, rows = 0, n_mat = 1;
};

/// The matrices' one rate is `n` (24 .. 64, even). `prompt`: whole bands a wave, 128 tokens a block (throughput); else a
/// K slice a wave, up to 64 tokens a block (a decode window's latency).
void launch_stq_rows(const StqRowsArgs& a, int n, bool prompt, cudaStream_t st);

}  // namespace basalt::models::museglimmer::stq_detail
