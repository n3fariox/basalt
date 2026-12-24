// src/models/museglimmer/kernels/hip/stq_wmma_1.cu - stq_wmma.cuh's kernels for the rates 24 .. 36.
#include "models/museglimmer/kernels/hip/stq_wmma.cuh"

#include <stdexcept>

namespace basalt::models::museglimmer::stq_detail {

bool launch_stq_rows_1(const StqRowsArgs& a, int n, bool prompt, cudaStream_t st) {
    switch (n) {
        case 24: launch_stq_rows_n<24>(a, prompt, st); return true;
        case 26: launch_stq_rows_n<26>(a, prompt, st); return true;
        case 28: launch_stq_rows_n<28>(a, prompt, st); return true;
        case 30: launch_stq_rows_n<30>(a, prompt, st); return true;
        case 32: launch_stq_rows_n<32>(a, prompt, st); return true;
        case 34: launch_stq_rows_n<34>(a, prompt, st); return true;
        case 36: launch_stq_rows_n<36>(a, prompt, st); return true;
        default: return false;
    }
}

bool launch_stq_rows_2(const StqRowsArgs& a, int n, bool prompt, cudaStream_t st);
bool launch_stq_rows_3(const StqRowsArgs& a, int n, bool prompt, cudaStream_t st);

namespace {
__global__ void __launch_bounds__(256) stq_scale_steps_kernel(const float* inv, float* step, int nb, int P, int n_mat) {
    const size_t i = (size_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= (size_t) n_mat * nb * P) return;
    const bool last = i / P % nb == (size_t) nb - 1;
    step[i] = last ? inv[i] * 4096.f : pow2_ratio(inv[i], inv[i + P]);
}
}  // namespace

const float* stq_scale_steps(float* inv, int nb, int T, int n_mat, cudaStream_t st) {
    const int P = pad_rows(T);
    const size_t n = (size_t) n_mat * nb * P;
    stq_scale_steps_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(inv, inv + n, nb, P, n_mat);
    return inv + n;
}

void launch_stq_rows(const StqRowsArgs& a, int n, bool prompt, cudaStream_t st) {
    if (launch_stq_rows_1(a, n, prompt, st) || launch_stq_rows_2(a, n, prompt, st) || launch_stq_rows_3(a, n, prompt, st)) return;
    throw std::invalid_argument("museglimmer stq: unsupported rate");
}

}  // namespace basalt::models::museglimmer::stq_detail
