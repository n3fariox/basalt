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

void launch_stq_rows(const StqRowsArgs& a, int n, bool prompt, cudaStream_t st) {
    if (launch_stq_rows_1(a, n, prompt, st) || launch_stq_rows_2(a, n, prompt, st) || launch_stq_rows_3(a, n, prompt, st)) return;
    throw std::invalid_argument("museglimmer stq: unsupported rate");
}

}  // namespace basalt::models::museglimmer::stq_detail
