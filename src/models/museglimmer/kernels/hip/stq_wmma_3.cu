// src/models/museglimmer/kernels/hip/stq_wmma_3.cu - stq_wmma.cuh's kernels for the rates 52 .. 64.
#include "models/museglimmer/kernels/hip/stq_wmma.cuh"

namespace basalt::models::museglimmer::stq_detail {

bool launch_stq_rows_3(const StqRowsArgs& a, int n, bool prompt, cudaStream_t st) {
    switch (n) {
        case 52: launch_stq_rows_n<52>(a, prompt, st); return true;
        case 54: launch_stq_rows_n<54>(a, prompt, st); return true;
        case 56: launch_stq_rows_n<56>(a, prompt, st); return true;
        case 58: launch_stq_rows_n<58>(a, prompt, st); return true;
        case 60: launch_stq_rows_n<60>(a, prompt, st); return true;
        case 62: launch_stq_rows_n<62>(a, prompt, st); return true;
        case 64: launch_stq_rows_n<64>(a, prompt, st); return true;
        default: return false;
    }
}

}  // namespace basalt::models::museglimmer::stq_detail
