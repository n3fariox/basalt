// src/models/museglimmer/kernels/hip/stq_wmma_2.cu - stq_wmma.cuh's kernels for the rates 38 .. 50.
#include "models/museglimmer/kernels/hip/stq_wmma.cuh"

namespace basalt::models::museglimmer::stq_detail {

bool launch_stq_rows_2(const StqRowsArgs& a, int n, bool prompt, cudaStream_t st) {
    switch (n) {
        case 38: launch_stq_rows_n<38>(a, prompt, st); return true;
        case 40: launch_stq_rows_n<40>(a, prompt, st); return true;
        case 42: launch_stq_rows_n<42>(a, prompt, st); return true;
        case 44: launch_stq_rows_n<44>(a, prompt, st); return true;
        case 46: launch_stq_rows_n<46>(a, prompt, st); return true;
        case 48: launch_stq_rows_n<48>(a, prompt, st); return true;
        case 50: launch_stq_rows_n<50>(a, prompt, st); return true;
        default: return false;
    }
}

}  // namespace basalt::models::museglimmer::stq_detail
