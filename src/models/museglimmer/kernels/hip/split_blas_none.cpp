// src/models/museglimmer/kernels/hip/split_blas_none.cpp - split_blas.hpp in a HIP build: a layer split over several cards
// needs the main card's cuBLAS algorithm, which HIP does not have, so the split is refused where it starts.
#include "models/museglimmer/split_blas.hpp"

namespace basalt::models::museglimmer {

MainCardBlas::~MainCardBlas() = default;
bool MainCardBlas::init(int, std::string& err) {
    err = "a layer split over several cards is not in a HIP build";
    return false;
}
bool MainCardBlas::gemm(int64_t, int64_t, int64_t, const float*, const void*, const void*, const float*, float*, int64_t, void*, size_t,
                        cudaStream_t) {
    return false;
}

}  // namespace basalt::models::museglimmer
