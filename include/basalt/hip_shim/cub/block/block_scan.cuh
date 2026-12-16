// include/basalt/hip_shim/cub/block/block_scan.cuh - HIP stand-in for CUB's BlockScan (the ROCm SDK the HIP build uses
// ships no hipCUB): the block-wide exclusive sum of one item a thread, on wave32 (RDNA's HIP wave size). As with CUB,
// the temporary storage may be reused only after a block barrier.
#pragma once

#include <hip/hip_runtime.h>

namespace cub {
template <class T, int BLOCK_THREADS>
class BlockScan {
    static_assert(BLOCK_THREADS % 32 == 0 && BLOCK_THREADS <= 1024, "whole waves of 32");
    static constexpr int kWaves = BLOCK_THREADS / 32;

public:
    struct TempStorage {
        T wave_total[kWaves];
    };
    __device__ explicit BlockScan(TempStorage& s) : s_(s) {}

    __device__ void ExclusiveSum(T input, T& output) {
        T total;
        ExclusiveSum(input, output, total);
    }
    __device__ void ExclusiveSum(T input, T& output, T& block_total) {
        const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, wave = tid >> 5;
        T incl = input;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const T up = __shfl_up(incl, static_cast<unsigned>(off), 32);
            if (lane >= off) incl += up;
        }
        if (lane == 31) s_.wave_total[wave] = incl;
        __syncthreads();
        T before = T(0), all = T(0);
#pragma unroll
        for (int w = 0; w < kWaves; ++w) {
            const T v = s_.wave_total[w];
            if (w < wave) before += v;
            all += v;
        }
        output = before + incl - input;
        block_total = all;
    }

private:
    TempStorage& s_;
};
}  // namespace cub
