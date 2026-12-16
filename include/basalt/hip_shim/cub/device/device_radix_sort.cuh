// include/basalt/hip_shim/cub/device/device_radix_sort.cuh - HIP stand-in for CUB's DeviceRadixSort::SortPairs (the
// ROCm SDK the HIP build uses ships no hipCUB): 32-bit unsigned keys and 32-bit values, a stable LSD radix sort in 8-bit
// passes (histogram, scan, scatter per pass). The kernels are losingle's HIP sampler sort (main aa6962481).
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace basalt::hip_radix {
namespace {
constexpr int kHipRadixBits = 8;
constexpr int kHipRadixBins = 1 << kHipRadixBits;
constexpr int kHipRadixThreads = 256;
constexpr int kHipRadixItems = 4;
constexpr int kHipRadixBlockSpan = kHipRadixThreads * kHipRadixItems;

__global__ void __launch_bounds__(kHipRadixThreads)
hip_radix_hist_batched_kernel(const unsigned* __restrict__ keys, unsigned* __restrict__ block_hist,
                              int n, int blocks_per_row, int shift) {
    __shared__ unsigned s_wave_hist[8][kHipRadixBins];
    const int tid = (int) threadIdx.x;
    const int row = (int) blockIdx.y;
    const int blk = (int) blockIdx.x;
    const int ws = (int) warpSize;
    const int lane = (int) __lane_id();
    const int wave = (ws == 32) ? (tid >> 5) : (tid >> 6);
    const int n_waves = (ws == 32) ? 8 : 4;

    for (int w = 0; w < n_waves; ++w) s_wave_hist[w][tid] = 0u;

    const unsigned* row_keys = keys + (size_t) row * n;
    const int blk_base = blk * kHipRadixBlockSpan;
    unsigned kk[kHipRadixItems];
#pragma unroll
    for (int item = 0; item < kHipRadixItems; ++item) {
        const int idx = blk_base + item * kHipRadixThreads + tid;
        kk[item] = (idx < n) ? row_keys[idx] : 0u;
    }
    __syncthreads();

    const unsigned long long below_mask = (1ULL << lane) - 1ULL;
#pragma unroll
    for (int item = 0; item < kHipRadixItems; ++item) {
        const int item_base = blk_base + item * kHipRadixThreads;
        if (item_base < n) {
            const int idx = item_base + tid;
            const bool valid = idx < n;
            const unsigned d = valid ? ((kk[item] >> shift) & 255u) : 0u;
            unsigned long long peer = __ballot(valid);
#pragma unroll
            for (int bit = 0; bit < kHipRadixBits; ++bit) {
                const bool b = (d >> bit) & 1u;
                const unsigned long long bm = __ballot(b);
                peer &= (b ? bm : ~bm);
            }
            if (valid && (peer & below_mask) == 0ULL) {
                s_wave_hist[wave][d] += (unsigned) __popcll(peer);
            }
        }
    }
    __syncthreads();

    unsigned sum = 0u;
    for (int w = 0; w < n_waves; ++w) sum += s_wave_hist[w][tid];
    block_hist[((size_t) row * blocks_per_row + blk) * kHipRadixBins + tid] = sum;
}

__global__ void __launch_bounds__(kHipRadixThreads)
hip_radix_scan_batched_kernel(unsigned* __restrict__ block_hist, int n_rows, int blocks_per_row) {
    __shared__ unsigned s_wave_totals[8];
    const int tid = (int) threadIdx.x;
    const int row = (int) blockIdx.x;
    if (row >= n_rows) return;
    const int ws = (int) warpSize;
    const int lane = (int) __lane_id();
    const int wave = (ws == 32) ? (tid >> 5) : (tid >> 6);
    const int n_waves = (ws == 32) ? 8 : 4;

    const size_t base = (size_t) row * blocks_per_row * kHipRadixBins + tid;
    unsigned run = 0u;
    int b = 0;
    for (; b + 3 < blocks_per_row; b += 4) {
        const size_t i0 = base + (size_t) b * kHipRadixBins;
        const unsigned c0 = block_hist[i0];
        const unsigned c1 = block_hist[i0 + kHipRadixBins];
        const unsigned c2 = block_hist[i0 + 2 * kHipRadixBins];
        const unsigned c3 = block_hist[i0 + 3 * kHipRadixBins];
        block_hist[i0] = run;
        block_hist[i0 + kHipRadixBins] = run + c0;
        block_hist[i0 + 2 * kHipRadixBins] = run + c0 + c1;
        block_hist[i0 + 3 * kHipRadixBins] = run + c0 + c1 + c2;
        run += c0 + c1 + c2 + c3;
    }
    for (; b < blocks_per_row; ++b) {
        const size_t idx = base + (size_t) b * kHipRadixBins;
        const unsigned c = block_hist[idx];
        block_hist[idx] = run;
        run += c;
    }

    unsigned incl = run;
    for (int off = 1; off < ws; off <<= 1) {
        const unsigned o = __shfl_up(incl, (unsigned) off, ws);
        if (lane >= off) incl += o;
    }
    if (lane == ws - 1) s_wave_totals[wave] = incl;
    __syncthreads();
    if (wave == 0) {
        unsigned wt = (lane < n_waves) ? s_wave_totals[lane] : 0u;
        for (int off = 1; off < 8; off <<= 1) {
            const unsigned o = __shfl_up(wt, (unsigned) off, ws);
            if (lane >= off) wt += o;
        }
        if (lane < n_waves) s_wave_totals[lane] = wt;
    }
    __syncthreads();
    const unsigned wave_excl = (wave > 0) ? s_wave_totals[wave - 1] : 0u;
    const unsigned bin_offset = wave_excl + (incl - run);

    if (bin_offset != 0u) {
        b = 0;
        for (; b + 3 < blocks_per_row; b += 4) {
            const size_t i0 = base + (size_t) b * kHipRadixBins;
            block_hist[i0] += bin_offset;
            block_hist[i0 + kHipRadixBins] += bin_offset;
            block_hist[i0 + 2 * kHipRadixBins] += bin_offset;
            block_hist[i0 + 3 * kHipRadixBins] += bin_offset;
        }
        for (; b < blocks_per_row; ++b) {
            block_hist[base + (size_t) b * kHipRadixBins] += bin_offset;
        }
    }
}

__global__ void __launch_bounds__(kHipRadixThreads)
hip_radix_scatter_batched_kernel(const unsigned* __restrict__ keys_in, const int* __restrict__ vals_in,
                                 unsigned* __restrict__ keys_out, int* __restrict__ vals_out,
                                 const unsigned* __restrict__ block_offsets, int n, int blocks_per_row, int shift) {
    __shared__ unsigned s_wave_hist[8][kHipRadixBins];
    __shared__ unsigned s_wave_base[8][kHipRadixBins];
    const int tid = (int) threadIdx.x;
    const int row = (int) blockIdx.y;
    const int blk = (int) blockIdx.x;
    const int ws = (int) warpSize;
    const int lane = (int) __lane_id();
    const int wave = (ws == 32) ? (tid >> 5) : (tid >> 6);
    const int n_waves = (ws == 32) ? 8 : 4;

    for (int w = 0; w < n_waves; ++w) s_wave_hist[w][tid] = 0u;
    unsigned my_bin_base = block_offsets[((size_t) row * blocks_per_row + blk) * kHipRadixBins + tid];

    const size_t row_off = (size_t) row * n;
    const unsigned* rk_in = keys_in + row_off;
    const int* rv_in = vals_in + row_off;
    unsigned* rk_out = keys_out + row_off;
    int* rv_out = vals_out + row_off;

    const int blk_base = blk * kHipRadixBlockSpan;
    unsigned kk[kHipRadixItems];
    int vv[kHipRadixItems];
#pragma unroll
    for (int item = 0; item < kHipRadixItems; ++item) {
        const int idx = blk_base + item * kHipRadixThreads + tid;
        if (idx < n) {
            kk[item] = rk_in[idx];
            vv[item] = rv_in[idx];
        } else {
            kk[item] = 0u;
            vv[item] = 0;
        }
    }
    __syncthreads();

    const unsigned long long below_mask = (1ULL << lane) - 1ULL;
#pragma unroll
    for (int item = 0; item < kHipRadixItems; ++item) {
        const int item_base = blk_base + item * kHipRadixThreads;
        if (item_base < n) {
            const int idx = item_base + tid;
            const bool valid = idx < n;
            const unsigned k = kk[item];
            const int v = vv[item];
            const unsigned d = valid ? ((k >> shift) & 255u) : 0u;

            unsigned long long peer = __ballot(valid);
#pragma unroll
            for (int bit = 0; bit < kHipRadixBits; ++bit) {
                const bool b = (d >> bit) & 1u;
                const unsigned long long bm = __ballot(b);
                peer &= (b ? bm : ~bm);
            }
            unsigned wave_rank = 0u;
            if (valid) {
                wave_rank = (unsigned) __popcll(peer & below_mask);
                if (wave_rank == 0u) {
                    s_wave_hist[wave][d] = (unsigned) __popcll(peer);
                }
            }
            __syncthreads();

            unsigned run = my_bin_base;
            for (int w = 0; w < n_waves; ++w) {
                const unsigned c = s_wave_hist[w][tid];
                s_wave_hist[w][tid] = 0u;
                s_wave_base[w][tid] = run;
                run += c;
            }
            my_bin_base = run;
            __syncthreads();

            if (valid) {
                const unsigned dst = s_wave_base[wave][d] + wave_rank;
                rk_out[dst] = k;
                rv_out[dst] = v;
            }
        }
    }
}
}  // namespace
}  // namespace basalt::hip_radix

namespace cub {
struct DeviceRadixSort {
    // Keys [begin_bit, end_bit) ascending, stable, values moved with them. temp == nullptr: sets temp_bytes only.
    template <class K, class V>
    static hipError_t SortPairs(void* temp, size_t& temp_bytes, const K* keys_in, K* keys_out, const V* vals_in,
                                V* vals_out, int n, int begin_bit = 0, int end_bit = static_cast<int>(sizeof(K) * 8),
                                hipStream_t stream = nullptr) {
        static_assert(sizeof(K) == 4 && std::is_unsigned_v<K> && sizeof(V) == 4, "32-bit unsigned keys, 32-bit values");
        using namespace basalt::hip_radix;
        const int blocks = n > 0 ? (n + kHipRadixBlockSpan - 1) / kHipRadixBlockSpan : 1;
        const size_t elems = n > 0 ? static_cast<size_t>(n) : 0;
        const size_t k_bytes = (elems * 4 + 255) & ~size_t(255), v_bytes = k_bytes;
        const size_t h_bytes = (static_cast<size_t>(blocks) * kHipRadixBins * sizeof(unsigned) + 255) & ~size_t(255);
        if (temp == nullptr) {
            temp_bytes = k_bytes + v_bytes + h_bytes;
            return hipSuccess;
        }
        if (n <= 0) return hipSuccess;
        if (temp_bytes < k_bytes + v_bytes + h_bytes) return hipErrorInvalidValue;
        char* p = static_cast<char*>(temp);
        auto* tmp_k = reinterpret_cast<unsigned*>(p);
        auto* tmp_v = reinterpret_cast<int*>(p + k_bytes);
        auto* hist = reinterpret_cast<unsigned*>(p + k_bytes + v_bytes);
        const auto* kin = reinterpret_cast<const unsigned*>(keys_in);
        const auto* vin = reinterpret_cast<const int*>(vals_in);
        auto* kout = reinterpret_cast<unsigned*>(keys_out);
        auto* vout = reinterpret_cast<int*>(vals_out);
        const int passes = (end_bit - begin_bit + kHipRadixBits - 1) / kHipRadixBits;
        const dim3 grid(static_cast<unsigned>(blocks), 1u);
        // ping-pong so the last pass writes keys_out: an odd pass count starts there, an even one in the scratch
        for (int pass = 0; pass < passes; ++pass) {
            const bool to_out = ((passes - 1 - pass) % 2) == 0;
            const unsigned* sk = pass == 0 ? kin : (to_out ? tmp_k : kout);
            const int* sv = pass == 0 ? vin : (to_out ? tmp_v : vout);
            unsigned* dk = to_out ? kout : tmp_k;
            int* dv = to_out ? vout : tmp_v;
            const int shift = begin_bit + pass * kHipRadixBits;
            hip_radix_hist_batched_kernel<<<grid, kHipRadixThreads, 0, stream>>>(sk, hist, n, blocks, shift);
            hip_radix_scan_batched_kernel<<<1u, kHipRadixThreads, 0, stream>>>(hist, 1, blocks);
            hip_radix_scatter_batched_kernel<<<grid, kHipRadixThreads, 0, stream>>>(sk, sv, dk, dv, hist, n, blocks, shift);
        }
        return hipGetLastError();
    }
};
}  // namespace cub
