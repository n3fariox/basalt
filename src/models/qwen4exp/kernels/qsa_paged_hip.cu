#include "basalt/models/qwen4exp/kernels/qsa_paged_hip.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cmath>
#include <limits>
#include <stdexcept>

namespace basalt::kernels {
namespace {
constexpr int kHeads = 16, kKvHeads = 2, kGroup = 8, kDim = 256, kTile = 32;

__device__ __forceinline__ float wave_sum(float x) {
#pragma unroll
    for (int offset = 16; offset; offset >>= 1) x += __shfl_xor(x, offset, 32);
    return x;
}

__device__ __forceinline__ float wave_max(float x) {
#pragma unroll
    for (int offset = 16; offset; offset >>= 1) x = fmaxf(x, __shfl_xor(x, offset, 32));
    return x;
}

__global__ void partial(const float* query, const uint16_t* keys, const uint16_t* values,
                         const int32_t* pages, int logical_pages, int physical_pages, int page_size,
                         const int32_t* ids, const int32_t* step, int max_ids, int chunks,
                         float* numerator, float* maxima, float* sums) {
    __shared__ uint16_t kt[kTile * kDim], vt[kTile * kDim];
    __shared__ float scores[kGroup][kTile];
    __shared__ size_t rows[kTile];
    __shared__ int invalid;
    const int tid = threadIdx.x, lane = tid % 32, group_head = tid / 32;
    const int head = blockIdx.x * kGroup + group_head;
    const int start = blockIdx.y * kTile;
    const int width = step[kStepWidth];
    const int count = width > start ? min(kTile, width - start) : 0;
    const bool bad_width = width < 0 || width > max_ids;
    if (bad_width || count == 0) return;
    if (tid == 0) invalid = 0;
    __syncthreads();

    if (tid < count) {
        const int cell = ids[start + tid];
        if (cell < 0 || size_t(cell) >= size_t(logical_pages) * page_size) {
            atomicExch(&invalid, 1);
        } else {
            const int page = pages[cell / page_size];
            if (page < 0 || page >= physical_pages) atomicExch(&invalid, 1);
            else rows[tid] = (size_t(page) * kKvHeads + blockIdx.x) * page_size + cell % page_size;
        }
    }
    __syncthreads();
    const size_t slot = size_t(head) * chunks + blockIdx.y;
    if (invalid) {
        if (lane == 0) { maxima[slot] = 0; sums[slot] = nanf(""); }
        for (int d = lane; d < kDim; d += 32) numerator[slot * kDim + d] = 0;
        return;
    }
    for (int i = tid; i < count * kDim; i += blockDim.x) {
        const size_t address = rows[i / kDim] * kDim + i % kDim;
        kt[i] = keys[address];
        vt[i] = values[address];
    }
    __syncthreads();
    float q[kDim / 32];
#pragma unroll
    for (int i = 0; i < kDim / 32; ++i) q[i] = query[head * kDim + lane + 32 * i];
    for (int cell = 0; cell < count; ++cell) {
        float dot = 0;
#pragma unroll
        for (int i = 0; i < kDim / 32; ++i)
            dot += q[i] * __half2float(__ushort_as_half(kt[cell * kDim + lane + 32 * i]));
        dot = wave_sum(dot);
        if (lane == 0) scores[group_head][cell] = dot * (1.0f / 16.0f);
    }
    __syncthreads();
    const float maximum = wave_max(lane < count ? scores[group_head][lane] : -INFINITY);
    const float weight = lane < count ? expf(scores[group_head][lane] - maximum) : 0;
    scores[group_head][lane] = weight;
    const float sum = wave_sum(weight);
    __syncthreads();
    for (int d = lane; d < kDim; d += 32) {
        float total = 0;
        for (int cell = 0; cell < count; ++cell)
            total += scores[group_head][cell] * __half2float(__ushort_as_half(vt[cell * kDim + d]));
        numerator[slot * kDim + d] = total;
    }
    if (lane == 0) { maxima[slot] = maximum; sums[slot] = sum; }
}

__global__ void merge(const float* numerator, const float* maxima, const float* sums,
                       const int32_t* step, int max_ids, int chunks, float* output) {
    __shared__ float factors[65];
    const int head = blockIdx.x, dim = threadIdx.x;
    const int width = step[kStepWidth];
    if (width < 0 || width > max_ids) { output[head * kDim + dim] = nanf(""); return; }
    const int active = (width + kTile - 1) / kTile;
    if (dim == 0) {
        float maximum = -INFINITY, denominator = 0;
        bool invalid = false;
        for (int i = 0; i < active; ++i) {
            const size_t slot = size_t(head) * chunks + i;
            invalid |= !isfinite(sums[slot]);
            if (sums[slot] > 0) maximum = fmaxf(maximum, maxima[slot]);
        }
        for (int i = 0; i < active; ++i) {
            const size_t slot = size_t(head) * chunks + i;
            factors[i] = sums[slot] > 0 ? expf(maxima[slot] - maximum) : 0;
            denominator += factors[i] * sums[slot];
        }
        for (int i = 0; i < active; ++i)
            factors[i] = invalid ? nanf("") : denominator > 0 ? factors[i] / denominator : 0;
    }
    __syncthreads();
    float total = 0;
    for (int i = 0; i < active; ++i)
        total += factors[i] * numerator[(size_t(head) * chunks + i) * kDim + dim];
    output[head * kDim + dim] = total;
}

bool aligned(const void* p) { return p && reinterpret_cast<uintptr_t>(p) % 4 == 0; }
} // namespace

std::size_t qsa_paged_hip_scratch_bytes(int max_ids) {
    if (max_ids < 1 || max_ids > 2051) throw std::invalid_argument("paged HIP QSA requires capacity in [1,2051]");
    return size_t(kHeads) * ((max_ids + kTile - 1) / kTile) * (kDim + 2) * sizeof(float);
}

void qsa_paged_hip(const float* query, const uint16_t* key_pool, const uint16_t* value_pool,
                   const int32_t* page_table, int logical_pages, int physical_pages, int page_size,
                   const int32_t* ids, const int32_t* step, int max_ids,
                   void* scratch, std::size_t scratch_bytes, float* output, void* stream) {
    const auto required = qsa_paged_hip_scratch_bytes(max_ids);
    if (!stream || !aligned(query) || !aligned(key_pool) || !aligned(value_pool) || !aligned(page_table) ||
        !aligned(ids) || !aligned(step) || !aligned(scratch) || !aligned(output) ||
        logical_pages < 1 || physical_pages < 1 || page_size < 1 || scratch_bytes < required ||
        size_t(logical_pages) * page_size > size_t(INT32_MAX) ||
        size_t(physical_pages) > std::numeric_limits<size_t>::max() /
            (size_t(page_size) * kKvHeads * kDim * sizeof(uint16_t)))
        throw std::invalid_argument("paged HIP QSA requires aligned buffers, positive page geometry, scratch and stream");
    const int chunks = (max_ids + kTile - 1) / kTile;
    auto* numerator = static_cast<float*>(scratch);
    auto* maxima = numerator + size_t(kHeads) * chunks * kDim;
    auto* sums = maxima + kHeads * chunks;
    const auto ordered = static_cast<hipStream_t>(stream);
    partial<<<dim3(kKvHeads, chunks), kGroup * 32, 0, ordered>>>(query, key_pool, value_pool,
        page_table, logical_pages, physical_pages, page_size, ids, step, max_ids, chunks, numerator, maxima, sums);
    auto status = hipGetLastError();
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
    merge<<<kHeads, kDim, 0, ordered>>>(numerator, maxima, sums, step, max_ids, chunks, output);
    status = hipGetLastError();
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
} // namespace basalt::kernels
