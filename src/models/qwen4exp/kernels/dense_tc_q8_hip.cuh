// src/models/qwen4exp/kernels/dense_tc_q8_hip.cuh - HIP (gfx1201) native sudot4 Q8_0 dense_tc and dense_tc_pair.
//
// Reads Q8_0 weights (34 bytes per 32-value block) once across up to 8 q8_1 columns staged in shared memory,
// computing exact int32 block dots with __builtin_amdgcn_sudot4 (v_dot4_i32_i8) and summing per-block float terms
// in a fixed ascending block order per lane + fixed warp reduction order, so every column's output bits are
// independent of ncols and column position (passes dense_tc_parity's bitwise batch-identity check).
#pragma once

#if defined(BASALT_HIP) && !defined(FZ_DEV_ONLY)

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstring>

namespace basalt::kernels::hip_dtc {

constexpr int kMaxCols = 8;
constexpr int kTileBlks = 64;     // 2048 values per K tile (18 KB LDS at 8 cols)
constexpr int kWaveRows = 8;      // 8 wave32s per block = 8 output rows per block
constexpr int kThreads = 256;     // kWaveRows * 32
constexpr int kQ80Bytes = 34;     // 2-byte fp16 scale + 32 int8 codes
constexpr int kQ81Bytes = 36;     // 4-byte half2(d, ds) + 32 int8 codes

__device__ __forceinline__ float warp_sum_fixed(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    return v;
}

__device__ __forceinline__ int dot4_s8(int a, int b, int c) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    int r = c;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        r += (int) (int8_t) ((a >> (8 * i)) & 0xff) * (int) (int8_t) ((b >> (8 * i)) & 0xff);
    return r;
#endif
}

__device__ __forceinline__ int load_i32_u2(const uint8_t* p) {
    const uint16_t lo = *reinterpret_cast<const uint16_t*>(p);
    const uint16_t hi = *reinterpret_cast<const uint16_t*>(p + 2);
    return (int) ((uint32_t) lo | ((uint32_t) hi << 16));
}

__device__ __forceinline__ uint16_t load_u16(const uint8_t* p) {
    return *reinterpret_cast<const uint16_t*>(p);
}

template <int NC, bool HAS_M1>
__global__ __launch_bounds__(kThreads) void q8_dense_hip_kernel(const uint8_t* __restrict__ w0, float* __restrict__ y0,
                                                                int n_out0, const uint8_t* __restrict__ w1,
                                                                float* __restrict__ y1, int n_out1,
                                                                const uint8_t* __restrict__ x_q8_1, int n_in) {
    __shared__ __attribute__((aligned(16))) int sx_q[kMaxCols][kTileBlks][8];
    __shared__ float sx_d[kMaxCols][kTileBlks];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int blks0 = (n_out0 + kWaveRows - 1) / kWaveRows;
    const int blk = (int) blockIdx.x;

    const bool is_m1 = HAS_M1 && (blk >= blks0);
    const uint8_t* w = is_m1 ? w1 : w0;
    float* y = is_m1 ? y1 : y0;
    const int n_out = is_m1 ? n_out1 : n_out0;
    const int row = (is_m1 ? (blk - blks0) : blk) * kWaveRows + warp;
    const bool live_row = row < n_out;

    const int n_blks = n_in >> 5;
    const size_t xrow_bytes = (size_t) n_blks * kQ81Bytes;
    const size_t wrow_bytes = (size_t) n_blks * kQ80Bytes;
    const uint8_t* w_row = live_row ? (w + (size_t) row * wrow_bytes) : w;

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

    for (int b0 = 0; b0 < n_blks; b0 += kTileBlks) {
        const int tile_n = min(kTileBlks, n_blks - b0);
        // Cooperatively stage up to NC x tile_n q8_1 blocks into shared memory.
        const int total_x = NC * tile_n;
        for (int i = tid; i < total_x; i += kThreads) {
            const int c = i / tile_n;
            const int lb = i - c * tile_n;
            const uint8_t* xp = x_q8_1 + (size_t) c * xrow_bytes + (size_t) (b0 + lb) * kQ81Bytes;
            const uint16_t dh = load_u16(xp);
            const __half h = *reinterpret_cast<const __half*>(&dh);
            sx_d[c][lb] = __half2float(h);
            const int* xw = reinterpret_cast<const int*>(xp + 4);
#pragma unroll
            for (int k = 0; k < 8; ++k) sx_q[c][lb][k] = xw[k];
        }
        __syncthreads();

        if (live_row) {
#pragma unroll 1
            for (int lb = lane; lb < tile_n; lb += 32) {
                const uint8_t* wp = w_row + (size_t) (b0 + lb) * kQ80Bytes;
                const uint16_t dwh = load_u16(wp);
                const float dw = __half2float(*reinterpret_cast<const __half*>(&dwh));
                int wq[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) wq[k] = load_i32_u2(wp + 2 + k * 4);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    int dot = 0;
#pragma unroll
                    for (int k = 0; k < 8; ++k) dot = dot4_s8(wq[k], sx_q[c][lb][k], dot);
                    acc[c] = fmaf((float) dot, dw * sx_d[c][lb], acc[c]);
                }
            }
        }
        if (b0 + kTileBlks < n_blks) __syncthreads();
    }

    if (live_row) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float s = warp_sum_fixed(acc[c]);
            if (lane == 0) y[(size_t) c * n_out + row] = s;
        }
    }
}

template <bool HAS_M1>
inline void launch_nc(const uint8_t* w0, float* y0, int n_out0, const uint8_t* w1, float* y1, int n_out1,
                      const uint8_t* x_q8_1, int n_in, int ncols, hipStream_t s) {
    const int grid = (n_out0 + kWaveRows - 1) / kWaveRows + (HAS_M1 ? (n_out1 + kWaveRows - 1) / kWaveRows : 0);
    if (grid <= 0) return;
    switch (ncols) {
        case 1: q8_dense_hip_kernel<1, HAS_M1><<<grid, kThreads, 0, s>>>(w0, y0, n_out0, w1, y1, n_out1, x_q8_1, n_in); break;
        case 2: q8_dense_hip_kernel<2, HAS_M1><<<grid, kThreads, 0, s>>>(w0, y0, n_out0, w1, y1, n_out1, x_q8_1, n_in); break;
        case 3: q8_dense_hip_kernel<3, HAS_M1><<<grid, kThreads, 0, s>>>(w0, y0, n_out0, w1, y1, n_out1, x_q8_1, n_in); break;
        case 4: q8_dense_hip_kernel<4, HAS_M1><<<grid, kThreads, 0, s>>>(w0, y0, n_out0, w1, y1, n_out1, x_q8_1, n_in); break;
        case 5: q8_dense_hip_kernel<5, HAS_M1><<<grid, kThreads, 0, s>>>(w0, y0, n_out0, w1, y1, n_out1, x_q8_1, n_in); break;
        case 6: q8_dense_hip_kernel<6, HAS_M1><<<grid, kThreads, 0, s>>>(w0, y0, n_out0, w1, y1, n_out1, x_q8_1, n_in); break;
        case 7: q8_dense_hip_kernel<7, HAS_M1><<<grid, kThreads, 0, s>>>(w0, y0, n_out0, w1, y1, n_out1, x_q8_1, n_in); break;
        case 8: q8_dense_hip_kernel<8, HAS_M1><<<grid, kThreads, 0, s>>>(w0, y0, n_out0, w1, y1, n_out1, x_q8_1, n_in); break;
        default: break;
    }
}

}  // namespace basalt::kernels::hip_dtc

#endif
