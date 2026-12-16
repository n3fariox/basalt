// src/models/qwen4exp/kernels/hc_fp8_mix_hip.cu - HIP (gfx1201) form of hc_fp8_mix.cu: the 2048-wide hyper-connection
// read on the pack's E4M3 copies of w_down / w_up (one BF16 scale a row).  The CUDA build's chain is TMA and
// block-scaled tensor-core code with no RDNA4 form; this one computes the same operations (hc_fp8_mix.hpp) on CUDA-core
// style kernels in FP32, with the weights dequantized exactly (code * scale) and the activations kept in FP32 (the
// CUDA chain rounds them to E4M3), so its outputs are close to, not the bits of, the CUDA chain's.  The mix reads the
// normalized rows rounded to BF16 as the CUDA chain's epilogue does.
//
//   combine:  R' = R + bo * 2 sigmoid(inj / 4) (bo the block output or the experts' combine), R_out <- R',
//             xn = R' * rsqrt(mean(R'^2) + eps) * w_norm                       one block a stream row
//   down:     lo[k] = silu(w_down[k] . xn / 4), inject[c] = w_inject[c] . xn    one block a row, tokens in chunks
//   up/mix:   mixed[d] = 1/4 sum_c bf16(xn[c,d]) * sigmoid(w_up[c*W + d] . lo)  one wave an up row
#include "basalt/log.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "hc_fp8_mix_internal.hpp"

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace basalt::kernels {
namespace {

namespace hi = hc_fp8_mix_internal;
constexpr int kW = hi::kWidth, kR = hi::kRank, kS = hi::kStreams, kTotal = hi::kTotal;
constexpr int kMaxColumns = 512;
constexpr int kMaxParts = 16;

struct Fp8Copy {
    const std::uint8_t* codes;
    const std::uint16_t* scales;
};

struct Scratch {
    float* xn;   // [m][4W] FP32 normalized rows
    float* lo;   // [m][R]
};
constexpr std::size_t kXnBytes = (std::size_t) kMaxColumns * kTotal * 4;
constexpr std::size_t kLoBytes = (std::size_t) kMaxColumns * kR * 4;
constexpr std::size_t kSlotBytes = kXnBytes + kLoBytes;
constexpr int kSlots = 2;

std::mutex g_mu;
std::unordered_map<const void*, Fp8Copy> g_copies;
std::unordered_map<int, char*> g_scratch;
int g_slot = 0;

char* scratch_base(bool allocate) {
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lock(g_mu);
    char*& base = g_scratch[dev];
    if (base == nullptr && allocate && cudaMalloc(&base, kSlots * kSlotBytes) != cudaSuccess) base = nullptr;
    if (base == nullptr) {
        basalt::log::error("basalt", "hc read: no VRAM for the reads' scratch on device %d", dev);
        std::abort();
    }
    return base;
}

Scratch scratch() {
    char* p = scratch_base(false) + (std::size_t) g_slot * kSlotBytes;
    g_slot = (g_slot + 1) % kSlots;
    return Scratch{reinterpret_cast<float*>(p), reinterpret_cast<float*>(p + kXnBytes)};
}

__device__ __forceinline__ float bf16_to_f(std::uint16_t b) { return __uint_as_float((unsigned) b << 16); }

__device__ __forceinline__ float bf16_round(float x) {
    unsigned u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return x;   // NaN
    u += 0x7fffu + ((u >> 16) & 1u);
    return __uint_as_float(u & 0xffff0000u);
}

// E4M3 (fn): bias 7, no infinities, 0x7f / 0xff NaN
__device__ __forceinline__ float e4m3_to_f(unsigned c) {
    const unsigned e = (c >> 3) & 15u, m = c & 7u;
    float v;
    if (e == 0)
        v = (float) m * 0.001953125f;   // m / 8 * 2^-6
    else if (e == 15 && m == 7)
        v = __uint_as_float(0x7fc00000u);
    else
        v = __uint_as_float(((e + 120u) << 23) | (m << 20));
    return (c & 0x80u) ? -v : v;
}

__device__ __forceinline__ float sigmoidf_(float x) { return 1.F / (1.F + __expf(-x)); }

template <int Threads>
__device__ __forceinline__ float block_sum(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    __syncthreads();
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float s = 0.F;
#pragma unroll
    for (int w = 0; w < Threads / 32; ++w) s += red[w];
    return s;
}

struct Inputs {
    const float* R;
    float* R_out;
    const float* bo;
    const float* c_parts;
    const float* c_w;
    const float* c_shared;
    int c_k;
    const float* inj_prev;
    const float* w_norm;
    float eps;
    int m;
    int mode;   // 0 none, 1 block output, 2 experts' combine
};

// one block a stream row (token t = blockIdx.x / 4, stream c = blockIdx.x % 4)
constexpr int kCombineThreads = 256;
constexpr int kPerThread = kW / kCombineThreads;   // 8
__global__ void __launch_bounds__(kCombineThreads) combine_kernel(Inputs in, float* xn) {
    __shared__ float red[kCombineThreads / 32];
    const int row = blockIdx.x, t = row / kS, c = row % kS;
    const float* r = in.R + (std::int64_t) row * kW;
    float v[kPerThread];
    float sq = 0.F;
    const float gate = in.mode != 0 ? 2.F * sigmoidf_(in.inj_prev[row] * .25F) : 0.F;
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
        const int d = threadIdx.x + i * kCombineThreads;
        float x = r[d];
        if (in.mode == 1) {
            x = fmaf(in.bo[(std::int64_t) t * kW + d], gate, x);
        } else if (in.mode == 2) {
            const float* p = in.c_parts + (std::int64_t) t * in.c_k * kW + d;
            const float* w = in.c_w + t * in.c_k;
            float b = p[0] * w[0];
            for (int j = 1; j < in.c_k; ++j) b = fmaf(p[(std::int64_t) j * kW], w[j], b);
            if (in.c_shared != nullptr) b += in.c_shared[(std::int64_t) t * kW + d];
            x = fmaf(b, gate, x);
        }
        v[i] = x;
        sq += x * x;
    }
    const float total = block_sum<kCombineThreads>(sq, red);
    const float inv = rsqrtf(total / (float) kW + in.eps);
    float* out = xn + (std::int64_t) row * kW;
    float* dst = (in.mode != 0 || in.R_out != in.R) ? in.R_out + (std::int64_t) row * kW : nullptr;
    const float* g = in.w_norm + (std::int64_t) c * kW;
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
        const int d = threadIdx.x + i * kCombineThreads;
        if (dst != nullptr) dst[d] = v[i];
        out[d] = v[i] * inv * g[d];
    }
}

// rows 0..R-1: the down rows (E4M3 [R][4W], BF16 scale a row) -> silu(dot / 4) into lo; rows R..R+3: the injection
// rows (BF16 [4][4W]) -> raw dots into inject_out.  blockIdx.y: a chunk of kDownTokens tokens.
constexpr int kDownThreads = 256;
constexpr int kDownTokens = 8;
constexpr int kDownPer = kTotal / kDownThreads;   // 32
__global__ void __launch_bounds__(kDownThreads) down_kernel(const std::uint8_t* codes, const std::uint16_t* scales,
                                                            const std::uint16_t* inject, const float* xn, float* lo,
                                                            float* inject_out, int m) {
    __shared__ float red[kDownThreads / 32];
    const int row = blockIdx.x;
    const bool is_inject = row >= kR;
    float w[kDownPer];
    if (!is_inject) {
        const std::uint8_t* q = codes + (std::int64_t) row * kTotal;
#pragma unroll
        for (int i = 0; i < kDownPer; ++i) w[i] = e4m3_to_f(q[threadIdx.x + i * kDownThreads]);
    } else {
        const std::uint16_t* q = inject + (std::int64_t) (row - kR) * kTotal;
#pragma unroll
        for (int i = 0; i < kDownPer; ++i) w[i] = bf16_to_f(q[threadIdx.x + i * kDownThreads]);
    }
    const float scale = is_inject ? 1.F : bf16_to_f(scales[row]);
    const int t0 = blockIdx.y * kDownTokens;
    for (int t = t0; t < t0 + kDownTokens && t < m; ++t) {
        const float* x = xn + (std::int64_t) t * kTotal;
        float acc = 0.F;
#pragma unroll
        for (int i = 0; i < kDownPer; ++i) acc = fmaf(w[i], x[threadIdx.x + i * kDownThreads], acc);
        const float dot = block_sum<kDownThreads>(acc, red) * scale;
        if (threadIdx.x == 0) {
            if (is_inject) {
                inject_out[t * kS + (row - kR)] = dot;
            } else {
                const float z = dot * .25F;
                lo[(std::int64_t) t * kR + row] = z * sigmoidf_(z);
            }
        }
    }
}

// one wave a feature's stream row: block = kUpFeatures features x 4 streams; lane holds kR / 32 = 8 weights
constexpr int kUpFeatures = 2;
constexpr int kUpThreads = kUpFeatures * kS * 32;   // 256
__global__ void __launch_bounds__(kUpThreads) up_kernel(const std::uint8_t* codes, const std::uint16_t* scales,
                                                        const float* xn, const float* lo, float* mixed, int m) {
    __shared__ float gates[kUpFeatures * kS];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int f = warp / kS, c = warp % kS;
    const int d = blockIdx.x * kUpFeatures + f;
    const std::int64_t row = (std::int64_t) c * kW + d;
    constexpr int kPer = kR / 32;
    float w[kPer];
    const std::uint8_t* q = codes + row * kR + lane * kPer;
#pragma unroll
    for (int i = 0; i < kPer; ++i) w[i] = e4m3_to_f(q[i]);
    const float scale = bf16_to_f(scales[row]);
    for (int t = 0; t < m; ++t) {
        const float* l = lo + (std::int64_t) t * kR + lane * kPer;
        float acc = 0.F;
#pragma unroll
        for (int i = 0; i < kPer; ++i) acc = fmaf(w[i], l[i], acc);
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor(acc, o, 32);
        if (lane == 0) {
            const float x = bf16_round(xn[(std::int64_t) t * kTotal + row]);
            gates[warp] = sigmoidf_(acc * scale) * x;
        }
        __syncthreads();
        if (threadIdx.x < kUpFeatures) {
            const int ff = threadIdx.x;
            float s = 0.F;
#pragma unroll
            for (int cc = 0; cc < kS; ++cc) s += gates[ff * kS + cc];
            mixed[(std::int64_t) t * kW + blockIdx.x * kUpFeatures + ff] = s * .25F;
        }
        __syncthreads();
    }
}

struct Read {
    Inputs in;
    Fp8Copy down, up;
    const std::uint16_t* inject;
    float* inject_out;
    float* mixed;
};

bool prepare_read(const HcFusedArgs& a, Read& r) {
    {
        std::lock_guard<std::mutex> lock(g_mu);
        const auto d = g_copies.find(a.w_down), u = g_copies.find(a.w_up);
        if (d == g_copies.end() || u == g_copies.end()) return false;
        r.down = d->second;
        r.up = u->second;
    }
    if (a.T < 1 || a.T > kMaxColumns || a.n_embd != kW || (a.apply && a.inj_prev == nullptr) ||
        (a.c_parts != nullptr && (a.c_k < 1 || a.c_k > kMaxParts)) || (a.w_inject != nullptr && a.inject_out == nullptr)) {
        basalt::log::error("basalt", "hc read: invalid read (%d tokens at width %d)", a.T, a.n_embd);
        std::abort();
    }
    const int mode = !a.apply ? 0 : a.c_parts != nullptr ? 2 : 1;
    r.in = Inputs{a.R, a.R_out, a.bo_prev, a.c_parts, a.c_w, a.c_shared, a.c_k, a.inj_prev, a.w_norm, a.eps, a.T, mode};
    r.inject = a.w_inject;
    r.inject_out = a.w_inject != nullptr ? a.inject_out : nullptr;
    r.mixed = a.mixed;
    return true;
}

void launch(const Read& r, cudaStream_t stream) {
    const int m = r.in.m;
    const Scratch s = scratch();
    combine_kernel<<<m * kS, kCombineThreads, 0, stream>>>(r.in, s.xn);
    const int rows = kR + (r.inject != nullptr ? kS : 0);
    down_kernel<<<dim3(rows, (m + kDownTokens - 1) / kDownTokens), kDownThreads, 0, stream>>>(
        r.down.codes, r.down.scales, r.inject, s.xn, s.lo, r.inject_out, m);
    up_kernel<<<kW / kUpFeatures, kUpThreads, 0, stream>>>(r.up.codes, r.up.scales, s.xn, s.lo, r.mixed, m);
}

}  // namespace

void hc_fp8_mix_register(const void* w, const std::uint8_t* codes, const std::uint16_t* scales) {
    scratch_base(true);
    std::lock_guard<std::mutex> lock(g_mu);
    g_copies[w] = Fp8Copy{codes, scales};
}

bool hc_fp8_mix_has(const void* w) {
    std::lock_guard<std::mutex> lock(g_mu);
    return g_copies.count(w) != 0;
}

bool hc_fp8_mix_read(const HcFusedArgs& a, void* stream_) {
    const cudaStream_t stream = (cudaStream_t) stream_;
    Read r{};
    if (!prepare_read(a, r)) return false;
    launch(r, stream);
    if (a.xq != nullptr) native_quantize_q8_1(a.mixed, a.xq, a.n_embd, a.T, stream);
    if (cudaGetLastError() != cudaSuccess) {
        basalt::log::error("basalt", "hc read: launch failed");
        std::abort();
    }
    return true;
}

namespace hc_fp8_mix_internal {

// one route on HIP: every route is the read above
bool read_on(const HcFusedArgs& a, Route, void* stream) {
    Read r{};
    if (!prepare_read(a, r)) return false;
    launch(r, (cudaStream_t) stream);
    return true;
}

// the stream route's kernels are not split on HIP: the down call runs the whole read, the up call nothing
bool stream_kernel(const HcFusedArgs& a, bool up, void* stream) {
    Read r{};
    if (!prepare_read(a, r)) return false;
    if (!up) launch(r, (cudaStream_t) stream);
    return true;
}

}  // namespace hc_fp8_mix_internal

}  // namespace basalt::kernels
