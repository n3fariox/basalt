// src/kernels/cuda/scratch_warm.cu - see include/basalt/kernels/scratch_warm.hpp.
#include "basalt/kernels/scratch_warm.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

namespace basalt::kernels {

#if defined(BASALT_HIP)
namespace {

// A private array the compiler cannot keep in registers (indexed by a value it cannot see), so the kernel's private
// segment is about N words a lane.
template <int N>
__global__ void scratch_warm_kernel(int* out, int k) {
    volatile int a[N];
    for (int i = 0; i < N; i += 64) a[i] = i ^ k;
    if (k < 0) out[threadIdx.x] = a[(threadIdx.x * 7 + k) % N];
}

template <int N>
cudaError_t warm(cudaStream_t s, int* out) {
    // as many blocks as the card holds waves: the buffer is sized for the waves that can run at once
    scratch_warm_kernel<N><<<4096, 256, 0, s>>>(out, 1);
    return cudaGetLastError();
}

}  // namespace

bool scratch_warm(void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    int* out = nullptr;
    if (cudaMalloc(&out, 256 * sizeof(int)) != cudaSuccess) {
        (void) cudaGetLastError();
        basalt::log::warn("basalt hip", "scratch warm: no device buffer");
        return false;
    }
    // private sizes from 64 B to 2 KiB a lane (the decode window's largest is the one-row verify attention's, 1.9 KiB),
    // in steps of about a quarter: the buffer's size is not monotonic in the private size (the runtime caps the waves it
    // sizes for), so each step may be the one that grows it most.  Every step costs VRAM: the buffer holds its largest.
    cudaError_t e = cudaSuccess;
    const auto run = [&](cudaError_t r) { if (e == cudaSuccess) e = r; };
    run(warm<16>(s, out));   run(warm<20>(s, out));   run(warm<24>(s, out));   run(warm<32>(s, out));
    run(warm<40>(s, out));   run(warm<48>(s, out));   run(warm<56>(s, out));   run(warm<64>(s, out));
    run(warm<80>(s, out));   run(warm<96>(s, out));   run(warm<112>(s, out));  run(warm<128>(s, out));
    run(warm<160>(s, out));  run(warm<192>(s, out));  run(warm<224>(s, out));  run(warm<256>(s, out));
    run(warm<320>(s, out));  run(warm<384>(s, out));  run(warm<448>(s, out));  run(warm<512>(s, out));
    const cudaError_t se = cudaStreamSynchronize(s);
    cudaFree(out);
    if (e == cudaSuccess) e = se;
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        basalt::log::warn("basalt hip", "scratch warm: %s", cudaGetErrorString(e));
        return false;
    }
    return true;
}
#else
bool scratch_warm(void*) { return true; }
#endif

}  // namespace basalt::kernels
