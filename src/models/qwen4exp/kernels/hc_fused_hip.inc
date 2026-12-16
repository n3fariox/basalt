// src/models/qwen4exp/kernels/hc_fused_hip.inc - hc_fused.cu on HIP (gfx1201).  The fused read is TMA, mbarrier and
// thread-block-cluster code with no RDNA4 form, so hc_fused_supported() is false and the callers take the per-op
// reads (fused_gr, gr_read).  What stays: the 8-bit copies' registry and dequantiser (hc_fused_hc8.cuh, portable), and
// hc_fused_read at the 2048-wide shape, which is the FP8 mix read (hc_fp8_mix_hip.cu) as on CUDA.
#ifndef HC_FUSED_VARIANT   // the 2048-wide build (hc_fused_a3b.cu) adds nothing on HIP
namespace basalt::kernels {
namespace {
constexpr int G8 = 32;   // hc_fused_prims.cuh's: values a scale of a row's 8-bit copy covers
}  // namespace
}  // namespace basalt::kernels

#include "hc_fused_hc8.cuh"

namespace basalt::kernels {

bool hc_fused_q8_rows_ok() { return true; }
unsigned hc_fused_pub_arrivals() { return 0; }   // no read publishes counts on HIP
bool hc_fused_supported() { return false; }
void hc_fused_init() {}
void hc_fused_set_debug(unsigned long long*) {}

void hc_fused_read(const HcFusedArgs& a, void* stream) {
    if (a.n_embd == 2048 && hc_fp8_mix_has(a.w_down)) {
        if (!hc_fp8_mix_read(a, stream)) {
            basalt::log::error("basalt", "hc_fused_read: the FP8 read refused its arguments");
            std::exit(1);
        }
        return;
    }
    basalt::log::error("basalt", "hc_fused_read: the fused read (width %d) needs TMA, which HIP does not have", a.n_embd);
    std::exit(1);
}

namespace {
__global__ void hold_sms_kernel(volatile int* go, int* started) {
    extern __shared__ char hold_smem[];
    if (threadIdx.x == 0) {
        hold_smem[0] = 0;
        atomicAdd(started, 1);
        __threadfence_system();
        while (*go == 0) __builtin_amdgcn_s_sleep(127);
    }
}
}  // namespace
void hc_test_hold_sms(int k, int* go, int* started, void* stream) {
    constexpr int bytes = 64 * 1024;
    cudaFuncSetAttribute(hold_sms_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    hold_sms_kernel<<<k, 32, bytes, (cudaStream_t) stream>>>(go, started);
}

}  // namespace basalt::kernels
#endif
