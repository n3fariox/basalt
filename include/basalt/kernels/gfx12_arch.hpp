// include/basalt/kernels/gfx12_arch.hpp - whether the current HIP device is RDNA4 (gfx12), whose native WMMA kernels
// replace some CUDA ports that run their mma.sync / ldmatrix through shuffle emulation.  BASALT_NO_GFX12=1 keeps
// the ports (for a comparison).
#pragma once

#if defined(BASALT_HIP)
#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdlib>
#include <cstring>

namespace basalt::kernels {
inline bool gfx12_device(int dev) {
    static std::atomic<int> known[64];   // 0 unknown, 1 no, 2 yes
    if (dev < 0 || dev >= 64) return false;
    int v = known[dev].load(std::memory_order_relaxed);
    if (!v) {
        hipDeviceProp_t p{};
        const char* off = std::getenv("BASALT_NO_GFX12");
        const bool yes = hipGetDeviceProperties(&p, dev) == hipSuccess && std::strncmp(p.gcnArchName, "gfx12", 5) == 0 &&
                         !(off && off[0] == '1');
        (void) hipGetLastError();
        v = yes ? 2 : 1;
        known[dev].store(v, std::memory_order_relaxed);
    }
    return v == 2;
}
inline bool gfx12_device() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) { (void) hipGetLastError(); return false; }
    return gfx12_device(dev);
}
}  // namespace basalt::kernels
#endif
