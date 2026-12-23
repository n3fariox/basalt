// include/basalt/hip_shim/cuda_runtime.h - CUDA runtime/device compatibility shim for ROCm/HIP builds.
#pragma once

#if !defined(__HIP_PLATFORM_AMD__)
#define __HIP_PLATFORM_AMD__ 1
#endif

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/library_types.h>
// the CUDA library data types (cuBLAS's names), as HIP spells them
using cudaDataType_t = hipDataType;
#define CUDA_R_16F HIP_R_16F
#define CUDA_R_16BF HIP_R_16BF
#define CUDA_R_32F HIP_R_32F
#ifdef __noinline__
#undef __noinline__
#endif

#include "basalt/platform/hip_device_map.hpp"
#include <cstdint>
#include <cstdlib>
#include <tuple>
#include <type_traits>

// Types
using cudaError_t = hipError_t;
using cudaStream_t = hipStream_t;
using cudaEvent_t = hipEvent_t;
using cudaGraph_t = hipGraph_t;
using cudaGraphExec_t = hipGraphExec_t;
using cudaDeviceProp = hipDeviceProp_t;
using cudaFuncAttributes = hipFuncAttributes;
using cudaPointerAttributes = hipPointerAttribute_t;
using cudaMemcpyKind = hipMemcpyKind;
using cudaDeviceAttr = hipDeviceAttribute_t;
using cudaFuncAttribute = hipFuncAttribute;
using cudaStreamCaptureStatus = hipStreamCaptureStatus;
using cudaFunction_t = hipFunction_t;

// Error codes
#define cudaSuccess hipSuccess
#define cudaErrorNotReady hipErrorNotReady
#define cudaErrorInvalidDevice hipErrorInvalidDevice
#define cudaErrorInvalidValue hipErrorInvalidValue
#define cudaErrorMemoryAllocation hipErrorMemoryAllocation
#define cudaErrorPeerAccessAlreadyEnabled hipErrorPeerAccessAlreadyEnabled

// Memcpy kinds
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyDefault hipMemcpyDefault

// Stream / event / allocation / capture / pointer flags
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaHostAllocDefault hipHostMallocDefault
#define cudaHostAllocMapped hipHostMallocMapped
#define cudaHostAllocPortable hipHostMallocPortable
#define cudaHostRegisterMapped hipHostRegisterMapped
#define cudaHostRegisterPortable hipHostRegisterPortable
#define cudaMemoryTypeHost hipMemoryTypeHost
#define cudaMemoryTypeDevice hipMemoryTypeDevice
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define cudaStreamCaptureModeRelaxed hipStreamCaptureModeRelaxed
#define cudaStreamCaptureStatusNone hipStreamCaptureStatusNone
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#define cudaFuncAttributePreferredSharedMemoryCarveout hipFuncAttributePreferredSharedMemoryCarveout
#define cudaSharedmemCarveoutMaxShared 100

// Device attributes
#define cudaDevAttrComputeCapabilityMajor hipDeviceAttributeComputeCapabilityMajor
#define cudaDevAttrComputeCapabilityMinor hipDeviceAttributeComputeCapabilityMinor
#define cudaThreadExchangeStreamCaptureMode hipThreadExchangeStreamCaptureMode
#define cudaStreamCaptureMode hipStreamCaptureMode
#define cudaEventRecordExternal hipEventRecordExternal
#define cudaEventRecordWithFlags hipEventRecordWithFlags
#define cudaEventWaitExternal hipEventWaitExternal
#define cudaEventBlockingSync hipEventBlockingSync
#define cudaErrorStreamCaptureUnsupported hipErrorStreamCaptureUnsupported
#define cudaErrorStreamCaptureInvalidated hipErrorStreamCaptureInvalidated
#define cudaDeviceSetLimit hipDeviceSetLimit
#define cudaLimitStackSize hipLimitStackSize
#define cudaDevAttrConcurrentKernels hipDeviceAttributeConcurrentKernels
#define cudaDevAttrAsyncEngineCount hipDeviceAttributeAsyncEngineCount
#define cudaGraphUpload hipGraphUpload
#define cudaGraphCreate hipGraphCreate
#define cudaGraphInstantiateFlagUseNodePriority hipGraphInstantiateFlagUseNodePriority
#define cudaStreamLegacy hipStreamLegacy
#define cudaDeviceScheduleSpin hipDeviceScheduleSpin
#define cudaDeviceMapHost hipDeviceMapHost
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define cudaDevAttrMaxSharedMemoryPerMultiprocessor hipDeviceAttributeMaxSharedMemoryPerMultiprocessor
#define cudaDevAttrGlobalMemoryBusWidth hipDeviceAttributeMemoryBusWidth
#define cudaDevAttrMemoryClockRate hipDeviceAttributeMemoryClockRate
#define cudaDevAttrReservedSharedMemoryPerBlock hipDeviceAttributeReservedSharedMemPerBlock
#define cudaDevAttrMaxSharedMemoryPerBlockOptin hipDeviceAttributeSharedMemPerBlockOptin
#define cudaDevAttrWarpSize hipDeviceAttributeWarpSize
#define cudaDevAttrIntegrated hipDeviceAttributeIntegrated
#define cudaDevAttrCooperativeLaunch hipDeviceAttributeCooperativeLaunch
#define cudaDevAttrUnifiedAddressing hipDeviceAttributeUnifiedAddressing
#define cudaDeviceDisablePeerAccess hipDeviceDisablePeerAccess
#define cudaErrorSetOnActiveProcess hipErrorSetOnActiveProcess
#define cudaErrorNoKernelImageForDevice hipErrorNoBinaryForGpu
#define cudaErrorInvalidDeviceFunction hipErrorInvalidDeviceFunction
#define cudaErrorInvalidClusterSize hipErrorNotSupported
#define cudaErrorNotSupported hipErrorNotSupported

#ifndef __grid_constant__
#define __grid_constant__
#endif

// Runtime API mappings
#define cudaMalloc hipMalloc
#define cudaFree hipFree
// Pinned host memory is coherent (fine-grained): the engine's doorbells, records and abort words are host words that a
// kernel polls or writes while the other side runs, and hipHostMalloc's default (HIP_HOST_COHERENT=0) lets the GPU
// cache them, so a wait never sees the update.  CUDA's pinned memory is coherent.
template <typename T>
inline hipError_t basalt_host_alloc(T** p, size_t bytes, unsigned int flags = 0) {
    return hipHostMalloc(reinterpret_cast<void**>(p), bytes, (flags & ~hipHostMallocNonCoherent) | hipHostMallocCoherent);
}
#define cudaMallocHost basalt_host_alloc
#define cudaHostAlloc basalt_host_alloc
#define cudaFreeHost hipHostFree
#define cudaHostRegister hipHostRegister
#define cudaHostUnregister hipHostUnregister
#define cudaHostGetDevicePointer hipHostGetDevicePointer
#define cudaMemGetInfo hipMemGetInfo
#define cudaMemcpy hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync

#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync

#define cudaDeviceGetStreamPriorityRange hipDeviceGetStreamPriorityRange
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaStreamCreate hipStreamCreate
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamCreateWithPriority hipStreamCreateWithPriority
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamQuery hipStreamQuery
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaStreamBeginCapture hipStreamBeginCapture
#define cudaStreamEndCapture hipStreamEndCapture
#define cudaStreamIsCapturing hipStreamIsCapturing
#define cudaEventCreate hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDestroy hipEventDestroy
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventQuery hipEventQuery
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaGraphDestroy hipGraphDestroy
#define cudaGraphExecDestroy hipGraphExecDestroy
#define cudaGraphGetNodes hipGraphGetNodes
// CUDA 12's cudaGraphExecUpdate (one result struct) over HIP's (error node and result apart)
struct cudaGraphExecUpdateResultInfo {
    hipGraphExecUpdateResult result;
    hipGraphNode_t errorNode;
    hipGraphNode_t errorFromNode;
};
inline cudaError_t cudaGraphExecUpdate(cudaGraphExec_t exec, cudaGraph_t graph, cudaGraphExecUpdateResultInfo* info) {
    hipGraphNode_t err = nullptr;
    hipGraphExecUpdateResult r = hipGraphExecUpdateSuccess;
    const hipError_t e = hipGraphExecUpdate(exec, graph, &err, &r);
    if (info) { info->result = r; info->errorNode = err; info->errorFromNode = nullptr; }
    return e;
}
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* exec, cudaGraph_t graph, unsigned long long flags = 0) {
    return hipGraphInstantiateWithFlags(exec, graph, flags);
}
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* exec, cudaGraph_t graph, hipGraphNode_t* errNode,
                                        char* logBuffer, size_t bufferSize) {
    return hipGraphInstantiate(exec, graph, errNode, logBuffer, bufferSize);
}
#define cudaGraphInstantiateWithFlags hipGraphInstantiateWithFlags
// HIP under Windows holds a stream's work back until a call on that stream asks for its state (a kernel spinning on
// a host word was seen not to start within a second of its launch): a graph's kernels wait on doorbells the host
// raises as it sees their progress, so the launch hands the work to the GPU at once.  The query's "not ready"
// leaves no error behind.
inline hipError_t basalt_flush_stream(hipStream_t s) {
    const hipError_t before = hipPeekAtLastError();
    const hipError_t q = hipStreamQuery(s);
    if (q == hipErrorNotReady && before == hipSuccess) (void) hipGetLastError();
    return hipSuccess;
}
// HIP under Windows refuses a 2-D copy (invalid argument) whose rows cross from one mapped piece of a virtual-memory
// range (hipMemCreate + hipMemMap: the elastic K/V pools) into the next; the same bytes copy as smaller 2-D copies that
// stay inside a piece.  A refused copy is halved by rows until each part goes through (a single row as a 1-D copy), so
// only the parts at a piece boundary are split.
template <typename Copy2D, typename Copy1D>
inline hipError_t basalt_copy2d_split(char* dst, size_t dpitch, const char* src, size_t spitch, size_t width,
                                      size_t height, Copy2D copy2d, Copy1D copy1d) {
    if (height == 0) return hipSuccess;
    if (height == 1) return copy1d(dst, src, width);
    const hipError_t e = copy2d(dst, dpitch, src, spitch, width, height);
    if (e != hipErrorInvalidValue) return e;
    (void) hipGetLastError();
    const size_t h = height / 2;
    const hipError_t a = basalt_copy2d_split(dst, dpitch, src, spitch, width, h, copy2d, copy1d);
    if (a != hipSuccess) return a;
    return basalt_copy2d_split(dst + h * dpitch, dpitch, src + h * spitch, spitch, width, height - h, copy2d, copy1d);
}
inline cudaError_t cudaMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height,
                                     cudaMemcpyKind kind, cudaStream_t s = nullptr);
inline cudaError_t cudaMemcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height,
                                cudaMemcpyKind kind) {
    const hipError_t e = hipMemcpy2D(dst, dpitch, src, spitch, width, height, kind);
    if (e != hipErrorInvalidValue || !dst || !src || width > dpitch || width > spitch) return e;
    (void) hipGetLastError();
    // the parts queued on the null stream, then one wait: a synchronous copy per part costs tens of microseconds
    const hipError_t q = cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, kind, nullptr);
    const hipError_t w = hipStreamSynchronize(nullptr);
    return q != hipSuccess ? q : w;
}
inline cudaError_t cudaMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height,
                                     cudaMemcpyKind kind, cudaStream_t s) {
    const hipError_t e = hipMemcpy2DAsync(dst, dpitch, src, spitch, width, height, kind, s);
    if (e != hipErrorInvalidValue || !dst || !src || width > dpitch || width > spitch) return e;
    (void) hipGetLastError();
    return basalt_copy2d_split(
        static_cast<char*>(dst), dpitch, static_cast<const char*>(src), spitch, width, height,
        [&](char* d, size_t dp, const char* sp, size_t spp, size_t w, size_t h) {
            return hipMemcpy2DAsync(d, dp, sp, spp, w, h, kind, s);
        },
        [&](char* d, const char* sp, size_t w) { return hipMemcpyAsync(d, sp, w, kind, s); });
}
// hipMemset2DAsync refuses some shapes with hipErrorInvalidValue that CUDA takes (seen: the K/V zeroing of a
// shared range's tenant at a 32K context, a 2 KB row every 40 KB), as hipMemcpy2DAsync does: split the rows the same
// way, down to plain memsets
inline cudaError_t cudaMemset2DAsync(void* dst, size_t pitch, int value, size_t width, size_t height, cudaStream_t s = nullptr) {
    const hipError_t e = hipMemset2DAsync(dst, pitch, value, width, height, s);
    if (e != hipErrorInvalidValue || !dst || width > pitch) return e;
    (void) hipGetLastError();
    return basalt_copy2d_split(
        static_cast<char*>(dst), pitch, static_cast<const char*>(nullptr), 0, width, height,
        [&](char* d, size_t dp, const char*, size_t, size_t w, size_t h) { return hipMemset2DAsync(d, dp, value, w, h, s); },
        [&](char* d, const char*, size_t w) { return hipMemsetAsync(d, value, w, s); });
}
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t exec, cudaStream_t s) {
    const hipError_t e = hipGraphLaunch(exec, s);
    if (e == hipSuccess) (void) basalt_flush_stream(s);
    return e;
}
template <typename F>
inline cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attr, F func) {
    const hipError_t e = hipFuncGetAttributes(attr, reinterpret_cast<const void*>(func));
    // ptxVersion / binaryVersion are CUDA's "this kernel has its sm_80+ / sm_90+ body" tests; under HIP those bodies
    // are compiled out, so they read 0 here and every such gate takes its non-CUDA path
    if (e == hipSuccess && attr != nullptr) { attr->ptxVersion = 0; attr->binaryVersion = 0; }
    return e;
}
template <typename F>
inline cudaError_t cudaFuncSetAttribute(F func, cudaFuncAttribute attr, int value) {
    // The carveout is a scheduling hint with no RDNA counterpart; refusing it would leave a sticky error
    // that the callers' later launch checks would report as a kernel failure.
    if (attr == hipFuncAttributePreferredSharedMemoryCarveout) return hipSuccess;
    return hipFuncSetAttribute(reinterpret_cast<const void*>(func), attr, value);
}
template <typename F>
inline cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* numBlocks, F func, int blockSize,
                                                                 size_t dynamicSMemSize) {
    return hipOccupancyMaxActiveBlocksPerMultiprocessor(
        numBlocks, reinterpret_cast<const void*>(func), blockSize, dynamicSMemSize);
}
#define cudaPointerGetAttributes hipPointerGetAttributes
#define cudaDriverGetVersion hipDriverGetVersion
#define cudaRuntimeGetVersion hipRuntimeGetVersion
template <typename F>
inline cudaError_t cudaLaunchKernel(F func, dim3 grid, dim3 block, void** args, size_t smem = 0,
                                    cudaStream_t stream = nullptr) {
    return hipLaunchKernel(reinterpret_cast<const void*>(func), grid, block, args, smem, stream);
}
template <typename F>
inline cudaError_t cudaLaunchCooperativeKernel(F func, dim3 grid, dim3 block, void** args, size_t smem = 0,
                                               cudaStream_t stream = nullptr) {
    return hipLaunchCooperativeKernel(reinterpret_cast<const void*>(func), grid, block, args,
                                      static_cast<unsigned>(smem), stream);
}
#define cudaGetLastError hipGetLastError
#define cudaPeekAtLastError hipPeekAtLastError
#define cudaGetErrorString hipGetErrorString
#define cudaDevAttrMaxSharedMemoryPerBlock hipDeviceAttributeMaxSharedMemoryPerBlock

// cudaLaunchKernelEx. HIP has no programmatic dependent launch: that attribute is dropped, so the kernel
// starts after its predecessor completes (the ordering PDL kernels already wait for). Device-side
// griddepcontrol helpers compile to nothing for HIP. Thread-block clusters do not exist on RDNA, so a
// cluster dimension other than 1x1x1 is refused rather than launched with different semantics.
enum cudaLaunchAttributeID {
    cudaLaunchAttributeIgnore = 0,
    cudaLaunchAttributeCooperative = 2,
    cudaLaunchAttributeClusterDimension = 4,
    cudaLaunchAttributeProgrammaticStreamSerialization = 6,
    cudaLaunchAttributePriority = 8,
};
union cudaLaunchAttributeValue {
    int programmaticStreamSerializationAllowed;
    int cooperative;
    int priority;
    struct { unsigned x, y, z; } clusterDim;
    char pad[64];
};
struct cudaLaunchAttribute {
    cudaLaunchAttributeID id;
    cudaLaunchAttributeValue val;
};
struct cudaLaunchConfig_t {
    dim3 gridDim;
    dim3 blockDim;
    size_t dynamicSmemBytes = 0;
    cudaStream_t stream = nullptr;
    cudaLaunchAttribute* attrs = nullptr;
    unsigned int numAttrs = 0;
};
template <typename... Params, typename... Args>
inline cudaError_t cudaLaunchKernelEx(const cudaLaunchConfig_t* config, void (*kernel)(Params...), Args&&... args) {
    if (!config || !kernel) return hipErrorInvalidValue;
    bool cooperative = false;
    for (unsigned i = 0; i < config->numAttrs; ++i) {
        const auto& a = config->attrs[i];
        if (a.id == cudaLaunchAttributeCooperative && a.val.cooperative) cooperative = true;
        if (a.id == cudaLaunchAttributeClusterDimension &&
            (a.val.clusterDim.x > 1 || a.val.clusterDim.y > 1 || a.val.clusterDim.z > 1))
            return hipErrorNotSupported;
    }
    // the arguments converted to the kernel's parameter types, passed by address (no <<<>>>: host-only
    // translation units include this header too)
    std::tuple<std::decay_t<Params>...> values(static_cast<Params>(args)...);
    return std::apply(
        [&](auto&... v) {
            void* pointers[] = {static_cast<void*>(&v)..., nullptr};
            // a cooperative grid is co-resident (its blocks wait on each other), so it must launch as one
            return cooperative ? hipLaunchCooperativeKernel(reinterpret_cast<const void*>(kernel), config->gridDim,
                                                            config->blockDim, pointers,
                                                            static_cast<unsigned>(config->dynamicSmemBytes), config->stream)
                               : hipLaunchKernel(reinterpret_cast<const void*>(kernel), config->gridDim, config->blockDim,
                                                 pointers, config->dynamicSmemBytes, config->stream);
        },
        values);
}
template <typename F>
inline cudaError_t cudaOccupancyMaxActiveClusters(int* clusters, F, const cudaLaunchConfig_t*) {
    if (clusters) *clusters = 0;
    return hipErrorNotSupported;
}

// __device__ symbols: HIP takes the symbol's address where CUDA takes the symbol itself.
template <typename T>
inline cudaError_t cudaGetSymbolAddress(void** ptr, const T& symbol) {
    return hipGetSymbolAddress(ptr, HIP_SYMBOL(symbol));
}
template <typename T>
inline cudaError_t cudaMemcpyToSymbol(const T& symbol, const void* src, size_t bytes, size_t offset = 0,
                                      cudaMemcpyKind kind = hipMemcpyHostToDevice) {
    return hipMemcpyToSymbol(HIP_SYMBOL(symbol), src, bytes, offset, kind);
}
template <typename T>
inline cudaError_t cudaMemcpyToSymbolAsync(const T& symbol, const void* src, size_t bytes, size_t offset,
                                           cudaMemcpyKind kind, cudaStream_t stream = nullptr) {
    return hipMemcpyToSymbolAsync(HIP_SYMBOL(symbol), src, bytes, offset, kind, stream);
}
template <typename T>
inline cudaError_t cudaMemcpyFromSymbol(void* dst, const T& symbol, size_t bytes, size_t offset = 0,
                                        cudaMemcpyKind kind = hipMemcpyDeviceToHost) {
    return hipMemcpyFromSymbol(dst, HIP_SYMBOL(symbol), bytes, offset, kind);
}

// HIP discovery initializes the runtime, so changing visibility afterwards cannot renumber it.
inline cudaError_t cudaGetDeviceCount(int* count) {
    if (!count) return hipErrorInvalidValue;
    const auto& map = basalt::platform::hip_device_map;
    if (!map.selected()) return hipGetDeviceCount(count);
    *count = map.count();
    return hipSuccess;
}
inline cudaError_t cudaGetDevice(int* device) {
    if (!device) return hipErrorInvalidValue;
    int physical = -1;
    const auto error = hipGetDevice(&physical);
    if (error != hipSuccess) return error;
    *device = basalt::platform::hip_device_map.logical(physical);
    return *device >= 0 ? hipSuccess : hipErrorInvalidDevice;
}
inline cudaError_t cudaSetDevice(int device) {
    return hipSetDevice(basalt::platform::hip_device_map.physical(device));
}
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* props, int device) {
    return hipGetDeviceProperties(props, basalt::platform::hip_device_map.physical(device));
}
inline cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr attr, int device) {
    return hipDeviceGetAttribute(value, attr, basalt::platform::hip_device_map.physical(device));
}
inline cudaError_t cudaDeviceGetPCIBusId(char* id, int len, int device) {
    return hipDeviceGetPCIBusId(id, len, basalt::platform::hip_device_map.physical(device));
}
inline cudaError_t cudaDeviceCanAccessPeer(int* access, int device, int peer) {
    const auto& map = basalt::platform::hip_device_map;
    return hipDeviceCanAccessPeer(access, map.physical(device), map.physical(peer));
}
inline cudaError_t cudaDeviceEnablePeerAccess(int peer, unsigned flags) {
    return hipDeviceEnablePeerAccess(basalt::platform::hip_device_map.physical(peer), flags);
}
inline cudaError_t cudaMemcpyPeer(void* dst, int dst_device, const void* src, int src_device, size_t bytes) {
    const auto& map = basalt::platform::hip_device_map;
    return hipMemcpyPeer(dst, map.physical(dst_device), src, map.physical(src_device), bytes);
}
inline cudaError_t cudaMemcpyPeerAsync(void* dst, int dst_device, const void* src, int src_device,
                                        size_t bytes, cudaStream_t stream = nullptr) {
    const auto& map = basalt::platform::hip_device_map;
    return hipMemcpyPeerAsync(dst, map.physical(dst_device), src, map.physical(src_device), bytes, stream);
}

inline cudaError_t cudaInitDevice(int device, unsigned int /*deviceFlags*/, unsigned int /*flags*/) {
    int prev = 0;
    const cudaError_t g = hipGetDevice(&prev);
    const int physical = basalt::platform::hip_device_map.physical(device);
    const cudaError_t e = hipSetDevice(physical);
    if (e != hipSuccess) return e;
    void* p = nullptr;
    const cudaError_t f = hipFree(p);
    if (g == hipSuccess && prev != physical) (void) hipSetDevice(prev);
    return f;
}

#if defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)
// gfx1201 uses v_dot4_i32_iu8 (sudot4); sdot4 is not supported on RDNA4.
__device__ __forceinline__ int __dp4a(int a, int b, int c) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    int res = c;
    for (int i = 0; i < 4; ++i) {
        const int8_t sa = static_cast<int8_t>((a >> (8 * i)) & 0xff);
        const int8_t sb = static_cast<int8_t>((b >> (8 * i)) & 0xff);
        res += static_cast<int>(sa) * static_cast<int>(sb);
    }
    return res;
#endif
}

template <typename T, typename std::enable_if<!std::is_same<T, __half>::value && !std::is_same<T, __half2>::value, int>::type = 0>
__device__ __forceinline__ T __ldcg(const T* ptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (sizeof(T) == 4 && alignof(T) >= 4) {
        return __builtin_bit_cast(T, __scoped_atomic_load_n(reinterpret_cast<const uint32_t*>(ptr), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE));
    } else if constexpr (sizeof(T) == 8 && alignof(T) >= 8) {
        return __builtin_bit_cast(T, __scoped_atomic_load_n(reinterpret_cast<const uint64_t*>(ptr), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE));
    } else if constexpr (sizeof(T) == 2 && alignof(T) >= 2) {
        return __builtin_bit_cast(T, __scoped_atomic_load_n(reinterpret_cast<const uint16_t*>(ptr), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE));
    } else if constexpr (sizeof(T) == 1) {
        return __builtin_bit_cast(T, __scoped_atomic_load_n(reinterpret_cast<const uint8_t*>(ptr), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE));
    }
#endif
    return *ptr;
}

template <typename T, typename std::enable_if<!std::is_same<T, __half>::value && !std::is_same<T, __half2>::value, int>::type = 0>
__device__ __forceinline__ T __ldcs(const T* ptr) {
    return *ptr;
}

// __ldcv: "cache volatile" - every load re-reads memory, so it observes writes from peers, the host or
// other grids. Scalars use system-scope relaxed atomics; vectors are read word by word the same way,
// which is how the CUDA callers poll float4 rows (each word carries its own tag).
template <typename T>
__device__ __forceinline__ T __ldcv(const T* ptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    static_assert(sizeof(T) % 4 == 0 || sizeof(T) <= 2, "__ldcv: unsupported size");
    if constexpr (sizeof(T) == 1 || sizeof(T) == 2) {
        return *reinterpret_cast<const volatile T*>(ptr);
    } else if constexpr (sizeof(T) == 8 && alignof(T) >= 8) {
        return __builtin_bit_cast(T, __scoped_atomic_load_n(reinterpret_cast<const uint64_t*>(ptr), __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM));
    } else {
        struct Words { uint32_t w[sizeof(T) / 4]; } out;
        const uint32_t* src = reinterpret_cast<const uint32_t*>(ptr);
#pragma unroll
        for (unsigned i = 0; i < sizeof(T) / 4; ++i)
            out.w[i] = __scoped_atomic_load_n(src + i, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
        return __builtin_bit_cast(T, out);
    }
#else
    return *ptr;
#endif
}

// Streaming store hints carry no semantics; a plain store is the same result.
template <typename T>
__device__ __forceinline__ void __stcs(T* ptr, T value) { *ptr = value; }
template <typename T>
__device__ __forceinline__ void __stcg(T* ptr, T value) { *ptr = value; }
template <typename T>
__device__ __forceinline__ void __stwt(T* ptr, T value) { *ptr = value; }

// Shared-window address of a __shared__ pointer (what PTX takes as a 32-bit .shared operand).
__device__ __forceinline__ size_t __cvta_generic_to_shared(const void* ptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<size_t>(reinterpret_cast<uintptr_t>((__attribute__((address_space(3))) const void*) ptr));
#else
    return reinterpret_cast<size_t>(ptr);
#endif
}

__device__ __forceinline__ unsigned int __vabs4(unsigned int a) {
    unsigned int res = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int v = static_cast<int8_t>((a >> (8 * i)) & 0xffu);
        v = v < 0 ? -v : v;   // -128 stays 0x80, as in CUDA
        res |= (static_cast<unsigned int>(v) & 0xffu) << (8 * i);
    }
    return res;
}

__device__ __forceinline__ unsigned int __vcmpeq4(unsigned int a, unsigned int b) {
    unsigned int res = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (((a >> (8 * i)) & 0xffu) == ((b >> (8 * i)) & 0xffu)) res |= 0xffu << (8 * i);
    }
    return res;
}

// PTX memory-order idioms: ld.acquire/st.release/red.release/atom.acq_rel at .gpu or .sys scope.
__device__ __forceinline__ unsigned basalt_ld_acquire_gpu(const unsigned* p) {
    return __scoped_atomic_load_n(p, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
}
__device__ __forceinline__ unsigned basalt_ld_acquire_sys(const unsigned* p) {
    return __scoped_atomic_load_n(p, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void basalt_st_release_gpu(unsigned* p, unsigned v) {
    __scoped_atomic_store_n(p, v, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
}
__device__ __forceinline__ void basalt_red_release_gpu(unsigned* p, unsigned v) {
    (void) __scoped_atomic_fetch_add(p, v, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
}
__device__ __forceinline__ unsigned basalt_atom_add_acq_rel_gpu(unsigned* p, unsigned v) {
    return __scoped_atomic_fetch_add(p, v, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
}
__device__ __forceinline__ unsigned long long basalt_ld_relaxed_gpu(const unsigned long long* p) {
    return __scoped_atomic_load_n(p, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
}
__device__ __forceinline__ void basalt_st_relaxed_gpu(unsigned long long* p, unsigned long long v) {
    __scoped_atomic_store_n(p, v, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
}
// OCML has no directed-rounding square root. sqrt is correctly rounded to nearest, so the rounded-up
// result is s itself when s*s >= x (checked exactly with an fma), else the next double above it.
__device__ __forceinline__ double _basalt_dsqrt_ru(double x) {
    const double s = sqrt(x);
    if (!(x > 0.0) || __builtin_isinf(x)) return s;
    return fma(s, s, -x) >= 0.0 ? s : nextafter(s, __builtin_inf());
}
__device__ __forceinline__ double _basalt_dsqrt_rd(double x) {
    const double s = sqrt(x);
    if (!(x > 0.0) || __builtin_isinf(x)) return s;
    return fma(s, s, -x) <= 0.0 ? s : nextafter(s, 0.0);
}
#define __dsqrt_ru _basalt_dsqrt_ru
#define __dsqrt_rd _basalt_dsqrt_rd

// With OCML_BASIC_ROUNDED_OPERATIONS (set by the HIP build), the division and square-root intrinsics
// below name OCML functions the device libraries do not ship, and the link fails. HIP's / and sqrt are
// already correctly rounded to nearest (no fast math), so those are the _rn forms. The directed
// divisions round the nearest quotient once more, by the sign of its exact residual a - q*b.
template <typename T>
__device__ __forceinline__ T _basalt_div_dir(T a, T b, bool up) {
    const T q = a / b;
    if (!__builtin_isfinite(q) || q == T(0) || !__builtin_isfinite(a) || !__builtin_isfinite(b)) return q;
    const T r = fma(-q, b, a);              // exact: true quotient - q has the sign of r / b
    const bool above = (r > T(0)) == (b > T(0)) && r != T(0);
    const bool below = (r > T(0)) != (b > T(0)) && r != T(0);
    if (up && above) return nextafter(q, T(__builtin_inf()));
    if (!up && below) return nextafter(q, T(-__builtin_inf()));
    return q;
}
__device__ __forceinline__ float _basalt_fdiv_rn(float a, float b) { return a / b; }
__device__ __forceinline__ double _basalt_ddiv_rn(double a, double b) { return a / b; }
__device__ __forceinline__ float _basalt_fsqrt_rn(float x) { return __builtin_sqrtf(x); }
__device__ __forceinline__ double _basalt_dsqrt_rn(double x) { return __builtin_sqrt(x); }
__device__ __forceinline__ float _basalt_frcp_rn(float x) { return 1.0f / x; }
__device__ __forceinline__ float _basalt_fdiv_ru(float a, float b) { return _basalt_div_dir(a, b, true); }
__device__ __forceinline__ float _basalt_fdiv_rd(float a, float b) { return _basalt_div_dir(a, b, false); }
__device__ __forceinline__ double _basalt_ddiv_ru(double a, double b) { return _basalt_div_dir(a, b, true); }
__device__ __forceinline__ double _basalt_ddiv_rd(double a, double b) { return _basalt_div_dir(a, b, false); }
#define __fdiv_rn _basalt_fdiv_rn
#define __ddiv_rn _basalt_ddiv_rn
#define __fsqrt_rn _basalt_fsqrt_rn
#define __dsqrt_rn _basalt_dsqrt_rn
#define __frcp_rn _basalt_frcp_rn
#define __fdiv_ru _basalt_fdiv_ru
#define __fdiv_rd _basalt_fdiv_rd
#define __ddiv_ru _basalt_ddiv_ru
#define __ddiv_rd _basalt_ddiv_rd

// libcu++'s <cuda/atomic>, as far as the kernels use it: the scope maps to HIP's, a fence to the shim's thread fences
// (sequentially consistent, so at least the order asked for).
namespace cuda {
enum memory_order {
    memory_order_relaxed = __ATOMIC_RELAXED,
    memory_order_acquire = __ATOMIC_ACQUIRE,
    memory_order_release = __ATOMIC_RELEASE,
    memory_order_acq_rel = __ATOMIC_ACQ_REL,
    memory_order_seq_cst = __ATOMIC_SEQ_CST,
};
enum thread_scope { thread_scope_system, thread_scope_device };
template <typename T, thread_scope S = thread_scope_system>
struct atomic_ref {
    static constexpr int kScope = S == thread_scope_device ? __HIP_MEMORY_SCOPE_AGENT : __HIP_MEMORY_SCOPE_SYSTEM;
    T* p;
    __device__ __forceinline__ explicit atomic_ref(T& r) : p(&r) {}
    __device__ __forceinline__ T load(memory_order o) const { return __hip_atomic_load(p, o, kScope); }
    __device__ __forceinline__ void store(T v, memory_order o) const { __hip_atomic_store(p, v, o, kScope); }
};
__device__ __forceinline__ void atomic_thread_fence(memory_order, thread_scope s) {
    if (s == thread_scope_device) __threadfence();
    else __threadfence_system();
}
}  // namespace cuda
#define __NV_ATOMIC_ACQ_REL __ATOMIC_ACQ_REL
#define __NV_THREAD_SCOPE_DEVICE __HIP_MEMORY_SCOPE_AGENT
#define __nv_atomic_fetch_add(p, v, order, scope) __hip_atomic_fetch_add(p, v, order, scope)

// prefetch.global.L2 / cp.async.bulk.prefetch: a hint with no semantics.
__device__ __forceinline__ void basalt_prefetch_l2(const void*) {}

// cp.async.{ca,cg}.shared.global: done synchronously, so the copy has landed before any commit/wait and
// cp.async.commit_group / wait_group / wait_all become no-ops. Callers still __syncthreads() before other
// threads read the tile, exactly as the CUDA code requires. Slower (no overlap) but the same results.
template <int BYTES>
__device__ __forceinline__ void basalt_cp_async(void* smem, const void* gmem) {
    static_assert(BYTES == 4 || BYTES == 8 || BYTES == 16, "cp.async copies 4, 8 or 16 bytes");
    if constexpr (BYTES == 16) *reinterpret_cast<int4*>(smem) = *reinterpret_cast<const int4*>(gmem);
    else if constexpr (BYTES == 8) *reinterpret_cast<int2*>(smem) = *reinterpret_cast<const int2*>(gmem);
    else *reinterpret_cast<int*>(smem) = *reinterpret_cast<const int*>(gmem);
}
// The zero-filling form (cp.async ... src_size): copies src_bytes, zero-fills the rest of BYTES.
template <int BYTES>
__device__ __forceinline__ void basalt_cp_async_zfill(void* smem, const void* gmem, int src_bytes) {
    if (src_bytes >= BYTES) { basalt_cp_async<BYTES>(smem, gmem); return; }
    auto* d = static_cast<unsigned char*>(smem);
    const auto* s = static_cast<const unsigned char*>(gmem);
    for (int i = 0; i < BYTES; ++i) d[i] = i < src_bytes ? s[i] : 0;
}

// mbarrier.{init,arrive,try_wait.parity}.shared::cta.b64 in one 32-bit LDS word: bit 31 the phase, bits 15..30 the
// arrival count, bits 0..14 the arrivals still pending (counts up to 32767). The last arrival of a phase reloads the
// pending count and flips the phase. try_wait.parity P succeeds once the phase of parity P has completed, that is once
// the current phase bit differs from P. Arrival releases and the wait acquires at workgroup scope. cp.async's
// mbarrier arrival is a plain arrival here: basalt_cp_async has already landed its bytes.
__device__ __forceinline__ void basalt_mbar_init(void* bar, unsigned count) {
    __hip_atomic_store(static_cast<unsigned*>(bar), (count << 15) | count, __ATOMIC_RELAXED,
                       __HIP_MEMORY_SCOPE_WORKGROUP);
}
__device__ __forceinline__ void basalt_mbar_arrive(void* bar) {
    unsigned* w = static_cast<unsigned*>(bar);
    unsigned old = __hip_atomic_load(w, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP), next;
    do {
        const unsigned pending = old & 0x7fffu, count = (old >> 15) & 0xffffu;
        next = pending > 1 ? old - 1 : ((old ^ 0x80000000u) & ~0x7fffu) | count;
    } while (!__hip_atomic_compare_exchange_weak(w, &old, next, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED,
                                                 __HIP_MEMORY_SCOPE_WORKGROUP));
}
__device__ __forceinline__ void basalt_mbar_wait(void* bar, unsigned parity) {
    const unsigned* w = static_cast<const unsigned*>(bar);
    while ((__hip_atomic_load(w, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_WORKGROUP) >> 31) == (parity & 1u))
        __builtin_amdgcn_s_sleep(1);
}

// cvt.rna.tf32.f32: round to nearest, ties away from zero, at the 10-bit tf32 mantissa (low 13 bits cleared).
// Inf and NaN keep their class (the carry cannot reach the exponent from a NaN's payload being cleared first).
__device__ __forceinline__ uint32_t basalt_cvt_rna_tf32(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7f800000u) == 0x7f800000u) return (u & 0x7fffffu) ? 0x7fffffffu : u;   // NaN canonical, Inf kept
    return (u + 0x1000u) & 0xffffe000u;
}

// movmatrix.sync.aligned.m8n8.trans.b16 (wave32, all 32 lanes): lane (g, t) = (lane / 4, lane % 4) holds X[g][2t],
// X[g][2t+1] and gets X[2t][g] (low half) and X[2t+1][g] (high half); X[r][c] is lane 4r + c/2's half c % 2.
__device__ __forceinline__ unsigned basalt_movmatrix_trans_b16(unsigned v) {
    const int lane = static_cast<int>(__lane_id()) & 31, g = lane >> 2, t = lane & 3, sh = (g & 1) * 16;
    const unsigned a = static_cast<unsigned>(__shfl(static_cast<int>(v), 8 * t + (g >> 1), 32));
    const unsigned b = static_cast<unsigned>(__shfl(static_cast<int>(v), 8 * t + 4 + (g >> 1), 32));
    return ((a >> sh) & 0xffffu) | (((b >> sh) & 0xffffu) << 16);
}

// %globaltimer in nanoseconds. RDNA's constant-rate REALTIME counter runs at 100 MHz on gfx11/gfx12;
// the CUDA callers use it for spin-wait timeouts only.
__device__ __forceinline__ unsigned long long basalt_globaltimer_ns() {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<unsigned long long>(__builtin_readsteadycounter()) * 10ull;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ unsigned int __vcmpne4(unsigned int a, unsigned int b) {
    unsigned int res = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (((a >> (8 * i)) & 0xffu) != ((b >> (8 * i)) & 0xffu)) res |= 0xffu << (8 * i);
    }
    return res;
}

__device__ __forceinline__ unsigned int __vadd4(unsigned int a, unsigned int b) {
    const unsigned int lo = ((a & 0x00ff00ffu) + (b & 0x00ff00ffu)) & 0x00ff00ffu;
    const unsigned int hi = ((a & 0xff00ff00u) + (b & 0xff00ff00u)) & 0xff00ff00u;
    return lo | hi;
}

__device__ __forceinline__ unsigned int __vsub4(unsigned int a, unsigned int b) {
    unsigned int res = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned int d = (((a >> (8 * i)) & 0xffu) - ((b >> (8 * i)) & 0xffu)) & 0xffu;
        res |= d << (8 * i);
    }
    return res;
}

__device__ __forceinline__ int __vsubss4(int a, int b) {
    unsigned int res = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int va = static_cast<int8_t>((a >> (8 * i)) & 0xff);
        const int vb = static_cast<int8_t>((b >> (8 * i)) & 0xff);
        int d = va - vb;
        d = d > 127 ? 127 : (d < -128 ? -128 : d);
        res |= (static_cast<unsigned int>(d) & 0xffu) << (8 * i);
    }
    return static_cast<int>(res);
}

__device__ __forceinline__ void __nanosleep(unsigned int /*ns*/) {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_s_sleep(1);
#endif
}

__device__ __forceinline__ void __trap() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_trap();
#else
    abort();
#endif
}

template <typename MaskT, typename T>
__device__ __forceinline__ T _basalt_shfl_sync(MaskT mask, T var, int srcLane, int width = warpSize) {
    return ::__shfl_sync(static_cast<unsigned long long>(mask), var, srcLane, width);
}
template <typename MaskT, typename T>
__device__ __forceinline__ T _basalt_shfl_up_sync(MaskT mask, T var, unsigned int delta, int width = warpSize) {
    return ::__shfl_up_sync(static_cast<unsigned long long>(mask), var, delta, width);
}
template <typename MaskT, typename T>
__device__ __forceinline__ T _basalt_shfl_down_sync(MaskT mask, T var, unsigned int delta, int width = warpSize) {
    return ::__shfl_down_sync(static_cast<unsigned long long>(mask), var, delta, width);
}
template <typename MaskT, typename T>
__device__ __forceinline__ T _basalt_shfl_xor_sync(MaskT mask, T var, int laneMask, int width = warpSize) {
    return ::__shfl_xor_sync(static_cast<unsigned long long>(mask), var, laneMask, width);
}
template <typename MaskT>
__device__ __forceinline__ unsigned long long _basalt_ballot_sync(MaskT mask, int predicate) {
    return ::__ballot_sync(static_cast<unsigned long long>(mask), predicate);
}
template <typename MaskT>
__device__ __forceinline__ int _basalt_all_sync(MaskT mask, int predicate) {
    return ::__all_sync(static_cast<unsigned long long>(mask), predicate);
}
template <typename MaskT>
__device__ __forceinline__ int _basalt_any_sync(MaskT mask, int predicate) {
    return ::__any_sync(static_cast<unsigned long long>(mask), predicate);
}
template <typename MaskT, typename T>
__device__ __forceinline__ unsigned long long _basalt_match_any_sync(MaskT mask, T value) {
    return ::__match_any_sync(static_cast<unsigned long long>(mask), value);
}
// CUDA's warp reductions take a 32-bit mask; HIP's insist on 64 bits.
template <typename MaskT, typename T>
__device__ __forceinline__ T _basalt_reduce_add_sync(MaskT mask, T value) {
    return ::__reduce_add_sync(static_cast<unsigned long long>(mask), value);
}
template <typename MaskT, typename T>
__device__ __forceinline__ T _basalt_reduce_min_sync(MaskT mask, T value) {
    return ::__reduce_min_sync(static_cast<unsigned long long>(mask), value);
}
template <typename MaskT, typename T>
__device__ __forceinline__ T _basalt_reduce_max_sync(MaskT mask, T value) {
    return ::__reduce_max_sync(static_cast<unsigned long long>(mask), value);
}
template <typename MaskT, typename T>
__device__ __forceinline__ T _basalt_reduce_or_sync(MaskT mask, T value) {
    return ::__reduce_or_sync(static_cast<unsigned long long>(mask), value);
}
template <typename MaskT = unsigned long long>
__device__ __forceinline__ void _basalt_syncwarp(MaskT mask = ~0ull) {
    ::__syncwarp(static_cast<unsigned long long>(mask));
}
#define __syncwarp _basalt_syncwarp
#define __reduce_add_sync _basalt_reduce_add_sync
#define __reduce_min_sync _basalt_reduce_min_sync
#define __reduce_max_sync _basalt_reduce_max_sync
#define __reduce_or_sync _basalt_reduce_or_sync
#define __shfl_sync _basalt_shfl_sync
#define __shfl_up_sync _basalt_shfl_up_sync
#define __shfl_down_sync _basalt_shfl_down_sync
#define __shfl_xor_sync _basalt_shfl_xor_sync
#define __ballot_sync _basalt_ballot_sync
#define __all_sync _basalt_all_sync
#define __any_sync _basalt_any_sync
#define __match_any_sync _basalt_match_any_sync
#endif

#include "basalt/hip_shim/mma_emu.h"
