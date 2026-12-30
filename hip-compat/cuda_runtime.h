// CUDA -> HIP compatibility shim for gpucc (AMD ROCm build).
#pragma once
#include <hip/hip_runtime.h>
#include <string.h>
#include <hipcub/hipcub.hpp>
namespace cub = hipcub;

// --- runtime API ---
#define cudaError_t hipError_t
#define cudaSuccess hipSuccess
#define cudaGetErrorString hipGetErrorString
#ifdef GPUCC_ZERO_MALLOC
// Debug aid: hand out zeroed device memory, to expose code that relies on fresh allocations being zero.
static inline hipError_t gpucc_hip_malloc_zero(void** p, size_t n) {
    hipError_t e = hipMalloc(p, n);
    if (e == hipSuccess && n) e = hipMemset(*p, 0, n);
    return e;
}
#define cudaMalloc(p, n) gpucc_hip_malloc_zero((void**)(p), (n))
#else
#define cudaMalloc hipMalloc
#endif
#define cudaFree hipFree
#ifdef GPUCC_ZERO_MALLOC
static inline hipError_t gpucc_hip_host_malloc_zero(void** p, size_t n) {
    hipError_t e = hipHostMalloc(p, n);
    if (e == hipSuccess && n) memset(*p, 0, n);
    return e;
}
#define cudaMallocHost(p, n) gpucc_hip_host_malloc_zero((void**)(p), (n))
#else
#define cudaMallocHost hipHostMalloc
#endif
#define cudaFreeHost hipHostFree
#define cudaMemcpy hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemGetInfo hipMemGetInfo
#define cudaHostRegister hipHostRegister
#define cudaHostUnregister hipHostUnregister
#define cudaHostRegisterDefault hipHostRegisterDefault
#define cudaEvent_t hipEvent_t
#define cudaEventCreate hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaEventDestroy hipEventDestroy
#define cudaStream_t hipStream_t
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaDeviceSetLimit hipDeviceSetLimit
#define cudaLimitStackSize hipLimitStackSize
#define cudaGetDevice hipGetDevice
#define cudaDeviceProp hipDeviceProp_t
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaFuncSetAttribute(...) (hipSuccess)  /* hint ignored on AMD */
#define cudaFuncAttributePreferredSharedMemoryCarveout hipFuncAttributePreferredSharedMemoryCarveout
#define cudaSharedmemCarveoutMaxL1 0
#define cudaOccupancyMaxActiveBlocksPerMultiprocessor hipOccupancyMaxActiveBlocksPerMultiprocessor

// --- warp builtins ---
// CUDA's *_sync builtins take a 32-bit lane mask. HIP wants a 64-bit mask and traps
// (hardware exception) if the named lanes are not all active. gpucc is written for
// 32-lane warps, which matches wave32 on RDNA.
#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIPCC__)
#ifdef GPUCC_WARP_DBG
// Debug build: when a sync builtin is reached by a partial wave, record where (file hash, line,
// active lanes) in a host-visible page at a fixed address, then trap. main.cu maps the page and
// prints it from its SIGABRT handler.
#define GPUCC_DBG_ADDR ((volatile unsigned*)0x7e0000000000ull)
constexpr unsigned gpucc_fhash(const char* s) { unsigned h = 2166136261u; while (*s) { h ^= (unsigned char)*s++; h *= 16777619u; } return h; }
__device__ __forceinline__ void gpucc_wchk(unsigned m, unsigned fh, int line) {
    unsigned act = (unsigned)__ballot(1);
    if ((act & m) != m) {
        volatile unsigned* d = GPUCC_DBG_ADDR;
        d[1] = fh; d[2] = (unsigned)line; d[3] = act; d[4] = m; d[5] = blockIdx.x; d[6] = threadIdx.x; d[0] = 0xD1A6u;
        __builtin_trap();
    }
}
#define GPUCC_WCHK(m) gpucc_wchk((unsigned)(m), gpucc_fhash(__FILE__), __LINE__)
#define __ballot_sync(m, p) (GPUCC_WCHK(m), ((unsigned)__ballot(p) & (unsigned)(m)))
#define __all_sync(m, p) (GPUCC_WCHK(m), (((unsigned)__ballot(p) & (unsigned)(m)) == (unsigned)(m)))
#define __any_sync(m, p) (GPUCC_WCHK(m), (((unsigned)__ballot(p) & (unsigned)(m)) != 0u))
#define __shfl_sync(m, ...) (GPUCC_WCHK(m), __shfl(__VA_ARGS__))
#define __shfl_up_sync(m, ...) (GPUCC_WCHK(m), __shfl_up(__VA_ARGS__))
#define __shfl_down_sync(m, ...) (GPUCC_WCHK(m), __shfl_down(__VA_ARGS__))
#define __shfl_xor_sync(m, ...) (GPUCC_WCHK(m), __shfl_xor(__VA_ARGS__))
#define __match_any_sync(m, v) (GPUCC_WCHK(m), (unsigned)__match_any_sync((unsigned long long)__ballot(1), (v)))
#else
// A wave barrier in front of every sync builtin: the barrier is a convergent call, so the compiler
// may not thread or duplicate control flow through it, which keeps all lanes of a wave arriving at
// the builtin together (what CUDA's *_sync semantics give for free).
__device__ __forceinline__ void gpucc_wave_join() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}
#ifdef GPUCC_NO_JOIN_BEFORE_SYNC
#define GPUCC_J() ((void)0)
#else
#define GPUCC_J() gpucc_wave_join()
#endif
#define __ballot_sync(m, p) (GPUCC_J(), (unsigned)__ballot_sync((unsigned long long)(m), (p)))
#define __all_sync(m, p) (GPUCC_J(), __all_sync((unsigned long long)(m), (p)))
#define __any_sync(m, p) (GPUCC_J(), __any_sync((unsigned long long)(m), (p)))
#define __shfl_sync(m, ...) (GPUCC_J(), __shfl_sync((unsigned long long)(m), __VA_ARGS__))
#define __shfl_up_sync(m, ...) (GPUCC_J(), __shfl_up_sync((unsigned long long)(m), __VA_ARGS__))
#define __shfl_down_sync(m, ...) (GPUCC_J(), __shfl_down_sync((unsigned long long)(m), __VA_ARGS__))
#define __shfl_xor_sync(m, ...) (GPUCC_J(), __shfl_xor_sync((unsigned long long)(m), __VA_ARGS__))
#define __match_any_sync(m, v) (GPUCC_J(), (unsigned)__match_any_sync((unsigned long long)(m), (v)))
#endif
__device__ inline void __nanosleep(unsigned) {}
__device__ inline void gpucc_syncwarp() { __syncwarp(); }
#ifdef GPUCC_WARP_DBG
#define __syncwarp(...) (GPUCC_WCHK(0xFFFFFFFFu), gpucc_syncwarp())
#else
#define __syncwarp(...) gpucc_syncwarp()
#endif
#define GPUCC_REJOIN() gpucc_syncwarp()
// Reads of memory that another thread may be writing in the same kernel. On NVIDIA gpucc marks them
// `volatile`, which makes the load bypass the per-SM L1 cache. On AMD `volatile` does not do that:
// each compute unit has its own L1 data cache, it is not kept coherent with stores made on other
// compute units, and a plain (or volatile) load can keep returning a stale copy for as long as the
// line stays cached. Only atomic loads bypass the L1, and only an agent-scope acquire invalidates it.
//   GPUCC_VLOAD(p)      fresh value of *p (counters, flags polled in a loop)
//   GPUCC_VLOAD_ACQ(p)  fresh value of *p, then drop this compute unit's L1 so that the plain loads
//                       that follow (the record that *p publishes) are fresh too
//   GPUCC_ACQUIRE()     only the invalidation (after an atomic op returned another thread's value)
#define GPUCC_VLOAD(p) __atomic_load_n((p), __ATOMIC_RELAXED)
#define GPUCC_VLOAD_ACQ(p) __atomic_load_n((p), __ATOMIC_ACQUIRE)
#define GPUCC_ACQUIRE() __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent")
#endif
