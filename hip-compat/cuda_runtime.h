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
#include <stdlib.h>
// Device and pinned-host allocations go through these two functions so that a failed one can say how
// much was asked for (see gpucc_hip_fail_note below). GPUCC_ZERO_MALLOC is a debug aid: zeroed memory,
// to expose code that relies on fresh allocations being zero.
inline size_t gpucc_hip_last_req = 0;        // size of the most recent allocation request
inline size_t gpucc_hip_live_bytes = 0;      // device bytes handed out by this process so far (frees not subtracted)
// Test switches: GPUCC_TEST_FAIL_ALLOC=<k>[:<n>] makes n device allocations of the process, from the k-th
// (counted from 1) on, report out of memory without asking the device; without :<n> all from the k-th on.
// GPUCC_TEST_FAIL_LAUNCH=<k>[:<n>] does the same with kernel launches. This is how the out-of-memory paths
// are tested; the GPU's memory is never exhausted for a test (an over-committed device takes system
// memory with it).
#include <atomic>
struct GpuccTestFail {
    long from = 0, to = 0;                   // from 0: off
    std::atomic<long> seq{0};
    explicit GpuccTestFail(const char* name) {
        const char* f = getenv(name); if (!f) return;
        char* e = nullptr; from = strtol(f, &e, 10); if (from <= 0) { from = 0; return; }
        to = *e == ':' ? from + atol(e + 1) : 0x7fffffffL;
    }
    bool now() { if (!from) return false; const long s = ++seq; return s >= from && s < to; }
};
// Test switch: GPUCC_TEST_FILL=<byte> fills every allocation, device and pinned host, with that byte: the code
// gpucc writes must not depend on it (tests/hip/batch/run.sh).
static inline int gpucc_hip_fill() {
    static const int v = []() { const char* f = getenv("GPUCC_TEST_FILL"); return f && *f ? (int)(strtoul(f, nullptr, 0) & 255u) : -1; }();
    return v;
}
static inline hipError_t gpucc_hip_malloc(void** p, size_t n) {
    gpucc_hip_last_req = n;
    static GpuccTestFail test("GPUCC_TEST_FAIL_ALLOC");
    if (test.now()) { *p = nullptr; return hipErrorOutOfMemory; }
    // An over-committed device does not always refuse: it moves memory that others use into system memory, the desktop's
    // too. So a large request that would not leave GPUCC_GPU_RESERVE_MB (default 256) free counts as refused (and is made
    // again after a while, see gpucc_hip_wait_memory).
    if (n >= ((size_t)16 << 20)) {
        static const size_t reserve = []() { const char* r = getenv("GPUCC_GPU_RESERVE_MB"); return (r && *r ? (size_t)strtoul(r, nullptr, 10) : (size_t)256) << 20; }();
        size_t fr = 0, tot = 0;
        if (hipMemGetInfo(&fr, &tot) == hipSuccess && fr < n + reserve) { *p = nullptr; return hipErrorOutOfMemory; }
    }
    hipError_t e = hipMalloc(p, n);
    if (e == hipSuccess) gpucc_hip_live_bytes += n;
#ifdef GPUCC_ZERO_MALLOC
    if (e == hipSuccess && n) e = hipMemset(*p, 0, n);
#endif
    if (e == hipSuccess && n && gpucc_hip_fill() >= 0) e = hipMemset(*p, gpucc_hip_fill(), n);
    return e;
}
static inline hipError_t gpucc_hip_host_malloc(void** p, size_t n) {
    gpucc_hip_last_req = n;
    hipError_t e = hipHostMalloc(p, n);
#ifdef GPUCC_ZERO_MALLOC
    if (e == hipSuccess && n) memset(*p, 0, n);
#endif
    if (e == hipSuccess && n && gpucc_hip_fill() >= 0) memset(*p, gpucc_hip_fill(), n);
    return e;
}
#define cudaMalloc(p, n) gpucc_hip_malloc((void**)(p), (n))
#define cudaFree hipFree
#define cudaMallocHost(p, n) gpucc_hip_host_malloc((void**)(p), (n))
// Called by CUDA_CHECK (src/common.cuh) before it exits. For an out-of-memory error: what was asked
// for, what the device had free, and which other processes have the GPU open. gpucc runs are kept
// apart by a lock (GPUCC_GPU_LOCK); a program that uses the GPU directly is not, and is the usual
// reason for running out of memory.
#include <stdio.h>
#include <stdlib.h>
#include <dirent.h>
#include <unistd.h>
static inline void gpucc_hip_fail_note(hipError_t err) {
    if (err != hipErrorOutOfMemory) return;
    size_t fr = 0, tot = 0;
    const bool have = (hipMemGetInfo(&fr, &tot) == hipSuccess);
    fprintf(stderr, "gpucc: GPU out of memory: the failed request was for %zu bytes (%.1f MB); this process had been given %.1f MB before it",
            gpucc_hip_last_req, gpucc_hip_last_req / 1048576.0, gpucc_hip_live_bytes / 1048576.0);
    if (have) fprintf(stderr, "; the device now has %.1f MB free of %.1f MB", fr / 1048576.0, tot / 1048576.0);
    fprintf(stderr, "\n");
    int shown = 0;
    if (DIR* pd = opendir("/proc")) {
        const long self = (long)getpid();
        while (struct dirent* de = readdir(pd)) {
            char* endp = nullptr;
            const long pid = strtol(de->d_name, &endp, 10);
            if (*endp || pid <= 0 || pid == self) continue;
            char path[300], link[256], comm[64] = "?";
            snprintf(path, sizeof path, "/proc/%ld/fd", pid);
            DIR* fd = opendir(path);
            if (!fd) continue;
            bool gpu = false;
            while (struct dirent* fe = readdir(fd)) {
                snprintf(path, sizeof path, "/proc/%ld/fd/%.200s", pid, fe->d_name);
                const ssize_t n = readlink(path, link, sizeof link - 1);
                if (n > 0) { link[n] = 0; if (!strcmp(link, "/dev/kfd")) { gpu = true; break; } }
            }
            closedir(fd);
            if (!gpu) continue;
            snprintf(path, sizeof path, "/proc/%ld/comm", pid);
            if (FILE* cf = fopen(path, "r")) { if (fgets(comm, sizeof comm, cf)) comm[strcspn(comm, "\n")] = 0; fclose(cf); }
            if (shown++ < 8) fprintf(stderr, "gpucc: another process has the GPU open: pid %ld (%s)\n", pid, comm);
        }
        closedir(pd);
    }
    if (!shown) fprintf(stderr, "gpucc: no other process of this user has the GPU open\n");
    else fprintf(stderr, "gpucc: gpucc processes take turns on the GPU (GPUCC_GPU_LOCK); programs that use the GPU directly do not, unless they are run under the same lock\n");
}
#define GPUCC_CUDA_FAIL_NOTE(err) gpucc_hip_fail_note(err)
// A call that the device had no memory for: wait and say whether to try again. Other programs often need the
// memory for a moment only. Six tries, 7.7 s in all.
static inline bool gpucc_hip_wait_memory(hipError_t err, int tries) {
    static const unsigned ms[] = { 200, 500, 1000, 2000, 4000 };
    if (err != hipErrorOutOfMemory || tries >= 5) return false;
    usleep(ms[tries] * 1000u);
    return true;
}
#define GPUCC_CUDA_TRY_AGAIN(err, tries) gpucc_hip_wait_memory(err, tries)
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
#define cudaStreamDestroy hipStreamDestroy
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
