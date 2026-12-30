// Demonstrates the AMD behaviour behind the run-to-run differences fixed with GPUCC_VLOAD /
// GPUCC_VLOAD_ACQ (hip-compat/cuda_runtime.h): inside one kernel, a plain or `volatile` load can
// return a stale copy of memory that a thread on another compute unit has already written, because
// every compute unit has its own L1 data cache. Atomic loads bypass that cache; an agent-scope
// acquire (fence or atomic load) invalidates it. Across kernel launches no stale data was seen.
// Build (not part of gpucc): clang++ -x hip --offload-arch=gfx1100 --rocm-path=$ROCM -O2 l1_stale.cu
// Result on an RX 7900 XTX: modes 0, 3 and 4 report stale reads in nearly every run, modes 1 and 2 none.
#include <hip/hip_runtime.h>
#include <stdio.h>
#include <stdlib.h>
__global__ void k_within(unsigned* data, unsigned* flag, unsigned* stale, int mode) {
    if (threadIdx.x != 0) return;
    unsigned pre = 0;
    for (int i = 0; i < 64; i++) pre += data[i];        // populate this CU's L1
    if (blockIdx.x == 0) {
        for (volatile int d = 0; d < 2000; d++) {}
        for (int i = 0; i < 64; i++) data[i] = 0xABCD0000u + i;
        __threadfence();
        atomicAdd(flag, 1u);
        return;
    }
    if (mode <= 1) { while (atomicAdd(flag, 0u) == 0u) {} }
    if (mode == 1) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    if (mode == 2) { while (__atomic_load_n(flag, __ATOMIC_ACQUIRE) == 0u) {} }
    if (mode == 3) { while (__atomic_load_n(flag, __ATOMIC_RELAXED) == 0u) {} }
    if (mode == 4) { unsigned long long t0 = clock64(); while (*(volatile unsigned*)flag == 0u) { if (clock64() - t0 > 400000000ull) { atomicAdd(stale, 100000u); break; } } }
    unsigned bad = 0;
    for (int i = 0; i < 64; i++) if (data[i] != 0xABCD0000u + i) bad++;
    if (bad) atomicAdd(stale, 1u);
    if (pre == 12345u) atomicAdd(stale, 1000000u);
}
__global__ void k_read(unsigned* data, unsigned* stale, unsigned expect, unsigned* sink) {
    if (threadIdx.x != 0) return;
    unsigned bad = 0, s = 0;
    for (int i = 0; i < 64; i++) { unsigned v = data[i]; s += v; if (v != expect + i) bad++; }
    if (bad) atomicAdd(stale, 1u);
    sink[blockIdx.x] = s;
}
__global__ void k_write(unsigned* data, unsigned val) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    for (int i = 0; i < 64; i++) data[i] = val + i;
}
int main() {
    unsigned *data, *flag, *stale, *sink; int NB = 2048;
    hipMalloc(&data, 4096); hipMalloc(&flag, 64); hipMalloc(&stale, 64); hipMalloc(&sink, NB * 4);
    for (int mode = 0; mode < 5; mode++) {
        int tot = 0, runs = 0;
        for (int r = 0; r < 200; r++) {
            hipMemset(data, 0, 4096); hipMemset(flag, 0, 64); hipMemset(stale, 0, 64);
            k_within<<<NB, 32>>>(data, flag, stale, mode);
            unsigned h = 0; hipMemcpy(&h, stale, 4, hipMemcpyDeviceToHost);
            tot += h; runs += h ? 1 : 0;
        }
        printf("within-kernel mode=%d (%s): stale blocks total=%d in %d/200 runs\n", mode, mode == 0 ? "plain" : mode == 1 ? "acquire fence" : mode == 2 ? "atomic acquire load of flag" : mode == 3 ? "relaxed atomic load of flag" : "volatile load of flag", tot, runs);
    }
    int tot = 0, runs = 0;
    for (int r = 0; r < 200; r++) {
        hipMemset(stale, 0, 64);
        k_write<<<1, 32>>>(data, 0x11110000u + r * 256);
        k_read<<<NB, 32>>>(data, stale, 0x11110000u + r * 256, sink);
        k_write<<<1, 32>>>(data, 0x22220000u + r * 256);
        k_read<<<NB, 32>>>(data, stale, 0x22220000u + r * 256, sink);
        unsigned h = 0; hipMemcpy(&h, stale, 4, hipMemcpyDeviceToHost);
        tot += h; runs += h ? 1 : 0;
    }
    printf("across kernels: stale blocks total=%d in %d/200 runs\n", tot, runs);
    return 0;
}
