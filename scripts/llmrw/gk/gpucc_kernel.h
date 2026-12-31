// What a kernel library for gpucc_rt_kernel (runtime/gpucc_offload.h) is written against.
// scripts/llmrw/llmgk.py compiles each proposal with the ROCm clang:  -x hip -O2 -ffp-contract=off
//
//     #include "gpucc_kernel.h"
//     __global__ void k(const double* a, double* b, long n) {
//         long i = GK_TID;                 // 0, 1, 2, ... one value per thread
//         if (i < n) b[i] = 2.0 * a[i];
//     }
//     GK_RUN {                             // int gpucc_kernel_run(void** buf, const long* I, const double* F)
//         long n = I[0];
//         GK_LAUNCH(k, n, (const double*)buf[0], (double*)buf[1], n);
//         return GK_STATUS;
//     }
//
// buf[i]: device copy of array i of the proposal, in the order of its array:/scratch: lines.
// I[i], F[i]: its ints: and floats: values. Launches are queued in order on one stream; the
// run-time library waits for them after gpucc_kernel_run returns.
#pragma once
#include <hip/hip_runtime.h>

#define GK_RUN extern "C" int gpucc_kernel_run(void** buf, const long* I, const double* F)
// Thread number within a GK_LAUNCH: 0 .. (at least) count - 1. Threads past count - 1 exist: test.
#define GK_TID ((long)blockIdx.x * (long)blockDim.x + (long)threadIdx.x)
// Start `kernel` with at least `count` threads (count >= 1).
#define GK_LAUNCH(kernel, count, ...) \
    hipLaunchKernelGGL(kernel, dim3((unsigned)(((long)(count) + 255) / 256)), dim3(256), 0, 0, __VA_ARGS__)
// 0 when every launch so far was accepted.
#define GK_STATUS (hipGetLastError() == hipSuccess ? 0 : 1)
