// What makes a computation win or lose on this card: kinds.h on one core and on the GPU. Prints per kind: items, rounds,
// ms on the core and ms of the kernels; the speed of copies once. Built by kinds.sh.
#include <hip/hip_runtime.h>
#include "kinds.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
extern "C" {
#define K(n, c, r, ...) void cpu_##n(long, long, const double*, const double*, const double*, const int*, double*);
KINDS
#undef K
}
#define K(n, c, r, ...) extern "C" __global__ void gpu_##n(long items, long N, const double* A, const double* B, const double* S, const int* I, double* out) { \
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= items) return; double R; __VA_ARGS__ out[i] = R; }
KINDS
#undef K
static double ms() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
int main() {
    const long N = 1 << 22; const size_t D = N * 8;
    double *A, *B, *S, *O, *P; int* I; double *a, *b, *s, *o; int* ix;
    if (hipHostMalloc(&A, D) || hipHostMalloc(&B, D) || hipHostMalloc(&S, D) || hipHostMalloc(&O, D) || hipHostMalloc(&I, N * 4) || !(P = (double*)malloc(D))) return 1;
    if (hipMalloc(&a, D) || hipMalloc(&b, D) || hipMalloc(&s, D) || hipMalloc(&o, D) || hipMalloc(&ix, N * 4)) return 1;
    unsigned r = 7; memset(P, 0, D);
    for (long i = 0; i < N; i++) { r = r * 1664525u + 1013904223u; A[i] = r * 0x1p-32; r = r * 1664525u + 1013904223u; B[i] = r * 0x1p-32; S[i] = (double)i / N; r = r * 1664525u + 1013904223u; I[i] = (int)((r >> 4) % N); }
    double t = ms(); if (hipMemcpy(a, A, D, hipMemcpyHostToDevice)) return 1; const double in = ms() - t; t = ms(); if (hipMemcpy(O, a, D, hipMemcpyDeviceToHost)) return 1; const double back = ms() - t;
    if (hipMemcpy(b, B, D, hipMemcpyHostToDevice) || hipMemcpy(s, S, D, hipMemcpyHostToDevice) || hipMemcpy(ix, I, N * 4, hipMemcpyHostToDevice)) return 1;
    printf("copies: %.1f and %.1f GB/s\n%-18s %8s %6s %10s %10s %7s\n", D / in / 1e6, D / back / 1e6, "kind", "items", "rounds", "core ms", "GPU ms", "same");
#define K(n, c, rounds, ...) { const long items = c; const int R_ = rounds; double g = 1e30; \
    t = ms(); cpu_##n(items, N, A, B, S, I, P); const double best = ms() - t; \
    for (int q = 0; q < 3; q++) { t = ms(); for (int z = 0; z < R_; z++) gpu_##n<<<(items + 255) / 256, 256>>>(items, N, a, b, s, ix, o); if (hipDeviceSynchronize()) return 1; const double x = ms() - t; if (x < g) g = x; } \
    if (hipMemcpy(O, o, items * 8, hipMemcpyDeviceToHost)) return 1; \
    printf("%-18s %8ld %6d %10.3f %10.3f %7s\n", #n, items, R_, best * R_, g, memcmp(O, P, items * 8) ? "NO" : "yes"); fflush(stdout); }
    KINDS
}
