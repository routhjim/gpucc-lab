// Times the twelve kernels. One line per kernel: name, checksum, milliseconds, millions of CPU cycles
// spent in user mode (0 when the kernel does not allow counting them; see perf_event_paranoid).
// The cycle count does not change with the clock frequency or when the process is descheduled, so
// it is the steadier of the two on a busy machine. The harness always builds this file with gcc.
// Usage: driver [N [M [W [NB [seed [work]]]]]]
//   N    elements of the one-dimensional arrays (default 1<<20)
//   M    matrix dimension for matmul (default 256)
//   W    stencil grid is W x W (default 1024)
//   NB   bodies for nbody (default 1024)
//   seed data generator seed (default 12345)
//   work percent of the default amount of work per kernel (default 100)
// The repetition counts scale so that the work per kernel stays about the same for any size.
// Checksums must match across compilers: integer kernels exactly, floating-point kernels are summed
// in a fixed order (build the reference without fast-math and without FMA contraction).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <linux/perf_event.h>
#include "kernels.h"

static int cyc_fd = -1;
static void cyc_open(void) {
    struct perf_event_attr a;
    memset(&a, 0, sizeof a);
    a.type = PERF_TYPE_HARDWARE; a.size = sizeof a; a.config = PERF_COUNT_HW_CPU_CYCLES;
    a.exclude_kernel = 1; a.exclude_hv = 1;
    cyc_fd = (int)syscall(SYS_perf_event_open, &a, 0, -1, -1, 0);
}
static double mcyc(void) {
    uint64_t v = 0;
    if (cyc_fd < 0 || read(cyc_fd, &v, sizeof v) != (ssize_t)sizeof v) return 0.0;
    return (double)v / 1e6;
}

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1000.0 + (double)t.tv_nsec / 1e6;
}
static int reps(double units, double per_rep, int work) {
    double r = units * (double)work / 100.0 / per_rep;
    return r < 1.0 ? 1 : (int)r;
}

int main(int argc, char** argv) {
    int N  = argc > 1 ? atoi(argv[1]) : (1 << 20);
    int M  = argc > 2 ? atoi(argv[2]) : 256;
    int W  = argc > 3 ? atoi(argv[3]) : 1024;
    int NB = argc > 4 ? atoi(argv[4]) : 1024;
    uint32_t seed = argc > 5 ? (uint32_t)strtoul(argv[5], 0, 10) : 12345u;
    int work = argc > 6 ? atoi(argv[6]) : 100;

    uint32_t* u  = malloc(sizeof(uint32_t) * N);
    int32_t*  ia = malloc(sizeof(int32_t) * N);
    int32_t*  ib = malloc(sizeof(int32_t) * N);
    float*    fx = malloc(sizeof(float) * N);
    float*    fy = malloc(sizeof(float) * N);
    double*   da = malloc(sizeof(double) * N);
    double*   db = malloc(sizeof(double) * N);
    uint8_t*  b8 = malloc(N);
    uint8_t*  c8 = malloc(N);
    double*   ma = malloc(sizeof(double) * M * M);
    double*   mb = malloc(sizeof(double) * M * M);
    double*   mc = calloc((size_t)M * M, sizeof(double));
    float*    s0 = malloc(sizeof(float) * W * W);
    float*    s1 = calloc((size_t)W * W, sizeof(float));
    Body*     bd = malloc(sizeof(Body) * NB);
    uint32_t  hist[256];

    uint32_t r = seed;
    for (int i = 0; i < N; i++) {
        r = r * 1664525u + 1013904223u;
        u[i] = r; ia[i] = (int32_t)(r >> 8) - 4000000; ib[i] = (int32_t)(r >> 12) % 1000;
        fx[i] = (float)(r >> 20) * 0.25f; fy[i] = (float)(i & 1023) * 0.5f;
        da[i] = (double)(r >> 16) * 0.125; db[i] = (double)(i % 977) * 0.5;
        b8[i] = (uint8_t)(r >> 24);
        c8[i] = 0;
    }
    for (int i = 0; i < M * M; i++) { ma[i] = (double)((i + seed) % 31) * 0.5; mb[i] = (double)(i % 17) * 0.25; }
    for (int i = 0; i < W * W; i++) s0[i] = (float)((i * 7 + seed) % 101);
    for (int i = 0; i < NB; i++) {
        bd[i].x = (i + seed) % 37; bd[i].y = i % 41; bd[i].z = i % 43; bd[i].vx = bd[i].vy = bd[i].vz = 0; bd[i].m = 1.0 + (i % 5);
    }

    double t, c; uint64_t cs; int R;
    cyc_open();
    const double E = 1048576.0;   // unit of work: one pass over 2^20 elements

    R = reps(100 * E, N, work);
    t = now_ms(); c = mcyc(); cs = 0; for (int k = 0; k < R; k++) cs += k_sum_u32(u, N);
    printf("sum_u32      %20llu %9.3f %9.2f\n", (unsigned long long)cs, now_ms() - t, mcyc() - c);

    R = reps(100 * E, N, work);
    t = now_ms(); c = mcyc(); cs = 0; for (int k = 0; k < R; k++) cs += (uint64_t)k_dot_i32(ia, ib, N);
    printf("dot_i32      %20llu %9.3f %9.2f\n", (unsigned long long)cs, now_ms() - t, mcyc() - c);

    R = reps(100 * E, N, work);
    t = now_ms(); c = mcyc(); for (int k = 0; k < R; k++) k_saxpy(fy, fx, 0.001f, N);
    { double s = 0; for (int i = 0; i < N; i += 97) s += fy[i]; cs = (uint64_t)s; }
    printf("saxpy_f32    %20llu %9.3f %9.2f\n", (unsigned long long)cs, now_ms() - t, mcyc() - c);

    R = reps(60 * E, N, work);
    t = now_ms(); c = mcyc(); { double s = 0; for (int k = 0; k < R; k++) s += k_dot_f64(da, db, N); cs = (uint64_t)(s / 1e6); }
    printf("dot_f64      %20llu %9.3f %9.2f\n", (unsigned long long)cs, now_ms() - t, mcyc() - c);

    R = reps(4.0 * 256 * 256 * 256, (double)M * M * M, work);
    t = now_ms(); c = mcyc(); for (int k = 0; k < R; k++) k_matmul(mc, ma, mb, M);
    { double s = 0; for (int i = 0; i < M * M; i += 13) s += mc[i]; cs = (uint64_t)s; }
    printf("matmul_f64   %20llu %9.3f %9.2f\n", (unsigned long long)cs, now_ms() - t, mcyc() - c);

    R = reps(20 * E, (double)W * W, work);
    t = now_ms(); c = mcyc(); for (int k = 0; k < R; k++) { k_stencil(s1, s0, W, W); k_stencil(s0, s1, W, W); }
    { double s = 0; for (int i = 0; i < W * W; i += 101) s += s0[i]; cs = (uint64_t)(s * 16.0); }
    printf("stencil_f32  %20llu %9.3f %9.2f\n", (unsigned long long)cs, now_ms() - t, mcyc() - c);

    R = reps(60 * E, N, work);
    t = now_ms(); c = mcyc(); memset(hist, 0, sizeof(hist)); for (int k = 0; k < R; k++) k_histogram(hist, b8, N);
    cs = 0; for (int i = 0; i < 256; i++) cs = cs * 31 + hist[i];
    printf("histogram    %20llu %9.3f %9.2f\n", (unsigned long long)cs, now_ms() - t, mcyc() - c);

    R = reps(60 * E, N, work);
    t = now_ms(); c = mcyc(); for (int k = 0; k < R; k++) k_prefix_sum(u, N);
    printf("prefix_sum   %20llu %9.3f %9.2f\n", (unsigned long long)u[N - 1] + u[N / 2], now_ms() - t, mcyc() - c);

    R = reps(40 * E, N, work);
    t = now_ms(); c = mcyc(); cs = 0; for (int k = 0; k < R; k++) cs += k_xorshift_mix(u, N);
    printf("xorshift_mix %20llu %9.3f %9.2f\n", (unsigned long long)cs, now_ms() - t, mcyc() - c);

    R = reps(60 * E, N, work);
    t = now_ms(); c = mcyc(); cs = 0; for (int k = 0; k < R; k++) cs += (uint64_t)k_count_if(ia, N, -1000000 + k, 1000000);
    printf("count_if     %20llu %9.3f %9.2f\n", (unsigned long long)cs, now_ms() - t, mcyc() - c);

    R = reps(60 * E, N, work);
    t = now_ms(); c = mcyc(); for (int k = 0; k < R; k++) k_byte_scale(c8, b8, N, 300 + k % 200, 8);
    cs = 0; for (int i = 0; i < N; i += 7) cs += c8[i];
    printf("byte_scale   %20llu %9.3f %9.2f\n", (unsigned long long)cs, now_ms() - t, mcyc() - c);

    R = reps(10.0 * 1024 * 1024, (double)NB * NB, work);
    t = now_ms(); c = mcyc(); for (int k = 0; k < R; k++) k_nbody_step(bd, NB, 0.01);
    { double s = 0; for (int i = 0; i < NB; i++) s += bd[i].x + bd[i].y + bd[i].z; cs = (uint64_t)(s * 1000.0); }
    printf("nbody_f64    %20llu %9.3f %9.2f\n", (unsigned long long)cs, now_ms() - t, mcyc() - c);
    return 0;
}
