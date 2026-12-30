// Loop-kernel workload: numeric loops of the kind compilers vectorize.
// Prints one line per kernel: name, checksum, milliseconds. Checksums must match across compilers
// (integer kernels exactly; floating-point kernels are summed in a fixed order, no fast-math).
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

#define N  (1 << 20)
#define M  256

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1000.0 + (double)t.tv_nsec / 1e6;
}

static uint64_t k_sum_u32(const uint32_t* a, int n) {
    uint64_t s = 0;
    for (int i = 0; i < n; i++) s += a[i];
    return s;
}

static int64_t k_dot_i32(const int32_t* a, const int32_t* b, int n) {
    int64_t s = 0;
    for (int i = 0; i < n; i++) s += (int64_t)a[i] * b[i];
    return s;
}

static void k_saxpy(float* y, const float* x, float a, int n) {
    for (int i = 0; i < n; i++) y[i] = a * x[i] + y[i];
}

static double k_dot_f64(const double* a, const double* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

static void k_matmul(double* c, const double* a, const double* b, int n) {
    for (int i = 0; i < n; i++)
        for (int k = 0; k < n; k++) {
            double aik = a[i * n + k];
            for (int j = 0; j < n; j++) c[i * n + j] += aik * b[k * n + j];
        }
}

static void k_stencil(float* out, const float* in, int w, int h) {
    for (int y = 1; y < h - 1; y++)
        for (int x = 1; x < w - 1; x++)
            out[y * w + x] = 0.2f * (in[y * w + x] + in[y * w + x - 1] + in[y * w + x + 1] +
                                     in[(y - 1) * w + x] + in[(y + 1) * w + x]);
}

static void k_histogram(uint32_t* hist, const uint8_t* data, int n) {
    for (int i = 0; i < n; i++) hist[data[i]]++;
}

static void k_prefix_sum(uint32_t* a, int n) {
    for (int i = 1; i < n; i++) a[i] += a[i - 1];
}

static uint32_t k_xorshift_mix(uint32_t* a, int n) {
    uint32_t h = 2166136261u;
    for (int i = 0; i < n; i++) {
        uint32_t x = a[i];
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        a[i] = x;
        h = (h ^ x) * 16777619u;
    }
    return h;
}

static int k_count_if(const int32_t* a, int n, int32_t lo, int32_t hi) {
    int c = 0;
    for (int i = 0; i < n; i++) if (a[i] >= lo && a[i] < hi) c++;
    return c;
}

static void k_byte_scale(uint8_t* dst, const uint8_t* src, int n, int num, int shift) {
    for (int i = 0; i < n; i++) {
        int v = (src[i] * num) >> shift;
        dst[i] = (uint8_t)(v > 255 ? 255 : v);
    }
}

typedef struct { double x, y, z, vx, vy, vz, m; } Body;
static void k_nbody_step(Body* b, int n, double dt) {
    for (int i = 0; i < n; i++) {
        double ax = 0, ay = 0, az = 0;
        for (int j = 0; j < n; j++) {
            double dx = b[j].x - b[i].x, dy = b[j].y - b[i].y, dz = b[j].z - b[i].z;
            double d2 = dx * dx + dy * dy + dz * dz + 0.01;
            double inv = b[j].m / (d2 * d2);
            ax += dx * inv; ay += dy * inv; az += dz * inv;
        }
        b[i].vx += ax * dt; b[i].vy += ay * dt; b[i].vz += az * dt;
    }
    for (int i = 0; i < n; i++) { b[i].x += b[i].vx * dt; b[i].y += b[i].vy * dt; b[i].z += b[i].vz * dt; }
}

int main(void) {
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
    double*   mc = calloc(M * M, sizeof(double));
    float*    s0 = malloc(sizeof(float) * 1024 * 1024);
    float*    s1 = calloc(1024 * 1024, sizeof(float));
    Body*     bd = malloc(sizeof(Body) * 1024);
    uint32_t  hist[256];

    uint32_t r = 12345u;
    for (int i = 0; i < N; i++) {
        r = r * 1664525u + 1013904223u;
        u[i] = r; ia[i] = (int32_t)(r >> 8) - 4000000; ib[i] = (int32_t)(r >> 12) % 1000;
        fx[i] = (float)(r >> 20) * 0.25f; fy[i] = (float)(i & 1023) * 0.5f;
        da[i] = (double)(r >> 16) * 0.125; db[i] = (double)(i % 977) * 0.5;
        b8[i] = (uint8_t)(r >> 24);
    }
    for (int i = 0; i < M * M; i++) { ma[i] = (double)(i % 31) * 0.5; mb[i] = (double)(i % 17) * 0.25; }
    for (int i = 0; i < 1024 * 1024; i++) s0[i] = (float)((i * 7) % 101);
    for (int i = 0; i < 1024; i++) {
        bd[i].x = i % 37; bd[i].y = i % 41; bd[i].z = i % 43; bd[i].vx = bd[i].vy = bd[i].vz = 0; bd[i].m = 1.0 + (i % 5);
    }

    double t; uint64_t cs;

    t = now_ms(); cs = 0; for (int k = 0; k < 200; k++) cs += k_sum_u32(u, N);
    printf("sum_u32      %20llu %9.2f\n", (unsigned long long)cs, now_ms() - t);

    t = now_ms(); cs = 0; for (int k = 0; k < 200; k++) cs += (uint64_t)k_dot_i32(ia, ib, N);
    printf("dot_i32      %20llu %9.2f\n", (unsigned long long)cs, now_ms() - t);

    t = now_ms(); for (int k = 0; k < 200; k++) k_saxpy(fy, fx, 0.001f, N);
    { double s = 0; for (int i = 0; i < N; i += 97) s += fy[i]; cs = (uint64_t)s; }
    printf("saxpy_f32    %20llu %9.2f\n", (unsigned long long)cs, now_ms() - t);

    t = now_ms(); { double s = 0; for (int k = 0; k < 200; k++) s += k_dot_f64(da, db, N); cs = (uint64_t)(s / 1e6); }
    printf("dot_f64      %20llu %9.2f\n", (unsigned long long)cs, now_ms() - t);

    t = now_ms(); for (int k = 0; k < 8; k++) k_matmul(mc, ma, mb, M);
    { double s = 0; for (int i = 0; i < M * M; i += 13) s += mc[i]; cs = (uint64_t)s; }
    printf("matmul_f64   %20llu %9.2f\n", (unsigned long long)cs, now_ms() - t);

    t = now_ms(); for (int k = 0; k < 40; k++) { k_stencil(s1, s0, 1024, 1024); k_stencil(s0, s1, 1024, 1024); }
    { double s = 0; for (int i = 0; i < 1024 * 1024; i += 101) s += s0[i]; cs = (uint64_t)(s * 16.0); }
    printf("stencil_f32  %20llu %9.2f\n", (unsigned long long)cs, now_ms() - t);

    t = now_ms(); memset(hist, 0, sizeof(hist)); for (int k = 0; k < 200; k++) k_histogram(hist, b8, N);
    cs = 0; for (int i = 0; i < 256; i++) cs = cs * 31 + hist[i];
    printf("histogram    %20llu %9.2f\n", (unsigned long long)cs, now_ms() - t);

    t = now_ms(); for (int k = 0; k < 100; k++) k_prefix_sum(u, N);
    printf("prefix_sum   %20llu %9.2f\n", (unsigned long long)u[N - 1] + u[N / 2], now_ms() - t);

    t = now_ms(); cs = 0; for (int k = 0; k < 100; k++) cs += k_xorshift_mix(u, N);
    printf("xorshift_mix %20llu %9.2f\n", (unsigned long long)cs, now_ms() - t);

    t = now_ms(); cs = 0; for (int k = 0; k < 200; k++) cs += (uint64_t)k_count_if(ia, N, -1000000 + k, 1000000);
    printf("count_if     %20llu %9.2f\n", (unsigned long long)cs, now_ms() - t);

    t = now_ms(); for (int k = 0; k < 200; k++) k_byte_scale(c8, b8, N, 300 + k, 8);
    cs = 0; for (int i = 0; i < N; i += 7) cs += c8[i];
    printf("byte_scale   %20llu %9.2f\n", (unsigned long long)cs, now_ms() - t);

    t = now_ms(); for (int k = 0; k < 20; k++) k_nbody_step(bd, 1024, 0.01);
    { double s = 0; for (int i = 0; i < 1024; i++) s += bd[i].x + bd[i].y + bd[i].z; cs = (uint64_t)(s * 1000.0); }
    printf("nbody_f64    %20llu %9.2f\n", (unsigned long long)cs, now_ms() - t);
    return 0;
}
