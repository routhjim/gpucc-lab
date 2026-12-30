/* Timing of one matrix-multiply nest: bench_matmul <n> <m> <k> <repeats>
 * C (n x m) += A (n x k) * B (k x m), flattened arrays, loop order i,k,j (the order that is kind to
 * the cache and that gcc vectorises). Prints the wall time of every call of the nest in ms, then a
 * checksum. Built three ways by bench.sh: gcc -O3, gpucc, gpucc -fgpu-offload. */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static void mm(double* c, const double* a, const double* b, int n, int m, int k_) {
    for (int i = 0; i < n; i++)
        for (int k = 0; k < k_; k++)
            for (int j = 0; j < m; j++) c[i * m + j] += a[i * k_ + k] * b[k * m + j];
}

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

int main(int argc, char** argv) {
    int n = argc > 1 ? atoi(argv[1]) : 512, m = argc > 2 ? atoi(argv[2]) : n, k = argc > 3 ? atoi(argv[3]) : n;
    int reps = argc > 4 ? atoi(argv[4]) : 3;
    double *a = malloc(sizeof(double) * n * k), *b = malloc(sizeof(double) * k * m), *c = calloc((size_t)n * m, sizeof(double));
    unsigned s = 1;
    for (long i = 0; i < (long)n * k; i++) { s = s * 1103515245u + 12345u; a[i] = (double)(s >> 8) / (1 << 24) - 0.5; }
    for (long i = 0; i < (long)k * m; i++) { s = s * 1103515245u + 12345u; b[i] = (double)(s >> 8) / (1 << 24) - 0.5; }
    for (int r = 0; r < reps; r++) {
        double t = now_ms();
        mm(c, a, b, n, m, k);
        printf("call %d %.3f ms\n", r, now_ms() - t);
    }
    double sum = 0, sq = 0;
    for (long i = 0; i < (long)n * m; i++) { sum += c[i]; sq += c[i] * c[i]; }
    printf("checksum %.12e %.12e\n", sum, sq);
    return 0;
}
