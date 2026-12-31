/* Test program for gpucc -fgpu-kernels (tests/hip/offload/kernels.sh, docs/llm-gpu-kernels.md).
 * Two functions with a verified GPU kernel in gk_prog.c.gpucc-hints:
 *   heat:  a time loop over two grids with padded rows (the whole time loop is one kernel sequence)
 *   scale: an element-wise loop that reads a global scalar (a guard-only object)
 * main calls them in ways that must run on the GPU when one is there (large enough, disjoint) and
 * in ways that must not (overlapping arrays, a size for which the guard is false, the result
 * array being the global itself). Every line it prints must be the same on every path. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

float bias = 0.125f;

void heat(int steps, int n, int stride, double* a, double* b) {
    int s, i, j;
    for (s = 0; s < steps; s++) {
        for (i = 1; i < n - 1; i++)
            for (j = 1; j < n - 1; j++)
                b[i * stride + j] = 0.25 * (a[(i - 1) * stride + j] + a[(i + 1) * stride + j] + a[i * stride + j - 1] + a[i * stride + j + 1]);
        for (i = 1; i < n - 1; i++)
            for (j = 1; j < n - 1; j++)
                a[i * stride + j] = 0.5 * (a[i * stride + j] + b[i * stride + j]);
    }
    if (steps >= 1 && n >= 3) printf("  counters %d %d %d\n", s, i, j);
}

void scale(float* y, const float* x, float f, int n) {
    for (int i = 0; i < n; i++) y[i] = f * x[i] + bias;
}

static unsigned long long rs = 88172645463325252ull;
static double rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (double)(rs >> 11) / 9007199254740992.0; }

static void sum(const char* what, const double* p, long n) {
    double s = 0, q = 0;
    for (long i = 0; i < n; i++) { s += p[i]; q += p[i] * p[i]; }
    printf("%s %.17g %.17g\n", what, s, q);
}
static void sumf(const char* what, const float* p, long n) {
    double s = 0, q = 0;
    for (long i = 0; i < n; i++) { s += p[i]; q += (double)p[i] * p[i]; }
    printf("%s %.17g %.17g\n", what, s, q);
}

/* "ro" mode: row 0 of both grids, which heat never writes, lies on a page of its own that is made
 * read-only before the call. A path that stores to elements the loop does not write dies here. */
static int read_only_rows(int n, int steps) {
    int stride = 512;                       /* one row = 4096 bytes = one page */
    size_t bytes = (size_t)n * stride * sizeof(double);
    double* a = mmap(0, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    double* b = mmap(0, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (a == MAP_FAILED || b == MAP_FAILED || n > stride) return 1;
    for (long i = 0; i < (long)n * stride; i++) { a[i] = rnd(); b[i] = rnd(); }
    if (mprotect(a, 4096, PROT_READ) || mprotect(b, 4096, PROT_READ)) return 1;
    heat(steps, n, stride, a, b);
    sum("heat ro       ", a, (long)n * stride); sum("heat ro b     ", b, (long)n * stride);
    return 0;
}

int main(int argc, char** argv) {
    int n = argc > 1 ? atoi(argv[1]) : 40, steps = argc > 2 ? atoi(argv[2]) : 3;
    if (argc > 3 && !strcmp(argv[3], "ro")) return read_only_rows(n, steps);
    int stride = n + 3;
    long cnt = (long)n * stride + 2 * stride + 8;
    double* a = malloc(sizeof(double) * cnt), *b = malloc(sizeof(double) * cnt);
    float* x = malloc(sizeof(float) * cnt), *y = malloc(sizeof(float) * cnt);
    if (!a || !b || !x || !y) return 1;
    for (long i = 0; i < cnt; i++) { a[i] = rnd(); b[i] = rnd(); x[i] = (float)rnd(); y[i] = (float)rnd(); }

    heat(steps, n, stride, a, b);                 sum("heat          ", a, cnt); sum("heat b        ", b, cnt);
    heat(1, n, n, a, b);                          sum("heat one step ", a, cnt);
    heat(steps, n, stride, a, a + stride + 1);    sum("heat overlap  ", a, cnt);     /* the two grids share memory */
    heat(steps, 2, stride, a, b);                 sum("heat n=2      ", a, cnt);     /* nothing to do: the guard is false */
    heat(0, n, stride, a, b);                     sum("heat 0 steps  ", a, cnt);

    scale(y, x, 1.5f, (int)cnt);                  sumf("scale         ", y, cnt);
    scale(y, y + 1, 0.5f, (int)cnt - 1);          sumf("scale overlap ", y, cnt);    /* y[i] from y[i+1]: order matters */
    scale(&bias, x, 2.0f, 1);                     printf("scale on bias  %.9g\n", (double)bias);   /* the result is the scalar the loop reads */
    scale(y, x, bias, 7);                         sumf("scale small   ", y, cnt);
    free(a); free(b); free(x); free(y);
    return 0;
}
