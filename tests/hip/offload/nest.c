/* Time loops for the GPU nest pass. "g_": must be recognised, and must run on the GPU when everything may.
 * "c_": recognised, and turned down at run time (overlap, subscripts that leave their row, no steps, NaN,
 * accesses outside what was copied).
 * "n_": must not be recognised. Output identical to gcc's on every path. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#define N 90
#define M 70
#define S 12
static double A[N][M], B[N][M], P[N][M], Q[N][M]; static float fa[N * M], fb[N * M], fc[N * M];
static double C3[20][24][28], D3[20][24][28]; static int ia[N][M], ib[N][M]; static double line[S + 4];
static int ix1[N]; static unsigned short us[N * M]; static signed char sc[N]; static double big[3 * N * M]; static long out[6]; static double w0 = 0.2; static float fw = 0.11f;
typedef double real;

static void g_jacobi(int steps, int n, int m, double a[N][M], double b[N][M]) {
    int t, i = -1, j = -1;
    for (t = 0; t < steps; t++) {
        for (i = 1; i < n - 1; i++) for (j = 1; j < m - 1; j++) b[i][j] = 0.2 * (a[i][j] + a[i][j-1] + a[i][1+j] + a[1+i][j] + a[i-1][j]);
        for (i = 1; i < n - 1; i++) for (j = 1; j < m - 1; j++) a[i][j] = b[i][j];
    }
    out[0] = t; out[1] = i; out[2] = j;
}
static void g_swap(int steps, int n, int m, float* p, float* q, float** last) {         /* flat, pointers change places */
    for (int t = 0; t < steps; t++) {
        for (int i = 1; i < n - 1; i++) for (int j = 1; j < m - 1; j++) q[i * m + j] = p[i * m + j] + fw * (p[(i - 1) * m + j] + p[(i + 1) * m + j] + p[i * m + j - 1] + p[i * m + j + 1] - 4.0f * p[i * m + j]);
        float* tmp = p; p = q; q = tmp;
    }
    last[0] = p; last[1] = q;
}
static void g_fdtd(int steps, real ex[N][M], real ey[N][M], real hz[N][M], const double* f) {
    for (int t = 0; t < steps; t++) {
        for (int j = 0; j < M; j++) ey[0][j] = f[t];
        for (int i = 1; i < N; i++) for (int j = 0; j < M; j++) ey[i][j] = ey[i][j] - 0.5 * (hz[i][j] - hz[i-1][j]);
#pragma omp parallel for
        for (int i = 0; i < N; i++) for (int j = 1; j < M; j++) ex[i][j] -= 0.5 * (hz[i][j] - hz[i][j-1]);
        for (int i = 0; i < N - 1; i++) for (int j = 0; j < M - 1; j++) hz[i][j] -= 0.7 * (ex[i][j+1] - ex[i][j] + ey[i+1][j] - ey[i][j]);
    }
}
static void g_heat3(int steps) {                                                      /* global arrays, a global coefficient */
    for (int t = 1; t <= steps; t++) {
        for (int i = 1; i < 19; i++) for (int j = 1; j < 23; j++) for (int k = 1; k < 27; k++)
            D3[i][j][k] = w0 * (C3[i+1][j][k] - 2.0 * C3[i][j][k] + C3[i-1][j][k]) + 0.125 * (C3[i][j+1][k] - 2.0 * C3[i][j][k] + C3[i][j-1][k]) + 0.125 * (C3[i][j][k+1] - 2.0 * C3[i][j][k] + C3[i][j][k-1]) + C3[i][j][k];
        for (int i = 1; i < 19; i++) for (int j = 1; j < 23; j++) for (int k = 1; k < 27; k++) C3[i][j][k] = D3[i][j][k];
    }
}
static void g_adi(int steps, int n, double (*u)[M], double (*v)[M], double (*p)[M], double (*q)[M], double a) {   /* recurrences inside each row */
    int t, i, j;
    for (t = 1; t <= steps; t++) {
        for (i = 1; i < n - 1; i++) {
            v[0][i] = 1.0; p[i][0] = 0.0; q[i][0] = v[0][i];
            for (j = 1; j < n - 1; j++) { p[i][j] = -a / (a * p[i][j-1] + 3.0); q[i][j] = (-a * u[j][i-1] + (1.0 + 2.0 * a) * u[j][i] - a * u[j][i+1] - a * q[i][j-1]) / (a * p[i][j-1] + 3.0); }
            v[n-1][i] = 1.0;
            for (j = n - 2; j >= 1; j--) v[j][i] = p[i][j] * v[j+1][i] + q[i][j];
        }
        for (i = 1; i < n - 1; i++) for (j = 1; j < n - 1; j++) u[i][j] = v[i][j];
    }
    out[3] = t; out[4] = i; out[5] = j;
}
static void g_life(int steps) { for (int t = 0; t < steps; t++) { for (int i = 1; i < N - 1; i++) for (int j = 1; j < M - 1; j++) { int s = ia[i-1][j] + ia[i+1][j] - 3 * ia[i][j-1]; ib[i][j] = s * 7 + t; } for (int i = 1; i < N - 1; i++) for (int j = 1; j < M - 1; j++) ia[i][j] = ib[i][j]; } }
static void g_cube(int steps, int n, double* a, double* b) {                              /* (z*n + y)*n + x with one n */
    for (int t = 0; t < steps; t++) {
        for (int z = 1; z < n - 1; z++) for (int y = 1; y < n - 1; y++) for (int x = 1; x < n - 1; x++) b[z*n*n + y*n + x] = (a[(z-1)*n*n + y*n + x] + a[(z*n + y + 1)*n + x] + a[z*n*n + y*n + x - 1]) / 3.0;
        for (int z = 1; z < n - 1; z++) for (int y = 1; y < n - 1; y++) for (int x = 1; x < n - 1; x++) a[z*n*n + y*n + x] = b[z*n*n + y*n + x];
    }
}
static void g_div(int steps, double* a, double* b, float* c, float* d, int n) {         /* division, conversions, on all kinds of operands */
    for (int t = 0; t < steps; t++) for (int i = 0; i < n; i++) { a[i] = b[i] / (a[i] + 1e-300); c[i] = d[i] / (c[i] + 1e-38f); }
}
static void c_nan(int steps, double (*a)[M], double (*b)[M]) { for (int t = 0; t < steps; t++) { for (int i = 1; i < N - 1; i++) for (int j = 1; j < M - 1; j++) b[i][j] = 0.5 * (a[i-1][j] + a[i][j+1]); for (int i = 1; i < N - 1; i++) for (int j = 1; j < M - 1; j++) a[i][j] = b[i][j]; } }
static void c_flat(int steps, int n, int m, int ld, double* a, double* b) {              /* rows overlap when ld < m; arrays overlap when the caller says so */
    for (int t = 0; t < steps; t++) { for (int i = 0; i < n; i++) for (int j = 0; j < m; j++) b[i * ld + j] = a[i * ld + j] * 1.5 + 0.1; for (int i = 0; i < n; i++) for (int j = 0; j < m; j++) a[i * ld + j] = b[i * ld + j]; }
}

static void n_seidel(int steps) { for (int t = 0; t < steps; t++) for (int i = 1; i < N - 1; i++) for (int j = 1; j < M - 1; j++) A[i][j] = (A[i-1][j] + A[i][j-1] + A[i][j] + A[i+1][j]) / 4.0; }
static void n_sum(int steps) { double s = 0; for (int t = 0; t < steps; t++) for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) s += A[i][j]; B[0][0] = s; }
static void g_if(int steps) { for (int t = 0; t < steps; t++) for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) if (A[i][j] > 0.5) A[i][j] = A[i][j] * 0.5; }
static void n_call(int steps) { for (int t = 0; t < steps; t++) for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) A[i][j] = sin(A[i][j]); }
static void n_volatile(int steps, volatile double (*a)[M]) { for (int t = 0; t < steps; t++) for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) a[i][j] = a[i][j] * 0.5; }
typedef volatile double vd;
static void n_volatile2(int steps, vd (*a)[M]) { { double (*a)[M] = B; (void)a; } for (int t = 0; t < steps; t++) for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) a[i][j] = a[i][j] * 0.5; }
static void n_volatile3(int steps) { volatile double k = 0.5; for (int t = 0; t < steps; t++) for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) A[i][j] = A[i][j] * k; }
static void n_rows(int steps, double** a) { for (int t = 0; t < steps; t++) for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) a[i][j] = a[i][j] * 0.5 + t; }
static void n_index(int steps, int* ix) { for (int t = 0; t < steps; t++) for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) A[ix[i]][j] = A[ix[i]][j] * 0.5 + 1.0; }
static void n_gap(int steps) { for (int t = 0; t < steps; t++) for (int i = 0; i < N / 2; i++) for (int j = 0; j < M; j++) A[2 * i][j] = A[2 * i][j] * 0.5; }
static void n_step(int steps) { for (int t = 0; t < steps; t++) for (int i = t; i < N; i++) for (int j = 0; j < M; j++) A[i][j] = A[i][j] * 0.5; }
static void g_unsigned(int steps, unsigned n, unsigned m) { for (int t = 0; t < steps; t++) for (unsigned i = 0; i < n; i++) for (unsigned j = 0; j < m; j++) fa[i * m + j] = fa[i * m + j] * 0.5f; }
static void g_toint(int steps) { for (int t = 0; t < steps; t++) for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) ia[i][j] = A[i][j] * 10.0; }
static void n_single(void) { for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) B[i][j] = A[i][j] * 2.0 + 1.0; }         /* one pass over the data: never worth it */
static void n_matvec(double* y, const double* x) { for (int i = 0; i < N; i++) { y[i] = 0; for (int j = 0; j < M; j++) y[i] += A[i][j] * x[j]; } }
static void n_small(void) { static double a[4][4]; for (int t = 0; t < 4; t++) for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) a[i][j] = a[i][j] * 0.5 + t; B[1][1] = a[2][2]; }
static void n_extern(int steps) { extern int putchar(int); for (int t = 0; t < steps; t++) { for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) A[i][j] = A[i][j] * 0.5; putchar('.'); } }
static int g_count(int steps) { int k = 0; for (int t = 0; t < steps; t++) for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) { A[i][j] = A[i][j] * 0.5; k++; } return k; }

/* ---- conditions, calls, reductions, parts that stay on the host ---- */
typedef float FLOAT; typedef double grid[N][M]; typedef grid* gridp;
static void sweep(double (*to)[M], double (*from)[M], int n, int m, double k) { int i, j; for (i = 1; i < n - 1; i++) for (j = 1; j < m - 1; j++) to[i][j] = from[i][j] + k * (from[i-1][j] + from[i+1][j] - 2.0 * from[i][j]); }
static double lap(double w, double c, double e) { return w - 2.0 * c + e; }
static void copy_back(int n, double* to, const double* from) { double t; for (int i = 0; i < n; i++) { t = from[i]; to[i] = t; } return; }
static void g_calls(int steps) { for (int t = 0; t < steps; t++) { sweep(B, A, N, M, 0.2); sweep(A, B, N, M, 0.1 + w0); } }                   /* the nests are in a function */
static void n_calls2(int steps, double* a, double* b, int n) { for (int t = 0; t < steps; t++) { for (int i = 1; i < n - 1; i++) b[i] = a[i] + 0.3 * lap(a[i-1], a[i], a[i+1]); b[0] = 0.0; copy_back(n, a, b); } }   /* one element stored on its own */
static void g_calls3(int steps, double* a, double* b, int n) { for (int t = 0; t < steps; t++) { for (int i = 1; i < n - 1; i++) b[i] = a[i] + 0.3 * lap(a[i-1], a[i], a[i+1]); copy_back(n - 1, a, b); } }
static void g_typedef(int steps, grid a, grid b) { for (int t = 0; t < steps; t++) { for (int i = 1; i < N - 1; i++) for (int j = 1; j < M - 1; j++) b[i][j] = 0.25 * (a[i-1][j] + a[i+1][j] + a[i][j-1] + a[i][j+1]); for (int i = 1; i < N - 1; i++) for (int j = 1; j < M - 1; j++) a[i][j] = b[i][j]; } }
static void g_border(int steps, int n, int m, FLOAT* p, FLOAT* q) {                             /* neighbours that do not exist are not read */
    for (int t = 0; t < steps; t++) {
        for (int i = 0; i < n; i++) for (int j = 0; j < m; j++) {
            FLOAT c = p[i * m + j], s = 0;
            if (i > 0) s += p[(i - 1) * m + j] - c;
            if (i < n - 1) s += p[(i + 1) * m + j] - c; else if (j == 0 || j == m - 1) s -= 0.5f * c;
            s += (j > 0 ? p[i * m + j - 1] : c) + (j < m - 1 && i != 3 ? p[i * m + j + 1] : c) - 2.0f * c;
            q[i * m + j] = c + 0.1f * s;
        }
        FLOAT* tmp = p; p = q; q = tmp;
    }
}
static void g_index(int steps, int nx, int ny, int nz, float* a, float* b) {                    /* as Rodinia's hotspot3D */
    int i = 0, c, w, e, n, s, d, u;
    do {
        for (int z = 0; z < nz; z++) for (int y = 0; y < ny; y++) for (int x = 0; x < nx; x++) {
            c = x + y * nx + z * nx * ny; w = x == 0 ? c : c - 1; e = x == nx - 1 ? c : c + 1; n = y == 0 ? c : c - nx; s = y == ny - 1 ? c : c + nx; d = z == 0 ? c : c - nx * ny; u = z == nz - 1 ? c : c + nx * ny;
            b[c] = 0.3f * a[c] + 0.1f * a[w] + 0.12f * a[e] + 0.11f * a[n] + 0.13f * a[s] + 0.09f * a[d] + 0.14f * a[u] + 0.001f * c;
        }
        float* h = a; a = b; b = h; i++;
    } while (i < steps);
    out[0] = i;
}
static int g_converge(double (*a)[M], double (*b)[M], double eps, int most) {                  /* until nothing moves much */
    double err; int it = 0;
    do {
        err = 0;
        for (int i = 1; i < N - 1; i++) for (int j = 1; j < M - 1; j++) { b[i][j] = 0.25 * (a[i-1][j] + a[i+1][j] + a[i][j-1] + a[i][j+1]); double d = fabs(b[i][j] - a[i][j]); if (d > err) err = d; }
        for (int i = 1; i < N - 1; i++) for (int j = 1; j < M - 1; j++) a[i][j] = b[i][j];
        it++;
    } while (err > eps && it < most);
    big[0] = err;
    return it;
}
static void g_while(int steps, int* lo, long* total) {                                         /* integer sums, smallest value */
    int t = 0; int least = 1 << 30; long sum = 0; unsigned odd = 0;
    while (t < steps) {
        for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) { ia[i][j] = ia[i][j] * 3 % 101 - 50; sum += ia[i][j]; if (ia[i][j] < least) least = ia[i][j]; if (ia[i][j] & 1) odd++; }
        t++;
    }
    *lo = least; *total = sum * 1000003 + odd;
}
static void g_srad(int steps, float* im, float* c, long nr, long nc) {                         /* a sum in source order, on the host */
    int* up = ix1; long i, j, k; float sum, tmp, mean, x;
    for (int t = 0; t < steps; t++) {
        sum = 0; for (j = 0; j < nc; j++) for (i = 0; i < nr; i++) { tmp = im[i + nr * j]; sum += tmp * tmp; }
        mean = sum / (nr * nc);
        for (j = 0; j < nc; j++) for (i = 0; i < nr; i++) { k = i + nr * j; x = im[up[i] + nr * j] - im[k]; c[k] = 1.0 / (1.0 + x * x / mean); if (c[k] < 0.2) { c[k] = 0.2; } else if (c[k] > 0.9) c[k] = 0.9; }
        for (j = 0; j < nc; j++) for (i = 0; i < nr; i++) { k = i + nr * j; im[k] = im[k] + 0.25 * c[k] * c[up[i] + nr * j]; }
    }
    big[1] = sum; big[2] = mean; i = 0; big[3] = j;
}
static void g_sqrt(int steps, double* a, float* f, int n) { for (int t = 0; t < steps; t++) for (int i = 0; i < n; i++) { a[i] = sqrt(a[i]); f[i] = sqrtf(f[i]); } }
static void g_inner(int steps) {                                                               /* loops inside the thread that end early, small integers */
    for (int t = 0; t < steps; t++) for (int i = 0; i < N; i++) { int k, n = 0; for (k = 0; k < M; k++) n += us[i * M + k] >> 9; for (k = 0; k < M; k++) { if (us[i * M + k] % 7 == 3) break; if (us[i * M + k] & 1) continue; n += us[i * M + k]; } us[i * M] = (unsigned short)(us[i * M] * 5 + n + i / (t + 1)); sc[i] = (signed char)(sc[i] + n); }
}
static void g_many(int steps, int n, int m, int i0, int i1, long l0, long l1, double a0, double a1, double a2, double a3, double a4, double a5, float f0, float f1, float f2, float f3) {   /* 5 arrays, 25 scalars */
    double b0 = a0 * 0.5, b1 = a1 * 0.5, b2 = a2 * 0.5, b3 = a3 * 0.5; int k0 = i0 + 1, k1 = i1 + 2; long k2 = l0 * 3, k3 = l1 - 4;
    for (int t = 0; t < steps; t++) {
        for (int i = 1; i < n - 1; i++) for (int j = 1; j < m - 1; j++) { P[i][j] = a0 * A[i][j] + a1 * A[i-1][j] + a2 * A[i+1][j] + a3 * B[i][j-1] + a4 * B[i][j+1] + a5 + b0 * Q[i][j] + b1 + b2 * Q[i][j-1] + b3; ia[i][j] = ia[i][j] * k0 + k1 + i0 * i1; fa[i * 70 + j] = f0 * fa[i * 70 + j] + f1 + f2 * f3; }
        for (int i = 1; i < n - 1; i++) for (int j = 1; j < m - 1; j++) { A[i][j] = 0.1 * P[i][j] + l0 + k2; B[i][j] = 0.2 * P[i][j] - l1 * 0.001 + k3; }
    }
}
static void c_outside(int steps, double* a, double* b, int n, int d) { for (int t = 0; t < steps; t++) for (int i = 0; i < n; i++) { b[i] = a[i] * 0.5; if (i == 5) b[i] = a[i + d]; } }         /* a[n + something] exists but was not copied */
static void c_toint(int steps) { for (int t = 0; t < steps; t++) for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) ia[i][j] = (int)(A[i][j] * 1e13); }
static void n_delta(int steps, double* a, double* b, int n) { double d = 0; for (int t = 0; t < steps; t++) { for (int i = 0; i < n; i++) { if (a[i] > 0) d = a[i]; b[i] = d; } for (int i = 0; i < n; i++) a[i] = b[i] - 0.01; } }   /* d comes from an earlier i, as in Rodinia's hotspot */
static double n_last(int steps) { double v; for (int t = 0; t < steps; t++) for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) { v = A[i][j] * 0.5; A[i][j] = v; } return v; }
static void n_scatter(int steps, int* ix) { for (int t = 0; t < steps; t++) for (int i = 0; i < N; i++) Q[0][ix[i] % M] = P[0][i % M] + t; }
static void n_return(int steps) { for (int t = 0; t < steps; t++) for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) { if (A[i][j] == 12345.0) return; A[i][j] = A[i][j] * 0.5; } }
static void helper_static(double* a) { static int k; for (int i = 0; i < N; i++) a[i] += k; k++; }
static void n_static(int steps) { for (int t = 0; t < steps; t++) helper_static(P[0]); }

static unsigned sd = 5; static unsigned long bits(void) { unsigned long r = 0; for (int i = 0; i < 4; i++) { sd = sd * 1103515245u + 12345u; r = r << 16 | (sd >> 12 & 0xffff); } return r; }
static double rnd(void) { return (double)(bits() >> 12) / 4503599627370496.0 - 0.5; }
static void init(void) {
    for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) { A[i][j] = rnd(); B[i][j] = rnd(); P[i][j] = rnd(); Q[i][j] = rnd(); ia[i][j] = (int)(bits() % 50); ib[i][j] = 3; fa[i * M + j] = (float)rnd(); fb[i * M + j] = (float)rnd(); fc[i * M + j] = 1; us[i * M + j] = (unsigned short)bits(); }
    for (int i = 0; i < N; i++) { ix1[i] = i ? i - 1 : 0; sc[i] = (signed char)i; }
    for (int i = 0; i < 20; i++) for (int j = 0; j < 24; j++) for (int k = 0; k < 28; k++) C3[i][j][k] = D3[i][j][k] = rnd();
    for (int i = 0; i < 3 * N * M; i++) big[i] = rnd(); for (int i = 0; i < S + 4; i++) line[i] = i; memset(out, 0, sizeof out);
}
static unsigned long H; static void h(const void* p, size_t n) { for (size_t i = 0; i < n; i++) { H ^= ((const unsigned char*)p)[i]; H *= 1099511628211ul; } }
static void show(const char* n) {
    H = 1469598103934665603ul; h(A, sizeof A); h(B, sizeof B); h(P, sizeof P); h(Q, sizeof Q); h(fa, sizeof fa); h(fb, sizeof fb); h(fc, sizeof fc); h(C3, sizeof C3); h(D3, sizeof D3); h(ia, sizeof ia); h(ib, sizeof ib); h(big, sizeof big); h(us, sizeof us); h(sc, sizeof sc); h(out, sizeof out);
    printf("%s %016lx\n", n, H); init();
}
int main(int argc, char** argv) {
    (void)argv; init(); int steps = S;
    if (argc > 1) {      /* NaNs, infinities that become NaNs, numbers that do not fit an int: compared with the same compiler's own loops */
        A[40][40] = NAN; c_nan(S, A, B); show("c_nan"); A[3][5] = INFINITY; A[2][4] = -INFINITY; c_nan(S, A, B); show("c_nan inf"); c_toint(S); show("c_toint"); return 0;
    }
    g_jacobi(S, N, M, A, B); show("g_jacobi");
    for (int s = S; s < S + 2; s++) { float* l[2]; g_swap(s, N, M, fa, fb, l); out[0] = l[0] == fa; out[1] = l[1] == fa; show("g_swap"); }
    g_fdtd(S, A, B, P, line); show("g_fdtd"); g_heat3(S); show("g_heat3"); g_adi(S, M, A, B, P, Q, 0.7); show("g_adi"); g_life(S); show("g_life"); g_cube(S, 20, big, big + 8000); show("g_cube");
    {   /* every kind of operand, NaNs excepted */
        for (int i = 0; i < N * M; i++) { unsigned long u; unsigned v; double d; float f; do { u = bits(); memcpy(&d, &u, 8); } while (isnan(d) || isinf(d)); big[i] = d; do { u = bits(); memcpy(&d, &u, 8); } while (isnan(d) || isinf(d)); big[N * M + i] = d;
            do { v = (unsigned)bits(); memcpy(&f, &v, 4); } while (isnan(f) || isinf(f)); fa[i] = f; do { v = (unsigned)bits(); memcpy(&f, &v, 4); } while (isnan(f) || isinf(f)); fb[i] = f; }
        g_div(1, big, big + N * M, fa, fb, N * M); show("g_div");
    }
    {   /* what the nests do not store must not be stored either: the first and last rows are read-only pages */
        const size_t pg = 4096; double(*m)[512] = mmap(0, 12 * pg, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        for (int i = 0; i < 12 * 512; i++) m[0][i] = rnd();
        mprotect(m, pg, PROT_READ); mprotect((char*)m + 5 * pg, pg, PROT_READ); mprotect((char*)m + 11 * pg, pg, PROT_READ);
        for (int t = 0; t < steps; t++) { for (int i = 1; i < 5; i++) for (int j = 1; j < 511; j++) m[i + 5][j] = 0.25 * (m[i-1][j] + m[i+1][j]); for (int i = 1; i < 5; i++) for (int j = 1; j < 511; j++) m[i][j] = m[i + 5][j] + 0.001; }
        memcpy(big, m, 12 * pg); munmap(m, 12 * pg); show("n_pages");      /* (one array for both halves: not provably parallel) */
        double* a = mmap(0, 24 * pg, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); double* b = a + 12 * 512; for (int i = 0; i < 24 * 512; i++) a[i] = rnd();
        mprotect(a, pg, PROT_READ); mprotect((char*)a + 11 * pg, 2 * pg, PROT_READ); mprotect((char*)a + 23 * pg, pg, PROT_READ);
        for (int t = 0; t < steps; t++) { for (int i = 1; i < 11; i++) for (int j = 1; j < 511; j++) b[i * 512 + j] = 0.3 * (a[(i-1) * 512 + j] + a[(i+1) * 512 + j] + a[i * 512 + j - 1]); for (int i = 1; i < 11; i++) for (int j = 1; j < 511; j++) a[i * 512 + j] = b[i * 512 + j]; }
        memcpy(big, a, 24 * pg); munmap(a, 24 * pg); show("g_pages");
    }
    g_calls(S); show("g_calls"); n_calls2(S, big, big + 6000, 5000); show("n_calls2"); g_calls3(S, big, big + 6000, 5000); show("g_calls3"); g_typedef(S, A, B); show("g_typedef"); g_border(S, N, M, fa, fb); show("g_border"); g_border(S + 1, N, M, fa, fb); show("g_border");
    g_index(S, 30, 14, 12, fa, fb); show("g_index"); printf("%d\n", g_converge(A, B, 1e-3, 500)); show("g_converge"); printf("%d\n", g_converge(A, B, 0.3, 500)); show("g_converge");
    { int lo; long to; g_while(S, &lo, &to); printf("%d %ld\n", lo, to); show("g_while"); g_while(0, &lo, &to); printf("%d %ld\n", lo, to); show("c_while no steps"); }
    for (int i = 0; i < N * M; i++) fa[i] = fabsf(fa[i]) + 0.5f; g_srad(S, fa, fb, N, M); show("g_srad");
    for (int i = 0; i < N * M; i++) { unsigned long u = bits() & 0x7fffffffffffffffUL; unsigned v = (unsigned)bits() & 0x7fffffffu; memcpy(&big[i], &u, 8); memcpy(&fa[i], &v, 4); if (!(big[i] < INFINITY)) big[i] = i; if (!(fa[i] < INFINITY)) fa[i] = i; } g_sqrt(1, big, fa, N * M); show("g_sqrt");
    g_inner(S); show("g_inner"); g_many(S, N, M, 3, 5, 7, 11, .11, .12, .13, .14, .15, .16, .5f, .25f, .125f, .75f); show("g_many"); c_outside(S, big, big + 9000, 5000, 6000); show("c_outside");
    n_delta(S, big, big + 9000, 5000); show("n_delta"); printf("%g\n", n_last(S)); show("n_last"); { static int ix[N]; for (int i = 0; i < N; i++) ix[i] = i * 7 % 50; n_scatter(S, ix); show("n_scatter"); } n_return(S); show("n_return"); n_static(S); show("n_static");
    c_flat(S, 40, M, M, big, big + 40 * M); show("c_flat fits"); c_flat(S, 40, M, M, big, big + 7 * M + 3); show("c_flat overlap"); c_flat(S, 40, M, M - 5, big, big + 60 * M); show("c_flat short rows");
    c_flat(0, 40, M, M, big, big + 40 * M); show("c_flat no steps"); c_flat(S, 0, M, M, big, big + 40 * M); show("c_flat no rows"); g_jacobi(0, N, M, A, B); show("no steps");
    n_seidel(S); show("n_seidel"); n_sum(S); show("n_sum"); g_if(S); show("g_if"); n_call(S); show("n_call"); n_volatile(S, A); show("n_volatile"); n_volatile2(S, A); show("n_volatile2"); n_volatile3(S); show("n_volatile3");
    { static double* r[N]; for (int i = 0; i < N; i++) r[i] = A[i]; n_rows(S, r); show("n_rows"); } { static int ix[N]; for (int i = 0; i < N; i++) ix[i] = i / 2; n_index(S, ix); show("n_index"); }
    n_gap(S); show("n_gap"); n_step(S); show("n_step"); g_unsigned(S, N, M); show("g_unsigned"); g_toint(S); show("g_toint"); n_single(); show("n_single"); n_matvec(P[0], Q[0]); show("n_matvec"); n_small(); show("n_small"); n_extern(3); show("n_extern"); printf("%d\n", g_count(S)); show("g_count");
    return 0;
}
