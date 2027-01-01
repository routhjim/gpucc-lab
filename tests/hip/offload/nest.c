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

static void g_seidel(int steps) { for (int t = 0; t < steps; t++) for (int i = 1; i < N - 1; i++) for (int j = 1; j < M - 1; j++) A[i][j] = (A[i-1][j] + A[i][j-1] + A[i][j] + A[i+1][j]) / 4.0; }
static void n_sum(int steps) { double s = 0; for (int t = 0; t < steps; t++) for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) s += A[i][j]; B[0][0] = s; }
static void g_if(int steps) { for (int t = 0; t < steps; t++) for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) if (A[i][j] > 0.5) A[i][j] = A[i][j] * 0.5; }
static void n_call(int steps) { for (int t = 0; t < steps; t++) for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) A[i][j] = sin(A[i][j]); }
static void n_volatile(int steps, volatile double (*a)[M]) { for (int t = 0; t < steps; t++) for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) a[i][j] = a[i][j] * 0.5; }
typedef volatile double vd;
static void n_volatile2(int steps, vd (*a)[M]) { { double (*a)[M] = B; (void)a; } for (int t = 0; t < steps; t++) for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) a[i][j] = a[i][j] * 0.5; }
static void n_volatile3(int steps) { volatile double k = 0.5; for (int t = 0; t < steps; t++) for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) A[i][j] = A[i][j] * k; }
static void n_rows(int steps, double** a) { for (int t = 0; t < steps; t++) for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) a[i][j] = a[i][j] * 0.5 + t; }
static void n_index(int steps, int* ix) { for (int t = 0; t < steps; t++) for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) A[ix[i]][j] = A[ix[i]][j] * 0.5 + 1.0; }
/* wavefronts: no loop is parallel, diagonals are */
static void g_sor(int steps, int n, int m) { for (int t = 0; t < steps; t++) for (int i = n - 2; i >= 1; i--) for (int j = 1; j < m - 1; j++) P[i][j] = 0.2 * (P[i-1][j] + P[i+1][j] + P[i][j-1] + P[i][j+1] + B[i][j]); }      /* rows downwards */
static void g_line(int steps, int n, double* restrict y) { for (int t = 0; t < steps; t++) for (int i = 2; i < n - 1; i++) y[i] = 0.25 * (y[i-2] + y[i-1] + y[i] + y[i+1]); }                                                  /* one dimension */
static void g_chain(int n, int (*restrict c)[M]) { for (int i = n - 1; i >= 0; i--) for (int j = i + 2; j < n; j++) { c[i][j] = 1000000; for (int k = i + 1; k < j; k++) { int q = c[i][k] + c[k][j] + i * k % 7; if (q < c[i][j]) c[i][j] = q; } } }     /* best bracketing */
static void g_twoarr(int steps, int n, int m) { for (int t = 0; t < steps; t++) for (int i = 1; i < n; i++) for (int j = 1; j < m; j++) { P[i][j] = 0.5 * P[i-1][j] + 0.25 * Q[i][j-1]; Q[i][j] = 0.5 * Q[i][j] + P[i-1][j-1] * 0.125; } }
static void n_far(int steps, int n, int m) { for (int t = 0; t < steps; t++) for (int i = 1; i < n; i++) for (int j = 0; j < m; j++) P[i][j] = 0.5 * P[i-1][m - 1 - j] + 0.25 * P[i][j]; }                                   /* mirrored: no such diagonals */
static void n_wind(int steps, int n, int m, const int* ix) { for (int t = 0; t < steps; t++) for (int i = 1; i < n; i++) for (int j = 1; j < m; j++) P[i][j] = 0.5 * P[i-1][ix[j]] + 0.25 * P[i][j-1]; }              /* places only known at run time */
static double n_wsum(int steps, int n, int m) { double s = 0; for (int t = 0; t < steps; t++) for (int i = 1; i < n; i++) for (int j = 1; j < m; j++) { P[i][j] = 0.5 * P[i-1][j] + 0.25 * P[i][j-1]; s += P[i][j]; } return s; }      /* and a sum in order */
/* more rows than a launch takes groups in its second and third dimension */
static void g_long(int steps, int n, float* restrict x) { for (int t = 0; t < steps; t++) for (int i = 0; i < n; i++) for (int j = 0; j < 8; j++) x[i * 8 + j] = x[i * 8 + j] * 0.5f + (float)(i % 13); }
static void g_long3(int steps, int n, float* restrict x) { for (int t = 0; t < steps; t++) for (int i = n - 1; i >= 0; i--) for (int j = 0; j < 2; j++) for (int k = 0; k < 8; k++) x[i * 16 + j * 8 + k] = x[i * 16 + j * 8 + k] * 0.5f + (float)(i % 11 + k); }
static void g_gap(int steps) { for (int t = 0; t < steps; t++) for (int i = 0; i < N / 2; i++) for (int j = 0; j < M; j++) A[2 * i][j] = A[2 * i][j] * 0.5; }
static void g_step(int steps) { for (int t = 0; t < steps; t++) for (int i = t; i < N; i++) for (int j = 0; j < M; j++) A[i][j] = A[i][j] * 0.5; }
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
static void g_calls2(int steps, double* a, double* b, int n) { for (int t = 0; t < steps; t++) { for (int i = 1; i < n - 1; i++) b[i] = a[i] + 0.3 * lap(a[i-1], a[i], a[i+1]); b[0] = 0.0; copy_back(n, a, b); } }   /* one element stored on its own */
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

/* ---- triangles, factorisations, nests by themselves ---- */
#define T 120
static double L1[T][T], L2[T][T], L3[T][T], fx[T], fy[T], px[T], py[T]; static int D1[T][T];
static void g_lu(int n, double a[T][T]) {                                                      /* the textbook form, step by step */
    for (int k = 0; k < n; k++) for (int i = k + 1; i < n; i++) { double f = a[i][k] / a[k][k]; a[i][k] = f; for (int j = k + 1; j < n; j++) a[i][j] -= f * a[k][j]; }
}
static void g_lurow(int n, double a[T][T]) {                                                   /* row by row */
    int i, j, k;
    for (i = 0; i < n; i++) {
        for (j = 0; j < i; j++) { for (k = 0; k < j; k++) a[i][j] -= a[i][k] * a[k][j]; a[i][j] /= a[j][j]; }
        for (j = i; j < n; j++) for (k = 0; k < i; k++) a[i][j] -= a[i][k] * a[k][j];
    }
}
static void g_crout(double* a, int size) {
    int i, j, k; double sum;
    for (i = 0; i < size; i++) {
        for (j = i; j < size; j++) { sum = a[i*size+j]; for (k = 0; k < i; k++) sum -= a[i*size+k] * a[k*size+j]; a[i*size+j] = sum; }
        for (j = i + 1; j < size; j++) { sum = a[j*size+i]; for (k = 0; k < i; k++) sum -= a[j*size+k] * a[k*size+i]; a[j*size+i] = sum / a[i*size+i]; }
    }
}
static void g_chol(int n, double a[T][T]) {
    int i, j, k;
    for (i = 0; i < n; i++) {
        for (j = 0; j < i; j++) { for (k = 0; k < j; k++) a[i][j] -= a[i][k] * a[j][k]; a[i][j] /= a[j][j]; }
        for (k = 0; k < i; k++) a[i][i] -= a[i][k] * a[i][k];
        a[i][i] = sqrt(a[i][i]);
    }
}
static void n_cholx(int n, double a[T][T]) {                                                   /* like it, but not it: subtracts the diagonal's squares twice */
    int i, j, k;
    for (i = 0; i < n; i++) {
        for (j = 0; j < i; j++) { for (k = 0; k < j; k++) a[i][j] -= a[i][k] * a[j][k]; a[i][j] /= a[j][j]; }
        for (k = 0; k <= i; k++) a[i][i] -= a[i][k] * a[i][k];
        a[i][i] = sqrt(fabs(a[i][i]));
    }
}
static void g_paths(int n, int d[T][T]) { for (int k = 0; k < n; k++) for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) d[i][j] = d[i][j] < d[i][k] + d[k][j] ? d[i][j] : d[i][k] + d[k][j]; }
static void g_pathsif(int n, int* d) { for (int k = 0; k < n; k++) for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) if (d[i * n + k] + d[k * n + j] < d[i * n + j]) d[i * n + j] = d[i * n + k] + d[k * n + j]; }
static void g_syrk(int n, int m, double alpha, double beta) { int i, j, k; for (i = 0; i < n; i++) { for (j = 0; j <= i; j++) L3[i][j] *= beta; for (k = 0; k < m; k++) { double t = alpha * L1[i][k]; for (j = 0; j <= i; j++) L3[i][j] += t * L2[j][k]; } } }
static void g_trmm(int n, int m) { for (int i = 0; i < n; i++) for (int j = 0; j < m; j++) { for (int k = i + 1; k < n; k++) L3[i][j] += L1[k][i] * L3[k][j]; L3[i][j] = 1.5 * L3[i][j]; } }
static void g_symm(int n, int m) { double t2; for (int i = 0; i < n; i++) for (int j = 0; j < m; j++) { t2 = 0; for (int k = 0; k < i; k++) { L3[k][j] += 1.5 * L2[i][j] * L1[i][k]; t2 += L2[k][j] * L1[i][k]; } L3[i][j] = 1.2 * L3[i][j] + 1.5 * L2[i][j] * L1[i][i] + 1.5 * t2; } }
static void g_cov(int n, int m) { for (int i = 0; i < m; i++) for (int j = i; j < m; j++) { L3[i][j] = 0; for (int k = 0; k < n; k++) L3[i][j] += L1[k][i] * L1[k][j]; L3[i][j] /= n - 1.0; L3[j][i] = L3[i][j]; } }
static void g_corr(int n, int m) { int i, j, k; for (i = 0; i < m - 1; i++) { L3[i][i] = 1.0; for (j = i + 1; j < m; j++) { L3[i][j] = 0; for (k = 0; k < n; k++) L3[i][j] += L1[k][i] * L1[k][j]; L3[j][i] = L3[i][j]; } } L3[m-1][m-1] = 1.0; }
static void g_bodies(int n, double eps) { for (int i = 0; i < n; i++) { double x = 0, y = 0; for (int j = 0; j < n; j++) { double dx = px[j] - px[i], dy = py[j] - py[i], r = dx * dx + dy * dy + eps; double s = 1.0 / (r * sqrt(r)); x += dx * s; y += dy * s; } fx[i] = x; fy[i] = y; } }
static void g_down(int n) { for (int k = n - 1, z = 0; z < 1; z++) (void)k; for (int t = 0; t < n; t++) for (int i = n - 1 - t; i >= 0; i--) for (int j = n - 1; j >= i; j--) L3[i][j] = L3[i][j] * 0.5 + t; }
static void n_solve(int n) { for (int i = 0; i < n; i++) { double w = fx[i]; for (int j = 0; j < i; j++) w -= L1[i][j] * fy[j]; fy[i] = w; } }
static void c_rowdep(int n) { for (int k = 0; k < n; k++) for (int i = k; i < n; i++) for (int j = k; j < n; j++) L1[i][j] -= L1[i][k] * L1[k][j] * 1e-3; }     /* i and j start at k: row and column k change while they are read */

static unsigned sd = 5; static unsigned long bits(void) { unsigned long r = 0; for (int i = 0; i < 4; i++) { sd = sd * 1103515245u + 12345u; r = r << 16 | (sd >> 12 & 0xffff); } return r; }
static double rnd(void) { return (double)(bits() >> 12) / 4503599627370496.0 - 0.5; }
static void init(void) {
    for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) { A[i][j] = rnd(); B[i][j] = rnd(); P[i][j] = rnd(); Q[i][j] = rnd(); ia[i][j] = (int)(bits() % 50); ib[i][j] = 3; fa[i * M + j] = (float)rnd(); fb[i * M + j] = (float)rnd(); fc[i * M + j] = 1; us[i * M + j] = (unsigned short)bits(); }
    for (int i = 0; i < N; i++) { ix1[i] = i ? i - 1 : 0; sc[i] = (signed char)i; }
    for (int i = 0; i < T; i++) { px[i] = rnd(); py[i] = rnd(); fx[i] = rnd(); fy[i] = rnd(); for (int j = 0; j < T; j++) { L1[i][j] = rnd() + (i == j) * 100; L2[i][j] = rnd(); L3[i][j] = rnd(); D1[i][j] = i == j ? 0 : 1 + (int)(bits() % 900); } }
    for (int i = 0; i < 20; i++) for (int j = 0; j < 24; j++) for (int k = 0; k < 28; k++) C3[i][j][k] = D3[i][j][k] = rnd();
    for (int i = 0; i < 3 * N * M; i++) big[i] = rnd(); for (int i = 0; i < S + 4; i++) line[i] = i; memset(out, 0, sizeof out);
}
static unsigned long H; static void h(const void* p, size_t n) { for (size_t i = 0; i < n; i++) { H ^= ((const unsigned char*)p)[i]; H *= 1099511628211ul; } }
static void show(const char* n) {
    H = 1469598103934665603ul; h(A, sizeof A); h(B, sizeof B); h(P, sizeof P); h(Q, sizeof Q); h(fa, sizeof fa); h(fb, sizeof fb); h(fc, sizeof fc); h(C3, sizeof C3); h(D3, sizeof D3); h(ia, sizeof ia); h(ib, sizeof ib); h(big, sizeof big); h(us, sizeof us); h(sc, sizeof sc); h(L1, sizeof L1); h(L2, sizeof L2); h(L3, sizeof L3); h(fx, sizeof fx); h(fy, sizeof fy); h(D1, sizeof D1); h(out, sizeof out);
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
    g_calls(S); show("g_calls"); g_calls2(S, big, big + 6000, 5000); show("g_calls2"); g_calls3(S, big, big + 6000, 5000); show("g_calls3"); g_typedef(S, A, B); show("g_typedef"); g_border(S, N, M, fa, fb); show("g_border"); g_border(S + 1, N, M, fa, fb); show("g_border");
    g_index(S, 30, 14, 12, fa, fb); show("g_index"); printf("%d\n", g_converge(A, B, 1e-3, 500)); show("g_converge"); printf("%d\n", g_converge(A, B, 0.3, 500)); show("g_converge");
    { int lo; long to; g_while(S, &lo, &to); printf("%d %ld\n", lo, to); show("g_while"); g_while(0, &lo, &to); printf("%d %ld\n", lo, to); show("c_while no steps"); }
    for (int i = 0; i < N * M; i++) fa[i] = fabsf(fa[i]) + 0.5f; g_srad(S, fa, fb, N, M); show("g_srad");
    for (int i = 0; i < N * M; i++) { unsigned long u = bits() & 0x7fffffffffffffffUL; unsigned v = (unsigned)bits() & 0x7fffffffu; memcpy(&big[i], &u, 8); memcpy(&fa[i], &v, 4); if (!(big[i] < INFINITY)) big[i] = i; if (!(fa[i] < INFINITY)) fa[i] = i; } g_sqrt(1, big, fa, N * M); show("g_sqrt");
    g_inner(S); show("g_inner"); g_many(S, N, M, 3, 5, 7, 11, .11, .12, .13, .14, .15, .16, .5f, .25f, .125f, .75f); show("g_many"); c_outside(S, big, big + 9000, 5000, 6000); show("c_outside");
    g_lu(T, L1); show("g_lu"); g_lurow(T, L1); show("g_lurow"); g_crout(L1[0], T); show("g_crout");
    for (int i = 0; i < T; i++) for (int j = 0; j < i; j++) L1[i][j] = L1[j][i];
    g_chol(T, L1); show("g_chol"); n_cholx(T, L1); show("n_cholx"); g_paths(T, D1); show("g_paths"); g_pathsif(T, D1[0]); show("g_pathsif");
    D1[3][4] = -500; D1[4][3] = 100; g_paths(T, D1); show("g_paths, negative cycle"); g_syrk(T - 1, T - 9, 1.5, 1.2); show("g_syrk"); g_trmm(T, T - 7); show("g_trmm"); g_symm(T - 2, T); show("g_symm"); g_cov(T, T - 3); show("g_cov"); g_corr(T - 5, T); show("g_corr");
    g_bodies(T, 1e-3); show("g_bodies"); g_down(T); show("g_down"); n_solve(T); show("n_solve"); c_rowdep(T); show("c_rowdep");
    n_delta(S, big, big + 9000, 5000); show("n_delta"); printf("%g\n", n_last(S)); show("n_last"); { static int ix[N]; for (int i = 0; i < N; i++) ix[i] = i * 7 % 50; n_scatter(S, ix); show("n_scatter"); } n_return(S); show("n_return"); n_static(S); show("n_static");
    c_flat(S, 40, M, M, big, big + 40 * M); show("c_flat fits"); c_flat(S, 40, M, M, big, big + 7 * M + 3); show("c_flat overlap"); c_flat(S, 40, M, M - 5, big, big + 60 * M); show("c_flat short rows");
    c_flat(0, 40, M, M, big, big + 40 * M); show("c_flat no steps"); c_flat(S, 0, M, M, big, big + 40 * M); show("c_flat no rows"); g_jacobi(0, N, M, A, B); show("no steps");
    g_seidel(S); show("g_seidel"); n_sum(S); show("n_sum"); g_if(S); show("g_if"); n_call(S); show("n_call"); n_volatile(S, A); show("n_volatile"); n_volatile2(S, A); show("n_volatile2"); n_volatile3(S); show("n_volatile3");
    { static double* r[N]; for (int i = 0; i < N; i++) r[i] = A[i]; n_rows(S, r); show("n_rows"); } { static int ix[N]; for (int i = 0; i < N; i++) ix[i] = i / 2; n_index(S, ix); show("n_index"); }
{ float* x = malloc(4800001 * 4); for (int i = 0; i < 4800001; i++) x[i] = i % 7; g_long(S, 600000, x); unsigned h = 0, w; for (int i = 0; i < 4800001; i++) { memcpy(&w, x + i, 4); h = h * 31 + w; } g_long3(S, 300000, x); for (int i = 0; i < 4800001; i++) { memcpy(&w, x + i, 4); h = h * 31 + w; } printf("g_long %u\n", h); free(x); }     g_sor(S, N, M); show("g_sor"); { static double y[9000]; for (int i = 0; i < 9000; i++) y[i] = (i * 37) % 101; g_line(60 * S, 9000, y); for (int i = 0; i < N * M; i++) A[i / M][i % M] = y[i]; show("g_line"); }
    { static int c[M][M]; for (int i = 0; i < M; i++) for (int j = 0; j < M; j++) c[i][j] = (i * 5 + j * 3) % 17; g_chain(M, c); for (int i = 0; i < M; i++) for (int j = 0; j < M; j++) A[i][j] = c[i][j]; show("g_chain"); }
    g_twoarr(S, N, M); show("g_twoarr"); n_far(S, N, M); show("n_far"); { static int ix[M]; for (int i = 0; i < M; i++) ix[i] = (i * 3) % M; n_wind(S, N, M, ix); show("n_wind"); } printf("%a\n", n_wsum(S, N, M)); show("n_wsum");
    g_gap(S); show("g_gap"); g_step(S); show("g_step"); g_unsigned(S, N, M); show("g_unsigned"); g_toint(S); show("g_toint"); n_single(); show("n_single"); n_matvec(P[0], Q[0]); show("n_matvec"); n_small(); show("n_small"); n_extern(3); show("n_extern"); printf("%d\n", g_count(S)); show("g_count");
    return 0;
}
