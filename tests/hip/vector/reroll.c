// Statements that differ only in subscripts going up by one become vectors (reroll() in src/gpu_vec_rewrite.hpp), and look-alikes.
#include <stdio.h>
#define NI __attribute__((noinline))
NI void r_mat(double *o, const double A[4][4], const double B[4][4]) {
    double r[8]; unsigned n;
    r[0] = A[0][0]*B[0][0] + A[0][1]*B[1][0] + A[0][2]*B[2][0]; r[1] = A[0][0]*B[0][1] + A[0][1]*B[1][1] + A[0][2]*B[2][1];
    r[2] = A[0][0]*B[0][2] + A[0][1]*B[1][2] + A[0][2]*B[2][2]; r[3] = A[0][0]*B[0][3] + A[0][1]*B[1][3] + A[0][2]*B[2][3];
    r[4] = A[1][0]*B[0][0] - A[1][1]*B[1][0] + A[1][2]*B[2][0]; r[5] = A[1][0]*B[0][1] - A[1][1]*B[1][1] + A[1][2]*B[2][1];
    r[6] = A[1][0]*B[0][2] - A[1][1]*B[1][2] + A[1][2]*B[2][2]; r[7] = A[1][0]*B[0][3] - A[1][1]*B[1][3] + A[1][2]*B[2][3];
    for (n = 0; n < 8; n++) o[n] = r[n];
}
NI void r_vec(float *restrict o, const float *restrict a, float s) { o[0] = a[4] * s + a[0]; o[1] = a[5] * s + a[1]; o[2] = a[6] * s + a[2]; o[3] = a[7] * s + a[3]; }
NI void n_alias(float *o, float *a) { o[0] = a[1] * 2 + 1; o[1] = a[2] * 2 + 1; o[2] = a[3] * 2 + 1; o[3] = a[4] * 2 + 1; }
NI void n_self(int *a) { a[1] = a[0] * 3 + 1; a[2] = a[1] * 3 + 1; a[3] = a[2] * 3 + 1; a[4] = a[3] * 3 + 1; }
NI void r_self(int *a) { a[0] = a[1] * 3 + 1; a[1] = a[2] * 3 + 1; a[2] = a[3] * 3 + 1; a[3] = a[4] * 3 + 1; }
NI void n_back(int *restrict a, int *restrict b) { a[0] = b[3] * 3; a[1] = b[2] * 3; a[2] = b[1] * 3; a[3] = b[0] * 3; }
NI void n_gap(int *restrict a, int *restrict b) { a[0] = b[0] * 3; a[1] = b[1] * 3; a[2] = b[2] * 3; a[4] = b[3] * 3; }
NI void n_op(int *restrict a, int *restrict b) { a[0] = b[0] + 3; a[1] = b[1] + 3; a[2] = b[2] - 3; a[3] = b[3] + 3; }
NI void r_add(int *restrict a, int *restrict b) { a[0] += b[0] * 5; a[1] += b[1] * 5; a[2] += b[2] * 5; a[3] += b[3] * 5; a[4] += b[4] * 5; }
NI int n_regs(int x, int y) { int t[4], u[4] = {x, y, x + y, x - y}; t[0] = u[0] * 7 + x; t[1] = u[1] * 7 + x; t[2] = u[2] * 7 + x; t[3] = u[3] * 7 + x; return t[0] ^ t[1] * t[2] - t[3]; }
int g[9];
NI void r_if(int c, int *restrict b) { if (c) { g[2] = b[0] * c + 1; g[3] = b[1] * c + 1; g[4] = b[2] * c + 1; g[5] = b[3] * c + 1; } }
NI void n_if(int c, int *restrict b) { if (c) g[2] = b[0] * c + 1; g[3] = b[1] * c + 1; g[4] = b[2] * c + 1; g[5] = b[3] * c + 1; }
int main(void) {
    double A[4][4], B[4][4], o[8]; float f[16]; int a[9], b[9]; double h = 0;
    for (int r = 0; r < 50; r++) {
        for (int i = 0; i < 16; i++) { A[i / 4][i % 4] = i * .7 + r; B[i / 4][i % 4] = i * 1.3 - r * .1; f[i] = i * .5f + r; }
        r_mat(o, A, B); for (int i = 0; i < 8; i++) h = h * .9 + o[i];
        r_mat(&A[1][1], A, B); for (int i = 0; i < 16; i++) h = h * .9 + A[i / 4][i % 4];
        r_vec(f + 8, f, 1.1f + r); n_alias(f + 2, f); n_alias(f, f + 1); for (int i = 0; i < 16; i++) h = h * .9 + f[i];
        for (int i = 0; i < 9; i++) { a[i] = i * r; b[i] = i * i - r; g[i] = i; }
        n_self(a); r_self(a + 2); n_back(a, b); n_gap(a + 1, b); n_op(a + 4, b); r_add(a + 3, b); r_if(r & 1, b); for (int i = 0; i < 9; i++) h = h * .9 + a[i] + g[i];
        n_if(r & 2, b + 1); for (int i = 0; i < 9; i++) h = h * .9 + g[i]; h += n_regs(r, 9);
        if (r % 7 == 0) printf("%.17g\n", h);
    }
    printf("%.17g\n", h); return 0;
}
