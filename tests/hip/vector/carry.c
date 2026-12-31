// Loop vectoriser, carried elements: an element that one step stores and the next one reads stays in a variable.
//   ca_*  the report must say "carried to the next step"      no_*  must not
//   al_*  carried, and in some calls another store hits the carried elements (the guard must see it)
// Prints a checksum per case and trip count; run.sh compares with gcc.
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#define NI __attribute__((noinline))
#define W 40
typedef double D; typedef float F;
static D A[W][W], B[W][W], C[W][W], x[W * W], y[W * W]; static F f[W * W]; static int a[W * W], b[W * W]; static short h[W * W]; static unsigned u[W * W]; static uint8_t c[W * W];
NI void ca_seidel(D A[][W], int n) { for (int i = 1; i < n - 1; i++) for (int j = 1; j <= n - 2; j++) A[i][j] = (A[i-1][j-1] + A[i-1][j] + A[i-1][j+1] + A[i][j-1] + A[i][j] + A[i][j+1] + A[i+1][j-1] + A[i+1][j] + A[i+1][j+1]) / 9.0; }
NI void ca_two(D p[][W], D q[][W], D u[][W], int i, int n, D r) { int j; for (j = 1; j < n - 1; j++) { p[i][j] = -r / (r * p[i][j-1] + 3.0); q[i][j] = (u[j][i-1] + u[j][i] - r * q[i][j-1]) / (r * p[i][j-1] + 3.0); } }   // p[i][j-1] is read again behind the store to p[i][j]
NI void ca_back(D p[][W], D q[][W], D v[][W], int i, int n) { int j; for (j = n - 2; j >= 1; j--) v[j][i] = p[i][j] * v[j+1][i] + q[i][j]; }
NI void ca_down(D* x, const D* y, int n) { for (int j = n - 2; j > 0; j -= 1) { x[j] = x[j+1] * 0.5 + y[j]; } }
NI void ca_flat(F* x, int n, int w) { for (int i = 1; i < n; i++) x[i * w + 2] = x[(i - 1) * w + 2] * 0.75f + x[i * w + 2]; }
NI void ca_short(short* h, int n) { for (int i = 1; i < n; i++) h[i] = h[i-1] * 7 + h[i] + 40000; }     // the value read back is the stored one, cut to 16 bits
NI void ca_byte(uint8_t* c, int n) { for (int i = 0; i < n; i++) c[i+1] = c[i] * 3 + 300; }
NI void ca_unsigned(unsigned* u, unsigned n) { for (unsigned i = 1; i < n; i++) u[i] = u[i-1] * 31u + u[i]; }
NI void ca_fill(int* a, int n) { for (int i = 0; i < n; i++) a[i+1] = a[i]; }                           // the first element goes everywhere
NI int ca_acc(int* a, int n) { int s = 0, i; for (i = 1; i < n; i++) { s += a[i-1]; a[i] = a[i-1] ^ 13; } return s * 100 + i; }
NI int ca_cond(int* a, const int* b, int n) { int s = 0; for (int i = 1; i < n; i++) { a[i] = a[i-1] + (b[i] > 0 ? a[i-1] : 5); s += b[i]; } return s; }
NI void al_out(D* x, D* y, int n) { for (int i = 1; i < n; i++) { x[i] = x[i-1] * 0.5 + 1; y[i] = x[i-1] + 3; } }
NI void al_out2(D* x, D* y, int n) { for (int i = 1; i < n; i++) { y[i] = x[i-1] + 3; x[i] = x[i-1] * 0.5 + 1; } }
NI void al_inv(int* a, int* g, int n) { for (int i = 1; i < n; i++) { g[0] += 7; a[i] = a[i-1] + 3; } }
NI void al_row(D A[][W], D* x, int n) { for (int j = 1; j < n; j++) { A[3][j] = A[3][j-1] * 0.5 + x[j]; x[j] = A[2][j] + 1; } }
NI void no_two(int* a, int n) { for (int i = 2; i < n; i++) a[i] = a[i-2] + 1; }                          // two steps back
NI void no_ahead(int* a, int n) { for (int i = 0; i < n; i++) a[i] = a[i+1] * 3; }                        // read before it is overwritten
NI void no_ahead_down(int* a, int n) { for (int i = n; i > 0; i--) a[i] = a[i-1] * 3; }
NI void no_vol(volatile int* a, int n) { for (int i = 1; i < n; i++) a[i] = a[i-1] + 1; }
NI void ca_op(int* a, int n) { for (int i = 1; i < n; i++) a[i] += a[i-1]; }
NI void ca_op2(D* x, const D* y, int n) { for (int i = 1; i < n; i++) x[i] -= x[i-1] * 0.5 + y[i]; }
NI void ca_op3(short* h, int n) { for (int i = 1; i < n; i++) { h[i] *= h[i-1] | 3; } }
NI void no_twice(int* a, int n) { for (int i = 1; i < n; i++) { a[i] = a[i-1] + 1; a[i] = a[i] * 3; } }
NI void no_both(int* a, int n) { for (int i = 1; i < n; i++) { a[i] = a[i-1] + 1; a[i+1] = a[i] * 3; } }
NI void no_minus(int* a, int n, int k) { for (int i = 1; i < n; i++) a[k - i] = a[k - i - 1] * 3; }       // runs against the counter
NI void no_step(int* a, int n) { for (int i = 1; i < n; i += 2) a[i] = a[i-1] + 1; }
NI int no_guarded(int* a, const int* b, int n) { int s = 0; for (int i = 1; i < n; i++) { a[i] = b[i] > 0 ? a[i-1] : 5; s += 3; } return s; }   // the element in front may not be readable
static uint64_t hash(void) { uint64_t r = 1; const void* t[] = {A, B, C, x, y, f, a, b, h, u, c}; size_t z[] = {sizeof A, sizeof B, sizeof C, sizeof x, sizeof y, sizeof f, sizeof a, sizeof b, sizeof h, sizeof u, sizeof c};
    for (int q = 0; q < 11; q++) for (size_t i = 0; i + 4 <= z[q]; i += 4) { uint32_t v; memcpy(&v, (const char*)t[q] + i, 4); r = (r ^ v) * 0x100000001b3ull; r ^= r >> 29; } return r; }
static void fill(void) { unsigned s = 9; for (int i = 0; i < W * W; i++) { s = s * 1103515245u + 12345u; const int v = (int)((s >> 16) & 1023) - 500; ((D*)A)[i] = v * .1; ((D*)B)[i] = v * .02 + 1; ((D*)C)[i] = v; x[i] = v * .3; y[i] = v * .7; f[i] = v * .9f; a[i] = v; b[i] = v ^ 77; h[i] = (short)v; u[i] = (unsigned)v; c[i] = (uint8_t)v; } }
#define T(name, e) { fill(); int r = 0; e; printf("%s %d %llx %d\n", name, n, (unsigned long long)hash(), r); }
int main(void) {
    static const int N[] = {0, 1, 2, 3, 4, 5, 8, 17, 38, 39};
    for (unsigned q = 0; q < sizeof N / sizeof N[0]; q++) {
        const int n = N[q];
        T("ca_seidel", ca_seidel(A, n)) T("ca_two", ca_two(A, B, C, 4, n, 1.25)) T("ca_two=", ca_two(A, A, C, 4, n, 1.25)) T("ca_two==", ca_two(A, B, A, 4, n, 1.25)) T("ca_back", ca_back(A, B, C, 5, n)) T("ca_back=", ca_back(A, B, A, 5, n)) T("ca_down", ca_down(x, y, n)) T("ca_down=", ca_down(x, x + 1, n)) T("ca_down-", ca_down(x + 1, x, n))
        T("ca_flat", ca_flat(f, n, W)) T("ca_flat0", ca_flat(f, n, 0)) T("ca_flat-", ca_flat(f + W * (W - 1), n, -W)) T("ca_flat1", ca_flat(f, n, 1)) T("ca_short", ca_short(h, n)) T("ca_byte", ca_byte(c, n)) T("ca_unsigned", ca_unsigned(u, (unsigned)n)) T("ca_fill", ca_fill(a, n)) T("ca_acc", r = ca_acc(a, n)) T("ca_cond", r = ca_cond(a, b, n)) T("ca_cond=", r = ca_cond(a, a, n)) T("ca_cond1", r = ca_cond(a, a + 1, n))
        for (int k = -3; k <= 3; k++) { T("al_out", al_out(x + 50, x + 50 + k, n)) T("al_out2", al_out2(x + 50, x + 50 + k, n)) T("al_row", al_row(A, (D*)A + 3 * W + k, n)) T("al_inv", al_inv(a + 9, a + 9 + k, n)) T("al_inv+", al_inv(a + 9, a + 9 + n + k, n)) }
        T("al_out..", al_out(x, y, n)) T("al_row..", al_row(A, x, n)) T("al_inv..", al_inv(a, b, n))
        T("no_two", no_two(a, n)) T("no_ahead", no_ahead(a, n)) T("no_ahead_down", no_ahead_down(a, n)) T("no_vol", no_vol(a, n)) T("ca_op", ca_op(a, n)) T("ca_op2", ca_op2(x, y, n)) T("ca_op3", ca_op3(h, n)) T("no_twice", no_twice(a, n)) T("no_both", no_both(a, n)) T("no_minus", no_minus(a, n, 60)) T("no_step", no_step(a, n)) T("no_guarded", r = no_guarded(a, b, n))
    }
    return 0;
}
