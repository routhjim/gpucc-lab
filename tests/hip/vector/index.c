// Temporaries that are names for a linear function of the counter (`k = i + n * j; x[k] = ..`) and loops that count down: both become
// vector loops (docs/vectorize.md, "Index temporaries" and "Counting down"). v_*: must be recognised; n_*: look-alikes that must not be, or whose guard must fail.
#include <stdio.h>
#include <string.h>
#include <limits.h>
#define NI __attribute__((noinline, noclone))
static int A[700], B[700], C[700]; static double D[700], E[700]; static signed char c8[700]; static unsigned char u8[700]; static short s16[700]; static long L[700];
static unsigned long H = 1469598103934665603ul;
static void mix(const void *p, unsigned long n) { const unsigned char *q = p; while (n--) H = (H ^ *q++) * 1099511628211ul; }
static void fill(void) {
    for (int i = 0; i < 700; i++) { A[i] = i * 7919 ^ 0x55; B[i] = (i * 31337) % 1009 - 500; C[i] = i * 12345677; D[i] = i * 0.37 - 60; E[i] = (i % 17) * 1.25 - 9; c8[i] = i * 77; u8[i] = i * 91; s16[i] = i * 3333; L[i] = i * 1234567891234l; }
}
static void show(const char *n, long r) { mix(A, sizeof A); mix(B, sizeof B); mix(C, sizeof C); mix(D, sizeof D); mix(E, sizeof E); mix(c8, sizeof c8); mix(u8, sizeof u8); mix(s16, sizeof s16); mix(L, sizeof L); printf("%s %ld %016lx\n", n, r, H); fill(); }

// ---- index temporaries ----
NI int v_ix_local(int *a, int *b, int n, int j, int w) { int i; for (i = 0; i < n; i++) { int k = i + j * w; a[k] = b[k + 1] + b[k]; } return i; }
NI long v_ix_lives(int *a, int *b, int n, int j, int w) { int i, k = -77; for (i = 2; i < n; i++) { k = i + j * w; a[k] = b[k] * 3; } return k * 1000l + i; }
NI long v_ix_two(double *a, double *b, int n, int j, int w) { int i, k = 5, m = 6; for (i = j; i <= n; i++) { k = (i + j) + w; m = k + 2 * w - 1; a[k] = b[m] * 0.5 - a[k]; } return k * 1000l + m; }
NI long v_ix_long(double *a, double *b, int n, long j, int w) { long k = 9; for (int i = 0; i < n; i++) { k = i + j - w; a[k + 1] = b[k + 2] + b[k + w]; } return k; }
NI int v_ix_sum(int *a, int n, int j) { int s = 0; for (int i = 0; i < n; i++) { const int k = j + i; s += a[k] ^ 3; } return s; }
NI int v_ix_step(signed char *a, unsigned char *b, int n, int j) { int k = 0; for (int i = 0; i < n; i++) { k = i - j; a[k] = b[k + j + 1] + 100; } return k; }
NI long v_ix_nest(double *a, double *b, int n, int m, int w) { int i, j, k = 0; for (j = 1; j < m; j++) for (i = 1; i < n; i++) { k = i + j * w; a[k] = b[k - 1] + b[k + 1] + b[k - w] + b[k + w]; } return k; }
NI long v_ix_value(int *a, int *b, int n, int j) { int k = 1; for (int i = 0; i < n; i++) { k = i + j; a[k] = b[k] + 7; } return k; }
// look-alikes
static int gk;
NI int n_ix_global(int *a, int n, int j) { for (int i = 0; i < n; i++) { gk = i + j; a[gk] = a[gk] + 5; } return gk; }
NI int n_ix_before(int *a, int *b, int n, int j) { int k = j; for (int i = 0; i < n; i++) { a[k] = b[i] + 1; k = i + j + 2; } return k; }
NI int n_ix_changed(int *a, int *b, int n, int j) { int k = 0; for (int i = 0; i < n; i++) { k = i + j; a[k] = b[k]; k++; a[k] = 3; } return k; }
NI int n_ix_other(int *a, int *b, int n, int j) { int k = 0; for (int i = 0; i < n; i++) { k = i + j; a[k] = b[i]; j = b[k] & 7; } return k + j; }
NI unsigned n_ix_unsigned(int *a, int *b, int n, unsigned j) { unsigned k = 0; for (int i = 0; i < n; i++) { k = i + j; a[k] = b[k] + 1; } return k; }
NI int n_ix_narrow(int *a, int *b, int n, int j) { unsigned char k = 0; for (int i = 0; i < n; i++) { k = i + j; a[k] = b[k] + 1; } return k; }
NI int n_ix_short(int *a, int *b, int n, int j) { short k = 0; for (int i = 0; i < n; i++) { k = i + j; a[k & 511] = b[i] + 1; } return k; }
NI int n_ix_cut(int *a, int *b, int n, long j) { int k = 0; for (int i = 0; i < n; i++) { k = i + j; a[k] = b[k] + 1; } return k; }
NI int n_ix_pointer(int *a, int *b, int n, int j) { int k = 0, *p = &k; for (int i = 0; i < n; i++) { k = i + j; *p = 4; a[k] = b[i]; } return k; }
NI int n_ix_square(int *a, int *b, int n, int j) { int k = 0; for (int i = 0; i < n; i++) { k = i * i % 600 + j; a[k] = b[i]; } return k; }
NI int n_ix_cond(int *a, int *b, int n, int j) { int k = 3; for (int i = 0; i < n; i++) { if (b[i] > 0) k = i + j; a[k] = b[i]; } return k; }
NI int n_ix_shadow(int *a, int *b, int n, int j) { int s = 0; for (int i = 0; i < n; i++) { int k = i + j; { int j = 2; a[k] = b[i] + j; } s += k; } return s; }

// ---- counting down ----
NI int v_dn_add(int *a, int *b, int n) { int i; for (i = n - 1; i >= 0; i--) a[i] += b[i]; return i; }
NI long v_dn_low(double *a, double *b, int n, int lo) { int i; for (i = n; i > lo; --i) a[i] = b[i] * 2 - a[i]; return i; }
NI int v_dn_sum(int *a, int n, int lo) { int s = 0; for (int i = n; i >= lo; i -= 1) s += a[i] * 3; return s; }
NI int v_dn_max(int *a, int n) { int m = INT_MIN; for (int i = n - 1; i >= 0; i--) if (a[i] > m) m = a[i]; return m; }
NI long v_dn_byte(unsigned char *a, unsigned char *b, long n) { long i; for (i = n - 1; i >= 0; i--) a[i] = b[i] + 200; return i; }
NI int v_dn_temp(int *a, int *b, int n) { for (int i = n - 1; i >= 0; i--) { int t = a[i] + b[i]; a[i] = t * t; } return 0; }
NI long v_dn_two(int *a, int *b, int n) { long x = 0; int i; for (i = n - 1; i >= 0; i--) { a[i] = b[i] - 1; x += a[i]; } return x + i; }
NI int v_dn_move(int *a, int *b, int n) { for (int i = n - 1; i >= 0; i--) a[i] = b[i]; return a[0]; }          // (memmove of a row up: the order matters when they overlap)
// look-alikes
NI double n_dn_fsum(double *a, int n) { double s = 0; for (int i = n - 1; i >= 0; i--) s += a[i] * 1.1; return s; }
NI int n_dn_shift(int *a, int n) { int i; for (i = n - 1; i > 0; i--) a[i] = a[i - 1]; return i; }
NI int n_dn_carry(int *a, int n) { int i; for (i = n - 2; i >= 0; i--) a[i] += a[i + 1]; return i; }
NI int n_dn_last(int *a, int n) { int t = 0; for (int i = n - 1; i >= 0; i--) t = a[i]; return t; }
NI int n_dn_bound(int *a, int n, int lo) { int i; for (i = n; i > lo; i--) { a[i] = 1; lo = a[i - 1] & 3; } return i; }
NI int n_dn_find(int *a, int n) { int i; for (i = n - 1; i >= 0; i--) if (a[i] == 4) break; return i; }
NI int n_dn_unsigned(int *a, unsigned n) { unsigned i; for (i = n; i > 0; i--) a[i] = i; return i; }
NI int n_dn_mem(int *a, int *s, int n) { int i; for (i = n - 1; i >= 0; i--) *s += a[i]; return i; }

int main(void) {
    static const int ns[] = {-3, 0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 18, 23, 24, 31, 32, 33, 39, 40, 47, 63, 64, 65, 71, 100, 127, 128, 129, 200};
    fill();
    for (unsigned q = 0; q < sizeof ns / sizeof *ns; q++) {
        const int n = ns[q];
        for (int sh = 0; sh < 9; sh++) {                       // sh: how far apart two ranges of one array are
#define T(f, ...) show(#f, (long)f(__VA_ARGS__))
            T(v_ix_local, A, B + sh, n, 3, 20); T(v_ix_local, A, A + sh, n, 2, 11); T(v_ix_local, A + sh, A, n, 2, 11); T(v_ix_local, A + 90, B + 90, n, -2, 40);
            T(v_ix_lives, A, B, n, sh, 13); T(v_ix_lives, A + sh, A, n, 1, 5); T(v_ix_two, D, E, n, sh, 7); T(v_ix_two, D + sh, D, n, 0, 3);
            T(v_ix_long, D + 10, E + 10, n, sh, 4); T(v_ix_long, D + 10, D + 10 + sh, n, 3, 2); T(v_ix_sum, C, n, sh); T(v_ix_step, c8 + 10, u8, n, sh); T(v_ix_step, (signed char *)u8 + sh + 9, u8, n, 3);
            T(v_ix_nest, D, E, n > 30 ? 30 : n, 9, 40); T(v_ix_nest, D + sh, D, n > 30 ? 30 : n, 5, 40); T(v_ix_value, A, B, n, sh); T(v_ix_value, A, A + sh, n, 2);
            T(n_ix_global, A, n, sh); T(n_ix_global, &gk, n > 1 ? 1 : n, 0); T(n_ix_before, A, B, n, sh); T(n_ix_changed, A, B, n, sh); T(n_ix_other, A, B, n, sh); T(n_ix_unsigned, A, B, n, sh);
            T(n_ix_unsigned, A + 4, B + 4, n > 3 ? 3 : n, 0u); T(n_ix_narrow, A, B, n * 3, sh); T(n_ix_short, A, B, n, sh + 32700); T(n_ix_cut, A, B, n, sh + (5l << 32)); T(n_ix_pointer, A, B, n, sh);
            T(n_ix_square, A, B, n, sh); T(n_ix_cond, A, B, n, sh); T(n_ix_shadow, A, B, n, sh);
            T(v_dn_add, A, B, n); T(v_dn_add, A, A + sh, n); T(v_dn_add, A + sh, A, n); T(v_dn_add, A + n + 9, A, n); T(v_dn_low, D, E, n, sh); T(v_dn_low, D + sh, D, n, 1); T(v_dn_low, D + 20, E + 20, n, -5 - sh);
            T(v_dn_sum, C, n, sh); T(v_dn_sum, C + 20, n, -sh); T(v_dn_max, B + sh, n); T(v_dn_byte, u8 + sh, (unsigned char *)c8, n); T(v_dn_byte, u8 + sh, u8, n); T(v_dn_byte, u8, u8 + sh, n); T(v_dn_temp, A, B, n); T(v_dn_temp, A + sh, A, n);
            T(v_dn_two, A, B, n); T(v_dn_two, A, A + sh, n); T(v_dn_move, A + sh, A, n); T(v_dn_move, A, A + sh, n);
            T(n_dn_fsum, D + sh, n); T(n_dn_shift, A + sh, n); T(n_dn_carry, A + sh, n); T(n_dn_last, A + sh, n); T(n_dn_bound, A, n, sh); T(n_dn_find, A, n); T(n_dn_unsigned, A, n < 0 ? 0 : n); T(n_dn_mem, A, A + sh, n); T(n_dn_mem, A, B, n);
        }
    }
    // the ends of the counter's range
    T(v_dn_sum, C + 40 - (long)INT_MIN, INT_MIN + 50, INT_MIN + 1); T(v_dn_sum, C - (long)INT_MAX + 99, INT_MAX, INT_MAX - 90); T(v_dn_sum, C, -5, INT_MAX); T(v_dn_sum, C, INT_MIN + 3, INT_MAX); T(v_ix_sum, C + 300 - (long)INT_MAX, 100, INT_MAX - 120);
    return 0;
}
