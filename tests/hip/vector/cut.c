// src/gpu_range_cut.hpp: loops cut where the answer to a question about the counter changes, and look-alikes that must stay whole or refuse at run time.
// Every line of output must equal gcc's. Names beginning with y are cut, with n not (run.sh looks at the report).
#include <limits.h>
#include <stdio.h>
#include <string.h>
#define NI __attribute__((noinline))
static int A[200], B[200], gn; static float F[200], G[200];
static void init(void) { for (int i = 0; i < 200; i++) { A[i] = (i * 37) % 101 - 40; B[i] = i; F[i] = A[i] * 0.37f; G[i] = 0; } }
static unsigned hash(void) { unsigned h = 7; for (int i = 0; i < 200; i++) { int g; memcpy(&g, &G[i], 4); h = h * 31 + A[i] * 5u + B[i] + g; } return h; }
#define CL(x, l, h) ((x) < (l) ? (l) : (x) > (h) ? (h) : (x))

NI int y_clamp(int *b, int n, int r) { for (int i = 0; i < n; i++) { int s = 0; for (int k = -r; k <= r; k++) { int j = i + k; if (j < 0) j = 0; if (j >= n) j = n - 1; s += A[j]; } b[i] = s; } return 0; }
NI int y_fclamp(float *b, int n, int r) { for (int i = 0; i < n; i++) { float s = 0; for (int k = -r; k <= r; k++) s += F[CL(i + k, 0, n - 1)] * F[k + r]; b[i] = s; } return 0; }
NI int y_border(int *b, int n) { for (int i = 0; i < n; i++) { if (i == 0 || i == n - 1) b[i] = 1; else b[i] = A[i - 1] + A[i + 1]; } return 0; }
NI int y_short(int *b, short n, short r) { short i, k = 0; int t = 0; for (i = 0; i < n; i++) { for (k = -r; k <= r; k++) { if (i + k < 0) t += A[0]; else if (i + k >= n) t += A[n - 1]; else t += A[i + k]; } b[i] = t; } return i * 100 + k; }
NI int y_trick(int *b, int n) { int s = 0; for (int i = 0; i < n; i++) if ((unsigned)(i - 1) < (unsigned)(n - 2)) b[i] = A[i - 1]; else s++; return s; }
NI int y_size(int *b, size_t n) { int s = 0; for (size_t i = 0; i < n; i++) { if (i >= 2 && i + 2 < n) b[i] = A[i - 2] + A[i + 2]; else s += A[i]; } return s; }
NI int y_triples(int *b, int n) { int o = 0; for (int i = 0; i < n; i += 3) { int v = A[i]; if (i + 1 < n) v += A[i + 1] * 3; if (i + 2 < n) v += A[i + 2] * 9; b[o++] = v; } return o; }
NI int y_group(int *b, int n) { int o = 0; while (n > 0) { if (n >= 1) b[o++] = A[n]; if (n >= 2) b[o++] = 2; if (n >= 3) b[o++] = 3; n -= 3; } return o + n; }
NI int y_taken(int *b, int n) { int o = 0; for (;;) { if ((n -= 2) < 0) break; b[o++] ^= n; if ((n -= 1) < 0) break; b[o++] += 5; } return o * 1000 + n; }
NI int y_break(int *b, int n, int m) { int i; for (i = 0; i < n; i++) { if (i > 0) b[i] = A[i - 1]; if (A[i] == m) break; if (i < n - 1) b[i] += A[i + 1]; } return i; }
NI int y_second(int *b, int n) { int w = 5, i; for (i = 0; i < n; i++, w++) { if (w < 8) b[i] = 0; else b[i] = A[w - 8]; } return w + i; }
NI int y_incl(int *b, int n) { int i; unsigned s = 0; for (i = 0; i <= n; i++) { if (i == 0) s += 3; else s += A[i - 1] * i; b[i] = s; } return i; }
NI int y_far(int lo, int n) { unsigned s = 0; int i; for (i = lo; i < n; i++) { if (i > INT_MAX - 20) s += 3; if (i < lo + 2) s += 100; } return s + i; }      // the bounds of int
NI unsigned y_ufar(unsigned lo, unsigned n) { unsigned s = 0, i; for (i = lo; i < n; i++) { if (i + 3 < n) s += i; else s ^= 77; } return s + i; }      // i + 3 wraps near 2^32

NI int n_bound(int *b, int n) { int s = 0; for (int i = 0; i < n; i++) { if (i < n - 1) s += A[i]; if (i == 20) n -= 4; b[i] = s; } return s; }      // n changes
NI int n_taken(int *b, int n) { int *p = b[3] == 3 ? &n : b, s = 0; for (int i = 0; i < n; i++) { if (i < n - 1) s += A[i]; if (i == 9) *p = 15; } return s; }   // through a pointer
NI int n_global(int *b) { int s = 0; for (int i = 0; i < gn; i++) { if (i < gn - 1) s += A[i]; if (i == 9) *b = 15; } return s; }
NI int n_counter(int *b, int n) { int s = 0; for (int i = 0; i < n; i++) { if (i > 0 && i < n - 1) s += A[i]; else s--; if (A[i] > 30) i++; b[i] = s; } return s; }   // not a fixed step
NI int n_static(int *b, int n) { int r = 0; for (int i = 0; i < n; i++) { static int c; if (i > 0) c += A[i]; else c++; b[i] = c; r = c; } return r; }
NI int n_label(int *b, int n) { int s = 0; for (int i = 0; i < n; i++) { if (i == 0) goto on; s += A[i]; on: b[i] = s; } return s; }
NI int n_volatile(int *b, volatile int n) { int s = 0; for (int i = 0; i < n; i++) { if (i < n - 1) s += A[i]; b[i] = s; } return s; }
NI int y_shadow(int *b, int n) { int s = 0; for (int i = 0; i < n; i++) { int j = i - 1; if (j < 0) j = 0; { int i = 2; s += A[j] * i; } b[i] = s; } return s; }      // `i` means something else where j is used
NI int y_swtch(int *b, int n) { int s = 0; for (int i = 0; i < n; i++) { switch (A[i] & 3) { case 0: if (i == 0) break; s++; break; case 1: if (i < 2) continue; s += 2; default: s += i; } b[i] = s; } return s; }
NI int y_alias(int *p, int *q, int n) { for (int i = 0; i < n; i++) { int l = i > 0 ? p[i - 1] : p[0]; q[i] = l + (i < n - 1 ? p[i + 1] : 9); } return 0; }      // p and q overlap

int main(void) {
    static const int N[] = {0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 16, 17, 23, 31, 33, 64, 100, 150};
#define T(e) do { init(); int r_ = (int)(e); printf(#e " %d %u\n", r_, hash()); } while (0)
    for (int q = 0; q < 19; q++) { const int n = N[q];
        for (int r = 0; r < 4; r++) { T(y_clamp(B, n, r)); T(y_clamp(A, n, r)); T(y_fclamp(G, n, r)); T(y_fclamp(F, n, r)); T(y_short(B, n, r)); }
        T(y_border(B, n)); T(y_border(A, n)); T(y_trick(B, n)); T(y_size(B, n)); T(y_triples(B, n)); T(y_triples(A, n)); T(y_group(B, n)); T(y_group(B, -n)); T(y_taken(B, n)); T(y_break(B, n, 34)); T(y_break(B, n, -40)); T(y_break(B, n, 999));
        T(y_second(B, n)); T(y_incl(B, n)); T(y_incl(B, n - 3)); T(n_bound(B, n)); T(n_taken(B, n)); gn = n; T(n_global(B)); gn = n; T(n_global(&gn)); T(n_counter(B, n)); T(n_static(B, n)); T(n_label(B, n)); T(n_volatile(B, n)); T(y_shadow(B, n)); T(y_swtch(B, n));
        T(y_alias(A, A + 1, n)); T(y_alias(A + 1, A, n)); T(y_alias(A, B, n)); T(y_alias(A + 3, A, n)); T(y_far(INT_MAX - 5 - n, INT_MAX - 2)); T(y_far(INT_MIN, INT_MIN + n)); T(y_ufar(UINT_MAX - n, UINT_MAX)); T(y_ufar(0, n)); }
    return 0;
}
