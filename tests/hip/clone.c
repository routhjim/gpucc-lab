/* One copy of a static function per set of constant arguments (src/clone_rewrite.hpp): results, and functions that must be left alone */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
typedef uint8_t u8;
struct S { int w, n; };
static inline void sub(int16_t *d, int w, const u8 *a, int sa, const u8 *b, int sb) { for (int y = 0; y < w; y++) { for (int x = 0; x < w; x++) d[x + y * w] = a[x] - b[x]; a += sa; b += sb; } }
static int proto(const int *a, int n, int k);
static int early(const int *a) { return proto(a, 4, 3); }                          /* in front of the definition */
static int proto(const int *a, int n, int k) { int s = 0; for (int i = 0; i < n; i++) s += a[i] * k; return s; }
static unsigned all(unsigned n, int k) { unsigned s = 0; for (unsigned i = 0; i < n; i++) s = s * 31 + i - k; return s + (n - 9 > 5) + sizeof(n); }   /* unsigned, and no parameter is left */
static long neg(const long *a, int n, int o) { long s = 0; for (int i = 0; i < n; i++) s += a[i + 8 + o] - o; return s - -o; }
static int inner(const int *a, int n) { int s = 1; for (int i = 0; i < n; i++) s = s * 3 + a[i]; return s; }
static int outer(const int *a, int n, int r) { int s = 0; for (int j = 0; j < r; j++) s += inner(a + j, n); return s; }   /* the number is passed on */
/* parameters that change, or names that mean something else */
static int changes(const int *a, int n) { int s = 0; for (int i = 0; i < n; i++) { s += a[i]; if (a[i] & 1) n--; } return s * n; }
static int addr(const int *a, int n) { int s = 0, *p = &n; for (int i = 0; i < n; i++) { s += a[i]; if (i == 2) *p = 5; } return s; }
static int addr2(const int *a, int n) { int s = 0, *p = &(n); *p += 1; for (int i = 0; i < n; i++) s += a[i]; return s; }
static int shadow(const int *a, int n) { int s = 0; for (int i = 0; i < n; i++) s += a[i]; { int n = 7; s += n; } { struct S q = {1, 2}; s += q.n * n; } return s; }
static int member(const struct S *q, const int *a, int n) { int s = q->n; for (int i = 0; i < n; i++) s += a[i] * q->w + (*q).n; return s & n; }
static int counter(const int *a, int n) { static int calls; calls++; int s = 0; for (int i = 0; i < n; i++) s += a[i]; return s + calls * 1000; }
static int label(const int *a, int n) { int s = 0, t = 0; n: for (int i = 0; i < n; i++) s += a[i]; if (++t < 3) goto n; return s; }
static int rec(const int *a, int n) { int s = 0; for (int i = 0; i < n; i++) s += a[i]; return n > 3 ? s + rec(a + 1, n - 1) : s; }
static const char *name(const int *a, int n) { int s = 0; for (int i = 0; i < n; i++) s += a[i]; return s ? __func__ : ""; }
static int viaptr(const int *a, int n) { int s = 5; for (int i = 0; i < n; i++) s ^= a[i] << i; return s; }
static int wide(const int *a, long n) { int s = 0; for (int i = 0; i < n; i++) s += a[i] + sizeof n; return s; }        /* a long stays a long */
static int hides(const int *a, int (*inner)(const int *, int)) { return inner(a, 6); }
static int other(const int *a, int n) { return a[0] - n; }
// the constant parameter in the length of another one: a[n], a[static n + 1], names of a function pointer's own parameters
static int vla1(int n, int a[n]) { int r = 0; for (int i = 0; i < n; i++) r += a[i] * i; return r; }
static int vla3(int n, const int a[static n + 1], int (*cb)(int n, int a[n])) { int r = 0; for (int i = 0; i < n; i++) r += a[i + 1]; return r + cb(2, (int *)a); }
static int vlacb(int n, int a[n]) { return a[n - 1] + n; }
int main(void) {
    static u8 P[2000], Q[2000]; static int A[64]; static long L[64]; int16_t D[64]; unsigned long h = 7;
    for (int i = 0; i < 2000; i++) { P[i] = i * 37; Q[i] = i * 91 + 3; } for (int i = 0; i < 64; i++) { A[i] = i * i - 70; L[i] = i * 1000003L; }
#define H(x) do { h = h * 1000003 + (unsigned long)(x); printf("%d %016lx\n", __LINE__, h); } while (0)
    memset(D, 0, sizeof D); sub(D, 8, P, 16, Q, 32); for (int i = 0; i < 64; i++) h = h * 31 + D[i]; H(1);
    sub(D, 4, P, 16, Q, 32); for (int i = 0; i < 64; i++) h = h * 31 + D[i]; H(2); { int v = P[2] & 7; sub(D, v, P, 16, Q + 100, -v); } for (int i = 0; i < 64; i++) h = h * 31 + D[i]; H(3);
    sub(D, 2, P + P[1], (16), Q + proto(A, 3, 0), 32); H(D[3]);
    H(early(A)); H(proto(A, 5, -2)); H(proto(A, 9, proto(A, 4, 1))); H(all(8, 3)); H(all(20, 3)); H(all(A[9] & 15, 1)); H(neg(L, 6, -3)); H(neg(L, 6, 2)); H(outer(A, 5, 3)); H(outer(A, 5, 4));
    H(changes(A, 9)); H(addr(A, 9)); H(addr2(A, 9)); H(shadow(A, 9)); { struct S q = {3, 4}; H(member(&q, A, 9)); } H(counter(A, 9)); H(counter(A, 4)); H(label(A, 9)); H(rec(A, 9)); H(strlen(name(A, 9)));
    int (*volatile f)(const int *, int) = viaptr; H(f(A, 7)); H(viaptr(A, 7)); H(wide(A, 9)); H(hides(A, other)); H(inner(A, 1)); H(inner(A, 0));
    { int w[12]; for (int i = 0; i < 12; i++) w[i] = i * 7 % 5 + 1; H(vla1(9, w)); H(vla3(6, w, vlacb)); H(vla1(w[3], w)); }
    return 0; }
