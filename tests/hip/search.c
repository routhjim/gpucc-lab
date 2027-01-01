/* Loops that look for an element, 32 bytes at a time (src/gpu_ir_search.cuh): every element type, compare and way of writing the loop, every start against the line,
   the element at every place or nowhere, and no memory behind the element that ends the search, or behind the bound. */
#define _GNU_SOURCE
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#define NI __attribute__((noinline))
typedef unsigned char u8; typedef signed char s8; typedef unsigned short u16; typedef unsigned u32; typedef long long s64;
/* the plain answer: volatile keeps its loop as it is */
#define REF(T, OP) for (r = i; r < n; r++) { volatile T x = v[r]; if (x OP k) break; }
#define FORMS(N, T, OP, NOT) \
  NI static long N##_a(const T *v, int i, int n, T k) { int x = -1, j; for (j = i; j < n; j++) { if (v[j] OP k) { x = j; break; } } return x == -1 ? n : x; } \
  NI static long N##_b(const T *v, int i, int n, T k) { while (i < n && NOT(v[i] OP k)) i++; return i; } \
  NI static long N##_c(const T *v, int i, int n, T k) { while (i < n) { if (v[i] OP k) break; else i++; } return i; } \
  NI static long N##_d(const T *v, int i, int n, T k) { const T *p = v + i, *e = v + n; for (; p != e; p++) if (k == k && *p OP k) return p - v; return n; } \
  NI static long N##_e(const T *v, int i, int n, T k) { unsigned long j = (unsigned long)i, m = (unsigned long)n; for (; j < m; ++j) if (v[j] OP k) return (long)j; return (long)m; } \
  NI static long N##_f(const T *v, int i, int n, T k) { int j = i; if (i >= n) return i; do { if (v[j] OP k) goto out; j++; } while (j < n); out: return j; }
#define NEG(x) !(x)
#define T6(N, T) FORMS(N##eq, T, ==, NEG) FORMS(N##ne, T, !=, NEG) FORMS(N##lt, T, <, NEG) FORMS(N##le, T, <=, NEG) FORMS(N##gt, T, >, NEG) FORMS(N##ge, T, >=, NEG)
T6(d, double) T6(f, float) T6(i, int) T6(l, s64) T6(c, u8) T6(b, s8) T6(w, u16) T6(h, short) T6(u, u32)
NI static long zero8(const u8 *s, int n) { int i; for (i = 0; i < n; i++) if (!s[i]) break; return i; }
NI static long nonz32(const int *s, int n) { int i = 0; while (i < n && s[i] == 0) i++; return i; }
NI static long isx(const char *s, int n) { int i; for (i = 0; i < n; i++) if (s[i] == 'x') return i; return -1; }
NI static long neg1(const s8 *s, long n) { long i; for (i = 0; i < n; i++) if (s[i] == -1) return i; return -1; }
NI static long off(const u8 *s, int n) { int i; for (i = 0; i < n; i++) if (s[i] == 300) return i; return -1; }
NI static long desc(const double *v, int n, double k) { int i; for (i = 1; i < n; i++) if (v[i] < v[i - 1]) break; return i; }
struct fld { int a, k; }; NI static long field(const struct fld *v, int n, int k) { int i; for (i = 0; i < n; i++) if (v[i].k == k) return i; return -1; }
NI static long two(const int *v, int n, int k, int *c) { int i, j = 0; for (i = 0; i < n; i++, j += 2) if (v[i] == k) break; *c = j; return i; }
NI static long vola(const volatile int *v, int n, int k) { int i; for (i = 0; i < n; i++) if (v[i] == k) break; return i; }
NI static long three(const int *v, int n, int k, int m) { int i; for (i = 0; i < n; i++) { if (i >= m) break; if (v[i] == k) break; } return i; }
NI static long both(const int *v, int n, int lo, int hi) { int i; for (i = 0; i < n; i++) { if (v[i] < lo) break; if (v[i] > hi) return i + 1000; } return i; }
struct node { const int *keys; int pad, n; };
NI static long member(const struct node *d, int k, int *left) { int i = 0; while (i < d->n && d->keys[i] != k) i++; *left = d->n - i; return i; }
NI static long member2(const struct node *d, int k, int *left) { int i, m = 77; for (i = 0; i < d->n; i++) { if (d->keys[i] == k) break; m = d->n; } *left = m; return i; }
NI static long elfirst(const int *v, int n, int k) { int i = 0; while (v[i] != k && i < n - 1) i++; return i; }
NI static long swapped(const double *a, long n, double v, long x) { for (; x < n; x++) if (v < a[x]) return x * 2; return -x; }
NI static int counts(const int *a, int n) { int c = 0; for (int x = 0; x < n; x++) { if (a[x] == 5) { c += x; break; } else c++; } return c; }          /* look-alikes */
NI static int third(const int *a, int n) { int c = 0; for (int x = 0; x < n; x++) if (a[x] == 5) { if (c++ > 1) break; } return c; }
NI static int dow(const int *v, int i, int n, int k) { do { if (v[i] == k) return i; i++; } while (i < n); return -i; }
static unsigned long bad, seen;
static void chk(long a, long r, const char *w, int i, int n, int at) { seen++; if (a != r && bad++ < 9) printf("%s from %d to %d, at %d: %ld, not %ld\n", w, i, n, at, a, r); }
#define RUN1(N, T, OP) { long r; REF(T, OP) chk(N##_a(v, i, n, k), r, #N "a", i, n, at); chk(N##_b(v, i, n, k), r, #N "b", i, n, at); chk(N##_c(v, i, n, k), r, #N "c", i, n, at); \
  if (k == k) chk(N##_d(v, i, n, k), r, #N "d", i, n, at); chk(N##_e(v, i, n, k), r, #N "e", i, n, at); chk(N##_f(v, i, n, k), r, #N "f", i, n, at); }
#define RUN(N, T, lo, mid, hi) for (int ln = 0; ln < 5; ln++) for (int i = 0; i < 70; i += ln & 1 ? 7 : 3) for (int at = i; at <= LEN; at += at < i + 9 || at > LEN - 5 ? 1 : 13) { \
  T *v = (T *)end - LEN; const int n = ln == 0 ? LEN : ln == 1 ? LEN - 3 : ln == 2 ? i + 40 : ln == 3 ? i + 5 : 1 << 30; if (n > LEN && (at == LEN || !((T)(lo) < (T)(mid)))) continue; \
  for (int z = 0; z < 3; z++) { T k = z == 1 ? (T)(mid) : z == 0 ? (T)(lo) : (T)(hi); for (int q = 0; q < LEN; q++) v[q] = (T)(mid); \
    if (at < LEN) { v[at] = (T)(lo); if (n > LEN) { if (z != 1) continue; for (int q = at; q < LEN; q++) v[q] = (T)(lo); } } \
    if (n > LEN) { /* ends at `at` and has no memory behind it */ T *v2 = (T *)end - (at + 1); memmove(v2, v, (size_t)(at + 1) * sizeof(T)); v = v2; RUN1(N##lt, T, <) RUN1(N##le, T, <=) RUN1(N##ne, T, !=) v = (T *)end - LEN; continue; } \
    RUN1(N##eq, T, ==) RUN1(N##ne, T, !=) RUN1(N##lt, T, <) RUN1(N##le, T, <=) RUN1(N##gt, T, >) RUN1(N##ge, T, >=) } }
#define LEN 701
int main(void) {
  char *m = mmap(0, 12288, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); mprotect(m + 8192, 4096, PROT_NONE); char *end = m + 8192; volatile double nul = 0; const double nan = nul / nul;
  RUN(d, double, -1.5, 2.5, 7) RUN(f, float, -1.5f, 2.5f, 7) RUN(i, int, -2000000000, 5, 2000000000) RUN(l, s64, -5000000000000LL, 5, 5000000000000LL) RUN(c, u8, 3, 100, 200) RUN(b, s8, -100, 0, 100)
  RUN(w, u16, 3, 40000, 60000) RUN(h, short, -30000, 0, 30000) RUN(u, u32, 3, 2000000000, 4000000000u)
  RUN(d, double, nan, 2.5, -0.0) RUN(d, double, 0.0, -0.0, nan) RUN(f, float, nan, 2.5, -0.0)
  u8 *s = (u8 *)end - 200; for (int at = 0; at < 200; at++) { memset(s, 7, 200); s[at] = 0;
    chk(zero8(s, 200), at, "zero8", 0, 200, at); s[at] = 'x'; chk(isx((char *)s, 200), at, "isx", 0, 200, at); s[at] = 255; chk(neg1((s8 *)s, 200), at, "neg1", 0, 200, at); s[at] = 300 & 255; chk(off(s, 200), -1, "off", 0, 200, at);
    int *w = (int *)end - 200, c; struct fld *t = (struct fld *)end - 200;
    for (int q = 0; q < 200; q++) t[q].a = at, t[q].k = q; chk(field(t, 200, at), at, "field", 0, 200, at); memset(w, 0, 800); w[at] = at - 300; chk(nonz32(w, 200), at, "nonz32", 0, 200, at); chk(two(w, 200, at - 300, &c), at, "two", 0, 200, at); chk(c, 2 * at, "two", 1, 200, at);
    { struct node d = {w, 0, 200}; int lf; chk(member(&d, at - 300, &lf), at, "member", 0, 200, at); chk(lf, 200 - at, "member", 1, 200, at); chk(member2(&d, at - 300, &lf), at, "member2", 0, 200, at); chk(lf, at ? 200 : 77, "member2", 1, 200, at); chk(elfirst(w, 200, at - 300), at, "elfirst", 0, 200, at); chk(elfirst(w, 200, 5), 199, "elfirst", 1, 200, at); }
    chk(three(w, 200, at - 300, 50), at < 50 ? at : 50, "three", 0, 200, at); chk(three(w, 200, at - 300, 150), at < 150 ? at : 150, "three", 1, 200, at); chk(both(w, 200, -5, 5), at, "both", 0, 200, at); w[at] = 9; chk(both(w, 200, -5, 5), at + 1000, "both", 1, 200, at); w[at] = at - 300;
    chk(vola(w, 200, at - 300), at, "vola", 0, 200, at); chk(dow(w, at, at - 50, 1), -at - 1, "dow", at, at - 50, at); double *dd = (double *)end - 200; for (int q = 0; q < 200; q++) dd[q] = q < at ? q : q - 500; chk(swapped(dd, 200, 1e9, at), -200, "swapped", at, 200, at); dd[at] = nan; if (at < 199) dd[199] = 2e9; chk(swapped(dd, 200, 1e9, at / 2), at < 199 ? 398 : -200, "swapped", at / 2, 200, at); for (int q = 0; q < 200; q++) dd[q] = q < at ? q : q - 500;
    chk(desc(dd, 200, 0), at ? at : 200, "desc", 0, 200, at);
    memset(w, 0, 800); w[at] = 5; chk(counts(w, 200), 2 * at, "counts", 0, 200, at); w[at / 2] = w[199] = 5; chk(third(w, 200), 1 + (at / 2 != at) + (at != 199), "third", 0, 200, at); }
  printf("%lu searches, %lu wrong\n", seen, bad); return bad != 0;
}
