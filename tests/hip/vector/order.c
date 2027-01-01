/* Loop order at run time (docs/vectorize.md): flat matrices, rows through pointers, members, sums; and look-alikes that must not change a result. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stddef.h>
#define NI __attribute__((noinline))
static unsigned long H; static void h(const void* p, size_t n) { const unsigned char* c = p; while (n--) H = (H ^ *c++) * 1099511628211ul; }
static void show(const char* s) { printf("%s %016lx\n", s, H); H = 14695981039346656037ul; }
#define SZ 40000
static double A[SZ], B[SZ], X[SZ]; static float F[SZ], G[SZ]; static int I[SZ], J[SZ]; static unsigned char P[SZ], Q[SZ]; static short S[SZ]; static long L[SZ];
static void init(void) { for (int i = 0; i < SZ; i++) { A[i] = i * 0.37 - 900; B[i] = (i * 7 % 1001) * 0.11; X[i] = i % 97 - 3.3; F[i] = i * .3f; G[i] = i % 31 - 7.5f; I[i] = i * 2654435; J[i] = i * 77 % 1009 - 500; P[i] = i * 31; Q[i] = i * 7 + 3; S[i] = i * 13; L[i] = i * 123456789l; } }
#define ALL h(A, sizeof A), h(F, sizeof F), h(I, sizeof I), h(P, sizeof P), h(S, sizeof S), h(L, sizeof L)

/* ---- flat ---- */
NI int f1(double* a, const double* b, int n, int m, int w, double s) { int i, j = -5; i = -7; for (j = 0; j < m; j++) for (i = 0; i < n; i++) a[i * w + j] += b[i * w + j] * s; return i * 1000 + j; }
NI int f2(float* a, const float* b, int n, int m, int w, float s) { int i = 3, j; for (j = 1; j <= m; ++j) { for (i = 2; i <= n; ++i) { a[j + w * i] = b[w * i + j] * s + a[w * i + j]; } } return i * 1000 + j; }
NI void f3(size_t n, size_t m, size_t w, unsigned char* p, const unsigned char* q) { for (size_t x = 0; x < m; x++) for (size_t y = 0; y < n; y++) p[y * w + x] = 255 - q[y * w + x]; }
NI void f4(unsigned n, unsigned m, unsigned w, unsigned char* p, const unsigned char* q) { for (unsigned x = 0; x < m; x++) for (unsigned y = 0; y < n; y++) p[y * w + x] = p[y * w + x] ^ q[y * w + x]; }
NI void f5(int* a, int n, int m, int w) { for (int j = 0; j < m; j++) for (int i = 1; i < n; i++) a[i * w + j] += a[(i - 1) * w + j] * 3; }              /* down a column: each column keeps its order */
NI void f6(int* a, int n, int m, int w) { for (int j = 1; j < m; j++) for (int i = 1; i < n; i++) a[i * w + j] += a[(i - 1) * w + j - 1]; }              /* between columns */
NI void f7(double* a, int n, int k, int w) { for (int j = k + 1; j < n; j++) for (int i = k + 1; i < n; i++) a[i * w + j] -= a[i * w + k] * a[k * w + j]; }      /* LU */
NI void f8(double* a, int n, int k, int w) { for (int j = k; j < n; j++) for (int i = k + 1; i < n; i++) a[i * w + j] -= a[i * w + k] * a[k * w + j]; }          /* column k is changed by j == k */
NI int f9(int* a, int n, int m, int w) { int i = 4, j; for (j = 0; j < m; j++) for (i = n - 1; i >= 1; i--) a[i * w + j] = a[(i - 1) * w + j] + j * 2 - i; return i * 100 + j; }
NI void f10(double* c, const double* a, int n, int m, int w) { for (int j = 0; j < m; j++) { double s = 0; for (int i = 0; i < n; i++) s += a[i * w + j]; c[j] = s / n; } }
NI void f11(double* a, const double* b, int n, int m, int w) { for (int j = 0; j < m; j++) { a[j] = 1; for (int i = 1; i < n; i++) a[i * w + j] = b[i * w + j] * a[j]; } }
NI void f12(short* a, int n, int m, int w, int o) { for (int j = 0; j < m; j++) for (int i = 0; i < n; i++) a[i * w + j + o] = (a[i * w + j] * 5 + 3) >> 2; }
NI void f13(int* a, int n, int m, size_t w) { for (int j = 0; j < m; j++) for (int i = 0; i < n; i++) a[(size_t)i * w + j] += i; }
NI void f14(int* a, const int* b, unsigned n, unsigned m, unsigned w) { for (unsigned j = 0; j < m; j++) for (unsigned i = 0; i < n; i++) a[i * w + j] = b[i * w + j] * 3; }
NI void f15(int* a, const int* c, const int* b, int n, int m, int w) { for (int j = 0; j < m; j++) for (int i = 0; i < n; i++) a[i * w + j] = c[i] ? b[i * w + j] * c[i] : 7; }

NI void f16(int* a, unsigned n, unsigned j0, unsigned m, unsigned w) { for (unsigned j = j0; j < m; j++) for (unsigned i = 0; i < n; i++) a[i * w + j] = a[i * w + j] * 3 + 1; }
NI void f17(int* a, int n, int m, int w) { for (int j = 0; j < m; j++) for (int i = 1; i < n; i++) a[j] += a[i * w + j]; }          /* w < m: rows into each other */
NI int f18(int* a, int* c, int n, int m, int w) { int i = 2, j; for (j = 0; j < m; j++) { c[j] = i; for (i = 0; i < n; i++) a[i * w + j] += 5; c[j] += i * 3; } return i; }          /* the inner counter outside its loop */

/* ---- sums ---- */
NI long s1(const int* a, int n, int m, int w) { long s = 5; for (int j = 0; j < m; j++) for (int i = 0; i < n; i++) s += a[i * w + j]; return s; }
NI int s2(const unsigned char* a, int n, int m, int w) { int s = 5, x = 0; for (int j = 0; j < m; j++) for (int i = 0; i < n; i++) { s = s - a[i * w + j]; x ^= a[i * w + j] * 3; } return s ^ x; }
NI double s3(const double* a, int n, int m, int w) { double s = 0; for (int j = 0; j < m; j++) for (int i = 0; i < n; i++) s += a[i * w + j]; return s; }       /* the order counts */
NI int s4(const double* a, int n, int m, int w) { int s = 0; for (int j = 0; j < m; j++) for (int i = 0; i < n; i++) s += a[i * w + j]; return s; }             /* here too */
NI int s5(const int* a, int n, int m, int w) { int s = 1; for (int j = 0; j < m; j++) for (int i = 0; i < n; i++) s = s * 3 + a[i * w + j]; return s; }
NI int s6(int* a, int n, int m, int w) { int s = 1; for (int j = 0; j < m; j++) for (int i = 0; i < n; i++) { s += 2; a[i * w + j] = s; } return s; }
NI int s7(const int* a, int n, int m, int w) { int s = 1; for (int j = 0; j < m; j++) for (int i = 0; i < n; i++) { s += a[i * w + j]; s ^= 5; } return s; }
NI int s8(const int* a, int n, int m, int w) { int s = 1; for (int j = 0; j < m; j++) for (int i = 0; i < n; i++) s = s + a[i * w + j] & 0xffff; return s; }

/* ---- rows ---- */
NI int r1(double** a, double** b, int n, int m, double s) { int i, j; for (j = 0; j < m; j++) for (i = 0; i < n; i++) a[i][j] += b[i][j] * s; return i + j; }
NI void r2(int** a, int n, int m) { for (int j = 0; j < m; j++) for (int i = 1; i < n; i++) a[i][j] = a[i - 1][j] * 3 + a[i][j]; }
NI void r3(int** a, int n, int m) { for (int j = 1; j < m; j++) for (int i = 1; i < n; i++) a[i][j] += a[i - 1][j - 1]; }
NI void r4(long** a, int n, int m, long v) { for (int j = 0; j < m; j++) for (int i = 0; i < n; i++) a[i][j] = v; }
NI long r5(int** a, int n, int m) { long s = 0; for (int j = 0; j < m; j++) for (int i = 0; i < n; i++) s += a[i][j]; return s; }
NI void r6(double** a, int n, int k) { for (int j = k + 1; j < n; j++) for (int i = k + 1; i < n; i++) a[i][j] -= a[i][k] * a[k][j]; }
NI void r7(unsigned char** a, const unsigned char* b, int n, int m, int w) { for (int j = 0; j < m; j++) for (int i = 0; i < n; i++) a[i][j] = b[i * w + j] + 1; }
NI void r8(int** a, int* const* b, const int* ok, int n, int m) { for (int j = 0; j < m; j++) for (int i = 0; i < n; i++) a[i][j] = ok[i] ? b[i][j] : -1; }        /* b[i] only under a condition */
int* R[64]; static struct { int pad[8], n, m, tail[100]; } RR;
#define RN RR.n
#define RM RR.m
NI void r9(void) { for (int j = 0; j < RM; j++) for (int i = 0; i < RN; i++) R[i][j] = R[i][j] * 5 + 1; }
static int tab1[60][50], tab2[60][50], tab3[61][50]; static int (*const t1)[50] = tab1; int (*__restrict__ t2)[50] = tab2; static const int (*const __restrict__ t3)[50] = (const int (*)[50])tab3;
NI void t_a(void) { for (int i = 0; i < 50; i++) for (int j = 1; j < 60; j++) t1[j][i] = t1[j - 1][i] + t3[j][i]; }
NI void t_b(void) { for (int i = 1; i < 50; i++) for (int j = 1; j < 60; j++) t2[j][i] = t2[j][i - 1] + t2[j - 1][i]; }        /* both ways */
NI void t_c(int* a) { for (int i = 0; i < 50; i++) { a[i] += 3; for (int j = 1; j < 60; j++) t1[j][i] = t1[j - 1][i] + t3[j][i] * a[i]; } }
NI void t_d(void) { for (int i = 0; i < 60; i++) for (int j = 0; j < 50; j++) t1[i][j] = t3[i][j] * 3 + t2[i][j]; }

/* ---- members ---- */
typedef struct { int w, h; unsigned char* p; int gain; } Im; typedef struct { int n, m; double v[40][50]; double* row[40]; struct { int* q; int st; } in; } Mt;
NI void m1(Im* d, const Im* s) { for (int x = 0; x < s->w; x++) for (int y = 0; y < s->h; y++) d->p[y * d->w + x] = 255 - s->p[y * s->w + x]; }
NI void m2(Im d, const Im* s) { for (int x = 0; x < d.w; x++) for (int y = 0; y < d.h; y++) d.p[y * d.w + x] = s->p[y * s->w + x] * s->gain; }
NI int m3(Mt* t, double k) { int i, j; for (j = 0; j < t->m; j++) for (i = 0; i < t->n; i++) t->v[i][j] = t->v[i][j] * k + j; return i * 100 + j; }
NI void m4(Mt* t, double k) { for (int j = 0; j < t->m; j++) for (int i = 0; i < t->n; i++) t->row[i][j] *= k; }
NI void m5(Mt* t) { for (int j = 0; j < t->m; j++) for (int i = 0; i < t->n; i++) t->in.q[i * t->in.st + j] += t->in.st; }
NI long m6(const Im* s) { long u = 0; for (int x = 0; x < s->w; x++) for (int y = 0; y < s->h; y++) u += s->p[y * s->w + x]; return u; }
static int G1 = 3, GW = 60; NI void m7(int* a, int n, int m) { for (int j = 0; j < m; j++) for (int i = 0; i < n; i++) a[i * GW + j] += G1; }

/* ---- calls and exits ---- */
static int cnt; NI int tick(int x) { return x + cnt++; }
NI void c1(int* a, int n, int m, int w) { for (int j = 0; j < m; j++) for (int i = 0; i < n; i++) a[i * w + j] = tick(a[i * w + j]); }
NI void c2(int* a, int n, int m, int w) { for (int j = 0; j < m; j++) for (int i = 0; i < n; i++) { if (a[i * w + j] == 77) return; a[i * w + j] = j; } }
NI void c3(int* a, int n, int m, int w) { for (int j = 0; j < m; j++) for (int i = 0; i < n; i++) { if (a[i * w + j] & 1) break; a[i * w + j] = j; } }
NI void c4(int* a, int n, int m, int w) { for (int j = 0; j < m; j++) for (int i = 0; i < n + (j & 1); i++) a[i * w + j] += j; }
NI void c5(volatile int* a, int n, int m, int w) { for (int j = 0; j < m; j++) for (int i = 0; i < n; i++) a[i * w + j] += 3; }

int main(void) {
    static const int sh[][3] = {{40, 50, 50}, {40, 50, 60}, {9, 32, 32}, {9, 31, 31}, {5, 200, 200}, {30, 60, 20}, {30, 60, 1}, {30, 60, 0}, {20, 64, -70}, {0, 50, 50}, {40, 0, 50}, {-3, 50, 50}, {40, -2, 50}, {1, 99, 99}, {100, 33, 33}, {64, 100, 99}, {4, 2100, 2100}, {110, 200, 200}};
    H = 14695981039346656037ul;
    for (int t = 0; t < (int)(sizeof sh / sizeof *sh); t++) {
        const int n = sh[t][0], m = sh[t][1], w = sh[t][2], o = w < 0 ? 15000 : 0; int r = 0; long l = 0;
        init();
        r += f1(A + o, B + o, n, m, w, .5); ALL; r += f1(A + o, A + o, n, m, w, .5); r += f1(A + o, A + o + 1, n, m, w, .5); r += f1(A + o, A + o + w, n, m, w, .5); r += f1(A + o + w + 3, A + o, n, m, w, .25); show("f1"); ALL;
        init(); r += f2(F + o, G + o, n, m - 1, w, .5f); r += f2(F + o + 1, F + o, n, m - 1, w, .5f); ALL; show("f2");
        if (n >= 0 && m >= 0 && w >= 0) { f3(n, m, w, P, Q); f3(n, m, w, P + 1, P); f3(n, m, w, P + w, P); f4(n, m, w, P, Q); f4(n, m, w, P + 40, P); f14(I, J, n, m, w); f14(I + 1, I, n, m, w); ALL; }
        else if (w < 0) { f3(n, m, (size_t)(long)w, P + o, Q + o); f14(I + o, J + o, n > 0, m, w); ALL; }
        show("unsigned");
        init(); f5(I + o, n, m, w); f6(I + o, n, m, w); ALL; show("f5 f6");
        if (w > 0) { f7(A, n < m ? n : m, 3, w); ALL; f8(A, n < m ? n : m, 3, w); ALL; show("lu"); }
        r += f9(I + o, n, m, w); f10(A, B + o, n, m, w); f10(B + o + 2, B + o, n, m, w); h(B, sizeof B); ALL; show("f9 f10");
        init(); f11(A + o, B + o, n, m, w); f11(A + o, A + o, n, m, w); f12(S + o, n, m, w, 0); f12(S + o, n, m, w, 1); f12(S + o, n, m, w, w); f12(S + o, n, m, w, 15001); f13(I + o, n, m, w); f15(I + o, J, J + o, n, m, w); f15(I + o, I + o, J + o, n, m, w); ALL; show("f11-15");
        l += s1(I + o, n, m, w) + s2(P + o, n, m, w) + (long)(s3(B + o, n, m, w) * 1e6) + s4(B + o, n, m, w) + s5(I + o, n, m, w) + s7(I + o, n, m, w) + s8(I + o, n, m, w) + s6(I + o, n, m, w); ALL; h(&l, 8); show("sums");
        cnt = 0; if (w > 0) { c1(I, n, m, w); ALL; I[17 * 3] = 77; c2(I, n, m, w); ALL; init(); c3(I, n, m, w); c4(I, n, m, w); c5(I, n, m, w); GW = w; m7(I, n, m); GW = 60; } ALL; h(&r, 4); show("calls, exits");
    }
    /* unsigned arithmetic that wraps: y * w passes 2^32 and comes back to the array; and a stride of 0 by wrapping */
    init(); f16(I, 20, 2000, 2050, -60u); f16(I, 20, 2000, 2070, -60u); f16(I, 20, 9, 100, 60); f18(I, J, 20, 50, 60); h(J, 400); f17(I, 20, 50, 1); f17(I, 20, 50, 49); f17(I, 20, 50, 50); f17(I, 20, 50, 0); f17(I + 9000, 20, 50, -7); f17(I + 9000, 20, 50, -70); ALL; show("wraps");
    {   /* large: also where no vector loop comes out of it */
        enum { n = 1100, m = 1000 }; int* a = malloc(n * m * 4), *b = malloc(n * m * 4), *c = malloc(n * 4); unsigned char* p = (unsigned char*)b; int** q = malloc(n * sizeof *q), **q2 = malloc(n * sizeof *q); long l = 0;
        for (int i = 0; i < n * m; i++) a[i] = i * 7919, b[i] = i * 31 % 1000; for (int i = 0; i < n; i++) c[i] = i % 5 - 1, q[i] = a + (n - 1 - i) * m, q2[i] = b + i * m;
        f15(a, c, b, n, m, m); h(a, n * m * 4); f15(a, c, a + 1, n - 1, m, m); h(a, n * m * 4); l += s2(p, n, m, m) + s7(a, n, m, m); c1(a, n, m, m); h(a, n * m * 4); r2(q, n, m); r8(q2, q, c, n, m); h(a, n * m * 4); h(b, n * m * 4); h(&l, 8); show("large");
        free(a); free(b); free(c); free(q); free(q2);
    }
    /* rows: in order, backwards, mixed, repeated, into each other, into the list itself, the same rows */
    for (int t = 0; t < 12; t++) {
        enum { n = 40, m = 50 }; double* a[n], *b[n]; int* c[n]; long* d[n]; unsigned char* e[n]; int ok[n]; int r = 0; long l = 0;
        init();
        for (int i = 0; i < n; i++) {
            const int k = t == 1 ? n - 1 - i : t == 2 ? i * 7 % n : t == 3 ? i / 2 : i, x = t == 4 ? 30 : t == 5 ? 25 : 100;
            a[i] = A + k * x; b[i] = t == 6 ? a[i] : t == 7 ? A + k * 100 + 1 : t == 8 ? A + (n - 1 - k) * 100 : t == 9 ? A + k * 100 + 50 : t == 10 ? A + (k + 1) * 100 : t == 11 ? A + 300 : B + k * 100;
            c[i] = I + k * x; d[i] = L + k * x; e[i] = P + k * x; ok[i] = i % 3;
        }
        r += r1(a, b, n, m, .5); ALL; show("r1"); r1(a, b, 3, m, .5); r1(a, b, 4, 33, .5); r1(a, b, 0, m, .5); r1(a, b, n, -1, .5); r2(c, n, m); ALL; show("r2"); r3(c, n, m); r4(d, n, m, t); ALL; show("r3 r4");
        l = r5(c, n, m); r6(a, n, 2); r7(e, Q, n, m, 50); r7(e, P, n, m, 50); ALL; show("r6 r7"); int* cc[n]; for (int i = 0; i < n; i++) cc[i] = ok[i] ? J + i * 60 : (int*)8; r8(c, cc, ok, n, m); memcpy(R, c, sizeof c); RN = n; RM = m; r9(); h(&r, 4); h(&l, 8); ALL; show("r5 r8 r9");
    }
    {   /* a row that is the list of rows: storing changes where the later rows are */
        static long tab[40][50], other[40][50]; long* d[41]; for (int i = 0; i < 40; i++) d[i] = tab[i];
        long* list[60]; for (int i = 0; i < 60; i++) list[i] = other[i % 40]; list[3] = (long*)list; r4(list, 40, 40, (long)other[5]); long n = 0; for (int i = 0; i < 2000; i++) if (other[0][i] == (long)other[5]) n += i * 1000 + 1000; for (int i = 0; i < 40; i++) n += list[i] == other[5]; h(&n, 8); show("list");
        (void)d;
        static int lens[2100]; for (int i = 0; i < 2100; i++) lens[i] = 40; R[0] = lens; RN = 1; RM = 40; r9(); h(lens, sizeof lens);
R[0] = RR.pad; for (int i = 1; i < 50; i++) R[i] = lens + i * 40; RN = 4; RM = 10; r9(); h(&RR, sizeof RR); h(lens, sizeof lens); show("bounds stored");
    }
    for (int t = 0; t < 4; t++) {
        for (int i = 0; i < 3000; i++) tab1[0][i] = i * 77 % 91, tab2[0][i] = i % 13, tab3[0][i] = i * 7; t2 = t == 1 ? tab1 : t == 2 ? (int (*)[50])(tab1[0] + 1) - 0 : t == 3 ? (int (*)[50])(tab3[0] + 50) : tab2;
        if (t == 2) { for (int i = 2990; i < 3000; i++) tab1[0][i] = 0; t2 = tab1; }
        t_a(); t_b(); t_c(I); t_c(tab3[2]); t_c(tab1[3]); t_d(); h(tab1, sizeof tab1); h(tab2, sizeof tab2); h(tab3, sizeof tab3); ALL; show("pointers to rows");
    }
    for (int t = 0; t < 6; t++) {
        static Mt s; static Mt big; Im a = {50, 40, P, 3}, b = {50, 40, Q, 5}; init(); s.n = 40; s.m = 50; s.in.q = I; s.in.st = 50 + t; for (int i = 0; i < 40; i++) { for (int j = 0; j < 50; j++) s.v[i][j] = i * j; s.row[i] = t & 1 ? s.v[i] : A + i * 60; }
        if (t == 1) a.w = 60; if (t == 2) b.p = P + 1; if (t == 3) b.w = 30; if (t == 4) b.h = 0; if (t == 5) a.p = P + 2000, b.p = P;
        m1(&a, &b); m2(b, &a); ALL; h(Q, sizeof Q); int r = m3(&s, 1.5); m4(&s, .5); h(s.v, sizeof s.v); if (t == 3) s.in.q = (int*)&s.v; m5(&s); h(&s.v, sizeof s.v); h(&s.n, 8); long l = m6(&a) + r; h(&l, 8); ALL; show("members"); (void)big;
        /* the picture holds its own width: the store changes the stride */
        static union { Im i; unsigned char c[4000]; } u, v; memset(&u, 0, sizeof u); for (int i = 0; i < 4000; i++) v.c[i] = i; v.i.w = 40; v.i.h = 30; v.i.p = v.c + 100; v.i.gain = 1; u.i = v.i; u.i.p = u.c + 4 - 40 * t; if (t == 0) { u.i.w = 40; } if (t < 1) { Im x = u.i; (void)x; m2(u.i, &v.i); }
        u.i.w = 40; u.i.h = 30; u.i.p = u.c + 500 + t; m1(&u.i, &v.i); h(u.c + 500, 3000); show("stride stored");
    }
    return 0;
}
