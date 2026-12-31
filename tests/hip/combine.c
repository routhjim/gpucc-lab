// Patterns the combiner stage of the dataflow optimizer rewrites (src/gpu_ir_opt2k.cuh, GPUCC_OPT2B
// bits 8-12): copies between scratch registers, a saved value around a recomputation, loads that
// become memory operands, immediates stored or compared directly, address arithmetic that goes into
// the operand, short conditional arms without a branch, extensions that
// a narrow store or the load itself makes unnecessary. Prints "name checksum" lines;
// compared with a gcc build. The nasty cases: a store between a load and its use (same address, or
// overlapping frame bytes), the base register of a load rewritten before the use, byte and word
// compares at the edges of their ranges in every signedness, flags that stay live across a deleted
// constant load, shifts by a variable count (the count must be in CL), division (fixed registers),
// values that are used once more behind the copy, NaN operands.
#include <stdio.h>
#include <stdint.h>
#include <string.h>

#define NOINLINE __attribute__((noinline))
typedef unsigned long UL;
typedef struct S { int a; int b; long c; unsigned char *p; struct S *next; short h; unsigned short uh;
                   signed char sc; unsigned char uc; double d; float f; unsigned u; long arr[4]; } S;

static uint64_t rs = 0x9E3779B97F4A7C15ull;
static uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static const long edge[] = { 0, 1, -1, 2, 3, 5, 7, 8, 100, 126, 127, 128, 129, 254, 255, 256, 257, 32767, 32768, 65535, 65536,
    0x7FFFFFFFL, 0x80000000L, 0xFFFFFFFFL, 0x100000000L, -2, -127, -128, -129, -255, -256, -32768, -32769, -65536,
    -0x7FFFFFFFL - 1, 0x7FFFFFFFFFFFFFFFL, -0x7FFFFFFFFFFFFFFFL - 1, 0x123456789ABCDEFL };
#define NE ((int)(sizeof edge / sizeof edge[0]))

// ---- loads as memory operands ----
NOINLINE int m_add(S *s, int x) { return (int)((unsigned)s->a + (unsigned)x * (unsigned)s->b); }
NOINLINE long m_cmp(S *s, long *v, long i) { if (v[i] < s->c) return 1; return (long)((UL)s->c + (UL)v[i + 1]); }
NOINLINE long m_all(S *s, long x) { UL r = (UL)x; r += s->c; r ^= s->arr[1]; r -= s->arr[2]; r |= s->arr[3] & 0xFF00; r &= s->arr[0] | ~0xFFL; r *= s->c | 1; return (long)r; }
NOINLINE int m_all32(S *s, int x) { unsigned r = (unsigned)x; r += s->a; r ^= s->b; r -= (int)s->u; r |= s->a & 0xFF00; r &= s->b | ~0xFF; r *= s->a | 1; return (int)r; }
NOINLINE unsigned m_test(S *s, unsigned m) { unsigned n = 0; if (s->u & m) n |= 1; if (m & s->u) n |= 2; if ((s->c & (long)m) == 0) n |= 4; return n; }
NOINLINE int m_cmp2(S *s, S *t) { int n = 0; if (s->a < t->a) n |= 1; if (s->c >= t->c) n |= 2; if (s->u > t->u) n |= 4; if (t->b == s->b) n |= 8; if (s->u <= (unsigned)t->a) n |= 16; return n; }
NOINLINE int m_cmp3(S *s, int x, long y) { int n = 0; if (s->a < x) n |= 1; if (x < s->a) n |= 2; if (s->c > y) n |= 4; if (y >= s->c) n |= 8; if (s->u != (unsigned)x) n |= 16; return n; }
// a store between the load and its use
NOINLINE int m_alias(int *p, int *q, int x) { int a = *p; *q = x; return (int)((unsigned)a + (unsigned)x); }
NOINLINE long m_alias2(long *p, long *q, long x) { long a = p[1]; q[1] = (long)((UL)q[1] + 3); return (long)((UL)x - (UL)a); }
NOINLINE int m_alias3(S *s, S *t, int x) { int a = s->a; t->a = 99; if (a < x) return 1; return (int)((unsigned)a - (unsigned)x); }
NOINLINE int m_alias4(unsigned char *p, unsigned char *q) { unsigned char a = *p; *q = 0; if (a == 7) return 1; if (a > 200) return 2; return 3; }
// the base register changes between the load and its use
NOINLINE long m_base(S *s, long x) { long v = s->c; s = s->next; return (long)((UL)x + (UL)v + (UL)(s ? s->c : 0)); }
NOINLINE long m_base2(long *p, long x) { long v = *p; p += x & 3; return (long)((UL)(x ^ v) + (UL)*p); }
NOINLINE long m_self(S *s) { S *t = s->next; UL r = (UL)(t != 0); if (t) r += (UL)t->c; return (long)r; }
// frame bytes
NOINLINE long m_frame(long x, int i) { UL a[4]; a[0] = (UL)x; a[1] = (UL)x + 1; a[2] = (UL)x + 2; a[3] = (UL)x + 3; UL v = a[1]; a[i & 3] = 100; return (long)(v + a[i & 3] + (UL)x); }
NOINLINE long m_frame2(long x, long y, int i) { volatile UL a[3]; a[0] = (UL)x; a[1] = (UL)y; a[2] = (UL)(x ^ y); UL v = a[0]; a[1] = 5; UL w = a[1]; a[i % 3] = 9; return (long)(v * 3 + w + a[0] + a[1] + a[2]); }
NOINLINE int m_vol(volatile int *p) { unsigned a = (unsigned)*p; unsigned b = (unsigned)*p; return (int)(a + b * 2); }

// ---- compares and tests of memory against immediates ----
NOINLINE int i_cmp(S *s) { int n = 0; if (s->a == 5) n |= 1; if (s->a < 100) n |= 2; if (s->a >= -3) n |= 4; if (s->c == -1) n |= 8;
    if (s->c > 0x7FFFFFFFL) n |= 16; if (s->u > 128u) n |= 32; if (s->u <= 0x80000000u) n |= 64; if (s->c < -0x80000000L) n |= 128; return n; }
NOINLINE int i_byte(S *s) { int n = 0; if (s->uc == 7) n |= 1; if (s->uc > 127) n |= 2; if (s->uc >= 128) n |= 4; if (s->uc < 255) n |= 8; if (s->uc != 0) n |= 16;
    if (s->sc == -1) n |= 32; if (s->sc < 0) n |= 64; if (s->sc > 100) n |= 128; if (s->sc >= -128) n |= 256; if (s->sc <= 127) n |= 512; if (s->sc < -127) n |= 1024;
    if (s->uc <= 200) n |= 2048; if ((int)s->uc < -1) n |= 4096; if (s->sc > -129) n |= 8192; if (s->uc == 255) n |= 16384; return n; }
NOINLINE int i_word(S *s) { int n = 0; if (s->uh == 65535) n |= 1; if (s->uh > 32767) n |= 2; if (s->uh < 32768) n |= 4; if (s->h == -1) n |= 8; if (s->h < 0) n |= 16;
    if (s->h > 1000) n |= 32; if (s->h >= -32768) n |= 64; if (s->uh >= 256) n |= 128; if (s->h != 0) n |= 256; if (s->h < -32767) n |= 512; return n; }
NOINLINE int i_test(S *s) { int n = 0; if (s->uc & 4) n |= 1; if (s->uc & 0x80) n |= 2; if (!(s->uc & 0xFF)) n |= 4; if (s->u & 0x80000000u) n |= 8; if (s->a & 0x10000) n |= 16;
    if (s->sc & 0x40) n |= 32; if (s->uh & 0x8000) n |= 64; if (s->c & 0x100000000L) n |= 128; if (!s->a) n |= 256; if (!s->c) n |= 512; if (s->uc) n |= 1024; if (!s->sc) n |= 2048; if (s->h) n |= 4096; return n; }
NOINLINE int i_sign(S *s) { int n = 0; if ((signed char)s->uc < 0) n |= 1; if ((s->uc & 0xC0) >= 0x80) n |= 2; if (s->a < 0) n |= 4; if (s->c < 0) n |= 8; if ((int)s->u >= 0) n |= 16; return n; }
NOINLINE int i_str(const char *p) { int n = 0; while (*p) { if (*p == 'x') n += 3; else if (*p >= 'a' && *p <= 'f') n += 1; else if (*p < 0) n += 100; p++; } return n; }
NOINLINE int i_idx(const int *a, const unsigned char *b, int n, int lim) { int c = 0; for (int i = 0; i < n; i++) { if (a[i] == 5) c++; if (a[i] > lim) c += 2; if (b[i] == 200) c += 4; if (b[i] & 1) c += 8; } return c; }
NOINLINE int i_live(S *s, int x) { int a = s->a; if (a > 5) return a; if (s->b > 5) return x; return 0; }   // the loaded value lives on

// ---- stores of immediates ----
NOINLINE void st_all(S *s) { s->a = 7; s->c = 0; s->b = -1; s->h = -2; s->uh = 65535; s->sc = -128; s->uc = 255; s->u = 0x80000000u; s->arr[0] = -1; s->arr[1] = 0x7FFFFFFF; s->arr[2] = 0x80000000L; s->arr[3] = 0x123456789AL; }
NOINLINE void st_idx(int *a, short *h, unsigned char *b, long *l, int n) { for (int i = 0; i < n; i++) { a[i] = 0; h[i] = 300; b[i] = 0x80; l[i] = -5; } }
NOINLINE int st_flags(S *s, int a, int b) { int lt = a < b; s->a = 0; s->c = 0; if (lt) s->b = 0; else s->b = 1; return lt ? s->b + 10 : s->b + 20; }
NOINLINE long st_keep(S *s) { long z = 0; s->c = z; s->arr[0] = z; return z + s->c; }
NOINLINE long st_local(int i) { long a[4]; a[0] = 0; a[1] = 1; a[2] = -1; a[3] = 0x100000000L; int b[2]; b[0] = 0; b[1] = 77; return a[i & 3] + b[i & 1]; }

// ---- copies and saved values ----
NOINLINE unsigned c_shift(S *s, unsigned x) { unsigned h = s->u; h = ((h << (s->a & 7)) ^ x) & 0xFFFFu; s->u = h; return h >> (x & 3); }
NOINLINE long c_shift2(long a, long b, long c) { return (long)((((UL)a << (b & 31)) | (UL)(c >> (a & 15))) + ((UL)b >> (c & 7))); }
NOINLINE long c_expr(UL a, UL b, UL c, UL d) { return (long)(((a + b) * (c - d)) ^ ((a - c) & (b | d)) ^ ((d - a) + (c * b))); }
NOINLINE int c_expr32(unsigned a, unsigned b, unsigned c, unsigned d) { return (int)(((a + b) * (c - d)) ^ ((a - c) & (b | d)) ^ ((d - a) - (c ^ b))); }
NOINLINE long c_div(long a, long b, long c) { a >>= 1; long q = a / (b | 1); long r = a % (c | 1); return (long)((UL)q * 3 + (UL)r + (UL)((a - (b >> 1)) / ((c & 15) + 1))); }
NOINLINE unsigned c_udiv(unsigned a, unsigned b, unsigned c) { return a / (b | 1u) + a % (c | 1u) + (b - c) / ((a & 7u) + 1u); }
NOINLINE long c_sub(UL a, UL b, S *s) { UL x = (UL)s->c - a; UL y = b - (UL)s->c; return (long)(x - y - (a - b)); }
NOINLINE long c_cmp(UL a, UL b, UL c, UL d) { int n = 0; if ((long)(a + b) < (long)(c - d)) n |= 1; if (a * 2 >= b + c) n |= 2; if ((a ^ d) == (b & c)) n |= 4; if ((long)(a - d) > (long)b) n |= 8; return n; }
NOINLINE unsigned long c_adler(const unsigned char *p, int n) { unsigned long a = 1, b = 0; for (int i = 0; i + 3 < n; i += 4) { a += p[i]; b += a; a += p[i + 1]; b += a; a += p[i + 2]; b += a; a += p[i + 3]; b += a; } return (b << 16) | (a & 0xFFFF); }
NOINLINE unsigned c_sha(unsigned e, unsigned f, unsigned g, unsigned h, unsigned k, unsigned w) {
    unsigned s1 = ((e >> 6) | (e << 26)) ^ ((e >> 11) | (e << 21)) ^ ((e >> 25) | (e << 7));
    unsigned ch = (e & f) ^ (~e & g); return h + s1 + ch + k + w; }
NOINLINE long c_twice(UL a, UL b) { UL t = a * 3 + b; UL u = t; t = t >> 2; return (long)(u + t); }   // the copy is read after its source changes
NOINLINE long c_twice2(UL a, UL b) { UL t = a + b; UL u = t ^ b; return (long)(t * u + t); }
NOINLINE void c_store(S *s, UL a, UL b) { s->arr[0] = (long)(a + b); s->arr[1] = (long)(a - b); s->arr[(a & 1) + 2] = (long)(a * b); s->c = (long)((a << 3) + b); }
NOINLINE long c_ptr(S *s, long i) { long *q = &s->arr[i & 3]; UL v = (UL)*q; *q = (long)(v + 1); return (long)(v + (UL)s->arr[(i + 1) & 3]); }
UL ext_g(UL x) { return x * 3 + 1; }
NOINLINE long c_call(UL a, UL b) { UL t = ext_g(a) + b; UL u = ext_g(b) - a; return (long)(t * u + ext_g(t ^ u)); }
NOINLINE long c_cond(UL a, UL b, UL c) { UL r = a + b; if (c & 1) r = r * 5; else r = r - c; UL s = r; if (c & 2) r += b; return (long)(r ^ s); }
NOINLINE long c_loop(const long *v, int n) { UL s = 0, t = 1; for (int i = 0; i < n; i++) { UL x = (UL)v[i]; UL y = s; s = t + x; t = y ^ x; } return (long)(s * 31 + t); }

// ---- address arithmetic into the operand ----
typedef struct { int k; short s; unsigned char b[2]; long v; } E16;
NOINLINE long a_idx(const long *p, long i, long j) { return p[i + j] + p[i * 2 + 1] + p[(i << 1) + (j << 2) + 3]; }
NOINLINE int a_idx32(const int *p, long i, unsigned u, int k) { return p[i + 3] ^ p[u] ^ p[u + 1u] ^ p[k + 1] ^ p[(long)k + 2]; }
NOINLINE long a_rec(E16 *e, long i, long j) { e[i].k = (int)j; e[i].s = (short)(j >> 3); e[i].b[j & 1] = (unsigned char)i; e[i + 1].v ^= j; return e[i].v + e[j & 3].k + e[i].b[1]; }
NOINLINE unsigned a_hash(unsigned short *head, unsigned short *prev, unsigned h, unsigned str, unsigned mask) { unsigned m = prev[str & mask] = head[h]; head[h] = (unsigned short)str; return m; }
NOINLINE long a_live(long *p, long i) { long *q = p + i; long v = *q; return v + (long)(q - p) + q[1]; }           // the address lives on
NOINLINE long a_live2(const long *p, long i) { long k = i << 2; long v = *(const long *)((const char *)p + k * 2); return v ^ k; }   // the shifted index lives on
NOINLINE long a_flags(long *p, long n) { long *q = p + n; if (q != 0) return *q; return -1; }
NOINLINE long a_flags2(const long *p, long n) { long k = n - 4; if (k < 0) return p[k + 4]; return p[k]; }
NOINLINE void a_store(long *p, long i, long v) { p[i] = v; p[i + 1] = i; p[i * 2 + 2] = v + i; (&p[i])[3] = 7; }
NOINLINE long a_chain(S *s, long i) { S *t = s->next ? s->next : s; long *q = &t->arr[0]; q += i & 1; q += 1; return q[0] + q[1] + (long)(q - t->arr); }
NOINLINE double a_fp(const double *p, const float *f, long i, long j) { return p[i + j] * p[i * 2 + 1] + (double)f[i + 2] - p[(j << 1) + 1]; }
NOINLINE long a_lea(const char *p, long i, long j) { const char *q = p + i * 8 + 16; const char *r = q + j; return (long)(r - p) + *r + q[1]; }
NOINLINE unsigned a_byte(const unsigned char *p, unsigned i, int k) { return p[i] + p[i + 1] * 3u + p[k + 2] * 5u + p[(i >> 1) + (unsigned)k]; }

// ---- branch-free conditions ----
NOINLINE int b_count(const int *a, int n, int lo, int hi) { int c = 0; for (int i = 0; i < n; i++) if (a[i] >= lo && a[i] < hi) c++; return c; }
NOINLINE long b_count2(const long *a, int n, long lo, long hi) { long c = 0; for (int i = 0; i < n; i++) { if (a[i] > lo && a[i] != hi) c += 3; if (a[i] < lo || a[i] == hi) c -= 1; } return c; }
NOINLINE int b_abs(int x) { return x < 0 ? (int)(0u - (unsigned)x) : x; }
NOINLINE long b_clamp(long x, long lo, long hi) { if (x < lo) x = lo; if (x > hi) x = hi; return x; }
NOINLINE long b_sel(long a, long b, long c, long d) { long r = d; if (a < b) r = (long)((UL)c * 3 + (UL)a); if (c == d) r = (long)((UL)r ^ (UL)b) >> 1; return r; }
NOINLINE unsigned b_sel32(unsigned a, unsigned b, int c) { unsigned r = a; if (c > 5) r = (b << 3) + 7u; if ((int)a < c) r = ~r + b; return r; }
NOINLINE long b_null(const S *p, long m) { if (p && p->c > m) m = p->c; return m; }                         // the load must stay behind the test
NOINLINE long b_null2(const long *p, long i, long m) { if (i >= 0 && p[i] > m) m = p[i]; return m; }          // so must this one
NOINLINE long b_same(const long *p, long i, long m) { if (p[i] > 0 && p[i] < m) m = p[i]; return m; }
NOINLINE long b_frame(long a, long b, long c) { volatile long v = a; long m = c; if (b > 0 && v < m) m = v; if (a < b && c > 5) m += 100; return m; }
NOINLINE long b_live(long a, long b, long c) { long t = (long)((UL)a + (UL)b); long r = c; if (a < b) r = t; return (long)((UL)r + (UL)t * 2); }   // the arm's input lives on
NOINLINE long b_two(long a, long b, long c) { long r = c, q = b; if (a < b) { r = a; q = c; } return (long)((UL)r * 31u + (UL)q); }           // two results: stays a branch
NOINLINE int b_flag(int a, int b, int c) { int r = c; if (a < b) r = (a < c) + (b < c) * 2; return r; }
NOINLINE int b_setcc(const int *a, int n, int x) { int c = 0; for (int i = 0; i < n; i++) { c += (a[i] < x); c += (a[i] == x) * 4; } return c; }
NOINLINE int b_fp(double a, double b, int c) { int r = c; if (a < b) r = c * 3 + 1; if (a != a) r ^= 64; if (b >= a && c > 2) r += 5; return r; }
NOINLINE long b_minmax(const long *a, int n) { long mn = a[0], mx = a[0]; for (int i = 1; i < n; i++) { if (a[i] < mn) mn = a[i]; if (a[i] > mx) mx = a[i]; } return (long)((UL)mx - (UL)mn); }
NOINLINE unsigned b_store(unsigned *p, unsigned a, unsigned b) { unsigned r = 1; if (a < b) { *p = a; r = 2; } if (a > 9u && b > 9u) r += 4; return r; }   // an arm with a store

// ---- extensions ----
typedef struct { unsigned char b; signed char sb; unsigned short w; short sw; int i; unsigned u; long l; } X8;
NOINLINE void x_store(X8 *x, unsigned short a, unsigned char b, int c, long d) { x->w = a; x->b = b; x->sw = (short)c; x->sb = (signed char)d; x->i = (int)d; x->u = (unsigned)(a + b); x->l = c; }
NOINLINE long x_sext(const signed char *p, const short *q, const int *r, long i) { long a = p[i]; long b = q[i]; long c = r[i]; int t = p[i + 1]; long e = t; return (long)((UL)a * 3 + (UL)b * 5 + (UL)c * 7 + (UL)e); }
NOINLINE unsigned x_reext(const signed char *p, const short *q, long i) { unsigned char a = (unsigned char)p[i]; unsigned short b = (unsigned short)q[i]; signed char c = (signed char)((const unsigned char *)p)[i + 1]; return a + b * 3u + (unsigned)(int)c * 5u; }
NOINLINE int x_ctype(const char *z, const unsigned short *tab) { int n = 0; while (*z) { if (tab[(unsigned char)*z] & 0x2000) n++; if ((signed char)*z < 0) n += 100; z++; } return n; }
NOINLINE long x_keep(const signed char *p, long *out) { long a = p[0]; out[0] = a; int b = (int)a; out[1] = b; unsigned char c = (unsigned char)a; return (long)((UL)a + (UL)b + c); }   // the extended value lives on
NOINLINE unsigned x_wide(const X8 *x) { unsigned a = x->w; unsigned b = (unsigned short)x->sw; int c = x->sb; unsigned d = (unsigned char)x->sb; long e = x->i; unsigned long f = x->u; return a + b * 3u + (unsigned)c * 5u + d * 7u + (unsigned)(e >> 3) + (unsigned)(f >> 1); }
NOINLINE void x_alias(X8 *x, X8 *y) { unsigned char t = y->b; x->b = 0; x->w = t; signed char u = y->sb; x->sb = 1; x->sw = u; }

// ---- scalar floating point ----
NOINLINE double f_dot(const double *a, const double *b, int n) { double s = 0; for (int i = 0; i < n; i++) s += a[i] * b[i]; return s; }
NOINLINE float f_dotf(const float *a, const float *b, int n) { float s = 0; for (int i = 0; i < n; i++) s += a[i] * b[i]; return s; }
NOINLINE double f_expr(S *s, double x, double y) { return (x + s->d) * (y - s->d) / (s->d * s->d + 1.0) - s->d; }
NOINLINE float f_exprf(S *s, float x, float y) { return (x + s->f) * (y - s->f) / (s->f * s->f + 1.0f) - s->f; }
NOINLINE int f_cmp(S *s, double x, float y) { int n = 0; if (s->d < x) n |= 1; if (x <= s->d) n |= 2; if (s->d == x) n |= 4; if (s->f > y) n |= 8; if (y != s->f) n |= 16; if (s->d != s->d) n |= 32; return n; }
NOINLINE double f_alias(double *p, double *q, double x) { double a = *p; *q = x * 2; return a + x; }
NOINLINE double f_swap(double a, double b, double c) { double t = a * b; double u = t; t = t + c; return u - t * a; }
NOINLINE double f_horner(const double *c, int n, double x) { double r = 0; for (int i = 0; i < n; i++) r = r * x + c[i]; return r; }

static unsigned long acc;
static void put(const char *name) { printf("%s %lx\n", name, acc); acc = 0; }
#define MIX(v) (acc = (acc * 0x100000001B3ul) ^ (unsigned long)(long)(v))
static unsigned long dbits(double d) { unsigned long u; memcpy(&u, &d, 8); return u; }
static unsigned long fbits(float f) { unsigned u; memcpy(&u, &f, 4); return u; }

int main(void) {
    static S ss[3]; static unsigned char buf[64]; static long lv[16]; static int iv[16]; static short hv[16]; static double dv[16], dw[16]; static float fv[16], fw[16];
    for (int it = 0; it < 4000; it++) {
        long e0 = edge[rnd() % NE], e1 = edge[rnd() % NE], e2 = edge[rnd() % NE], e3 = edge[rnd() % NE];
        if (it & 1) { e0 ^= (long)(rnd() & 0xFF); e3 = (long)rnd(); }
        for (int k = 0; k < 3; k++) {
            S *s = &ss[k];
            s->a = (int)(k ? edge[rnd() % NE] : e0); s->b = (int)(k ? rnd() : (uint64_t)e1); s->c = k ? edge[rnd() % NE] : e2; s->u = (unsigned)(k ? (long)rnd() : e3);
            s->h = (short)edge[rnd() % NE]; s->uh = (unsigned short)edge[rnd() % NE]; s->sc = (signed char)edge[rnd() % NE]; s->uc = (unsigned char)edge[rnd() % NE];
            s->d = (double)(edge[rnd() % NE] % 1000) / 8.0; s->f = (float)(edge[rnd() % NE] % 1000) / 4.0f; s->p = buf; s->next = (rnd() & 3) ? &ss[(k + 1) % 3] : 0;
            for (int j = 0; j < 4; j++) s->arr[j] = (j & 1) ? edge[rnd() % NE] : (long)rnd();
        }
        for (int j = 0; j < 16; j++) { lv[j] = edge[rnd() % NE]; iv[j] = (int)edge[rnd() % NE]; hv[j] = (short)rnd(); dv[j] = (double)(int)(rnd() % 2001) / 16.0 - 60.0; dw[j] = (double)(int)(rnd() % 999) / 4.0;
            fv[j] = (float)(int)(rnd() % 2001) / 16.0f - 60.0f; fw[j] = (float)(int)(rnd() % 999) / 4.0f; }
        for (int j = 0; j < 64; j++) buf[j] = (unsigned char)((j & 3) ? rnd() : (uint64_t)edge[rnd() % NE]);
        buf[63] = 0; if (it % 7 == 0) buf[5] = 'x';
        if (it % 5 == 0) { ss[0].d = (dv[0] - dv[0]) / (dw[0] - dw[0]); dv[3] = ss[0].d; ss[1].d = dv[1] * 1e308 * 1e308; ss[2].f = fv[2]; }
        S *s = &ss[0], *t = &ss[1];
        MIX(m_add(s, (int)e1)); MIX(m_cmp(s, lv, it & 7)); MIX(m_all(s, e1)); MIX(m_all32(t, (int)e0)); MIX(m_test(s, (unsigned)e1)); MIX(m_cmp2(s, t)); MIX(m_cmp2(s, s));
        MIX(m_cmp3(s, (int)e1, e3)); MIX(m_cmp3(t, s->a, s->c));
        MIX(m_alias(iv, iv + (it & 1), (int)e0)); MIX(m_alias(iv + 1, iv + 1, 5)); MIX(m_alias2(lv, lv + (it & 1), e1)); MIX(m_alias2(lv, lv, e2));
        MIX(m_alias3(s, (it & 1) ? s : t, (int)e1)); MIX(m_alias4(buf + 9, buf + 9 + (it & 1))); MIX(m_alias4(buf + 3, buf + 3));
        MIX(m_base(s, e0)); MIX(m_base2(lv, e1)); MIX(m_self(s)); MIX(m_frame(e0, it)); MIX(m_frame2(e0, e1, it)); MIX(m_vol(iv + 2));
        put("mem");
        for (int k = 0; k < 3; k++) { MIX(i_cmp(&ss[k])); MIX(i_byte(&ss[k])); MIX(i_word(&ss[k])); MIX(i_test(&ss[k])); MIX(i_sign(&ss[k])); MIX(i_live(&ss[k], it)); }
        MIX(i_str((const char *)buf + (it & 15))); MIX(i_idx(iv, buf, 16, (int)e0));
        put("imm");
        st_all(t); for (int j = 0; j < 4; j++) MIX(t->arr[j]); MIX(t->a); MIX(t->b); MIX(t->c); MIX(t->h); MIX(t->uh); MIX(t->sc); MIX(t->uc); MIX(t->u);
        st_idx(iv, hv, buf + 16, lv, 8); for (int j = 0; j < 16; j++) { MIX(iv[j]); MIX(hv[j]); MIX(buf[16 + j]); MIX(lv[j]); }
        MIX(st_flags(t, (int)e0, (int)e1)); MIX(t->a); MIX(t->b); MIX(st_keep(t)); MIX(st_local(it));
        put("store");
        MIX(c_shift(s, (unsigned)e1)); MIX(s->u); MIX(c_shift2(e0, e1, e2)); MIX(c_expr(e0, e1, e2, e3)); MIX(c_expr32((int)e0, (int)e1, (int)e2, (int)e3));
        MIX(c_div(e0, e1, e2)); MIX(c_udiv((unsigned)e0, (unsigned)e1, (unsigned)e2)); MIX(c_sub(e0, e1, s)); MIX(c_cmp(e0, e1, e2, e3)); MIX(c_cmp(e3, e2, e1, e0));
        MIX(c_adler(buf, 64)); MIX(c_sha((unsigned)e0, (unsigned)e1, (unsigned)e2, (unsigned)e3, 0x428a2f98u, (unsigned)it));
        MIX(c_twice(e0, e1)); MIX(c_twice2(e0, e1)); c_store(t, e0, e1); for (int j = 0; j < 4; j++) MIX(t->arr[j]); MIX(t->c);
        MIX(c_ptr(s, it)); MIX(s->arr[it & 3]); MIX(c_call(e0 & 0xFFFF, e1 & 0xFFFF)); MIX(c_cond(e0, e1, it)); MIX(c_loop(lv, 16));
        put("copy");
        { static long al[64]; static int ai[64]; static E16 ae[8]; static unsigned short hd[64], pv[64]; static float af[64]; static double ad[64];
          for (int j = 0; j < 64; j++) { al[j] = (j & 1) ? edge[rnd() % NE] : (long)rnd(); ai[j] = (int)rnd(); hd[j] = (unsigned short)rnd(); pv[j] = (unsigned short)rnd(); af[j] = (float)(int)(rnd() % 4001) / 32.0f; ad[j] = (double)(int)(rnd() % 4001) / 32.0 - 50.0; }
          for (int j = 0; j < 8; j++) { ae[j].k = (int)rnd(); ae[j].s = (short)rnd(); ae[j].b[0] = (unsigned char)rnd(); ae[j].b[1] = (unsigned char)rnd(); ae[j].v = (long)rnd(); }
          const long i0 = (long)(rnd() % 8), j0 = (long)(rnd() % 4);
          MIX(a_idx(al, i0, j0)); MIX(a_idx32(ai + 8, i0 - 4, (unsigned)i0, (int)j0 - 3)); MIX(a_rec(ae, i0 % 6, j0 + it)); for (int j = 0; j < 8; j++) { MIX(ae[j].k); MIX(ae[j].s); MIX(ae[j].b[0]); MIX(ae[j].b[1]); MIX(ae[j].v); }
          MIX(a_hash(hd, pv, (unsigned)(e0 & 63), (unsigned)e1, 63u)); for (int j = 0; j < 64; j += 7) { MIX(hd[j]); MIX(pv[j]); }
          MIX(a_live(al, i0)); MIX(a_live2(al, i0)); MIX(a_flags(al, i0)); MIX(a_flags(al - 1, 1)); MIX(a_flags2(al + 4, j0 - 2 * (it & 1) * 2)); MIX(a_flags2(al, i0 + 4));
          a_store(al + 32, i0, e2); for (int j = 32; j < 64; j++) MIX(al[j]);
          MIX(a_chain(s, it)); MIX(dbits(a_fp(ad, af, i0, j0))); MIX(a_lea((const char *)buf, i0 % 4, j0)); MIX(a_byte(buf, (unsigned)i0, (int)j0));
          put("addr"); }
        MIX(b_count(iv, 16, (int)(e0 & 0xFFFF) - 300, (int)(e1 & 0xFFFF))); MIX(b_count2(lv, 16, e0, lv[it & 15])); MIX(b_abs((int)e0)); MIX(b_abs(iv[it & 15])); MIX(b_clamp(e0, e1, e2)); MIX(b_clamp(e2, -5, 5));
        MIX(b_sel(e0, e1, e2, e3)); MIX(b_sel(e0, e0, e1, e1)); MIX(b_sel32((unsigned)e0, (unsigned)e1, (int)e2)); MIX(b_null((it & 3) ? s : 0, e1)); MIX(b_null(t, t->c - (it & 1)));
        MIX(b_null2(lv + 8, (it & 1) ? (long)(it & 7) : -1 - (long)((unsigned)it << 20), e0)); MIX(b_same(lv, it & 15, e0)); MIX(b_frame(e0, e1, e2)); MIX(b_live(e0, e1, e2)); MIX(b_two(e0, e1, e2));
        MIX(b_flag((int)e0, (int)e1, (int)e2)); MIX(b_setcc(iv, 16, iv[it & 15])); MIX(b_fp(dv[it & 15], dw[(it >> 2) & 15] - 60.0, it)); MIX(b_fp(ss[0].d, 1.0, it)); MIX(b_minmax(lv, 16));
        { unsigned cell = 77; MIX(b_store(&cell, (unsigned)e0, (unsigned)e1)); MIX(cell); }
        put("branch");
        { static X8 xa, xb; static unsigned short ct[256]; for (int j = 0; j < 256; j += 5) ct[j] = (unsigned short)rnd();
          x_store(&xa, (unsigned short)e0, (unsigned char)e1, (int)e2, e3); MIX(xa.b); MIX(xa.sb); MIX(xa.w); MIX(xa.sw); MIX(xa.i); MIX(xa.u); MIX(xa.l);
          MIX(x_sext((const signed char *)buf, hv, iv, it & 7)); MIX(x_reext((const signed char *)buf + 8, hv, it & 7)); MIX(x_ctype((const char *)buf + (it & 31), ct));
          { long o2[2]; MIX(x_keep((const signed char *)buf + (it & 15), o2)); MIX(o2[0]); MIX(o2[1]); }
          MIX(x_wide(&xa)); xb = xa; x_alias(&xa, (it & 1) ? &xa : &xb); MIX(xa.b); MIX(xa.sb); MIX(xa.w); MIX(xa.sw);
          put("ext"); }
        MIX(dbits(f_dot(dv, dw, 16))); MIX(fbits(f_dotf(fv, fw, 16))); MIX(dbits(f_expr(t, dv[1], dw[2]))); MIX(fbits(f_exprf(t, fv[1], fw[2])));
        MIX(f_cmp(s, dv[3], fv[4])); MIX(f_cmp(t, t->d, t->f)); MIX(f_cmp(&ss[2], dv[5], ss[2].f)); MIX(dbits(f_alias(dv, dv + (it & 1), dw[1]))); MIX(dbits(f_alias(dw, dw, 1.5)));
        MIX(dbits(f_swap(dv[6], dw[7], dv[8]))); MIX(dbits(f_horner(dw, 8, dv[9] / 64.0)));
        put("fp");
    }
    return 0;
}
