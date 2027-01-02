/* Vectors of 32 bytes across files, one compiled by gpucc, the other by gcc, both ways (tests/hip/mm_abi.sh). SIDE is a or b. */
#include <immintrin.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#define CAT2(a, b) a##b
#define CAT(a, b) CAT2(a, b)
#define MY(n) CAT(n, SIDE)
#define ITS(n) CAT(n, OTHER)
typedef union { __m256i v; float f[8]; int i[8]; } UI;          /* memory */
typedef union { __m256 v; float f; } UF;                        /* a register */
typedef struct { __m256d v; } S1;
typedef struct { S1 a[1]; } S3;
typedef struct { __m256i v[2]; char c; } S2;
typedef struct { __m128 a, b; } SM;                             /* memory */
typedef union { __m256d v; __m128d h; double d; } UH;
struct Ta { char c; __m256 v; }; struct Tb { char c; __m256 v; };
#define DECL(s) \
 __m256i CAT(f1, s)(__m256i a, __m256i b); __m256 CAT(f2, s)(int n, __m256 a, double d, __m128 b, float f); \
 __m256d CAT(f3, s)(__m256d a, __m256d b, __m256d c, __m256d d, __m256d e, __m256d f, __m256d g, __m256d h, __m256d i, int n, __m256d j, double k); \
 UI CAT(f4, s)(UI a, UF b, SM c); S1 CAT(f5, s)(S3 a, int k, UH h); S2 CAT(f6, s)(S2 a, __m256i k); UF CAT(f8, s)(UF b); \
 __m256i CAT(f7, s)(int a, int b, int c, int d, int e, int f, int g, __m256i v, int h, __m256i w, double *p); \
 double CAT(va, s)(int n, __m256d a, ...); long CAT(al, s)(__m256i a); extern __m256i CAT(gl, s)[3]; extern struct CAT(T, s) CAT(gs, s);
DECL(a)
DECL(b)
__m256i MY(gl)[3] = {{1, 2, 3, 4}, {3, 4, 5, 6}, {-5, 6, -7, 8}};
struct CAT(T, SIDE) MY(gs) = {'x', {1, 2, 3, 4, 5, 6, 7, 8}};
__m256i MY(f1)(__m256i a, __m256i b) { return _mm256_sub_epi32(_mm256_slli_epi32(a, 1), b); }
__m256 MY(f2)(int n, __m256 a, double d, __m128 b, float f) { return _mm256_add_ps(_mm256_mul_ps(a, _mm256_set1_ps((float)d * n)), _mm256_set_m128(b, _mm_set1_ps(f))); }
__m256d MY(f3)(__m256d a, __m256d b, __m256d c, __m256d d, __m256d e, __m256d f, __m256d g, __m256d h, __m256d i, int n, __m256d j, double k) {
    a = _mm256_sub_pd(a, b); a = _mm256_add_pd(a, _mm256_mul_pd(c, d)); a = _mm256_sub_pd(a, _mm256_mul_pd(e, f)); a = _mm256_add_pd(a, _mm256_sub_pd(g, h));
    a = _mm256_add_pd(a, _mm256_mul_pd(i, j)); return _mm256_add_pd(a, _mm256_set_pd(k, n, 1, 2)); }
UI MY(f4)(UI a, UF b, SM c) { a.v = _mm256_add_epi32(a.v, _mm256_cvtps_epi32(b.v)); a.i[1] += (int)b.f; a.f[3] = _mm_cvtss_f32(_mm_add_ps(c.a, c.b)); return a; }
S1 MY(f5)(S3 a, int k, UH h) { S1 r; r.v = _mm256_mul_pd(a.a[0].v, _mm256_add_pd(h.v, _mm256_set1_pd(k))); return r; }
S2 MY(f6)(S2 a, __m256i k) { __m256i t = a.v[0]; a.v[0] = _mm256_xor_si256(a.v[1], k); a.v[1] = t; a.c++; return a; }
__m256i MY(f7)(int a, int b, int c, int d, int e, int f, int g, __m256i v, int h, __m256i w, double *p) { *p += h; return _mm256_add_epi32(_mm256_unpacklo_epi32(v, w), _mm256_set_epi32(a + b, c * d, e - f, g * h, a, b, c, d)); }
UF MY(f8)(UF b) { b.f = -b.f; return b; }
static double low(__m256d a) { return _mm256_cvtsd_f64(_mm256_hadd_pd(a, a)) + 3 * _mm_cvtsd_f64(_mm256_extractf128_pd(a, 1)); }
double MY(va)(int n, __m256d a, ...) { va_list l; double r = low(a); va_start(l, a);
    while (n--) { int k = va_arg(l, int); r = r * 3 + k; r += low(va_arg(l, __m256d)); r += va_arg(l, double); r += _mm_cvtsd_f64(_mm_castsi128_pd(_mm_add_epi64(va_arg(l, __m128i), _mm_set1_epi64x(1)))); }
    va_end(l); return r; }
long MY(al)(__m256i a) { __m256i t = a; extern long see(void *); return see(&t); }
static void put(const char *n, const void *p, int sz) { const unsigned char *b = p; printf("%s ", n); while (sz--) printf("%02x", *b++); printf("\n"); }
#define P(n, e) { __typeof__(e) z = e; put(n, &z, sizeof z); }
void MY(run)(void) {
    __m256i a = _mm256_set_epi32(1, 2, 3, 4, 5, 6, 7, 8), b = _mm256_set1_epi32(7); __m256 x = _mm256_set_ps(1, 2, 3, 4, 5, 6, 7, 8); __m128 y = _mm_set1_ps(0.5f); __m256d d[10]; int i; UI u; UF v; SM w; S1 s; S2 t; S3 q; UH h; double e = 1;
    __m128i m = _mm_set_epi32(9, 0x40100000, 7, 0x40200000);
    __m256i (*fp)(__m256i, __m256i) = ITS(f1);
    for (i = 0; i < 10; i++) d[i] = _mm256_set_pd(i + 0.5, 3 - i, i * i, 0.25);
    P("f1", ITS(f1)(a, b)) P("fp", fp(ITS(f1)(a, b), ITS(f1)(b, a))) P("f2", ITS(f2)(3, x, 1.5, y, 2.0f))
    P("f3", ITS(f3)(d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8], 11, d[9], 2.5))
    u.v = a; v.v = x; w.a = y; w.b = _mm_set1_ps(3); P("f4", ITS(f4)(u, v, w).v) q.a[0].v = d[4]; h.v = d[5]; P("f5", ITS(f5)(q, 3, h)) P("f8", ITS(f8)(v))
    t.v[0] = a; t.v[1] = b; t.c = 5; t = ITS(f6)(t, a); put("f6", &t, 65); P("f7", ITS(f7)(1, 2, 3, 4, 5, 6, 7, a, 8, b, &e)) P("e", e)
    P("va", ITS(va)(0, d[3])) P("va", ITS(va)(3, d[3], 1, d[4], 2.0, m, 3, d[5], 4.0, m, 5, d[6], 6.0, m)) P("al", ITS(al)(a))
    P("gl", _mm256_add_epi64(ITS(gl)[1], ITS(gl)[2])) P("gs", ITS(gs).v) P("sz", (int)(sizeof(S2) + 1000 * sizeof(struct Ta) + _Alignof(UI)))
}
#ifdef MAIN
long see(void *p) { return ((long)p & 31) + 100 * ((int *)p)[7]; }
void runa(void); void runb(void);
int main(void) { runa(); runb(); return 0; }
#endif
