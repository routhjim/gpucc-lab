/* Vector types across files, one compiled by gpucc, the other by gcc, both ways (tests/hip/mm_abi.sh). SIDE is a or b. */
#include <emmintrin.h>
#include <stdio.h>
#include <string.h>
#define CAT2(a, b) a##b
#define CAT(a, b) CAT2(a, b)
#define MY(n) CAT(n, SIDE)
#define ITS(n) CAT(n, OTHER)
typedef union { __m128i v; float f[4]; int i[4]; } UI;
typedef union { __m128 v; float f[4]; } UF;
typedef union { __m128 v; double d[2]; int i; } UM;
typedef struct { __m128d v; } S1;
typedef struct { __m128i v[2]; char c; } S2;
struct Ta { char c; __m128 v; }; struct Tb { char c; __m128 v; };
#define DECL(s) \
 __m128i CAT(f1, s)(__m128i a, __m128i b); __m128 CAT(f2, s)(int n, __m128 a, double d, __m128 b, float f); \
 __m128d CAT(f3, s)(__m128d a, __m128d b, __m128d c, __m128d d, __m128d e, __m128d f, __m128d g, __m128d h, __m128d i, int n, __m128d j, double k); \
 UI CAT(f4, s)(UI a, UF b, UM c); S1 CAT(f5, s)(S1 a, int k); S2 CAT(f6, s)(S2 a, __m128i k); __m128i CAT(f7, s)(int a, int b, int c, int d, int e, int f, int g, __m128i v, int h, __m128i w); UF CAT(f8, s)(UF b); \
 extern __m128i CAT(gl, s)[3]; extern struct CAT(T, s) CAT(gs, s);
DECL(a)
DECL(b)
__m128i MY(gl)[3] = {{1, 2}, {3, 4}, {-5, 6}};
struct CAT(T, SIDE) MY(gs) = {'x', {1, 2, 3, 4}};
__m128i MY(f1)(__m128i a, __m128i b) { return _mm_sub_epi32(_mm_slli_epi32(a, 1), b); }
__m128 MY(f2)(int n, __m128 a, double d, __m128 b, float f) { return _mm_add_ps(_mm_mul_ps(a, _mm_set1_ps((float)d * n)), _mm_sub_ps(b, _mm_set_ss(f))); }
__m128d MY(f3)(__m128d a, __m128d b, __m128d c, __m128d d, __m128d e, __m128d f, __m128d g, __m128d h, __m128d i, int n, __m128d j, double k) {
    a = _mm_sub_pd(a, b); a = _mm_add_pd(a, _mm_mul_pd(c, d)); a = _mm_sub_pd(a, _mm_mul_pd(e, f)); a = _mm_add_pd(a, _mm_sub_pd(g, h)); a = _mm_add_pd(a, _mm_mul_pd(i, j)); return _mm_add_pd(a, _mm_set_pd(k, n)); }
UI MY(f4)(UI a, UF b, UM c) { a.v = _mm_add_epi32(a.v, _mm_cvtps_epi32(b.v)); a.i[1] += c.i; a.f[3] = (float)c.d[1]; return a; }
S1 MY(f5)(S1 a, int k) { a.v = _mm_mul_pd(a.v, _mm_set1_pd(k)); return a; }
S2 MY(f6)(S2 a, __m128i k) { __m128i t = a.v[0]; a.v[0] = _mm_xor_si128(a.v[1], k); a.v[1] = t; a.c++; return a; }
__m128i MY(f7)(int a, int b, int c, int d, int e, int f, int g, __m128i v, int h, __m128i w) { return _mm_add_epi32(_mm_unpacklo_epi32(v, w), _mm_set_epi32(a + b, c * d, e - f, g * h)); }
UF MY(f8)(UF b) { b.f[2] = -b.f[1]; return b; }
static void put(const char *n, const void *p, int sz) { const unsigned char *b = p; printf("%s ", n); while (sz--) printf("%02x", *b++); printf("\n"); }
#define P(n, e) { __typeof__(e) z = e; put(n, &z, sizeof z); }
void MY(run)(void) {
    __m128i a = _mm_set_epi32(1, 2, 3, 4), b = _mm_set1_epi32(7); __m128 x = _mm_set_ps(1, 2, 3, 4), y = _mm_set1_ps(0.5f); __m128d d[10]; int i; UI u; UF v; UM w; S1 s; S2 t;
    __m128i (*fp)(__m128i, __m128i) = ITS(f1);
    for (i = 0; i < 10; i++) d[i] = _mm_set_pd(i + 0.5, 3 - i);
    P("f1", ITS(f1)(a, b)) P("fp", fp(ITS(f1)(a, b), ITS(f1)(b, a))) P("f2", ITS(f2)(3, x, 1.5, y, 2.0f))
    P("f3", ITS(f3)(d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8], 11, d[9], 2.5))
    u.v = a; v.v = x; w.v = y; w.d[0] = 3; w.i = 9; P("f4", ITS(f4)(u, v, w).v) s.v = d[4]; P("f5", ITS(f5)(s, 3)) P("f8", ITS(f8)(v))
    t.v[0] = a; t.v[1] = b; t.c = 5; t = ITS(f6)(t, a); put("f6", &t, 33); P("f7", ITS(f7)(1, 2, 3, 4, 5, 6, 7, a, 8, b))
    P("gl", _mm_add_epi64(ITS(gl)[1], ITS(gl)[2])) P("gs", ITS(gs).v) P("sz", (int)(sizeof(S2) + 1000 * sizeof(struct Ta) + _Alignof(UI)))
}
#ifdef MAIN
void runa(void); void runb(void);
int main(void) { runa(); runb(); return 0; }
#endif
