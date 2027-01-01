/* Vectors that may stay in registers from one statement to the next, and look-alikes that may not (src/gpu_ir_xslot.cuh, gpu_ir_xvec.cuh) */
#include <smmintrin.h>
#include <setjmp.h>
#include <stdio.h>
#include <string.h>
#define NI __attribute__((noinline))
typedef union { __m128i v; int i[4]; long long q[2]; unsigned char b[16]; double d[2]; } U;
typedef struct { int k; __m128i a; float f; __m128 b; } S;
static unsigned char m[256]; static __m128i gv; static int calls;
static void show(const char *n, __m128i v) { unsigned char b[16]; _mm_storeu_si128((__m128i *)b, v); printf("%s ", n); for (int i = 0; i < 16; i++) printf("%02x", b[i]); printf("\n"); }
NI void touch(__m128i *p) { calls++; *p = _mm_add_epi8(*p, _mm_set1_epi8(1)); }
NI int plain(int x) { calls++; return x * 3 + 1; }
NI __m128i over_call(int n) { __m128i s = _mm_loadu_si128((__m128i *)m), t = s; for (int i = 0; i < n; i++) { s = _mm_add_epi32(s, _mm_set1_epi32(plain(i))); t = _mm_xor_si128(t, s); } return _mm_sub_epi32(s, t); }
NI __m128i addr_late(int n) { __m128i s = _mm_loadu_si128((__m128i *)(m + 3)); for (int i = 0; i < n; i++) s = _mm_add_epi16(s, _mm_loadu_si128((__m128i *)(m + i))); touch(&s); return _mm_add_epi8(s, s); }
NI __m128i addr_loop(int n) { __m128i s = _mm_setzero_si128(); for (int i = 0; i < n; i++) { s = _mm_add_epi32(s, _mm_set1_epi32(i)); if (i & 1) touch(&s); } return s; }
NI int pun(int n) { U u; u.v = _mm_loadu_si128((__m128i *)m); int r = 0; for (int i = 0; i < n; i++) { u.v = _mm_add_epi32(u.v, _mm_set1_epi32(5)); r += u.i[i & 3]; u.b[i & 15] = (unsigned char)r; u.v = _mm_slli_epi32(u.v, 1); } return r ^ (int)u.q[1]; }
NI __m128i part(int n) { U u; u.v = _mm_setzero_si128(); for (int i = 0; i < n; i++) { u.q[0] = i * 77ll; u.v = _mm_add_epi64(u.v, _mm_loadu_si128((__m128i *)(m + i))); u.i[3] += 9; } return u.v; }
NI __m128i vol(int n) { volatile __m128i v = _mm_set1_epi32(3); __m128i s = v; for (int i = 0; i < n; i++) { s = _mm_add_epi32(s, v); v = s; } return v; }
NI __m128i order(unsigned char *p, int n) { __m128i a, r = _mm_setzero_si128(); for (int i = 0; i < n; i++) { a = _mm_loadu_si128((__m128i *)(p + i)); p[i + 2] ^= 0x55; r = _mm_add_epi8(r, _mm_xor_si128(a, r)); _mm_storeu_si128((__m128i *)(p + i + 1), a); r = _mm_sub_epi8(r, a); } return r; }
NI __m128i swap(int n) { __m128i a = _mm_loadu_si128((__m128i *)m), b = _mm_loadu_si128((__m128i *)(m + 16)), c = b; while (n--) { __m128i t = a; a = b; b = _mm_add_epi32(c, t); c = t; } return _mm_xor_si128(a, _mm_slli_epi32(b, 3)); }
NI __m128i maybe(int n, int k) { __m128i r; if (k) r = _mm_set1_epi32(k); for (int i = 0; i < n; i++) { if (i == 0 && !k) r = _mm_set1_epi32(9); r = _mm_mullo_epi32(r, _mm_set1_epi32(i | 1)); } return r; }
NI S fill(S s, __m128i x, int n) { for (int i = 0; i < n; i++) { s.a = _mm_add_epi32(s.a, x); s.b = _mm_add_ps(s.b, _mm_cvtepi32_ps(s.a)); s.k += _mm_movemask_ps(s.b); s.f += 0.5f; } return s; }
NI __m128i many(int n) { __m128i v[3], a0 = _mm_loadu_si128((__m128i *)m), a1 = _mm_add_epi32(a0, a0), a2 = _mm_add_epi32(a1, a0), a3 = _mm_add_epi32(a2, a0), a4 = _mm_add_epi32(a3, a0), a5 = _mm_add_epi32(a4, a0), a6 = _mm_add_epi32(a5, a0), a7 = _mm_add_epi32(a6, a0), a8 = _mm_add_epi32(a7, a0), a9 = _mm_add_epi32(a8, a0), b0 = a3, b1 = a4, b2 = a5, b3 = a6, b4 = a7, b5 = a8, b6 = a9, b7 = a0;
  for (int i = 0; i < n; i++) { a0 = _mm_xor_si128(a0, b7); a1 = _mm_add_epi32(a1, b6); a2 = _mm_xor_si128(a2, b5); a3 = _mm_add_epi32(a3, b4); a4 = _mm_xor_si128(a4, b3); a5 = _mm_add_epi32(a5, b2); a6 = _mm_xor_si128(a6, b1); a7 = _mm_add_epi32(a7, b0); a8 = _mm_xor_si128(a8, a0); a9 = _mm_add_epi32(a9, a1);
    b0 = _mm_slli_epi32(a2, 1); b1 = _mm_srli_epi32(a3, 1); b2 = a4; b3 = a5; b4 = a6; b5 = a7; b6 = a8; b7 = a9; v[i % 3] = b0; }
  return _mm_add_epi32(_mm_add_epi32(_mm_add_epi32(a0, b1), _mm_add_epi32(v[0], v[1])), _mm_add_epi32(v[2], b7)); }
NI double mixed(const double *p, int n) { double s = 1; __m128d t = _mm_set1_pd(0.5); for (int i = 0; i + 1 < n; i += 2) { t = _mm_add_pd(t, _mm_loadu_pd(p + i)); s += _mm_cvtsd_f64(t) * p[i]; t = _mm_mul_sd(t, _mm_set_sd(s > 9 ? 0.25 : 2)); } return s + _mm_cvtsd_f64(_mm_unpackhi_pd(t, t)); }
NI int consts(const int *p, int n) { int r = 0; for (int i = 0; i < n; i++) { __m128i x = _mm_add_epi32(_mm_set1_epi32(p[i]), _mm_setr_epi32(1, 2, 3, 4)); x = _mm_and_si128(x, _mm_set1_epi32(0xFFFF)); r += _mm_cvtsi128_si32(_mm_shuffle_epi32(x, 0xE4 - 0xE4 + 3)) + (i & 1 ? plain(1) : 0); } return r; }
static jmp_buf jb;
NI __m128i jumps(int n) { volatile int k = 0; __m128i a = _mm_set1_epi32(n); if (setjmp(jb) < 3) { k++; longjmp(jb, k); } return _mm_add_epi32(a, _mm_set1_epi32(k)); }
NI __m128i global(int n) { for (int i = 0; i < n; i++) { gv = _mm_add_epi32(gv, _mm_set1_epi32(1)); if (i == 3) touch(&gv); } return gv; }
NI int elem(int n) { __m128i v = _mm_loadu_si128((__m128i *)m); int s = 0; for (int i = 0; i < n; i++) { v[i & 1] += i; s += (int)v[(i >> 1) & 1]; v = _mm_add_epi8(v, v); } return s; }
int main(void) {
  for (int r = 0; r < 4; r++) {
    for (int i = 0; i < 256; i++) m[i] = (unsigned char)(i * 37 + r); gv = _mm_setzero_si128();
    int n = r * 5; double p[20]; for (int i = 0; i < 20; i++) p[i] = (m[i] & 15) * 0.25;
    show("over_call", over_call(n)); show("addr_late", addr_late(n)); show("addr_loop", addr_loop(n)); printf("pun %d\n", pun(n)); show("part", part(n)); show("vol", vol(n)); show("order", order(m, n)); show("swap", swap(n));
    show("maybe", maybe(n, 0 + (n == 0))); S s; memset(&s, 0, sizeof s); s.b = _mm_set1_ps(-3); s = fill(s, _mm_loadu_si128((__m128i *)p), n); show("fill", s.a); show("fill", _mm_castps_si128(s.b)); printf("%d %g\n", s.k, s.f);
    show("many", many(n + 3)); printf("mixed %.17g\n", mixed(p, n)); printf("consts %d\n", consts((int *)m, n)); show("jumps", jumps(n)); show("global", global(n)); printf("elem %d\n", elem(n)); }
  printf("calls %d\n", calls); return 0;
}
