/* Vectors of 32 bytes in registers: what may stay there and what may not; results in registers no field names. Output against gcc. docs/intrinsics.md */
#include <immintrin.h>
#include <setjmp.h>
#include <stdio.h>
#include <string.h>
#define NI __attribute__((noinline))
static unsigned char m[512]; static __m256i gv; static int calls; static jmp_buf jb;
NI void touch(void *p) { ((int *)p)[3] += 7; calls += ((long)p & 31) != 0; }
NI int scalar(int k) { calls++; return k * 3; }
NI double fp(double a) { return a * 0.5; }
NI __m128i strm(__m128i a, int n) { for (int i = 0; i < n; i++) a = _mm_avg_epu8(_mm_cmpistrm(_mm_loadu_si128((__m128i *)(m + i + 22)), _mm_hsubs_epi16(a, a), 0x69), a); return a; }
NI int stri(__m128i a, int n) { int s = 0; for (int i = 0; i < n; i++) s = s * 5 + _mm_cmpestri(a, 1 + (i & 7), _mm_loadu_si128((__m128i *)(m + i)), 16, 0) * (i + 1); return s; }
NI __m256i over_call(int n) { __m256i a = _mm256_loadu_si256((__m256i *)m), b = a; for (int i = 0; i < n; i++) { a = _mm256_add_epi32(a, _mm256_set1_epi32(scalar(i))); b = _mm256_xor_si256(b, a); } return _mm256_sub_epi8(a, b); }
NI __m256i addr(int n) { __m256i a = _mm256_set1_epi32(n); for (int i = 0; i < n; i++) { a = _mm256_slli_epi32(a, 1); if (i == 2) touch(&a); } touch(&a); return a; }
NI __m256i autovec(int n, int *p) {        /* a loop the compiler makes vectors of, between two uses of a value */
    __m256i a = _mm256_loadu_si256((__m256i *)m); a = _mm256_add_epi16(a, a); for (int i = 0; i < n; i++) p[i] = p[i] * 3 + 1; a = _mm256_add_epi16(a, _mm256_loadu_si256((__m256i *)p));
    for (int r = 0; r < 3; r++) { int s = 0; for (int i = 0; i < n; i++) s += p[i]; a = _mm256_xor_si256(a, _mm256_set1_epi32(s)); } return a; }
NI long find(int n, unsigned char c) { __m256i a = _mm256_set1_epi8(1); long i = 0; while (i < n && m[i] != c) i++; a = _mm256_add_epi8(a, _mm256_loadu_si256((__m256i *)m)); return i + _mm256_movemask_epi8(a); }
NI __m256i jumps(int n) { volatile int k = 0; __m256i a = _mm256_set1_epi32(n); if (setjmp(jb) < 3) { k++; longjmp(jb, k); } return _mm256_add_epi32(a, _mm256_set1_epi32(k)); }
NI __m256 mixed(const float *p, int n) { __m256 s = _mm256_setzero_ps(); double d = 0; for (int i = 0; i < n; i++) { s = _mm256_fmadd_ps(s, _mm256_set1_ps(.5f), _mm256_loadu_ps(p + i)); d += fp(p[i]); s = _mm256_add_ps(s, _mm256_castps128_ps256(_mm_set_ss(0))); s = _mm256_blend_ps(s, _mm256_set1_ps((float)d), 0xF0); } return s; }
NI __m256i zext(__m128i a, int n) { __m256i r = _mm256_set1_epi32(-1); for (int i = 0; i < n; i++) { r = _mm256_or_si256(_mm256_slli_epi32(r, 1), _mm256_zextsi128_si256(a)); a = _mm256_extracti128_si256(r, 1); } return r; }
NI __m256i halves(int n) { union { __m256i w; __m128i h[2]; int i[8]; } u; u.w = _mm256_loadu_si256((__m256i *)m); for (int i = 0; i < n; i++) { u.h[1] = _mm_add_epi32(u.h[1], u.h[0]); u.w = _mm256_slli_epi16(u.w, 1); u.i[i & 7] ^= i; } return u.w; }
NI __m256d fma(__m256d a, __m256d b, __m256d c, int n) { for (int i = 0; i < n; i++) { __m256d t = _mm256_fmadd_pd(a, b, c); c = _mm256_fnmadd_pd(a, t, c); b = _mm256_fmsub_pd(b, _mm256_set1_pd(.25), t); a = _mm256_fmadd_pd(a, _mm256_set1_pd(.5), a); } return _mm256_add_pd(_mm256_add_pd(a, b), c); }
NI __m256i many(int n) { __m256i v[20], s = _mm256_setzero_si256(); for (int i = 0; i < 20; i++) v[i] = _mm256_loadu_si256((__m256i *)(m + i)); __m256i a = v[0], b = v[1], c = v[2], d = v[3], e = v[4], f = v[5], g = v[6], h = v[7], i = v[8], j = v[9], k = v[10], l = v[11], o = v[12], p = v[13], q = v[14], r = v[15], t = v[16];
    while (n--) { a = _mm256_add_epi8(a, b); b = _mm256_xor_si256(b, c); c = _mm256_add_epi8(c, d); d = _mm256_xor_si256(d, e); e = _mm256_add_epi8(e, f); f = _mm256_xor_si256(f, g); g = _mm256_add_epi8(g, h); h = _mm256_xor_si256(h, i); i = _mm256_add_epi8(i, j); j = _mm256_xor_si256(j, k);
        k = _mm256_add_epi8(k, l); l = _mm256_xor_si256(l, o); o = _mm256_add_epi8(o, p); p = _mm256_xor_si256(p, q); q = _mm256_add_epi8(q, r); r = _mm256_xor_si256(r, t); t = _mm256_add_epi8(t, a); s = _mm256_add_epi8(s, _mm256_xor_si256(a, t)); }
    return _mm256_add_epi8(s, _mm256_xor_si256(_mm256_xor_si256(h, q), _mm256_xor_si256(l, e))); }
static void show(const char *n, const void *p, int sz) { const unsigned char *b = p; printf("%s ", n); while (sz--) printf("%02x", *b++); printf("\n"); }
#define S(n, e) { __typeof__(e) z = e; show(n, &z, sizeof z); }
int main(void) {
    for (int r = 0; r < 4; r++) { int n = r * 5, p[64]; float f[40];
        for (int i = 0; i < 512; i++) m[i] = (unsigned char)(i * 37 + r * (i >> 3)); for (int i = 0; i < 64; i++) p[i] = m[i] - 100; for (int i = 0; i < 40; i++) f[i] = (m[i] & 15) * .25f;
        S("strm", strm(_mm_loadu_si128((__m128i *)m), n)) S("stri", stri(_mm_loadu_si128((__m128i *)(m + 9)), n)) S("call", over_call(n)) S("addr", addr(n)) S("autovec", autovec(n * 4, p)) S("find", find(300, 200)) S("jumps", jumps(n))
        S("mixed", mixed(f, n)) S("zext", zext(_mm_loadu_si128((__m128i *)m), n)) S("halves", halves(n)) S("many", many(n)) S("fma", fma(_mm256_set_pd(1, 2, 3, 4), _mm256_set1_pd(.3), _mm256_set_pd(.1, .2, .3, .4), n)) }
    printf("calls %d\n", calls); return 0; }
