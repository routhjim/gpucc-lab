/* Loops with AVX2, FMA and BMI intrinsics: mm_kernels32 <number> <rounds> runs one of them. docs/intrinsics.md */
#include <immintrin.h>
#include <stdio.h>
#include <stdlib.h>
#define N 4096
static float fa[N] __attribute__((aligned(64))), fb[N] __attribute__((aligned(64)));
static double da[N] __attribute__((aligned(64))), db[N] __attribute__((aligned(64)));
static int ia[N] __attribute__((aligned(64))), ib[N] __attribute__((aligned(64)));
static unsigned char ca[N * 4 + 64] __attribute__((aligned(64))), cb[N * 4 + 64] __attribute__((aligned(64)));
#define K __attribute__((noinline)) static
K double dot(void) {            /* 4 sums of fused products */
    __m256d s0 = _mm256_setzero_pd(), s1 = s0, s2 = s0, s3 = s0; double r[4]; int i;
    for (i = 0; i < N; i += 16) { s0 = _mm256_fmadd_pd(_mm256_load_pd(da + i), _mm256_load_pd(db + i), s0); s1 = _mm256_fmadd_pd(_mm256_load_pd(da + i + 4), _mm256_load_pd(db + i + 4), s1);
        s2 = _mm256_fmadd_pd(_mm256_load_pd(da + i + 8), _mm256_load_pd(db + i + 8), s2); s3 = _mm256_fmadd_pd(_mm256_load_pd(da + i + 12), _mm256_load_pd(db + i + 12), s3); }
    _mm256_storeu_pd(r, _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3))); return r[0] + r[1] + r[2] + r[3]; }
K double saxpy(float k) { __m256 f = _mm256_set1_ps(k); int i; for (i = 0; i < N; i += 8) _mm256_storeu_ps(fa + i, _mm256_fmadd_ps(f, _mm256_loadu_ps(fb + i), _mm256_loadu_ps(fa + i))); return fa[5]; }
K double find(unsigned char c) { __m256i v = _mm256_set1_epi8(c); const unsigned char *p = ca; for (;; p += 32) { unsigned m = _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)p), v)); if (m) return p - ca + _tzcnt_u32(m); } }
K double hist(void) {           /* population count by a table */
    const __m256i t = _mm256_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4), lo = _mm256_set1_epi8(15); __m256i s = _mm256_setzero_si256(); int i;
    for (i = 0; i < N * 4; i += 32) { __m256i v = _mm256_loadu_si256((const __m256i *)(ca + i)), a = _mm256_shuffle_epi8(t, _mm256_and_si256(v, lo)), b = _mm256_shuffle_epi8(t, _mm256_and_si256(_mm256_srli_epi16(v, 4), lo));
        s = _mm256_add_epi64(s, _mm256_sad_epu8(_mm256_add_epi8(a, b), _mm256_setzero_si256())); }
    return _mm256_extract_epi64(s, 0) + _mm256_extract_epi64(s, 1) + _mm256_extract_epi64(s, 2) + _mm256_extract_epi64(s, 3); }
K double gray(void) {           /* bytes to 16 bits, weighted, back */
    int i; const __m256i w = _mm256_set1_epi16(77), r = _mm256_set1_epi16(128);
    for (i = 0; i < N * 4; i += 16) { __m256i a = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(ca + i))), b = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(cb + i)));
        a = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_mullo_epi16(a, w), _mm256_mullo_epi16(b, w)), r), 8);
        _mm_storeu_si128((__m128i *)(cb + i), _mm_packus_epi16(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1))); }
    return cb[77]; }
K double mandel(void) {         /* a loop with a comparison and a mask */
    __m256 cr = _mm256_setr_ps(-2, -1.5f, -1, -.5f, 0, .25f, .5f, 1), ci = _mm256_set1_ps(.3f), x = _mm256_setzero_ps(), y = x, four = _mm256_set1_ps(4); __m256i n = _mm256_setzero_si256(); int i, r[8];
    for (i = 0; i < 1000; i++) { __m256 x2 = _mm256_mul_ps(x, x), y2 = _mm256_mul_ps(y, y), m = _mm256_cmp_ps(_mm256_add_ps(x2, y2), four, _CMP_LT_OQ); if (!_mm256_movemask_ps(m)) break;
        n = _mm256_sub_epi32(n, _mm256_castps_si256(m)); y = _mm256_fmadd_ps(_mm256_add_ps(x, x), y, ci); x = _mm256_add_ps(_mm256_sub_ps(x2, y2), cr); }
    _mm256_storeu_si256((__m256i *)r, n); return r[0] + r[1] + r[2] + r[3] + r[4] + r[5] + r[6] + r[7]; }
K double mat(void) {            /* 4 x 4 matrices */
    int k, i; for (k = 0; k + 16 <= N; k += 16) { __m256d r0 = _mm256_load_pd(db + k), r1 = _mm256_load_pd(db + k + 4), r2 = _mm256_load_pd(db + k + 8), r3 = _mm256_load_pd(db + k + 12);
        for (i = 0; i < 4; i++) { __m256d t = _mm256_mul_pd(_mm256_broadcast_sd(da + k + 4 * i), r0); t = _mm256_fmadd_pd(_mm256_broadcast_sd(da + k + 4 * i + 1), r1, t);
            t = _mm256_fmadd_pd(_mm256_broadcast_sd(da + k + 4 * i + 2), r2, t); t = _mm256_fmadd_pd(_mm256_broadcast_sd(da + k + 4 * i + 3), r3, t); _mm256_store_pd((double *)cb + 4 * i, t); } }
    return ((double *)cb)[6]; }
K double chacha(void) {         /* 32-byte lanes, rotations by shuffles and shifts */
    __m256i a = _mm256_set1_epi32(1), b = _mm256_set1_epi32(2), c = _mm256_set1_epi32(3), d = _mm256_set1_epi32(4); int i;
    const __m256i r16 = _mm256_setr_epi8(2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13, 2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13);
    for (i = 0; i < 1000; i++) { a = _mm256_add_epi32(a, b); d = _mm256_shuffle_epi8(_mm256_xor_si256(d, a), r16); c = _mm256_add_epi32(c, d); b = _mm256_xor_si256(b, c);
        b = _mm256_or_si256(_mm256_slli_epi32(b, 12), _mm256_srli_epi32(b, 20)); b = _mm256_shuffle_epi32(b, 0x39); c = _mm256_shuffle_epi32(c, 0x4E); d = _mm256_shuffle_epi32(d, 0x93); }
    return _mm256_cvtsi256_si32(_mm256_xor_si256(a, _mm256_xor_si256(b, _mm256_xor_si256(c, d)))); }
K double bits(void) { unsigned long long s = 0, x; int i; for (i = 0; i < N; i++) { x = (unsigned long long)ia[i] * 0x9E3779B97F4A7C15ull; s += _pext_u64(x, 0x00ff00ff00ff00ffull) ^ _bzhi_u64(x, i & 63); s = _mm_crc32_u64(s, _blsr_u64(x)) + _lzcnt_u64(x | 1); } return (double)s; }
int main(int c, char **v) {
    int k = atoi(v[1]), n = atoi(v[2]), i; double s = 0;
    for (i = 0; i < N; i++) { fa[i] = i % 7; fb[i] = i % 5; da[i] = i % 11; db[i] = i % 3; ia[i] = i * 37; ib[i] = i; }
    for (i = 0; i < N * 4; i++) { ca[i] = i % 251; cb[i] = i % 7; } ca[N * 4 + 3] = 255;
    while (n--) switch (k) { case 0: s += dot(); break; case 1: s += saxpy(n & 1 ? .5f : -.5f); break; case 2: s += find(255); break; case 3: s += hist(); break; case 4: s += gray(); break;
        case 5: s += mandel(); break; case 6: s += mat(); break; case 7: s += chacha(); break; default: s += bits(); }
    printf("%.17g\n", s); return 0; }
