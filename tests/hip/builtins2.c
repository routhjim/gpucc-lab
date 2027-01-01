/* The builtins of src/gpu_builtins.cuh: the output must be that of gcc. */
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static double D[] = { 0.0, -0.0, 1.5, -2.5, 1e-310, 1e308, INFINITY, -INFINITY, NAN, -3, 0x1p-1022, 7e-320 };
static float F[] = { 0.0f, -0.0f, 1.5f, -2.5f, 1e-40f, 1e38f, INFINITY, -INFINITY, NAN, -3, 0x1p-126f, 3e-45f };
static long double L[] = { 0.0L, -0.0L, 1.5L, -2.5L, 1e-4940L, 1e4000L, INFINITY, -INFINITY, NAN, -3, 0x1p-16382L, 4e-4951L };
#define N 12
#define CLS(x) (__builtin_isnormal(x) * 1 + !!__builtin_isnan(x) * 8 + !!__builtin_isinf(x) * 16 + !!__builtin_isfinite(x) * 32 + !!__builtin_signbit(x) * 64 + __builtin_fpclassify(1, 2, 3, 4, 5, x) * 1000)
#define CMP(x, y) (__builtin_isgreater(x, y) + 2 * __builtin_isgreaterequal(x, y) + 4 * __builtin_isless(x, y) + 8 * __builtin_islessequal(x, y) + 16 * __builtin_islessgreater(x, y) + 32 * __builtin_isunordered(x, y))
/* static initialisers */
static double sd[] = { __builtin_copysign(1.5, -0.0), __builtin_copysign(-2, 1.0), __builtin_fabs(-1.25), sqrt(2.0), round(2.5), ldexp(0.75, 5), fdim(5.0, 3.5), __builtin_huge_val(), scalbn(3.0, -1000) };
static long double sl[] = { sqrtl(2.0L), floorl(-2.5L), ceill(2.1L), truncl(-2.9L), roundl(-2.5L), fabsl(-0.1L), __builtin_copysignl(3, -1), __builtin_ldexpl(1.1L, 100), __builtin_infl(), fmaxl(1, 2.5L), fdiml(1.5L, 0.1L), sqrtl(1e-4940L) };
static float sf[] = { __builtin_copysignf(2, -1), __builtin_fabsf(-0.1f), sqrtf(3.0f), __builtin_huge_valf(), roundf(0.5f), floorf(-0.5f) };
static int si[] = { __builtin_isless(1.0, 2.0), __builtin_isgreater(1, 2.0f), __builtin_isunordered(0.0 / 0.0, 1), __builtin_islessgreater(1.0, 1.0), __builtin_isnormal(1e-310), __builtin_fpclassify(1, 2, 3, 4, 5, 1e-310), __builtin_fpclassify(1, 2, 3, 4, 5, 0.0f),
    __builtin_parity(7), __builtin_parityll(3ull << 40), __builtin_clrsb(5), __builtin_clrsb(-1), __builtin_clrsbll(1), __builtin_classify_type(1.0), __builtin_classify_type(3), __builtin_signbit(-1.0) != 0 };
enum { E1 = __builtin_parity(1), E2 = __builtin_clrsb(0), E3 = __builtin_classify_type((char *)0) };
static char arr[__builtin_clrsbl(0)];
struct S { int a; };
union U { int a; };
static int va(char *b, size_t n, const char *f, ...) { va_list ap; va_start(ap, f); int r = __builtin_vsnprintf(b, n, f, ap); va_end(ap); return r; }
static int evals; static int ev(int x) { evals++; return x; }
static double deval(double x) { evals++; return x; }
int main(void) {
    for (int i = 0; i < N; i++) {
        printf("%d: %d %d %d", i, CLS(D[i]), CLS(F[i]), CLS(L[i]));
        for (int j = 0; j < N; j++) printf(" %d/%d/%d/%d", CMP(D[i], D[j]), CMP(F[i], F[j]), CMP(L[i], L[j]), CMP(D[i], j));
        for (int j = 0; j < 4; j++) printf(" %a %a %La", __builtin_copysign(D[i], D[j]), __builtin_copysignf(F[i], F[j]), __builtin_copysignl(i == 8 ? 1 : L[i], L[j]));
        printf("\n");
    }
    for (unsigned i = 0; i < sizeof sd / 8; i++) printf("%a ", sd[i]); printf("\n");
    for (unsigned i = 0; i < sizeof sl / 16; i++) printf("%La ", sl[i]); printf("\n");
    for (unsigned i = 0; i < sizeof sf / 4; i++) printf("%a ", sf[i]); printf("\n");
    for (unsigned i = 0; i < sizeof si / 4; i++) printf("%d ", si[i]); printf("%d %d %d %zu\n", E1, E2, E3, sizeof arr);
    long v[] = { 0, 1, -1, 255, -256, 0x7fffffff, -0x7fffffffl - 1, 0x123456789abcdefl, -0x123456789abcdefl, 1l << 62 };
    for (int i = 0; i < 10; i++) printf("%d %d %d %d %d %d | ", __builtin_parity(v[i]), __builtin_parityl(v[i]), __builtin_parityll(v[i]), __builtin_clrsb(v[i]), __builtin_clrsbl(v[i]), __builtin_clrsbll(v[i])); printf("\n");
    /* the library by its builtin names, with arguments that have to be converted */
    char b[200], c[200]; int n = 3;
    printf("%g %g %g %La %g\n", __builtin_pow(n, 2), __builtin_sin(1), (double)__builtin_sqrtf(n), __builtin_powl(n, n), __builtin_fma(n, n, 1));
    printf("%g %g %ld %d %g %g\n", __builtin_ldexp(1, 4), __builtin_scalbn(1.5f, -1), __builtin_lrint(2.5), __builtin_ilogb(1000), __builtin_powi(2, 10), (double)__builtin_powif(1.5f, 2)); printf("%Lg\n", __builtin_powil(3, 4));
    int ex; double ip; double fr = __builtin_frexp(20, &ex); printf("%g %d ", fr, ex); fr = __builtin_modf(3.75, &ip); printf("%g %g %g %g %g\n", fr, ip, __builtin_fmin(1, 2), __builtin_floor(-1.5), (double)__builtin_ceilf(1.2f));
    __builtin_strcpy(b, "hello"); __builtin_strcat(b, " world"); __builtin_memset(c, 'x', 5); c[5] = 0; printf("%s %s %zu %d %d\n", b, c, __builtin_strlen(b), __builtin_strcmp(b, c) < 0, __builtin_strncmp(b, "help", 3));
    printf("%s %s %zu %zu %s\n", __builtin_strchr(b, 'w'), __builtin_strrchr(b, 'l'), __builtin_strspn(b, "hel"), __builtin_strcspn(b, "w"), __builtin_strstr(b, "lo")); printf("%d %ld %lld\n", __builtin_abs(-4), __builtin_labs(-5), __builtin_llabs(-6));
    printf("%d %td\n", va(c, sizeof c, "%d-%s-%.2f", 5, "abc", 2.5), (char *)__builtin_mempcpy(c + 20, b, 6) - c); puts(c); printf("%td\n", __builtin_stpcpy(c, "xyz") - c); __builtin_printf("%s %d\n", "printf", 7); __builtin_puts("puts"); __builtin_putchar('c'); __builtin_putchar('\n');
    __builtin___memcpy_chk(c, b, 6, __builtin_object_size(c, 0)); printf("%s\n", c); __builtin___sprintf_chk(c, 0, __builtin_object_size(c, 1), "%d!", 42); printf("%s\n", c); __builtin___snprintf_chk(c, 10, 0, 100, "%s", "abcdefghijklmnop"); puts(c);
    char *m = __builtin_malloc(10), *k = __builtin_calloc(n, 4); m[0] = 1; printf("%d\n", m[0] + k[11]); __builtin_free(m); __builtin_free(k); printf("%d %d %d\n", !!__builtin_isdigit('4'), __builtin_toupper('a'), !!__builtin_isalpha('4'));
    /* overflow with types in the name */
    int ir; long lr; unsigned ur; unsigned long ulr; long long llr;
#define OV(f, a, b, r) do { int o = f(a, b, &r); printf("%d %ld ", o, (long)r); } while (0)
    OV(__builtin_sadd_overflow, 2147483647, n, ir); OV(__builtin_smull_overflow, 1l << 40, 1 << 20, lr); OV(__builtin_usub_overflow, 2, n, ur); OV(__builtin_umull_overflow, -1ul, 2, ulr); OV(__builtin_ssubll_overflow, 5, n, llr);
    printf("%d %d %d\n", __builtin_add_overflow_p(100, 100, (char)0), __builtin_mul_overflow_p(n, n, 0), __builtin_sub_overflow_p(1u, 2u, 0u));
    /* and the rest */
    struct S s = { 1 }; union U u = { 2 }; printf("%d %d %d %d %d %d %d\n", __builtin_classify_type(n), __builtin_classify_type(1.5L), __builtin_classify_type(&n), __builtin_classify_type(s), __builtin_classify_type(u), __builtin_classify_type(b), __builtin_classify_type(v[0] + 1.0f));
    printf("%ld %d %d\n", __builtin_expect_with_probability(n == 3, 1, 0.9), (int)__builtin_speculation_safe_value(n), evals); __builtin___clear_cache(b, b + 1);
    char *al = __builtin_alloca_with_align(ev(100), 512); printf("%d %d\n", (int)((uintptr_t)al % 64), evals); memset(al, 1, 100);
    int il = __builtin_isless(deval(1), deval(2)); printf("%d %d\n", il, evals); typeof(__builtin_sqrtf(1)) tf = 1.1; typeof(__builtin_isless(1.0, 2.0)) ti = 1.9; typeof(__builtin_copysignl(1, 2)) tl = 0.1L; printf("%a %d %La %zu %zu\n", tf, ti, tl, sizeof(__builtin_parityl(3)), sizeof(__builtin_bswap16(3)));
    printf("%d%d%d%d%d%d\n", isgreater(1.0, 2.0), isless(1.0f, 2.0), isunordered(NAN, 1), isnormal(1.0L), fpclassify(0.0) == FP_ZERO, signbit(-1.0f) != 0); if (__builtin_isnormal(D[2]) && !__builtin_isless(D[3], D[8])) puts("ok");
    printf("%a %a %La\n", __builtin_inff(), __builtin_huge_val(), __builtin_huge_vall()); double sn = __builtin_nans(""); uint64_t bits; memcpy(&bits, &sn, 8); printf("%llx ", (unsigned long long)bits); { static double ns[] = { __builtin_nan("0x12"), __builtin_nan("17") }; static float nf = __builtin_nanf("5"); double nd = __builtin_nan("012"); float nn = __builtin_nanf("0x55"); unsigned x; memcpy(&bits, ns, 8); printf("%llx ", (unsigned long long)bits); memcpy(&bits, ns + 1, 8); printf("%llx ", (unsigned long long)bits); memcpy(&bits, &nd, 8); printf("%llx ", (unsigned long long)bits); memcpy(&x, &nf, 4); printf("%x ", x); memcpy(&x, &nn, 4); printf("%x\n", x); }
    return 0;
}
