/* long double (docs/longdouble.md): prints the 10 bytes of every result; the output must be that of gcc. With -DPART=1 and
   -DPART=2 the two halves of a program of two objects: gate_longdouble.sh mixes those of gcc and gpucc. */
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#ifndef PART
#define PART 3
#endif
typedef long double ld;
struct one { ld v; }; struct two { ld a, b; }; struct mix { int i; ld v; char c; }; union u { ld v; int i; }; struct arr1 { ld v[1]; }; struct nest { struct one o; };
ld add(ld a, ld b); ld many(int i, ld a, double d, ld b, int j, int k, int l, int m, int n, ld c, int o, float f);
struct one r1(ld x); struct two r2(ld x, ld y); struct mix r3(struct mix m, ld x); union u r4(ld x); struct arr1 r5(ld x); struct nest r6(struct nest n);
ld va(int n, ...); void dump(const char *s, ld x); ld pass(struct one o, int i, struct two t); double todouble(ld x); unsigned long long toull(ld x);

#if PART & 1
ld add(ld a, ld b) { return a + b; }
ld many(int i, ld a, double d, ld b, int j, int k, int l, int m, int n, ld c, int o, float f) { return i + a * d - b / j + k * l - m * n + c * o - f; }
struct one r1(ld x) { struct one o = { x * 3 }; return o; }
struct two r2(ld x, ld y) { struct two t = { y, x }; return t; }
struct mix r3(struct mix m, ld x) { m.v += x; m.i++; return m; }
union u r4(ld x) { union u u; memset(&u, 0, sizeof u); u.v = -x; return u; }
struct arr1 r5(ld x) { struct arr1 a; a.v[0] = x / 7; return a; }
struct nest r6(struct nest n) { n.o.v++; return n; }
ld va(int n, ...) {
    va_list ap; ld s = 0; va_start(ap, n);
    for (int i = 0; i < n; i++) { s += va_arg(ap, int); s *= va_arg(ap, ld); s -= va_arg(ap, double); struct one o = va_arg(ap, struct one); s += o.v; }
    va_end(ap); return s;
}
ld pass(struct one o, int i, struct two t) { return o.v * i + t.a / t.b; }
double todouble(ld x) { return x; }
unsigned long long toull(ld x) { return x; }
#endif

#if PART & 2
void dump(const char *s, ld x) {
    unsigned char b[16]; memset(b, 0, 16); memcpy(b, &x, 10);
    printf("%s ", s); if (x != x) { printf("nan\n"); return; } for (int i = 9; i >= 0; i--) printf("%02x", b[i]); printf(" %La %.21Lg %Lf\n", x, x, fabsl(x) < 1e30L ? x : 1.0L);
}
ld (*fp)(ld, ld);
ld g1 = 0.1L, g2 = 1.0L / 3, g3 = -5, g4 = 1e4000L, g5 = 0.1, g6 = 0.1f, g7 = 18446744073709551615u, g8 = 0x1.8p-16440L, g9 = (1.0L + 2) * 3.7L - 1e-3L, g10 = LDBL_MAX, g11 = LDBL_MIN, g12 = -LDBL_EPSILON, g13;
ld ga[] = { 1, 2.5, 3.1L, -4.2f, [6] = 1.0L / 7, 9 }; struct two gs = { .b = 1.1L, .a = 2.2L }; struct mix gm[2] = { { 1, 2.3L, 'c' }, { .v = 5 } };
static const ld pi = 3.14159265358979323846264338327950288L; double gd = 0.1L, gd2 = 1.0L / 3; float gf = 1.0L / 3; int gi = (int)(2.999999999999999999L), gc = 1.0L < 1.0000000000000000001L; long gl = 9007199254740993.0L;
ld ginf = __builtin_infl(), gnan = __builtin_nanl(""), gcond = 1 ? 1 : 2.0L; _Float64x gx = 0.3L; char gsz[sizeof(ld) + _Alignof(ld) + sizeof(1.0L) + sizeof(struct mix)];
static void cleanup(ld *p) { *p = *p * 2; printf("cleaned %Lf\n", *p); }
static ld with_cleanup(ld x) { __attribute__((cleanup(cleanup))) ld y = x + 1; return y; }
static inline ld inl(ld x, int k) { if (k > 2) return x * k; ld y = x; while (k--) y = y * y + 0.5L; return y; }
static ld rec(ld x, int n) { return n ? rec(x / 3 + n, n - 1) * 1.0000001L : x; }
static ld poly(const ld *c, int n, ld x) { ld s = 0; for (int i = n - 1; i >= 0; i--) s = s * x + c[i]; return s; }
static ld dot(const ld *a, const double *b, int n) { ld s = 0; for (int i = 0; i < n; i++) s += a[i] * b[i]; return s; }
#define D(e) dump(#e, e)
int main(void) {
    D(g1); D(g2); D(g3); D(g4); D(g5); D(g6); D(g7); D(g8); D(g9); D(g10); D(g11); D(g12); D(g13); for (int i = 0; i < 8; i++) D(ga[i]); D(gs.a); D(gs.b); D(gm[0].v); D(gm[1].v); D(pi); D(ginf); D(gnan); D(gcond); D(gx);
    printf("%a %a %a %d %d %ld %zu %c\n", gd, gd2, gf, gi, gc, gl, sizeof gsz, gm[0].c);
    D(add(g1, g2)); D(many(1, 2.5L, 3.5, g2, 5, 6, 7, 8, 9, 10.1L, 11, 12.5f)); D(r1(g1).v); struct two t = r2(g1, g2); D(t.a); D(t.b); struct mix m = r3(gm[0], g9); D(m.v); printf("%d %c\n", m.i, m.c);
    D(r4(g1).v); D(r5(g1).v[0]); struct nest n = { { g2 } }; n = r6(n); D(n.o.v); struct one o = { 1.25L }; D(va(3, 1, g1, 2.5, o, 2, g2, 3.5, o, 3, pi, 4.5, o)); D(pass(o, 3, t)); fp = add; D(fp(pi, pi)); D(fp(1, 2.5));
    D(with_cleanup(g1)); D(inl(g1, 5)); D(inl(g1, 2)); D(rec(g1, 30)); D(poly(ga, 8, g2)); double da[4] = { 0.1, 0.2, 0.3, 0.4 }; D(dot(ga, da, 4));
    ld x = 1.5L, y = x++; D(x); D(y); y = ++x; D(y); y = x--; D(y); D(x); D(--x); x += 1; D(x); x -= g1; D(x); x *= 3; D(x); x /= 7u; D(x); int i = 7; i += 2.9L; i *= 1.5L; printf("%d\n", i); double d = 1; d /= 3.0L; D(d); D(-x); D(+x); printf("%d %d\n", !x, !!g13);
    ld z = -0.0L; D(z); D(-z); D(x ? x : y); D(i ? 1 : x); D(g13 ?: x); ld *p = &ga[2]; *p++ = 8; D(*p); D(p[-1]); D((x, y)); x = y = pi; D(x); ld v[3] = { 1, x }; D(v[0] + v[1] + v[2]); D(({ ld q = x; q = q * 2; q; }));
    printf("%d%d%d%d%d%d %d%d%d%d%d%d\n", x < y, x <= y, x > y, x >= y, x == y, x != y, x < gnan, x <= gnan, x > gnan, x >= gnan, x == gnan, x != gnan); printf("%d%d%d%d%d %d%d\n", g1 < 1, 1 < g1, g1 == 0.1L, g1 == 0.1, 2 > g1, gnan ? 1 : 0, !gnan);
    if (x && !g13 && (g13 || y)) printf("yes\n"); while (x > 0) x -= 1; D(x); for (ld k = 0; k < 1; k += 0.25L) D(k); x = -3; do { x = x + 1; } while (x); D(x);
    printf("%d %d %u %ld %lu %llu %d %d %d\n", (int)pi, (int)-pi, (unsigned)3e9L, (long)-1e18L, (unsigned long)1.8e19L, toull(9223372036854775808.0L), (char)65.5L, (short)-3.99L, (_Bool)0.1L); D((ld)1e18L + (unsigned long)-1); D((ld)(long)-1); D((ld)(unsigned char)200); D((ld)-3 + 2u); printf("%a %a\n", todouble(g1), (float)g1);
    __int128 w = (__int128)(pi * 1e30L); D((ld)w); D((ld)(unsigned __int128)-1); D(w + 0.5L); printf("%llx %llx\n", (unsigned long long)(w >> 64), (unsigned long long)w);
    D(sqrtl(2)); D(fabsl(-g1)); D(sqrtl(-1)); D(sinl(1)); D(powl(2, 0.5L)); D(fmaxl(g1, 2)); D(strtold("0.1", NULL)); D(ldexpl(1, -16445)); D(nextafterl(1, 2)); printf("%ld %d %d %d %d %d %d\n", lrintl(2.5L), __builtin_isnan(gnan), __builtin_isinf(-ginf), __builtin_isfinite(pi), __builtin_signbit(-g13) != 0, isnan(pi), isinf(ginf));
    ld sc; if (sscanf("3.25e-4000", "%Lf", &sc) == 1) D(sc); char buf[80]; snprintf(buf, sizeof buf, "%.30Lf|%d|%5.2Lf", pi, 7, g2); puts(buf);
    printf("%d %d %d %d %La\n", LDBL_MANT_DIG, LDBL_DIG, LDBL_MAX_EXP, LDBL_MIN_EXP, LDBL_EPSILON); printf("%d %d\n", __builtin_types_compatible_p(ld, double), _Generic(1.0L + 1, ld: 3, double: 4)); printf("%zu %zu\n", sizeof(ld), _Alignof(struct two));
    volatile ld vo = 2; vo += 1; vo = vo * vo; D(vo); static ld st = 1.5L; st *= 2; D(st); ld hyp = 0; for (int q = 1; q < 2000; q++) hyp += 1.0L / q; D(hyp);
    return 0;
}
#endif
