// 128-bit integers: every operator, conversion, calling convention form and initialiser, compared with gcc's
// output. The operands come from a table of awkward values, read through volatile so nothing is folded.
#include <stdio.h>
#include <stdarg.h>
#include <string.h>
typedef __int128 S;
typedef unsigned __int128 U;
#define N __attribute__((noinline))
static unsigned long H = 14695981039346656037ul;
N static void mix(unsigned long v) { H = (H ^ v) * 1099511628211ul; H ^= H >> 29; }
N static void ms(S x) { mix((unsigned long)x); mix((unsigned long)(x >> 64)); }
N static void mu(U x) { mix((unsigned long)x); mix((unsigned long)(x >> 64)); }
static void show(const char *n) { printf("%-10s %016lx\n", n, H); H = 14695981039346656037ul; }

static const unsigned long part[] = { 0, 1, 2, 63, 0x7fffffffffffffff, 0x8000000000000000, ~0ul, ~0ul - 1, 0xffffffff, 0x100000000, 0x123456789abcdef0, 10 };
#define NP (sizeof part / sizeof *part)
volatile U vu[NP * NP];

N static S sadd(S a, S b) { return a + b; }
N static S ssub(S a, S b) { return a - b; }
N static S smul(S a, S b) { return a * b; }
N static S sdiv(S a, S b) { return a / b; }
N static S smod(S a, S b) { return a % b; }
N static U udiv(U a, U b) { return a / b; }
N static U umod(U a, U b) { return a % b; }
N static S sshl(S a, int n) { return a << n; }
N static S ssar(S a, int n) { return a >> n; }
N static U ushr(U a, int n) { return a >> n; }
N static int scmp(S a, S b) { return (a < b) | (a <= b) << 1 | (a > b) << 2 | (a >= b) << 3 | (a == b) << 4 | (a != b) << 5; }
N static int ucmp(U a, U b) { return (a < b) | (a <= b) << 1 | (a > b) << 2 | (a >= b) << 3 | (a == b) << 4 | (a != b) << 5; }
N static int branches(S a, U b) {
    int r = 0;
    if (a) r |= 1;
    if (!b) r |= 2;
    if (a < 0 && b > 5) r |= 4;
    if (a == 0 || b == 7) r |= 8;
    while (b > 100) { b /= 1000; r += 16; }
    for (S i = a; i > 1; i >>= 9) r += 4096;
    return r;
}
N static S unary(S a, U b, int w) { return w == 0 ? -a : w == 1 ? ~a : w == 2 ? (S)-b : w == 3 ? !a : w == 4 ? +a : (S)~b; }
N static S mixed(S a, U b, long l, unsigned long ul, int i, unsigned u, short s, char c) {
    S r = a + l; r ^= a - ul; r += a * i; r -= b & u; r |= (s + a) >> 3; r ^= c * a; r += l * a; r -= ul - b; r ^= i | b;
    r += a > l; r += (b < ul) * 2; r += (i == a) * 4;
    return r;
}
N static U compound(U a, S b, int n) {
    a += b; a -= 3; a *= 5; a ^= b; a |= 1; a &= ~(U)4; a <<= n & 31; a >>= 3; a /= 7; a %= ((U)1 << 100) - 3;
    long l = (long)n; l += b; l *= a; int i = n; i -= b; i <<= 1;
    return a + l + i;
}
N static U incs(S a) { S b = a++; b += ++a; b -= a--; b ^= --a; S *p = &b; (*p)++; ++*p; return b + a; }

// passing: with 5 integer registers taken the value goes to memory, the next long still gets a register
N static long pass(int a, int b, int c, int d, int e, S x, long f, U y, long g) { return a + b * 2 + c * 3 + d * 4 + e * 5 + (long)(x >> 60) + f * 7 + (long)(y >> 3) + g * 11; }
N static long pass2(S a, S b, S c, S d, long e) { return (long)(a - b) ^ (long)((c - d) >> 64) ^ e; }
N static long pass3(int a, S b, double z, S c, float q, long d) { return a + (long)(b >> 64) + (long)z + (long)c + (long)q + d; }
N static S vsum(int n, ...) {
    va_list ap; va_start(ap, n); S r = 0;
    for (int i = 0; i < n; i++) { r = r * 3 + va_arg(ap, S); r += va_arg(ap, int); }
    va_end(ap); return r;
}
struct in { char c; S x; short s; U a[3]; };
N static struct in mk(S x) { struct in r = { 1, x, 2, { x + 1, x + 2, 3 } }; return r; }
struct one { S x; };
N static struct one mk1(U x) { struct one r = { x * 3 }; return r; }
N static S (*pick(int k))(S, S) { return k ? sadd : ssub; }

N static double s2d(S a) { return a; }
N static double u2d(U a) { return a; }
N static float s2f(S a) { return a; }
N static float u2f(U a) { return a; }
N static S d2s(double a) { return a; }
N static U d2u(double a) { return a; }
N static S f2s(float a) { return a; }
N static U f2u(float a) { return a; }
N static double fmix(S a, double b) { return a * b + a - b / (a + 1.5) + (b > a) + (a <= b); }
static void md(double d) { unsigned long v; memcpy(&v, &d, 8); mix(v); }
static void mf(float d) { unsigned v; memcpy(&v, &d, 4); mix(v); }

static S g1 = -5, g2 = (S)1 << 100, g3 = ((S)0x1234 << 64) | 0xfedcba9876543210ul;
static U g4 = -1, g5 = ~(U)0 / 10, g6 = 0xffffffffffffffff, g7 = 1e20, g8[4] = { 1, -2, (U)3 << 70 }, g9 = { 9 };
static const struct in g10[2] = { { 1, -1, 2, { 3, (U)4 << 64 } }, { .a[2] = (U)-7 } };
static long g11 = ((S)1 << 70) >> 66, g12[(int)(((U)1 << 65) >> 62)];
static double g13 = (U)1 << 90, g14 = 0xffffffffffffffff;
static int g15 = (S)-1 < 0, g16 = (U)-1 < 0, g17 = (S)-7 / 2, g18 = (S)-7 % 4;
static S *g19 = &g3;
enum { E1 = (int)(((U)5 << 80) >> 79) };

N static unsigned long folded(void) {
    U a = (U)1 << 100; int r = 0;
    if (((U)1 << 64) != 0) r |= 1;
    if ((S)-1 < 0) r |= 2;
    if ((U)-1 > 0xffffffffffffffffu) r |= 4;
    if (((S)1 << 64 >> 64) == 1) r |= 8;
    if (!(U)0) r |= 16;
    switch ((int)(((U)3 << 64) >> 64)) { case 3: r |= 32; break; default: r |= 64; }
    a += ((U)0xabcdef << 64 | 5) * 3;
    return r + (unsigned long)(a >> 64) * 256 + (unsigned long)a + ((S)1 << 70 ? 1000 : 0) + sizeof((S)1 + 1) + sizeof(1 ? (S)1 : 2);
}
N static S sel(int c, S a, long b, unsigned d) { S r = c ? a : b; r += c ? d : a; return r ^ (a ?: 5); }
N static int tobool(S a, U b) { _Bool x = a, y = b; return x + 2 * y + 4 * (a && b) + 8 * (a || b) + 16 * !!a; }
N static U arr(U *p, S i) { p[i] += i; p[1]++; p += (S)1; return *p + p[-1]; }
N static U narrow(S a) { return (U)(signed char)a + (unsigned short)a * (U)3 + (int)a - (unsigned)a + (long)a; }
N static U hash(const unsigned char *s, int n) { U h = ((U)0x6c62272e07bb0142 << 64) | 0x62b821756295c58d; const U p = ((U)1 << 88) | 0x13b; while (n--) { h ^= *s++; h *= p; } return h; }
N static char *dec(U v, char *e) { *--e = 0; do *--e = '0' + (int)(v % 10); while (v /= 10); return e; }
N static unsigned long mulhi(unsigned long a, unsigned long b) { return (U)a * b >> 64; }
N static long smulhi(long a, long b) { return (S)a * b >> 64; }

int main(void) {
    unsigned n = 0, i, j, k;
    for (i = 0; i < NP; i++) for (j = 0; j < NP; j++) vu[n++] = (U)part[i] << 64 | part[j];
    for (i = 0; i < n; i++) for (j = 0; j < n; j++) { S a = vu[i], b = vu[j]; ms(sadd(a, b)); ms(ssub(a, b)); ms(smul(a, b)); }
    show("+ - *");
    for (i = 0; i < n; i++) for (j = 0; j < n; j++) {
        U a = vu[i], b = vu[j];
        if (!b) continue;
        mu(udiv(a, b)); mu(umod(a, b));
        if (a == (U)1 << 127 && b == (U)-1) continue;
        ms(sdiv(a, b)); ms(smod(a, b));
    }
    show("/ %");
    for (i = 0; i < n; i++) for (j = 0; j < 128; j++) { S a = vu[i]; ms(sshl(a, j)); ms(ssar(a, j)); mu(ushr(a, j)); }
    show("<< >>");
    for (i = 0; i < n; i++) for (j = 0; j < n; j++) { mix(scmp(vu[i], vu[j])); mix(ucmp(vu[i], vu[j])); }
    show("compare");
    for (i = 0; i < n; i++) for (j = 0; j < n; j += 5) { mix(branches(vu[i], vu[j])); mix(tobool(vu[i], vu[j])); }
    show("branch");
    for (i = 0; i < n; i++) { for (k = 0; k < 6; k++) ms(unary(vu[i], vu[i], k)); mu(incs(vu[i])); mu(narrow(vu[i])); }
    show("unary");
    for (i = 0; i < n; i++) for (j = 0; j < n; j += 3) {
        ms(mixed(vu[i], vu[j], part[i % NP], part[j % NP], (int)part[i % 7], (unsigned)part[j % 5], (short)i, (char)j));
        mu(compound(vu[i], vu[j], i + j)); ms(sel(i & 1, vu[i], part[j % NP], j));
    }
    show("mixed");
    for (i = 0; i < n; i++) { S x = vu[i]; mix(pass(1, 2, 3, 4, 5, x, i, x + 9, 13)); mix(pass2(x, 1, x * x, 2, i)); mix(pass3(i, x, 2.5, x - 1, 1.5f, 6)); ms(vsum(4, x, 1, x + 5, 2, (S)7, 3, (S)-8, 4)); }
    show("pass");
    for (i = 0; i < n; i++) { struct in s = mk(vu[i]); ms(s.x); mu(s.a[0] + s.a[1] * s.a[2]); mix(s.c + s.s); ms(mk1(vu[i]).x); ms(pick(i & 1)(vu[i], 77)); }
    show("return");
    for (i = 0; i < n; i++) { S x = vu[i]; md(s2d(x)); md(u2d(x)); mf(s2f(x)); mf(u2f(x)); }
    show("to fp");
    for (i = 0; i < 120; i++) { double d = 1.7; for (j = 0; j < i; j++) d *= 2; ms(d2s(d)); ms(d2s(-d)); mu(d2u(d)); ms(f2s((float)d)); ms(f2s((float)-d)); mu(f2u((float)d)); md(fmix((S)d, 3.25)); md(fmix((S)-d, -1e19)); }
    show("from fp");
    ms(g1); ms(g2); ms(g3); mu(g4); mu(g5); mu(g6); mu(g7); for (i = 0; i < 4; i++) mu(g8[i]); mu(g9); ms(g10[0].x); mu(g10[0].a[1]); mu(g10[1].a[2]); ms(g10[1].x);
    mix(g11); mix(sizeof g12); md(g13); md(g14); mix(g15 + 2 * g16); mix(g17); mix(g18); ms(*g19); mix(E1);
    show("static");
    mix(folded()); { U p[4] = { 1, 2, 3, 4 }; mu(arr(p, 2)); mu(p[2]); mu(p[1]); }
    mu(hash((const unsigned char *)"silent", 6)); for (i = 0; i < NP; i++) for (j = 0; j < NP; j++) { mix(mulhi(part[i], part[j])); mix(smulhi(part[i], part[j])); }
    show("folded");
    char buf[64]; puts(dec(~(U)0, buf + 64)); puts(dec((U)1 << 100, buf + 64));
    return 0;
}
