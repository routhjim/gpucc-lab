// Constants in initialisers: an integer literal has the value of its own type (`-1u` is 4294967295, 0xffffffffffffffff is no
// negative number), 1/2 is 0 and 1.1f * 1.1f is rounded to float, whatever the object is. Tables of every arithmetic type, short
// and long (the long ones are read by many threads), in structures and nested arrays, designated, static in a function, automatic,
// and single objects. Compared with gcc.
#include <stdio.h>
typedef unsigned char uc; typedef unsigned short us; typedef unsigned ui; typedef unsigned long ul; typedef signed char sc;
// integers of every type and sign
#define I -1, -1u, 0xffffffffffffffff, 0x80000000, -0x80000000, -2147483648, -4294967295u, 4294967295u, -9223372036854775807, 0x8a17aa7b9d7ba71eul, -1ul, 1u - 2, ~0u, ~0ul, 7 - 8, (1 ? -1 : 0u), 5
// the same kinds as plain literals only, which have paths of their own
#define J -1, -1u, 0xffffffffffffffff, 0x80000000, -0x80000000, -2147483648, 4294967295u, 0x8a17aa7b9d7ba71eul, -1ul, 5, 077, 'a'
// expressions with floating point (values that fit every signed type)
#define F 1/2, 7/2*1.0, 1/2.0, -7/2 + .5, 1.5 * (3/2), 2.5, 0.1f * 0.1f, 1.1f + 2.2f, (float)1 / 3, (double)1 / 3, (float)0.1 * 3, -(float)0.1, 1.0f / 3 * 3.0, (double)0.1f, (double)(1/2), (int)2.9 / 2.0, (int)2.9 / 2, 1.1f * 10, 5 % 3 + .0, (1 << 3) / 3 * 1.0, 100 * 1.1f
// floating-point literals and integers mixed, no operators but the sign
#define G 0.5, -1, 1.1f, -2.5f, 3, +4, 0.1, -.25, 16777217, 16777217.0f
#define X4(...) __VA_ARGS__, __VA_ARGS__, __VA_ARGS__, __VA_ARGS__
#define TYPES(X) X(double, d) X(float, f) X(long, l) X(ul, ul) X(int, i) X(ui, ui) X(short, s) X(us, us) X(sc, sc) X(uc, uc) X(_Bool, b)
static void show(const char *n, const void *p, unsigned size) {   // the bytes, in short
    unsigned long h = 14695981039346656037ul;
    for (unsigned i = 0; i < size; i++) h = (h ^ ((const uc *)p)[i]) * 1099511628211ul;
    printf("%s %u %016lx", n, size, h);
    for (unsigned i = 0; i < size && i < 24; i++) printf(" %02x", ((const uc *)p)[i]);
    puts("");
}
#define OBJ(C, T, n, v) \
    C T n##i1[] = { I }; C T n##i4[] = { X4(I) }; C T n##j1[] = { J }; C T n##j4[] = { X4(X4(J)) }; \
    C T n##r1[] = { -1, 1/2, 7/2*1.0, 3.5 }; C T n##x = -1u, n##y = 0xffffffffffffffff, n##z = 1u - 2, n##w = 7/2*1.0; \
    C struct n##S { char c; T a, b[3]; struct { T q; int k; } in; } n##s1 = { 1, -1u, { 1u - 2, 0x80000000, -0x80000000 }, { -1ul, -1 } }, \
        n##s4[] = { X4(X4(X4({ 1, -1u, { 1u - 2, 0x80000000, -0x80000000 }, { -1ul, -1 } }))) }, n##s5[2] = { [1].b[2] = -1u, [1].in.q = 1u - 2, [0] = { .a = 7/2*1.0 } }; \
    C struct { T a, b; } n##p[] = { X4(X4(X4({ -1, -1u }))), X4(X4({ 0xffffffffffffffff, -0x80000000 })), { 1, 2 } }; \
    C T n##m[][3] = { { -1u, 2, 3 }, { 1/2, -1, 0x80000000 }, X4(X4({ 0xffffffffffffffff, 1u - 2, 7 })) }; \
    C T n##d[80] = { [3] = -1u, [7] = 0xffffffffffffffff, [9] = -1, [11] = 1u - 2, [20] = 1/2, [21 ... 24] = -1u, [30] = 5 };
// only for types that hold the values (anything else is undefined): signed ones and floating point
#define SIGNED(X) X(double, d) X(float, f) X(long, l) X(int, i) X(short, s) X(sc, sc) X(_Bool, b)
#define OBF(C, T, n, v) C T n##f1[] = { F }; C T n##f4[] = { X4(X4(F)) }; C T n##g1[] = { G0(T) }; C T n##g4[] = { X4(X4(G0(T))) }; C struct { T a; double e; T b; } n##t[] = { { 7/2*1.0, 1/2, 1.1f * 10 }, X4(X4({ 1/2, 1.1f * 1.1f, 7/2*1.0 })) };
#define G0(T) 0.5, -1, 1.1f, -2.5f, 3, +4, 0.1, -.25
#define GOB(T, n) OBJ(static, T, g##n, )
#define GOF(T, n) OBF(static const, T, h##n, )
TYPES(GOB) SIGNED(GOF)
static double gbig[] = { G, X4(X4(G)) }; static float fbig[] = { G, X4(X4(G)) };
static long lbig[] = { 1e18, -1e18, (long)1e15 / 7, (int)2.5 * 3000000000, X4(X4(1e15)) }; static ul ubig[] = { 1e19, 18446744073709549568.0, X4(X4(1e19)) };
#define SH(x) show(#x, x, sizeof x);
#define S1(x) show(#x, &x, sizeof x);
#define SHOW(n) SH(n##i1) SH(n##i4) SH(n##j1) SH(n##j4) SH(n##r1) S1(n##x) S1(n##y) S1(n##z) S1(n##w) SH(n##p) SH(n##m) SH(n##d) \
    printf("%g %g %g %g %g %g\n", (double)n##s1.a, (double)n##s1.b[0], (double)n##s1.b[1], (double)n##s1.b[2], (double)n##s1.in.q, (double)n##s5[1].b[2]); \
    for (int i = 0; i < 64; i++) if (n##s4[i].a != n##s1.a || n##s4[i].b[0] != n##s1.b[0] || n##s4[i].b[2] != n##s1.b[2] || n##s4[i].in.q != n##s1.in.q || n##s4[i].in.k != -1) printf("entry %d of " #n " is wrong\n", i); \
    printf("%g %g\n", (double)n##s5[1].in.q, (double)n##s5[0].a);
#define SHOF(n) SH(n##f1) SH(n##f4) SH(n##g1) SH(n##g4) for (int i = 0; i < 17; i++) printf("%.17g %.17g %.17g ", (double)n##t[i].a, n##t[i].e, (double)n##t[i].b); puts("");
#define LOCAL(T, n) static void a##n(void) { OBJ(, T, q##n, ) SHOW(q##n) } static void s##n(void) { OBJ(static, T, r##n, ) SHOW(r##n) }
#define LOCALF(T, n) static void af##n(void) { OBF(, T, q##n, ) SHOF(q##n) } static void sf##n(void) { OBF(static, T, r##n, ) SHOF(r##n) }
TYPES(LOCAL) SIGNED(LOCALF)
int main(void) {
#define G1(T, n) SHOW(g##n)
#define G2(T, n) SHOF(h##n)
#define L1(T, n) a##n(); s##n();
#define L2(T, n) af##n(); sf##n();
    TYPES(G1) SIGNED(G2) TYPES(L1) SIGNED(L2)
    SH(gbig) SH(fbig) SH(lbig) SH(ubig)
    return 0;
}
