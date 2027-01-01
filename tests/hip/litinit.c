// Integer constants in static initialisers of wider or floating-point objects: a literal has the value of its own type
// (`-1u` is 4294967295, 0xffffffffffffffff is no negative number), in short and in long lists. Compared with gcc.
#include <stdio.h>
#define L -1, -1u, 0xffffffffffffffff, 0x80000000, -0x80000000, -2147483648, -4294967295u, 4294967295u, -9223372036854775807, 0x8a17aa7b9d7ba71eul, -1ul, 1u - 2, ~0u, ~0ul, 7 - 8, (1 ? -1 : 0u), 5
#define L4 L, L, L, L
#define TYPES(X) X(double, d, "%.17g") X(float, f, "%.9g") X(long, l, "%ld") X(unsigned long, ul, "%lu") X(int, i, "%d") X(short, s, "%d") X(unsigned char, uc, "%d")
#define D(T, n, f) static T n##1[] = { L }; static const T n##4[] = { L4, L4, L4 }; static struct { T a, b; } n##s[] = { { -1, -1u }, { 0xffffffffffffffff, -0x80000000 }, { 1, 2 } }; \
    static T n##d[40] = { [3] = -1u, [7] = 0xffffffffffffffff, [9] = -1, [11] = 1u - 2 }; static T n##x = -1u, n##y = 0xffffffffffffffff, n##z = 1u - 2;
TYPES(D)
static double e1[] = { 1/2, 7/2*1.0, 1/2.0, -7/2 + .5, 1.5 * (3/2), 0xffffffffffffffff * 1.0, 5 % 3 + .0, -1u + .5, (1 << 3) / 3 * 1.0 },
    e4[] = { 1/2, 7/2*1.0, 1/2.0, -7/2 + .5, 1.5 * (3/2), 2.5, 0xffffffffffffffff * 1.0, 1/2, 7/2*1.0, 1/2.0, -7/2 + .5, 1.5 * (3/2), 2.5, 3.5, 1/2, 7/2*1.0, 1/2.0, -7/2 + .5, 1.5 * (3/2), 2.5, 3.5, 1/2, 7/2*1.0, 1/2.0, -7/2 + .5, 1.5 * (3/2), 2.5, 3.5, 1/2, 7/2*1.0, 1/2.0, -7/2 + .5, 1.5 * (3/2), 2.5, 3.5, -1u + .5 },
    e6[] = { 0.1f * 0.1f, 1.1f + 2.2f, (float)1 / 3, (double)1 / 3, (float)0.1 * 3, -(float)0.1, 1.0f / 3 * 3.0, (double)0.1f, (double)(1/2), (int)2.9 / 2.0, (int)2.9 / 2, 0.1f * 0.1f, 1.1f + 2.2f, (float)1 / 3, (double)1 / 3, (float)0.1 * 3, -(float)0.1, 1.0f / 3 * 3.0, (double)0.1f, 1.0, 2.0, 0.1f * 0.1f, 1.1f + 2.2f, (float)1 / 3, (double)1 / 3, (float)0.1 * 3, -(float)0.1, 1.0f / 3 * 3.0, (double)0.1f, 1.0, 2.0, 0.1f * 0.1f, 1.1f + 2.2f, (float)1 / 3, (double)1 / 3, (float)0.1 * 3, -(float)0.1 },
    e5[] = { 0xffffffffffffffff * 1.0, 1.0 * 2, 1.5 + 2, 2.0 * 0x80000000, 1/2., 1.0 + 1, 2.0 * 3, 0.5, 4., 5., 1.0 + 1, 2.0 * 3, 0.5, 4., 5., 1.0 + 1, 2.0 * 3, 0.5, 4., 5., 1.0 + 1, 2.0 * 3, 0.5, 4., 5., 1.0 + 1, 2.0 * 3, 0.5, 4., 5., 1.0 + 1, 2.0 * 3, 0.5, 4., 5. };
int main(void) {
#define S(T, n, f) for (int i = 0; i < sizeof n##1 / sizeof *n##1; i++) printf(f " ", n##1[i]); puts(""); \
    for (int i = 0; i < sizeof n##4 / sizeof *n##4; i++) if (n##4[i] != n##1[i % 17]) printf("%d:" f " ", i, n##4[i]); \
    for (int i = 0; i < 3; i++) printf(f " " f " ", n##s[i].a, n##s[i].b); for (int i = 0; i < 12; i++) printf(f " ", n##d[i]); printf(f " " f " " f "\n", n##x, n##y, n##z);
    TYPES(S)
#define E(a) for (int i = 0; i < sizeof a / sizeof *a; i++) printf("%.17g ", a[i]); puts("");
    E(e1) E(e4) E(e5) E(e6)
    static double l7[] = { 1/2, 7/2*1.0, 1/2.0, -7/2 + .5, 1.5 * (3/2), 2.5, 0xffffffffffffffff * 1.0, 1/2, 7/2*1.0, 1/2.0, -7/2 + .5, 1.5 * (3/2), 2.5, 3.5, 1/2, 7/2*1.0, 1/2.0, -7/2 + .5, 1.5 * (3/2), 2.5, 3.5, 1/2, 7/2*1.0, 1/2.0, -7/2 + .5, 1.5 * (3/2), 2.5, 3.5, 1/2, 7/2*1.0, 1/2.0, -7/2 + .5, 1.5 * (3/2), 2.5, 3.5, -1u + .5 }, l8[] = { 0.1f * 0.1f, 1.1f + 2.2f, (float)1 / 3, (double)1 / 3, (float)0.1 * 3, -(float)0.1, 1.0f / 3 * 3.0, (double)0.1f, (double)(1/2), (int)2.9 / 2.0, (int)2.9 / 2, 0.1f * 0.1f, 1.1f + 2.2f, (float)1 / 3, (double)1 / 3, (float)0.1 * 3, -(float)0.1, 1.0f / 3 * 3.0, (double)0.1f, 1.0, 2.0, 0.1f * 0.1f, 1.1f + 2.2f, (float)1 / 3, (double)1 / 3, (float)0.1 * 3, -(float)0.1, 1.0f / 3 * 3.0, (double)0.1f, 1.0, 2.0, 0.1f * 0.1f, 1.1f + 2.2f, (float)1 / 3, (double)1 / 3, (float)0.1 * 3, -(float)0.1 };
    static int l9[] = { (int)(1/2 * 3.0), (int)(2.5 * 3), (int)(7/2 * 2.0), (int)(-2.5 * 3), 1/2, (int)(1.1f * 10), (int)(1/2 * 3.0), (int)(2.5 * 3), (int)(7/2 * 2.0), (int)(-2.5 * 3), 1/2, (int)(1.1f * 10), (int)(1/2 * 3.0), (int)(2.5 * 3), (int)(7/2 * 2.0), (int)(-2.5 * 3), 1/2, (int)(1.1f * 10), (int)(1/2 * 3.0), (int)(2.5 * 3), (int)(7/2 * 2.0), (int)(-2.5 * 3), 1/2, (int)(1.1f * 10) };
    E(l7) E(l8) for (int i = 0; i < sizeof l9 / 4; i++) printf("%d ", l9[i]); puts("");
    static double l1[] = { 1/2, 7/2*1.0, 1.1f * 1.1f, (int)2.9 / 2, 0xffffffffffffffff, -1u, (float)1 / 3, 1.0f / 3 * 3.0 }, l2 = 1/2, l3 = 1.1f * 1.1f, l4 = (int)2.9 / 2, l5 = (float)0.1 * 3, l6 = (int)2.9 / 2.0;
    double a1[] = { 1/2, 7/2*1.0, 1.1f * 1.1f, (int)2.9 / 2, 0xffffffffffffffff, -1u, (float)1 / 3, 1.0f / 3 * 3.0 }; E(l1) E(a1) printf("%.17g %.17g %.17g %.17g %.17g\n", l2, l3, l4, l5, l6);
    return 0;
}
