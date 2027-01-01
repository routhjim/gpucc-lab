/* Divisions by constants that are not written as one number: no div instruction, the same results as gcc's. */
#include <stdio.h>
typedef unsigned long ul; typedef unsigned bits;
#define BB (sizeof(bits) * 8)
#define NI __attribute__((noinline))
#define ALL(F) F(0, x / BB) F(1, x % BB) F(2, x / (sizeof(int) + 3)) F(3, x % (sizeof(int) * 3 + 1)) F(4, x / (int)sizeof(int)) F(5, x / (long)sizeof(short)) F(6, x % (int)(sizeof(long) * 5)) F(7, x / (-(int)sizeof(int))) F(8, x / ((int)sizeof(int) - 11)) \
  F(9, x / (4 * sizeof(long) - 1)) F(10, x % (-(int)sizeof(int))) F(11, x / (short)(sizeof(int) * 9000)) F(12, x / (unsigned char)(sizeof(long) * 33))
#define D(T, n, i, e) NI long n##i(T x) { return (long)(e); }
#define U(i, e) D(unsigned, u, i, e)
#define S(i, e) D(int, s, i, e)
#define L(i, e) D(long, l, i, e)
#define M(i, e) D(ul, m, i, e)
#define C(i, e) D(signed char, c, i, e)
ALL(U) ALL(S) ALL(L) ALL(M) ALL(C)
NI long k1(ul x) { const int k = 12; return x / k + x % k; }
NI long k2(int x) { int k = 7; long r = x / k; k = 9; r += x % k; if (x > 5) k = 11; return r * 100 + x / k; }
NI long k3(int x, int n) { int k = 3; while (n--) k++; return x / k; }
NI unsigned as(unsigned x) { x %= BB * 3; x /= sizeof(int) + 1; return x; }
#define P(i, e) printf("%ld %ld %ld %ld %ld ", u##i((unsigned)v), s##i((int)v), l##i((long)v), m##i(v), c##i((signed char)v));
int main(void) {
    static const ul t[] = {0, 1, 2, 3, 4, 5, 7, 8, 31, 32, 33, 99, 127, 128, 255, 1000, 65535, 2147483647, 2147483648ul, 4294967295ul, 4294967296ul, 9223372036854775807ul, 9223372036854775808ul, 18446744073709551615ul, 12345678901234567ul};
    for (unsigned j = 0; j < sizeof t / sizeof *t; j++) for (int g = 0; g < 2; g++) { ul v = g ? -t[j] : t[j]; ALL(P) printf("%ld %ld %ld %u\n", k1(v), k2((int)v), k3((int)v, j), as((unsigned)v)); }
    return 0;
}
