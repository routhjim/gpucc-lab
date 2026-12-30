/* abs / labs / llabs are expanded in line: results must equal the library's, including the edge cases. */
#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
static int sad(const unsigned char *a, const unsigned char *b, int n) {
    int s = 0;
    for (int i = 0; i < n; i++) s += abs(a[i] - b[i]);
    return s;
}
static long f(long x, int y) { return labs(x) + abs(y) * 2 - llabs((long long)x * 3); }
int main(void) {
    unsigned char a[64], b[64];
    for (int i = 0; i < 64; i++) { a[i] = (unsigned char)(i * 37 + 11); b[i] = (unsigned char)(i * 101 + 3); }
    printf("%d\n", sad(a, b, 64));
    int v[] = { 0, 1, -1, 7, -7, INT_MAX, -INT_MAX, 123456, -123456 };
    for (unsigned i = 0; i < sizeof v / sizeof v[0]; i++) printf("%d %ld %lld ", abs(v[i]), labs((long)v[i] * 100000L), llabs((long long)v[i] << 20));
    printf("\n%ld %ld\n", f(-5, -9), f(LONG_MAX / 4, 3));
    short sh = -300; char ch = -100; unsigned u = 5;
    printf("%d %d %d %d\n", abs(sh), abs(ch), abs((int)u - 9), abs(abs(-3) - abs(8)));
    int (*fp)(int) = abs;            /* taking the address still calls the library */
    printf("%d\n", fp(-42));
    return 0;
}
