// WRONG CODE (silent, last bit): decimal floating constants are not always rounded to the nearest
// double. Of the twelve below, four differ from gcc: 1e300 and 3.14159265358979323846 by one unit
// in the last place, 1e23 by one, and 2.2250738585072014e-308 (the smallest normal number) becomes 0.
// Found while writing tests/hip/mathinline.c (sqrt of 1e300 differed from the library's).
// Expected output: what gcc prints (correctly rounded: 7e37e43c8800759c first, 0010000000000000 seventh).
#include <stdio.h>
#include <string.h>
int main(void) {
    double v[] = { 1e300, 1e22, 1e23, 1.7976931348623157e308, 123456.789, 1e-320, 2.2250738585072014e-308, 0.1, 1e100,
                   3.14159265358979323846, 1e200, 6.02214076e23 };
    for (int i = 0; i < 12; i++) { unsigned long long u; memcpy(&u, &v[i], 8); printf("%016llx\n", u); }
    return 0;
}
