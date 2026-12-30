/* long double used only inside the program (no C library function sees one): computed in double
   precision, which is enough for these values to equal gcc's when printed as double. */
#include <stdio.h>
static long double scale(long double a, long double b) { return a * b + 0.5L; }
long double g = 1.25L;
struct S { char c; long double v; int t; };
int main(void) {
    long double x = 1.0L / 4.0L, acc = 0;
    struct S s = { 'a', 2.5L, 7 };
    for (int i = 0; i < 10; i++) acc += scale(x, (long double)i);
    printf("%g %g %g %d %d %d\n", (double)acc, (double)g, (double)(s.v * 2), (int)sizeof(long double), (int)sizeof(struct S), (int)(acc > 15.0L));
    return 0;
}
