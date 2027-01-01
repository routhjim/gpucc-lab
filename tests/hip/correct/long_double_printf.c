// Was refused while long double was a double; now as from gcc
#include <stdio.h>
long double g = 1.25L;
long double f(long double a, long double b) { return a * b + 0.5L; }
int main(void) { long double x = 1.0L / 3.0L; printf("%.20Lf %d %.20Lf %Lg\n", x, (int)sizeof(long double), f(x, 3.0L), g); return 0; }
