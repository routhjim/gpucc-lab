/* Expression temporaries with calls, branches and statement expressions between push and pop
 * (opt2 pass bit 18 moves them into frame slots). Output must equal gcc's. */
#include <stdio.h>
#define NOINL __attribute__((noinline))
NOINL int g(int x) { return x * 3 + 1; }
NOINL double gd(double x) { return x * 1.5; }
NOINL int f1(int a, int b) { return a + g(b) * (b - g(a)) + (a > b ? g(a + b) : b - a); }
NOINL double f2(double a, double b, int c) { return a * gd(b) + (c ? gd(a) - b : a / gd(b + 1)) * (double)g(c); }
struct P { long x; int n; };
NOINL long f3(struct P* p, int k) { p->n += g(k); p->x += (k & 1) ? g(k) : -k; return p->x * p->n + g((int)p->x); }
NOINL int f4(int a, int b, int c, int d, int e, int f, int h, int i) { return a + b * (c + g(d) * (e + g(f) * (h + g(i)))); }
NOINL int f8(int a,int b,int c,int d,int e,int f,int h,int i) { return a+2*b+3*c+4*d+5*e+6*f+7*h+8*i; }
NOINL int f5(int a, int b) { return a + f8(a, b, g(a), g(b), a + b, a - b, g(a) + g(b), 9) * (b + f8(1,2,3,4,5,6,a,b)); }
NOINL int f6(int n) { int s = 0; for (int i = 0; i < n; i++) { if (i % 3 == 0) continue; s += i * (g(i) + ((i & 4) ? ({ if (i > 50) break; g(s); }) : 1)); } return s; }
int main(void) {
    struct P p = {5, 7};
    printf("%d %d\n", f1(3, 9), f1(-4, 2));
    printf("%.6f %.6f\n", f2(1.25, 3.5, 2), f2(-7.0, 0.125, 0));
    { long r1 = f3(&p, 3); long r2 = f3(&p, 4); printf("%ld %ld %d\n", r1, r2, p.n); }
    printf("%d %d\n", f4(1,2,3,4,5,6,7,8), f5(3, 4));
    printf("%d %d\n", f6(20), f6(100));
    return 0;
}
