// What headers written for gcc use: XMM registers in asm statements, the inline definitions that glibc gives with -O.
#include <stdio.h>
#include <stdlib.h>
#include <ctype.h>
#include <string.h>

static inline double sq(double x) { __asm__("sqrtsd %1, %0" : "=x"(x) : "x"(x)); return x; }
static inline double sqm(double x) { double r; __asm__("sqrtsd %1, %0" : "=x"(r) : "xm"(x)); return r; }
static inline float sqf(float x) { __asm__("sqrtss %0, %0" : "+x"(x)); return x; }
static inline double tied(double x, double y) { double r; __asm__("addsd %2, %0" : "=x"(r) : "0"(x), "x"(y)); return r; }
static inline long rnd(double x) { long r; __asm__("cvtsd2siq %1, %0" : "=r"(r) : "x"(x)); return r; }
static inline int rndm(float x) { int r; __asm__("cvtss2si %1, %0" : "=r"(r) : "m"(x)); return r; }
static inline double fromint(int i) { double r; __asm__("cvtsi2sdl %1, %0" : "=x"(r) : "rm"(i)); return r; }
static inline double named(double a, double b) { double r, t; __asm__("movapd %[a], %[t]; mulsd %[b], %[t]; movapd %[t], %[r]" : [r] "=x"(r), [t] "=&x"(t) : [a] "x"(a), [b] "x"(b) : "xmm0", "xmm1", "cc"); return r; }
static inline unsigned bits(float f) { unsigned u; __asm__("movd %1, %0" : "=r"(u) : "x"(f)); return u; }
static inline double mn(double a, double b) { __asm__("minsd %1, %0" : "+x"(a) : "xm"(b)); return a; }
static int cmp(const void *a, const void *b) { return *(const int *)a - *(const int *)b; }
static double arr[4] = { 1.5, 2.5, 3.5, 4.5 };
int main(int c, char **v) {
    double s = 0;
    for (int i = 0; i < 4; i++) { __asm__("addsd %1, %0" : "+x"(s) : "m"(arr[i])); __asm__("mulsd %1, %0" : "+x"(arr[i]) : "x"(s)); }
    printf("%g %g %g %g %g\n", s, arr[0], arr[1], arr[2], arr[3]);
    printf("%g %g %g %g %ld %d %g %g %x %g\n", sq(2.25 * c), sqm(6.25 * c), (double)sqf(81.0f * c), tied(c, 2.5), rnd(7.6 * c), rndm(-3.5f * c), fromint(c * 9), named(c * 3.0, 1.5), bits(1.0f * c), mn(c, 0.5));
    printf("%g\n", sq(c * 16.0) + 2 * sq(c * 25.0) * sqf(c * 4.0f));
    
    int a[9] = { 1, 3, 5, 7, 9, 11, 13, 15, 17 };
    for (int k = 0; k < 20; k += 3) { int *p = bsearch(&k, a, 9, sizeof *a, cmp); printf("%ld ", p ? (long)(p - a) : -1L); }
    for (int i = -1; i < 256; i += 51) printf("%d %d ", tolower(i), toupper(i));
    printf("%d %ld %lld %g\n", atoi("-12x"), atol("77"), atoll("99999999999"), atof("2.5e1")); putchar('z'); putchar_unlocked('\n');
    return 0;
}
