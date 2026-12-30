/* va_arg of struct types: small structs travel in registers (integer, SSE or mixed eightbytes),
   larger ones on the stack; also after the registers run out, and through a va_list parameter. */
#include <stdio.h>
#include <stdarg.h>
typedef struct { int i; char c; } DW;
typedef struct { int i; double d; } QW;
typedef struct { int i; double d; DW* p; int j; } LS;
typedef struct { double x, y; } DD;
typedef struct { float f; } F1;
typedef struct { long a, b; } LL;
typedef struct { char s[3]; } C3;
typedef struct { double d; long l; } DL;
typedef struct { float a, b; int c; } FFI;
typedef union { double d; long l; } U;
void f(int n, ...) { va_list ap; va_start(ap, n); DW a = va_arg(ap, DW); QW b = va_arg(ap, QW); LS c = va_arg(ap, LS); int z = va_arg(ap, int); va_end(ap);
  printf("%d %c | %d %g | %d %g %d | %d\n", a.i, a.c, b.i, b.d, c.i, c.d, c.j, z); }
static void vg(const char *fmt, va_list ap) {
    for (; *fmt; fmt++) {
        switch (*fmt) {
        case 'i': printf("i%d ", va_arg(ap, int)); break;
        case 'd': printf("d%g ", va_arg(ap, double)); break;
        case 'D': { DD v = va_arg(ap, DD); printf("D%g,%g ", v.x, v.y); break; }
        case 'F': { F1 v = va_arg(ap, F1); printf("F%g ", v.f); break; }
        case 'L': { LL v = va_arg(ap, LL); printf("L%ld,%ld ", v.a, v.b); break; }
        case 'C': { C3 v = va_arg(ap, C3); printf("C%c%c%c ", v.s[0], v.s[1], v.s[2]); break; }
        case 'M': { DL v = va_arg(ap, DL); printf("M%g,%ld ", v.d, v.l); break; }
        case 'X': { FFI v = va_arg(ap, FFI); printf("X%g,%g,%d ", v.a, v.b, v.c); break; }
        case 'U': { U v = va_arg(ap, U); printf("U%ld ", v.l); break; }
        case 'S': { LS v = va_arg(ap, LS); printf("S%d,%g,%d ", v.i, v.d, v.j); break; }
        case 'Q': printf("Q%d ", va_arg(ap, QW).i); break;
        }
    }
    printf("\n");
}
static void g(const char *fmt, ...) { va_list ap; va_start(ap, fmt); vg(fmt, ap); va_end(ap); }
static long sum_ll(int n, ...) { va_list ap, aq; long s = 0; va_start(ap, n); va_copy(aq, ap);
    for (int i = 0; i < n; i++) { LL v = va_arg(ap, LL); s += v.a * 3 + v.b; }
    for (int i = 0; i < n; i++) s += va_arg(aq, LL).b;
    va_end(aq); va_end(ap); return s; }
int main(void) {
    DW a = {18, 'a'}; QW b = {19, 20.0}; LS c = {21, 22.0, &a, 23}; f(0, a, b, c, 7);
    DD dd = {1.5, 2.5}; F1 f1 = {3.25f}; LL ll = {40, 41}; C3 c3 = {{'x', 'y', 'z'}}; DL dl = {5.5, 55}; FFI x = {6.5f, 7.5f, 8}; U u; u.l = 99;
    g("DFLCMXUSQ", dd, f1, ll, c3, dl, x, u, c, b);
    g("iLiLiLiL", 1, ll, 2, ll, 3, ll, 4, ll);                       /* gp registers run out mid-way */
    g("dDdDdDdDdD", 0.5, dd, 1.5, dd, 2.5, dd, 3.5, dd, 4.5, dd);    /* fp registers run out */
    g("iiiiLMi", 1, 2, 3, 4, ll, dl, 5);                             /* LL needs 2 gp, only 1 left */
    g("MMMMMMM", dl, dl, dl, dl, dl, dl, dl);
    g("XXXXXXXXXi", x, x, x, x, x, x, x, x, x, 9);
    printf("%ld\n", sum_ll(5, ll, ll, ll, ll, ll));
    return 0;
}
