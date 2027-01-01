/* The type of `({ ... })` in __typeof__, sizeof and _Generic: that of the last statement, with the names declared inside. */
#include <stdio.h>
struct P { int x, y, z; }; struct Q { struct P p[2]; double d; };
#define MIN(a, b) ({ __typeof__(a) l_ = (a); __typeof__(b) r_ = (b); l_ < r_ ? l_ : r_; })
#define MAX(a, b) ({ __typeof__(a) l_ = (a); __typeof__(b) r_ = (b); l_ > r_ ? l_ : r_; })
#define AMIN(a, b) ({ __auto_type l_ = (a); __auto_type r_ = (b); l_ < r_ ? l_ : r_; })
#define ABS(a) ({ const __typeof__(a) v_ = (a); v_ < 0 ? -v_ : v_; })
#define T(e) _Generic((e), char: "char", signed char: "schar", short: "short", int: "int", unsigned: "unsigned", long: "long", unsigned long: "ulong", float: "float", double: "double", char *: "char*", double *: "double*", struct P: "P", default: "other")
#define SHOW(...) do { __typeof__(({ __VA_ARGS__ })) *p_ = 0; printf("%s %d | ", T(*p_), (int)sizeof *p_); } while (0)
static double half(double x) { return x / 2; }
static float gf = 0.5f;
static double param(double a, float b, int n) { __typeof__(({ __typeof__(a) t = a * n; t; })) r = a; __typeof__(({ __typeof__(b) *q = &b; *q; })) s = b; return r + s; }
int main(void) {
    double x = 2.75; float f = 1.5f; unsigned u = 4000000000u; struct P p = {1, 2, 3}; char c = 5; long L = 1L << 40; short s = -3; const char *q = "str"; struct Q g = {{{1, 2, 3}, {4, 5, 6}}, 7.5}; double arr[3] = {0.5, 1.5, 2.5}; int v = 7;
    SHOW(double v = x; v;); SHOW(float v = f; v;); SHOW(unsigned v = u; v;); SHOW(char v = c; v;); SHOW(short v = s; v;); SHOW(long v = L; v;); SHOW(struct P v = p; v;); SHOW(struct P v = p; v.y;); puts("");
    SHOW(x;); SHOW(f * 2;); SHOW(f * x;); SHOW(int w = 1; w ? x : f;); SHOW(double a = 1, *b = &a; *b;); SHOW(double a = 1, *b = &a; b;); SHOW(struct Q *h = &g; h->p[1];); SHOW(struct Q *h = &g; h->d;); SHOW(double *e = arr; e[1];); puts("");
    SHOW(int v = 1; { double v = 2; (void)v; } v;); SHOW(double v = 1; { int v = 2; (void)v; } v;); SHOW(float v = 1; if (v > 0) { v = 2; } v;); SHOW(double k = 0; for (int i = 0; i < 3; i++) k += i; k;); SHOW(double k = 0; if (v) k = 1; else k = 2; k;); SHOW(double k = 0; do { k++; } while (k < 3); k;); puts("");
    SHOW(half(x);); SHOW(double r; r = x;); SHOW(float a[2] = {1, 2}; a[1];); SHOW(int z[] = {1, 2, 3}; sizeof z;); SHOW(__auto_type r = f; r;); SHOW(__auto_type r = &x; *r;); SHOW(({ double in = f; in; });); SHOW(double o = 1; ({ float o2 = o; o2; });); SHOW(gf;); SHOW(char *t = "a", h = 'b'; h;); puts("");
    printf("%g %g %g\n", MIN(MAX(x, 1.5), 3.25), MIN(MAX(f, 1.25f), 1.375f), MAX(MIN(MAX(x, 0.5), 9.75), 2.875));
    printf("%g %g %g\n", MIN(MAX(MIN(MAX(x, 0.25), 9.5), 2.5), 2.625), AMIN(AMIN(x, 2.5), 2.25), ABS(MIN(-x, -0.5)));
    printf("%u %d %ld %g %g\n", MIN(MAX(u, 7u), 4100000000u), MAX(MIN(s, (short)4), (short)-9), MIN(MAX(L, 3L), 1L << 50), param(1.25, 0.5f, 3), ABS(ABS(-x) - 5.5));
    __typeof__(({ struct P w = p; w.z = 9; w; })) e = p; __typeof__(({ const char *w = q; w; })) i = q; printf("%d %s %d\n", e.z, i, v);
    return 0;
}
