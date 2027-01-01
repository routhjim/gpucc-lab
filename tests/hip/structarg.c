/* Structs passed in memory are used where the caller put them (System V ABI 3.2.3: that memory is the callee's). Compiled in two halves, -DHALF=1
   and -DHALF=2, so that each side can also be gcc's. */
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#define NI __attribute__((noinline))
typedef struct { double x[3]; } V3; typedef struct { int a; V3 p; double s; V3 q; char tag; } Big;
typedef struct { char c[17]; } C17; typedef struct { short s[21]; } S42; typedef struct { _Alignas(16) double l; int k; double z; } L; typedef struct { int a, b, c, d, e; } I5;
typedef struct Node { struct Node *l, *r; double w; int k; } Node;
Big bump(Big b, double d); int ints(int a, int b, int c, int d, int e, int f, int g, C17 x, int h, S42 y, double z); double mixed(L a, double b, L c, int n); int var(I5 a, int n, ...);
I5 *keep(I5 a, I5 *out); double rec(const Node *n, Big b, int depth); int loop(I5 a, int n); int self(I5 a, I5 b); Big pass(Big a, Big b, int w); int alias(I5 a, int *p); long sumc(C17 a, C17 b);
#if HALF != 2
Big bump(Big b, double d) { b.a++; for (int i = 0; i < 3; i++) { b.p.x[i] += d; b.q.x[2 - i] -= b.p.x[i]; } b.s *= 2; b.tag ^= 1; return b; }
int ints(int a, int b, int c, int d, int e, int f, int g, C17 x, int h, S42 y, double z) { x.c[16] += 1; y.s[20] -= 3; return a + b * 2 + c * 3 + d * 5 + e * 7 + f * 11 + g * 13 + h * 17 + x.c[0] + x.c[16] * 19 + y.s[0] + y.s[20] * 23 + (int)z; }
double mixed(L a, double b, L c, int n) { a.l += 1; c.k += n; return (double)a.l * b + (double)c.l + a.k * c.k; }
int var(I5 a, int n, ...) { va_list ap; int s = a.a + a.e; va_start(ap, n); while (n--) { I5 t = va_arg(ap, I5); s = s * 3 + t.b + va_arg(ap, int); } va_end(ap); a.a = s; return a.a; }
I5 *keep(I5 a, I5 *out) { I5 *p = &a; p->c += 100; *out = *p; a.d = 7; return p->d == 7 ? out : 0; }
double rec(const Node *n, Big b, int depth) { if (!n) return b.s; b.p.x[depth % 3] += n->w; b.s += b.p.x[0]; return rec(n->l, b, depth + 1) + rec(n->r, b, depth + 1) * 0.5 + b.p.x[depth % 3]; }
#endif
#if HALF != 1
int loop(I5 a, int n) { int s = 0; for (int i = 0; i < n; i++) { s += a.a * i + a.b; if (s > a.c) s -= a.d; a.e += s & 3; } return s + a.e; }
int self(I5 a, I5 b) { I5 t = a; a = b; b = t; a.a -= 1; return a.a * 1000 + b.a * 100 + a.e * 10 + b.e; }
Big pass(Big a, Big b, int w) { if (w > 3) return a; b = bump(a, w); a = pass(b, a, w + 1); a.a += b.a; return a; }
NI static void poke(int *p) { *p += 5; }
int alias(I5 a, int *p) { int s = a.b; poke(&a.b); *p = 50; return s * 100 + a.b; }
long sumc(C17 a, C17 b) { long s = 0; for (int i = 0; i < 17; i++) { s = s * 3 + a.c[i] - b.c[16 - i]; a.c[i] = 0; } for (int i = 0; i < 17; i++) s += a.c[i]; return s; }
static void show(const char *n, Big b) { printf("%s %d %g %g %g %g %g %g %g %d\n", n, b.a, b.p.x[0], b.p.x[1], b.p.x[2], b.s, b.q.x[0], b.q.x[1], b.q.x[2], b.tag); }
int main(void) {
  Big b = { 1, { { 1, 2, 3 } }, 4, { { 5, 6, 7 } }, 8 }, c; C17 x; S42 y; for (int i = 0; i < 17; i++) x.c[i] = (char)(i * 3); for (int i = 0; i < 21; i++) y.s[i] = (short)(i * 100 - 7);
  c = bump(b, 0.5); show("b", b); show("c", c); b = bump(b, 1); show("b", b); show("p", pass(b, c, 0)); show("b", b);
  printf("%d %d %d\n", ints(1, 2, 3, 4, 5, 6, 7, x, 8, y, 9.5), x.c[16], y.s[20]);
  L l = { 2.5, 3, 1 }, m = { 7.25, 4, 2 }; printf("%g %d\n", mixed(l, 1.5, m, 6), m.k);
  I5 i = { 1, 2, 3, 4, 5 }, j = { 6, 7, 8, 9, 10 }, o; printf("%d %d\n", var(i, 3, j, 1, i, 2, j, 3), i.a); printf("%d ", keep(i, &o) == &o); printf("%d %d %d\n", o.c, o.d, i.d);
  Node n[7]; for (int k = 0; k < 7; k++) { n[k].l = 2 * k + 1 < 7 ? &n[2 * k + 1] : 0; n[k].r = 2 * k + 2 < 7 ? &n[2 * k + 2] : 0; n[k].w = k * 0.5; } printf("%g\n", rec(n, b, 0));
  int (*f)(I5, I5) = self; printf("%d %d %d\n", loop(j, 50), f(i, j), self(j, i)); int a1 = alias(i, &i.b); printf("%d %d %ld\n", a1, i.b, sumc(x, x)); return 0;
}
#endif
