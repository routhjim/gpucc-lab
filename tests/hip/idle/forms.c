/* -fidle-cores: every form that is taken. Prints results only; run.sh compares with a plain build. */
#include <errno.h>
#include <fenv.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
typedef struct node { struct node *l, *r; int v; double d; } node;
typedef struct quad { struct quad *c[4]; int leaf; } quad;
typedef struct pair { double a; long b; } pair;
static node *mk(int d, unsigned *s) { node *n; if (!d) return 0; n = malloc(sizeof *n); *s ^= *s << 13; *s ^= *s >> 17; *s ^= *s << 5; n->v = (int)(*s >> 16) % 100 - 40; n->d = 1.0 / (1 + (*s >> 20)); n->l = mk(d - 1, s); n->r = *s % 8 ? mk(d - 1, s) : 0; return n; }
static quad *mq(int d) { quad *q = calloc(1, sizeof *q); if (d) for (int i = 0; i < 4; i++) q->c[i] = mq(d - 1); else q->leaf = 1; return q; }

/* two calls in one expression */
static int sum1(const node *t) { return t ? sum1(t->l) + sum1(t->r) + t->v : 0; }
int sum2(node *t) { if (!t) return 0; return sum2(t->l) + sum2(t->r) + t->v; }
/* separate statements, a pointer advanced in between, results used later */
int sum3(node *t) { int a, b; node *p; if (t == NULL) return 0; p = t->l; a = sum3(p); p = t->r; b = sum3(p); return a - b + t->v; }
/* declarations with values, used after the run */
static long sum4(node *t) { if (!t) return 0; long a = sum4(t->l); long b = sum4(t->r), c = t->v; if (a > b) return a - c; return b + c; }
/* floating point: the order of the additions matters */
double fsum(node *t) { double s = 0; if (!t) return 0; s += fsum(t->l); s += t->d; s += fsum(t->r); return s; }
/* four calls, compound assignment; if without braces */
static int leaves(quad *q, int w) { int n = 0; quad *c; if (q->leaf) return w; c = q->c[0]; n += leaves(c, w); c = q->c[1]; n += leaves(c, w + 1); c = q->c[2]; n -= leaves(c, w); c = q->c[3]; n += 3 * leaves(c, w); return n; }
static int depth(node *t) { int a, b; if (!t) return 0; a = depth(t->l); b = depth(t->r); return (a > b ? a : b) + 1; }
/* a structure as the result, a structure as an argument */
static pair both(node *t, pair in) { pair a, b, o; if (!t) return in; in.b++; a = both(t->l, in); b = both(t->r, in); o.a = a.a * 0.5 + b.a; o.b = a.b ^ (b.b + t->v); return o; }
static pair two(node *t) { pair p, q; p.a = 0; p.b = 0; q = p; if (t) { q.a = fsum(t->l) + fsum(t->r); q.b = sum1(t->l) + sum2(t->r); } return q; }
/* not recursive: loops, called beside each other in a function that itself does I/O */
static double poly(const double *x, int n, double k) { double s = 0; for (int i = 0; i < n; i++) { double v = x[i] * k; s = s * 0.999 + v * v; } return s; }
static unsigned hash(const unsigned char *p, unsigned long n) { unsigned h = 2166136261u; while (n--) h = (h ^ *p++) * 16777619u; return h; }
/* a local array, `switch`, `goto`, `do`, the C library's sqrt */
static double mix(int n, unsigned s) { double t[8] = { 1, 2, 3 }; int i = 0; again: switch (s & 3) { case 0: t[i & 7] += 1; break; case 1: t[(i + 1) & 7] *= 1.5; break; default: t[2] -= 0.25; } s = s * 5 + 1; if (++i < n) goto again; do { t[0] += sqrt(fabs(t[i & 7])); } while (--i > n / 2); return t[0]; }
static float narrow(char c, unsigned char u, short s, float f, int n) { float r = 0; for (int i = 0; i < n; i++) r = r * 0.5f + (float)(c + u + s) * f; return r; }
static long nothing(void) { long s = 0; for (int i = 0; i < 3000; i++) s += i * i; return s; }
static int fib(int n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }          /* two calls in one arm of ?: */
static int fib2(int n) { if (n < 2) return n; else return fib2(n - 1) + fib2(n - 2); }
static double neg(node *t, int k) { if (!t) return k ? 0.0 : sqrt(-1.0); { double a = neg(t->l, k), b = neg(t->r, 1); return (a != a) + b; } }   /* sets errno and FE_INVALID, on the left side only */

int main(void)
{
    unsigned s = 7; node *t = mk(20, &s), *e = mk(2, &s); quad *q = mq(8); static double x[200000]; static unsigned char c[300000]; pair in = { 1.5, 3 };
    for (int i = 0; i < 200000; i++) x[i] = i % 97 * 0.125; for (int i = 0; i < 300000; i++) c[i] = (unsigned char)(i * 31 ^ i >> 5);
    printf("%d %d %d %ld %a %d\n", sum1(t), sum2(t), sum3(t), sum4(t), fsum(t), depth(t));
    printf("%d %d %d %ld %a %d\n", sum1(e), sum2(e), sum3(e), sum4(e), fsum(e), depth(0));
    printf("%d\n", leaves(q, 2));
    { pair a = both(t, in), b = two(t); printf("%a %ld %a %ld\n", a.a, a.b, b.a, b.b); }
    double a = poly(x, 200000, 1.25), b = poly(x, 100000, 0.75); unsigned h1, h2; h1 = hash(c, sizeof c); h2 = hash(c + 1, 200000);
    printf("%a %a %u %u\n", a, b, h1, h2);
    double m1 = mix(50000, 3), m2 = mix(70000, 9); long n1 = nothing() + nothing(); float f1 = narrow(-3, 250, -700, 0.3f, 90000) + narrow(200, 3, 7, 1.7f, 80000);
    printf("%a %a %ld %a %d %d\n", m1, m2, n1, f1, fib(20), fib2(27));
    errno = 0; feclearexcept(FE_ALL_EXCEPT); double g = neg(t, 0); int er = errno, fl = fetestexcept(FE_INVALID | FE_DIVBYZERO) != 0; printf("%a errno %d flag %d\n", g, er == EDOM, fl);
    errno = 77; g = neg(t, 1); printf("%a errno %d\n", g, errno);
    fesetround(FE_UPWARD); g = fsum(t); fesetround(FE_TONEAREST); printf("up %a\n", g);
    return 0;
}
