/* -fidle-cores: loops over a list. TAKEN ones run with overlapping iterations; for the others run.sh wants the reason after "WANT".
   Prints results that show the order whenever the order matters. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
typedef double vec[3];
typedef struct tree { struct tree *c[2]; vec at; double m; } tree;
typedef struct body { short kind; vec at; double m; vec acc; double phi; int n; struct body *next, *prev, *far; union { long l; double d; } u; unsigned few : 5; } body, *bodyp;
typedef struct { vec p; double phi0; vec a0; } acc_t;
static int g_n;
static tree *mt(int d, unsigned *s) { tree *t = calloc(1, sizeof *t); for (int i = 0; i < 3; i++) { *s ^= *s << 13; *s ^= *s >> 17; *s ^= *s << 5; t->at[i] = *s % 1000 * 0.001; } t->m = 0.5; if (d) { t->c[0] = mt(d - 1, s); t->c[1] = mt(d - 1, s); } return t; }

static acc_t walk(const tree *t, acc_t a) { double d2 = 0.01, k; vec d; if (!t) return a; for (int i = 0; i < 3; i++) { d[i] = t->at[i] - a.p[i]; d2 += d[i] * d[i]; } k = t->m / (d2 * sqrt(d2)); a.phi0 -= t->m / sqrt(d2); for (int i = 0; i < 3; i++) a.a0[i] = a.a0[i] + d[i] * k; a = walk(t->c[0], a); return walk(t->c[1], a); }
static void pull(bodyp p, const tree *t, double scale) { acc_t a; for (int i = 0; i < 3; i++) { a.p[i] = p->at[i]; a.a0[i] = 0; } a.phi0 = 0; a = walk(t, a); p->phi = a.phi0 * scale; for (int i = 0; i < 3; i++) p->acc[i] = a.a0[i]; }
static void own(body *p, int k) { int i; for (i = 0; i < k; i++) p->n = p->n * 3 + (int)p->m + i; p->n++; }          /* reads what it writes, in its own element */
static void near_(body *p) { double s = 0; for (int i = 0; i < 50; i++) s = s * 0.5 + (p->next ? p->next->m : 1) * i; p->phi = s; }   /* reads another element, a member nobody writes */
static void chain(body *p) { double s = p->prev ? p->prev->phi : 1; for (int i = 0; i < 50; i++) s = s * 0.99 + i; p->phi = s; }       /* reads the member the call before wrote: the test in the program refuses */
static void other(body *p) { p->far->phi += 1.25 * p->m; }
static void global(body *p) { g_n = g_n * 3 + p->n; }
static void link_(body *p) { if (p->next && p->next->n % 5 == 0) p->next = p->next->next; }
static void uni(body *p) { p->u.l = p->n; }
static void bits(body *p) { p->few = p->n; }
static void deref(body *p, const double *x) { p->phi = *x + p->m; }
static void say(body *p) { if (p->n == -77) puts("?"); p->phi = 2; }
static void cnt(body *p, int k) { p->n += k; }

static void run_list(body *h, const tree *t, double sc)
{
    body *p; int i = 0, j = 0; double x = 0.75;
    p = h; while (p != NULL) { pull(p, t, sc); p = p->next; i++; }                         /* TAKEN */
    for (p = h; p; p = p->next) own(p, 9);                                                 /* TAKEN */
    for (p = h; 0 != p; p = ((bodyp)p)->next) { j += 2; near_(p); }                        /* TAKEN */
    for (p = h; p; p = p->next) chain(p);                                                  /* TAKEN, plain by the test */
    for (p = h; p; p = p->next) other(p);                      /* WANT other: writes through a pointer: `p->far->phi += 1.25 * p->m` */
    for (p = h; p; p = p->next) global(p);                     /* WANT global: writes the global */
    for (p = h; p; p = p->next) link_(p);                                                  /* TAKEN, plain by the test */
    for (p = h; p; p = p->next) uni(p);                        /* WANT uni: writes through a pointer: `p->u.l = p->n` */
    for (p = h; p; p = p->next) bits(p);                       /* WANT bits: writes through a pointer: `p->few = p->n` */
    for (p = h; p; p = p->next) deref(p, &x);                  /* WANT deref: reads memory other than named members */
    for (p = h; p; p = p->next) say(p);                        /* WANT say: calls puts */
    for (p = h, i = 0; h && i < 700; i++, p = p->next ? p->next : h) cnt(p, i);   /* WANT the loop does not end at a null pointer only */
    for (p = h; p; p = p->next) { cnt(p, j); j++; }            /* WANT an argument that is not a plain local variable or a constant: `j` */
    for (p = h; p; p = p->next) { if (p->n == 3) break; cnt(p, 1); }         /* WANT another statement in the loop: `if (p->n == 3) break;` */
    for (p = h; p; p = p->prev ? p->next : p->next) cnt(p, 2);               /* WANT the loop does not step from one list element to the next */
    for (p = h; p; p = p->next) { p = p->far; cnt(p, 1); }     /* WANT the list pointer moves before the call */
    { body *volatile v; for (v = h; v; v = v->next) cnt(v, 1); }             /* WANT the list pointer is not a plain local variable */
    printf("%d %d %d\n", i, j, g_n);
}
int main(void)
{
    unsigned s = 5; tree *t = mt(7, &s); body *h = 0, *b[3000]; unsigned x = 0;
    for (int i = 0; i < 3000; i++) { body *p = b[i] = calloc(1, sizeof *p); for (int k = 0; k < 3; k++) p->at[k] = (i * (k + 7) % 1000) * 0.001; p->m = i % 13; p->n = i; p->next = h; if (h) h->prev = p; p->far = h ? h : p; h = p; }
    run_list(h, t, 1.5); run_list(b[0], t, 0.5); run_list(0, t, 0.5); run_list(h, t, 1.5);
    double a = 0, c = 0; for (int i = 0; i < 3000; i++) { a = a * 0.999 + b[i]->phi + b[i]->acc[1]; c = c * 0.998 + b[i]->n + (b[i]->next ? b[i]->next->n % 7 : 0); x = x * 31 + b[i]->few + (unsigned)b[i]->u.l; }
    printf("%a %a %u\n", a, c, x); return 0;
}
