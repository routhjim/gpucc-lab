// Links that lead through a value just loaded, `l0->next = q0->next` with q0 = l0->next, in a function with more values than
// registers (a program of the random generator, tools/gen). The optimiser once took the second load for a repetition of the
// first: the register the address had been in held the value by then, and the freed node stayed in the list. Compared with gcc.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <stddef.h>
struct S0;
struct S1;
struct S2;
struct S0 { struct S0 *next; int key; const char *c0; };
struct S1 { int x0; struct S1 *next; int key; };
struct S2 { struct S2 *p1; int key; struct S2 *next; struct S0 *p2; short x3; struct S0 *p0; struct S2 *p4; };
long sum0(struct S0 *p);
long sum1(struct S1 *p);
long sum2(struct S2 *p);
void *get(unsigned long n);
void *get(unsigned long n) { void *p = malloc(n); if (!p) exit(3); return p; }static long inuse; void *xget(unsigned long n) { void *p = malloc(n); if (!p) { puts("no memory"); exit(3); } inuse += n; return p; }
typedef void *(*Al)(void *u, void *p, unsigned long n); static void *al(void *u, void *p, unsigned long n) { if (!n) { free(p); return 0; } return realloc(p, n); } static Al alp = al;
void *re(void *p, unsigned long o, unsigned long n) { void *q = alp(0, p, n); if (!q && n > 0) { q = alp(0, p, n); if (!q) return 0; } inuse = (inuse + n) - o; return q; }
void *grow(void *p, unsigned long n) { void *q; if (n < 2) return p; q = realloc(p, n); return q; } void *last(void *p) { void *q = p; return q; }

struct S0 *mk0(int k, struct S0 *n) { struct S0 *p = grow(xget(4), sizeof *p); memset(p, 0, sizeof *p); p->key = k; p->next = n; return p; }
long sum0(struct S0 *p) { long s = 0; for (; p; p = p->next) { s = s * 3 + p->key; if (p->c0) s = s * 3 + p->c0[0]; } return s; }
struct S1 *mk1(int k, struct S1 *n) { struct S1 *p = last(xget(sizeof *p)); memset(p, 0, sizeof *p); p->key = k; p->next = n; return p; }
long sum1(struct S1 *p) { long s = 1; for (; p; p = p->next) { s = s * 3 + p->key; s += (long)p->x0; } return s; }
struct S2 *mk2(int k, struct S2 *n) { struct S2 *p = grow(xget(4), sizeof *p); memset(p, 0, sizeof *p); p->key = k; p->next = n; return p; }
long sum2(struct S2 *p) { long s = 2; for (; p; p = p->next) { s = s * 3 + p->key; if (p->p1) s = s * 7 + p->p1->key; if (p->p2) s = s * 7 + p->p2->key; if (p->p0) s = s * 7 + p->p0->key; if (p->p4) s = s * 7 + p->p4->key; s += (long)p->x3; } return s; }
int cmp1(const void *a, const void *b) { const struct S0 *x = a, *y = b; return x->key < y->key ? -1 : x->key > y->key; }
void sw2(struct S0 **a, struct S0 **b) { struct S0 *t = *a; *a = *b; *b = t; }
struct Twin3 { long next; int key; long c0; };
long look4(const void *v) { const struct Twin3 *t = v; return t->key; }
int va5(int n, ...) { va_list a; long *w; va_start(a, n); w = va_arg(a, long *); va_end(a); return ((int *)w)[4]; }
int main(void) {
 int i;
 struct S0 *l0 = 0, *q0, *t0; for (i = 0; i < 18; i++) l0 = mk0(i * 9, l0);
 struct S1 *l1 = 0, *q1, *t1; for (i = 0; i < 14; i++) l1 = mk1(i * 6, l1);
 struct S2 *l2 = 0, *q2, *t2; for (i = 0; i < 7; i++) l2 = mk2(i * 7, l2);
 printf("%ld ", sum0(l0));
 printf("%ld ", sum2(l2));
 { struct S1 ***t = malloc(4 * sizeof *t); int j; for (i = 0; i < 4; i++) { struct S1 **a = calloc(5, sizeof(struct S1 *)); t[i] = a; for (j = 0; j < 3; j++) t[i][j] = mk1(i * 9 + j, l1); } printf("%d %d ", t[3][2]->key, (*t[1])->key); l1 = t[2][1]; }
 printf("%ld ", sum1(l1));
 { struct S0 *a = calloc(12, sizeof *a); for (i = 0; i < 12; i++) a[i].key = i * 5 % 12; qsort(a, 12, sizeof *a, cmp1); for (i = 0; i < 12; i++) a[i].next = i ? a + i - 1 : 0; printf("%ld ", sum0(a + 11)); }
 for (t1 = 0; l1; l1 = q1) { q1 = l1->next; l1->next = t1; t1 = l1; } l1 = t1;
 { struct S0 **a = get(12 * sizeof *a); for (i = 0; i < 12; i++) a[i] = mk0(i * 7 % 12, i ? a[i - 1] : 0); sw2(a, a + 10); sw2(&a[0]->next, &a[1]->next); if (a[0]->next) printf("%d ", a[0]->next->key); a[0]->next = 0; a[1]->next = a[0]; printf("%ld ", sum0(a[1])); }
 printf("%ld ", (long)look4(l0));
 printf("%d ", va5(1, (void *)l1));
 if (l0 && l0->next) { q0 = l0->next; l0->next = q0->next; free(q0); }
 printf("%ld ", sum0(l0));
 printf("%ld ", sum1(l1));
 printf("%ld ", sum2(l2));
 puts(""); return 0;
}
