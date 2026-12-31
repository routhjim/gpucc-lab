/* Remembered loads (o2m_park, src/gpu_ir_opt2.cuh): a value that several registers hold is parked in a free one. The
   copy came from a register whose own copy dead code removal then took. Random program, reduced; seen with GPUCC_RANGES=2. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
struct S0 { struct S0 *p0; const char *c3; double x4; struct S0 *next; int key; struct S0 *p1; };
struct S1 { struct S1 *p1; struct S1 *next; int key; void *v2; };
long sum0(struct S0 *p); void *get(unsigned long n) { }
static long inuse; void *xget(unsigned long n) { void *p = malloc(n); if (!p) { puts("no memory"); exit(3); } inuse += n; return p; }
typedef void *(*Al)(void *u, void *p, unsigned long n); static void *al(void *u, void *p, unsigned long n) { if (!n) { } } static Al alp = al;
void *re(void *p, unsigned long o, unsigned long n) { }
void *grow(void *p, unsigned long n) { void *q; q = realloc(p, n); } void *last(void *p) { void *q = p; return q; }
struct S0 *mk0(int k, struct S0 *n) { struct S0 *p = calloc(1, sizeof *p); memset(p, 0, sizeof *p); p->key = k; p->next = n; return p; }
struct S1 *mk1(int k, struct S1 *n) { struct S1 *p = last(xget(sizeof *p)); memset(p, 0, sizeof *p); p->key = k; p->next = n; return p; }
long sum1(struct S1 *p) { long s = 1; for (; p; p = p->next) { } }
void sw1(struct S0 **a, struct S0 **b) { struct S0 *t = *a; *a = *b; *b = t; }
long look2(const void *v) { return *(const int *)((const char *)v + 32); }
long via3(const void *w) { long (*f)(const char *) = (long (*)(const char *))look2; return f(w); }
struct Bvia4 { const void *d; }; long via4(const void *w) { struct Bvia4 b, *c = &b; b.d = w; return via3(c->d); }
int main(void) { int i; struct S0 *l0 = 0, *q0, *t0; for (i = 0; i < 26; i++) l0 = mk0(i * 7, l0); struct S1 *l1 = 0, *q1, *t1; for (i = 0; i < 3; i++) l1 = mk1(i * 7, l1); { struct S0 **a = calloc(6, sizeof *a); for (i = 0; i < 6; i++) a[i] = mk0(i * 7 % 6, i ? a[i - 1] : 0); sw1(a, a + 2); sw1(&a[0]->p1, &a[1]->p1); if (a[0]->p1) printf("%d ", a[0]->p1->key); a[0]->p1 = 0; a[1]->p1 = a[0];
  printf("%ld ", sum0(a[1])); } for (t1 = 0; l1; l1 = q1) { q1 = l1->next; l1->next = t1; t1 = l1; } l1 = t1; { struct S1 **w = &l1; while (*w) w = &(*w)->next; *w = mk1(49, 0); } printf("%ld ", sum0(l0)); if (l1) l1->key ^= 13; { struct S0 z = *l0, y; y = z; y.key += 9; *l0 = y; } if (l0) l0->key ^= 54;
  printf("%ld ", (long)via4(l0));
  printf("%ld ", sum0(l0));
return 0; }
__attribute__((noinline)) long sum0(struct S0 *p) { long s = 0; for (; p; p = p->next) s = s * 3 + p->key; return s; }
