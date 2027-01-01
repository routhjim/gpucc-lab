/* The same fault as park.c, seen with small pointers on (-fptr32) and no ranges stage. Seed 51050 of fuzz_ptr32_select.py. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <stddef.h>
struct S0;
struct S1;
struct S2;
struct S3;
struct S0 { int key; unsigned x0; struct S0 *a4[2]; struct S3 *p2; struct S0 *next; struct S0 *p3; struct S1 *p1; };
struct S1 { struct S1 *next; int key; struct S2 *p0; long x1; void *v4; struct S1 *a3[2]; struct S2 *p2; };
struct S2 { int key; struct S2 *next; char x0; short x1; };
struct S3 { int key; struct S3 *next; struct S2 *p1; struct S3 *p0; };
long sum0(struct S0 *p);
long sum1(struct S1 *p);
long sum2(struct S2 *p);
long sum3(struct S3 *p);
void *get(unsigned long n);
void *get(unsigned long n) { void *p = malloc(n); if (!p) exit(3); return p; }static long inuse; void *xget(unsigned long n) { void *p = malloc(n); if (!p) { puts("no memory"); exit(3); } inuse += n; return p; }
typedef void *(*Al)(void *u, void *p, unsigned long n); static void *al(void *u, void *p, unsigned long n) { if (!n) { free(p); return 0; } return realloc(p, n); } static Al alp = al;
void *re(void *p, unsigned long o, unsigned long n) { void *q = alp(0, p, n); if (!q && n > 0) { q = alp(0, p, n); if (!q) return 0; } inuse = (inuse + n) - o; return q; }
void *grow(void *p, unsigned long n) { void *q; if (n < 2) return p; q = realloc(p, n); return q; } void *last(void *p) { void *q = p; return q; }

struct S0 *mk0(int k, struct S0 *n) { struct S0 *p = re(0, 0, sizeof *p); memset(p, 0, sizeof *p); p->key = k; p->next = n; return p; }
long sum0(struct S0 *p) { long s = 0; for (; p; p = p->next) { s = s * 3 + p->key; if (p->p2) s = s * 7 + p->p2->key; if (p->p3) s = s * 7 + p->p3->key; if (p->p1) s = s * 7 + p->p1->key; s += (long)p->x0; if (p->a4[0]) s = s * 5 + p->a4[0]->key; if (p->a4[1]) s = s * 5 + p->a4[1]->key; } return s; }
struct S1 *mk1(int k, struct S1 *n) { struct S1 *p = xget(sizeof *p); memset(p, 0, sizeof *p); p->key = k; p->next = n; return p; }
long sum1(struct S1 *p) { long s = 1; for (; p; p = p->next) { s = s * 3 + p->key; if (p->p0) s = s * 7 + p->p0->key; if (p->p2) s = s * 7 + p->p2->key; s += (long)p->x1; if (p->v4) s = s * 3 + ((struct S1 *)p->v4)->key; if (p->a3[0]) s = s * 5 + p->a3[0]->key; if (p->a3[1]) s = s * 5 + p->a3[1]->key; } return s; }
struct S2 *mk2(int k, struct S2 *n) { struct S2 *p = xget(sizeof *p); memset(p, 0, sizeof *p); p->key = k; p->next = n; return p; }
long sum2(struct S2 *p) { long s = 2; for (; p; p = p->next) { s = s * 3 + p->key; s += (long)p->x0; s += (long)p->x1; } return s; }
struct S3 *mk3(int k, struct S3 *n) { struct S3 *p = malloc(sizeof(struct S3)); memset(p, 0, sizeof *p); p->key = k; p->next = n; return p; }
long sum3(struct S3 *p) { long s = 3; for (; p; p = p->next) { s = s * 3 + p->key; if (p->p1) s = s * 7 + p->p1->key; if (p->p0) s = s * 7 + p->p0->key; } return s; }
void sw1(struct S3 **a, struct S3 **b) { struct S3 *t = *a; *a = *b; *b = t; }
long look2(const void *v) { const unsigned char *c = v; return c[0] + 256 * c[1]; }
long via3(const void *w) { long (*f)(const void *) = look2; return f(w); }
union U4 { struct S1 s; int w[60]; };
int main(void) {
 int i;
 struct S0 *l0 = 0, *q0, *t0; for (i = 0; i < 34; i++) l0 = mk0(i * 4, l0);
 struct S1 *l1 = 0, *q1, *t1; for (i = 0; i < 31; i++) l1 = mk1(i * 1, l1);
 struct S2 *l2 = 0, *q2, *t2; for (i = 0; i < 30; i++) l2 = mk2(i * 8, l2);
 struct S3 *l3 = 0, *q3, *t3; for (i = 0; i < 25; i++) l3 = mk3(i * 9, l3);
 { struct S3 **a = get(8 * sizeof *a); for (i = 0; i < 8; i++) a[i] = mk3(i * 7 % 8, i ? a[i - 1] : 0); sw1(a, a + 4); sw1(&a[0]->next, &a[1]->next); if (a[0]->next) printf("%d ", a[0]->next->key); a[0]->next = 0; a[1]->next = a[0]; printf("%ld ", sum3(a[1])); }
 printf("%ld ", sum2(l2));
 { struct S3 ***t = malloc(4 * sizeof *t); int j; for (i = 0; i < 4; i++) { struct S3 **a = calloc(9, sizeof *a); t[i] = a; for (j = 0; j < 3; j++) t[i][j] = mk3(i * 9 + j, l3); } printf("%d %d ", t[3][2]->key, (*t[1])->key); l3 = t[2][1]; }
 { union U4 u; memset(&u, 0, sizeof u); u.s = *l1; printf("%d ", u.w[2]); }
 for (q0 = l0; q0; q0 = q0->next) q0->p2 = l3;
 if (l0) l0->key ^= 53;
 for (q1 = l1; q1; q1 = q1->next) q1->p0 = l2;
 { struct S3 **a = get(30 * sizeof(struct S3 *)); for (i = 0; i < 30; i++) a[i] = mk3(i * 7 % 30, i ? a[i - 1] : 0); printf("%ld %ld ", sum3(a[29]), sum3(a[4])); l3 = a[15]; }
 printf("%ld ", (long)via3(l0));
 printf("%ld ", sum3(l3));
 printf("%ld ", sum0(l0));
 printf("%ld ", sum1(l1));
 printf("%ld ", sum2(l2));
 printf("%ld ", sum3(l3));
 puts(""); return 0;
}
