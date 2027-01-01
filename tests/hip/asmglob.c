// Memory operands of inline assembly that name a global object, directly or through a pointer in memory. Compared with gcc.
#include <stdio.h>
#define N __attribute__((noinline))
#define INC(x) __asm__ volatile("addl $5, %0" : "+m"(x) : : "memory")
int ia = 1, arr[6] = {1, 2, 3, 4, 5, 6}, m2[2][3] = {{1, 2, 3}, {4, 5, 6}}; int *pi = &ia, **ppi = &pi, *tab[2] = {&ia, arr}; static int *sp = arr + 2;
struct S { int a, *p, in[3]; struct { int x, y; } q; } s = {1, arr + 1, {7, 8, 9}, {10, 11}}, *ps = &s; long adr;
N void show(const char *w) {
    printf("%s: %d | %d %d %d %d %d %d | %d %d %d %d %d %d | %d %d %d %d %d %d | %d %d %d %d %d\n", w, ia, arr[0], arr[1], arr[2], arr[3], arr[4], arr[5], m2[0][0], m2[0][1], m2[0][2], m2[1][0], m2[1][1], m2[1][2],
           s.a, s.in[0], s.in[1], s.in[2], s.q.x, s.q.y, pi == &ia, ppi == &pi, tab[0] == &ia, sp == arr + 2, s.p == arr + 1);
}
N void ptrs(void) { INC(*pi); INC(**ppi); INC(*tab[1]); INC(*sp); INC(sp[1]); INC(*(sp + 2)); INC(*s.p); INC(s.p[3]); INC(ps->a); INC(ps->q.y); INC(*ps->p); INC((*ps).in[1]); INC(*(int *)pi); }
N void objs(void) { INC(ia); INC(*&ia); INC(*(&ia)); INC(*arr); INC(arr[1]); INC(*(arr + 2)); INC(*(int *)((char *)arr + 12)); INC(*&arr[4]); INC(**m2); INC(*m2[1]); INC(m2[1][1]); INC(*(m2[1] + 2)); INC(*(*(m2 + 1) + 1));
                    INC(s.a); INC(*s.in); INC(s.in[2]); INC(*(s.in + 1)); INC(s.q.y); INC((&s)->q.x); INC(*&s.q.x); }
N void casts(void) { adr = (long)&ia; INC(*(int *)adr); INC(((int *)adr)[0]); INC(*((int *)arr + 5)); INC(((int *)m2)[4]); }
N void locals(void) { int *l = arr + 1, *k = &s.in[1], **z = &pi; char *c = (char *)arr; INC(*l); INC(l[1]); INC(*(l + 2)); INC(*k); INC(k[1]); INC(**z); INC(*(int *)(c + 20)); struct S *t = &s; INC(t->in[2]); INC(*t->in); INC(*t->p); l = pi; INC(*l); }
static inline void help(int *p) { INC(*p); INC(p[1]); } static inline void help2(struct S *p) { INC(p->q.x); INC(*p->p); }
N void inl(void) { help(arr + 1); help(pi == &ia ? arr + 3 : arr); help(sp); help(&arr[4]); help(m2[1]); help2(&s); help2(ps); }
N void imms(void) { long a, b, c, d; __asm__("leaq %c4(%%rip), %0\n\tleaq %c5(%%rip), %1\n\tleaq %c6(%%rip), %2\n\tleaq %c7(%%rip), %3" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "i"(&arr[2]), "i"(arr + 1), "i"(&s.q), "i"((char *)arr + 4));
                    printf("%d %d %d %d\n", a == (long)&arr[2], b == (long)(arr + 1), c == (long)&s.q, d == (long)&arr[1]); }
int main(void) { show("start"); ptrs(); show("ptrs"); objs(); show("objs"); casts(); show("casts"); locals(); show("locals"); inl(); show("inl"); imms(); return 0; }
