// The address of a named object in the operand (GPUCC_RIPMEM): an address that is used and also stored must stay in its register, even when the store
// that reads it has become an access by name itself (`p = &x; r = p->a;` with p global).
#include <stdio.h>
#define N __attribute__((noinline))
struct S { int a; long b; } x = {3, 4}, y = {5, 6}, *p, *q; int i = 7, j = 8, *pi, *pj; long l; void *v[2]; unsigned long u;
N int use1(int k) { struct S *t = &x; p = t; t->a = k; return t->a + 1; }
N long use2(long k) { struct S *t = &y; t->b = k; q = t; t->a = 9; return q->b + t->a; }
N int use3(int k) { int *t = &i; pi = t; *t += k; return *pi; }
N int use4(int k) { int *t = &j; *t = k; pj = t; return *t; }
N int use5(void) { struct S *t = &x; v[0] = t; v[1] = t; return t->a; }
N unsigned long use6(void) { int *t = &i; u += (unsigned long)t; return u - (unsigned long)t + *t; }
N long use7(void) { struct S *t = &y; p = t; l = t->b; return l + t->a; }
N int use8(void) { x.a = 21; p = &x; return p->a; }
N long use9(void) { y.a = 1; y.b = 7; x = y; p = &x; printf("%d", p->a); printf(" %ld\n", p->b); return p->b; }
N int use10(int k) { pi = &i; *pi = k; return *pi + i; }
N long use11(int k) { q = &y; q->a = k; q->b = k + 1; return q->a + q->b; }
N int use12(int k) { v[1] = &j; *(int *)v[1] = k; return j; }
N int chain(int k) { int *t; pi = t = &j; *t = k; return *t + 1; }          // these four were wrong: pi, p got what happened to be in the register
N int inner(int k) { *(pi = &j) = k; return j; }
N int first(int k) { return (pi = &i)[0] + k; }
N long both(int k) { struct S *t = p = &y; t->a = k; t->b = k; return t->a + t->b; }
#define T(e, c) do { long r_ = (long)(e); printf("%s %ld %d\n", #e, r_, c); } while (0)
int main(void) {
    T(use1(5), p == &x && p->a == 5); T(use2(6), q == &y); T(use3(2), pi == &i); T(use4(3), pj == &j); T(use5(), v[0] == &x && v[1] == &x); T(use6(), u == (unsigned long)&i); T(use7(), p == &y);
    T(use8(), p == &x); T(use9(), p == &x); T(use10(4), pi == &i); T(use11(6), q == &y); T(use12(11), v[1] == &j);
    T(chain(3), pi == &j); pi = 0; T(inner(5), pi == &j); pi = 0; T(first(5), pi == &i); p = 0; T(both(5), p == &y); return 0;
}
