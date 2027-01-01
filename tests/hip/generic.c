#include <stdio.h>
#define G(x) _Generic((x), _Bool: 1, char: 2, signed char: 3, unsigned char: 4, short: 5, unsigned short: 6, int: 7, unsigned: 8, long: 9, unsigned long: 10, long long: 11, unsigned long long: 12, float: 13, double: 14, long double: 15, default: 0)
#define P(x) _Generic((x), int *: 1, const int *: 2, volatile int *: 3, const volatile int *: 4, char *: 5, const char *: 6, void *: 7, const void *: 8, signed char *: 9, unsigned char *: 10, long *: 11, long long *: 12, int **: 13, const int **: 14, int *const *: 15, default: 0)
struct s { int a; const int b; const char *n; char c; long long ll; int bf : 3; }; enum e { A, B }; enum n { N = -1 };
int f(int); const int *cf(void); long long llf(void);
typedef const int CI; typedef long long LL; typedef int *IP;
int main(void) {
  char c = 0; signed char sc = 0; unsigned char uc = 0; long l = 0; long long ll = 0; unsigned long long ull = 0; unsigned long ul = 0; _Bool b = 0; short s = 0; float fl = 0; enum e en = A; enum n nn = N;
  const int ci = 0; volatile int vi = 0; int i = 0; const int *cp = 0; int *p = 0; volatile int *vp = 0; const volatile int *cvp = 0; const char *cs = 0; char *ch = 0; int **pp = 0; const int **cpp = 0; int *const *pcp = 0; struct s st = {0}, *sp = &st; const struct s *csp = &st; CI *cip = 0; const int ca[3] = {0}; int a[3]; const IP kip = 0; LL *llp = 0; const LL cll = 0;
  printf("%d %d %d %d %d %d %d %d %d %d %d\n", G(c), G(sc), G(uc), G(l), G(ll), G(ull), G(ul), G(b), G(s), G(fl), G(en));
  printf("%d %d %d %d %d %d %d\n", G('a'), G(1L), G(1LL), G(1ULL), G(1UL), G(nn), G(ci));
  printf("%d %d %d %d %d %d %d %d\n", G(c + c), G(ll + l), G(ll + 1), G(-ll), G(l * ull), G((long long)i), G((char)i), G(i ? ll : l));
  printf("%d %d %d %d %d %d %d\n", G(st.c), G(st.ll), G(csp->b), G(llf()), G(*llp), G(cll), G(+c));
  printf("%d %d %d %d %d %d %d %d\n", P(p), P(cp), P(vp), P(cvp), P(cs), P(ch), P(pp), P(cpp));
  printf("%d %d %d %d %d %d %d %d\n", P(&i), P(&ci), P(&vi), P(ca), P(a), P("s"), P(pcp), P(cip));
  printf("%d %d %d %d %d %d %d\n", P(&st.b), P(&csp->a), P(sp->n), P(cf()), P(kip), P(&c), P(&sc));
  printf("%d %d %d %d %d %d\n", P((const int *)p), P((void *)0), P((const void *)p), P(&l), P(&ll), P(&ca[1]));
  printf("%d %d\n", _Generic(i, const int: 1, int: 2), _Generic(f, int (*)(int): 1, default: 2));
  printf("%d %d %d\n", _Generic(&i, int *: 1, default: 2), _Generic(cp + 1, const int *: 1, int *: 2), _Generic(&*cp, int *: 1, const int *: 2));
  return 0;
}
