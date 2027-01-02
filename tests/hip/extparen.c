// `__extension__` in front of an expression in parentheses is no cast: (__extension__ ({ ... })), as in the macros of glibc.
#include <stdio.h>
#undef __extension__     // (glibc defines it away for a compiler without __GNUC__)
typedef int num;
static int g(int a) { return a + 1; }
static int tab[300] = { [97] = 65, [98] = 66 };
static int *loc(void) { return tab; }
#define BODY(c) (__extension__ ({ int r_; if (sizeof(c) > 1) { if (__builtin_constant_p(c)) { int c_ = (c); r_ = c_ < -128 || c_ > 255 ? c_ : loc()[c_]; } else r_ = g(c); } else r_ = loc()[(int)(c)]; r_; }))
#define MAX(a, b) __extension__ ({ __typeof__(a) a_ = (a); __typeof__(b) b_ = (b); a_ > b_ ? a_ : b_; })
static int s1 = (__extension__ (3 + 4)), s2 = (__extension__ (int)5.5), s3[(__extension__ (2)) + 1];
enum { E1 = (__extension__ (7)), E2 = (__extension__ sizeof(int)) };
struct s { __extension__ union { int a; __extension__ struct { short b, c; }; }; __extension__ long long d; };
int main(int argc, char **argv) {
    int x = (__extension__ ({ int r; r = g(3); r; }));
    int y = (__extension__ (g(argc))) + (__extension__ g(5)) * (__extension__ 2) - (__extension__ -argc);
    __extension__ long long z = (__extension__ (long long)argc) << 40;
    __extension__ num w = (__extension__ (num)7.9);
    __extension__ ({ x++; });
    (__extension__ ({ y += 2; }));
    (void)(__extension__ ({ y += 3; }));
    printf("%d %d %lld %d\n", x, y, z, w);
    printf("%d %d %d\n", BODY('a'), BODY('b'), BODY(argc + 1));
    printf("%d %d\n", (MAX(x, y)), (__extension__ (MAX(y, 100)) + 1));
    printf("%d %d %zu %d %d\n", s1, s2, sizeof s3, E1, E2);
    struct s v = { .b = 1, .c = 2, .d = 3 };
    printf("%d %lld %zu\n", v.a, v.d, sizeof(long long));
    num *p = (__extension__ (num *)&v), *q = (__extension__ __extension__ (&v.a));
    printf("%d %d %s\n", p[0], p == q, (__extension__ ("text")));
    if ((__extension__ ({ int r = argc; r; })) && !(__extension__ (argc - 1))) printf("yes\n");
    for (int i = (__extension__ ({ 1; })); i < (__extension__ ({ 4; })); i++) printf("%d ", i);
    int c = 7, d = 9, *r = & __extension__ (c), *t = &(__extension__ d), *u = & __extension__ __extension__ (v.a);
    printf("\n%d %d %d ", *r, *t, *u);
    __extension__ (c) = 5; *& __extension__ (d) = 3; (__extension__ (c))++; (__extension__ v).d = 8; (__extension__ p)[1] = 4; ++__extension__ (d);
    printf("%d %d %lld %d %zu\n", c, d, v.d, p[1], sizeof(__extension__ (c)));
    return (__extension__ ({ argc - 1; }));
}
