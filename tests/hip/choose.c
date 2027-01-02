// __builtin_choose_expr with __builtin_constant_p and __builtin_types_compatible_p, at file scope and in functions: the condition is
// settled when the source is read, so a parameter is no constant there, also in a copy of the function that gets a number for it.
int printf(const char *, ...);
int y;
enum { G = 7 };
int z1 = __builtin_choose_expr(!__builtin_constant_p(y), 3, 4);
int z2 = __builtin_choose_expr(__builtin_constant_p(y), 3, 4);
int z3 = __builtin_choose_expr(__builtin_constant_p(G), 3, 4);
int z4 = __builtin_choose_expr(__builtin_constant_p(5 + G) && !__builtin_constant_p(y), 3, 4);
int z5 = __builtin_choose_expr(__builtin_types_compatible_p(__typeof__(y), int), 3, 4);
int z6 = __builtin_choose_expr(__builtin_types_compatible_p(__typeof__(y), long), 3, 4);
int z7 = __builtin_choose_expr(__builtin_types_compatible_p(int[], int[5]), __builtin_choose_expr(__builtin_constant_p(y), 1, 2), 4);
int z8[__builtin_choose_expr(__builtin_constant_p(y), 2, 5)];
struct s { int a[__builtin_choose_expr(!__builtin_constant_p(y), 6, 1)]; } s1;
int f1(int x) { return __builtin_choose_expr(!__builtin_constant_p(x), 3, y++); }
static int f2(int x) { return __builtin_choose_expr(__builtin_constant_p(x), y++, x + 1); }
static inline int f3(int x, int w) { return __builtin_choose_expr(__builtin_constant_p(x + w), y++, x * w); }
static int f4(const int x) { return __builtin_choose_expr(!__builtin_constant_p(x * 2 + 1), 10, 20) + __builtin_choose_expr(!__builtin_constant_p((x)), 1, 2); }
static int f5(int x) { enum { L = 9 }; return __builtin_choose_expr(__builtin_constant_p(L), x, y++); }
static int f6(int x) { int t[__builtin_choose_expr(__builtin_constant_p(x), 3, 8)]; return sizeof t; }
static int f7(int x) { static int k = __builtin_choose_expr(__builtin_constant_p(y), 30, 40); return k + x; }
static int f8(long x) { return __builtin_choose_expr(__builtin_types_compatible_p(__typeof__(x), long) && !__builtin_constant_p(x), 5, y++); }
static int f9(int x) { int a = 1, b = 2; __builtin_choose_expr(__builtin_constant_p(x), a, b) = 50; return a * 100 + b; }
static int f10(int x) { return sizeof(__builtin_choose_expr(__builtin_constant_p(x), (char)1, 1.0)); }
#define KIND(x) __builtin_choose_expr(__builtin_types_compatible_p(__typeof__(x), double), 1, \
                __builtin_choose_expr(__builtin_types_compatible_p(__typeof__(x), char *), 2, \
                __builtin_choose_expr(__builtin_constant_p(x), 3, 4)))
static int f11(int i, double d, char *p) { return KIND(i) * 1000 + KIND(d) * 100 + KIND(p) * 10 + KIND(8); }
int main(void) {
    printf("%d %d %d %d %d %d %d %d %d\n", z1, z2, z3, z4, z5, z6, z7, (int)(sizeof z8 / sizeof *z8), (int)(sizeof s1.a / sizeof(int)));
    int n = f1(4); printf("%d %d\n", n, y);
    n = f2(5); printf("%d %d\n", n, y);
    n = f3(6, 7); printf("%d %d\n", n, y);
    printf("%d %d %d %d %d\n", f4(3), f5(11), f6(2), f7(1), f8(1L));
    printf("%d %d %d\n", f9(3), f10(4), f11(1, 2.0, "x"));
    for (int i = 0; i < 3; i++) { n = __builtin_choose_expr(__builtin_constant_p(i), y++, i + 2); printf("%d %d\n", n, y); }
    { int q = 5; n = __builtin_choose_expr(__builtin_constant_p(q), y++, q); printf("%d %d\n", n, y); }
    return 0;
}
