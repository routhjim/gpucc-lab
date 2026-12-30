/* A function-like macro reached through an object-like alias (`#define DIV_ROUND_UP
   __KERNEL_DIV_ROUND_UP`), used again inside its own arguments, inside other macros, and in a
   alias to a plain function used from a function-like macro. */
#include <stdio.h>
#define __KERNEL_DIV_ROUND_UP(n, d) (((n) + (d) - 1) / (d))
#define DIV_ROUND_UP __KERNEL_DIV_ROUND_UP
#define MAXT(a, b) ((a) > (b) ? (a) : (b))
#define COLS_A DIV_ROUND_UP(64, 24)
#define COLS_B DIV_ROUND_UP(100, 30)
#define COLS MAXT(COLS_A, COLS_B)
#define FL(x) x
#define AL FL
#define OUTER(x) (DIV_ROUND_UP(x, 4) + 1)
#define ALIAS2 DIV_ROUND_UP
#define OUT3(a, b) (ALIAS2(a, b) * ALIAS2(b, a))
#define CALL(f, ...) f(__VA_ARGS__)
#define OUT4(x) CALL(DIV_ROUND_UP, x, 3)
#define ID(x) x
#define OUT5(x) ID(DIV_ROUND_UP)(x, 5)
#define OUT6(x) ID(DIV_ROUND_UP(x, 5))
#define NEST(x) OUTER(OUTER(x))
static int foo2(int x) { return x * 100; }
#define foo foo2
#define foo3(x) (foo(x) + 1)
static inline int f7(int n) { return DIV_ROUND_UP(n, 7); }
int main(void) {
    int n = 50, a = 10;
    printf("%d %d %d %d\n", DIV_ROUND_UP(n, COLS_A), DIV_ROUND_UP(n, COLS), DIV_ROUND_UP(DIV_ROUND_UP(n, 3), 2), AL(AL(n) + AL(1)));
    printf("%d %d %d %d %d %d %d %d\n", OUTER(a), OUT3(a, 3), OUT4(a), OUT5(a), OUT6(a), f7(a), NEST(a), DIV_ROUND_UP(a, 6));
    printf("%d %d\n", foo3(2), DIV_ROUND_UP(ALIAS2(n, COLS), ALIAS2(COLS, 2)));
    return 0;
}
