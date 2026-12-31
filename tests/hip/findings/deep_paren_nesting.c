/* OPEN (found 2026-12-30): an expression nested 64 macro levels deep (128 parentheses) compiles without a
 * message and gives 0 0; gcc gives 5 0. At 32 levels it is right. Not from real code: found while writing
 * tests/hip/kernel/known_local_far_assign.c. Expected: correct code or a refusal. */
#include <stdio.h>
#define A(x) ((x) + 0 * (1 + 2 + 3 + 4))
#define B(x) A(A(A(A(x))))
#define C(x) B(B(B(B(x))))
#define D(x) C(C(C(x)))
__attribute__((noinline)) static int g(int a, int b)
{
    int n = 0;
    while (D(a) > 0) {
        if (D(b))
            n = 5;
        a--;
    }
    return n;
}
int main(void) { printf("%d %d\n", g(2, 1), g(2, 0)); return 0; }
