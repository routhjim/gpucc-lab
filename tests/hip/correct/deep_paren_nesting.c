/* 64 macros one in the other: the text was cut off where the expander's stack ended (0 0 in place of 5 0). The same happened in module_init of the
 * kernel, where part of a name was lost. Now such a call is expanded a second time with a large stack (k_pp_expand_big). */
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
