/* -mcmodel=kernel keeps "bool warn = false" as a known constant until an assignment to it is seen ahead of a
 * branch; the look-ahead stopped after 4096 tokens, so an assignment behind two long conditions was missed
 * and "if (warn) ..." was dropped (Linux amd_cppc_supported: no warning printed). */
#include <stdio.h>
#define Z4 + 0 + 0 + 0 + 0
#define Z16 Z4 Z4 Z4 Z4
#define Z64 Z16 Z16 Z16 Z16
#define Z256 Z64 Z64 Z64 Z64
#define Z1024 Z256 Z256 Z256 Z256
#define D(x) ((x) Z1024 Z1024 Z1024)   /* about 6,000 tokens */
__attribute__((noinline)) static int f(int a, int b, int c)
{
    _Bool warn = 0;
    if (!D(a)) {
        if (D(b)) {
        } else if (D(c)) {
            warn = 1;
        }
    }
    if (warn)
        puts("warn");
    return 1;
}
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
int main(void)
{
    printf("%d\n", f(0, 0, 1));
    printf("%d\n", f(0, 1, 1));
    printf("%d %d\n", g(2, 1), g(2, 0));
    return 0;
}
