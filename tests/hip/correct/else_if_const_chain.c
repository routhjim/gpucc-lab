// `if (a) x; else if (1) return n;` : the statements after the chain are reachable through `x`.
// gpucc took the constant-true `return` as ending the whole chain and dropped everything after it
// (x264, encoder/rdo.c, the TRELLIS_COEF macros: trellis_coef1_0 returned after its first node).
#include <stdio.h>
__attribute__((noinline)) int f(long *p, int n) {
    if (p[1] >= 0) n += 10; else if (1) return n;
    n += 100;
    return n;
}
__attribute__((noinline)) int g(long *p, int n) {
    if (!0 || p[0] >= 0) n += 1; else if (!0) return n;
    if (!1 || p[1] >= 0) n += 10; else if (!0) return n;
    if (!2 || p[2] >= 0) n += 100; else if (!0) return n;
    return n;
}
__attribute__((noinline)) int h(long *p, int n) {          /* constant-false link in the middle of a chain */
    if (p[0] < 0) n += 1; else if (0) return -1; else if (p[1] < 0) n += 10; else { n += 1000; }
    n += 100;
    return n;
}
__attribute__((noinline)) int k(int a) {                    /* a chain that really ends: nothing after it runs */
    if (a) return 1; else if (1) return 2;
    return 3;
}
int main(void) {
    long a[3] = {1, 1, 1}, b[3] = {1, -1, 1}, c[3] = {1, 1, -1}, d[3] = {-1, -1, -1};
    printf("%d %d\n", f(a, 0), f(b, 0));
    printf("%d %d %d\n", g(a, 0), g(b, 0), g(c, 0));
    printf("%d %d %d\n", h(a, 0), h(b, 0), h(d, 0));
    printf("%d %d\n", k(0), k(1));
    return 0;
}
