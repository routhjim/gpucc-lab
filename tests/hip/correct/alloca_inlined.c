// A static helper that calls alloca() must not be inlined: its block lives until the helper returns,
// and inlined into the caller's loop every pass would take new stack (here 20000 x 4 KB, far more
// than a stack has). gpucc knew that for __builtin_alloca but not for the plain name, which
// <alloca.h> leaves alone when __GNUC__ is not defined.
#include <alloca.h>
#include <stdio.h>
#include <string.h>
static int fill(int i) {
    if (i == 0) return 0;
    char *p = alloca(4000);
    memset(p, i & 127, 4000);
    return p[i % 4000] + p[3999];
}
static long fill_builtin(int i) {
    long *q = __builtin_alloca(2048);
    q[0] = i; q[255] = i * 2;
    return q[0] + q[255];
}
int main(void) {
    long s = 0;
    for (int i = 0; i < 20000; i++) s += fill(i) + fill_builtin(i);
    printf("%ld\n", s);
    return 0;
}
