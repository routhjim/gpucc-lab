/* Variable-length arrays, the supported part: `T a[n]` locals, sizeof on them, VLA parameters
   with one dimension. */
#include <stdio.h>
#include <string.h>
struct P { int x; double y; };
static int sum(int n, int a[n]) { int s = 0; for (int i = 0; i < n; i++) s += a[i]; return s + (int)sizeof(a[0]); }
static int sum2(int n, const int a[static n]) { int s = 0; for (int i = 0; i < n; i++) s += a[i]; return s; }
int f(int n) {
    int a[n]; int i, s = 0;
    for (i = 0; i < n; i++) a[i] = i * i;
    for (i = 0; i < n; i++) s += a[i];
    printf("%d %d %d ", (int)sizeof(a), (int)sizeof a, (int)(sizeof(a) / sizeof(a[0])));
    return s + sum(n, a) + sum2(n, a);
}
static long g(int n, int m) {
    char buf[n + m]; struct P ps[m]; double d[n * 2];
    memset(buf, 'x', sizeof(buf)); buf[sizeof(buf) - 1] = 0;
    for (int i = 0; i < m; i++) { ps[i].x = i; ps[i].y = i * 0.5; }
    for (unsigned i = 0; i < sizeof(d) / sizeof(d[0]); i++) d[i] = i;
    long r = (long)strlen(buf) * 1000 + (long)sizeof(ps) + (long)sizeof d;
    for (int i = 0; i < m; i++) r += ps[i].x + (long)ps[i].y;
    for (int i = 0; i < n * 2; i++) r += (long)d[i];
    return r;
}
int main(void) {
    int fixed[4] = { 1, 2, 3, 4 };
    printf("%d\n", f(10));
    printf("%ld %ld %d\n", g(3, 5), g(7, 1), sum(4, fixed) + (int)sizeof(fixed));
    for (int n = 1; n < 4; n++) { short v[n]; v[n - 1] = (short)n; printf("%d:%d ", (int)sizeof(v), v[n - 1]); }
    printf("\n");
    return 0;
}
