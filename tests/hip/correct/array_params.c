/* Array parameters that are not variably modified in a way gpucc cannot handle: no error. */
#include <stdio.h>
struct P { int x; double y; };
typedef unsigned long ul;
enum { K = 3 };
static double ps(int n, struct P a[n]) { double s = 0; for (int i = 0; i < n; i++) s += a[i].x + a[i].y; return s; }
static int names(int n, const char *nm[n * 2]) { int s = 0; for (int i = 0; i < n * 2; i++) s += nm[i][0]; return s; }
static ul us(ul n, ul v[restrict n]) { ul s = 0; for (ul i = 0; i < n; i++) s += v[i]; return s; }
static int fixed(int a[K][sizeof(int)], int b[][K + 1]) { return a[2][3] + b[1][3]; }
int proto(int n, int m, double a[n][m]);
int main(void) {
    struct P p[2] = { {1, 0.5}, {2, 1.5} }; const char *nm[4] = { "a", "b", "c", "d" }; ul v[3] = { 5, 6, 7 };
    int a[K][sizeof(int)] = { [2][3] = 40 }, b[2][K + 1] = { [1][3] = 2 };
    int arr[K * 2]; arr[5] = 1;
    printf("%g %d %lu %d %d\n", ps(2, p), names(2, nm), us(3, v), fixed(a, b), arr[5] + (int)sizeof(arr));
    return 0;
}
