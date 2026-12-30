// ERROR: unsupported: this use of a variable-length array
/* A local array with two run-time dimensions: not implemented. */
#include <stdio.h>
int f(int n, int m) { int a[n][m]; a[n - 1][m - 1] = 5; return a[n - 1][m - 1] + (int)sizeof(a); }
int main(void) { printf("%d\n", f(3, 4)); return 0; }
