// ERROR: unsupported: this use of a variable-length array
/* A parameter with an inner run-time dimension needs run-time element sizes: not implemented. */
#include <stdio.h>
int g(int n, int m, double a[n][m]) { return (int)a[n - 1][m - 1]; }
int main(void) { double b[3][4]; b[2][3] = 42; printf("%d\n", g(3, 4, b)); return 0; }
