// ERROR: unsupported: this use of a variable-length array
/* A pointer to a variable-length array: not implemented. */
#include <stdio.h>
int f(int n, double *d) { double (*p)[n] = (double (*)[n])d; return (int)p[1][0]; }
int main(void) { double b[8] = { 0, 1, 2, 3, 4, 5, 6, 7 }; printf("%d\n", f(4, b)); return 0; }
