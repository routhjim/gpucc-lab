// ERROR: unsupported: _Complex types
#include <stdio.h>
#include <complex.h>
int main(void) { double _Complex z = 1.0 + 2.0 * I, w = z * z + 0.5; printf("%g %g %d\n", creal(w), cimag(w), (int)sizeof(z)); return 0; }
