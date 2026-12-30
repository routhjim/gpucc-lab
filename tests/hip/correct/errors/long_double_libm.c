// ERROR: unsupported: long double passed to or returned from the C library
#include <stdio.h>
#include <stdlib.h>
int main(void) { long double x = strtold("1.5", 0); printf("%d\n", x > 1.0L); return 0; }
