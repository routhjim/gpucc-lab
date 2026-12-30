// ERROR: unsupported: _Complex types
/* The GNU spelling __complex__. */
#include <stdio.h>
double __complex__ z;
int main(void) { printf("%d\n", (int)sizeof(z)); return 0; }
