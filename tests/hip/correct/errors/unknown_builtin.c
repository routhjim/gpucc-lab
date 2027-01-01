// ERROR: unsupported.*: a __builtin_\* function that gpucc does not implement
#include <stdio.h>
int main(void) { double a = 3.0; int r = __builtin_parity(7) + __builtin_isgreater(a, 2.0); printf("%d\n", r); return 0; }
