// ERROR: a type with __attribute__((vector_size))
#include <stdio.h>
typedef float v4 __attribute__((vector_size(16)));
int main(void) { v4 a = {1, 2, 3, 4}, b = {10, 20, 30, 40}; v4 c = a + b; float* p = (float*)&c; printf("%g %g %g %g %d\n", p[0], p[1], p[2], p[3], (int)sizeof(v4)); return 0; }
