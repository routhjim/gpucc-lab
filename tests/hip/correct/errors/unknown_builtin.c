// ERROR: unsupported.*: a __builtin_\* function that gpucc does not implement
#include <stdio.h>
int main(void) { int a[4] = {1, 2, 3, 4}; __builtin___clear_cache(a, a + 4); void *p = __builtin_apply_args(); printf("%d\n", p != 0); return 0; }
