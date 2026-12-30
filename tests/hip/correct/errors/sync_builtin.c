// ERROR: unsupported: __sync_\* / __atomic_\* builtins
#include <stdio.h>
int main(void) { int v = 5; __sync_fetch_and_add(&v, 2); printf("%d\n", v); return 0; }
