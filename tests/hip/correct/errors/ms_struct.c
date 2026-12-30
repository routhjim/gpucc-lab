// ERROR: unsupported: __attribute__((ms_struct)) layout
#include <stdio.h>
struct __attribute__((ms_struct)) s { char c; int a : 3; long long b : 5; } v;
int main(void) { v.a = 1; printf("%d\n", (int)sizeof(v)); return 0; }
