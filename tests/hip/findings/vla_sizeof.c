#include <stdio.h>
int f(int n) { int a[n]; int i, s = 0; for (i = 0; i < n; i++) a[i] = i * i; for (i = 0; i < n; i++) s += a[i]; printf("%d ", (int)sizeof(a)); return s; }
int main(void) { printf("%d\n", f(10)); return 0; }
