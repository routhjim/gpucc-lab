/* Constants without initialiser placed in .rodata are zero, whatever the memory of the compiler held (GPUCC_FILL) */
#include <stdio.h>
#define RO __attribute__((section(".rodata")))
const int a[6] RO; static const long b[3] RO; const int c[4]; static const char d[9];
int f(int k) { static const int e[5] RO; return e[k]; }
int main(void) { long s = 0; volatile int n = 0; for (int i = 0; i < 6; i++) s |= (&a[n])[i]; for (int i = 0; i < 3; i++) s |= (&b[n])[i]; for (int i = 0; i < 4; i++) s |= (&c[n])[i]; for (int i = 0; i < 9; i++) s |= (&d[n])[i]; for (int i = 0; i < 5; i++) s |= f(n + i); printf("%lx\n", s); return 0; }
