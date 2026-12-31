/* Functions with the names of library functions but other types (here: reached through asm labels)
   are called as declared; fabs / sqrt are expanded in line only for the library's declarations. */
#include <stdio.h>
int my_isqrt(int x) { int r = 0; while ((r + 1) * (r + 1) <= x) r++; return r; }
int my_iabs(int x) { return x < 0 ? -x : x; }
extern int sqrtf(int) __asm__("my_isqrt");
extern int fabs(int) __asm__("my_iabs");
int main(void) { volatile int a = 17, b = -5; printf("%d %d\n", sqrtf(a), fabs(b)); return 0; }
