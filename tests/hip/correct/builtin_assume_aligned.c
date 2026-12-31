/* __builtin_assume_aligned(p, n [, offset]) returns p (found in xz, liblzma/check/crc_common.h). */
#include <stdio.h>
int first(const int *p) { const int *q = __builtin_assume_aligned(p, 4); return q[0]; }
int second(const char *p) { const char *q = __builtin_assume_aligned(p + 1, 16, 1); return q[0]; }
int main(void) { int a[2] = {7, 8}; printf("%d %d\n", first(a), second("xy")); return 0; }
