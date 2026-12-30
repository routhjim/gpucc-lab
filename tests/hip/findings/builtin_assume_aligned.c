// MISSING FEATURE (clear error: "unsupported: a __builtin_* function that gpucc does not implement"):
// __builtin_assume_aligned(p, n), which only has to return p. Found in xz (liblzma/check/crc_common.h
// via HAVE___BUILTIN_ASSUME_ALIGNED); speclike.py switches the config macro off for both compilers.
// Expected output: 7
#include <stdio.h>
int first(const int *p) { const int *q = __builtin_assume_aligned(p, 4); return q[0]; }
int main(void) { int a[2] = {7, 8}; printf("%d\n", first(a)); return 0; }
