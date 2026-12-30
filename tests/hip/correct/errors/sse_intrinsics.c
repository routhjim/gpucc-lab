// ERROR: unsupported: SSE/AVX intrinsics
/* The _mm_* intrinsics of <xmmintrin.h> are not implemented. */
#include <stdio.h>
#include <xmmintrin.h>
int main(void) { __m128 a = _mm_set1_ps(1.5f), b = _mm_add_ps(a, a); float f[4]; _mm_storeu_ps(f, b); printf("%g\n", f[0]); return 0; }
