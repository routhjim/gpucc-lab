// ERROR: unsupported: an SSE/AVX intrinsic
/* SSE to SSE4.2, AVX, AVX2 and FMA are there, AVX-512 is not. */
#include <stdio.h>
#include <immintrin.h>
int main(void) { __m512i a = _mm512_set1_epi32(3); int r[16]; _mm512_storeu_si512(r, a); printf("%d\n", r[5]); return 0; }
