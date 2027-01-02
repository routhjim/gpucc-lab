/* Made by scripts/gen_mmintrin.py: change that. The functions are those of Intel's Intrinsics Guide. */
#ifndef _GPUCC_PMMINTRIN_H
#define _GPUCC_PMMINTRIN_H
#include <emmintrin.h>

#define _mm_addsub_ps(a, b) __builtin_gpucc_mm(284, 0x111u, a, b)
#define _mm_addsub_pd(a, b) __builtin_gpucc_mm(285, 0x222u, a, b)
#define _mm_hadd_ps(a, b) __builtin_gpucc_mm(280, 0x111u, a, b)
#define _mm_hadd_pd(a, b) __builtin_gpucc_mm(281, 0x222u, a, b)
#define _mm_hsub_ps(a, b) __builtin_gpucc_mm(282, 0x111u, a, b)
#define _mm_hsub_pd(a, b) __builtin_gpucc_mm(283, 0x222u, a, b)
#define _mm_movehdup_ps(a) __builtin_gpucc_mm(62, 0x11u, a)
#define _mm_moveldup_ps(a) __builtin_gpucc_mm(286, 0x11u, a)
#define _mm_movedup_pd(a) __builtin_gpucc_mm(52, 0x22u, a)
#define _mm_loaddup_pd(a) __builtin_gpucc_mm(52, 0xb2u, a)
#define _mm_lddqu_si128(a) __builtin_gpucc_mm(287, 0xb3u, a)
#define _MM_DENORMALS_ZERO_MASK 0x0040
#define _MM_DENORMALS_ZERO_ON 0x0040
#define _MM_DENORMALS_ZERO_OFF 0x0000
#define _MM_GET_DENORMALS_ZERO_MODE() (_mm_getcsr() & _MM_DENORMALS_ZERO_MASK)
#define _MM_SET_DENORMALS_ZERO_MODE(m) _mm_setcsr((_mm_getcsr() & ~_MM_DENORMALS_ZERO_MASK) | (m))

#endif
