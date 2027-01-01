/* Made by scripts/gen_mmintrin.py: change that. The functions are those of Intel's Intrinsics Guide. */
#ifndef _GPUCC_WMMINTRIN_H
#define _GPUCC_WMMINTRIN_H
#include <emmintrin.h>

#define _mm_aesenc_si128(a, b) __builtin_gpucc_mm(324, 0x333, a, b)
#define _mm_aesenclast_si128(a, b) __builtin_gpucc_mm(325, 0x333, a, b)
#define _mm_aesdec_si128(a, b) __builtin_gpucc_mm(326, 0x333, a, b)
#define _mm_aesdeclast_si128(a, b) __builtin_gpucc_mm(327, 0x333, a, b)
#define _mm_aesimc_si128(a) __builtin_gpucc_mm(323, 0x33, a)
#define _mm_aeskeygenassist_si128(a, b) __builtin_gpucc_mm(328, 0xc33, a, b)
#define _mm_clmulepi64_si128(a, b, c) __builtin_gpucc_mm(329, 0xc333, a, b, c)

#endif
