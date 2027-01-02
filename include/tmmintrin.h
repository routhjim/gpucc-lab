/* Made by scripts/gen_mmintrin.py: change that. The functions are those of Intel's Intrinsics Guide. */
#ifndef _GPUCC_TMMINTRIN_H
#define _GPUCC_TMMINTRIN_H
#include <pmmintrin.h>

#define _mm_hadd_epi16(a, b) __builtin_gpucc_mm(288, 0x333u, a, b)
#define _mm_hadd_epi32(a, b) __builtin_gpucc_mm(289, 0x333u, a, b)
#define _mm_hadds_epi16(a, b) __builtin_gpucc_mm(290, 0x333u, a, b)
#define _mm_hsub_epi16(a, b) __builtin_gpucc_mm(292, 0x333u, a, b)
#define _mm_hsub_epi32(a, b) __builtin_gpucc_mm(293, 0x333u, a, b)
#define _mm_hsubs_epi16(a, b) __builtin_gpucc_mm(294, 0x333u, a, b)
#define _mm_maddubs_epi16(a, b) __builtin_gpucc_mm(291, 0x333u, a, b)
#define _mm_mulhrs_epi16(a, b) __builtin_gpucc_mm(298, 0x333u, a, b)
#define _mm_shuffle_epi8(a, b) __builtin_gpucc_mm(132, 0x333u, a, b)
#define _mm_sign_epi8(a, b) __builtin_gpucc_mm(295, 0x333u, a, b)
#define _mm_sign_epi16(a, b) __builtin_gpucc_mm(296, 0x333u, a, b)
#define _mm_sign_epi32(a, b) __builtin_gpucc_mm(297, 0x333u, a, b)
#define _mm_alignr_epi8(a, b, c) __builtin_gpucc_mm(301, 0xff00c333u, a, b, c)
#define _mm_abs_epi8(a) __builtin_gpucc_mm(299, 0x33u, a)
#define _mm_abs_epi16(a) __builtin_gpucc_mm(300, 0x33u, a)
#define _mm_abs_epi32(a) __builtin_gpucc_mm(140, 0x33u, a)

#endif
