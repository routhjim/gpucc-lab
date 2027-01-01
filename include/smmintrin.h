/* Made by scripts/gen_mmintrin.py: change that. The functions are those of Intel's Intrinsics Guide. */
#ifndef _GPUCC_SMMINTRIN_H
#define _GPUCC_SMMINTRIN_H
#include <tmmintrin.h>

#define _mm_blend_epi16(a, b, c) __builtin_gpucc_mm(302, 0xc333, a, b, c)
#define _mm_blendv_epi8(a, b, c) __builtin_gpucc_mm(55, 0x3333, a, b, c)
#define _mm_mpsadbw_epu8(a, b, c) __builtin_gpucc_mm(307, 0xc333, a, b, c)
#define _mm_packus_epi32(a, b) __builtin_gpucc_mm(138, 0x333, a, b)
#define _mm_mul_epi32(a, b) __builtin_gpucc_mm(75, 0x333, a, b)
#define _mm_mullo_epi32(a, b) __builtin_gpucc_mm(74, 0x333, a, b)
#define _mm_cmpeq_epi64(a, b) __builtin_gpucc_mm(84, 0x333, a, b)
#define _mm_min_epi8(a, b) __builtin_gpucc_mm(89, 0x333, a, b)
#define _mm_min_epi32(a, b) __builtin_gpucc_mm(90, 0x333, a, b)
#define _mm_min_epu16(a, b) __builtin_gpucc_mm(310, 0x333, a, b)
#define _mm_min_epu32(a, b) __builtin_gpucc_mm(92, 0x333, a, b)
#define _mm_max_epi8(a, b) __builtin_gpucc_mm(93, 0x333, a, b)
#define _mm_max_epi32(a, b) __builtin_gpucc_mm(94, 0x333, a, b)
#define _mm_max_epu16(a, b) __builtin_gpucc_mm(309, 0x333, a, b)
#define _mm_max_epu32(a, b) __builtin_gpucc_mm(96, 0x333, a, b)
#define _mm_cvtepi8_epi16(a) __builtin_gpucc_mm(115, 0x33, a)
#define _mm_cvtepi8_epi32(a) __builtin_gpucc_mm(116, 0x33, a)
#define _mm_cvtepi8_epi64(a) __builtin_gpucc_mm(117, 0x33, a)
#define _mm_cvtepi16_epi32(a) __builtin_gpucc_mm(118, 0x33, a)
#define _mm_cvtepi16_epi64(a) __builtin_gpucc_mm(119, 0x33, a)
#define _mm_cvtepi32_epi64(a) __builtin_gpucc_mm(120, 0x33, a)
#define _mm_cvtepu8_epi16(a) __builtin_gpucc_mm(121, 0x33, a)
#define _mm_cvtepu8_epi32(a) __builtin_gpucc_mm(122, 0x33, a)
#define _mm_cvtepu8_epi64(a) __builtin_gpucc_mm(123, 0x33, a)
#define _mm_cvtepu16_epi32(a) __builtin_gpucc_mm(124, 0x33, a)
#define _mm_cvtepu16_epi64(a) __builtin_gpucc_mm(125, 0x33, a)
#define _mm_cvtepu32_epi64(a) __builtin_gpucc_mm(126, 0x33, a)
#define _mm_blend_ps(a, b, c) __builtin_gpucc_mm(303, 0xc111, a, b, c)
#define _mm_blend_pd(a, b, c) __builtin_gpucc_mm(304, 0xc222, a, b, c)
#define _mm_blendv_ps(a, b, c) __builtin_gpucc_mm(53, 0x1111, a, b, c)
#define _mm_blendv_pd(a, b, c) __builtin_gpucc_mm(54, 0x2222, a, b, c)
#define _mm_dp_ps(a, b, c) __builtin_gpucc_mm(305, 0xc111, a, b, c)
#define _mm_dp_pd(a, b, c) __builtin_gpucc_mm(306, 0xc222, a, b, c)
#define _mm_minpos_epu16(a) __builtin_gpucc_mm(308, 0x33, a)
#define _mm_extract_epi8(a, b) __builtin_gpucc_mm(314, 0xc37, a, b)
#define _mm_extract_epi32(a, b) __builtin_gpucc_mm(315, 0xc37, a, b)
#define _mm_extract_epi64(a, b) __builtin_gpucc_mm(316, 0xc38, a, b)
#define _mm_extract_ps(a, b) __builtin_gpucc_mm(317, 0xc17, a, b)
#define _mm_insert_epi8(a, b, c) __builtin_gpucc_mm(311, 0xc733, a, b, c)
#define _mm_insert_epi32(a, b, c) __builtin_gpucc_mm(312, 0xc733, a, b, c)
#define _mm_insert_epi64(a, b, c) __builtin_gpucc_mm(313, 0xc833, a, b, c)
#define _mm_insert_ps(a, b, c) __builtin_gpucc_mm(59, 0xc111, a, b, c)
#define _mm_round_ps(a, b) __builtin_gpucc_mm(318, 0xc11, a, b)
#define _mm_round_pd(a, b) __builtin_gpucc_mm(319, 0xc22, a, b)
#define _mm_round_ss(a, b, c) __builtin_gpucc_mm(320, 0xc111, a, b, c)
#define _mm_round_sd(a, b, c) __builtin_gpucc_mm(321, 0xc222, a, b, c)
#define _mm_floor_ps(a) __builtin_gpucc_mm(318, 0x9000011, a)
#define _mm_floor_pd(a) __builtin_gpucc_mm(319, 0x9000022, a)
#define _mm_floor_ss(a, b) __builtin_gpucc_mm(320, 0x9000111, a, b)
#define _mm_floor_sd(a, b) __builtin_gpucc_mm(321, 0x9000222, a, b)
#define _mm_ceil_ps(a) __builtin_gpucc_mm(318, 0xa000011, a)
#define _mm_ceil_pd(a) __builtin_gpucc_mm(319, 0xa000022, a)
#define _mm_ceil_ss(a, b) __builtin_gpucc_mm(320, 0xa000111, a, b)
#define _mm_ceil_sd(a, b) __builtin_gpucc_mm(321, 0xa000222, a, b)
#define _mm_stream_load_si128(a) __builtin_gpucc_mm(322, 0xb3, a)
#define _mm_cmpgt_epi64(a, b) __builtin_gpucc_mm(88, 0x333, a, b)
#define _mm_testz_si128(a, b) (_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_and_si128(a, b), _mm_setzero_si128())) == 0xFFFF)
#define _mm_testc_si128(a, b) (_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_andnot_si128(a, b), _mm_setzero_si128())) == 0xFFFF)
__GPUCC_MM_FN int _mm_testnzc_si128(__m128i __a, __m128i __b) { return !_mm_testz_si128(__a, __b) && !_mm_testc_si128(__a, __b); }
#define _mm_test_all_zeros(m, a) _mm_testz_si128(m, a)
#define _mm_test_mix_ones_zeros(m, a) _mm_testnzc_si128(m, a)
#define _mm_test_all_ones(a) (_mm_movemask_epi8(_mm_cmpeq_epi32(a, _mm_set1_epi32(-1))) == 0xFFFF)
#define _MM_FROUND_TO_NEAREST_INT 0
#define _MM_FROUND_TO_NEG_INF 1
#define _MM_FROUND_TO_POS_INF 2
#define _MM_FROUND_TO_ZERO 3
#define _MM_FROUND_CUR_DIRECTION 4
#define _MM_FROUND_RAISE_EXC 0
#define _MM_FROUND_NO_EXC 8
#define _MM_FROUND_NINT 0
#define _MM_FROUND_FLOOR 1
#define _MM_FROUND_CEIL 2
#define _MM_FROUND_TRUNC 3
#define _MM_FROUND_RINT 4
#define _MM_FROUND_NEARBYINT 12
#define _MM_EXTRACT_FLOAT(r, a, n) ((r) = ((float *)&(a))[(n) & 3])
#define _MM_MK_INSERTPS_NDX(s, d, m) (((s) << 6) | ((d) << 4) | (m))

#endif
