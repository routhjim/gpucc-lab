/* Made by scripts/gen_mmintrin.py: change that. The functions are those of Intel's Intrinsics Guide. */
#ifndef _GPUCC_SMMINTRIN_H
#define _GPUCC_SMMINTRIN_H
#include <tmmintrin.h>
#include <popcntintrin.h>

#define _mm_blend_epi16(a, b, c) __builtin_gpucc_mm(302, 0xff00c333u, a, b, c)
#define _mm_blendv_epi8(a, b, c) __builtin_gpucc_mm(55, 0x3333u, a, b, c)
#define _mm_mpsadbw_epu8(a, b, c) __builtin_gpucc_mm(307, 0xff00c333u, a, b, c)
#define _mm_packus_epi32(a, b) __builtin_gpucc_mm(138, 0x333u, a, b)
#define _mm_mul_epi32(a, b) __builtin_gpucc_mm(75, 0x333u, a, b)
#define _mm_mullo_epi32(a, b) __builtin_gpucc_mm(74, 0x333u, a, b)
#define _mm_cmpeq_epi64(a, b) __builtin_gpucc_mm(84, 0x333u, a, b)
#define _mm_min_epi8(a, b) __builtin_gpucc_mm(89, 0x333u, a, b)
#define _mm_min_epi32(a, b) __builtin_gpucc_mm(90, 0x333u, a, b)
#define _mm_min_epu16(a, b) __builtin_gpucc_mm(310, 0x333u, a, b)
#define _mm_min_epu32(a, b) __builtin_gpucc_mm(92, 0x333u, a, b)
#define _mm_max_epi8(a, b) __builtin_gpucc_mm(93, 0x333u, a, b)
#define _mm_max_epi32(a, b) __builtin_gpucc_mm(94, 0x333u, a, b)
#define _mm_max_epu16(a, b) __builtin_gpucc_mm(309, 0x333u, a, b)
#define _mm_max_epu32(a, b) __builtin_gpucc_mm(96, 0x333u, a, b)
#define _mm_cvtepi8_epi16(a) __builtin_gpucc_mm(115, 0x33u, a)
#define _mm_cvtepi8_epi32(a) __builtin_gpucc_mm(116, 0x33u, a)
#define _mm_cvtepi8_epi64(a) __builtin_gpucc_mm(117, 0x33u, a)
#define _mm_cvtepi16_epi32(a) __builtin_gpucc_mm(118, 0x33u, a)
#define _mm_cvtepi16_epi64(a) __builtin_gpucc_mm(119, 0x33u, a)
#define _mm_cvtepi32_epi64(a) __builtin_gpucc_mm(120, 0x33u, a)
#define _mm_cvtepu8_epi16(a) __builtin_gpucc_mm(121, 0x33u, a)
#define _mm_cvtepu8_epi32(a) __builtin_gpucc_mm(122, 0x33u, a)
#define _mm_cvtepu8_epi64(a) __builtin_gpucc_mm(123, 0x33u, a)
#define _mm_cvtepu16_epi32(a) __builtin_gpucc_mm(124, 0x33u, a)
#define _mm_cvtepu16_epi64(a) __builtin_gpucc_mm(125, 0x33u, a)
#define _mm_cvtepu32_epi64(a) __builtin_gpucc_mm(126, 0x33u, a)
#define _mm_blend_ps(a, b, c) __builtin_gpucc_mm(303, 0xf00c111u, a, b, c)
#define _mm_blend_pd(a, b, c) __builtin_gpucc_mm(304, 0x300c222u, a, b, c)
#define _mm_blendv_ps(a, b, c) __builtin_gpucc_mm(53, 0x1111u, a, b, c)
#define _mm_blendv_pd(a, b, c) __builtin_gpucc_mm(54, 0x2222u, a, b, c)
#define _mm_dp_ps(a, b, c) __builtin_gpucc_mm(305, 0xff00c111u, a, b, c)
#define _mm_dp_pd(a, b, c) __builtin_gpucc_mm(306, 0xff00c222u, a, b, c)
#define _mm_minpos_epu16(a) __builtin_gpucc_mm(308, 0x33u, a)
#define _mm_extract_epi8(a, b) __builtin_gpucc_mm(314, 0xf000c37u, a, b)
#define _mm_extract_epi32(a, b) __builtin_gpucc_mm(315, 0x3000c37u, a, b)
#define _mm_extract_epi64(a, b) __builtin_gpucc_mm(316, 0x1000c38u, a, b)
#define _mm_extract_ps(a, b) __builtin_gpucc_mm(317, 0x3000c17u, a, b)
#define _mm_insert_epi8(a, b, c) __builtin_gpucc_mm(311, 0xf00c733u, a, b, c)
#define _mm_insert_epi32(a, b, c) __builtin_gpucc_mm(312, 0x300c733u, a, b, c)
#define _mm_insert_epi64(a, b, c) __builtin_gpucc_mm(313, 0x100c833u, a, b, c)
#define _mm_insert_ps(a, b, c) __builtin_gpucc_mm(59, 0xff00c111u, a, b, c)
#define _mm_round_ps(a, b) __builtin_gpucc_mm(318, 0xf000c11u, a, b)
#define _mm_round_pd(a, b) __builtin_gpucc_mm(319, 0xf000c22u, a, b)
#define _mm_round_ss(a, b, c) __builtin_gpucc_mm(320, 0xf00c111u, a, b, c)
#define _mm_round_sd(a, b, c) __builtin_gpucc_mm(321, 0xf00c222u, a, b, c)
#define _mm_floor_ps(a) __builtin_gpucc_mm(318, 0x9000011u, a)
#define _mm_floor_pd(a) __builtin_gpucc_mm(319, 0x9000022u, a)
#define _mm_floor_ss(a, b) __builtin_gpucc_mm(320, 0x9000111u, a, b)
#define _mm_floor_sd(a, b) __builtin_gpucc_mm(321, 0x9000222u, a, b)
#define _mm_ceil_ps(a) __builtin_gpucc_mm(318, 0xa000011u, a)
#define _mm_ceil_pd(a) __builtin_gpucc_mm(319, 0xa000022u, a)
#define _mm_ceil_ss(a, b) __builtin_gpucc_mm(320, 0xa000111u, a, b)
#define _mm_ceil_sd(a, b) __builtin_gpucc_mm(321, 0xa000222u, a, b)
#define _mm_stream_load_si128(a) __builtin_gpucc_mm(322, 0xb3u, a)
#define _mm_cmpgt_epi64(a, b) __builtin_gpucc_mm(88, 0x333u, a, b)
#define _mm_crc32_u8(a, b) __builtin_gpucc_mm(361, 0xeeeu, a, b)
#define _mm_crc32_u16(a, b) __builtin_gpucc_mm(362, 0xeeeu, a, b)
#define _mm_crc32_u32(a, b) __builtin_gpucc_mm(363, 0xeeeu, a, b)
#define _mm_crc32_u64(a, b) __builtin_gpucc_mm(364, 0xfffu, a, b)
#define _mm_cmpistrm(a, b, c) __builtin_gpucc_mm(369, 0xff00c333u, a, b, c)
#define _mm_cmpistri(a, b, c) __builtin_gpucc_mm(368, 0xff00c337u, a, b, c)
#define __mm_cmpestrm(a, b, c, d) __builtin_gpucc_mm(371, 0xffc03f33u, a, b, c, d)
#define __mm_cmpestri(a, b, c, d) __builtin_gpucc_mm(370, 0xffc03f37u, a, b, c, d)
#define _mm_cmpistra(a, b, c) __builtin_gpucc_mm(368, 0xff06c337u, a, b, c)
#define _mm_cmpistrc(a, b, c) __builtin_gpucc_mm(368, 0xff04c337u, a, b, c)
#define _mm_cmpistro(a, b, c) __builtin_gpucc_mm(368, 0xff0ac337u, a, b, c)
#define _mm_cmpistrs(a, b, c) __builtin_gpucc_mm(368, 0xff08c337u, a, b, c)
#define _mm_cmpistrz(a, b, c) __builtin_gpucc_mm(368, 0xff02c337u, a, b, c)
#define __mm_cmpestra(a, b, c, d) __builtin_gpucc_mm(370, 0xffc63f37u, a, b, c, d)
#define __mm_cmpestrc(a, b, c, d) __builtin_gpucc_mm(370, 0xffc43f37u, a, b, c, d)
#define __mm_cmpestro(a, b, c, d) __builtin_gpucc_mm(370, 0xffca3f37u, a, b, c, d)
#define __mm_cmpestrs(a, b, c, d) __builtin_gpucc_mm(370, 0xffc83f37u, a, b, c, d)
#define __mm_cmpestrz(a, b, c, d) __builtin_gpucc_mm(370, 0xffc23f37u, a, b, c, d)
#define _mm_testz_si128(a, b) __builtin_gpucc_mm(365, 0x20337u, a, b)
#define _mm_testc_si128(a, b) __builtin_gpucc_mm(365, 0x40337u, a, b)
#define _mm_testnzc_si128(a, b) __builtin_gpucc_mm(365, 0x60337u, a, b)
#define _mm_test_all_zeros(m, a) _mm_testz_si128(m, a)
#define _mm_test_mix_ones_zeros(m, a) _mm_testnzc_si128(m, a)
#define _mm_test_all_ones(a) _mm_testc_si128(a, _mm_set1_epi32(-1))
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
#define _SIDD_UBYTE_OPS 0x00
#define _SIDD_UWORD_OPS 0x01
#define _SIDD_SBYTE_OPS 0x02
#define _SIDD_SWORD_OPS 0x03
#define _SIDD_CMP_EQUAL_ANY 0x00
#define _SIDD_CMP_RANGES 0x04
#define _SIDD_CMP_EQUAL_EACH 0x08
#define _SIDD_CMP_EQUAL_ORDERED 0x0c
#define _SIDD_POSITIVE_POLARITY 0x00
#define _SIDD_NEGATIVE_POLARITY 0x10
#define _SIDD_MASKED_POSITIVE_POLARITY 0x20
#define _SIDD_MASKED_NEGATIVE_POLARITY 0x30
#define _SIDD_LEAST_SIGNIFICANT 0x00
#define _SIDD_MOST_SIGNIFICANT 0x40
#define _SIDD_BIT_MASK 0x00
#define _SIDD_UNIT_MASK 0x40
#define __mm_lens(a, b) ((unsigned long long)(unsigned int)(a) | (unsigned long long)(unsigned int)(b) << 32)
#define _mm_cmpestrm(a, la, b, lb, m) __mm_cmpestrm(a, __mm_lens(la, lb), b, m)
#define _mm_cmpestri(a, la, b, lb, m) __mm_cmpestri(a, __mm_lens(la, lb), b, m)
#define _mm_cmpestra(a, la, b, lb, m) __mm_cmpestra(a, __mm_lens(la, lb), b, m)
#define _mm_cmpestrc(a, la, b, lb, m) __mm_cmpestrc(a, __mm_lens(la, lb), b, m)
#define _mm_cmpestro(a, la, b, lb, m) __mm_cmpestro(a, __mm_lens(la, lb), b, m)
#define _mm_cmpestrs(a, la, b, lb, m) __mm_cmpestrs(a, __mm_lens(la, lb), b, m)
#define _mm_cmpestrz(a, la, b, lb, m) __mm_cmpestrz(a, __mm_lens(la, lb), b, m)

#endif
