/* Made by scripts/gen_mmintrin.py: change that. The functions are those of Intel's Intrinsics Guide. */
#ifndef _GPUCC_IMMINTRIN_H
#define _GPUCC_IMMINTRIN_H
#include <wmmintrin.h>
#include <smmintrin.h>

typedef float __m256 __attribute__((__vector_size__(32), __may_alias__));
typedef double __m256d __attribute__((__vector_size__(32), __may_alias__));
typedef long long __m256i __attribute__((__vector_size__(32), __may_alias__));
typedef float __m256_u __attribute__((__vector_size__(32), __may_alias__, __aligned__(1)));
typedef double __m256d_u __attribute__((__vector_size__(32), __may_alias__, __aligned__(1)));
typedef long long __m256i_u __attribute__((__vector_size__(32), __may_alias__, __aligned__(1)));
typedef float __v8sf __attribute__((__vector_size__(32)));
typedef double __v4df __attribute__((__vector_size__(32)));
typedef long long __v4di __attribute__((__vector_size__(32)));
typedef unsigned long long __v4du __attribute__((__vector_size__(32)));
typedef int __v8si __attribute__((__vector_size__(32)));
typedef unsigned int __v8su __attribute__((__vector_size__(32)));
typedef short __v16hi __attribute__((__vector_size__(32)));
typedef unsigned short __v16hu __attribute__((__vector_size__(32)));
typedef char __v32qi __attribute__((__vector_size__(32)));
typedef signed char __v32qs __attribute__((__vector_size__(32)));
typedef unsigned char __v32qu __attribute__((__vector_size__(32)));

#define _mm256_set_ps(a0, a1, a2, a3, a4, a5, a6, a7) __builtin_gpucc_mm(510, 0x94, a0, a1, a2, a3, a4, a5, a6, a7)
#define _mm256_set1_ps(a0) __builtin_gpucc_mm(510, 0x20094, a0)
#define _mm256_setr_ps(a0, a1, a2, a3, a4, a5, a6, a7) __builtin_gpucc_mm(510, 0x10094, a0, a1, a2, a3, a4, a5, a6, a7)
#define _mm256_set_pd(a0, a1, a2, a3) __builtin_gpucc_mm(510, 0xa5, a0, a1, a2, a3)
#define _mm256_set1_pd(a0) __builtin_gpucc_mm(510, 0x200a5, a0)
#define _mm256_setr_pd(a0, a1, a2, a3) __builtin_gpucc_mm(510, 0x100a5, a0, a1, a2, a3)
#define _mm256_set_epi8(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31) __builtin_gpucc_mm(510, 0x16, a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31)
#define _mm256_set1_epi8(a0) __builtin_gpucc_mm(510, 0x20016, a0)
#define _mm256_setr_epi8(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31) __builtin_gpucc_mm(510, 0x10016, a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31)
#define _mm256_set_epi16(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15) __builtin_gpucc_mm(510, 0x26, a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15)
#define _mm256_set1_epi16(a0) __builtin_gpucc_mm(510, 0x20026, a0)
#define _mm256_setr_epi16(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15) __builtin_gpucc_mm(510, 0x10026, a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15)
#define _mm256_set_epi32(a0, a1, a2, a3, a4, a5, a6, a7) __builtin_gpucc_mm(510, 0x46, a0, a1, a2, a3, a4, a5, a6, a7)
#define _mm256_set1_epi32(a0) __builtin_gpucc_mm(510, 0x20046, a0)
#define _mm256_setr_epi32(a0, a1, a2, a3, a4, a5, a6, a7) __builtin_gpucc_mm(510, 0x10046, a0, a1, a2, a3, a4, a5, a6, a7)
#define _mm256_set_epi64x(a0, a1, a2, a3) __builtin_gpucc_mm(510, 0x86, a0, a1, a2, a3)
#define _mm256_set1_epi64x(a0) __builtin_gpucc_mm(510, 0x20086, a0)
#define _mm256_setr_epi64x(a0, a1, a2, a3) __builtin_gpucc_mm(510, 0x10086, a0, a1, a2, a3)
#define _tzcnt_u32(a) __builtin_gpucc_mm(341, 0xeeu, a)
#define _lzcnt_u32(a) __builtin_gpucc_mm(340, 0xeeu, a)
#define _andn_u32(a, b) __builtin_gpucc_mm(342, 0xeeeu, a, b)
#define __bextr_u32(a, b) __builtin_gpucc_mm(343, 0xeeeu, b, a)
#define _bzhi_u32(a, b) __builtin_gpucc_mm(344, 0xeeeu, b, a)
#define _pdep_u32(a, b) __builtin_gpucc_mm(345, 0xeeeu, a, b)
#define _pext_u32(a, b) __builtin_gpucc_mm(346, 0xeeeu, a, b)
#define _blsr_u32(a) __builtin_gpucc_mm(347, 0xeeu, a)
#define _blsmsk_u32(a) __builtin_gpucc_mm(348, 0xeeu, a)
#define _blsi_u32(a) __builtin_gpucc_mm(349, 0xeeu, a)
#define _tzcnt_u64(a) __builtin_gpucc_mm(352, 0xffu, a)
#define _lzcnt_u64(a) __builtin_gpucc_mm(351, 0xffu, a)
#define _andn_u64(a, b) __builtin_gpucc_mm(353, 0xfffu, a, b)
#define __bextr_u64(a, b) __builtin_gpucc_mm(354, 0xfffu, b, a)
#define _bzhi_u64(a, b) __builtin_gpucc_mm(355, 0xfefu, b, a)
#define _pdep_u64(a, b) __builtin_gpucc_mm(356, 0xfffu, a, b)
#define _pext_u64(a, b) __builtin_gpucc_mm(357, 0xfffu, a, b)
#define _blsr_u64(a) __builtin_gpucc_mm(358, 0xffu, a)
#define _blsmsk_u64(a) __builtin_gpucc_mm(359, 0xffu, a)
#define _blsi_u64(a) __builtin_gpucc_mm(360, 0xffu, a)
#define _mm_cvtph_ps(a) __builtin_gpucc_mm(151, 0x31u, a)
#define _mm256_cvtph_ps(a) __builtin_gpucc_mm(151, 0x10034u, a)
#define _mm_cvtps_ph(a, b) __builtin_gpucc_mm(152, 0xff000c13u, a, b)
#define _mm256_cvtps_ph(a, b) __builtin_gpucc_mm(152, 0xff010c43u, a, b)
#define _mm256_add_ps(a, b) __builtin_gpucc_mm(20, 0x10444u, a, b)
#define _mm256_sub_ps(a, b) __builtin_gpucc_mm(22, 0x10444u, a, b)
#define _mm256_mul_ps(a, b) __builtin_gpucc_mm(21, 0x10444u, a, b)
#define _mm256_div_ps(a, b) __builtin_gpucc_mm(23, 0x10444u, a, b)
#define _mm256_min_ps(a, b) __builtin_gpucc_mm(24, 0x10444u, a, b)
#define _mm256_max_ps(a, b) __builtin_gpucc_mm(25, 0x10444u, a, b)
#define _mm256_and_ps(a, b) __builtin_gpucc_mm(26, 0x10444u, a, b)
#define _mm256_andnot_ps(a, b) __builtin_gpucc_mm(27, 0x10444u, a, b)
#define _mm256_or_ps(a, b) __builtin_gpucc_mm(28, 0x10444u, a, b)
#define _mm256_xor_ps(a, b) __builtin_gpucc_mm(29, 0x10444u, a, b)
#define _mm256_sqrt_ps(a) __builtin_gpucc_mm(30, 0x10044u, a)
#define _mm256_rcp_ps(a) __builtin_gpucc_mm(207, 0x10044u, a)
#define _mm256_rsqrt_ps(a) __builtin_gpucc_mm(209, 0x10044u, a)
#define _mm256_unpacklo_ps(a, b) __builtin_gpucc_mm(227, 0x10444u, a, b)
#define _mm256_unpackhi_ps(a, b) __builtin_gpucc_mm(228, 0x10444u, a, b)
#define _mm256_shuffle_ps(a, b, c) __builtin_gpucc_mm(64, 0xff01c444u, a, b, (c) & 255)
#define _mm256_movemask_ps(a) __builtin_gpucc_mm(231, 0x10047u, a)
#define _mm256_load_ps(a) __builtin_gpucc_mm(5, 0x100b4u, a)
#define _mm256_loadu_ps(a) __builtin_gpucc_mm(5, 0x100b4u, a)
#define _mm256_store_ps(a, b) __builtin_gpucc_mm(6, 0x104b0u, a, b)
#define _mm256_storeu_ps(a, b) __builtin_gpucc_mm(6, 0x104b0u, a, b)
#define _mm256_stream_ps(a, b) __builtin_gpucc_mm(278, 0x104b0u, a, b)
#define _mm256_add_pd(a, b) __builtin_gpucc_mm(32, 0x10555u, a, b)
#define _mm256_sub_pd(a, b) __builtin_gpucc_mm(34, 0x10555u, a, b)
#define _mm256_mul_pd(a, b) __builtin_gpucc_mm(33, 0x10555u, a, b)
#define _mm256_div_pd(a, b) __builtin_gpucc_mm(35, 0x10555u, a, b)
#define _mm256_min_pd(a, b) __builtin_gpucc_mm(36, 0x10555u, a, b)
#define _mm256_max_pd(a, b) __builtin_gpucc_mm(37, 0x10555u, a, b)
#define _mm256_and_pd(a, b) __builtin_gpucc_mm(38, 0x10555u, a, b)
#define _mm256_andnot_pd(a, b) __builtin_gpucc_mm(39, 0x10555u, a, b)
#define _mm256_or_pd(a, b) __builtin_gpucc_mm(40, 0x10555u, a, b)
#define _mm256_xor_pd(a, b) __builtin_gpucc_mm(41, 0x10555u, a, b)
#define _mm256_sqrt_pd(a) __builtin_gpucc_mm(42, 0x10055u, a)
#define _mm256_unpacklo_pd(a, b) __builtin_gpucc_mm(229, 0x10555u, a, b)
#define _mm256_unpackhi_pd(a, b) __builtin_gpucc_mm(63, 0x10555u, a, b)
#define _mm256_movemask_pd(a) __builtin_gpucc_mm(232, 0x10057u, a)
#define _mm256_load_pd(a) __builtin_gpucc_mm(5, 0x100b5u, a)
#define _mm256_loadu_pd(a) __builtin_gpucc_mm(5, 0x100b5u, a)
#define _mm256_store_pd(a, b) __builtin_gpucc_mm(6, 0x105b0u, a, b)
#define _mm256_storeu_pd(a, b) __builtin_gpucc_mm(6, 0x105b0u, a, b)
#define _mm256_stream_pd(a, b) __builtin_gpucc_mm(279, 0x105b0u, a, b)
#define _mm256_stream_si256(a, b) __builtin_gpucc_mm(277, 0x106b0u, a, b)
#define _mm256_cvtepi32_ps(a) __builtin_gpucc_mm(141, 0x10064u, a)
#define _mm256_cvtps_epi32(a) __builtin_gpucc_mm(233, 0x10046u, a)
#define _mm256_cvttps_epi32(a) __builtin_gpucc_mm(142, 0x10046u, a)
#define _mm256_load_si256(a) __builtin_gpucc_mm(5, 0x100b6u, a)
#define _mm256_loadu_si256(a) __builtin_gpucc_mm(5, 0x100b6u, a)
#define _mm256_store_si256(a, b) __builtin_gpucc_mm(6, 0x106b0u, a, b)
#define _mm256_storeu_si256(a, b) __builtin_gpucc_mm(6, 0x106b0u, a, b)
#define _mm256_addsub_ps(a, b) __builtin_gpucc_mm(284, 0x10444u, a, b)
#define _mm256_addsub_pd(a, b) __builtin_gpucc_mm(285, 0x10555u, a, b)
#define _mm256_hadd_ps(a, b) __builtin_gpucc_mm(280, 0x10444u, a, b)
#define _mm256_hadd_pd(a, b) __builtin_gpucc_mm(281, 0x10555u, a, b)
#define _mm256_hsub_ps(a, b) __builtin_gpucc_mm(282, 0x10444u, a, b)
#define _mm256_hsub_pd(a, b) __builtin_gpucc_mm(283, 0x10555u, a, b)
#define _mm256_movehdup_ps(a) __builtin_gpucc_mm(62, 0x10044u, a)
#define _mm256_moveldup_ps(a) __builtin_gpucc_mm(286, 0x10044u, a)
#define _mm256_movedup_pd(a) __builtin_gpucc_mm(52, 0x10055u, a)
#define _mm256_lddqu_si256(a) __builtin_gpucc_mm(287, 0x100b6u, a)
#define _mm256_blend_ps(a, b, c) __builtin_gpucc_mm(303, 0xff01c444u, a, b, c)
#define _mm256_blend_pd(a, b, c) __builtin_gpucc_mm(304, 0xf01c555u, a, b, c)
#define _mm256_blendv_ps(a, b, c) __builtin_gpucc_mm(53, 0x14444u, a, b, c)
#define _mm256_blendv_pd(a, b, c) __builtin_gpucc_mm(54, 0x15555u, a, b, c)
#define _mm256_dp_ps(a, b, c) __builtin_gpucc_mm(305, 0xff01c444u, a, b, c)
#define _mm256_round_ps(a, b) __builtin_gpucc_mm(318, 0xf010c44u, a, b)
#define _mm256_round_pd(a, b) __builtin_gpucc_mm(319, 0xf010c55u, a, b)
#define _mm256_floor_ps(a) __builtin_gpucc_mm(318, 0x9010044u, a)
#define _mm256_floor_pd(a) __builtin_gpucc_mm(319, 0x9010055u, a)
#define _mm256_ceil_ps(a) __builtin_gpucc_mm(318, 0xa010044u, a)
#define _mm256_ceil_pd(a) __builtin_gpucc_mm(319, 0xa010055u, a)
#define _mm256_shuffle_pd(a, b, c) __builtin_gpucc_mm(230, 0xff01c555u, a, b, (c) & 255)
#define _mm256_cmp_ps(a, b, c) __builtin_gpucc_mm(31, 0x1f01c444u, a, b, c)
#define _mm256_cmp_pd(a, b, c) __builtin_gpucc_mm(43, 0x1f01c555u, a, b, c)
#define _mm_cmp_ps(a, b, c) __builtin_gpucc_mm(31, 0x1f00c111u, a, b, c)
#define _mm_cmp_pd(a, b, c) __builtin_gpucc_mm(43, 0x1f00c222u, a, b, c)
#define _mm_cmp_ss(a, b, c) __builtin_gpucc_mm(215, 0x1f00c111u, a, b, c)
#define _mm_cmp_sd(a, b, c) __builtin_gpucc_mm(216, 0x1f00c222u, a, b, c)
#define _mm256_cvtepi32_pd(a) __builtin_gpucc_mm(143, 0x10035u, a)
#define _mm256_cvtpd_ps(a) __builtin_gpucc_mm(145, 0x10051u, a)
#define _mm256_cvtpd_epi32(a) __builtin_gpucc_mm(235, 0x10053u, a)
#define _mm256_cvttpd_epi32(a) __builtin_gpucc_mm(234, 0x10053u, a)
#define _mm256_cvtps_pd(a) __builtin_gpucc_mm(144, 0x10015u, a)
#define _mm256_extractf128_ps(a, b) __builtin_gpucc_mm(56, 0x1010c41u, a, b)
#define _mm256_extractf128_pd(a, b) __builtin_gpucc_mm(56, 0x1010c52u, a, b)
#define _mm256_extractf128_si256(a, b) __builtin_gpucc_mm(56, 0x1010c63u, a, b)
#define _mm256_insertf128_ps(a, b, c) __builtin_gpucc_mm(60, 0x101c144u, a, b, c)
#define _mm256_insertf128_pd(a, b, c) __builtin_gpucc_mm(60, 0x101c255u, a, b, c)
#define _mm256_insertf128_si256(a, b, c) __builtin_gpucc_mm(60, 0x101c366u, a, b, c)
#define _mm256_permute2f128_ps(a, b, c) __builtin_gpucc_mm(334, 0xff01c444u, a, b, c)
#define _mm256_permute2f128_pd(a, b, c) __builtin_gpucc_mm(334, 0xff01c555u, a, b, c)
#define _mm256_permute2f128_si256(a, b, c) __builtin_gpucc_mm(334, 0xff01c666u, a, b, c)
#define _mm_permute_ps(a, b) __builtin_gpucc_mm(330, 0xff000c11u, a, b)
#define _mm_permute_pd(a, b) __builtin_gpucc_mm(331, 0xff000c22u, a, b)
#define _mm256_permute_ps(a, b) __builtin_gpucc_mm(330, 0xff010c44u, a, b)
#define _mm256_permute_pd(a, b) __builtin_gpucc_mm(331, 0xff010c55u, a, b)
#define _mm_permutevar_ps(a, b) __builtin_gpucc_mm(332, 0x311u, a, b)
#define _mm_permutevar_pd(a, b) __builtin_gpucc_mm(333, 0x322u, a, b)
#define _mm256_permutevar_ps(a, b) __builtin_gpucc_mm(332, 0x10644u, a, b)
#define _mm256_permutevar_pd(a, b) __builtin_gpucc_mm(333, 0x10655u, a, b)
#define _mm_broadcast_ss(a) __builtin_gpucc_mm(50, 0xb1u, a)
#define _mm256_broadcast_ss(a) __builtin_gpucc_mm(50, 0x100b4u, a)
#define _mm256_broadcast_sd(a) __builtin_gpucc_mm(51, 0x100b5u, a)
#define _mm_maskload_ps(a, b) __builtin_gpucc_mm(372, 0xb31u, b, a)
#define _mm_maskload_pd(a, b) __builtin_gpucc_mm(373, 0xb32u, b, a)
#define _mm256_maskload_ps(a, b) __builtin_gpucc_mm(372, 0x10b64u, b, a)
#define _mm256_maskload_pd(a, b) __builtin_gpucc_mm(373, 0x10b65u, b, a)
#define _mm_maskstore_ps(a, b, c) __builtin_gpucc_mm(376, 0x13b0u, a, b, c)
#define _mm_maskstore_pd(a, b, c) __builtin_gpucc_mm(377, 0x23b0u, a, b, c)
#define _mm256_maskstore_ps(a, b, c) __builtin_gpucc_mm(376, 0x146b0u, a, b, c)
#define _mm256_maskstore_pd(a, b, c) __builtin_gpucc_mm(377, 0x156b0u, a, b, c)
#define _mm256_zextps128_ps256(a) __builtin_gpucc_mm(11, 0x14u, a)
#define _mm256_zextpd128_pd256(a) __builtin_gpucc_mm(11, 0x25u, a)
#define _mm256_zextsi128_si256(a) __builtin_gpucc_mm(11, 0x36u, a)
#define _mm256_cvtss_f32(a) __builtin_gpucc_mm(511, 0x10049u, a)
#define _mm256_cvtsd_f64(a) __builtin_gpucc_mm(511, 0x1005au, a)
#define _mm_testz_ps(a, b) __builtin_gpucc_mm(366, 0x20117u, a, b)
#define _mm_testc_ps(a, b) __builtin_gpucc_mm(366, 0x40117u, a, b)
#define _mm_testnzc_ps(a, b) __builtin_gpucc_mm(366, 0x60117u, a, b)
#define _mm_testz_pd(a, b) __builtin_gpucc_mm(367, 0x20227u, a, b)
#define _mm_testc_pd(a, b) __builtin_gpucc_mm(367, 0x40227u, a, b)
#define _mm_testnzc_pd(a, b) __builtin_gpucc_mm(367, 0x60227u, a, b)
#define _mm256_testz_ps(a, b) __builtin_gpucc_mm(366, 0x30447u, a, b)
#define _mm256_testc_ps(a, b) __builtin_gpucc_mm(366, 0x50447u, a, b)
#define _mm256_testnzc_ps(a, b) __builtin_gpucc_mm(366, 0x70447u, a, b)
#define _mm256_testz_pd(a, b) __builtin_gpucc_mm(367, 0x30557u, a, b)
#define _mm256_testc_pd(a, b) __builtin_gpucc_mm(367, 0x50557u, a, b)
#define _mm256_testnzc_pd(a, b) __builtin_gpucc_mm(367, 0x70557u, a, b)
#define _mm256_testz_si256(a, b) __builtin_gpucc_mm(365, 0x30667u, a, b)
#define _mm256_testc_si256(a, b) __builtin_gpucc_mm(365, 0x50667u, a, b)
#define _mm256_testnzc_si256(a, b) __builtin_gpucc_mm(365, 0x70667u, a, b)
#define _mm256_add_epi8(a, b) __builtin_gpucc_mm(65, 0x10666u, a, b)
#define _mm256_add_epi16(a, b) __builtin_gpucc_mm(66, 0x10666u, a, b)
#define _mm256_add_epi32(a, b) __builtin_gpucc_mm(67, 0x10666u, a, b)
#define _mm256_add_epi64(a, b) __builtin_gpucc_mm(68, 0x10666u, a, b)
#define _mm256_adds_epi8(a, b) __builtin_gpucc_mm(260, 0x10666u, a, b)
#define _mm256_adds_epi16(a, b) __builtin_gpucc_mm(261, 0x10666u, a, b)
#define _mm256_adds_epu8(a, b) __builtin_gpucc_mm(262, 0x10666u, a, b)
#define _mm256_adds_epu16(a, b) __builtin_gpucc_mm(263, 0x10666u, a, b)
#define _mm256_sub_epi8(a, b) __builtin_gpucc_mm(69, 0x10666u, a, b)
#define _mm256_sub_epi16(a, b) __builtin_gpucc_mm(70, 0x10666u, a, b)
#define _mm256_sub_epi32(a, b) __builtin_gpucc_mm(71, 0x10666u, a, b)
#define _mm256_sub_epi64(a, b) __builtin_gpucc_mm(72, 0x10666u, a, b)
#define _mm256_subs_epi8(a, b) __builtin_gpucc_mm(264, 0x10666u, a, b)
#define _mm256_subs_epi16(a, b) __builtin_gpucc_mm(265, 0x10666u, a, b)
#define _mm256_subs_epu8(a, b) __builtin_gpucc_mm(266, 0x10666u, a, b)
#define _mm256_subs_epu16(a, b) __builtin_gpucc_mm(267, 0x10666u, a, b)
#define _mm256_cmpeq_epi8(a, b) __builtin_gpucc_mm(81, 0x10666u, a, b)
#define _mm256_cmpgt_epi8(a, b) __builtin_gpucc_mm(85, 0x10666u, a, b)
#define _mm256_cmpeq_epi16(a, b) __builtin_gpucc_mm(82, 0x10666u, a, b)
#define _mm256_cmpgt_epi16(a, b) __builtin_gpucc_mm(86, 0x10666u, a, b)
#define _mm256_cmpeq_epi32(a, b) __builtin_gpucc_mm(83, 0x10666u, a, b)
#define _mm256_cmpgt_epi32(a, b) __builtin_gpucc_mm(87, 0x10666u, a, b)
#define _mm256_unpacklo_epi8(a, b) __builtin_gpucc_mm(252, 0x10666u, a, b)
#define _mm256_unpackhi_epi8(a, b) __builtin_gpucc_mm(256, 0x10666u, a, b)
#define _mm256_unpacklo_epi16(a, b) __builtin_gpucc_mm(253, 0x10666u, a, b)
#define _mm256_unpackhi_epi16(a, b) __builtin_gpucc_mm(257, 0x10666u, a, b)
#define _mm256_unpacklo_epi32(a, b) __builtin_gpucc_mm(254, 0x10666u, a, b)
#define _mm256_unpackhi_epi32(a, b) __builtin_gpucc_mm(258, 0x10666u, a, b)
#define _mm256_unpacklo_epi64(a, b) __builtin_gpucc_mm(255, 0x10666u, a, b)
#define _mm256_unpackhi_epi64(a, b) __builtin_gpucc_mm(259, 0x10666u, a, b)
#define _mm256_slli_epi16(a, b) __builtin_gpucc_mm(97, 0x10d66u, a, b)
#define _mm256_slli_epi32(a, b) __builtin_gpucc_mm(100, 0x10d66u, a, b)
#define _mm256_slli_epi64(a, b) __builtin_gpucc_mm(103, 0x10d66u, a, b)
#define _mm256_srli_epi16(a, b) __builtin_gpucc_mm(98, 0x10d66u, a, b)
#define _mm256_srli_epi32(a, b) __builtin_gpucc_mm(101, 0x10d66u, a, b)
#define _mm256_srli_epi64(a, b) __builtin_gpucc_mm(104, 0x10d66u, a, b)
#define _mm256_srai_epi16(a, b) __builtin_gpucc_mm(99, 0x10d66u, a, b)
#define _mm256_srai_epi32(a, b) __builtin_gpucc_mm(102, 0x10d66u, a, b)
#define _mm256_hadd_epi16(a, b) __builtin_gpucc_mm(288, 0x10666u, a, b)
#define _mm256_hadd_epi32(a, b) __builtin_gpucc_mm(289, 0x10666u, a, b)
#define _mm256_hadds_epi16(a, b) __builtin_gpucc_mm(290, 0x10666u, a, b)
#define _mm256_hsub_epi16(a, b) __builtin_gpucc_mm(292, 0x10666u, a, b)
#define _mm256_hsub_epi32(a, b) __builtin_gpucc_mm(293, 0x10666u, a, b)
#define _mm256_hsubs_epi16(a, b) __builtin_gpucc_mm(294, 0x10666u, a, b)
#define _mm256_maddubs_epi16(a, b) __builtin_gpucc_mm(291, 0x10666u, a, b)
#define _mm256_mulhrs_epi16(a, b) __builtin_gpucc_mm(298, 0x10666u, a, b)
#define _mm256_shuffle_epi8(a, b) __builtin_gpucc_mm(132, 0x10666u, a, b)
#define _mm256_sign_epi8(a, b) __builtin_gpucc_mm(295, 0x10666u, a, b)
#define _mm256_sign_epi16(a, b) __builtin_gpucc_mm(296, 0x10666u, a, b)
#define _mm256_sign_epi32(a, b) __builtin_gpucc_mm(297, 0x10666u, a, b)
#define _mm256_alignr_epi8(a, b, c) __builtin_gpucc_mm(301, 0xff01c666u, a, b, c)
#define _mm256_abs_epi8(a) __builtin_gpucc_mm(299, 0x10066u, a)
#define _mm256_abs_epi16(a) __builtin_gpucc_mm(300, 0x10066u, a)
#define _mm256_abs_epi32(a) __builtin_gpucc_mm(140, 0x10066u, a)
#define _mm256_blend_epi16(a, b, c) __builtin_gpucc_mm(302, 0xff01c666u, a, b, c)
#define _mm256_blendv_epi8(a, b, c) __builtin_gpucc_mm(55, 0x16666u, a, b, c)
#define _mm256_mpsadbw_epu8(a, b, c) __builtin_gpucc_mm(307, 0xff01c666u, a, b, c)
#define _mm256_packus_epi32(a, b) __builtin_gpucc_mm(138, 0x10666u, a, b)
#define _mm256_mul_epi32(a, b) __builtin_gpucc_mm(75, 0x10666u, a, b)
#define _mm256_mullo_epi32(a, b) __builtin_gpucc_mm(74, 0x10666u, a, b)
#define _mm256_cmpeq_epi64(a, b) __builtin_gpucc_mm(84, 0x10666u, a, b)
#define _mm256_min_epi8(a, b) __builtin_gpucc_mm(89, 0x10666u, a, b)
#define _mm256_min_epi32(a, b) __builtin_gpucc_mm(90, 0x10666u, a, b)
#define _mm256_min_epu16(a, b) __builtin_gpucc_mm(310, 0x10666u, a, b)
#define _mm256_min_epu32(a, b) __builtin_gpucc_mm(92, 0x10666u, a, b)
#define _mm256_max_epi8(a, b) __builtin_gpucc_mm(93, 0x10666u, a, b)
#define _mm256_max_epi32(a, b) __builtin_gpucc_mm(94, 0x10666u, a, b)
#define _mm256_max_epu16(a, b) __builtin_gpucc_mm(309, 0x10666u, a, b)
#define _mm256_max_epu32(a, b) __builtin_gpucc_mm(96, 0x10666u, a, b)
#define _mm256_sll_epi16(a, b) __builtin_gpucc_mm(154, 0x10366u, a, b)
#define _mm256_sll_epi32(a, b) __builtin_gpucc_mm(105, 0x10366u, a, b)
#define _mm256_sll_epi64(a, b) __builtin_gpucc_mm(108, 0x10366u, a, b)
#define _mm256_srl_epi16(a, b) __builtin_gpucc_mm(155, 0x10366u, a, b)
#define _mm256_srl_epi32(a, b) __builtin_gpucc_mm(106, 0x10366u, a, b)
#define _mm256_srl_epi64(a, b) __builtin_gpucc_mm(109, 0x10366u, a, b)
#define _mm256_sra_epi16(a, b) __builtin_gpucc_mm(156, 0x10366u, a, b)
#define _mm256_sra_epi32(a, b) __builtin_gpucc_mm(107, 0x10366u, a, b)
#define _mm256_cvtepi8_epi16(a) __builtin_gpucc_mm(115, 0x10036u, a)
#define _mm256_cvtepi8_epi32(a) __builtin_gpucc_mm(116, 0x10036u, a)
#define _mm256_cvtepi8_epi64(a) __builtin_gpucc_mm(117, 0x10036u, a)
#define _mm256_cvtepi16_epi32(a) __builtin_gpucc_mm(118, 0x10036u, a)
#define _mm256_cvtepi16_epi64(a) __builtin_gpucc_mm(119, 0x10036u, a)
#define _mm256_cvtepi32_epi64(a) __builtin_gpucc_mm(120, 0x10036u, a)
#define _mm256_cvtepu8_epi16(a) __builtin_gpucc_mm(121, 0x10036u, a)
#define _mm256_cvtepu8_epi32(a) __builtin_gpucc_mm(122, 0x10036u, a)
#define _mm256_cvtepu8_epi64(a) __builtin_gpucc_mm(123, 0x10036u, a)
#define _mm256_cvtepu16_epi32(a) __builtin_gpucc_mm(124, 0x10036u, a)
#define _mm256_cvtepu16_epi64(a) __builtin_gpucc_mm(125, 0x10036u, a)
#define _mm256_cvtepu32_epi64(a) __builtin_gpucc_mm(126, 0x10036u, a)
#define _mm256_movemask_epi8(a) __builtin_gpucc_mm(146, 0x10067u, a)
#define _mm256_shuffle_epi32(a, b) __builtin_gpucc_mm(131, 0xff010c66u, a, b)
#define _mm256_shufflelo_epi16(a, b) __builtin_gpucc_mm(250, 0xff010c66u, a, b)
#define _mm256_shufflehi_epi16(a, b) __builtin_gpucc_mm(251, 0xff010c66u, a, b)
#define _mm256_slli_si256(a, b) __builtin_gpucc_mm(273, 0xff010c66u, a, b)
#define _mm256_srli_si256(a, b) __builtin_gpucc_mm(274, 0xff010c66u, a, b)
#define _mm256_mul_epu32(a, b) __builtin_gpucc_mm(76, 0x10666u, a, b)
#define _mm256_mullo_epi16(a, b) __builtin_gpucc_mm(73, 0x10666u, a, b)
#define _mm256_mulhi_epi16(a, b) __builtin_gpucc_mm(268, 0x10666u, a, b)
#define _mm256_mulhi_epu16(a, b) __builtin_gpucc_mm(269, 0x10666u, a, b)
#define _mm256_madd_epi16(a, b) __builtin_gpucc_mm(153, 0x10666u, a, b)
#define _mm256_sad_epu8(a, b) __builtin_gpucc_mm(139, 0x10666u, a, b)
#define _mm256_avg_epu8(a, b) __builtin_gpucc_mm(148, 0x10666u, a, b)
#define _mm256_avg_epu16(a, b) __builtin_gpucc_mm(272, 0x10666u, a, b)
#define _mm256_max_epi16(a, b) __builtin_gpucc_mm(271, 0x10666u, a, b)
#define _mm256_max_epu8(a, b) __builtin_gpucc_mm(95, 0x10666u, a, b)
#define _mm256_min_epi16(a, b) __builtin_gpucc_mm(270, 0x10666u, a, b)
#define _mm256_min_epu8(a, b) __builtin_gpucc_mm(91, 0x10666u, a, b)
#define _mm256_packs_epi16(a, b) __builtin_gpucc_mm(135, 0x10666u, a, b)
#define _mm256_packs_epi32(a, b) __builtin_gpucc_mm(136, 0x10666u, a, b)
#define _mm256_packus_epi16(a, b) __builtin_gpucc_mm(137, 0x10666u, a, b)
#define _mm256_and_si256(a, b) __builtin_gpucc_mm(77, 0x10666u, a, b)
#define _mm256_andnot_si256(a, b) __builtin_gpucc_mm(78, 0x10666u, a, b)
#define _mm256_or_si256(a, b) __builtin_gpucc_mm(79, 0x10666u, a, b)
#define _mm256_xor_si256(a, b) __builtin_gpucc_mm(80, 0x10666u, a, b)
#define _mm256_cmpgt_epi64(a, b) __builtin_gpucc_mm(88, 0x10666u, a, b)
#define _mm256_stream_load_si256(a) __builtin_gpucc_mm(322, 0x100b6u, a)
#define _mm_sllv_epi32(a, b) __builtin_gpucc_mm(110, 0x333u, a, b)
#define _mm256_sllv_epi32(a, b) __builtin_gpucc_mm(110, 0x10666u, a, b)
#define _mm_srlv_epi32(a, b) __builtin_gpucc_mm(111, 0x333u, a, b)
#define _mm256_srlv_epi32(a, b) __builtin_gpucc_mm(111, 0x10666u, a, b)
#define _mm_srav_epi32(a, b) __builtin_gpucc_mm(112, 0x333u, a, b)
#define _mm256_srav_epi32(a, b) __builtin_gpucc_mm(112, 0x10666u, a, b)
#define _mm_sllv_epi64(a, b) __builtin_gpucc_mm(113, 0x333u, a, b)
#define _mm256_sllv_epi64(a, b) __builtin_gpucc_mm(113, 0x10666u, a, b)
#define _mm_srlv_epi64(a, b) __builtin_gpucc_mm(114, 0x333u, a, b)
#define _mm256_srlv_epi64(a, b) __builtin_gpucc_mm(114, 0x10666u, a, b)
#define _mm_blend_epi32(a, b, c) __builtin_gpucc_mm(150, 0xff00c333u, a, b, c)
#define _mm256_blend_epi32(a, b, c) __builtin_gpucc_mm(150, 0xff01c666u, a, b, c)
#define _mm_broadcastb_epi8(a) __builtin_gpucc_mm(127, 0x33u, a)
#define _mm_broadcastw_epi16(a) __builtin_gpucc_mm(128, 0x33u, a)
#define _mm_broadcastd_epi32(a) __builtin_gpucc_mm(129, 0x33u, a)
#define _mm_broadcastq_epi64(a) __builtin_gpucc_mm(130, 0x33u, a)
#define _mm_broadcastss_ps(a) __builtin_gpucc_mm(50, 0x11u, a)
#define _mm_broadcastsd_pd(a) __builtin_gpucc_mm(52, 0x22u, a)
#define _mm256_broadcastb_epi8(a) __builtin_gpucc_mm(127, 0x10036u, a)
#define _mm256_broadcastw_epi16(a) __builtin_gpucc_mm(128, 0x10036u, a)
#define _mm256_broadcastd_epi32(a) __builtin_gpucc_mm(129, 0x10036u, a)
#define _mm256_broadcastq_epi64(a) __builtin_gpucc_mm(130, 0x10036u, a)
#define _mm256_broadcastss_ps(a) __builtin_gpucc_mm(50, 0x10014u, a)
#define _mm256_broadcastsd_pd(a) __builtin_gpucc_mm(51, 0x10025u, a)
#define _mm256_extracti128_si256(a, b) __builtin_gpucc_mm(57, 0x1010c63u, a, b)
#define _mm256_inserti128_si256(a, b, c) __builtin_gpucc_mm(336, 0x101c366u, a, b, c)
#define _mm256_permute2x128_si256(a, b, c) __builtin_gpucc_mm(335, 0xff01c666u, a, b, c)
#define _mm256_permute4x64_epi64(a, b) __builtin_gpucc_mm(134, 0xff010c66u, a, b)
#define _mm256_permute4x64_pd(a, b) __builtin_gpucc_mm(338, 0xff010c55u, a, b)
#define _mm256_permutevar8x32_epi32(a, b) __builtin_gpucc_mm(133, 0x10666u, b, a)
#define _mm256_permutevar8x32_ps(a, b) __builtin_gpucc_mm(337, 0x10464u, b, a)
#define _mm_maskload_epi32(a, b) __builtin_gpucc_mm(374, 0xb33u, b, a)
#define _mm_maskload_epi64(a, b) __builtin_gpucc_mm(375, 0xb33u, b, a)
#define _mm256_maskload_epi32(a, b) __builtin_gpucc_mm(374, 0x10b66u, b, a)
#define _mm256_maskload_epi64(a, b) __builtin_gpucc_mm(375, 0x10b66u, b, a)
#define _mm_maskstore_epi32(a, b, c) __builtin_gpucc_mm(378, 0x33b0u, a, b, c)
#define _mm_maskstore_epi64(a, b, c) __builtin_gpucc_mm(379, 0x33b0u, a, b, c)
#define _mm256_maskstore_epi32(a, b, c) __builtin_gpucc_mm(378, 0x166b0u, a, b, c)
#define _mm256_maskstore_epi64(a, b, c) __builtin_gpucc_mm(379, 0x166b0u, a, b, c)
#define _mm_fmadd_ps(a, b, c) __builtin_gpucc_mm(173, 0x1111u, a, b, c)
#define _mm_fmadd_pd(a, b, c) __builtin_gpucc_mm(174, 0x2222u, a, b, c)
#define _mm_fmadd_ss(a, b, c) __builtin_gpucc_mm(175, 0x1111u, a, b, c)
#define _mm_fmadd_sd(a, b, c) __builtin_gpucc_mm(176, 0x2222u, a, b, c)
#define _mm256_fmadd_ps(a, b, c) __builtin_gpucc_mm(173, 0x14444u, a, b, c)
#define _mm256_fmadd_pd(a, b, c) __builtin_gpucc_mm(174, 0x15555u, a, b, c)
#define _mm_fmsub_ps(a, b, c) __builtin_gpucc_mm(177, 0x1111u, a, b, c)
#define _mm_fmsub_pd(a, b, c) __builtin_gpucc_mm(178, 0x2222u, a, b, c)
#define _mm_fmsub_ss(a, b, c) __builtin_gpucc_mm(179, 0x1111u, a, b, c)
#define _mm_fmsub_sd(a, b, c) __builtin_gpucc_mm(180, 0x2222u, a, b, c)
#define _mm256_fmsub_ps(a, b, c) __builtin_gpucc_mm(177, 0x14444u, a, b, c)
#define _mm256_fmsub_pd(a, b, c) __builtin_gpucc_mm(178, 0x15555u, a, b, c)
#define _mm_fnmadd_ps(a, b, c) __builtin_gpucc_mm(181, 0x1111u, a, b, c)
#define _mm_fnmadd_pd(a, b, c) __builtin_gpucc_mm(182, 0x2222u, a, b, c)
#define _mm_fnmadd_ss(a, b, c) __builtin_gpucc_mm(183, 0x1111u, a, b, c)
#define _mm_fnmadd_sd(a, b, c) __builtin_gpucc_mm(184, 0x2222u, a, b, c)
#define _mm256_fnmadd_ps(a, b, c) __builtin_gpucc_mm(181, 0x14444u, a, b, c)
#define _mm256_fnmadd_pd(a, b, c) __builtin_gpucc_mm(182, 0x15555u, a, b, c)
#define _mm_fnmsub_ps(a, b, c) __builtin_gpucc_mm(185, 0x1111u, a, b, c)
#define _mm_fnmsub_pd(a, b, c) __builtin_gpucc_mm(186, 0x2222u, a, b, c)
#define _mm_fnmsub_ss(a, b, c) __builtin_gpucc_mm(187, 0x1111u, a, b, c)
#define _mm_fnmsub_sd(a, b, c) __builtin_gpucc_mm(188, 0x2222u, a, b, c)
#define _mm256_fnmsub_ps(a, b, c) __builtin_gpucc_mm(185, 0x14444u, a, b, c)
#define _mm256_fnmsub_pd(a, b, c) __builtin_gpucc_mm(186, 0x15555u, a, b, c)
#define _mm_fmaddsub_ps(a, b, c) __builtin_gpucc_mm(380, 0x1111u, a, b, c)
#define _mm_fmaddsub_pd(a, b, c) __builtin_gpucc_mm(381, 0x2222u, a, b, c)
#define _mm256_fmaddsub_ps(a, b, c) __builtin_gpucc_mm(380, 0x14444u, a, b, c)
#define _mm256_fmaddsub_pd(a, b, c) __builtin_gpucc_mm(381, 0x15555u, a, b, c)
#define _mm_fmsubadd_ps(a, b, c) __builtin_gpucc_mm(382, 0x1111u, a, b, c)
#define _mm_fmsubadd_pd(a, b, c) __builtin_gpucc_mm(383, 0x2222u, a, b, c)
#define _mm256_fmsubadd_ps(a, b, c) __builtin_gpucc_mm(382, 0x14444u, a, b, c)
#define _mm256_fmsubadd_pd(a, b, c) __builtin_gpucc_mm(383, 0x15555u, a, b, c)
__GPUCC_MM_FN unsigned int _bextr_u32(unsigned int __x, unsigned int __s, unsigned int __n) { return __bextr_u32(__x, (__s & 255) | (__n & 255) << 8); }
__GPUCC_MM_FN unsigned long long _bextr_u64(unsigned long long __x, unsigned int __s, unsigned int __n) { return __bextr_u64(__x, (__s & 255) | (__n & 255) << 8); }
#define _bextr2_u32(a, c) __bextr_u32(a, c)
#define _bextr2_u64(a, c) __bextr_u64(a, c)
__GPUCC_MM_FN unsigned int _mulx_u32(unsigned int __a, unsigned int __b, unsigned int *__h) { unsigned long long __r = (unsigned long long)__a * __b; *__h = (unsigned int)(__r >> 32); return (unsigned int)__r; }
__GPUCC_MM_FN unsigned long long _mulx_u64(unsigned long long __a, unsigned long long __b, unsigned long long *__h) { unsigned __int128 __r = (unsigned __int128)__a * __b; *__h = (unsigned long long)(__r >> 64); return (unsigned long long)__r; }
__GPUCC_MM_FN unsigned short __tzcnt_u16(unsigned short __a) { return (unsigned short)_tzcnt_u32(__a | 0x10000u); }
__GPUCC_MM_FN unsigned short __lzcnt16(unsigned short __a) { return (unsigned short)(_lzcnt_u32(__a) - 16); }
#define __tzcnt_u32(a) _tzcnt_u32(a)
#define __blsr_u32(a) _blsr_u32(a)
#define __blsmsk_u32(a) _blsmsk_u32(a)
#define __blsi_u32(a) _blsi_u32(a)
#define __andn_u32(a, b) _andn_u32(a, b)
#define __tzcnt_u64(a) _tzcnt_u64(a)
#define __blsr_u64(a) _blsr_u64(a)
#define __blsmsk_u64(a) _blsmsk_u64(a)
#define __blsi_u64(a) _blsi_u64(a)
#define __andn_u64(a, b) _andn_u64(a, b)
#define __lzcnt32(a) _lzcnt_u32(a)
#define __lzcnt64(a) _lzcnt_u64(a)
#define _mm_tzcnt_32(a) ((int)_tzcnt_u32(a))
#define _mm_tzcnt_64(a) ((long long)_tzcnt_u64(a))
#define _mm256_castps_pd(a) ((__m256d)(a))
#define _mm256_castps_si256(a) ((__m256i)(a))
#define _mm256_castpd_ps(a) ((__m256)(a))
#define _mm256_castpd_si256(a) ((__m256i)(a))
#define _mm256_castsi256_ps(a) ((__m256)(a))
#define _mm256_castsi256_pd(a) ((__m256d)(a))
#define _mm256_castps128_ps256(a) __builtin_gpucc_mm(511, 0x14, a)
#define _mm256_castps256_ps128(a) __builtin_gpucc_mm(511, 0x41, a)
#define _mm256_castpd128_pd256(a) __builtin_gpucc_mm(511, 0x25, a)
#define _mm256_castpd256_pd128(a) __builtin_gpucc_mm(511, 0x52, a)
#define _mm256_castsi128_si256(a) __builtin_gpucc_mm(511, 0x36, a)
#define _mm256_castsi256_si128(a) __builtin_gpucc_mm(511, 0x63, a)
#define _CMP_EQ_OQ 0x00
#define _CMP_LT_OS 0x01
#define _CMP_LE_OS 0x02
#define _CMP_UNORD_Q 0x03
#define _CMP_NEQ_UQ 0x04
#define _CMP_NLT_US 0x05
#define _CMP_NLE_US 0x06
#define _CMP_ORD_Q 0x07
#define _CMP_EQ_UQ 0x08
#define _CMP_NGE_US 0x09
#define _CMP_NGT_US 0x0a
#define _CMP_FALSE_OQ 0x0b
#define _CMP_NEQ_OQ 0x0c
#define _CMP_GE_OS 0x0d
#define _CMP_GT_OS 0x0e
#define _CMP_TRUE_UQ 0x0f
#define _CMP_EQ_OS 0x10
#define _CMP_LT_OQ 0x11
#define _CMP_LE_OQ 0x12
#define _CMP_UNORD_S 0x13
#define _CMP_NEQ_US 0x14
#define _CMP_NLT_UQ 0x15
#define _CMP_NLE_UQ 0x16
#define _CMP_ORD_S 0x17
#define _CMP_EQ_US 0x18
#define _CMP_NGE_UQ 0x19
#define _CMP_NGT_UQ 0x1a
#define _CMP_FALSE_OS 0x1b
#define _CMP_NEQ_OS 0x1c
#define _CMP_GE_OQ 0x1d
#define _CMP_GT_OQ 0x1e
#define _CMP_TRUE_US 0x1f
#define _mm256_setzero_ps() _mm256_set1_ps(0.0f)
#define _mm256_setzero_pd() _mm256_set1_pd(0.0)
#define _mm256_setzero_si256() _mm256_set1_epi32(0)
#define _mm256_undefined_ps() _mm256_set1_ps(0.0f)
#define _mm256_undefined_pd() _mm256_set1_pd(0.0)
#define _mm256_undefined_si256() _mm256_set1_epi32(0)
#define _mm256_broadcast_ps(p) __mm256_dup_ps(_mm_loadu_ps((const float *)(p)))
#define _mm256_broadcast_pd(p) __mm256_dup_pd(_mm_loadu_pd((const double *)(p)))
#define _mm256_broadcastsi128_si256(a) __mm256_dup_si(a)
#define _mm_broadcastsi128_si256(a) __mm256_dup_si(a)
__GPUCC_MM_FN __m256 __mm256_dup_ps(__m128 __a) { return _mm256_insertf128_ps(_mm256_castps128_ps256(__a), __a, 1); }
__GPUCC_MM_FN __m256d __mm256_dup_pd(__m128d __a) { return _mm256_insertf128_pd(_mm256_castpd128_pd256(__a), __a, 1); }
__GPUCC_MM_FN __m256i __mm256_dup_si(__m128i __a) { return _mm256_inserti128_si256(_mm256_castsi128_si256(__a), __a, 1); }
#define _mm256_set_m128(h, l) _mm256_insertf128_ps(_mm256_castps128_ps256(l), h, 1)
#define _mm256_set_m128d(h, l) _mm256_insertf128_pd(_mm256_castpd128_pd256(l), h, 1)
#define _mm256_set_m128i(h, l) _mm256_inserti128_si256(_mm256_castsi128_si256(l), h, 1)
#define _mm256_setr_m128(l, h) _mm256_set_m128(h, l)
#define _mm256_setr_m128d(l, h) _mm256_set_m128d(h, l)
#define _mm256_setr_m128i(l, h) _mm256_set_m128i(h, l)
#define _mm256_loadu2_m128(h, l) _mm256_set_m128(_mm_loadu_ps(h), _mm_loadu_ps(l))
#define _mm256_loadu2_m128d(h, l) _mm256_set_m128d(_mm_loadu_pd(h), _mm_loadu_pd(l))
#define _mm256_loadu2_m128i(h, l) _mm256_set_m128i(_mm_loadu_si128(h), _mm_loadu_si128(l))
__GPUCC_MM_FN void _mm256_storeu2_m128(float *__h, float *__l, __m256 __a) { _mm_storeu_ps(__l, _mm256_castps256_ps128(__a)); _mm_storeu_ps(__h, _mm256_extractf128_ps(__a, 1)); }
__GPUCC_MM_FN void _mm256_storeu2_m128d(double *__h, double *__l, __m256d __a) { _mm_storeu_pd(__l, _mm256_castpd256_pd128(__a)); _mm_storeu_pd(__h, _mm256_extractf128_pd(__a, 1)); }
__GPUCC_MM_FN void _mm256_storeu2_m128i(__m128i_u *__h, __m128i_u *__l, __m256i __a) { _mm_storeu_si128(__l, _mm256_castsi256_si128(__a)); _mm_storeu_si128(__h, _mm256_extracti128_si256(__a, 1)); }
#define _mm256_cvtsi256_si32(a) _mm_cvtsi128_si32(_mm256_castsi256_si128(a))
#define _mm256_bslli_epi128(a, n) _mm256_slli_si256(a, n)
#define _mm256_bsrli_epi128(a, n) _mm256_srli_si256(a, n)
#define _mm256_zeroall() _mm256_zeroupper()
#define _mm256_zeroupper() ((void)0)     /* the compiler puts vzeroupper where it belongs */
#define _cvtsh_ss(a) _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((unsigned short)(a))))
#define _cvtss_sh(a, r) ((unsigned short)_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(a), r)))
#define _mm256_extract_epi8(a, n) _mm_extract_epi8(__builtin_choose_expr(((n) & 16) != 0, _mm256_extracti128_si256(a, 1), _mm256_castsi256_si128(a)), __mm_lane(n, 16))
#define _mm256_insert_epi8(a, b, n) __builtin_choose_expr(((n) & 16) != 0, _mm256_inserti128_si256(a, _mm_insert_epi8(_mm256_extracti128_si256(a, 1), b, __mm_lane(n, 16)), 1), _mm256_inserti128_si256(a, _mm_insert_epi8(_mm256_castsi256_si128(a), b, __mm_lane(n, 16)), 0))
#define _mm256_extract_epi16(a, n) _mm_extract_epi16(__builtin_choose_expr(((n) & 8) != 0, _mm256_extracti128_si256(a, 1), _mm256_castsi256_si128(a)), __mm_lane(n, 8))
#define _mm256_insert_epi16(a, b, n) __builtin_choose_expr(((n) & 8) != 0, _mm256_inserti128_si256(a, _mm_insert_epi16(_mm256_extracti128_si256(a, 1), b, __mm_lane(n, 8)), 1), _mm256_inserti128_si256(a, _mm_insert_epi16(_mm256_castsi256_si128(a), b, __mm_lane(n, 8)), 0))
#define _mm256_extract_epi32(a, n) _mm_extract_epi32(__builtin_choose_expr(((n) & 4) != 0, _mm256_extracti128_si256(a, 1), _mm256_castsi256_si128(a)), __mm_lane(n, 4))
#define _mm256_insert_epi32(a, b, n) __builtin_choose_expr(((n) & 4) != 0, _mm256_inserti128_si256(a, _mm_insert_epi32(_mm256_extracti128_si256(a, 1), b, __mm_lane(n, 4)), 1), _mm256_inserti128_si256(a, _mm_insert_epi32(_mm256_castsi256_si128(a), b, __mm_lane(n, 4)), 0))
#define _mm256_extract_epi64(a, n) _mm_extract_epi64(__builtin_choose_expr(((n) & 2) != 0, _mm256_extracti128_si256(a, 1), _mm256_castsi256_si128(a)), __mm_lane(n, 2))
#define _mm256_insert_epi64(a, b, n) __builtin_choose_expr(((n) & 2) != 0, _mm256_inserti128_si256(a, _mm_insert_epi64(_mm256_extracti128_si256(a, 1), b, __mm_lane(n, 2)), 1), _mm256_inserti128_si256(a, _mm_insert_epi64(_mm256_castsi256_si128(a), b, __mm_lane(n, 2)), 0))
#define __mm_lane(n, k) ((n) < 0 || (n) >= 2 * (k) ? 255 : (n) & ((k) - 1))
typedef int __mm_ui __attribute__((__may_alias__, __aligned__(1)));
typedef long long __mm_uq __attribute__((__may_alias__, __aligned__(1)));
typedef float __mm_uf __attribute__((__may_alias__, __aligned__(1)));
typedef double __mm_ud __attribute__((__may_alias__, __aligned__(1)));
__GPUCC_MM_FN __m128i _mm_i32gather_epi32(const int *__p, __m128i __i, const int __s) { int __x[4]; _mm_storeu_si128((__m128i *)__x, __i); return _mm_set_epi32(*(const __mm_ui *)((const char *)__p + (long long)__x[3] * __s), *(const __mm_ui *)((const char *)__p + (long long)__x[2] * __s), *(const __mm_ui *)((const char *)__p + (long long)__x[1] * __s), *(const __mm_ui *)((const char *)__p + (long long)__x[0] * __s)); }
__GPUCC_MM_FN __m128i _mm_mask_i32gather_epi32(__m128i __o, const int *__p, __m128i __i, __m128i __m, const int __s) { int __x[4]; _mm_storeu_si128((__m128i *)__x, __i); int __k[4]; int __r[4]; int __n; _mm_storeu_si128((__m128i *)__k, __m); _mm_storeu_si128((__m128i *)__r, __o); for (__n = 0; __n < 4; __n++) if (__k[__n] < 0) __r[__n] = *(const __mm_ui *)((const char *)__p + (long long)__x[__n] * __s); return _mm_loadu_si128((const __m128i *)__r); }
__GPUCC_MM_FN __m128i _mm_i64gather_epi32(const int *__p, __m128i __i, const int __s) { long long __x[2]; _mm_storeu_si128((__m128i *)__x, __i); return _mm_set_epi32(0, 0, *(const __mm_ui *)((const char *)__p + (long long)__x[1] * __s), *(const __mm_ui *)((const char *)__p + (long long)__x[0] * __s)); }
__GPUCC_MM_FN __m128i _mm_mask_i64gather_epi32(__m128i __o, const int *__p, __m128i __i, __m128i __m, const int __s) { long long __x[2]; _mm_storeu_si128((__m128i *)__x, __i); int __k[4]; int __r[4]; int __n; _mm_storeu_si128((__m128i *)__k, __m); _mm_storeu_si128((__m128i *)__r, __o); for (__n = 0; __n < 2; __n++) if (__k[__n] < 0) __r[__n] = *(const __mm_ui *)((const char *)__p + (long long)__x[__n] * __s); __r[2] = 0; __r[3] = 0; return _mm_loadu_si128((const __m128i *)__r); }
__GPUCC_MM_FN __m128i _mm_i32gather_epi64(const long long *__p, __m128i __i, const int __s) { int __x[4]; _mm_storeu_si128((__m128i *)__x, __i); return _mm_set_epi64x(*(const __mm_uq *)((const char *)__p + (long long)__x[1] * __s), *(const __mm_uq *)((const char *)__p + (long long)__x[0] * __s)); }
__GPUCC_MM_FN __m128i _mm_mask_i32gather_epi64(__m128i __o, const long long *__p, __m128i __i, __m128i __m, const int __s) { int __x[4]; _mm_storeu_si128((__m128i *)__x, __i); long long __k[2]; long long __r[2]; int __n; _mm_storeu_si128((__m128i *)__k, __m); _mm_storeu_si128((__m128i *)__r, __o); for (__n = 0; __n < 2; __n++) if (__k[__n] < 0) __r[__n] = *(const __mm_uq *)((const char *)__p + (long long)__x[__n] * __s); return _mm_loadu_si128((const __m128i *)__r); }
__GPUCC_MM_FN __m128i _mm_i64gather_epi64(const long long *__p, __m128i __i, const int __s) { long long __x[2]; _mm_storeu_si128((__m128i *)__x, __i); return _mm_set_epi64x(*(const __mm_uq *)((const char *)__p + (long long)__x[1] * __s), *(const __mm_uq *)((const char *)__p + (long long)__x[0] * __s)); }
__GPUCC_MM_FN __m128i _mm_mask_i64gather_epi64(__m128i __o, const long long *__p, __m128i __i, __m128i __m, const int __s) { long long __x[2]; _mm_storeu_si128((__m128i *)__x, __i); long long __k[2]; long long __r[2]; int __n; _mm_storeu_si128((__m128i *)__k, __m); _mm_storeu_si128((__m128i *)__r, __o); for (__n = 0; __n < 2; __n++) if (__k[__n] < 0) __r[__n] = *(const __mm_uq *)((const char *)__p + (long long)__x[__n] * __s); return _mm_loadu_si128((const __m128i *)__r); }
__GPUCC_MM_FN __m128 _mm_i32gather_ps(const float *__p, __m128i __i, const int __s) { int __x[4]; _mm_storeu_si128((__m128i *)__x, __i); return _mm_set_ps(*(const __mm_uf *)((const char *)__p + (long long)__x[3] * __s), *(const __mm_uf *)((const char *)__p + (long long)__x[2] * __s), *(const __mm_uf *)((const char *)__p + (long long)__x[1] * __s), *(const __mm_uf *)((const char *)__p + (long long)__x[0] * __s)); }
__GPUCC_MM_FN __m128 _mm_mask_i32gather_ps(__m128 __o, const float *__p, __m128i __i, __m128 __m, const int __s) { int __x[4]; _mm_storeu_si128((__m128i *)__x, __i); int __k[4]; float __r[4]; int __n; _mm_storeu_ps((float *)__k, __m); _mm_storeu_ps(__r, __o); for (__n = 0; __n < 4; __n++) if (__k[__n] < 0) __r[__n] = *(const __mm_uf *)((const char *)__p + (long long)__x[__n] * __s); return _mm_loadu_ps(__r); }
__GPUCC_MM_FN __m128 _mm_i64gather_ps(const float *__p, __m128i __i, const int __s) { long long __x[2]; _mm_storeu_si128((__m128i *)__x, __i); return _mm_set_ps(0, 0, *(const __mm_uf *)((const char *)__p + (long long)__x[1] * __s), *(const __mm_uf *)((const char *)__p + (long long)__x[0] * __s)); }
__GPUCC_MM_FN __m128 _mm_mask_i64gather_ps(__m128 __o, const float *__p, __m128i __i, __m128 __m, const int __s) { long long __x[2]; _mm_storeu_si128((__m128i *)__x, __i); int __k[4]; float __r[4]; int __n; _mm_storeu_ps((float *)__k, __m); _mm_storeu_ps(__r, __o); for (__n = 0; __n < 2; __n++) if (__k[__n] < 0) __r[__n] = *(const __mm_uf *)((const char *)__p + (long long)__x[__n] * __s); __r[2] = 0; __r[3] = 0; return _mm_loadu_ps(__r); }
__GPUCC_MM_FN __m128d _mm_i32gather_pd(const double *__p, __m128i __i, const int __s) { int __x[4]; _mm_storeu_si128((__m128i *)__x, __i); return _mm_set_pd(*(const __mm_ud *)((const char *)__p + (long long)__x[1] * __s), *(const __mm_ud *)((const char *)__p + (long long)__x[0] * __s)); }
__GPUCC_MM_FN __m128d _mm_mask_i32gather_pd(__m128d __o, const double *__p, __m128i __i, __m128d __m, const int __s) { int __x[4]; _mm_storeu_si128((__m128i *)__x, __i); long long __k[2]; double __r[2]; int __n; _mm_storeu_pd((double *)__k, __m); _mm_storeu_pd(__r, __o); for (__n = 0; __n < 2; __n++) if (__k[__n] < 0) __r[__n] = *(const __mm_ud *)((const char *)__p + (long long)__x[__n] * __s); return _mm_loadu_pd(__r); }
__GPUCC_MM_FN __m128d _mm_i64gather_pd(const double *__p, __m128i __i, const int __s) { long long __x[2]; _mm_storeu_si128((__m128i *)__x, __i); return _mm_set_pd(*(const __mm_ud *)((const char *)__p + (long long)__x[1] * __s), *(const __mm_ud *)((const char *)__p + (long long)__x[0] * __s)); }
__GPUCC_MM_FN __m128d _mm_mask_i64gather_pd(__m128d __o, const double *__p, __m128i __i, __m128d __m, const int __s) { long long __x[2]; _mm_storeu_si128((__m128i *)__x, __i); long long __k[2]; double __r[2]; int __n; _mm_storeu_pd((double *)__k, __m); _mm_storeu_pd(__r, __o); for (__n = 0; __n < 2; __n++) if (__k[__n] < 0) __r[__n] = *(const __mm_ud *)((const char *)__p + (long long)__x[__n] * __s); return _mm_loadu_pd(__r); }
__GPUCC_MM_FN __m256i _mm256_i32gather_epi32(const int *__p, __m256i __i, const int __s) { int __x[8]; _mm256_storeu_si256((__m256i *)__x, __i); return _mm256_set_epi32(*(const __mm_ui *)((const char *)__p + (long long)__x[7] * __s), *(const __mm_ui *)((const char *)__p + (long long)__x[6] * __s), *(const __mm_ui *)((const char *)__p + (long long)__x[5] * __s), *(const __mm_ui *)((const char *)__p + (long long)__x[4] * __s), *(const __mm_ui *)((const char *)__p + (long long)__x[3] * __s), *(const __mm_ui *)((const char *)__p + (long long)__x[2] * __s), *(const __mm_ui *)((const char *)__p + (long long)__x[1] * __s), *(const __mm_ui *)((const char *)__p + (long long)__x[0] * __s)); }
__GPUCC_MM_FN __m256i _mm256_mask_i32gather_epi32(__m256i __o, const int *__p, __m256i __i, __m256i __m, const int __s) { int __x[8]; _mm256_storeu_si256((__m256i *)__x, __i); int __k[8]; int __r[8]; int __n; _mm256_storeu_si256((__m256i *)__k, __m); _mm256_storeu_si256((__m256i *)__r, __o); for (__n = 0; __n < 8; __n++) if (__k[__n] < 0) __r[__n] = *(const __mm_ui *)((const char *)__p + (long long)__x[__n] * __s); return _mm256_loadu_si256((const __m256i *)__r); }
__GPUCC_MM_FN __m128i _mm256_i64gather_epi32(const int *__p, __m256i __i, const int __s) { long long __x[4]; _mm256_storeu_si256((__m256i *)__x, __i); return _mm_set_epi32(*(const __mm_ui *)((const char *)__p + (long long)__x[3] * __s), *(const __mm_ui *)((const char *)__p + (long long)__x[2] * __s), *(const __mm_ui *)((const char *)__p + (long long)__x[1] * __s), *(const __mm_ui *)((const char *)__p + (long long)__x[0] * __s)); }
__GPUCC_MM_FN __m128i _mm256_mask_i64gather_epi32(__m128i __o, const int *__p, __m256i __i, __m128i __m, const int __s) { long long __x[4]; _mm256_storeu_si256((__m256i *)__x, __i); int __k[4]; int __r[4]; int __n; _mm_storeu_si128((__m128i *)__k, __m); _mm_storeu_si128((__m128i *)__r, __o); for (__n = 0; __n < 4; __n++) if (__k[__n] < 0) __r[__n] = *(const __mm_ui *)((const char *)__p + (long long)__x[__n] * __s); return _mm_loadu_si128((const __m128i *)__r); }
__GPUCC_MM_FN __m256i _mm256_i32gather_epi64(const long long *__p, __m128i __i, const int __s) { int __x[4]; _mm_storeu_si128((__m128i *)__x, __i); return _mm256_set_epi64x(*(const __mm_uq *)((const char *)__p + (long long)__x[3] * __s), *(const __mm_uq *)((const char *)__p + (long long)__x[2] * __s), *(const __mm_uq *)((const char *)__p + (long long)__x[1] * __s), *(const __mm_uq *)((const char *)__p + (long long)__x[0] * __s)); }
__GPUCC_MM_FN __m256i _mm256_mask_i32gather_epi64(__m256i __o, const long long *__p, __m128i __i, __m256i __m, const int __s) { int __x[4]; _mm_storeu_si128((__m128i *)__x, __i); long long __k[4]; long long __r[4]; int __n; _mm256_storeu_si256((__m256i *)__k, __m); _mm256_storeu_si256((__m256i *)__r, __o); for (__n = 0; __n < 4; __n++) if (__k[__n] < 0) __r[__n] = *(const __mm_uq *)((const char *)__p + (long long)__x[__n] * __s); return _mm256_loadu_si256((const __m256i *)__r); }
__GPUCC_MM_FN __m256i _mm256_i64gather_epi64(const long long *__p, __m256i __i, const int __s) { long long __x[4]; _mm256_storeu_si256((__m256i *)__x, __i); return _mm256_set_epi64x(*(const __mm_uq *)((const char *)__p + (long long)__x[3] * __s), *(const __mm_uq *)((const char *)__p + (long long)__x[2] * __s), *(const __mm_uq *)((const char *)__p + (long long)__x[1] * __s), *(const __mm_uq *)((const char *)__p + (long long)__x[0] * __s)); }
__GPUCC_MM_FN __m256i _mm256_mask_i64gather_epi64(__m256i __o, const long long *__p, __m256i __i, __m256i __m, const int __s) { long long __x[4]; _mm256_storeu_si256((__m256i *)__x, __i); long long __k[4]; long long __r[4]; int __n; _mm256_storeu_si256((__m256i *)__k, __m); _mm256_storeu_si256((__m256i *)__r, __o); for (__n = 0; __n < 4; __n++) if (__k[__n] < 0) __r[__n] = *(const __mm_uq *)((const char *)__p + (long long)__x[__n] * __s); return _mm256_loadu_si256((const __m256i *)__r); }
__GPUCC_MM_FN __m256 _mm256_i32gather_ps(const float *__p, __m256i __i, const int __s) { int __x[8]; _mm256_storeu_si256((__m256i *)__x, __i); return _mm256_set_ps(*(const __mm_uf *)((const char *)__p + (long long)__x[7] * __s), *(const __mm_uf *)((const char *)__p + (long long)__x[6] * __s), *(const __mm_uf *)((const char *)__p + (long long)__x[5] * __s), *(const __mm_uf *)((const char *)__p + (long long)__x[4] * __s), *(const __mm_uf *)((const char *)__p + (long long)__x[3] * __s), *(const __mm_uf *)((const char *)__p + (long long)__x[2] * __s), *(const __mm_uf *)((const char *)__p + (long long)__x[1] * __s), *(const __mm_uf *)((const char *)__p + (long long)__x[0] * __s)); }
__GPUCC_MM_FN __m256 _mm256_mask_i32gather_ps(__m256 __o, const float *__p, __m256i __i, __m256 __m, const int __s) { int __x[8]; _mm256_storeu_si256((__m256i *)__x, __i); int __k[8]; float __r[8]; int __n; _mm256_storeu_ps((float *)__k, __m); _mm256_storeu_ps(__r, __o); for (__n = 0; __n < 8; __n++) if (__k[__n] < 0) __r[__n] = *(const __mm_uf *)((const char *)__p + (long long)__x[__n] * __s); return _mm256_loadu_ps(__r); }
__GPUCC_MM_FN __m128 _mm256_i64gather_ps(const float *__p, __m256i __i, const int __s) { long long __x[4]; _mm256_storeu_si256((__m256i *)__x, __i); return _mm_set_ps(*(const __mm_uf *)((const char *)__p + (long long)__x[3] * __s), *(const __mm_uf *)((const char *)__p + (long long)__x[2] * __s), *(const __mm_uf *)((const char *)__p + (long long)__x[1] * __s), *(const __mm_uf *)((const char *)__p + (long long)__x[0] * __s)); }
__GPUCC_MM_FN __m128 _mm256_mask_i64gather_ps(__m128 __o, const float *__p, __m256i __i, __m128 __m, const int __s) { long long __x[4]; _mm256_storeu_si256((__m256i *)__x, __i); int __k[4]; float __r[4]; int __n; _mm_storeu_ps((float *)__k, __m); _mm_storeu_ps(__r, __o); for (__n = 0; __n < 4; __n++) if (__k[__n] < 0) __r[__n] = *(const __mm_uf *)((const char *)__p + (long long)__x[__n] * __s); return _mm_loadu_ps(__r); }
__GPUCC_MM_FN __m256d _mm256_i32gather_pd(const double *__p, __m128i __i, const int __s) { int __x[4]; _mm_storeu_si128((__m128i *)__x, __i); return _mm256_set_pd(*(const __mm_ud *)((const char *)__p + (long long)__x[3] * __s), *(const __mm_ud *)((const char *)__p + (long long)__x[2] * __s), *(const __mm_ud *)((const char *)__p + (long long)__x[1] * __s), *(const __mm_ud *)((const char *)__p + (long long)__x[0] * __s)); }
__GPUCC_MM_FN __m256d _mm256_mask_i32gather_pd(__m256d __o, const double *__p, __m128i __i, __m256d __m, const int __s) { int __x[4]; _mm_storeu_si128((__m128i *)__x, __i); long long __k[4]; double __r[4]; int __n; _mm256_storeu_pd((double *)__k, __m); _mm256_storeu_pd(__r, __o); for (__n = 0; __n < 4; __n++) if (__k[__n] < 0) __r[__n] = *(const __mm_ud *)((const char *)__p + (long long)__x[__n] * __s); return _mm256_loadu_pd(__r); }
__GPUCC_MM_FN __m256d _mm256_i64gather_pd(const double *__p, __m256i __i, const int __s) { long long __x[4]; _mm256_storeu_si256((__m256i *)__x, __i); return _mm256_set_pd(*(const __mm_ud *)((const char *)__p + (long long)__x[3] * __s), *(const __mm_ud *)((const char *)__p + (long long)__x[2] * __s), *(const __mm_ud *)((const char *)__p + (long long)__x[1] * __s), *(const __mm_ud *)((const char *)__p + (long long)__x[0] * __s)); }
__GPUCC_MM_FN __m256d _mm256_mask_i64gather_pd(__m256d __o, const double *__p, __m256i __i, __m256d __m, const int __s) { long long __x[4]; _mm256_storeu_si256((__m256i *)__x, __i); long long __k[4]; double __r[4]; int __n; _mm256_storeu_pd((double *)__k, __m); _mm256_storeu_pd(__r, __o); for (__n = 0; __n < 4; __n++) if (__k[__n] < 0) __r[__n] = *(const __mm_ud *)((const char *)__p + (long long)__x[__n] * __s); return _mm256_loadu_pd(__r); }

__GPUCC_MM_FN unsigned char _addcarry_u32(unsigned char __c, unsigned int __a, unsigned int __b, unsigned int *__r) { unsigned long long __s = (unsigned long long)__a + __b + (__c != 0); *__r = (unsigned int)__s; return (unsigned char)(__s >> 32); }
__GPUCC_MM_FN unsigned char _subborrow_u32(unsigned char __c, unsigned int __a, unsigned int __b, unsigned int *__r) { unsigned long long __s = (unsigned long long)__a - __b - (__c != 0); *__r = (unsigned int)__s; return (unsigned char)(__s >> 63); }
__GPUCC_MM_FN unsigned char _addcarry_u64(unsigned char __c, unsigned long long __a, unsigned long long __b, unsigned long long *__r) { unsigned long long __s = __a + __b, __t = __s + (__c != 0); *__r = __t; return (unsigned char)((__s < __a) | (__t < __s)); }
__GPUCC_MM_FN unsigned char _subborrow_u64(unsigned char __c, unsigned long long __a, unsigned long long __b, unsigned long long *__r) { unsigned long long __s = __a - __b, __t = __s - (__c != 0); *__r = __t; return (unsigned char)((__a < __b) | (__s < (unsigned long long)(__c != 0))); }
#define _addcarryx_u32(c, a, b, r) _addcarry_u32(c, a, b, r)
#define _addcarryx_u64(c, a, b, r) _addcarry_u64(c, a, b, r)

#endif
