/* Made by scripts/gen_mmintrin.py: change that. The functions are those of Intel's Intrinsics Guide. */
#ifndef _GPUCC_XMMINTRIN_H
#define _GPUCC_XMMINTRIN_H
#include <mm_malloc.h>

typedef float __m128 __attribute__((__vector_size__(16), __may_alias__));
typedef float __m128_u __attribute__((__vector_size__(16), __may_alias__, __aligned__(1)));
typedef float __v4sf __attribute__((__vector_size__(16)));
typedef long long __m64 __attribute__((__vector_size__(8), __may_alias__));   /* no MMX: only for pointers to 8 bytes */

#define _MM_SHUFFLE(d, c, b, a) (((d) << 6) | ((c) << 4) | ((b) << 2) | (a))
enum _mm_hint { _MM_HINT_ET0 = 7, _MM_HINT_ET1 = 6, _MM_HINT_T0 = 3, _MM_HINT_T1 = 2, _MM_HINT_T2 = 1, _MM_HINT_NTA = 0 };
#define _mm_prefetch(p, h) __builtin_prefetch((const void *)(p), ((h) & 4) >> 2, (h) & 3)

#define _mm_set_ps(a0, a1, a2, a3) __builtin_gpucc_mm(510, 0x91, a0, a1, a2, a3)
#define _mm_set1_ps(a0) __builtin_gpucc_mm(510, 0x20091, a0)
#define _mm_setr_ps(a0, a1, a2, a3) __builtin_gpucc_mm(510, 0x10091, a0, a1, a2, a3)
#define _mm_add_ps(a, b) __builtin_gpucc_mm(20, 0x111u, a, b)
#define _mm_sub_ps(a, b) __builtin_gpucc_mm(22, 0x111u, a, b)
#define _mm_mul_ps(a, b) __builtin_gpucc_mm(21, 0x111u, a, b)
#define _mm_div_ps(a, b) __builtin_gpucc_mm(23, 0x111u, a, b)
#define _mm_min_ps(a, b) __builtin_gpucc_mm(24, 0x111u, a, b)
#define _mm_max_ps(a, b) __builtin_gpucc_mm(25, 0x111u, a, b)
#define _mm_add_ss(a, b) __builtin_gpucc_mm(44, 0x111u, a, b)
#define _mm_sub_ss(a, b) __builtin_gpucc_mm(147, 0x111u, a, b)
#define _mm_mul_ss(a, b) __builtin_gpucc_mm(211, 0x111u, a, b)
#define _mm_div_ss(a, b) __builtin_gpucc_mm(213, 0x111u, a, b)
#define _mm_min_ss(a, b) __builtin_gpucc_mm(46, 0x111u, a, b)
#define _mm_max_ss(a, b) __builtin_gpucc_mm(48, 0x111u, a, b)
#define _mm_and_ps(a, b) __builtin_gpucc_mm(26, 0x111u, a, b)
#define _mm_andnot_ps(a, b) __builtin_gpucc_mm(27, 0x111u, a, b)
#define _mm_or_ps(a, b) __builtin_gpucc_mm(28, 0x111u, a, b)
#define _mm_xor_ps(a, b) __builtin_gpucc_mm(29, 0x111u, a, b)
#define _mm_sqrt_ps(a) __builtin_gpucc_mm(30, 0x11u, a)
#define _mm_rcp_ps(a) __builtin_gpucc_mm(207, 0x11u, a)
#define _mm_rsqrt_ps(a) __builtin_gpucc_mm(209, 0x11u, a)
#define _mm_sqrt_ss(a) __builtin_gpucc_mm(205, 0x11u, a)
#define _mm_rcp_ss(a) __builtin_gpucc_mm(208, 0x11u, a)
#define _mm_rsqrt_ss(a) __builtin_gpucc_mm(210, 0x11u, a)
#define _mm_unpacklo_ps(a, b) __builtin_gpucc_mm(227, 0x111u, a, b)
#define _mm_unpackhi_ps(a, b) __builtin_gpucc_mm(228, 0x111u, a, b)
#define _mm_movehl_ps(a, b) __builtin_gpucc_mm(61, 0x111u, a, b)
#define _mm_movelh_ps(a, b) __builtin_gpucc_mm(226, 0x111u, a, b)
#define _mm_move_ss(a, b) __builtin_gpucc_mm(217, 0x111u, a, b)
#define _mm_shuffle_ps(a, b, c) __builtin_gpucc_mm(64, 0xff00c111u, a, b, (c) & 255)
#define _mm_movemask_ps(a) __builtin_gpucc_mm(231, 0x17u, a)
#define _mm_load_ps(a) __builtin_gpucc_mm(5, 0xb1u, a)
#define _mm_loadu_ps(a) __builtin_gpucc_mm(5, 0xb1u, a)
#define _mm_load_ss(a) __builtin_gpucc_mm(219, 0xb1u, a)
#define _mm_loadl_pi(a, b) __builtin_gpucc_mm(223, 0xb11u, a, b)
#define _mm_loadh_pi(a, b) __builtin_gpucc_mm(58, 0xb11u, a, b)
#define _mm_store_ps(a, b) __builtin_gpucc_mm(6, 0x1b0u, a, b)
#define _mm_storeu_ps(a, b) __builtin_gpucc_mm(6, 0x1b0u, a, b)
#define _mm_store_ss(a, b) __builtin_gpucc_mm(221, 0x1b0u, a, b)
#define _mm_storel_pi(a, b) __builtin_gpucc_mm(224, 0x1b0u, a, b)
#define _mm_storeh_pi(a, b) __builtin_gpucc_mm(225, 0x1b0u, a, b)
#define _mm_stream_ps(a, b) __builtin_gpucc_mm(278, 0x1b0u, a, b)
#define _mm_cvtss_f32(a) __builtin_gpucc_mm(511, 0x19u, a)
#define _mm_cvtss_si32(a) __builtin_gpucc_mm(236, 0x17u, a)
#define _mm_cvtss_si64(a) __builtin_gpucc_mm(237, 0x18u, a)
#define _mm_cvttss_si32(a) __builtin_gpucc_mm(238, 0x17u, a)
#define _mm_cvttss_si64(a) __builtin_gpucc_mm(239, 0x18u, a)
#define _mm_cvtsi32_ss(a, b) __builtin_gpucc_mm(244, 0x711u, a, b)
#define _mm_cvtsi64_ss(a, b) __builtin_gpucc_mm(245, 0x811u, a, b)
#define _mm_cmpeq_ps(a, b) __builtin_gpucc_mm(31, 0x111u, a, b)
#define _mm_cmplt_ps(a, b) __builtin_gpucc_mm(31, 0x1000111u, a, b)
#define _mm_cmple_ps(a, b) __builtin_gpucc_mm(31, 0x2000111u, a, b)
#define _mm_cmpunord_ps(a, b) __builtin_gpucc_mm(31, 0x3000111u, a, b)
#define _mm_cmpneq_ps(a, b) __builtin_gpucc_mm(31, 0x4000111u, a, b)
#define _mm_cmpnlt_ps(a, b) __builtin_gpucc_mm(31, 0x5000111u, a, b)
#define _mm_cmpnle_ps(a, b) __builtin_gpucc_mm(31, 0x6000111u, a, b)
#define _mm_cmpord_ps(a, b) __builtin_gpucc_mm(31, 0x7000111u, a, b)
#define _mm_cmpgt_ps(a, b) __builtin_gpucc_mm(31, 0x1000111u, b, a)
#define _mm_cmpge_ps(a, b) __builtin_gpucc_mm(31, 0x2000111u, b, a)
#define _mm_cmpngt_ps(a, b) __builtin_gpucc_mm(31, 0x5000111u, b, a)
#define _mm_cmpnge_ps(a, b) __builtin_gpucc_mm(31, 0x6000111u, b, a)
#define _mm_cmpeq_ss(a, b) __builtin_gpucc_mm(215, 0x111u, a, b)
#define _mm_cmplt_ss(a, b) __builtin_gpucc_mm(215, 0x1000111u, a, b)
#define _mm_cmple_ss(a, b) __builtin_gpucc_mm(215, 0x2000111u, a, b)
#define _mm_cmpunord_ss(a, b) __builtin_gpucc_mm(215, 0x3000111u, a, b)
#define _mm_cmpneq_ss(a, b) __builtin_gpucc_mm(215, 0x4000111u, a, b)
#define _mm_cmpnlt_ss(a, b) __builtin_gpucc_mm(215, 0x5000111u, a, b)
#define _mm_cmpnle_ss(a, b) __builtin_gpucc_mm(215, 0x6000111u, a, b)
#define _mm_cmpord_ss(a, b) __builtin_gpucc_mm(215, 0x7000111u, a, b)
#define _mm_setzero_ps() _mm_set1_ps(0.0f)
#define _mm_undefined_ps() _mm_set1_ps(0.0f)
#define _mm_set_ps1(a) _mm_set1_ps(a)
#define _mm_set_ss(a) __builtin_gpucc_mm(217, 0x911, _mm_setzero_ps(), a)
#define _mm_load1_ps(p) _mm_set1_ps(*(const float *)(p))
#define _mm_load_ps1(p) _mm_load1_ps(p)
#define _mm_loadr_ps(p) __mm_shuf1_ps(_mm_load_ps(p), 0x1B)
#define _mm_store1_ps(p, a) _mm_store_ps(p, __mm_shuf1_ps(a, 0))
#define _mm_store_ps1(p, a) _mm_store1_ps(p, a)
#define _mm_storer_ps(p, a) _mm_store_ps(p, __mm_shuf1_ps(a, 0x1B))
#define __mm_shuf1_ps(a, c) __builtin_gpucc_mm(131, 0xff000c31u, a, c)
#define _mm_cvt_ss2si(a) _mm_cvtss_si32(a)
#define _mm_cvtt_ss2si(a) _mm_cvttss_si32(a)
#define _mm_cvt_si2ss(a, b) _mm_cvtsi32_ss(a, b)
#define _mm_cvtss_si64x(a) _mm_cvtss_si64(a)
#define _mm_cvttss_si64x(a) _mm_cvttss_si64(a)
#define _mm_cvtsi64x_ss(a, b) _mm_cvtsi64_ss(a, b)
#define _mm_comieq_ss(a, b) (_mm_cvtss_f32(a) == _mm_cvtss_f32(b))
#define _mm_comilt_ss(a, b) (_mm_cvtss_f32(a) < _mm_cvtss_f32(b))
#define _mm_comile_ss(a, b) (_mm_cvtss_f32(a) <= _mm_cvtss_f32(b))
#define _mm_comigt_ss(a, b) (_mm_cvtss_f32(a) > _mm_cvtss_f32(b))
#define _mm_comige_ss(a, b) (_mm_cvtss_f32(a) >= _mm_cvtss_f32(b))
#define _mm_comineq_ss(a, b) (_mm_cvtss_f32(a) != _mm_cvtss_f32(b))
#define _mm_ucomieq_ss(a, b) (_mm_cvtss_f32(a) == _mm_cvtss_f32(b))
#define _mm_ucomilt_ss(a, b) (_mm_cvtss_f32(a) < _mm_cvtss_f32(b))
#define _mm_ucomile_ss(a, b) (_mm_cvtss_f32(a) <= _mm_cvtss_f32(b))
#define _mm_ucomigt_ss(a, b) (_mm_cvtss_f32(a) > _mm_cvtss_f32(b))
#define _mm_ucomige_ss(a, b) (_mm_cvtss_f32(a) >= _mm_cvtss_f32(b))
#define _mm_ucomineq_ss(a, b) (_mm_cvtss_f32(a) != _mm_cvtss_f32(b))

#ifndef __GPUCC_MM_FN
#define __GPUCC_MM_FN static __inline__ __attribute__((__always_inline__, __unused__))
#endif
__GPUCC_MM_FN __m128 _mm_cmpgt_ss(__m128 __a, __m128 __b) { return _mm_move_ss(__a, _mm_cmplt_ss(__b, __a)); }
__GPUCC_MM_FN __m128 _mm_cmpge_ss(__m128 __a, __m128 __b) { return _mm_move_ss(__a, _mm_cmple_ss(__b, __a)); }
__GPUCC_MM_FN __m128 _mm_cmpngt_ss(__m128 __a, __m128 __b) { return _mm_move_ss(__a, _mm_cmpnlt_ss(__b, __a)); }
__GPUCC_MM_FN __m128 _mm_cmpnge_ss(__m128 __a, __m128 __b) { return _mm_move_ss(__a, _mm_cmpnle_ss(__b, __a)); }
__GPUCC_MM_FN unsigned int _mm_getcsr(void) { unsigned int __r; __asm__ __volatile__("stmxcsr %0" : "=m"(__r)); return __r; }
__GPUCC_MM_FN void _mm_setcsr(unsigned int __r) { __asm__ __volatile__("ldmxcsr %0" : : "m"(__r) : "memory"); }
__GPUCC_MM_FN void _mm_sfence(void) { __asm__ __volatile__("sfence" : : : "memory"); }
#define _mm_pause() __builtin_ia32_pause()

#define _MM_EXCEPT_MASK 0x003f
#define _MM_EXCEPT_INVALID 0x0001
#define _MM_EXCEPT_DENORM 0x0002
#define _MM_EXCEPT_DIV_ZERO 0x0004
#define _MM_EXCEPT_OVERFLOW 0x0008
#define _MM_EXCEPT_UNDERFLOW 0x0010
#define _MM_EXCEPT_INEXACT 0x0020
#define _MM_MASK_MASK 0x1f80
#define _MM_MASK_INVALID 0x0080
#define _MM_MASK_DENORM 0x0100
#define _MM_MASK_DIV_ZERO 0x0200
#define _MM_MASK_OVERFLOW 0x0400
#define _MM_MASK_UNDERFLOW 0x0800
#define _MM_MASK_INEXACT 0x1000
#define _MM_ROUND_MASK 0x6000
#define _MM_ROUND_NEAREST 0x0000
#define _MM_ROUND_DOWN 0x2000
#define _MM_ROUND_UP 0x4000
#define _MM_ROUND_TOWARD_ZERO 0x6000
#define _MM_FLUSH_ZERO_MASK 0x8000
#define _MM_FLUSH_ZERO_ON 0x8000
#define _MM_FLUSH_ZERO_OFF 0x0000
#define _MM_GET_EXCEPTION_STATE() (_mm_getcsr() & _MM_EXCEPT_MASK)
#define _MM_SET_EXCEPTION_STATE(m) _mm_setcsr((_mm_getcsr() & ~_MM_EXCEPT_MASK) | (m))
#define _MM_GET_EXCEPTION_MASK() (_mm_getcsr() & _MM_MASK_MASK)
#define _MM_SET_EXCEPTION_MASK(m) _mm_setcsr((_mm_getcsr() & ~_MM_MASK_MASK) | (m))
#define _MM_GET_ROUNDING_MODE() (_mm_getcsr() & _MM_ROUND_MASK)
#define _MM_SET_ROUNDING_MODE(m) _mm_setcsr((_mm_getcsr() & ~_MM_ROUND_MASK) | (m))
#define _MM_GET_FLUSH_ZERO_MODE() (_mm_getcsr() & _MM_FLUSH_ZERO_MASK)
#define _MM_SET_FLUSH_ZERO_MODE(m) _mm_setcsr((_mm_getcsr() & ~_MM_FLUSH_ZERO_MASK) | (m))

#define _MM_TRANSPOSE4_PS(r0, r1, r2, r3) do { \
    __m128 __t0 = _mm_unpacklo_ps(r0, r1), __t1 = _mm_unpacklo_ps(r2, r3), __t2 = _mm_unpackhi_ps(r0, r1), __t3 = _mm_unpackhi_ps(r2, r3); \
    (r0) = _mm_movelh_ps(__t0, __t1); (r1) = _mm_movehl_ps(__t1, __t0); (r2) = _mm_movelh_ps(__t2, __t3); (r3) = _mm_movehl_ps(__t3, __t2); } while (0)

#endif
