/* Made by scripts/gen_mmintrin.py: change that. The functions are those of Intel's Intrinsics Guide. */
#ifndef _GPUCC_X86INTRIN_H
#define _GPUCC_X86INTRIN_H
#include <immintrin.h>
__GPUCC_MM_FN unsigned long long __rdtsc(void) { unsigned int __l, __h; __asm__ __volatile__("rdtsc" : "=a"(__l), "=d"(__h)); return (unsigned long long)__h << 32 | __l; }
__GPUCC_MM_FN unsigned long long __rdtscp(unsigned int *__p) { unsigned int __l, __h, __c; __asm__ __volatile__("rdtscp" : "=a"(__l), "=d"(__h), "=c"(__c)); *__p = __c; return (unsigned long long)__h << 32 | __l; }
#define _rdtsc() __rdtsc()
#define __popcntd(a) _mm_popcnt_u32(a)
#define __popcntq(a) ((int)_mm_popcnt_u64(a))
#define __bsfd(a) __builtin_ctz(a)
#define __bsfq(a) __builtin_ctzll(a)
#define __bsrd(a) (31 - __builtin_clz(a))
#define __bsrq(a) (63 - __builtin_clzll(a))
#define _bit_scan_forward(a) __bsfd(a)
#define _bit_scan_reverse(a) __bsrd(a)
#define __bswapd(a) ((int)__builtin_bswap32(a))
#define __bswapq(a) ((long long)__builtin_bswap64(a))
#define _bswap(a) __bswapd(a)
#define _bswap64(a) __bswapq(a)
#define __crc32b(c, v) _mm_crc32_u8(c, v)
#define __crc32w(c, v) _mm_crc32_u16(c, v)
#define __crc32d(c, v) _mm_crc32_u32(c, v)
#define __crc32q(c, v) _mm_crc32_u64(c, v)
__GPUCC_MM_FN unsigned int __rold(unsigned int __a, int __n) { return __a << (__n & 31) | __a >> (-__n & 31); }
__GPUCC_MM_FN unsigned int __rord(unsigned int __a, int __n) { return __a >> (__n & 31) | __a << (-__n & 31); }
__GPUCC_MM_FN unsigned long long __rolq(unsigned long long __a, int __n) { return __a << (__n & 63) | __a >> (-__n & 63); }
__GPUCC_MM_FN unsigned long long __rorq(unsigned long long __a, int __n) { return __a >> (__n & 63) | __a << (-__n & 63); }
#define _rotl(a, n) __rold(a, n)
#define _rotr(a, n) __rord(a, n)
#define _lrotl(a, n) __rolq(a, n)
#define _lrotr(a, n) __rorq(a, n)



#endif
