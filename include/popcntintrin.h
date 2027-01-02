/* Made by scripts/gen_mmintrin.py: change that. The functions are those of Intel's Intrinsics Guide. */
#ifndef _GPUCC_POPCNTINTRIN_H
#define _GPUCC_POPCNTINTRIN_H

#define _mm_popcnt_u32(a) __builtin_gpucc_mm(339, 0xe7u, a)
#define _mm_popcnt_u64(a) __builtin_gpucc_mm(350, 0xf8u, a)
#define _popcnt32(a) _mm_popcnt_u32(a)
#define _popcnt64(a) ((int)_mm_popcnt_u64(a))

#endif
