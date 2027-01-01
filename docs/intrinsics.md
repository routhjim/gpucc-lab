# Intrinsics (`<emmintrin.h>` and its relatives)

State 2027-01-01: steps 1 to 4 of 5 are in. Every function of SSE, SSE2, SSE3, SSSE3, SSE4.1, AES and PCLMUL that has no MMX type compiles and gives gcc's result bit for bit.
Vectors of 16 bytes live in XMM registers, and `__SSE2__` is defined. AVX is missing.

## How it works

- **Types.** `__attribute__((vector_size(16)))` and `(32)` on an integer or floating type make a `TY_VEC` record (`ty_make_vec`). `__m128`, `__m128d`, `__m128i`, `__m256*` have fixed numbers (`TID_M128` ...); other element types get a record each.
  A value is the address of its bytes in RAX, as for structures, so all code that copies structures is right for it. Other sizes are refused.
- **ABI.** `classify_sysv_agg` gives SSE + SSEUP (`SYSV_SSEUP`), one XMM register, also inside structures and unions. 32 bytes go through memory, as gcc does without `-mavx`; with it they belong in a YMM register (to do with AVX).
  `va_arg` of a vector is refused: the prologue of a variadic function saves 8 bytes of each register.
- **Headers.** `scripts/gen_mmintrin.py` writes `include/?mmintrin.h` from a table (function, instruction, types). Each function is a macro for `__builtin_gpucc_mm(row of gpu_vec_ops.hpp, types, arguments)`; the few with an argument used twice are inline functions.
  The numbers of the rows are in the headers, so **new rows go to the end of the table**, and the script runs again.
- **Code.** `src/gpu_cg_mm.cuh`. The result goes from XMM0 into a slot of its own; whoever reads it right behind takes the store and the address back (`vec_end`, `take_frame_lea`, `drop_vec_store`).
  A vector of constants is 16 bytes of `.rodata`. A shift count that is no constant takes the form with a register. Other operands that must be constant and are not: an error.
- **Registers** (`GPUCC_XVEC=0`: off). `o2_xslot_stage` gives a vector in the frame a register like a `double`, with 16-byte moves around calls; a `volatile` one, one whose address is taken and 32-byte ones stay. Any other access to its bytes puts it in memory around that access.
  `gpu_ir_xvec.cuh` then reads originals instead of copies and puts loads and their address arithmetic into the operand. The combiner (`o2k_copy`) lets an operation write the register its result is copied to, which a VEX op can whatever it reads.
  The loop stage moves vector operations and constants out of loops (`vec_is_const_load`: a load from `.rodata`, marked in the unused immediate byte). Not 32-byte ones: a `vzeroupper` in the loop would end them. XMM14 and 15 share a liveness bit, so an op that writes one is never taken for dead.
  `may_alias` on a vector type no longer switches the facts of a whole function off; an element `v[i]` gets none.
- **Macros** (`isa_macros` in main.cu; `GPUCC_SSE_MACROS=0`: none): `__SSE__`, `__SSE2__` and their `_MATH__` always, `__SSE3__`, `__SSSE3__`, `__SSE4_1__` with AVX2 in the target, `__AES__`, `__PCLMUL__` with AVX-512 (Zen 4). None in kernel mode or with `-mno-sse`.
- **Loops**: `if (c) return x;` in a loop goes behind the function (`ret_leaves_loop`, `GPUCC_FE_OFF=0x200`: off); loop heads are aligned in functions with such moved blocks too, unless they have a jump table, and a loop of up to 16 rounds with intrinsics in it is written out.
- **Without AVX** (`--target=generic`): the same op with `VX_LEGACY` is encoded as SSE (`vec_encode_sse`), XMM15 helps where the result must be an operand.
- **GNU operators**: `+ - * & | ^ /` on two vectors of one type, `v[i]`, initialisers in braces, casts between vectors. Unary operators, comparisons, shifts and a vector with a scalar are refused.

## Speed

`tests/hip/mm_kernels.c`, million cycles / instructions for 4000 rounds, gcc -O3 -march=native against gpucc on Zen 4:

| | gcc | gpucc |
|---|---|---|
| sum of ints | 17.3 / 83 | 17.6 / 68 |
| memchr (movemask) | 32.1 / 116 | 32.4 / 117 |
| strlen | 31.4 / 100 | 31.6 / 101 |
| saxpy | 21.5 / 100 | 21.7 / 101 |
| unpack and shuffle | 33.8 / 181 | 34.2 / 183 |
| hash in 4 lanes | 108 / 165 | 109 / 150 |
| AES, 10 rounds | 102 to 121 / 263 | 103 / 264 |
| CRC by PCLMUL | 87 / 116 | 109 / 117 |
| dot product of doubles | 33.3 / 59 | 25.6 / 76 |
| ChaCha rounds | 68.9 / 117 | 69.1 / 106 |

CRC: gcc joins two exclusive ors into one `vpternlog` (AVX-512), 5 cycles a step instead of 6. Dot product: gcc fuses `_mm_mul_pd` and `_mm_add_pd`; gpucc does so only for scalars, and only with `-ffp-contract=fast`.

## Tests

`tests/hip/mm_all.py` (every function, 40 inputs, several immediates, against gcc), `fuzz_mm.py` (random programs), `mm_regs.c` (what may stay in a register and what may not), `mm_kernels.c`, `mm_abi.sh` (parameters, results, members, globals, both ways with gcc's objects), `mm_err.sh` (what must be refused).

## What is next

1. **Registers, what is left**: the 32 busiest slots of a function only (the stage runs once); a loop over `__m128i rk[]` computes `i << 4` in every step; `vpternlog`; fused vector operations under `-ffp-contract=fast`; `lea c(%rip)` and the load of a constant could be one instruction.
2. **zstd's row matcher** (levels 5 to 12) still takes about twice gcc's cycles with its SSE2 path: the time is in the scalar `ZSTD_row_update_internalImpl` and `ZSTD_row_nextCachedHash`, not in the vector code.
3. **The rest** (step 5): SSE4.2's string and CRC32 functions (not in the header: an undeclared function, so an error), POPCNT, BMI, `<immintrin.h>`, AVX, AVX2, FMA (the 32-byte kinds, `set` and the splats exist in `gen_gpucc_mm`; the headers, the ABI and frame slots aligned to 32 do not),
   and the macros that `-march=` and `-m...` define.
