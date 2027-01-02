# Intrinsics (`<emmintrin.h>` and its relatives)

State 2027-01-01: every function of SSE to SSE4.2, AES, PCLMUL, POPCNT, LZCNT, BMI1, BMI2, F16C, AVX, AVX2 and FMA that has no MMX type compiles and gives gcc's result bit for bit
(which of two NaNs comes out of a fused operation or a dot product is gcc's free choice and may differ). Vectors of 16 and 32 bytes live in XMM and YMM registers. The macros of all of them are defined when the target has the instructions.

## How it works

- **Types.** `__attribute__((vector_size(16)))` and `(32)` on an integer or floating type make a `TY_VEC` record (`ty_make_vec`). `__m128`, `__m128d`, `__m128i`, `__m256*` have fixed numbers (`TID_M128` ...); other element types get a record each.
  A value is the address of its bytes in RAX, as for structures, so all code that copies structures is right for it. Other sizes are refused.
- **ABI.** `classify_sysv_agg` gives SSE + SSEUP (`SYSV_SSEUP`), one XMM register, also inside structures and unions. 32 bytes: one YMM register (`sysv_ymm`, 4 eightbytes), without AVX in the target in memory, as gcc does. An unnamed argument of 32 bytes is always on the stack.
  The prologue of a variadic function saves all 16 bytes of the registers in files that know `__m128`.
- **Headers.** `scripts/gen_mmintrin.py` writes `include/?mmintrin.h` from a table (function, instruction, types). Each function is a macro for `__builtin_gpucc_mm(row of gpu_vec_ops.hpp, types, arguments)`; the few with an argument used twice are inline functions.
  The numbers of the rows are in the headers, so **new rows go to the end of the table**, and the script runs again.
- **Code.** `src/gpu_cg_mm.cuh`. The result goes from XMM0 into a slot of its own; whoever reads it right behind takes the store and the address back (`vec_end`, `take_frame_lea`, `drop_vec_store`).
  A vector of constants is 16 bytes of `.rodata`. A shift count that is no constant takes the form with a register. Other operands that must be constant and are not: an error.
- **Registers** (`GPUCC_XVEC=0`: off). `o2_xslot_stage` gives a vector in the frame a register like a `double`, with 16-byte moves around calls; a `volatile` one, one whose address is taken and 32-byte ones stay. Any other access to its bytes puts it in memory around that access.
  `gpu_ir_xvec.cuh` then reads originals instead of copies and puts loads and their address arithmetic into the operand. The combiner (`o2k_copy`) lets an operation write the register its result is copied to, which a VEX op can whatever it reads.
  The loop stage moves vector operations and constants out of loops (`vec_is_const_load`: a load from `.rodata`, marked in the unused immediate byte). Not 32-byte ones: a `vzeroupper` in the loop would end them. XMM14 and 15 share a liveness bit, so an op that writes one is never taken for dead.
  `may_alias` on a vector type no longer switches the facts of a whole function off; an element `v[i]` gets none.
- **32 bytes** (`mm32_unit`, `VX_YMM`): in a file that has the type `__m256i`, no op `vzeroupper` stands in a function, and ops of 32 bytes carry a mark that lets them stay in registers.
  `o2vz_stage`, at the end of the optimizer, makes every copy of a register one of 32 bytes and marks the calls and returns that dirty upper halves reach (`r2` = `IR_YMM_CLEAR`): their encoding begins with `vzeroupper`. Calls with YMM arguments and returns of one have `IR_YMM_LIVE`. At -O0 there is none.
  The frame is aligned to 16 only: spills use unaligned moves; a local whose address is seen gets a place aligned to 32. Parameters of inlined functions are judged by the body of that function: taking them for aligned objects cost ggml's loops a factor of 10.
- **Registers no field names** (`vec_names_d`): `pcmp?str?` write ECX or XMM0. General-register instructions (crc32, BMI, popcnt) are rows of the same table, forms `VF_GGG` to `VF_GDG`.
- **Fused operations** (`o2vx_fma`): 213 becomes 231 when the sum stays in its register, and factors change places when that saves a copy.
- **Immediates** out of range are refused where gcc refuses them (`LIM`, `MASKED` in the script). Gathers are written as single loads. `-mno-avx` and `-mno-avx2` both take AVX, FMA and AVX-512 from the target.
- **Macros** (`isa_macros` in main.cu; `GPUCC_SSE_MACROS=0`: none): `__SSE__`, `__SSE2__` and their `_MATH__` always, `__SSE3__` to `__SSE4_2__`, `__F16C__`, `__AVX__`, `__AVX2__` with AVX2 in the target (`GPUCC_AVX_MACROS=0`: the last two and `__FMA__` not), `__FMA__`, `__POPCNT__`, `__LZCNT__`, `__BMI__`, `__BMI2__` with theirs, `__AES__`, `__PCLMUL__` with AVX-512 (Zen 4). None in kernel mode or with `-mno-sse`.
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

`tests/hip/mm_kernels32.c` (AVX2, FMA, BMI), million cycles / instructions for 10000 rounds:

| | gcc | gpucc |
|---|---|---|
| dot product, 4 fused sums | 20.7 / 28.5 | 21.6 / 49.9 |
| saxpy, fused | 6.8 / 31.0 | 11.0 / 47.2 |
| memchr | 10.7 / 26.0 | 11.1 / 26.8 |
| bit count by table | 17.6 / 61.9 | 24.0 / 78.1 |
| bytes to words and back | 36.9 / 123.2 | 42.2 / 175.2 |
| Mandelbrot | 97.4 / 140.4 | 99.9 / 161.4 |
| 4x4 matrices | 27.2 / 72.0 | 30.0 / 177.7 |
| ChaCha rounds | 90.2 / 170.4 | 90.5 / 141.2 |
| BMI and crc32 | 232.6 / 655.6 | 291.1 / 779.3 |

`arch/x86/quants.c` of ggml (26 dot products with AVX2, same results as gcc -O3 but for one that gcc fuses): cycles 1.1 to 7 times gcc's, see below.

## Tests

`tests/hip/mm_all.py` (every function, 40 inputs, several immediates, against gcc), `fuzz_mm.py` (random programs), `mm_regs.c` (what may stay in a register and what may not), `mm_kernels.c`, `mm_abi.sh` (parameters, results, members, globals, both ways with gcc's objects), `mm_err.sh` (what must be refused), `mm_abi32.c` and `mm_regs32.c` (the same questions for 32 bytes), `MM_WIDE=1 fuzz_mm.py`, `MM_IMM=1 mm_all.py` (immediates out of range).

## What is next

1. **Registers, what is left**: the 32 busiest slots of a function only (the stage runs once); a loop over `__m128i rk[]` computes `i << 4` in every step; `vpternlog`; fused vector operations under `-ffp-contract=fast`; `lea c(%rip)` and the load of a constant could be one instruction.
2. **zstd's row matcher** (levels 5 to 12) still takes about twice gcc's cycles with its SSE2 path: the time is in the scalar `ZSTD_row_update_internalImpl` and `ZSTD_row_nextCachedHash`, not in the vector code.
3. **ggml's loops**: `q2_K`, `q3_K`, `iq3_s`, `iq2_s`, `q5_K`, `tq1_0` take 4 to 7 times gcc's cycles. Seen so far: values that stay in the frame. A slot of 32 bytes that shares its place with one of 16 bytes of another scope stays in memory (also `hist` in mm_kernels32.c);
   only the 32 busiest slots get registers.
4. **Loops**: an address of a named array (`lea x(%rip)`) and a 64-bit constant alone are not taken out of a loop (`o2l_slice` wants two ops or a heavy one): `saxpy` and `bits` in mm_kernels32.c.
5. **Once seen, not explained**: a compile of `tests/hip/vector/fuzz_words.py` seed 6 ended with an error during a ship; 112 repetitions under load were clean. The test now shows the end of the message.
