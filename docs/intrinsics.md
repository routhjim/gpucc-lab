# Intrinsics (`<emmintrin.h>` and its relatives)

State 2027-01-01: steps 1 and 2 of 5 are in. Every function of SSE, SSE2, SSE3, SSSE3, SSE4.1, AES and PCLMUL that has no MMX type compiles and gives gcc's result bit for bit. `__SSE2__` is not defined yet, AVX is missing.

## How it works

- **Types.** `__attribute__((vector_size(16)))` and `(32)` on an integer or floating type make a `TY_VEC` record (`ty_make_vec`). `__m128`, `__m128d`, `__m128i`, `__m256*` have fixed numbers (`TID_M128` ...); other element types get a record each.
  A value is the address of its bytes in RAX, as for structures, so all code that copies structures is right for it. Other sizes are refused.
- **ABI.** `classify_sysv_agg` gives SSE + SSEUP (`SYSV_SSEUP`), one XMM register, also inside structures and unions. 32 bytes go through memory, as gcc does without `-mavx`; with it they belong in a YMM register (to do with AVX).
  `va_arg` of a vector is refused: the prologue of a variadic function saves 8 bytes of each register.
- **Headers.** `scripts/gen_mmintrin.py` writes `include/?mmintrin.h` from a table (function, instruction, types). Each function is a macro for `__builtin_gpucc_mm(row of gpu_vec_ops.hpp, types, arguments)`; the few with an argument used twice are inline functions.
  The numbers of the rows are in the headers, so **new rows go to the end of the table**, and the script runs again.
- **Code.** `src/gpu_cg_mm.cuh`. The result goes from XMM0 into a slot of its own; whoever reads it right behind takes the store and the address back (`vec_end`, `take_frame_lea`, `drop_vec_store`).
  A vector of constants is 16 bytes of `.rodata`. A shift count that is no constant takes the form with a register. Other operands that must be constant and are not: an error.
- **Without AVX** (`--target=generic`): the same op with `VX_LEGACY` is encoded as SSE (`vec_encode_sse`), XMM15 helps where the result must be an operand.
- **GNU operators**: `+ - * & | ^ /` on two vectors of one type, `v[i]`, initialisers in braces, casts between vectors. Unary operators, comparisons, shifts and a vector with a scalar are refused.

## Tests

`tests/hip/mm_all.py` (every function, 40 inputs, several immediates, against gcc), `fuzz_mm.py` (random programs), `mm_abi.sh` (parameters, results, members, globals, both ways with gcc's objects), `mm_err.sh` (what must be refused).

## What is next

1. **Registers** (step 3). Vectors still go through the frame between statements. `gpu_ir_xslot.cuh` gives `double` slots a register; it should take a slot whose accesses are all `VMOVUPS_LD` / `VMOVUPS_ST` at `[rbp + d]` of 16 bytes:
   `o2x_access` returns 16, the renamed op is `VMOVAPS`, spills around calls are 16 bytes. Then `IR_VEX` without a store is free of side effects, so `o2_du` may say `O2P_PURE` and dead ones go; loads may become memory operands
   (not with `VX_LEGACY`). Accesses must say their width: `vec_mem_bytes`. Measure on a few kernels and zstd's row matcher.
2. **Macros** (step 4). `__SSE__`, `__SSE2__` not in kernel mode or with `-mno-sse`; `tools/ab.py` with two compilers shows which programs change. The files that look at them are listed in [gaps.md](gaps.md).
   zstd then needs `_tzcnt`-like builtins no more than before; x264's `util.h` has inline assembly behind the macro.
3. **The rest** (step 5): SSE4.2's string and CRC32 functions (not in the header: an undeclared function, so an error), POPCNT, BMI, `<immintrin.h>`, AVX, AVX2, FMA (the 32-byte kinds, `set` and the splats exist in `gen_gpucc_mm`; the headers, the ABI and frame slots aligned to 32 do not),
   and the macros that `-march=` and `-m...` define.
