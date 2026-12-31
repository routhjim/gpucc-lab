# Loop vectoriser: `-fvectorize`

gpucc's first loop vectoriser. Simple counted loops over arrays get an AVX2 loop (32 bytes per
vector: 8 x `int`/`float`, 4 x `long`/`double`, 32 x byte) in front of the original loop, behind a
test made at run time. The original loop is kept: it finishes the last few elements, and it
runs alone whenever the test says the vector loop is not safe or not worth it.

Off by default. Nothing in the pipeline changes without the switch (section "Off means off").

    gpucc -fvectorize prog.c                    # or GPUCC_VECTORIZE=1
    gpucc -fvectorize-report prog.c             # also lists every loop: vectorised, or why not
    gpucc -fvectorize -fvectorize-fp-reassoc    # also sums over float/double, and FMA (or -ffast-math,
                                                # GPUCC_VECTOR_FP_REASSOC=1): results then differ in rounding
    GPUCC_VECTOR_UNROLL=1|2|4                   # vectors per pass (default: 4 for pure reductions, 2 with stores)
    GPUCC_VECTOR_COPY=1                         # also 16-byte moves for memcpy(d, s, 16|32|48|64); no gain measured

The vectoriser is never applied with `-mno-sse`, with `-mcmodel=kernel` (or `-fno-pie`, which selects
the same code model in gpucc), or when `GPUCC_VECTOR_ISA` is set to anything but `avx2`.

Default on or off for hosted builds is one line: `VECTORIZE_DEFAULT` in `src/main.cu`.

In short (Ryzen 9 8945HX, gcc 16.2.1, 2026-12-30; details in "Measurements"): on the twelve loop
kernels gpucc goes from 2.64x of gcc -O3 to 0.73x (geometric mean of times; seven kernels
vectorised, eight with the reassociation switch), the 14 PolyBench kernels with a recognised loop
from 2.51x to 1.43x (heat-3d 5.8x faster, gemm 8.4x), the five large programs do not move, and the
SQLite compile takes 29 ms (10%) longer with the switch on.

## Design

Two parts, with one narrow interface between them.

**Back end: one IR op for every vector instruction.** `IR_VEX` carries a row number of the table
in `src/gpu_vec_ops.hpp` (143 VEX-encoded instructions: moves, packed float/double/integer
arithmetic, compares, blends, widening loads, packs, broadcasts, shuffles, FMA, `vzeroupper`) plus
its operands. The table drives

- the encoder (`vec_encode`: GPU lowering kernel, the host encoder and the host assembly emitter,
  which writes `.byte` lines);
- the optimizer's register model (`o2_du`): an `IR_VEX` reads and writes whole XMM/YMM registers,
  never EFLAGS, and memory only through its one operand; it is not removable; a vector store clears
  the optimizer's knowledge of frame contents exactly like a scalar store through a pointer;
- one optimizer step of its own (`o2_vex_fold_chunk`, run with the indexed-addressing pass), which
  folds the address arithmetic in front of a vector instruction into its operand:
  `lea rax,[r11+r8*4+32]; vmulps ymm0,ymm8,[rax]` becomes `vmulps ymm0,ymm8,[r11+r8*4+32]`.

The code generator gets one builtin, `__builtin_gpucc_vec(insn, L, d, s1, s2, imm [, expr])`: one
instruction on explicit register numbers, with `[expr]` as the memory operand when `expr` is given.
Two pseudo instructions move scalars in and out: broadcast the C expression `expr` into every lane,
and return lane 0 of a register as a C value. The single-pass code generator learns nothing about
loops or vectors.

**Front end: a source rewrite on the host** (`src/gpu_vec_rewrite.hpp`), in the place and manner of
the `-fgpu-offload` rewrite: after the GPU preprocessor, before the GPU lexer, the preprocessed
text of each translation unit is scanned in ordinary C++. A recognised loop

    for (int i = 0; i < n; i++) y[i] = a * x[i] + y[i];

is replaced by (shortened; the real text is one line)

    { int i = 0; int T = 0;
      if (<y[i], x[i], a are float; i, n are int>  &&  (long)n - (long)i >= 16) {
          long C = (long)n - (long)i;  float* P0 = &y[i];  const float* P1 = &x[i];
          if ((char*)P0 == (char*)P1 || (char*)P0 + C*4 <= (char*)P1 || (char*)P1 + C*4 <= (char*)P0) {
              T = 1;
              long J = 0, M = C - 16;
              <ymm8 = broadcast(a)>
              while (J <= M) { <ymm0 = ymm8 * [P1+J]; ymm0 += [P0+J]; [P0+J] = ymm0; same at J+8>  J += 16; }
              M += 8; while (J <= M) { <one vector> J += 8; }
              i += J;  <vzeroupper>
          } }
      if (T) { for (; i < n; i++) y[i] = a * x[i] + y[i]; }            // what is left
      else   { i = 0; for (; i < n; i++) y[i] = a * x[i] + y[i]; } }   // the loop as it was

The original loop is there twice when its counter starts at a literal (once otherwise): the
fallback copy sets the counter again right in front of its loop, which is the shape the
optimizer's loop stage needs to treat the counter as an index register; a shared copy made the
fallback path 44% slower than without the switch.

The rewriter does everything a vectoriser has to decide: which loops, C's type rules, instruction
selection, YMM register assignment, unrolling. What it writes is compiled like any other C; the
loop control, the pointer set-up and the guard go through gpucc's normal code generator and
optimizer. The inner loop that comes out for the example is

    vmulps (%r11,%r8,4),%ymm8,%ymm0
    vaddps (%r10,%r8,4),%ymm0,%ymm0
    vmovups %ymm0,(%r10,%r8,4)
    vmulps 0x20(%r11,%r8,4),%ymm8,%ymm0
    vaddps 0x20(%r10,%r8,4),%ymm0,%ymm0
    vmovups %ymm0,0x20(%r10,%r8,4)
    lea    0x10(%r8),%r8
    cmp    %rsi,%r8
    jle    <top>

Why this route and not the others:

- *In the code generator* (pattern-match the token range of a `for` statement and emit both
  loops): the generator is a single-pass recursive-descent compiler running one function per GPU
  thread. A vectoriser needs a tree of the loop body, a type for every node, a second walk for
  instruction selection, tables of invariants and loaded elements: data structures that device code
  cannot have cheaply. On the host they are `std::vector` and `std::map`, and the result can be
  read as text.
- *In the optimizer* (recover loops from the x86-level IR): the IR has no arrays, trip counts or
  types, passes may not insert instructions, and four other branches are changing that file.
- *Types.* Unlike the offload rewrite, a vectoriser cannot leave every type question to the
  compiler: whether `a[i] >> 3` is an arithmetic shift, whether `x * 0.5` is computed in double,
  whether `u8 * u8` is a 32-bit product, decide which instructions are right. So the rewriter keeps
  a symbol table from the declarations in the text (file scope, parameters, blocks, typedefs) and
  applies the integer promotions and usual arithmetic conversions itself. To stay safe against
  anything it misreads, **every type it relied on is tested again by the compiler** in the guard
  (`__builtin_types_compatible_p(__typeof__(y[i]), float)` and so on, all compile-time constants;
  gpucc drops the whole vector branch when one is false).
- It keeps the vector work out of shared files: 15 lines in `gpu_ir_opt2.cuh` for the register
  model plus one new function there (75 lines in all), a 100-line builtin in
  `gpu_func_codegen.cuh`, a 50-line hook in `frontend.cu`; the other 2,100 lines are in two new
  files.

Costs of the route: the text of every translation unit goes to the host and back when the switch is
on (section "Compile time"); recognition is limited to what is visible in the loop's text plus the
declarations; and the vector loop's control code is only as good as gpucc's scalar code.

### Target description

The vectoriser reads the target table ([target.md](target.md)):

| switch | target table | state |
|---|---|---|
| `GPUCC_VECTOR_ISA=avx2` (anything else: off) | `avx2` (0: off; an SSE2 body is not implemented) | read; the variable overrides the field |
| 32-byte vectors | `vector_bits` (256 on znver4, which runs 512-bit operations as two halves) | read: below 256 the vectoriser is off |
| FMA under `-fvectorize-fp-reassoc` (`Options::fma`) | `fma` | read |
| YMM0..15 | `vec_regs` | not read |
| (none yet) | `avx512`: masked remainders, see "Next steps" | not read |
| guard threshold: 2 vectors; unroll 2 or 4 | candidates for new fields | not fields |

So `--target=generic` (no `avx2`) never vectorises, whatever `-fvectorize` says.

`-mno-sse` and kernel mode override the table, as now.

## What is recognised

A `for` statement inside a function whose header is

    for ( [type] i = start ;  i < bound  |  i <= bound ;  i++ | ++i | i += 1 | i = i + 1 )

- `i`: a local `int`, `unsigned`, `long`, `unsigned long` (or a typedef of one) whose address is
  never taken, declared in the header or before. `start` is any expression.
- `bound`: integer names and constants with `+ - *` and parentheses, not mentioning `i`.

and whose body is one statement or a block of statements, each one of

- **store** `X[..] = e;` or `X[..] op= e;` with `op` one of `+ - * / & | ^ << >>`;
- **reduction** `s += e;  s -= e;  s |= e;  s &= e;  s ^= e;  s = s + e;` (and `| ^ &`), `s++;`,
  where `s` is a local arithmetic variable whose address is never taken and that appears nowhere
  else in the loop. Also under a condition: `if (c) s += e;`, `if (c) s++;` (one statement, no
  `else`). Several accumulators per loop are fine. The accumulator may be wider than the summed
  value (`uint64_t s; s += a[i]` with `uint32_t` elements).
  Over `float`/`double` only with `-fvectorize-fp-reassoc`;
- **minimum / maximum** `if (e > m) m = e;` with any of `< > <= >=` and `m` on either side, the two
  `e` spelled the same; `m` as for a reduction. 32-bit lanes (`vpmaxsd`, `vpminud`, ...); over
  floating point only with `-fvectorize-fp-reassoc` (`vmaxps` treats NaN differently from the
  source's comparison);
- **temporary** `int v = e;` declared in the body (a type of 4 or 8 bytes), later `v = e;`,
  `v op= e;`.

Array elements are `X[i + c]`, `X[c + i]`, `X[inv + i - c]`, `X[inv][i]`, in general: every
subscript but the last invariant, the last one `i` plus or minus invariant terms (`in[(y - 1) * w +
x]` in a loop over `x`). `X` is a pointer variable with one subscript, or an array with as many
subscripts as declared dimensions (`double A[N][M]`, also as a parameter). An element whose
subscripts are all invariant (`A[i][k]` in a loop over `j`) is read once before the loop.

Expressions `e`: array elements, scalar variables, constants, temporaries, casts to arithmetic types
of 4 or 8 bytes, unary `- + ~`, `+ - *`, `/` on floating point, `& | ^`, `<< >>` by an invariant
count, comparisons and `&& ||` as conditions, and `c ? a : b`.

Element and variable types: `signed/unsigned char` (through `int8_t`/`uint8_t`; plain `char` is not
handled because its signedness is a compiler flag), `short`, `int`, `long`, `long long` and their
unsigned forms, `float`, `double`. Conversions follow C:

| conversion | instruction |
|---|---|
| 8/16-bit element used in arithmetic (promotion to `int`) | widening load (`vpmovzxbd`, `vpmovsxwd`, ...) |
| 8/16/32-bit integer to 64-bit | `vpmovzx*q` / `vpmovsx*q` |
| `int` to `float` / `double`, `float` to `double`, `double` to `float` | `vcvtdq2ps`, `vcvtdq2pd`, `vcvtps2pd`, `vcvtpd2ps` |
| `int` result stored to an 8/16-bit element | mask, `vpackusdw`, `vpackuswb` (8 elements per vector) |
| 64-bit product of two 32-bit values (`(int64_t)a[i] * b[i]`) | `vpmuldq` / `vpmuludq` |

The number of elements per vector is 32 bytes divided by the widest type in the loop: a loop that
sums `uint32_t` into a `uint64_t` handles 4 elements per vector (loaded with `vpmovzxdq`).
Unsigned 32-bit comparisons use `vpminud`/`vpmaxud` + `vpcmpeqd`. Conditions select with
`vblendvps/pd` or `vpblendvb`; a conditional count subtracts the compare mask.

**Not recognised** (compiled exactly as before; `-fvectorize-report` gives the reason for each loop
whose header matched): steps other than 1, counting down, `!=` conditions, `while`/`do`; `short` or
`char` counters; a bound that calls a function or reads memory (`p->n`, `a[0]`); calls, `break`,
`return`, `goto`, nested blocks or loops in the body; stores under a condition; a counter used as a
value (`a[i] = i`); indirect subscripts (`a[b[i]]`, histograms), non-unit strides (`a[2 * i]`,
`a[i][j]` in a loop over `i`), `a[n - 1 - i]`; struct members and pointer dereferences (`p[i].x`,
`*p++`); any accumulator update that is not one of the forms above (`h = (h ^ x) * k`,
`m = a[i] > m ? a[i] : m`, the position of a maximum, 64-bit minimum/maximum), accumulators that
are globals, `*p`, or array elements (`x[i] += A[i][j] * y[j]` in a loop over `j`); integer
division and remainder, `!`,
comparison results used as numbers; 64-bit multiplies other than 32 x 32, arithmetic right shift
of 64-bit values, shifts by a varying count; `unsigned` to floating point, floating point to
integer; unsigned 64-bit comparisons; an element read only under a condition (`a[i] > 0 ? b[i] :
0`: `b[i]` might not be readable in every iteration); `volatile` or `_Atomic` anything; and, in a
loop that stores to memory, any scalar or pointer the loop reads that is a global or has its
address taken anywhere in the function (the store could change it), with one exception: arrays.

`tests/hip/vector/nearmiss.c` has one function per case.

## Constant-size copies (`GPUCC_VECTOR_COPY=1`, off by default)

With the vectoriser on and `GPUCC_VECTOR_COPY=1`, `memcpy`, `memmove`, `__builtin_memcpy` and
`__builtin_memmove` calls whose size argument is the literal 16, 32, 48 or 64 (after
preprocessing, so `sizeof` does not count but macros that expand to a number do) become 16-byte
moves through XMM0..3, all loads before all stores, which is also right for overlapping `memmove`
ranges. Only 128-bit moves are used, so no `vzeroupper` is needed around them.

The motivating case was zstd's `ZSTD_copy16`, which without SSE intrinsics is two 16-byte `memcpy`
calls through a stack buffer. gpucc expands each call into two 8-byte load/store pairs; with the
switch each becomes one `vmovdqu` load/store pair. **It does not pay**: zstd executes 0.8% more
instructions with the copies than without (5,062M against 5,023M; the base compiler: 5,052M),
and the run time does not move. The buffer between the two copies stays, and the copy is a
small part of what `ZSTD_wildcopy`'s callers do. Removing the buffer needs store-to-load
forwarding of 16-byte values in the optimizer, which is where this should be done. The code is
kept, tested, and off.

## The guard

Three tests, evaluated in this order; the first two parts are skipped at compile time when false.

1. **Types** (compile-time constants): each array element, scalar, accumulator, counter, cast and
   temporary type has the type the rewriter read from the declarations.
2. **Trip count**: `(long)bound - (long)i >= 2 * elements per vector` (`+ 1` for `<=`). When the
   source comparison is unsigned (`unsigned i` or an unsigned bound), also `(long)i >= 0 &&
   (long)bound >= 0`: only then does the 64-bit signed comparison used by the vector loop agree
   with the source's.
3. **Overlap**, for every stored element D against every other array reference R of the loop:
   - R is the same text as D (`a[i] = a[i] * 2`): no test;
   - R is on the same pointer at another constant offset (`a[i] = a[i - 1] + b[i]`,
     `a[i] = a[i - 20] + 1`): vector only if the loop is shorter than the distance. When the
     distance is below the minimum trip count that can never hold, and the loop is not rewritten
     at all;
   - otherwise `&D == &R  ||  &D + count <= &R  ||  &R + count <= &D` on the addresses at loop
     entry: the two ranges are the same range (every iteration then reads and writes its own
     element) or do not touch;
   - an invariant element must lie outside every stored range.

Nothing is proved at compile time about aliasing. `restrict` is ignored.

Everything else the loop reads (bounds, scalars, pointer variables) is invariant by construction:
in a loop with stores these must be locals or parameters whose address is never taken in the
function, so no store can reach them; arrays cannot be reassigned; accumulators and temporaries
are the only variables the body assigns.

## Correctness

- Integer results are bit-identical to gcc and to gpucc's scalar code: lanes wrap exactly like the
  scalar operations, widening and narrowing follow C's conversions, comparisons use the signedness
  of the common type.
- Element-wise floating-point loops (saxpy, scaling, stencils, matrix rows) are bit-identical: the
  expression tree is evaluated in the source's order, one IEEE operation per source operation, and
  `a * x + y` is **not** contracted into an FMA.
- Reductions over floating point exist only under `-fvectorize-fp-reassoc`. They add in a different
  order (one partial sum per lane and unrolled copy: 16 for `double`, 32 for `float`) and contract
  `s += a[i] * b[i]` into `vfmadd231`. `tests/hip/vector/fpred.c` checks them to a relative
  tolerance of 1e-4 (`float`) and 1e-11 (`double`) on positive data; on data with cancellation the
  difference can be arbitrarily larger, as with any reordered sum.
- YMM registers do not survive calls and none is live across one: recognised bodies contain no
  call, and `vzeroupper` ends every vector section. Values that live across statements (broadcast
  invariants, accumulators) are kept in YMM8..15; the optimizer's own use of XMM8 and up for
  floating-point locals is switched off by its existing check in any function that mentions them.

## Off means off

Without the switch the rewrite hook is not called, the new token never appears, and no `IR_VEX` is
ever created; the optimizer's new step runs over every function but only acts on `IR_VEX`
(but see "A fragile spot").
`.text` of the objects of the five benchmark programs, upstream compiler against this branch with
the switch off: identical, see "Measurements".

## Measurements

All on this branch merged with the current upstream (244c1b5: loop-invariant code motion,
helpers with loops no longer inlined); "base" is upstream alone. Times are the minimum of 5 runs
(PolyBench: 3) pinned to one core, with other jobs on the machine: gcc's own time moved by up to
11% between the first and the last column of a table, so read the times to about 10% and the
instruction counts (user mode, whole kernel or program) as exact.

### The twelve loop kernels (`tests/hip/loops.c`), each run alone

Milliseconds, and millions of instructions executed. gcc 16.2.1. Every checksum equals gcc's
(`+reassoc`: `dot_f64` equal after the benchmark's rounding).

| kernel | gcc -O3 | gcc -O3 znver4 | gpucc base | gpucc -fvectorize | + fp-reassoc | | gcc -O3 | znver4 | base | vectorize | + fp-reassoc |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| | ms | ms | ms | ms | ms | | Mi | Mi | Mi | Mi | Mi |
| sum_u32 | 14.90 | 9.29 | 79.27 | **6.79** | 6.42 | | 524 | 155 | 1049 | **144** | 144 |
| dot_i32 | 71.91 | 16.81 | 80.32 | **14.53** | 13.83 | | 1468 | 393 | 1678 | **249** | 249 |
| saxpy_f32 | 84.10 | 87.65 | 80.92 | **14.80** | 13.79 | | 431 | 429 | 2097 | **118** | 118 |
| dot_f64 | 59.79 | 16.69 | 119.60 | 126.88 | **28.85** | | 734 | 184 | 2097 | 2097 | **144** |
| matmul_f64 | 13.22 | 9.59 | 79.26 | **12.45** | 12.01 | | 373 | 62 | 2560 | **181** | 181 |
| stencil_f32 | 15.33 | 11.16 | 105.76 | **11.18** | 11.51 | | 295 | 54 | 3344 | **117** | 117 |
| histogram | 44.44 | 44.09 | 65.62 | 66.18 | 83.40 | | 1049 | 1049 | 1887 | 1887 | 1887 |
| prefix_sum | 23.59 | 22.45 | 33.57 | 33.46 | 42.08 | | 524 | 524 | 944 | 944 | 944 |
| xorshift_mix | 81.87 | 81.02 | 80.96 | 80.64 | 81.72 | | 1678 | 1678 | 2202 | 2202 | 2202 |
| count_if | 21.14 | 9.91 | 231.06 | **7.71** | 8.08 | | 629 | 193 | 1947 | **177** | 177 |
| byte_scale | 42.99 | 41.10 | 138.24 | **17.50** | 18.79 | | 852 | 853 | 4406 | **447** | 447 |
| nbody_f64 | 17.80 | 11.88 | 59.90 | 57.96 | 61.18 | | 326 | 200 | 1155 | 1155 | 1155 |

Geometric mean of gpucc time over gcc -O3 time: 2.64 before, 0.73 with `-fvectorize`; over
`gcc -O3 -march=znver4`: 4.03 before, 1.12 after. With the switch off the instruction counts are
those of the base column in all twelve.

- Seven kernels are vectorised by default, `dot_f64` with the reassociation switch. Not
  vectorised: `histogram` (indirect subscript), `prefix_sum` (each element depends on the one
  before), `xorshift_mix` (the hash is order-dependent), `nbody` (struct fields, and a reduction
  nest).
- `dot_f64`: gcc sums in order with a vector multiply; gpucc needs the switch, and is then 1.7x
  behind gcc -O3 znver4 in time with fewer instructions (its four accumulators are fed with
  `vfmadd231pd` from memory; gcc's code was not examined).
- The three rows where the last column's time is well above the others with identical instruction
  counts (histogram, prefix_sum) are code-placement or machine noise, not different code.
- gcc's own numbers contain surprises that were not looked into (saxpy 84 ms for 431M instructions).

### PolyBench/C 4.2.1, the kernels with a vectorised loop (LARGE dataset)

Seconds printed by the kernel; instructions for the whole program, which includes initialising
and printing the arrays. Output: the array dump is byte-identical to gcc -O3's in every column,
`+ fp-reassoc` included (the dump prints two decimals).

| kernel | gcc -O3 s | base s | -fvectorize s | + fp-reassoc s | base Mi | vectorize Mi | loops | time, vectorize / base |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| covariance | 0.8985 | 2.4510 | 2.3861 | 2.3936 | 25269 | 20205 | 1 | 0.97 |
| atax | 0.0035 | 0.0113 | 0.0100 | 0.0100 | 215 | 172 | 2 | 0.89 |
| bicg | 0.0097 | 0.0094 | 0.0094 | 0.0094 | 223 | 227 | 1 | 1.00 |
| doitgen | 0.2773 | 1.3778 | 1.1289 | 1.0534 | 15615 | 15054 | 1 | 0.82 |
| gemm | 0.1799 | 0.7979 | 0.0948 | 0.0936 | 27892 | 4357 | 2 | 0.12 |
| gemver | 0.0084 | 0.0236 | 0.0219 | 0.0226 | 389 | 236 | 2 | 0.93 |
| syr2k | 0.7169 | 1.1384 | 0.9625 | 0.9811 | 29695 | 26087 | 1 | 0.85 |
| syrk | 0.3006 | 0.4971 | 0.4457 | 0.4447 | 18154 | 16705 | 1 | 0.90 |
| durbin | 0.0017 | 0.0043 | 0.0034 | 0.0033 | 157 | 132 | 1 | 0.80 |
| deriche | 0.1147 | 0.2318 | 0.2178 | 0.2177 | 16221 | 16057 | 2 | 0.94 |
| fdtd-2d | 0.5889 | 1.5025 | 0.9417 | 0.5933 | 54034 | 12712 | 4 | 0.63 |
| heat-3d | 1.2096 | 5.7883 | 1.0034 | 0.9641 | 171565 | 17573 | 2 | 0.17 |
| jacobi-1d | 0.0004 | 0.0009 | 0.0003 | 0.0003 | 57 | 36 | 2 | 0.29 |
| jacobi-2d | 1.2671 | 2.5023 | 0.5903 | 0.6659 | 69818 | 7923 | 2 | 0.24 |
| *mvt (no loop vectorised)* | 0.0065 | 0.0203 | 0.0204 | 0.0209 | 236 | 236 | 0 | 1.00 |
| *trisolv (no loop vectorised)* | 0.0014 | 0.0046 | 0.0046 | 0.0046 | 103 | 103 | 0 | 1.00 |

Over these 14 kernels the geometric mean of gpucc / gcc -O3 goes from 2.51 to 1.43; gemm, heat-3d,
jacobi-1d and jacobi-2d are now faster than gcc -O3 without `-march`. The other 16 kernels of the
suite have no recognised loop: their inner loops accumulate into an array element
(`x[i] += A[i][j] * y[j]`), walk a column, or have triangular bounds with a reduction.
fdtd-2d's two "vectorize" columns differ by a third with the same instruction count: that kernel
is bound by memory traffic, which other jobs on the machine were also producing.
Correctness run of the whole suite (`scripts/suites/polybench.py --no-time`, SMALL dataset) with
`GPUCC_VECTORIZE=1`: 30/30 match on the first attempt.

### The five programs

Seconds (minimum of 5) and millions of instructions; all outputs equal gcc's.

| program | gcc -O3 | base | switch off | -fvectorize | base Mi | off Mi | -fvectorize Mi | .text base | .text -fvectorize |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| zlib | 0.268 | 0.409 | 0.402 | 0.422 | 10427 | 10427 | 10427 | 82,033 | 82,266 |
| Lua | 0.339 | 0.609 | 0.611 | 0.610 | 17230 | 17230 | 17230 | 293,845 | 293,845 |
| zstd | 0.077 | 0.227 | 0.224 | 0.224 | 5052 | 5052 | 5023 | 459,315 | 466,161 |
| mbedTLS | 0.198 | 0.443 | 0.466 | 0.612 | 10385 | 10385 | 10385 | 755,393 | 763,217 |
| SQLite | 0.364 | 0.691 | 0.700 | 0.674 | 8713 | 8713 | 8713 | 1,806,699 | 1,807,515 |

Nothing these workloads spend time in is a recognised loop: four instruction counts are unchanged
and zstd's drops by 0.6%. The mbedTLS times (one SHA-256 pass over 64 MB) scatter by 40% with
identical instruction counts; that is the machine, not the code. Code size grows by 0 to 1.5%.

### Off means off, measured

`.text` of every object, upstream compiler against this branch with the switch off, each compiled
three times (a known variation in data ordering can make two compiles of the same compiler differ;
none occurred): zlib 15 of 15 objects identical, Lua 33 of 33, zstd 32 of 32, mbedTLS 96 of 96,
SQLite 2 of 2. The twelve kernels: identical disassembly except for the addresses of two string
constants, which trade places in `.rodata`.

### Compile time

SQLite, two files in one invocation, 3.47 MB of preprocessed text, `--profile`, median of 5:

| | switch off | `GPUCC_VECTORIZE=1` | |
|---|---:|---:|---:|
| wall time inside gpucc | 296.6 ms | 325.3 ms | +28.8 ms (+9.7%) |
| GPU stages | 263.8 ms | 270.2 ms | +6.4 ms |

The cost is on the host: the preprocessed text is copied from the device, lexed and scanned by one
thread (16 ms for SQLite's 2.7 MB when timed alone), and copied back; the few extra milliseconds
in the GPU stages are the two rewritten loops. A first version cost 92 ms in all: its lexer compared
every punctuator against a list of strings. Not measured: a kernel-sized batch (the switch is off in
kernel mode), and many small files, where the fixed cost of the copy per invocation matters more.

### The scalar path

| case | base | -fvectorize |
|---|---:|---:|
| saxpy, 1000 elements, arrays overlap (guard refuses), instructions per call | 10,024 | 10,061 |
| saxpy, 7 elements (below the threshold), instructions per call | 93 | 110 |
| sum of 7 `int`, instructions per call | 68 | 82 |
| saxpy, 40 elements, instructions per call | 424 | 96 |
| sum of 40 `int`, instructions per call | 265 | 100 |

A loop that enters with fewer than 16 iterations pays about 15 instructions for the guard and the
larger frame. gcc -O3 needs 17 instructions for the 7-element saxpy call and 43 for the 40-element
one.

## A fragile spot (found while merging with the loop stage)

On top of the loop-hoist merge (244c1b5) an earlier version of this branch changed the code of one
function of SQLite **with the switch off**: `sqlite3FindInIndex` got five stray `ud2` instructions
at branch targets and one store through the wrong base register; every other function and the
other four programs were unchanged. No `IR_VEX` op exists in such a compile. What the bisection
showed:

- the difference needs the optimizer's loop stage (pass bit 20) with its counter analysis (bit 23),
  the frame-slot stage (bit 12), branch threading (bit 8) and loop inversion (bit 5) all on;
- of this branch's changes it needs exactly one: the body of the `case IR_VEX:` in
  `o2_values_chunk`, which at that time propagated copies into the operand's base register and
  called `vec_du`. An empty case there, or a case that turns every such op into `ud2` (a detector:
  it never fired), or the one-line case used now, all give upstream's code byte for byte;
- so code that is never executed changed the result. That points at a latent problem that the
  shape of the compiled kernel exposes (an uninitialised read, a stack that is too small for the
  deepest call chain, or lanes of a wave running ahead of each other), not at vector code. It is
  not understood.

What this branch does about it: the case is one flag test (`VX_STORE`, set when the op is created)
and nothing else, and the five programs' `.text` is compared with upstream's in "Measurements".
What it does not do: find the latent problem. Any later change to `o2_values_chunk` can trip it
again; the reproduction is one command (`gpucc -c sqlite3.c`, compare `.text` with the previous
compiler's) and belongs in the gate.

## Next steps

1. **Accumulators in memory and outer loops.** `x[i] += A[i][j] * y[j]` (mvt, atax, gesummv,
   trisolv, the matrix products of 2mm/3mm in their k-inner form) is a reduction into an invariant
   element: the rewriter has both pieces (invariant elements, reductions) but not the combination,
   and for floating point it needs the reassociation switch. Vectorising the middle loop of a
   matrix product (four rows of C per pass, the j loop as the vector) would remove the per-row
   guard and pointer set-up, which is what separates matmul (181M instructions) from gcc (62M).
2. **AVX-512 masks for remainders** (`avx512` in the target table): one masked pass instead of the
   scalar loop for the last elements, and masked loads would allow elements read only under a
   condition. Needs EVEX encodings (a second table next to the VEX one) and k-register operands in
   `IR_VEX`. 256-bit vectors with masks; not 512-bit data paths on this CPU.
3. **Alignment.** Nothing is aligned: loops use `vmovups`/`vmovdqu` and the loop head is wherever it
   falls. A peel loop to align the stored pointer, and loop-head alignment from the target table.
4. **Unrolling** is fixed at 4 (reductions) or 2 (with stores). It should follow the body size and
   the number of dependency chains; a single `vmaxps` chain wants 8.
5. **More forms**, roughly by how often they were the reason in `-fvectorize-report` on the suites:
   counter as a value (`a[i] = i`), `unsigned`/`long` to floating point and back, bounds with
   member access (`p->n`), struct-of-arrays access with a constant stride (nbody's `b[j].x`), 8- and
   16-bit lanes for byte loops (32 elements per vector instead of 8), `min`/`max` written with
   `?:`, enum constants as bounds, and global scalars in storing loops (the guard can test their
   address against the stored range).
6. **The guard's cost for short loops**: the pointer and index temporaries enlarge the frame of the
   whole function. Outlining the vector part into its own function would keep the original
   function's frame as it was.
7. **16-byte store-to-load forwarding** in the optimizer, after which the wide copies are worth
   turning on.
8. Find the latent problem behind "A fragile spot".

## Tests

`tests/hip/vector/run.sh` (in `tests/hip/regress.sh` as one check):

| test | what |
|---|---|
| `enc_check.cpp`, `enc_check.py` | every table row x register combinations x memory forms (64,369 encodings) decoded by objdump: mnemonic and length (needs `HOSTCXX`) |
| `builtin.c` | the builtin used directly, self-checking |
| `forms.c` through the host back ends | the same file with a top-level `asm` and with an `asm` statement, so that the vector code goes through the host assembly emitter and the host encoder |
| `forms.c` | 99 loops: every form x element type; trip counts 0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 1000; three alignments; destination ahead of, behind and exactly on a source; invariant elements inside and at the end of the destination; counters of four types, non-zero starts, `<=`, the counter's value after the loop; unsigned wrap and values at the `int` limits. Hash of all results and of the bytes around every destination: equal to gcc's, with the vectoriser off, on, and with 1, 2, 4 vectors per pass |
| `nearmiss.c` | 60 loops that must not be vectorised (the report is checked) and 3 that are but whose guard must refuse at run time (a dependence at distance 20, overlapping arguments, short trip counts, an unsigned counter near 2^32); output equal to gcc's |
| `fpred.c` | floating-point reductions: untouched without the switch, within tolerance with it |
| `copy.c` | `GPUCC_VECTOR_COPY=1`: constant-size `memcpy`/`memmove` of 16..64 bytes, overlapping `memmove`, sizes that must be left alone; nothing without the variable |
| `tests/hip/loops.c` | the twelve kernels with `-fvectorize`: checksums equal to gcc's |
| switches | no vector code with `-mno-sse`, `-mcmodel=kernel`, `GPUCC_VECTOR_ISA=sse2`, `-fno-vectorize` |

Gate (`tests/hip/regress.sh`): ALL PASSED on this branch with the switch off and with
`GPUCC_VECTORIZE=1` in the environment (55 checks each), and on this branch merged with upstream
244c1b5, again both ways (61 checks each, with upstream's zstd round trip and instruction-count
guard).

`rewrite_filter.cpp` is the rewrite as a stand-alone filter (preprocessed C in, rewritten C out,
report on stderr), for looking at what it does to a file.
