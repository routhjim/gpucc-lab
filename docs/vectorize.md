# Loop vectoriser: `-fvectorize`

gpucc's first loop vectoriser. Simple counted loops over arrays get an AVX2 loop (32 bytes per
vector: 8 x `int`/`float`, 4 x `long`/`double`, 32 x byte) in front of the original loop, behind a
test made at run time. The original loop is kept as it was: it finishes the last few elements,
and it runs alone whenever the test says the vector loop is not safe or not worth it.

Off by default. Nothing in the pipeline changes without the switch (section "Off means off").

    gpucc -fvectorize prog.c                    # or GPUCC_VECTORIZE=1
    gpucc -fvectorize-report prog.c             # also lists every loop: vectorised, or why not
    gpucc -fvectorize -fvectorize-fp-reassoc    # also sums over float/double, and FMA (or -ffast-math,
                                                # GPUCC_VECTOR_FP_REASSOC=1): results then differ in rounding
    GPUCC_VECTOR_UNROLL=1|2|4                   # vectors per pass (default: 4 for pure reductions, 2 with stores)

The vectoriser is never applied with `-mno-sse`, with `-mcmodel=kernel` (or `-fno-pie`, which selects
the same code model in gpucc), or when `GPUCC_VECTOR_ISA` is set to anything but `avx2`.

Default on or off for hosted builds is one line: `VECTORIZE_DEFAULT` in `src/main.cu`.

Numbers below: Ryzen 9 8945HX (Zen 4), gcc 16.2.1, 2026-12-30, other jobs running on the machine.
Run times are the minimum of 5 pinned runs and still move by several percent between sessions;
executed-instruction counts (user mode, `perf_event_open`) do not.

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
  folds the address arithmetic in front of a vector instruction into its operand: `lea rax,[r11+r8*4+32]; vmulps ymm0,ymm8,[rax]` becomes
  `vmulps ymm0,ymm8,[r11+r8*4+32]`.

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

    { int i = 0;
      if (<y[i], x[i], a are float; i, n are int>  &&  (long)n - (long)i >= 16) {
          long C = (long)n - (long)i;  float* P0 = &y[i];  const float* P1 = &x[i];
          if ((char*)P0 == (char*)P1 || (char*)P0 + C*4 <= (char*)P1 || (char*)P1 + C*4 <= (char*)P0) {
              long J = 0, M = C - 16;
              <ymm8 = broadcast(a)>
              while (J <= M) { <ymm0 = ymm8 * [P1+J]; ymm0 += [P0+J]; [P0+J] = ymm0; same at J+8>  J += 16; }
              M += 8; while (J <= M) { <one vector> J += 8; }
              i += J;  <vzeroupper>
          } }
      for (; i < n; i++) y[i] = a * x[i] + y[i]; }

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
  model, one new function there, a 50-line builtin in `gpu_func_codegen.cuh`, everything else in new
  files.

Costs of the route: the text of every translation unit goes to the host and back when the switch is
on (section "Compile time"); recognition is limited to what is visible in the loop's text plus the
declarations; and the vector loop's control code is only as good as gpucc's scalar code.

### Target description

The switches stand in for fields of the target table (`src/target_desc.hpp` on branch
`target-desc`, not merged here). When that table arrives:

| now | target table |
|---|---|
| `GPUCC_VECTOR_ISA=avx2` (anything else: off) | `avx2` (0: off; an SSE2 body is not implemented) |
| FMA under `-fvectorize-fp-reassoc` (`Options::fma`) | `fma` |
| 32-byte vectors | `vector_bits` (256 on znver4, which runs 512-bit operations as two halves) |
| YMM0..15 | `vec_regs` |
| (none yet) | `avx512`: masked remainders, see "Next steps" |
| guard threshold: 2 vectors; unroll 2 or 4 | candidates for new fields |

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

## Constant-size copies

With the switch on, `memcpy`, `memmove`, `__builtin_memcpy` and `__builtin_memmove` calls whose
size argument is the literal 16, 32, 48 or 64 (after preprocessing, so `sizeof` does not count but
macros that expand to a number do) become 16-byte moves through XMM0..3, all loads before all
stores, which is also right for overlapping `memmove` ranges. `GPUCC_VECTOR_COPY=0` leaves them
alone. Only 128-bit moves are used, so no `vzeroupper` is needed around them.

The motivating case is zstd's `ZSTD_copy16`, which without SSE intrinsics is two 16-byte
`memcpy` calls through a stack buffer; gpucc expands each into two 8-byte load/store pairs (8
instructions), and with the switch into `vmovdqu` load/store pairs (4). The buffer itself stays:
removing it needs store-to-load forwarding of 16-byte values in the optimizer. Effect on zstd: see
"Measurements".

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
   - R is on the same pointer at another constant offset (`a[i] = a[i - 1] + b[i]`): vector only
     if the loop is shorter than the distance, in practice never: such loops always run scalar;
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
`.text` of the objects of the five benchmark programs, base compiler (77edb3f) against this branch
with the switch off: see "Measurements".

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

## Tests

`tests/hip/vector/run.sh` (in `tests/hip/regress.sh` as one check):

| test | what |
|---|---|
| `enc_check.cpp`, `enc_check.py` | every table row x register combinations x memory forms (64,369 encodings) decoded by objdump: mnemonic and length (needs `HOSTCXX`) |
| `builtin.c` | the builtin used directly, self-checking |
| `forms.c` through the host back ends | the same file with a top-level `asm` and with an `asm` statement, so that the vector code goes through the host assembly emitter and the host encoder |
| `forms.c` | 99 loops: every form x element type; trip counts 0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 1000; three alignments; destination ahead of, behind and exactly on a source; invariant elements inside and at the end of the destination; counters of four types, non-zero starts, `<=`, the counter's value after the loop; unsigned wrap and values at the `int` limits. Hash of all results and of the bytes around every destination: equal to gcc's, with the vectoriser off, on, and with 1, 2, 4 vectors per pass |
| `nearmiss.c` | 57 loops that must not be vectorised (the report is checked) and 5 that are but whose guard must refuse at run time; output equal to gcc's |
| `fpred.c` | floating-point reductions: untouched without the switch, within tolerance with it |
| `copy.c` | constant-size `memcpy`/`memmove` of 16..64 bytes, overlapping `memmove`, sizes that must be left alone |
| `tests/hip/loops.c` | the twelve kernels with `-fvectorize`: checksums equal to gcc's |
| switches | no vector code with `-mno-sse`, `-mcmodel=kernel`, `GPUCC_VECTOR_ISA=sse2`, `-fno-vectorize` |

`rewrite_filter.cpp` is the rewrite as a stand-alone filter (preprocessed C in, rewritten C out,
report on stderr), for looking at what it does to a file.
