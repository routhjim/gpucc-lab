# Loop vectoriser (on by default; `-fno-vectorize` turns it off)

gpucc's first loop vectoriser. Simple counted loops over arrays get an AVX2 loop (32 bytes per
vector: 8 x `int`/`float`, 4 x `long`/`double`, 32 x byte) in front of the original loop, behind a
test made at run time. The original loop is kept: it finishes the last few elements, and it
runs alone whenever the test says the vector loop is not safe or not worth it.

On by default for ordinary programs since 2026-12-31, off in kernel mode. `-fno-vectorize` gives the
plain pipeline (section "Off means off"). It works by itself: nothing has to be marked in the source.

    gpucc -fno-vectorize prog.c                 # or GPUCC_VECTORIZE=0: off
    gpucc -fvectorize-report prog.c             # also lists every loop: vectorised, or why not
    gpucc -fvectorize -fvectorize-fp-reassoc    # also sums over float/double, and FMA (or -ffast-math,
                                                # GPUCC_VECTOR_FP_REASSOC=1): results then differ in rounding
    GPUCC_VECTOR_UNROLL=1|2|4                   # vectors per pass (default: 4 for pure reductions, 2 with stores)
    GPUCC_VECTOR_COPY=1                         # also 16-byte moves for memcpy(d, s, 16|32|48|64); no gain measured
    GPUCC_VECTOR_WALK=0                         # section "Stepped pointers" off
    GPUCC_VECTOR_LAP=0                          # section "The remainder" off
    GPUCC_VECTOR_COUNTER=0                      # section "The counter as a value" off
    GPUCC_VECTOR_MEMBERS=0                      # section "Structure members" off
    GPUCC_VECTOR_INDEX=0, GPUCC_VECTOR_DOWN=0   # sections "Index temporaries", "Counting down" off
    GPUCC_VECTOR_TIGHT=0                        # section "Constant trip counts, countdowns" off
    GPUCC_VECTOR_INTERCHANGE=0                  # no exchange of loop nests (section "Loop nests")

The vectoriser is never applied with `-mno-sse`, with `-mcmodel=kernel`, or when `GPUCC_VECTOR_ISA` is set to anything but `avx2`.

On by default for hosted builds (`VECTORIZE_DEFAULT` in `src/main.cu`); `-fno-vectorize` or `GPUCC_VECTORIZE=0` turn it off.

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
| FMA (`Options::fma`): `fma()` in a loop, contraction where allowed ([target.md](target.md#fused-multiply-add)) | `fma` | read |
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
  else in the loop. Also under a condition: `if (c) s += e;`, `if (c) s++;`, with or without an
  `else` (section "`if` and `else`"). Several accumulators per loop are fine. The accumulator may be wider than the summed
  value (`uint64_t s; s += a[i]` with `uint32_t` elements).
  Over `float`/`double` only with `-fvectorize-fp-reassoc`;
- **minimum / maximum** `if (e > m) m = e;` with any of `< > <= >=` and `m` on either side, the two
  `e` spelled the same; `m` as for a reduction. 32-bit lanes (`vpmaxsd`, `vpminud`, ...); over
  floating point only with `-fvectorize-fp-reassoc` (`vmaxps` treats NaN differently from the
  source's comparison);
- **temporary** `int v = e;` declared in the body (a type of 4 or 8 bytes), later `v = e;`,
  `v op= e;`. Also a local declared outside the loop that every iteration assigns before it reads
  it (`t = a[k] - mean; v += t * t;`): the vector loop then leaves at least the last iteration to
  the scalar loop, so the variable ends with the value the source gives it;
- **accumulation into an element with invariant subscripts, or into a variable in memory**
  (`x[i] += A[i][j] * y[j]` in a loop over `j`; `x[i] = x[i] + e`, `x[i] = e + x[i]`, `-=`, `|=`,
  `&=`, `^=`; `g += e` with `g` a global, a `static`, or a local whose address is taken): see
  "Promoted elements".

Array elements are `X[i + c]`, `X[c + i]`, `X[inv + i - c]`, `X[inv][i]`, in general: every
subscript but the last invariant, the last one `i` plus or minus invariant terms (`in[(y - 1) * w +
x]` in a loop over `x`). `X` is a pointer variable with one subscript, or an array with as many
subscripts as declared dimensions (`double A[N][M]`, also as a parameter). An element whose
subscripts are all invariant (`A[i][k]` in a loop over `j`) is read once before the loop.

Expressions `e`: array elements, scalar variables, constants, temporaries, casts to arithmetic types
of 4 or 8 bytes, unary `- + ~`, `+ - *`, `/` on floating point, `& | ^`, `<< >>` by an invariant
count, comparisons and `&& ||` as conditions, `c ? a : b`, and calls of `abs`, `labs`, `llabs`,
`fabs`, `fabsf`, `sqrt`, `sqrtf` when the name is the C library's (declared, not defined in the
file, not hidden by a local): `vpabsd`, a compare/xor/subtract for 64 bits, a sign-bit mask,
`vsqrtps/pd`. `abs(INT_MIN)` stays `INT_MIN`, as in gpucc's inline scalar `abs`. `sqrt` of a
negative value sets `errno` in the library; the vector loop collects "some lane was negative" and
calls the scalar function once after the loop if so (`errno` is the only observable effect, and its
value is the same). Because that moves the write of `errno`, a loop with `sqrt` is not rewritten
when it touches `int` or character elements through a pointer (such an lvalue could be `errno`
itself). `sqrt` under a condition is not recognised.

**Largest and smallest value**, in any spelling (`if (a[i] > m) m = a[i];`, `m = m >= e ? m : e;`): 32-bit integers, `long`, `float` and `double`, and accumulators
of 8 or 16 bits if the elements are of that type. Floating point needs no switch, every bit is as the source leaves it: `vmaxpd` is the comparison of the source, false for a
NaN. Two cases cannot be told from the lanes: a result of zero has the sign of the zero met first, and in `m = m > e ? m : e` a NaN takes the place of `m`, so that the order counts. Then
nothing is taken over and the scalar loop runs from the start. 0.45 -> 0.06 ns an element; gcc -O3 leaves these loops scalar. Not in loops that store, and not for `unsigned long`. Test: `tests/hip/minmax.c`.

**Averages of bytes** `d[i] = (a[i] + b[i] + 1) >> 1` over `unsigned char`, also nested (`(((a+b+1)>>1) + ((c+d+1)>>1) + 1) >> 1`), use
`vpavgb`, 8 elements at a time from a count of 8 on: blocks in video code are 8 or 16 wide (x264 1.40 -> 1.31 times gcc's cycles). Test: `tests/hip/byteavg.c`.

**Results of 8 or 16 bits** that come from `+ - * & | ^` alone (no product for bytes) are computed in lanes of that size, since their low
bits depend on the operands' low bits only: `short d = unsigned char a - unsigned char b` is one widening load each, `vpsubw` and a store.
Shifts, divisions, comparisons and casts to a smaller type inside keep the 32-bit lanes. Both this and the averages take 16 elements per
pass, then 8, from a count of 8 on.

**Interleaved bytes** `a[2 * i + c]` and `a[2 * i + c + 1]` over `unsigned char`, both read in the loop and widened to 32 bits: one load of 2 x 8 bytes
covers the pair, `vpand` gives the even elements and a shift the odd ones. Nothing is read that the loop does not read, so the end of a page is safe;
a byte without its partner is refused for that reason. All reads through one pointer share one overlap test. The vector loop runs from a count of 8 on.
x264's `mc_chroma`, 8x8: 177 -> 53 ns (gcc 61 to 73 in its better runs); x264 1.27 -> 1.11 times gcc's cycles, instructions -3.9%. Test: `tests/hip/pairs.c`.

**Blocks of rows** `for (y..) { for (x..) d[x] = ..; d += ds; a += as; }`: whether the ranges of all rows together touch is tested once, in
front of the outer loop. Each row looks at that answer and makes its own overlap test only when it was no. The gain is small: on x264 the
two changes together are within the noise (1.31 before and after). Tests: `tests/hip/rows.c`, and `samestart.c` for a
store wider than what is read from the same address, which must stay scalar.

**Sums of absolute differences** `s += abs(a[i] - b[i])` over `unsigned char` elements use
`vpsadbw`, 32 elements per vector (x264's SAD).

**Scalars in memory.** A global, a `static`, or a local whose address is taken, read by a loop that
stores (`d[i] = a[i] * g_scale`, a bound `g_n`, a global pointer `g_p[i]`), is accepted: the vector
loop reads it once, and the guard tests at run time that its bytes lie outside every stored range.
`static const` scalars are the common case.

**More invariants than registers.** Broadcast invariants beyond YMM8..15 are kept in 32-byte slots
on the stack and loaded where they are used, instead of rejecting the loop.

**Constant trip counts.** When start and bound are literals (`for (x = 0; x < 16; x++)`) the trip
test disappears from the guard; a loop of up to 3 iterations is left to the code generator, which writes it out
(`GPUCC_FE_OFF=4` turns that off); a loop shorter than one 32-byte vector uses 16-byte vectors (4
`int`, 2 `double`; SAD loops down to 4 bytes), and up to 8 vectors are written as straight-line
code without an index. Not halved: narrowing stores, floating-point division next to wider lanes,
bytes or 32-bit accumulators in two-lane loops.

**Old-style function definitions** (`f(a, n) float *a; int n; { ... }`) are scanned like any other.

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
`return`, `goto`, loops in the body; an element stored on some paths only; a counter used as a
value (`a[i] = i`); indirect subscripts (`a[b[i]]`, histograms); a store to elements that are not
consecutive (loads are fine, see "Linear subscripts"); struct members and pointer dereferences (`p[i].x`,
`*p++`); any accumulator update that is not one of the forms above (`h = (h ^ x) * k`,
the position of a maximum, 64-bit minimum/maximum), accumulators
reached through `*p` or `p->m`, minimum/maximum or conditional updates of an accumulator in
memory; integer division and remainder, `!`,
comparison results used as numbers; 64-bit multiplies other than 32 x 32, arithmetic right shift
of 64-bit values, shifts by a varying count; `unsigned` to floating point, floating point to
integer; unsigned 64-bit comparisons; an element read on some paths only (`a[i] > 0 ? b[i] :
0`: `b[i]` might not be readable in every iteration); `volatile` or `_Atomic` anything; rows
reached through a pointer to pointers (`float **w; w[k][j]`); any function with an `asm`
statement.

## `if` and `else`

    if (x[i] > 0) x[i] = (f[i] + (uint32_t)x[i]) * m[i] >> 16;          /* x264's quantiser */
    else          x[i] = -(int32_t)((f[i] + (uint32_t)-x[i]) * m[i] >> 16);
    nz |= x[i];

Both sides are computed in every lane and the condition, a mask, selects (`if_else()` in the
rewriter). A side changes only the lanes that take it, so the statements of the two sides may be
interleaved as long as each side keeps its own order:

- assignments to the same element or variable on both sides become one, `X = c ? a : b`, each side
  converted to X's type by itself;
- an assignment without a partner keeps the old value in the other lanes, `X = c ? a : X`;
- an accumulator gets the condition: the other lanes add nothing. `if (c) s += a; else s -= b;` adds
  `c ? a : -b`;
- the condition is computed once, in front, because a side may change what it reads.

Several statements per side, `else if`, nested `if`, blocks, variables declared inside a side, and
variables assigned on both sides (`int v; if (c) v = a; else v = b;`) are accepted.

What makes it safe:

- **Reads.** An element is read in every lane only if every path through the body reads or writes
  that element (`must`: both sides of an `if` or `?:`, or anywhere outside a condition). The same rule
  serves `?:`, `&&` and `||`, and elements with invariant subscripts.
- **Stores.** An element is stored in every lane only if every path stores it (`must_store`).
  `if (c) d[i] = 1;` alone stays scalar, also when `d[i]` is read in every iteration: the page may be
  read-only, or another thread may write the elements this loop does not. `d[i] = a[i]; if (c) d[i] = 1;`
  is fine.
- **Variables.** One declared outside the loop must be assigned on every path before it is read;
  otherwise its value comes from an earlier iteration.
- Integer division, calls (`sqrt` too, because of `errno`), jumps, and anything `volatile` refuse the
  loop as before.

Still refused: a condition whose operands have another width than the values it selects (`int`
compared, `double` stored), a condition that is not a comparison (`if (x[i])`, `!`), a conditional update of an
accumulator in memory (both sides updating it is fine), a minimum or maximum inside an `if`, `&=` under a condition.

Tests: `ifelse.c`, `fuzz_ifelse.py` (random bodies). The latter also found an older defect: a constant
broadcast in front of the loop could get a register above YMM7 that the body had already used as a temporary,
and was overwritten from the second pass on. Such registers are now excluded (`temp_regs`).

x264 (`speclike.py --only x264`, 2026-12-31; minimum of 6 runs on a machine that was not idle): the four
quantisers of `common/quant.c` are vector loops. Branch misses 68 M -> 19.7 M (gcc -O3 14.5 M), cycles
17.6 G -> 16.1 G (gcc 8.8 G), time 4.0 s -> 3.6 s (gcc 2.0 s).

## Promoted elements

    for (j = 0; j < n; j++) x[i] = x[i] + A[i][j] * y[j];          /* mvt, atax, gesummv, trisolv, ... */

`x[i]` is the same element in every iteration. The rewriter keeps it in a new local for the whole
loop and stores it once afterwards:

    { j = 0; int T = 0;
      if (<names are registers> && <types> && (long)n - (long)j >= 1) {
          long C = ...; <pointers to A[i][j], y[j]>
          if (<&x[i] lies outside [&A[i][j], +C) and [&y[j], +C), and outside every other promoted
               element and every scalar in memory the loop reads>) {
              T = 1; double X = x[i];
              <vector loop adding into X, if there can be one>
              for (; j < n; j++) X = X + A[i][j] * y[j];
              x[i] = X; } }
      if (!T) { j = 0; for (; j < n; j++) x[i] = x[i] + A[i][j] * y[j]; } }

- Same computation, same order: `X` receives exactly the values `x[i]` would have, because nothing
  else the loop reads or writes is that memory (the run-time test) and the loop runs at least once
  (so the read before and the write after it are of an element the source reads and writes).
- When the accumulation can be split across lanes (integers; floating point only with
  `-fvectorize-fp-reassoc`) there is a vector loop in front, exactly as for a local accumulator.
  Otherwise the loop stays scalar and still gains: the load and store per iteration are gone
  (`scalar loop (...), 1 element(s) kept in a register` in the report).
- An element that is assigned in a way that is not an accumulation (`x[k] = (x[k] ^ a[j]) * 3`) is
  promoted too, scalar only.
- Not promoted: a conditional assignment (the store must not be made unconditional), an element
  that is also read as a plain value elsewhere in the same loop in another spelling (the run-time
  test then refuses, since the two overlap).

## Linear subscripts, carried elements, conditional maximum (2026-12-31)

- **Linear subscripts.** A load whose subscript is linear in the counter in any way (`A[k][j]` over `k`,
  `a[i * w + j]` over `i`, `y[k - i - 1]`) may stand in a vector loop. The distance between two steps is
  measured at run time and the lanes are filled one element at a time. Only signed subscripts (unsigned
  arithmetic may wrap), elements of 4 or 8 bytes, and at least two operations per such reference;
  otherwise the loop stays scalar. Stores must be consecutive. The overlap test uses the lowest and
  the highest byte, whichever way the reference runs.
- **Carried elements.** In `p[i][j] = f(p[i][j - 1], ..)` each step reads what the one before stored.
  The scalar loop keeps the value in a variable: read once in front of the loop, updated at the end of
  the body. The store stays. Needs one store to that spelling, a read in every step (not only under a
  condition) and, at run time, no other store that touches the elements read. The value kept has the
  element's type, so a `short` is cut as in memory. Report: `N stored element(s) carried to the next step`.
- **Counting down.** `for (j = n - 2; j >= 1; j--)` with a signed counter: carried and promoted
  elements in a scalar loop, and the inner loop of an exchanged nest. No vector loop.
- **Conditional maximum.** `x = x >= e ? x : e`, any of `< > <= >=` and either way round, with `x` a
  local or an invariant element (nussinov), is a maximum or minimum reduction. 32-bit integers;
  floating point only with `-fvectorize-fp-reassoc`.

Tests: `columns.c`, `carry.c`.

## Loop nests: exchanging two loops

    for (j = 0; j < nj; j++) {                    for (j ...) { tmp[i][j] = 0.0; }
        tmp[i][j] = 0.0;                          for (k ...)
        for (k = 0; k < nk; ++k)             =>       for (j ...) { tmp[i][j] += alpha * A[i][k] * B[k][j]; }
            tmp[i][j] += alpha * A[i][k] * B[k][j];
    }

The inner loop of the left form walks down a column of `B` and cannot be a vector loop. The
exchanged nest's inner loops run along rows and are then vectorised like any other loop (the text
is scanned a second time). The nest is rewritten when, at compile time,

- it is `for (j) { P  for (k) { S }  Q }` with both headers of the counted form, `P`, `S`, `Q`
  sequences of assignments to array elements (`X[..] = e;`, `X[..] op= e;`) and nothing else: no
  scalar is assigned, no call other than `abs`/`fabs` is made, no `if`;
- every subscript is invariant or one counter plus invariant terms;
- every **assigned** element has `j` in at least one subscript and `k` in none (so for one
  reference, different `j` are different elements, and the element does not change with `k`);
- `P` and `Q` do not mention `k`;
- starts and bounds are expressions of literals and of locals whose address is never taken
  (checked again by `VI_ISREG`), and mention neither counter: the nest is rectangular; the same
  holds for every scalar and pointer variable the statements read;
- some reference in `S` has `k` in a subscript that is not the last (there is a column to get rid
  of) and none has `j` in one (the new inner loop would walk a column);

and when, at run time,

- both loops run at least once;
- for every assigned reference `W` and every other reference `R` of the nest that is not spelled
  exactly like `W`: the bytes from `W`'s element at the first `j` to its element at the last `j`,
  and the bytes from `R`'s element at the first `j` and `k` to its element at the last `j` and `k`,
  do not overlap (addresses grow with both counters, so these are the lowest and highest bytes
  touched).

The mirrored case is exchanged too, for a nest without `P` and `Q`: every assigned element selected
by the **inner** counter alone (`for (k) for (j <= i) C[i][j] += alpha * A[i][k] * A[j][k]`, syrk
and syr2k). The new inner loop is then an accumulation into one element along two rows (see
"Promoted elements": a vector loop with `-fvectorize-fp-reassoc`, a scalar loop with the element
in a register otherwise). A nest that assigns elements of one array in two spellings is exchanged
when their ranges are apart at run time (correlation: `corr[i][j]` and `corr[j][i]` for `j > i`)
and left alone when they name the same element in the first pass (covariance: the same with
`j >= i`, where both name `cov[i][i]`; see "first pass on its own" below when the start is a single
name or literal, otherwise the test at run time refuses).

Why that is enough: call "instance j" the statements `P(j), S(j, k0), S(j, k0 + 1), ..., Q(j)`.
With the conditions above the only memory any instance writes is what its own `W`s select, no other
instance reads or writes it, and no scalar is assigned. Instances are therefore independent, and
any interleaving that keeps each instance's own order computes the same values with the same
operations in the same order: bit-identical, floating point included. The exchanged nest keeps
that order (`P(j)` first, `S(j, k)` by ascending `k`, `Q(j)` last). When a test fails the nest runs
as written. Both counters end with the values the original leaves (both loops ran).

Not exchanged (each has a look-alike in `nearmiss.c`): a stored element selected by both counters in
one subscript, or by neither (`x[0] += A[k][j]`: that is a reduction whose order would
change); triangular nests (`k < j`); a scalar that is read before the instance sets it; nests reading or
writing the same array in two spellings whose ranges overlap, such as `lu` and `cholesky`
(the run-time test refuses, the bounding ranges are too coarse to do better); nests with
three levels to permute.

`tests/hip/vector/nearmiss.c` has one function per case.

### Added 2026-12-31: first pass on its own, several inner loops, stores selected by both counters

- **First pass on its own** (covariance). When two assigned spellings name the same element in the
  first pass (`cov[i][j]` and `cov[j][i]` from `j = i`), that pass is written out as it stands and the
  exchanged nest starts one later, where the ranges are apart.
- **Several inner loops** (gramschmidt): `for (j) { P; for (i) S1; for (i) S2 }`, all inner loops with
  the same header. The exchanged nest keeps the order `P`, all of `S1`, all of `S2` for each `j`, so
  the argument above holds unchanged.
- **Stores selected by both counters** (`A[i][j] -= ...`), each counter in a subscript of its own:
  different `j` are still different elements. Flattened `a[i * w + j]` is not accepted.

- **Private scalars as rows** (symm, deriche): `s = 0; for (k) s += a[k] * b[k][j]; c[j] = s;`. A scalar
  that every instance sets before reading it belongs to that instance alone. After the exchange it is
  a row with one element per instance. The outer loop runs in strips of 256, so the row is a small array
  on the stack; the last instance's value is written back. Refused when the scalar is `volatile`, has
  its address taken, or appears in a subscript or a bound.
- **Flat matrices**: subscripts may mix the counters linearly (`b[k * w + j]`). A factor may be negative,
  so the ranges of the overlap test then cover all four corners of the nest. An assigned element must
  still have the outer counter as a plain term.
- **An exchange is taken back** when its new inner loop did not become a vector loop (syrk and syr2k
  without `-fvectorize-fp-reassoc`): the scalar sum waits for its own last addition each step.
  syrk 1.58 s exchanged, 0.39 s as written.

## Loop order at run time (`GPUCC_VECTOR_ORDER`, on; `src/gpu_loop_order.hpp`)

    for (x = 0; x < s->w; x++) for (y = 0; y < s->h; y++) d->p[y * d->w + x] = 255 - s->p[y * s->w + x];

The nests of the section above with the matrix as programs usually hold it. The switch is a sum of bits: 1 flat matrices whose width is known only at run time, 2 rows through pointers
(`a[i][j]` with `double **a`), 4 members of structures (bounds, widths, pointers, arrays), 8 integer sums over the whole nest (`s += a[i * w + j]`; `+ -`, `|`, `&`, `^`),
16 nests without a vector loop, when large, 32 `T (*const m)[n]` and `T (*restrict m)[n]` as matrices. gcc -O3 does none of the first three.

- **Legal when** every stored row (the bytes of one inner count) and every other row of the nest are apart, or start at the same byte with elements of one size: then equal bytes mean the
  same outer count, and each outer count keeps its own order. So `a[i*w+j] += a[(i-1)*w+j]` (down a column) and the update of an LU decomposition are exchanged, `a[i*w+j] += a[(i-1)*w+j-1]` is not.
- **Tested in front**, before anything is stored: a width of at least the extent (a negative one too); bounding ranges apart, else equal strides and the distance of the starts modulo the stride; for rows
  through pointers a walk along both lists, upwards or downwards in memory (`malloc` gives large blocks downwards), equal neighbours allowed. A list in no order is refused (the walk costs one step a row, not one a pair).
  The row pointers, bounds, factors and members must be out of reach of every stored row. `unsigned` subscripts: the four corners must fit 32 bits; 64 bits wrap as addresses do.
- **Then** the nest runs over plain pointers `P[t]`, one per reference and row; what holds still is read once in front. The scanner makes the vector loop of it. With scalars that belong to one outer count
  (`s = 0; for (i) s += ..; c[j] = s`) in strips of 1024.
- **Refused**: floating-point sums over the whole nest (their order would change), stores selected by the inner counter alone, a reference that the exchange would turn into a column (transposing), `if`, calls, exits.
- At least 32 outer and 4 inner counts. Without a vector loop only from 1 MB on, where the original misses the second-level cache.

Nanoseconds per element, off / on:

| inner x outer | flat `double`, `+= b * s` | rows `double` | picture, bytes | sum of `int` | down a column, `int` |
|---|---|---|---|---|---|
| 4 x 32 | 0.48 / 0.14 | 0.46 / 0.21 | 0.80 / 0.12 | 0.46 / 0.09 | 0.90 / 0.90 |
| 32 x 32 | 0.44 / 0.12 | 0.45 / 0.23 | 0.75 / 0.08 | 0.46 / 0.07 | 0.56 / 0.09 |
| 200 x 200 | 0.60 / 0.15 | 0.64 / 0.16 | 0.91 / 0.03 | 0.45 / 0.04 | 0.45 / 0.07 |
| 1500 x 1500 | 2.11 / 0.21 | 3.34 / 0.46 | 1.31 / 0.03 | 0.83 / 0.03 | 0.92 / 0.05 |

- Over the 174 programs (on against off): 17 change, mean -2.8% cycles, -1.6% instructions, all outputs equal. 16 of them are TSVC (LoopRestructuring -77%), through the pointers to rows; no other program has such a nest except lud.
- **The same array in two spellings** (`a[i][j] += a[i - 1][j]`, subscripts of their own): `exchange()` leaves it to this rule first, because its bounding ranges always meet.

Tests: `tests/hip/vector/fuzz_order.py <seed>` (random nests) and `tests/hip/vector/order.c` (flat, sums, rows, members, each with look-alikes: dependences, overlap, a width below the extent, rows that repeat, run into each other or are the list itself, stores that change the bounds).

## Splitting a loop at one step

    for (j = 0; j < n; j++) path[i][j] = f(path[i][j], path[i][k], path[k][j]);     /* floyd-warshall */

`path[i][k]` is one fixed element of the row being stored to, so the overlap test would refuse the
vector loop every time. Only the step `j == k` can change it. The loop is written as `j < k`, the one
step `j == k`, and `j > k`, each with the original body: the same steps in the same order, which is
right whatever the body reads. Behind a test that `start <= k < n`; otherwise the element lies outside
the stored range and the loop stays whole. Needs: start, bound and `k` signed locals of the counter's
type whose address is never taken (checked again by `VI_ISREG`), a body that stores only to array
elements, with no jump, label, call or nested loop. An invariant element read inside `?:` is accepted
when the same element is also read unconditionally.

Kernel seconds (minimum of 3): covariance 2.33 -> 0.126 (gcc -O3 0.87), gramschmidt 2.32 -> 0.174
(1.21), floyd-warshall MEDIUM 0.110 -> 0.0088 (0.050). Tests: `tests/hip/vector/tricks.c`.

## Constant trip counts, countdowns (`GPUCC_VECTOR_TIGHT`, on)

Found by comparing function by function with gcc -O3 ([llm-rewrite-3.md](llm-rewrite-3.md)). `GPUCC_VECTOR_TIGHT=0`
turns all of them off.

**No rest loop.** When a constant trip count is a multiple of the vector, nothing is left behind the vectors: the second
copy of the loop, its test and the `T` variable are not written. (An exact floating-point maximum or minimum keeps it: that
loop does the work again when a NaN or a zero was met.) A sum of absolute differences over one vector no longer
starts from a register of zeros, and for 8 bytes or fewer the empty upper sum is not added.

**Registers kept over the enclosing loop.** The loop around such a loop often does nothing but step integers and pointers:

    for (y = 0; y < 16; y++) { for (x = 0; x < 16; x++) sum += abs(p[x] - q[x]);  p += sp; q += sq; }
    for (k = 0; k < 16; k++) for (j = 0; j < 16; j++) sum[j] += a[16 * i + k] * b[16 * k + j];

Accumulators then stay in vector registers for all passes and the lanes are added once, behind the outer loop. Elements that
every pass loads and stores again (`sum[0 .. 15]`) are loaded once in front and stored once behind; before, each pass
waited for the store of the one before. Conditions: the outer body holds nothing but the inner loop and, behind it, `+ - * & << =` and steps
of local integers and pointers, whose names are neither accumulators nor part of a kept element; no overlap test is
needed; for kept elements the outer loop runs at least once (both ends are literals), no other reference goes through the same pointer, and
they need at most 6 registers. The additions per element happen in the source's order, so floating point is bit-identical.

**Broadcast from memory.** An array element that every lane needs (`a[16 * i + k]` above) is broadcast straight from memory. Loaded with `movss` first,
it kept the upper half of `ymm0`, the result of the pass before, and every pass waited for the last one: 8.5 cycles a pass in
lud's inner loop instead of 3.

**Countdowns.** `do { m = *--p; *p = e(m); } while (--n);` and `do { *--p = e; } while (--n);`, where `e` uses only local numbers, become a
counted loop over `p[-n .. -1]`, which is then scanned like any other. Each step touches its own element only, so the order is free; `m`, `p` and `n` get
the values they had behind the loop.

**Overlap tests** between an array declared in the function (not `static`) and a pointer parameter that the function never
assigns are left out: the caller cannot have passed the address of an array that did not exist yet.

Tests: `tests/hip/vector/tight.c` (with look-alikes), `fuzz_tight.py` (random loops of these kinds).

## Stepped pointers (`GPUCC_VECTOR_WALK`, on)

Older C steps its pointers instead of writing subscripts:

    for (i = k + 1, a = .., m = ..; i < n; i++, a++, m++) *a += t * *m;
    while (n--) *d++ = *s++;            do { *d = *s; d++; s++; } while (--n);            while (d < end) *d++ = 0;

`walk()` turns such a loop into one with subscripts, which the second scan may make a vector loop; if it does not, the loop stays as it
was written. Every pointer must move by one element exactly once in each pass and on every way through it, and be used for nothing but
`*p`, `p[e]`, `*(p + 1)`; what is read behind the step counts from the next element. The number of passes comes from the counter (`i < n`, `n--`, `n-- > 0`,
`--n >= 0`, `n > 0` with `n--`, and the `do` forms) or from `p < end`, `p != end`. Pointers and counter get the values they had behind the loop.

Plain `char` is taken as `signed char` (or `unsigned char`); the guard asks the compiler whether that is so.

sgefa (LLVM's MultiSource): 3.17 -> 0.84 of gcc -O3.

## Reads ahead of the store, `restrict`, rows, short loops (`GPUCC_VECTOR_NEAR`, on)

Found by comparing the slowest of 174 programs with gcc -O3 (2027-01-01). One bit each; `GPUCC_VECTOR_NEAR=0` turns all of them off, without a bit that one.

| bit | what | example |
|---|---|---|
| 1 | a loop may read ahead of its stores, or behind them | `a[i] = a[i + 1]` (an element taken out of an array), `x[i] = y[i + m]` in one buffer |
| 2 | two pointers declared `restrict` need no question about overlap, nor does such a pointer beside an array with a name | |
| 4 | the vector loop is entered from one whole vector on, not two | loops of 8 to 15 `float` |
| 8 | rows through pointers in any loop along the row | `s->m[k][i]` with `float **m`, `m[i][j] += m[i - 1][j]` |
| 16 | a loop of its own for a step of 1 | `for (i = a; i < n; i += s)`, `y[i * s] += x[i]` |
| 32 | tables in functions are built once (`src/gpu_const_array.hpp`) | `int m[] = {7, 0, 1, ..}; return m[i];` |
| 64 | 4, 8, .. statements alike are a loop of constant count | `r[0] = a[0] * s; r[1] = a[1] * s; ..` |

**Order of reads and stores** (`order_need()`). Within one pass the statements run in the order of the source, each for all elements of the pass. Two accesses to the same place from different steps, one of them a store, keep their order
if the one that stands first in the body is ahead: `a[i] = a[i + 1]` reads every element before any pass stores it; in `a[i] = x; s = a[i - 1]` it is stored already. So where the ranges overlap it is enough that the first
access starts at the higher address, or the same one. The question at run time is then `D <= R || R + n <= D` instead of three compares, and at a constant distance there is none. Not for elements of different size, stores under a condition, loops that count down,
lanes of bytes; the last vector does not overlap the one before when ranges may overlap.

**Rows.** The pointer to the row is read in front of the loop, so it must not be among what the loop stores: its place is one more range in the guard.

**Step of 1** (`unit_step()`) and **statements alike** (`reroll()`) are proposals like the exchange of nests: text that is scanned again and taken back when no vector loop comes of it, for statements alike also when that loop would have to ask about overlap.

**Tables.** The initialiser holds at least 9 numbers and nothing else, every use of the name is a whole element that is read, and a subscript is not a constant.

Tests: `tests/hip/vector/near.c`, `unit.c`, `reroll.c`, `tests/hip/vector/localtable.c` (with look-alikes), random programs `fuzz_ahead.py`. Gains: [gaps.md](gaps.md), "The slowest programs". Order of reads and stores only in loops of up to 16 array elements (IRSmk, 27 of them, had 10% more instructions).

## Structure members (`GPUCC_VECTOR_MEMBERS`, on)

`s->n`, `s->in.row[i]`, `g.tab[i]` are read like variables and arrays. The rewriter keeps a table of the structures a file defines; the types
it takes from there are tested by the compiler in the guard, as all others. A member, and every pointer on the way to it, is a variable in memory: no stored range may touch it, a test
at run time. Not taken: bit-fields, `volatile` members, members that a loop assigns itself (`s->n += ..`), members read only under a condition (`s` may be null there), a
structure name defined twice. Divisions of invariants are allowed in subscripts and bounds (`d[i + s->n / 2]`), and functions with parameters declared in
the old way (`int f(a) int *a; {`) are read.

viterbi (MultiSource): 6.28 -> 2.62 of gcc -O3.

**Short loops that stay scalar.** A loop of at most 8 steps over an array in the frame (or in a structure there, `local.A`) is left alone when the function also uses at least
half as many of its elements one by one, with literal subscripts. Written out, such a loop leaves every element in a register of its own; a vector loop keeps the whole array in
memory for all the other uses. The rounds of Mbed TLS's SHA-256 are the case: 0.84 of gcc's instructions, 1.01 with their two loops as vectors.

Tests of both: `tests/hip/vector/walk.c`, `member.c`, `char.c`, `fuzz_walk.py`.

## A sum inside: vectors over the loop around it (`GPUCC_VECTOR_OUTER`, on)

    for (j = 0; j < n; j++) { s = 0;  for (k = 0; k < n; k++) s += a[i][k] * b[k][j];  c[i][j] = s; }

A floating-point sum may not be reordered, so the inner loop cannot be a vector loop. The loop around it can: one lane per `j`, every sum in its own order, the results
bit-identical. Everything an instance `j` assigns (scalars set before they are read, elements selected by `j` alone) is a vector register for the whole instance. Passes of two
vectors, one, and half a vector (4 `float`, 2 `double`); the rest, and everything when a test fails, is the nest as written, which goes on at the `j` reached.
Conditions as for the exchange of loops (independent instances, a rectangular nest, no call or jump, the ranges apart at run time), plus: one element size for all arithmetic
(`short` and `char` are widened to `int`), elements consecutive in `j`, at least 4 passes of `j`. Integers only where the inner loop walks down a column.

- **Rows through pointers** (`float **b`, `int *b[N]`): every row `b[k]` is tested against the stored range before anything is stored, and so are the row pointers themselves.
- **Or exchange the loops?** Measured by hand first. With row pointers on 10 x 10 (Shootout matrix) lanes over `j` win: 2260-2960 against 4370 million cycles. On arrays that fit into
  the first-level cache too (134 against 230). Larger arrays are read faster row by row: PolyBench 2mm took 1.28 times as long with lanes over `j`. So the exchange stays where it is possible, unless
  both trip counts are literals with a product of at most 4096.
- **The sum in a function** (Stanford FloatMM: `f(&c[i][j], a, b, i, j)` with `*result = *result + a[row][k] * b[k][col]`): the body of a small function of the same file
  takes the place of the call when it is one such nest and the types of the arguments fit (tested at compile time); dropped again when no vector loop results.
- **The last columns** (`GPUCC_VECTOR_LAP`, as for single loops): what is left behind the passes is done by one more pass that starts so far back that it ends with the last `j`, in the widest form
  that fits into all passes and is more than half full. It does some `j` twice, which is exact when they store the same again: no range that is read meets a stored one (the tests have said so), and every
  assigned element is set before it is read. With `c[i][j] += ..` or `s = c[i][j]` the remainder stays scalar. Shootout matrix (10 x 10): instructions 15609M -> 13644M (-12.6%), cycles -11.7%.
- **The counters in the terms** (spectral-norm: `Au[i] += 1.0 / ((i + j) * (i + j + 1) / 2 + i + 1) * u[j]`): `int` arithmetic on them (`+ - *`, division by a power of two) in lanes of 32 bits next to the
  floating-point ones, converted as a whole; equal parts of a term are computed once. By hand first, in million instructions and cycles: terms four at a time and added in order 901 / 478, one lane per `i`
  740 / 225, two vectors of them 600 / 204 (gcc 1461 / 481: terms two at a time, each addition waits for the one before). So the lanes. 2718M -> 634M instructions, 1455M -> about 350M cycles.
- **A function that only returns an expression** (`eval_A(i, j)`) is replaced by the expression, when its arguments are free of side effects and the compiler finds the types of arguments and result
  to be those of the parameters and of the function; dropped again when no vector loop results. Not done: names other than parameters in the function, 64-bit and unsigned counters.
- Only eight registers keep a value through the loops, so a term with many different constants stays scalar.

Tests: `tests/hip/vector/outer.c`, look-alikes included; `outerlap.c`: every remainder, known counts, elements that are read first; `outercount.c`: terms from the counters, functions, look-alikes of both.

## Index temporaries (`GPUCC_VECTOR_INDEX`, on)

    for (i = a; i < b; i++) { int k = i + j * w + l * p;  x[k] = y[k + 1] * z[k - w]; }

`k` is another name for a linear function of the counter. In front of the loop `B = (long)k - c * i` is computed once (c: the literal factor of the counter), every `k`
in a subscript becomes `i + B`, and the second scan sees subscripts that are linear in the counter. A `k` declared outside the loop gets its last value behind it.
Conditions: `k` and everything in its expression are signed local integers whose address is never taken, nothing in the expression is assigned in the loop, `k` has no other
assignment and is not used before this one, no cut (`int k` from a `long`), no product of the counter with a variable. Several temporaries may build on each other.
The source's own loop stays behind a compile-time test of the types. A proposal from which no vector loop results is dropped.

## Counting down (`GPUCC_VECTOR_DOWN`, on)

    for (i = n - 1; i >= 0; i--) y[i] += x[i];

Behind the guard (each pair of ranges is the same range or does not touch) the steps are independent, so their order is free. `upwards()` writes an upward loop over the same
elements, and `loop()` writes only its vectors, for a whole number of them at the upper end of the range; then the source's own loop goes on below, or does everything when the guard
fails. Not done: floating-point sums (their order is fixed), a variable that lives on, sums kept in memory, unsigned counters, and `a[i] = a[i - k]`
(the ranges always overlap when it runs). Tests of both: `tests/hip/vector/index.c` (with look-alikes), `fuzz_index.py` (random loops, overlapping ranges).

## The counter as a value (`GPUCC_VECTOR_COUNTER`, on)

`a[i] = i * k`, `if (i & 1) ..`, `sum += x[i] * i`: one register holds the counter's next values, one per lane, and moves on by a whole vector behind each vector of the loop. For counters of 32 and
64 bits; converted like any other value. The same switch lets a plain number stand as a condition (`if (flags[i] & 4)`, `if (!x[i])`: compared with zero). Pointers to rows
(`int (*m)[16]`) are read like a parameter `int m[][16]` (switch `GPUCC_VECTOR_MEMBERS`).

A reduction may have several terms, `r = r ^ (i + 1) ^ a[i]`, if the accumulator has at most 32 bits (a 64-bit sum widens each term before it is added).
**Nests with bounds in memory:** two loops are also exchanged when a bound is a
global variable (`j < J + BLOCK`); no stored range may touch it, one more test at run time. bmm: 4.06 -> 0.12 of gcc -O3, which does not exchange them.

Tests: `tests/hip/vector/counter.c`; `fuzz_ifelse.py` and `fuzz_walk.py` write such loops too.

## Lanes of 16 bits (`GPUCC_VECTOR_WORD`, on)

C computes `(5 * a[i] + b[i] + 16) >> 5` over bytes in `int`. The bits that are stored are the same in lanes of 16 bits as long as every value that a shift, a clip or a
product looks at fits 16 bits: half the instructions, 16 elements a vector, then 8, then 4 where the loop stores. `src/gpu_vec_word.hpp`; the report says `(in lanes of 16 bits ..)`.

- **What fits** comes from interval arithmetic over the tree, from the types of the elements (`unsigned char` is 0 to 255), literals, `& | ^ << >>`, `abs`, clips and temporaries assigned
  once. An unknown or overflowing value is anything its type holds, and the loop keeps its lanes of 32 bits. The right shift is arithmetic when the operand fits a signed word and logical when it
  fits an unsigned one (`(a[i] * 257) >> 8` is taken, `(a[i] * 257 + b[i]) >> 8` is not).
- **Sums of products** `s += x * y`, also `+=` of several products and values, `s += d * d` with `d = a[i] - b[i]`: `vpmaddwd` and one 32-bit addition for 16 elements, if both factors fit a
  *signed* word. The order of the lanes does not matter for a sum. The instruction is only out of range when all four factors are -32768, and then right modulo 2^32, which is all a 32-bit
  sum keeps. Not for sums of 64 bits; `unsigned short` only when shifted or masked to 15 bits.
- **Factors known at run time**, the weights of an interpolation (`cA * s[i] + cB * s[i + 2] + ..`): one test in front asks whether they are not negative and small enough together
  (`(cA | cB) >= 0 && cA + cB <= 256`). If not, the 32-bit vectors run, which are there too.
- **Clips to a byte**, `x < 0 ? 0 : x > 255 ? 255 : x` in any order of the tests and `(x & ~255) ? (-x) >> 31 & 255 : x`, are two saturating packs, or `vpmaxsd` and `vpminsd` (the second
  spelling not with `-fwrapv`: it differs for the smallest `int`).
- **Calls of one-line functions**: `static` and nothing but `{ return e; }`, parameters of 4 bytes, `e` made of parameters and literals. The vector loop takes `e`; the scalar loop keeps the call.
  `(p)[i]` and `(p + 2)[i]`, as macros write them, are elements.
- **Rows** (`Blocks of rows` above): when no ranges of any two rows touch, a second loop over the rows runs with the constants in registers and nothing asked again. Steps may stand in the header
  (`for (..; y++, d += ds, s += ss)`), and `p = q; q += e;` is known as a step.

In cycles (Ryzen 9 8945HX, second machine, lowest of 40):

| | before | now | gcc -O3 | gcc -O3 -march=znver4 | intrinsics by hand |
|---|---:|---:|---:|---:|---:|
| x264 `hpel_filter`, 352 x 4 | 16951 | 1262 | 4690 | 1924 | 1040 |
| `mc_weight` 16 x 16 / 8 x 8 | 495 / 124 | 76 / 40 | 277 / 114 | 298 / 149 | 60 / 28 |
| `mc_chroma` 8 x 8 / 4 x 4 | 125 / 117 | 84 / 52 | 178 / 94 | 295 / 143 | 37 / 84 |
| sum of squared differences 16 x 16 | 51 | 16 | 28 | 25 | 16 |
| `int s += a[i] * b[i]`, 1024 `short` | 98 | 38 | 74 | 38 | 38 |

x264 as a whole (3 runs each, output identical): 30.81 -> 28.12 G instructions (-8.7%), 7.73 -> 6.88 G cycles (-11%); gcc -O3 28.98 and 8.43, gcc -O3 -march=znver4 23.56 and 7.80. Nearly all of it
comes from the filters, weights and rows. `vpmaddwd` itself is below 1% there (the SSD and variance functions are 1 to 2% of the time), and in the 956 files of llvm-test-suite with short or
byte types and a loop no sum of products is written in a form it takes; 12 loops there use lanes of 16 bits (mpeg2dec, jpeg). The five programs and PolyBench: no change, sqlite3.c the same object size and compile time.

Not done: `vpmaddubsw` saturates at 16 bits and needs its bytes interleaved, and `vpmulhrsw` needs `(a * b + 0x4000) >> 15`: no hot loop asks for them. With AVX-512 VNNI `vpdpwssd` would be
`vpmaddwd` and the addition in one: three instructions instead of four for 16 elements, on paper a quarter of the instructions of such a sum; no EVEX encoder yet.

Tests: `tests/hip/words.c` (`-DTRACE` prints every step), `tests/hip/vector/fuzz_words.py`.

## Byte loops (`GPUCC_VECTOR_BYTES`, on)

    for (..) if (p[i] == '\n') c++;        for (..) bad |= a[i] != b[i];        for (..) if (p[i] < 32 || p[i] > 126) ok = 0;
    for (..) { char c = s[i]; d[i] = c >= 'A' && c <= 'Z' ? c + 32 : c; }          for (..) sum += p[i];

`src/gpu_vec_bytes.hpp`. Why gcc -O3 had these and gpucc not: a count in `long` over bytes ("condition and accumulator of different width"), `r |= x == t` ("comparison result used as
a number"), temporaries of 8 or 16 bits, character constants (`'\n'` was not understood at all, in any loop).

- **Lanes of the element's size**, 32 bytes a vector. A comparison gives C's answer in 8 bits if both sides fit them (interval arithmetic); `(unsigned)(c - 'a') < 26` is known; a side known only at
  run time (`int t`) is asked in front of the vectors.
- **Counts** of any width: masks are added up as bytes, `vpsadbw` makes 64-bit sums of them, once for four vectors. Sums of bytes likewise. A flag set under a condition needs one OR.
- **Short loops**: four vectors, then one each of 32, 16 and 8 bytes; the vectors start at 8 bytes.
- Wider elements, where everything else refused the loop: counts in `long` and flags over `int`, `long`, `float`, `double`.
- **A comparison as a number**, `(long)(a[i] == t)`, `-(x > y)`, `(x > y) * z`: the mask and 1 (or a count). Until 2027-01-01 a cast, a sign or a shift took the mask itself, -1 for 1: wrong code.

Nanosecond-sized loops, cycles per call, lowest of 9 (about 19 is the clock itself):

| elements | 32 | 64 | 300 | 1000 |
|---|---:|---:|---:|---:|
| count: gcc -O3 / gcc znver4 / before / now | 18 / 20 / 24 / 19 | 18 / 20 / 56 / 19 | 71 / 34 / 251 / 20 | 252 / 82 / 836 / 20 |
| any, `int` | 18 / 20 / 27 / 19 | 18 / 20 / 62 / 19 | 58 / 20 / 263 / 20 | 128 / 53 / 860 / 66 |
| lower case | 18 / 20 / 48 / 19 | 18 / 20 / 85 / 19 | 27 / 21 / 354 / 20 | 93 / 22 / 1111 / 48 |
| match length | 18 / 21 / 24 / 19 | 36 / 40 / 43 / 19 | 133 / 145 / 147 / 40 | 408 / 447 / 454 / 100 |
| string length | 18 / 20 / 19 / 19 | 18 / 20 / 36 / 20 | 18 / 19 / 140 / 20 | 18 / 19 / 437 / 50 |

(gcc calls `strlen`.) Whole programs, 174 of them, rule off against on: 14 change, mean cycles -0.08%, instructions -0.02%; zlib -3.1% instructions. These loops are written often and are hardly ever hot.

## Loops that end at an element (`GPUCC_VECTOR_SCAN=1`, off by default)

    while (i < n && a[i] == b[i]) i++;        while (*p && *p != '"') p++;        while (ip > anchor && match > low && ip[-1] == match[-1]) { ip--; match--; len++; }

`src/gpu_vec_scan.hpp`: in front of the loop, which stays as written, code runs ahead 32 bytes at a time to the element that ends it. Upwards and downwards, up to four elements a step, any condition
the byte lanes can do, with bounds or without one. One element, one comparison and a bound stay with `GPUCC_SEARCH` ([gaps.md](gaps.md)).

- The loop itself takes the first six steps; only then are bounds, pointers and vectors set up, because most such loops end at once.
- A vector is read only where it stays inside the page of the element in front of it, which the source has read; across the end of a page it goes element by element.
- Refused: `a[i] == x || b[i] == y` (`b[i]` may never have been read), stores, calls, another step than one, elements that move in different directions.

**Off, because it does not pay.** 174 programs, rule off against on: 21 change, mean cycles +0.05%, instructions +0.10%. The best are FreeBench neural, bc and spiff (-1.1 to -1.2% cycles, within the noise of
one run), the worst is SIBsim4 (+6.3%), whose match loops end after a few elements: the count over the first six steps alone costs that much. A first version, with bounds and pointers set up before the
first step, was no better (+0.10%, SIBsim4 +3.6%). In long runs it is 4 to 9 times as fast (table above, match and string length, measured with the rule on), so a program that has them
can ask for it. To have it on by default somebody must know the length of the runs, from `-fprofile-use` for instance.

Tests of both: `tests/hip/vector/bytes.c` (every length 0 to 70, a hit at every place, unmapped pages right behind it, overlap, look-alikes), `fuzz_bytes.py`, `masknum.c`.

**Not done** (samples: the ten loops of the task): bit mask of matches into a word (`m |= 1u << i`: `vpmovmskb` is a value of the builtin now), 16-entry table (`vpshufb`), byte order (`vpshufb`),
largest value with its place. Judging by the two kinds above, expect nothing from them in whole programs: build one only for a program that needs it. `while (*s)` loops that count or change something.

## The remainder (`GPUCC_VECTOR_LAP`, on)

143 bytes are four vectors of 32 and 15 single bytes. What is left behind the last whole vector is done by one more vector that overlaps the one before and ends with the last
element. That does some elements twice, so it is taken only when this changes nothing: every statement of the loop stores, no stored element is read, there is no
sum and no value kept for after the loop, the counter is not used as a value, and the loop does not work in place. The last one is a question for run time where pointers are
involved, because the overlap tests let `d == s` pass; then the scalar loop does the remainder as before. Seen in an answer of the language model, which
turned viterbi's copy loops into `memcpy` of 143 bytes: 2.83 -> 1.98 of gcc -O3, instructions -49%.

Tests: `tests/hip/vector/lap.c` (every length, in place, shifted by one), loops with constant counts in `fuzz_walk.py`.

## Constant bounds, fills, moves in place (2027-01-01)

- **A bound written as an expression** (`#define MAX_history 150-7`) is a constant like a number: decimal numbers of type `int`, `+ - * / %` and brackets (`const_int()`). viterbi, a decoder for radio data that copies
  rows of 143 bytes, ran the general loop, with its counters in memory, for each of them; now five vectors in a row: 11742 -> 7697 M instructions, cycles -25% to -35% (gcc -O3: 6437 M). `memcpy` written by hand gives 8609 M.
- **Fills of bytes and words with a number** (`d[i] = 0`) took 8 elements per vector, because the number is an `int`; now 32 and 16.
- **`a[i] = a[i + 1]`** (`GPUCC_VECTOR_AHEAD`, on): an element read in front of where the loop stores is read before a later step overwrites it, in vectors too, as long as no statement behind the store reads it. No test at
  Through two pointers, or with a distance only the run knows (`a[i] = a[i + m] + b[i]`, 2027-01-01): the test lets a read range run in front of the stored one, touching or not, instead of asking that they be apart. gcc -O3 asks for that.
  run time. Not with an overlapping last vector (that would read what is already moved). The way up, `a[i + 1] = a[i]` counted down, is still refused, and so are arrays of pointers and of structures.

Two older faults found by the random loops written for this: a loop over bytes inherited the mode "lanes of 16 bits" of the loop before it and stored 8 of every 32 bytes; pairs of bytes (`s[2 * i + 1]`) widened straight to 64
bits were read as if they were consecutive. Tests: `constbound.c`, `ahead.c`, the form `ahead` of `fuzz_walk.py`.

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

0. **Registers** (a compile-time constant): `__builtin_gpucc_vec(VI_ISREG, 0,0,0,0,0, names...)`.
   The rewriter decides from the text which names are automatic scalars whose address is never
   taken (so that no store of the loop can change them: the counter, accumulators, and in a loop
   that writes memory every scalar and pointer variable it reads). The code generator evaluates
   the builtin with its own scopes and its own tokens: 1 only if every name is a local or
   parameter of scalar type and no unary `&` stands in front of that name anywhere in the body of
   the function being compiled (every doubt counts as taken; any `asm` in the body counts as
   taken). A wrong textual guess therefore gives a guard that is false at compile time.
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
   - an invariant element that is only read, and every scalar in memory the loop reads, must
     lie outside every stored range;
   - a promoted element must lie outside every array range of the loop (read or written), every
     other invariant element and every scalar in memory.

Nothing is proved at compile time about aliasing. `restrict` is ignored.

Everything else the loop reads (bounds, scalars, pointer variables) is invariant because, in a
loop that writes memory, it is either a local or parameter whose address is never taken in the
function (test 0), so no store can reach it, or its address is in test 3; arrays cannot be
reassigned; accumulators and temporaries are the only variables the body assigns.

## Correctness

- Integer results are bit-identical to gcc and to gpucc's scalar code: lanes wrap exactly like the
  scalar operations, widening and narrowing follow C's conversions, comparisons use the signedness
  of the common type.
- Element-wise floating-point loops (saxpy, scaling, stencils, matrix rows) are bit-identical: the
  expression tree is evaluated in the source's order, one IEEE operation per source operation, and
  `a * x + y` is **not** contracted into an FMA, unless the options ask for it (`-ffast-math`, `-ffp-contract=fast`, an explicit
  `-march`; the rules are in [target.md](target.md#fused-multiply-add)). Then every loop contracts, not only sums. `fma()` itself is
  an operator like the others, bit-identical to the library's.
- Sums over floating point without `-fvectorize-fp-reassoc` keep the order of the source: the terms are computed in vectors, and their
  lanes are added to the one accumulator one after the other (`vaddss`, a shuffle, `vaddss`, ...). Bit-identical. Only `+` and `-`, one
  term an iteration, no condition, something to compute besides the sum, elements next to each other, and the accumulator of the
  term's type or wider. The additions wait for each other as before; the gain is in the fewer instructions, so that the processor reaches the next
  short row sooner (kmeans, 34 elements a row: 1.60 -> 1.19 s, gcc 0.97), and in two sums side by side (gesummv 1.5x). On long single sums it changes nothing.
  An exchange of loops is never made for such a sum. Tests: `tests/hip/fpsum.c`.
- With `-fvectorize-fp-reassoc` reductions add in a different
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
- `dot_f64`: gcc sums in order with a vector multiply; so does gpucc now (this table is older); with the switch it is 1.7x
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

### After the recogniser extensions (2026-12-30/31)

The 23 programs of the LLM rewrite experiment (docs/llm-rewrite.md), original source. "before": the
vectoriser as merged (a0534ec); "after": with promoted elements, memory scalars, spilled
invariants, `abs`/`sqrt`/SAD, constant trip counts, old-style definitions and the exchange of loop
nests; "LLM rewrite": the experiment's rewritten source compiled by the "before" compiler, the
target. gpucc runs with `-fvectorize`, plus `-fvectorize-fp-reassoc` for the units the experiment
ran that way (atax, bicg, gesummv, syrk, syr2k, cholesky, trisolv, leukocyte). Mi: millions of
instructions executed by the whole program (for PolyBench that includes initialising the arrays,
which dominates cholesky, lu and ludcmp); s: the kernel time PolyBench prints, or the unit's own
timer, minimum of 5 pinned runs. The "after" session ran next to five other agents' jobs: the
twelve kernels of `loops` took 30 to 70% longer than in the "before" session with the same
instruction count (9,546M against 9,506M), so compare times within a session (last column: gpucc
over gcc -O3 from the same session) and trust the instruction counts.

| program | before Mi | after Mi | LLM rewrite Mi | gcc -O3 Mi | gcc znver4 Mi | before s | after s | rewrite s | gcc -O3 s | znver4 s | after/gcc-O3 time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| loops | 9506 | 9546 | 8182 | 8948 | 5823 | 0.4906 | 0.6564 | 0.4940 | 0.6900 | 0.4044 | 0.95 |
| speclike/lbm | 60533 | 44747 | 45758 | 18630 | 13893 | 3.3419 | 2.7181 | 2.5620 | 1.4678 | 1.4468 | 1.85 |
| polybench/correlation | 17318 | 1392 | 1370 | 7109 | 7090 | 2.4879 | 0.1257 | 0.1212 | 0.8988 | 0.9057 | 0.14 |
| polybench/covariance | 16240 | 16224 | 1362 | 7101 | 7089 | 2.4760 | 2.2872 | 0.1242 | 0.8435 | 0.8433 | 2.71 |
| polybench/atax | 166 | 117 | 118 | 101 | 42 | 0.0097 | 0.0020 | 0.0017 | 0.0041 | 0.0039 | 0.49 |
| polybench/bicg | 213 | 124 | 124 | 107 | 55 | 0.0098 | 0.0021 | 0.0018 | 0.0104 | 0.0114 | 0.20 |
| polybench/doitgen | 7131 | 942 | 921 | 4387 | 4350 | 1.0600 | 0.0393 | 0.0384 | 0.2906 | 0.2872 | 0.14 |
| polybench/mvt | 226 | 154 | 154 | 121 | 71 | 0.0193 | 0.0197 | 0.0101 | 0.0140 | 0.0131 | 1.41 |
| polybench/gemver | 229 | 167 | 179 | 151 | 74 | 0.0213 | 0.0133 | 0.0125 | 0.0099 | 0.0089 | 1.35 |
| polybench/gesummv | 124 | 94 | 94 | 69 | 28 | 0.0039 | 0.0008 | 0.0006 | 0.0042 | 0.0045 | 0.19 |
| polybench/symm | 17523 | 17523 | 3321 | 5800 | 4371 | 0.8024 | 0.8986 | 0.2682 | 0.6426 | 0.6309 | 1.40 |
| polybench/syr2k | 21740 | 1659 | 1512 | 5888 | 3079 | 1.0164 | 0.2309 | 0.1251 | 1.2851 | 0.9678 | 0.18 |
| polybench/syrk | 13064 | 645 | 625 | 3684 | 1599 | 0.4580 | 0.0530 | 0.0468 | 0.3405 | 0.3381 | 0.16 |
| polybench/trmm | 10879 | 777 | 770 | 4841 | 4818 | 1.4326 | 0.0484 | 0.0464 | 0.4859 | 0.4789 | 0.10 |
| polybench/cholesky | 125568 | 113359 | 113384 | 49497 | 26457 | 2.9124 | 0.1478 | 0.1286 | 0.8485 | 0.8119 | 0.17 |
| polybench/gramschmidt | 31058 | 31058 | 2215 | 9408 | 8663 | 2.3978 | 2.4583 | 0.1782 | 1.2487 | 1.2773 | 1.97 |
| polybench/lu | 146904 | 131556 | 116048 | 61497 | 38467 | 6.2508 | 3.3121 | 0.3382 | 1.6594 | 1.6584 | 2.00 |
| polybench/ludcmp | 146948 | 146948 | 116092 | 54883 | 27562 | 1.7823 | 1.8494 | 0.3421 | 1.7252 | 1.7030 | 1.07 |
| polybench/trisolv | 100 | 81 | 81 | 33 | 22 | 0.0050 | 0.0009 | 0.0008 | 0.0016 | 0.0017 | 0.56 |
| polybench/floyd-warshall | 2572 | 2572 | 253 | 1146 | 1137 | 0.2823 | 0.1408 | 0.0121 | 0.0558 | 0.0424 | 2.52 |
| rodinia/hotspot3D | 60989 | 60989 | 16303 | 34811 | 28043 | 0.7540 | 0.7640 | 0.0730 | 0.3980 | 0.2940 | 1.92 |
| rodinia/kmeans | 68481 | 69724 | 61974 | 23710 | 19085 | 2.4770 | 2.4142 | 2.2809 | 0.9880 | 0.9169 | 2.44 |
| rodinia/leukocyte | 119935 | 118144 | 118159 | 71523 | 70116 | 2.3139 | 2.1187 | 2.0717 | 1.3767 | 1.3603 | 1.54 |

Geometric mean of gpucc time over gcc -O3 time: 2.07 before, 0.67 after, 0.32 for the LLM
rewrites; after, over `gcc -O3 -march=znver4`: 0.71. 11 of the 23 are now faster than gcc -O3
(with the rewrites: 17).

- At the rewrite's level without a rewrite (instructions within 3.5% of the rewritten source's, or
  fewer): correlation, atax, bicg, doitgen, mvt, gemver, gesummv, syrk, trmm, cholesky, trisolv,
  lbm, leukocyte: 13 of the experiment's 24 rewrites are no longer needed. Close: syr2k (1,659M
  against 1,512M; the exchanged inner loop is a sum into one element, where the rewrite keeps two
  rows in registers). Partly: lu (its second nest only: 6.25 s to 3.31 s; the rewrite 0.34 s).
- Untouched: covariance (its `cov[i][j]` / `cov[j][i]` nest starts on the diagonal), symm,
  gramschmidt, ludcmp, floyd-warshall, hotspot3D (two rewrites), kmeans, and the hash loop of
  `loops`. See "Next steps".
- Of the 169 innermost loops in the hot functions of the experiment's 44 units, the vectoriser
  as merged took 48 (41, and 7 more with the reassociation switch); now 74: 56 vector loops, 8
  more with the switch, and 10 that run as scalar loops with the element in a register and as
  vector loops with the switch. The most frequent reasons among the 95 still rejected: a
  subscript that is not counter + invariant (22: columns, triangular or imperfect nests), array
  shape or element type (16: `float **`, structs), member access (14), calls (10), the counter
  used as a value (7).
- Checked like the rewrites were (`scripts/llmrw/selfcheck.py`): for every unit, the program's
  output on each of its inputs is identical to gcc -O1's with `-fvectorize` and within 1e-9 with
  the reassociation switch, and for every function the experiment had a fuzz specification for,
  1000 random argument sets with pointers overlapping on purpose give bit-identical memory and
  return values, gpucc's copy of the arrays lying against inaccessible pages. All 44 units, 172
  program runs, 21 fuzzed functions: no difference. (Two entries are not checks of the vectoriser:
  Rodinia myocyte built by gpucc ends in a segmentation fault with the switch off as well, and
  with the compiler this work started from; bptree's input is dropped because the sanitizers
  report the original.)

x264 (`scripts/suites/speclike.py --only x264 --no-time`, 75 of 76 files by gpucc, output identical
to gcc's in all three): 136.5 G instructions with the switch off (4.71x of gcc -O3), 130.7 G with
the vectoriser as merged (4.51x), **97.5 G** now (3.36x); cycles 3.34x, 3.01x, 2.42x. The gain is
the SAD / SSD pixel loops with constant trip counts and `abs`.

LLVM SingleSource (228 programs): 199 match gcc with the switch off, and the same 199 with it on
(27 do not compile, 2 give wrong output, the same files either way). PolyBench SMALL with the
switch on: 30/30 correct.

Compile time, SQLite two files, median of 7, inside gpucc: switch off 322 ms before and 324 ms
after; switch on 355 ms before and 360 ms after (the extra scan for nests and the second scan of
files that have one).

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

1. **Nests the exchange does not reach** (section "Loop nests"): assigned elements in two
   spellings of one array whose bounding ranges touch (covariance's `cov[i][j]` / `cov[j][i]` from
   `j = i`: needs "distinct subscript pairs are distinct elements", i.e. a run-time test that
   every last subscript stays inside its row),
   triangular nests (lu's first nest, cholesky), a scalar temporary around the inner loop (ludcmp,
   symm, gramschmidt: the temporary would have to become a row of temporaries), rows reached
   through `float **` (Rodinia backprop, kmeans), boundary peeling for `?:` neighbour indices
   (hotspot3D), floyd-warshall (the invariant element lies in the stored row).
   Vectorising the middle loop of a matrix product (four rows of C per pass, the j loop as the
   vector) would remove the per-row guard and pointer set-up, which is what separates matmul
   (181M instructions) from gcc (62M).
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
   16-bit lanes for byte loops (32 elements per vector instead of 8), enum constants as bounds, an
   integer temporary used as a subscript (`k = i + n * j`, srad), rows through `float**` (kmeans).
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
| `forms.c` | 176 vector loops (three of constant trip count 2 or 3 are written out instead: [inlining.md](inlining.md)), 5 scalar loops with promoted elements, 8 exchanged nests: every form x element type; trip counts 0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 1000; three alignments; destination ahead of, behind and exactly on a source; invariant elements inside and at the end of the destination; counters of four types, non-zero starts, `<=`, the counter's value after the loop; unsigned wrap and values at the `int` limits. Hash of all results and of the bytes around every destination: equal to gcc's, with the vectoriser off, on, and with 1, 2, 4 vectors per pass. Promoted elements, memory scalars and exchanged nests are each called with the assigned element apart from, inside, at the first and last element of, and just past the other ranges; `sqrt` with and without negative arguments (`errno`); constant trip counts 2 to 64 with overlapping arguments; old-style definitions |
| `builtin.c` (second half) | `VI_ISREG`: parameters, globals, statics, arrays, structs, `&x` behind and in front, `(char*)&y`, binary `&`, a shadowing block, an argument of an inlined call, an old-style definition |
| `nearmiss.c` | 85 functions whose loops and nests must not be vectorised, promoted or exchanged (the report is checked) and 16 that are but whose guard must refuse at run time (a dependence at distance 20, overlapping arguments, short trip counts, an unsigned counter near 2^32); output equal to gcc's |
| `columns.c` | linear subscripts, private scalars as rows, downward inner loops, conditional maximum, and look-alikes: 1596 results equal to gcc's, including overlapping arrays and trip counts around the strip of 256; the report is checked by function name |
| `carry.c` | carried elements and look-alikes: 710 results equal to gcc's, with other stores in front of, on and behind the carried elements |
| `fpred.c` | floating-point reductions: untouched without the switch, within tolerance with it |
| `copy.c` | `GPUCC_VECTOR_COPY=1`: constant-size `memcpy`/`memmove` of 16..64 bytes, overlapping `memmove`, sizes that must be left alone; nothing without the variable |
| `tests/hip/loops.c` | the twelve kernels with `-fvectorize`: checksums equal to gcc's |
| switches | no vector code with `-mno-sse`, `-mcmodel=kernel`, `GPUCC_VECTOR_ISA=sse2`, `-fno-vectorize` |

Gate (`tests/hip/regress.sh`): ALL PASSED on this branch with the switch off and with
`GPUCC_VECTORIZE=1` in the environment (55 checks each), and on this branch merged with upstream
244c1b5, again both ways (61 checks each, with upstream's zstd round trip and instruction-count
guard).

With the recogniser extensions, merged with upstream 3143246: 103 checks with the switch off,
ALL PASSED; with `GPUCC_VECTORIZE=1` every one of the 103 passed, though not in a single run: the
GPU was shared with five other jobs, a compile that waits for it longer than the gate's 60 or 120
second limits counts as a failure, and each run lost one check that way (`tidy_enc`, `vectorize`,
`gpu-offload` in turn; each passes when run by itself).

`rewrite_filter.cpp` is the rewrite as a stand-alone filter (preprocessed C in, rewritten C out,
report on stderr), for looking at what it does to a file.
