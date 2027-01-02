# Inlining of plain helper functions (hosted builds)

gpucc inlines at the source level: at a call site the callee's body tokens are parsed again with the
parameters as stack slots (`try_gen_call_inline` in `src/gpu_func_codegen.cuh`). Which functions qualify is
decided once per function by `k_classify_trivial` in `src/arch_d.cu` (class 5 in `SymRec::is_inline_asm`);
whether a given call is inlined is decided at the call site. It is on by default and off with
`-mcmodel=kernel`, `-fno-inline-small` or `GPUCC_INLINE_SMALL=0`.

## What qualifies

A function that is called directly somewhere in its file, has a body of at most 96 tokens, at most 8 parameters,
and is not variadic. It may be `static` or have external linkage; the latter only when every caller is certain to
get this definition: not `weak`, not with `-fPIC` (a shared object's functions can be replaced at load time). Its out-of-line copy is still compiled and
is dropped by the usual dead-function pass when nothing references it any more.

Never inlined, because the inliner would get them wrong (each has a case in `tests/hip/inline.c`):

| In the body | Why |
|---|---|
| `static` local other than a `static const` object without pointer declarator | every inlined copy would get its own state |
| `goto` | not tested inside inlined bodies |
| `__func__`, `__FUNCTION__`, `__PRETTY_FUNCTION__` | would name the caller |
| `va_start` and friends, `alloca`, `__builtin_return_address`, `__builtin_frame_address`, `setjmp`, `vfork`, `getcontext` | refer to the frame of the function itself |
| a `static const` object whose address is seen (`&t`, `return t;`) | every copy would have its own address |
| inline asm | handled by the older classes 1 and 4 |
| the address of itself, or a recursive body too large for one level of copies | see "Recursive functions" |

A `static const` table is allowed; each inlined copy then has its own read-only copy of it.
`noinline`, `noclone`, `noipa` and `cold` keep a function out of line, on whichever of its declarations they stand; `always_inline` on the
definition lifts the size limit. (The condition of `__builtin_choose_expr` does not see values that inlining makes known.)

The tokens of a `static const` table's initialiser do not count: `ZSTD_LLcode` of zstd is a table of 64 numbers and one `return`. Since every copy has its own
table, such a function is inlined inside loops only. `GPUCC_FE_OFF=128` counts them again.

## The call site

A call is inlined when the argument count matches, the IR buffer of the function has room, fewer than 8
bodies are nested, the callee is not one of the bodies currently being inlined (mutual recursion), a callee with
external linkage has at most 32 tokens or the call is inside a loop (its own copy stays in the object), and the
function stays within its budget of absorbed callee tokens: `min(4096, 256 + 4 x its own tokens)`.

## Recursive functions

A recursive function is inlined into itself and nowhere else: its calls of itself are replaced by copies of the body, the same
number of levels at every call, at most 4, as long as all copies together stay within 7 x its own tokens + 256
(`inl5_self_levels`). `TreeAdd` of Olden treeadd gets two levels: seven nodes per call instead of one. The number of calls of itself
is counted by `k_classify_trivial` and kept in `SymRec::val`.

A function that calls itself from exactly one place may have 256 tokens and a loop around the call: a walk over a tree with a loop over the children. Its code grows with the
number of levels only, and nobody else's does. `walksub` of Olden bh (129 tokens): 1312 -> 1160 million cycles, four rounds all the same way. `GPUCC_FE_OFF=128` switches this off, and the rule for tables with it.
Measured and left out, in the same way: inlining a static function with a single caller whatever its size (SQLite's parser: 2% slower with `yy_shift` and `yy_find_shift_action`, 1.5% faster with `sqlite3Parser` as well; kmeans 0.5%
slower), and a limit of 160 or 256 tokens with loops for everybody (power 3.5% slower, Lua 43% slower with 160, SQLite's code 37 to 65% larger).

## Functions with one call place

A `static` function whose name stands in its file once, as a call, may have 256 tokens and loops (`INL5_ONCE_TOKS`): its copy takes the place of the function. The uses are counted in the walk over the live functions
(`JA_CALL2` in `d_job_alive`). Not with an array of more than 256 elements (or with a size that is not a plain number): a caller that calls itself would need that stack every time. The call must stand in code of which there is one copy:
`deleteTable` of SQLite is called in one place, but that place is a small function copied into 20 others; without this condition SQLite's code grew by 145 KB, with it it shrinks by 13 KB. Off: `GPUCC_FE_OFF=1024`. Tests: `tests/hip/inlineonce.c`, `tests/hip/fuzz_once.py`.

The same idea gained nothing before the blocks were put in order (`GPUCC_BLOCKORDER`, [gaps.md](gaps.md)). SQLite, mean of four link positions, lowest of 3 runs:

| | instructions | cycles | text |
|---|---:|---:|---:|
| up to 256 tokens, no loops | -0.7% | -0.2% | -0.3% |
| **up to 256 tokens, with loops** | -2.0% | -1.1% | -0.9% |
| up to 1000 tokens, with loops | -1.3% | 0.0% | -0.6% |

Again with the lowest of 8 runs: -2.1% and -1.8% cycles. 174 programs, rule off and on: 29 change, all with the same output, instructions -0.17% (SIBsim4 -13.4%, Shootout/hash -11.0%, SQLite -2.0%, pcompress2 -2.0%, mst +1.5%), cycles -0.08% on a busy machine, where programs with the
same number of instructions moved by up to 37% either way. Looked at again one by one: SIBsim4 -17%, mst -8%, x264 -2%, zstd -4% (four link positions); PathFinder is slower each time (+2.6 to +6.6%, same instructions), not looked into. Compile time of sqlite3.c 948 -> 954 ms.

**A member with the name of the function** (`((*x).storage_as.cons.car)` in `car` of siod) counted as a call of itself, and the function was refused as recursive.

**What gcc inlines in SQLite and we did not** (dev 6acdd23, every instruction counted, millions of calls): 106 calls against 62. Entry, exit and call of the difference, million instructions of 5197 (gcc 4029): one call place, with a loop 88, without 37; longer than 96 tokens with several
call places 71; external linkage, outside a loop, longer than 32 tokens 12; short with a loop 8; a `static` local 1.

**Not worth building**, by the same count:
- Registers a called function of the same file does not touch, used by the caller across the call: 4 of the 261 million instructions that save and restore registers. Nearly every call chain ends in an unknown function (the allocator, a mutex, a function pointer).
- A higher limit for all functions, now that unlikely blocks stand behind the function: 128 tokens -0.7% instructions, -0.1% cycles, +17% code; 160 tokens -1.2%, +0.2%, +37%. A limit of 64 outside loops: +0.8%, -0.3%, -8% code.
- Fewer copies of a recursive function that has already taken in as much code of others as it has itself (`gtequal_adj_neighbor` of perimeter, four levels with `adj`, `reflect` and `child` in each): +4.6% cycles; more budget for what the copies call: +2.6%.
- A higher limit for functions with external linkage outside loops (`car` and `cdr` of siod, `sqlite3_aggregate_context`): SQLite -0.1 to -0.2% instructions, +0.3 to +1.9% cycles, +2 to +5% code; siod no fewer instructions, +0.3 to +6% cycles.

## The last call is the function itself

`return f(args);` in `f`, and `f(args);` as the last statement of a `void` function, become a jump to the start of the body: the arguments go into temporaries, then into the
slots of the parameters (`src/gpu_cg_tailloop.cuh`, `gpu_cg_tailloop_fn.cuh`). In a copy that the inliner made, the jump goes to the start of that copy. These calls do not count as
recursion when the levels of copies are chosen: `ack` has one call left and gets four levels. Off: `-fno-optimize-sibling-calls`, `GPUCC_FE_OFF=256`.

It stays a call if the old activation could still be reached or has work left: an array, aggregate, variable-length array or clean-up in scope; anywhere in the body the address of a plain name, a compound
literal, `alloca`, `setjmp` and the like, inline assembly; variadic functions; parameters that are not scalars; functions another definition may replace (weak, `-fPIC` with external linkage). Not done:
`return c ? a : f(x);`, `return n * f(n - 1);`, calls of another function as a jump, functions compiled in parts. Test: `tests/hip/tailloop.c`.

Together with it: arguments and results of 32 bits or less are passed as such. They used to be extended to 64 bits in front of every call and return (only hosted code with a prototype; `...` as before).

## Loops with a constant trip count

`for (i = C; i < D; i++)` with an `int` counter, at most 8 iterations and at most 288 body tokens over all of them (inner
loops multiplied out) is written out by the code generator (`try_unroll_for`), one copy of the body per iteration, in each of which `i` is a
constant. `d[i]` of a local array is then a frame slot that can live in a register: this matters more than the branches saved.

- **Larger bodies over a local array.** When the body subscripts a local array by `i`, up to 1280 tokens may come out (`UNR_ARR_TOKS`).
  The subscript may be any short sum or product with `i` in it (`d[i * 4 + 3]`), and the array may be a parameter of an inlined function that got a local array.
  Such a loop may have up to 16 iterations (`UNR_ARR_TRIP`), with an `int` or `unsigned` counter, if it makes no calls; the vectoriser leaves it alone when the function also uses at least half as many of the array's elements one by one (`x[4] ^= ...`): salsa20
  60079 -> 56582 M instructions, 16964 -> 14039 M cycles (gcc -O3: 42327, 13814).
  Test: `tests/hip/smallarr.c`, `tests/hip/xaddr.c`. x264's `sub4x4_dct`: 22.4 -> 16.0 ns (gcc's scalar code 10.4); what is left is 32 values for 16 registers.
- **The third clause may go on** behind the step (`i++, p += n, q += m`): that part runs behind each copy, also after
  `continue`, and must not mention `i`.
- **`do { ... } while (0)`** from a macro is no loop.

x264 has all three in `satd_8x4` and its relatives: -5.6% cycles, -4.3% instructions, with the constant fold of `1u << k` in the value pass that
the written-out code needs (`GPUCC_FE_OFF=4`, all loops of this kind left alone: -0.4%). sqlite3.c grows by 0.1%. Test: `tests/hip/unroll.c`.

The loop stays a loop when the body can change `i` or the bound, has a label, `goto`, `switch`, `while`, `asm` or a `static`
local, or contains a loop that is not of this form; when the address of `i` was taken; when `i` is declared outside the loop in a body that mentions `volatile`; and when the function has used up its budget
of absorbed tokens. The vectoriser leaves loops of up to 3 iterations to this. A body whose only loops are of this form counts as loop-free
above.

## Copies for constant arguments

`pixel_sub_wxh(d, 8, a, 16, b, 32)` with `for (x = 0; x < i_size; x++)` in it: the size is a number at every call, and a variable in the function.
`src/clone_rewrite.hpp` makes one copy of a static function per set of such numbers, in which the parameter is the number, on the preprocessed text in
front of the loop vectoriser. The loop then has a constant trip count: no guard, no remainder loop, or it is written out (above).
Inlining does not do this: the vectoriser works first, and the 59 tokens of `pixel_sub_wxh` are 914 behind it.

A function is copied when it is `static`, has at most 200 tokens, and a parameter of type `int` or `unsigned` bounds a loop `for (v = number; v < p; ..)`
and is a decimal number of at least 2 at the call. Its other `int` parameters that are numbers there become numbers too. At most 12 copies per function; all copies
of a file together stay within 2% of the tokens in its function bodies, or 4000. Calls in front of the definition keep the function.

Left alone: a parameter that is assigned, has its address taken or shares its name with something declared in the body; bodies with a `static` object, `asm`, `__func__`,
`typeof` or a type definition; recursive functions; functions with an attribute other than `unused` and `nothrow`; names that are declared again elsewhere in the file.

What there is to gain was counted first, with inlining off (share of time of functions whose constant arguments control a loop or a branch): x264 27%, of which 14% is
`x264_pixel_satd_8x4`, where the constant is a stride, and about 6% the four helpers this rule takes; zstd 15%, forced inline in the source (but functions of 1000 tokens are not put in line, so their constants are still tested, see [gaps.md](gaps.md));
SQLite 3.6%, branches only; xz 0.0%. `pixel_avg` of x264, 16%, gets its width at run time and is out of reach.

**Functions that are `always_inline`** are templates more often than not: zstd calls `ZSTD_RowFindBestMatch(.., mls, dictMode, rowLog)` with numbers and enumeration constants only, and tests them in its loops. gcc puts all of it in line; the code
generator here does not, above its size limits, so one general body tested them at run time. Such a function gets its copies if it is `static`, has 100 to 8000 tokens and a loop, and one of its constant arguments decides an `if`, `switch`, loop or `?:`, in the
function or in one it hands the parameter on to. The parameter may have any type (the number is written as `((type)5)`), and the argument may be an enumeration constant. At most 64 copies per function and 200,000 tokens per file, apart from the budget above.
Million instructions / cycles per run; compression and decompression of sqlite3.c's first 4 MB (the benchmark's own data does not reach these functions):

| level | before | with copies | gcc -O3 |
|---:|---:|---:|---:|
| 1 | 1444 / 418 | 1315 / 404 | 921 / 317 |
| 3 | 1550 / 517 | 1499 / 508 to 520 | 992 / 427 |
| 5 | 5110 / 1524 | 4845 / 1481 | 2383 / 716 |
| 7 | 7127 / 2414 | 6698 / 2292 | 3593 / 1103 |
| 12 | 5092 / 2254 | 4808 / 2256 | 2910 / 1066 |

(Cycles of levels 3 to 12 are from the same copies made by a script, on a quieter machine.) `zstd_lazy.c` becomes 168 KB of code instead of 37; gcc's is larger.

`GPUCC_CLONE=0` switches it off; `-fvectorize-report` names the copies. Test: `tests/hip/clone.c`.

## Constants in locals

`const unsigned mask = entries - 1;` used to be a variable: a test on it in the same run of code was decided at compile time, but behind the next loop or branch it was read from the
stack, and `x / width`, with `width` always 1, was a division. Now these are numbers wherever they are read, in loops too (`fixed_local`, `src/gpu_func_codegen.cuh`; hosted code):

- a local `const` integer whose initialiser has a known value: literals, enumerators, other such locals, casts, `sizeof`; or one call of a static function whose
  body is nothing but `return <number>;` (statements like `(void)x;` in front are skipped), with names and numbers as arguments;
- a parameter of a function put in line that gets a number, if the body only reads it (no assignment, `++`, `--`, address, `asm`).

The variable's place on the stack is still written, for code that takes its address; the store goes if nobody reads it. Not: `volatile`, `register`, a stricter alignment than the type's.

Two more things the same templates needed: an `always_inline` function may have 16 parameters (other functions 8) and is put in line outside loops too, whatever its length up to the limit
of 1024 tokens; and `__builtin_prefetch` is an instruction (`prefetcht0`, `t1`, `t2`, `nta` by its third argument; still nothing in kernel code). Before, its argument was dropped.

zstd on real text, million instructions / cycles for two compressions of sqlite3.c's first 4 MB and one decompression:

| level | before | constants | + parameters | + prefetch | gcc -O3 |
|---:|---:|---:|---:|---:|---:|
| 5 | 1440 / 454 | 1386 / 452 | 1002 / 358 | 1094 / 306 | 721 / 224 |
| 7 | 2037 / 684 | 1835 / - | 1493 / 551 | 1599 / 473 | 1119 / 351 |
| 12 | 4487 / 1753 | 4026 / - | 3369 / 1727 | 3815 / 1443 | 2828 / 1020 |

Test: `tests/hip/fixedconst.c`.

## `int` arithmetic in subscripts

`b[i * 2 + 3]` with an `int` i used to be a sum in 32 bits and a `movslq`. Signed arithmetic does not overflow in C, so the sums,
differences and products of a subscript are done in 64 bits (`widen_index` in `src/gpu_ir.cuh`, called by `gen_subscript`), and the address takes them:
`12(b,i,8)`. Only the arithmetic that makes up the subscript itself changes, when its type is `int` and every operand is known to be sign-extended;
unsigned arithmetic wraps and stays; a subscript with a jump or call in it is left alone. At most one variable: with two in registers each
needs an extension in place of the one of the sum (tried: no gain). Off under `-fwrapv`, `-fno-strict-overflow` and in kernel code.

x264: -6.0% and -7.9% cycles in two measurements, -7.5% instructions. Pointer arithmetic (`*(p + i * 2)`) is not covered.
Tests: `tests/hip/wideidx.c`, `tests/hip/fuzz_tricks.py`.

## Early exits

`if (p == NULL) return 0;` at the top of a function runs in front of the prologue (`o2e_stage`, `src/gpu_ir_exit.cuh`): the ops from the
function's first to the end of the exit path are put in the order compare, jump, return value, `ret`, prologue. Not for
two conditions, nor for `if (c) return;` compiled to one jump to the exit unless a dead slot is free for the `ret`. Kernel code
keeps its prologue first.

The general form, `GPUCC_SHRINK` (`src/gpu_ir_shrink.cuh`), comes first and leaves this one the functions it does not take: any short way from the entry to a `ret` runs without the frame ([gaps.md](gaps.md)).

## Why only small bodies

The code generator keeps the five most used locals of a function in registers and everything else in the
frame. A helper compiled on its own gets five registers for its own variables; inlined into a large function
its variables mostly live in the frame. Measured on zstd, inlining the loop-free bodies up to 96 tokens cut
the run time by a third, while also inlining the 180 to 860 token bodies (ZSTD_count, ZSTD_wildcopy,
ZSTD_decodeSequence, ZSTD_execSequence) made it slower again and doubled `.text`. For the same reason a body
that contains a loop is refused, whatever its size (only `GPUCC_INLINE_LOOPS=1`, `always_inline` and the recursive functions above are exempt). Measured again on 2027-01-01,
with the register stage: bodies of up to 96 tokens with a loop change nothing on zstd, SQLite, x264, Lua, bh, power, tsp, em3d and zlib (within 2%), and make particlefilter twice as slow (its search loop loses its vector form).

## Knobs (environment)

The four limits (`MAX_TOKS`, `COLD_TOKS`, `BUDGET`, `GROWTH`) are fields of the target table
(`inline_max_toks`, `inline_cold_toks`, `inline_budget`, `inline_growth`: [target.md](target.md));
the variables override the fields.

| Variable | Default | Meaning |
|---|---|---|
| `GPUCC_INLINE_SMALL=0` | on | no class 5 inlining (also turns off the small `memcpy` expansion and the binary-search switch) |
| `GPUCC_INLINE_MAX_TOKS=<n>` | 96 | largest callee body in tokens (rounded up to 32, at most 8160) |
| `GPUCC_INLINE_LOOPS=1` | off | also inline bodies over 96 tokens that contain a loop |
| `GPUCC_INLINE_COLD_TOKS=<n>` | 96 | largest body inlined at a call site that is not inside a loop (rounded up to 8) |
| `GPUCC_INLINE_BUDGET=<n>` | 4096 | cap on the callee tokens one function may absorb (rounded up to 256) |
| `GPUCC_INLINE_GROWTH=<1-7>` | 4 | the budget is `256 + this x the function's own tokens`, up to the cap |
| `GPUCC_FE_OFF=<n>` | 0 | switches off, one bit each: 1 functions with external linkage, 2 recursive functions, 4 loops written out, 8 library look-ups out of loops ([facts.md](facts.md)), 16 `int` subscripts in 64 bits (below), 128 the limits without their exceptions for tables and recursive functions |
| `GPUCC_EARLY_EXIT=0` | on | the prologue stays first |
| `GPUCC_INLINE_TRACE=1` | off | print one line per directly called function: tokens, class, and the `InlFact` bits (`src/common.cuh`) that describe it |

With `GPUCC_TRACE=1` the line `[TRACE] inline5 call sites:` counts inlined calls and calls refused by reason.

Cost: inlining makes the largest functions larger, and those set the parse time. SQLite (two files, RX 7900
XTX, best of 3): ParseIR 24 -> 45 ms, OptRA 37 -> 52 ms, GPU total 154 -> 192 ms, `.text` 1878 -> 2804 KB
(+49 %). Lua grows 22 % without getting faster. `GPUCC_INLINE_BUDGET=256` gave ParseIR 28 ms and `.text`
+31 % on SQLite in one measurement, at the price of the gain in programs whose hot functions are large (zstd).

## Library functions expanded in line

Hosted builds only (never with `-mcmodel=kernel`; the floating-point ones never with `-mno-sse`), and
only when the name refers to the library's function, not to a function the file defines. Taking the
address of one of these functions still gives the library's.

| call | code |
|---|---|
| `abs`, `labs`, `llabs` | compare and negate |
| `fabs`, `fabsf`, `__builtin_fabs[f]` | the sign bit cleared |
| `sqrt`, `sqrtf`, `__builtin_sqrt[f]` | `sqrtsd` / `sqrtss`, then the library call only if the result is a NaN |
| `__builtin_isnan`, `__builtin_isfinite`, `__builtin_isinf`, `__builtin_isinf_sign`, `__builtin_signbit[f]` | tests on the bits of the value (type-generic: `float` stays `float`, `long double` is tested on its 80 bits) |
| `__builtin_isgreater`, `isgreaterequal`, `isless`, `islessequal`, `islessgreater`, `isunordered`, `isnormal`, `issubnormal`, `iszero`, `issignaling`, `fpclassify`, `copysign`, `parity`, `clrsb`, `rotateleft`, `bitreverse`, `classify_type`, `[su](add|sub|mul)[l|ll]_overflow`, `_overflow_p` ... | in line, and computed in static initialisers (`src/gpu_builtins.cuh` has the whole list) |
| `__builtin_` and the name of a library function (`<math.h>`, `<string.h>`, `<stdio.h>`, `<ctype.h>`, the `__..._chk` forms) | a call of that function, the arguments converted to the types of its parameters |
| `__builtin_assume_aligned(p, n[, offset])` | `p` |
| `memcpy`, `memmove`, `memset` with a small constant size | plain moves |

`sqrt` and errno: the C library sets `errno` to `EDOM` for a negative argument, and a program may
look. The instruction gives a NaN exactly when the library would have set `errno` (negative
argument) or when the argument was a NaN already, so that is the only case in which the library is
still called, with the original argument; in every other case the instruction's result is the
library's result bit for bit (IEEE 754 requires a correctly rounded square root). This is the
arrangement gcc uses without `-fno-math-errno`. The cost is one `ucomisd` and one never-taken branch
per square root. `tests/hip/mathinline.c` compares values, errno, NaNs, infinities and signed zeros
with the library's.

Not done: `fmin` / `fmax` (their NaN rules need more than `minsd` / `maxsd`), the two-argument
comparison builtins (`__builtin_isgreater`, `__builtin_isunordered`, ...), `__builtin_fpclassify`,
`__builtin_isnormal`, and `floor` / `ceil` / `trunc` / `rint` (`roundsd` is SSE4.1: a job for the
target table's feature fields).

## Answers of small functions (`GPUCC_JUMPS`, on)

`if (p(m, n) && ..)` with `p` in line: each `return 0;` of `p` puts 0 into a register and jumps to the test of it. `src/gpu_ir_jumps.cuh` sends such a jump to where the test leads, over copies, extensions, tests and further jumps, as long as
constants decide them and nothing they write is read later. The first round of the optimiser did this already (`o2_thread_chunk`), but only inside one lane's thirty-second of the function, which an inlined function seldom is.
Ways through the top of a loop are left alone. SIBsim4 (`link_msps`): instructions -15% (16115 -> 13715 million; gcc -O3 13268), cycles -11 to -14% in two A/B rounds on a busy machine.
