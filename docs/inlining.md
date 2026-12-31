# Inlining of plain helper functions (hosted builds)

gpucc inlines at the source level: at a call site the callee's body tokens are parsed again with the
parameters as stack slots (`try_gen_call_inline` in `src/gpu_func_codegen.cuh`). Which functions qualify is
decided once per function by `k_classify_trivial` in `src/arch_d.cu` (class 5 in `SymRec::is_inline_asm`);
whether a given call is inlined is decided at the call site. It is on by default and off with
`-mcmodel=kernel`, `-fno-inline-small` or `GPUCC_INLINE_SMALL=0`.

## What qualifies

A function that is `static` (with or without `inline`), is called directly somewhere in its file, has a body
of at most 96 tokens, at most 8 parameters, and is not variadic. Its out-of-line copy is still compiled and
is dropped by the usual dead-function pass when nothing references it any more.

Never inlined, because the inliner would get them wrong (each has a case in `tests/hip/inline.c`):

| In the body | Why |
|---|---|
| `static` local other than a `static const` object without pointer declarator | every inlined copy would get its own state |
| `goto` | not tested inside inlined bodies |
| `__func__`, `__FUNCTION__`, `__PRETTY_FUNCTION__` | would name the caller |
| `va_start` and friends, `alloca`, `__builtin_return_address`, `__builtin_frame_address` | refer to the frame of the function itself |
| inline asm | handled by the older classes 1 and 4 |
| a call to itself | recursion |

A `static const` table is allowed; each inlined copy then has its own read-only copy of it.
`__attribute__((noinline))` and `always_inline` are not seen by the front end and have no effect.

## The call site

A call is inlined when the argument count matches, the IR buffer of the function has room, fewer than 8
bodies are nested, the callee is not one of the bodies currently being inlined (mutual recursion), and the
function stays within its budget of absorbed callee tokens: `min(4096, 256 + 4 x its own tokens)`.

## Why only small bodies

The code generator keeps the five most used locals of a function in registers and everything else in the
frame. A helper compiled on its own gets five registers for its own variables; inlined into a large function
its variables mostly live in the frame. Measured on zstd, inlining the loop-free bodies up to 96 tokens cut
the run time by a third, while also inlining the 180 to 860 token bodies (ZSTD_count, ZSTD_wildcopy,
ZSTD_decodeSequence, ZSTD_execSequence) made it slower again and doubled `.text`. For the same reason a body
over 96 tokens that contains a loop is refused even when the size limit is raised. Both limits should be
measured again once more locals get registers.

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
| `__builtin_isnan`, `__builtin_isfinite`, `__builtin_isinf`, `__builtin_isinf_sign`, `__builtin_signbit[f]` | tests on the bits of the value (type-generic: `float` stays `float`; `long double` is double precision in gpucc) |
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
