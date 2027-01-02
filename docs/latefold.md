# Late folding

What the combiner ([combiner.md](combiner.md)) leaves of extensions, constants, address arithmetic and register
copies. Code: `src/gpu_ir_latefold.cuh`. Test: `tests/hip/latefold.c`. Switches: `GPUCC_OPT2C` ([daemon.md](daemon.md)).

## Where it runs

1. **In front of the combiner**, `o2f_facts_stage`: a forward dataflow problem over the function. For every general
   register, four bits: upper half zero; sign-extended from 32 bits; below 2^16; below 2^8. A label takes what holds on every
   way into it; a jump on `cmp r,imm` adds what the comparison says about `r` on each way out, which bounds the counter
   of `for (i = 0; i < 64; i++)`. With it
   - an extension of a value that is extended already becomes a copy, and goes into the address or operand that reads it;
   - a 32-bit sum that cannot reach 2^31 becomes a 64-bit sum, and `K[i + 7]` becomes `28(K,i,4)`. (Without the bound `i + 7`
     may wrap for an `unsigned` i, and the 32-bit sum has to stay.)
2. **Inside the combiner's sweep**, `o2f_op`, at each op behind the combiner's own rewrites (table below).
3. **Behind it**, `o2f_stage`: the same sweep again, chunk boundaries moved up by half a chunk, on a liveness computed from
   nothing.

The second sweep must have a liveness of its own. A rename leaves the array short of the truth in front of its anchor;
the first version ran the new rewrites as a separate sweep on the old array and broke zlib's `deflate_slow` (a store
became `addl`, although the sum was still read behind it under its new name). For the same reason `o2f_op` never asks the array about a
register in front of its anchor: it looks at the ops in between (`O2FSpan`).

## The rewrites

| `GPUCC_OPT2C` bit | from | to |
|---|---|---|
| 0 `0x1` | extensions and sums of bounded values (step 1) | copies, 64-bit sums |
| 1 `0x2` | | the second sweep (step 3) |
| 2 `0x4` | `mov R,[m]; op R,x; mov [m],R`, R dead | `op [m],x` for add, or, and, sub, xor; 8 to 64 bits; the flags may be read afterwards when the widths agree |
| 3 `0x8` | `mov D,S; add D,x` and `x * 2, 3, 5, 9` | `lea`, 64 or 32 bits |
| 4 `0x10` | `mov D,S; op D,X`, X dead, op commutative | `op X,S`; the readers of D read X |
| 5 `0x20` | an operand register that holds a constant; `0 ^ x`; `x * 2^k` | the immediate form; `x`; a shift |
| 5 | `mov C,%ecx; shl %cl,R` on 32 bits, C not 0 (`src/gpu_ir_shiftimm.cuh`) | `shl $C,R` |
| 6 `0x40` | `x & ((1 << n) - 1)` | `bzhi` (target field `bmi2`) |
| 7 `0x80` | bytes or words loaded only to be compared | `cmp [m],r8` |
| 8 `0x100` | `setcc R; test R,R; jne` | `jcc` |
| 9 `0x200` | `n & 63` in front of a 64-bit shift by n, `n & 31` in front of a 32-bit one | the shift alone |
| 10 `0x400` | bit 2 on frame slots although the core renames them (target field `mem_renaming`) | **off**: fewer instructions on zstd, no fewer cycles |
| 11 `0x800` | `mov S,W` with W living on | the readers of S read W |
| 12 `0x1000` | | the second sweep's liveness starts from nothing (off: from the array as it is, which calls more registers live) |
| 13 `0x2000` | | step 2 (off: the rewrites run in the second sweep only) |
| 14 | `movss D1,a; subss D1,b; ...; movss D2,a; subss D2,b` (add, sub, mul, div; both precisions; a and b in memory or registers) | `movaps D2,D1` (`src/gpu_ir_fpagain.cuh`; `(x-y)*(x-y)`. Fewer instructions; kmeans' time did not change, its loop waits for the additions) |
| 15 | `mov [b + x*s + d],S; ...; mov D,[the same]`, or `op D,[the same]` (moves, extensions, compare, test, arithmetic; general and XMM registers) | the register S (`src/gpu_ir_stfwd.cuh`): `a[i] = x; s += a[i]`. Straight run, other writes in between only at the same base and index and elsewhere. Test: `tests/hip/stfwd.c` |

`x & ((1 << (n & 63)) - 1)` keeps its mask: `bzhi` takes a count of 64 to mean "all bits". A read-modify-write is only made from
two accesses known to be ordinary (`IR_FL_PLAIN`), so volatile objects keep their separate load and store.

### Part two (`GPUCC_LATE2`, `src/gpu_ir_latefold2.cuh`)

Forms that inlined helpers with constant arguments leave behind, found in zstd's row matcher. One bit each:

| bit | from | to |
|---|---|---|
| 1 | `shl X,k; mov [X + B],V`, the shift in the base | `mov [B + X*2^k],V` |
| 2 | a cut to 32, 16 or 8 bits of a value that has no more (`x >> 8 << 4`), `x & 255` in front of a byte store, `x * 1`; `64 - (n + 8)`; `31 - n` for n below 32, as in `31 - __builtin_clz(x)` | nothing; `56 - n`; `n ^ 31` |
| 4 | `x & (x - 1)`; `x > 0u`; `x >> c \| x << (-c & 31)`, also of 16 and 64 bits and to the left | `blsr` (BMI1); a test, or the flags of the operation in front; `ror` / `rol` by CL |
| 8 | `(x << c) * K` | `x * (K << c)` |
| 16 | `lea A,..; mov B,A; mov A,[A + x]` | `lea B,..; mov A,[B + x]` |

Tests: `tests/hip/latefold2.c`, `tests/hip/fuzz_latefold2.py`.

New IR ops: `IR_RMW_MR`, `IR_RMW_MI`, `IR_CMP_MR16`, `IR_CMP_MR8`, `IR_LEA32`, `IR_SHL_I32`, `IR_SHR_I32`, `IR_SAR_I32`,
`IR_IMUL_RRI32`, `IR_BZHI64`, `IR_BZHI32`. Nothing in front of the combiner creates one.

## Results

Executed instructions, billions, against the clean baseline of [progress-amd.md](progress-amd.md):

| program | before | now | change | now / gcc -O3 |
|---|---:|---:|---:|---:|
| zlib | 6.954 | 6.119 | -12.0% | 1.22 |
| Lua | 10.362 | 10.183 | -1.7% | 1.45 |
| zstd | 3.384 | 3.058 | -9.6% | 1.80 |
| mbedTLS SHA-256 | 5.434 | 4.405 | -18.9% | 1.07 |
| SQLite | 6.879 | 6.669 | -3.1% | 1.47 |

Cycles over gcc -O3, one run of `quick.py` (minimum of 3, good to 5-10% on one program), before -> now: zlib 1.47 -> 1.40,
Lua 1.40 -> 1.41, zstd 2.22 -> 2.14, SHA-256 1.30 -> 1.12, SQLite 1.59 -> 1.54; geometric mean 1.57 -> 1.49.

Compile time of sqlite3.c: the optimizer stage takes about 172 ms instead of 150, the whole compile 400 ms instead of 376 (GPU and
host time as `--profile` counts it, median of 5).

## What the excess was, and what is left

The starting guess, constants that become known after inlining, was a small part: `0 ^ x` from zstd's hash salt and a few
constant operands. The larger parts were extensions of values already extended (every `unsigned` index), index sums that
could not enter the address, copies in front of a two-operand instruction, loads and stores around one operation on a field, and
patterns that straddled a chunk boundary of the optimizer.

Left, in the order of what the profile shows:

- Frame slots: about a quarter of the instructions of zstd, SHA-256, SQLite and Lua.
- `lea table(%rip),%rcx` in front of each access to a global table **with an index**: gcc puts the address into the operand, which needs a non-PIE
  link; gpucc's objects can be linked either way. Without an index it is done: `GPUCC_RIPMEM`, below.
- A `switch` on a parameter that is constant at every call of a function too large to inline (`ZSTD_hashPtr` in
  `ZSTD_compressBlock_doubleFast`): needs a copy of the function per constant.
- `movslq` of an `int` index that lives in a register: 1.8% of zlib, part of SQLite's 2.9%. (Since then: one at the definition, `GPUCC_SXDEF`, below.)

**Sampling.** `scripts/gccstudy/mix.py` samples every N instructions, and the kernel drops samples beyond
`kernel.perf_event_max_sample_rate`. At 4 to 5 instructions per cycle a period of 250,000 is already past a limit of 63,000 per second:
the profile then covers part of the run, a different part for each compiler. Compare the total it prints with
`tests/hip/icount.c`; periods of 400,000 and more, several runs with different ones, agree to 1%.

## The address of a global in the operand (`GPUCC_RIPMEM`, on; `src/gpu_ir_ripmem.cuh`)

`lea g(%rip),%rcx ; movzwl (%rcx),%edx` becomes `movzwl g(%rip),%edx`, for loads, stores and the combiner's operations with a memory operand, immediates
included. It is the optimizer's very last step, on liveness computed there: all readers of the address (at most 4) must be such accesses in the same
straight run. The `lea` stays in the list of ops and makes no code, so whoever collects a function's symbols still finds it; the host's assemblers (inline
assembly, `-S`) emit the `lea` and the access as before. Counted in the programs of the hunt before it: 147 programs, 65,312 of 1,382,218 instructions in
the objects, more than 3% in 58 of them. Left: addresses from the GOT (`extern`), vector code, constants in `.rodata` reached by an address, an address in front of a loop
that only serves accesses in the loop. Tests: `tests/hip/globmem.c`, `tests/hip/fuzz_globmem.py`.

## The sign extension at the definition (`GPUCC_SXDEF`, on; `src/gpu_ir_sxdef.cuh`)

`in[off] ... in[off + 1] ... off += 4` with an `int off` in a register had `movslq %esi,%rax` in front of every access. The stage in front of the forward facts puts one
`movslq %esi,%rsi` behind the definition (a load becomes `movslq (m),r`, a copy `movslq a,b`, an argument gets it behind the prologue); the facts then find the extensions at the uses
needless and the combiner folds what is left of them into the addresses. **Proof:** the op is only added where nobody behind the definition reads the upper half of the register (a
backward problem over the whole function, `osx_upper` says which ops look at it). Nothing is assumed about overflow. If a use is not proven after all, it keeps its `movslq`.
**When:** in an innermost loop, if the register has more extensions than definitions that cost one (code that may be jumped over counts half); elsewhere, two extensions of
one value in straight code. A definition in an innermost loop where it does not pay stays as it is, and so do the uses it reaches.

Counted before (samples of 98 programs over the code of their innermost loops): `movslq` between registers is 2.8% of the instructions in gpucc's loops, 0.6% in gcc -O3's. Instructions, off -> on:
pifft -9.6%, AMGmk -9.2%, uudecode -9.2%, oourafft -8.8%, CoMD -5.9%, McGill chomp -5.4%, TSVC LinearDependence -4.9%, oggenc -4.2%, neural -3.1%, lame -2.1%, espresso -1.6%; fannkuch +0.3%; nothing
else above +0.1% of 35 programs. Cycles move less, 0 to -3%: a `movslq` is cheap. In SQLite's object 6633 -> 5822 of them.

Left: `out[o++]` has one extension per definition. gcc adds in 64 bits, because signed arithmetic may not overflow; that needs a mark on the addition from the front end (an
`unsigned` sum converted to `int` looks the same here), and must stay off under `-fwrapv`. Tests: `tests/hip/sxdef.c`, `tests/hip/fuzz_sxdef.py`.
