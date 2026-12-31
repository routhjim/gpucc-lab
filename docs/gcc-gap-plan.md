# Closing the gap to gcc -O3: what GCC does, what it is worth here, what ports

Question: gpucc's code is 1.6x-3.2x slower than `gcc -O3` on five programs. GCC is open source; which of its
optimisations produce that difference on *our* workloads, how do they work, and which can gpucc take over?

Short answer, with the evidence in section 1:

1. **Almost all of the gap is the part of GCC that has no switch.** With every one of the 65 switchable -O1
   optimisations turned off, GCC still keeps every scalar in a register, selects instructions by combining
   them, removes local redundancy and allocates registers by graph colouring. That bare core plus inlining
   and jump tables is at **1.24x** of -O3 on the five programs (geometric mean, executed instructions); gcc -O0
   is at 2.83x, gpucc today at **2.38x**. The remaining ~150 flags of -O1, -O2 and -O3 together are worth the
   last 24%, and no single one of them except inlining is worth more than 3% on the five programs.
2. **gpucc's extra instructions are, in this order: stack traffic, register-to-register moves, arithmetic and
   address computations that GCC folds away, and loads repeated from memory** (table 1.4). The four jobs
   running today (stack2, tidy, loop-hoist, vector) address the first class and parts of the others; by this
   study's estimate they leave the five programs near 1.9x, not 1.2x-1.5x.
3. **What ports**: of 30 GCC passes or pass groups looked at, 6 are already in gpucc in some form, 6 port
   directly as in-place passes, 8 need new infrastructure, 4 belong in the code generator, 6 are not worth
   doing here (section 2). The two pieces of infrastructure to build are front-end facts carried into the IR
   (alias class, value kind, loop depth) and the ability to insert ops (section 3).
4. **What does not port**: the last step, from about 1.3x to 1.1x, is the sum of GCC doing each of these jobs
   on values in virtual registers before any register is chosen. gpucc chooses registers while parsing. Reaching
   10% means the code generator emits virtual registers and a real allocator runs afterwards (section 4).

## 1. Ablation: which GCC optimisations matter on our workloads

### 1.1 Method

- Compiler: gcc 16.2.1 (the installed one). Flag list from `gcc -O3 -Q --help=optimizers`; every flag that
  -O3 turns on and that names an optimisation was turned off alone (`-O3 -fno-<name>`, about 130 flags), plus groups,
  parameter changes, each -O3-only flag added to -O2, flags added to and removed from -O1, and a "bare" -O1
  with all 65 switchable -O1 flags off and single flags or groups turned back on. 330 variants in all.
- Driver: `scripts/gccstudy/ablate.py` (variants in `scripts/gccstudy/variants.txt`, raw numbers in
  `scripts/gccstudy/results.csv`, tables by `scripts/gccstudy/report.py`, which also regenerates the tables of
  this file: `report.py results.csv --update docs/gcc-gap-plan.md`).
- Metric: user-mode hardware counters of the benchmark process, read with `perf_event_open`
  (`scripts/gccstudy/cnt.c`). **Executed instructions are exact**: identical builds repeat to 1 part in 100,000.
  **Cycles are the minimum of at least 3 runs**, repeated until the two lowest agree within 1.5%, on a core that
  ran nothing else of this study. The machine was shared with other jobs and a desktop session, so cycles stay
  the weaker number. Variants whose cycle count did not fit their instruction count were measured up to two
  more times and the lowest count kept (`scripts/gccstudy/remeasure.py`). What is left is shown in table 1.3:
  among builds that execute exactly as many instructions as -O3, nine in ten are within 4% of its cycle count
  on every program, with single outliers up to 20% (Lua, where code placement matters). **Read a cycle
  difference under 4% as zero, and a lone larger one on a single program with suspicion.** Wall time is not
  reported.
- Workloads: the five programs with the sources, defines and test drivers of `scripts/bench_runtime_hip.py`
  (zlib 4 MB compress+uncompress x20; zstd level 3 x60; mbedTLS SHA-256 of 64 MB; Lua `fib(35)`; SQLite
  300k-row insert plus two aggregates), two broader scripts (`tests/hip/lua_mix.lua`, `tests/hip/sqlite_mix.sql`),
  the twelve kernels of `tests/hip/loops.c` and six PolyBench/C kernels (gemm LARGE; heat-3d, lu, fdtd-2d,
  floyd-warshall, jacobi-2d MEDIUM, so that cache misses do not hide the compiler). For loops.c and PolyBench
  only the timed kernel is counted (`scripts/gccstudy/kclock.c` samples the counters at the program's own
  timer calls). "five (geo)" is the geometric mean over zlib, zstd, mbedtls, lua, sqlite.
- Only code that executes is rebuilt per variant. Files that are linked but never run in the benchmark
  (zstd's lazy/opt/ldm/mt strategies, SQLite's shell.c, mbedTLS apart from sha256.c and platform_util.c,
  PolyBench's polybench.c, the test drivers) are compiled once with gcc -O2 and shared by all variants,
  gpucc's included. Each source file is compiled separately (no LTO), as in the benchmark script.
- Every program's output is compared with the -O3 output; `!` marks a variant whose output differs
  (in this study only floating-point kernels under FMA contraction or -ffast-math).
- gpucc: the merge-next build of 2026-12-30 (commit 9867434), default options, same sources and drivers.
  Its zstd count (5.079 billion) and lua_mix count (144.0 million) equal the values in `tests/hip/perf_baseline.txt`.

Reading the tables: every cell is `instructions / cycles`.

### 1.2 Levels, the znver4 step, and where gpucc stands (ratio to gcc -O3)

<!-- gccstudy:levels -->
| variant | zlib | zstd | mbedtls | lua | lua_mix | sqlite | sqlite_mix | five (geo) | loops (geo) | PolyBench (geo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| O0 | 2.58x / 3.24x | 5.01x / 7.71x | 1.85x / 2.04x | 2.10x / 2.34x | 2.50x / 2.96x | 3.63x / 3.67x | 3.55x / 3.25x | 2.83x / 3.37x | 5.89x / 7.84x | 7.84x / 7.44x |
| O0-fp-omit | 2.58x / 3.30x | 4.50x / 6.29x | 1.84x / 1.85x | 2.08x / 2.10x | 2.32x / 2.26x | 3.54x / 3.17x | 3.46x / 2.76x | 2.75x / 3.03x | 5.89x / 7.74x | 7.84x / 7.35x |
| O1bare | 1.29x / 1.44x | 2.41x / 4.43x | 1.20x / 1.26x | 1.33x / 1.11x | 1.63x / 1.54x | 2.90x / 2.42x | 2.78x / 2.14x | 1.70x / 1.85x | 2.48x / 2.78x | 3.25x / 3.27x |
| Og | 1.22x / 1.25x | 1.46x / 1.65x | 1.17x / 1.20x | 1.15x / 0.97x | 1.34x / 1.49x | 1.20x / 1.29x | 1.24x / 1.32x | 1.23x / 1.25x | 2.37x / 2.71x | 2.99x / 3.13x |
| O1 | 1.18x / 1.25x | 1.07x / 1.09x | 1.00x / 0.96x | 1.06x / 0.96x | 1.35x / 1.45x | 1.12x / 1.18x | 1.15x / 1.19x | 1.08x / 1.08x | 1.82x / 1.70x | 1.45x / 1.86x |
| Os | 1.12x / 1.23x | 1.27x / 1.38x | 0.95x / 0.93x | 1.04x / 0.99x | 1.25x / 1.37x | 1.03x / 1.14x | 1.06x / 1.16x | 1.08x / 1.12x | 1.94x / 1.93x | 1.48x / 2.01x |
| O2 | 1.13x / 1.12x | 1.00x / 1.01x | 1.00x / 1.00x | 0.97x / 0.95x | 1.12x / 1.22x | 1.02x / 1.03x | 1.03x / 1.03x | 1.02x / 1.02x | 1.15x / 0.98x | 1.42x / 1.49x |
| O3 | 1.00x / 1.00x | 1.00x / 1.00x | 1.00x / 1.00x | 1.00x / 1.00x | 1.00x / 1.00x | 1.00x / 1.00x | 1.00x / 1.00x | 1.00x / 1.00x | 1.00x / 1.00x | 1.00x / 1.00x |
| O2-znver4 ! | 0.84x / 0.91x | 0.97x / 1.03x | 0.85x / 0.99x | 0.98x / 0.98x | 1.12x / 1.16x | 1.03x / 1.00x | 1.03x / 1.02x | 0.93x / 0.98x | 0.45x / 0.58x | 1.29x / 1.34x |
| O3-mtune-znver4 | 1.02x / 1.02x | 1.00x / 1.04x | 1.01x / 1.01x | 1.01x / 1.03x | 1.00x / 1.01x | 0.99x / 1.03x | 1.00x / 1.03x | 1.01x / 1.03x | 1.00x / 1.01x | 1.00x / 1.00x |
| O3-bmi | 0.98x / 1.02x | 1.00x / 1.05x | 0.85x / 0.96x | 1.00x / 1.00x | 1.00x / 1.02x | 1.00x / 1.03x | 1.00x / 1.03x | 0.96x / 1.01x | 1.00x / 1.00x | 1.00x / 1.00x |
| O3-avx2 ! | 0.80x / 0.89x | 1.03x / 1.03x | 0.85x / 0.95x | 1.01x / 0.95x | 1.01x / 1.00x | 1.04x / 1.04x | 1.03x / 1.06x | 0.94x / 0.97x | 0.59x / 0.66x | 0.50x / 0.68x |
| O3-x86-64-v3 ! | 0.80x / 0.91x | 1.03x / 1.05x | 0.85x / 0.95x | 1.01x / 0.98x | 1.01x / 1.01x | 1.04x / 1.08x | 1.02x / 1.04x | 0.94x / 0.99x | 0.59x / 0.66x | 0.50x / 0.68x |
| O3-x86-64-v3-nofma | 0.80x / 0.91x | 1.03x / 1.04x | 0.85x / 0.95x | 1.01x / 0.96x | 1.01x / 1.02x | 1.04x / 1.08x | 1.02x / 1.04x | 0.94x / 0.98x | 0.60x / 0.67x | 0.53x / 0.70x |
| O3-znver4 ! | 0.78x / 0.88x | 1.04x / 1.01x | 0.85x / 0.98x | 1.03x / 0.97x | 1.00x / 0.98x | 1.04x / 1.04x | 1.02x / 1.03x | 0.94x / 0.98x | 0.47x / 0.66x | 0.33x / 0.70x |
| O3-znver4-nofma | 0.78x / 0.89x | 1.04x / 1.03x | 0.85x / 0.98x | 1.03x / 1.00x | 1.01x / 1.01x | 1.04x / 1.04x | 1.02x / 1.03x | 0.94x / 0.99x | 0.48x / 0.67x | 0.35x / 0.70x |
| O3-znver4-256 ! | 0.80x / 0.89x | 1.03x / 1.03x | 0.85x / 0.98x | 1.03x / 0.98x | 1.00x / 0.98x | 1.03x / 1.05x | 1.01x / 1.05x | 0.94x / 0.99x | 0.58x / 0.68x | 0.50x / 0.75x |
| O3-znver4-512 ! | 0.78x / 0.86x | 1.04x / 0.99x | 0.85x / 0.98x | 1.03x / 0.94x | 1.00x / 0.97x | 1.04x / 1.03x | 1.02x / 1.01x | 0.94x / 0.96x | 0.47x / 0.65x | 0.33x / 0.70x |
| O3-znver4-novec ! | 1.08x / 1.12x | 1.02x / 1.01x | 0.88x / 1.00x | 1.03x / 1.06x | 1.01x / 1.00x | 1.00x / 0.99x | 1.01x / 1.01x | 1.00x / 1.03x | 1.42x / 1.53x | 1.29x / 1.33x |
| O3-znver4-novec-nofma | 1.08x / 1.13x | 1.02x / 1.02x | 0.88x / 1.00x | 1.03x / 1.09x | 1.01x / 1.00x | 1.00x / 0.98x | 1.01x / 1.01x | 1.00x / 1.04x | 1.47x / 1.57x | 1.38x / 1.42x |
| gpucc-9867434 | 2.12x / 1.65x | 2.99x / 3.10x | 2.66x / 2.80x | 2.46x / 1.87x | 2.34x / 1.95x | 1.83x / 1.74x | 1.90x / 1.64x | 2.38x / 2.16x | 3.60x / 2.90x | 6.87x / 6.77x |
| gpucc-opt2-off | 4.27x / 3.32x | 6.65x / 6.94x | 8.12x / 9.79x | 3.89x / 2.84x | 4.61x / 3.94x | 3.47x / 2.75x | 3.64x / 2.63x | 5.00x / 4.46x | 10.10x / 10.21x | 14.74x / 14.34x |
| gpucc-inline-off | 2.12x / 1.70x | 5.27x / 9.98x | 2.66x / 2.86x | 4.51x / 4.10x | 2.48x / 2.41x | 2.63x / 2.54x | 2.67x / 2.32x | 3.23x / 3.47x | 3.60x / 2.96x | 6.87x / 6.80x |
| gpucc-opt2-inline-off | 4.27x / 3.35x | 11.31x / 16.80x | 8.12x / 9.80x | 5.89x / 5.19x | 4.79x / 4.65x | 4.48x / 3.61x | 4.64x / 3.44x | 6.35x / 6.35x | 10.10x / 10.28x | 14.74x / 14.28x |
<!-- /gccstudy -->

- -O1 is within 8% of -O3 on the five programs; -O2 within 2%. The whole -O2 and -O3 machinery matters for the
  loop kernels (-O1 is 1.8x on loops.c, 1.45x on PolyBench) and for zlib (13% at -O2, from the loop vectoriser).
- `-march=znver4` is worth nothing on zstd, Lua and SQLite (within 4% either way), 12% of cycles on zlib (wider
  vectors), 15% of instructions but 2% of cycles on SHA-256 (BMI2 `rorx`), and a lot on the kernels: 0.66x the
  cycles of plain -O3 on loops.c, 0.70x on PolyBench. `-mtune=znver4` alone changes nothing measurable.
  256-bit and 512-bit vectors are level on the programs; on PolyBench 512-bit is slightly ahead (0.70x vs 0.75x).
  AVX2 alone (`-march=x86-64-v3`) gets the same 0.66x / 0.68x.
- gpucc is at 2.38x instructions / 2.16x cycles on the five programs. It is ahead of gcc -O0 on zlib, zstd and
  SQLite and **behind gcc -O0 on SHA-256 (2.66x vs 1.85x) and on Lua's fib (2.46x vs 2.10x)**.
- gpucc's own switches for scale: without opt2 it is at 5.00x, without inlining at 3.23x, without both at 6.35x.
  On the loop kernels opt2 is worth 2.8x and inlining nothing.

### 1.3 Repeatability

Three more builds with plain -O3, % difference from the reference -O3:

<!-- gccstudy:noise -->
| variant | zlib | zstd | mbedtls | lua | lua_mix | sqlite | sqlite_mix | five (geo) | loops (geo) | PolyBench (geo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| O3-rep2 | 0 / +2.4 | 0 / +3.3 | 0 / +0.2 | 0 / +1.1 | +0.1 / +2.1 | 0 / +1.6 | 0 / +1.9 | 0 / +1.7 | 0 / +0.6 | 0 / +1.3 |
| O3-rep1 | 0 / +0.1 | 0 / -0.4 | 0 / +0.2 | 0 / +0.8 | 0 / +0.1 | 0 / -0.3 | 0 / +0.4 | 0 / +0.1 | 0 / +0.2 | 0 / -0.2 |
| O3-rep3 | 0 / +1.7 | 0 / +0.9 | 0 / 0 | 0 / +0.9 | +0.1 / +1.6 | 0 / +0.7 | 0 / +1.7 | 0 / +0.9 | 0 / +0.3 | 0 / +0.2 |
<!-- /gccstudy -->

Cycle count relative to the reference -O3 for all builds that execute the same number of instructions as it
on that workload (within 2 in 100,000; mostly flags that did not change the hot code at all). The reference
was measured more often than the others, which is why the medians sit slightly above zero:

<!-- gccstudy:floor -->
| workload | builds | median | 90th percentile | maximum |
|---|---:|---:|---:|---:|
| zlib | 100 | +2.0 | +2.6 | +4.1 |
| zstd | 87 | +1.5 | +3.8 | +5.1 |
| mbedtls | 145 | +0.1 | +0.6 | +1.5 |
| lua | 114 | +1.3 | +3.1 | +20.5 |
| lua_mix | 9 | +2.2 | +4.3 | +4.3 |
| sqlite | 48 | +0.7 | +2.9 | +4.9 |
| sqlite_mix | 44 | +1.7 | +2.7 | +4.8 |
| loops:sum_u32 | 183 | 0 | +0.8 | +31.9 |
| loops:dot_i32 | 258 | +0.3 | +5.2 | +11.1 |
| loops:saxpy_f32 | 157 | 0 | +0.1 | +0.2 |
| loops:dot_f64 | 184 | +0.6 | +1.1 | +100.7 |
| loops:matmul_f64 | 130 | +0.2 | +1.0 | +2.2 |
| loops:stencil_f32 | 154 | +0.5 | +2.2 | +5.7 |
| loops:histogram | 274 | +2.1 | +3.1 | +4.6 |
| loops:prefix_sum | 273 | +2.2 | +38.7 | +82.0 |
| loops:xorshift_mix | 275 | 0 | +0.2 | +1.4 |
| loops:count_if | 180 | +0.1 | +0.3 | +1.1 |
| loops:byte_scale | 154 | +0.1 | +0.5 | +0.8 |
| loops:nbody_f64 | 173 | +0.1 | +2.1 | +8.0 |
| pb:gemm | 151 | +1.7 | +4.4 | +6.7 |
| pb:heat-3d | 153 | +0.7 | +1.8 | +2.7 |
| pb:lu | 139 | -0.1 | +0.3 | +0.7 |
| pb:fdtd-2d | 134 | +1.5 | +2.5 | +4.3 |
| pb:floyd-warshall | 147 | +0.2 | +0.5 | +3.6 |
| pb:jacobi-2d | 151 | +0.6 | +1.3 | +4.7 |
<!-- /gccstudy -->

### 1.4 Where gpucc's extra instructions are

`scripts/gccstudy/isamp.c` samples the instruction pointer every 500,009 executed instructions;
`scripts/gccstudy/mix.py` spreads each sample over the basic block it fell in and classifies the instructions
(raw tables: `scripts/gccstudy/mix-results.md`). The table gives gpucc's excess over gcc -O3 and over gcc -O1 per
class, in percent of gcc -O3's total instruction count: `+82 / +79` in the zstd column of the first row means
gpucc executes more stack moves than gcc -O3 by 82% of everything gcc -O3 executes.

| class (excess vs -O3 / vs -O1) | zlib | zstd | mbedtls | lua | lua_mix | sqlite | sqlite_mix |
|---|---:|---:|---:|---:|---:|---:|---:|
| stack: mov to/from the frame, push, pop | +14 / +13 | +82 / +79 | +30 / +55 | +42 / +34 | +29 / +11 | +29 / +26 | +31 / +27 |
| regmove: register-to-register mov | +39 / +36 | +41 / +40 | +28 / +25 | +18 / +19 | +19 / +11 | +6 / +6 | +8 / +8 |
| arith: add, shift, logic, imul, mov-immediate | +18 / +12 | +21 / +21 | +67 / +54 | +29 / +28 | +15 / +13 | +11 / +12 | +14 / +13 |
| load/store through a pointer or global | +33 / +15 | +25 / +28 | +23 / +14 | +24 / +25 | +5 / -2 | +7 / +8 | +9 / +10 |
| lea | +8 / +8 | +18 / +19 | +22 / +24 | +4 / +6 | +15 / +15 | +6 / +4 | +5 / +4 |
| cmp, test, setcc, cmov | +9 / +2 | +1 / +1 | +1 / -1 | +12 / +10 | +10 / +13 | +5 / +2 | +5 / +2 |
| branch | +9 / +5 | +2 / 0 | +1 / -1 | +14 / +14 | -2 / +3 | +3 / +2 | +4 / +3 |
| extend: movzx/movsx between registers | +5 / +5 | +4 / +1 | 0 / 0 | +3 / +2 | +15 / +11 | +8 / +5 | +8 / +5 |
| call/ret | 0 / 0 | +8 / +7 | -1 / 0 | 0 / 0 | +19 / +15 | +6 / +3 | +5 / +2 |
| vector/fp (gcc vectorised, gpucc did not) | -20 / 0 | -5 / -4 | -5 / 0 | 0 / 0 | 0 / 0 | -1 / -2 | -1 / -2 |
| other (libc, memory-operand arithmetic) | -4 / -3 | +1 / -1 | 0 / -3 | +1 / +1 | +7 / +6 | +3 / +5 | +1 / +1 |
| **all** | +112 / +94 | +199 / +192 | +166 / +166 | +146 / +140 | +132 / +98 | +83 / +71 | +90 / +74 |

What the classes mean in gpucc's output (seen in the disassembly of `mbedtls_internal_sha256_process`,
`luaV_execute` and small test functions):

- **stack**: locals beyond the allocator's 32 most-used slots, elements of local arrays and structs, values live
  across calls, and expression temporaries that are still pushed and popped (191 push/pop remain in the 2,070
  instructions of the SHA-256 compression function; the same slot is loaded five times within ten instructions).
- **regmove**: the code generator computes every result in RAX and moves it to where it is needed
  (`mov %rax,%r10` after each subexpression, `mov %eax,%eax` after 32-bit operations, argument shuffles).
- **arith and lea**: constant expressions computed at run time (Lua's `MASK1(8,0)`, written
  `~((~(Instruction)0) << 8)`, costs four instructions in every operand decode: `xor; not; shl; not`),
  `imul $16` and `imul $2` for scaling, index arithmetic that is not folded into the addressing mode,
  `sete; movzbl; test; sete; movzbl; test; je` for `!(a == b)`, rotates written with 64-bit shifts that the
  rotate pass does not recognise, a frame set up and torn down in every leaf function.
- **load/store**: the same field or array element loaded again in the next statement, because nothing
  remembers a value loaded through a pointer.

### 1.5 The -O1 core: what GCC does when everything switchable is off (ratio to gcc -O3)

`O1bare` is -O1 with all 65 switchable optimisation flags negated. What still runs: conversion of non-address-taken
locals to SSA names and back, expression expansion, jump cleanup, the local RTL CSE pass, the instruction
combiner, the IRA/LRA register allocator, post-reload cleanup. `jt` = jump tables, `gbp` = static branch
probabilities and block reordering, `ssa-core` = CCP, copy propagation, forward propagation, FRE, DCE, DOM, TER,
variable coalescing, `rtl` = RTL forward propagation, DCE, DSE, register copy propagation, compare elimination,
frame-pointer omission, shrink-wrapping, if-conversion, `loops` = loop header copying, invariant motion, IV
optimisation.

<!-- gccstudy:bare -->
| variant | zlib | zstd | mbedtls | lua | lua_mix | sqlite | sqlite_mix | five (geo) | loops (geo) | PolyBench (geo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| O0 | 2.58x / 3.24x | 5.01x / 7.71x | 1.85x / 2.04x | 2.10x / 2.34x | 2.50x / 2.96x | 3.63x / 3.67x | 3.55x / 3.25x | 2.83x / 3.37x | 5.89x / 7.84x | 7.84x / 7.44x |
| O1bare | 1.29x / 1.44x | 2.41x / 4.43x | 1.20x / 1.26x | 1.33x / 1.11x | 1.63x / 1.54x | 2.90x / 2.42x | 2.78x / 2.14x | 1.70x / 1.85x | 2.48x / 2.78x | 3.25x / 3.27x |
| O1bare+jump-tables | 1.29x / 1.44x | 2.41x / 4.28x | 1.20x / 1.26x | 1.33x / 1.11x | 1.62x / 1.56x | 1.30x / 1.39x | 1.34x / 1.38x | 1.45x / 1.64x | 2.48x / 2.79x | 3.25x / 3.27x |
| O1bare+inline | 1.29x / 1.45x | 1.35x / 1.50x | 1.20x / 1.26x | 1.23x / 1.03x | 1.61x / 1.57x | 2.90x / 2.43x | 2.78x / 2.15x | 1.50x / 1.47x | 2.48x / 2.79x | 3.25x / 3.27x |
| O1bare+inline+jt | 1.29x / 1.47x | 1.27x / 1.37x | 1.20x / 1.26x | 1.23x / 1.06x | 1.60x / 1.54x | 1.24x / 1.31x | 1.28x / 1.30x | 1.24x / 1.29x | 2.77x / 3.31x | 3.21x / 3.26x |
| O1bare+inline+jt+gbp | 1.30x / 1.32x | 1.27x / 1.26x | 1.20x / 1.26x | 1.22x / 1.03x | 1.56x / 1.52x | 1.22x / 1.21x | 1.26x / 1.22x | 1.24x / 1.21x | 2.43x / 2.75x | 3.04x / 3.19x |
| O1bare+ssa-core | 1.21x / 1.42x | 2.40x / 4.32x | 1.17x / 1.22x | 1.25x / 1.07x | 1.58x / 1.55x | 2.13x / 1.88x | 2.08x / 1.73x | 1.55x / 1.72x | 2.33x / 2.70x | 3.32x / 3.37x |
| O1bare+ssa-core+inline | 1.21x / 1.49x | 1.15x / 1.17x | 1.17x / 1.22x | 1.15x / 1.02x | 1.57x / 1.52x | 2.06x / 1.82x | 2.02x / 1.67x | 1.31x / 1.32x | 2.75x / 3.16x | 3.28x / 3.39x |
| O1bare+ssa-core+inline+jt+gbp | 1.22x / 1.20x | 1.16x / 1.09x | 1.17x / 1.24x | 1.13x / 1.01x | 1.53x / 1.54x | 1.22x / 1.23x | 1.26x / 1.23x | 1.18x / 1.15x | 2.38x / 2.48x | 3.09x / 3.27x |
| O1bare+ssa-core+inline+jt+gbp+rtl | 1.23x / 1.27x | 1.13x / 1.15x | 1.08x / 1.14x | 1.09x / 0.91x | 1.41x / 1.49x | 1.14x / 1.20x | 1.17x / 1.20x | 1.13x / 1.13x | 2.36x / 2.02x | 3.00x / 3.22x |
| O1bare+loops | 1.23x / 1.39x | 2.36x / 4.24x | 1.05x / 1.04x | 1.33x / 1.11x | 1.62x / 1.54x | 2.90x / 2.41x | 2.78x / 2.15x | 1.64x / 1.75x | 1.77x / 2.31x | 1.65x / 2.40x |
| Og | 1.22x / 1.25x | 1.46x / 1.65x | 1.17x / 1.20x | 1.15x / 0.97x | 1.34x / 1.49x | 1.20x / 1.29x | 1.24x / 1.32x | 1.23x / 1.25x | 2.37x / 2.71x | 2.99x / 3.13x |
| O1 | 1.18x / 1.25x | 1.07x / 1.09x | 1.00x / 0.96x | 1.06x / 0.96x | 1.35x / 1.45x | 1.12x / 1.18x | 1.15x / 1.19x | 1.08x / 1.08x | 1.82x / 1.70x | 1.45x / 1.86x |
| O2 | 1.13x / 1.12x | 1.00x / 1.01x | 1.00x / 1.00x | 0.97x / 0.95x | 1.12x / 1.22x | 1.02x / 1.03x | 1.03x / 1.03x | 1.02x / 1.02x | 1.15x / 0.98x | 1.42x / 1.49x |
| O3 | 1.00x / 1.00x | 1.00x / 1.00x | 1.00x / 1.00x | 1.00x / 1.00x | 1.00x / 1.00x | 1.00x / 1.00x | 1.00x / 1.00x | 1.00x / 1.00x | 1.00x / 1.00x | 1.00x / 1.00x |
| gpucc-9867434 | 2.12x / 1.65x | 2.99x / 3.10x | 2.66x / 2.80x | 2.46x / 1.87x | 2.34x / 1.95x | 1.83x / 1.74x | 1.90x / 1.64x | 2.38x / 2.16x | 3.60x / 2.90x | 6.87x / 6.77x |
| gpucc-opt2-off | 4.27x / 3.32x | 6.65x / 6.94x | 8.12x / 9.79x | 3.89x / 2.84x | 4.61x / 3.94x | 3.47x / 2.75x | 3.64x / 2.63x | 5.00x / 4.46x | 10.10x / 10.21x | 14.74x / 14.34x |
| gpucc-inline-off | 2.12x / 1.70x | 5.27x / 9.98x | 2.66x / 2.86x | 4.51x / 4.10x | 2.48x / 2.41x | 2.63x / 2.54x | 2.67x / 2.32x | 3.23x / 3.47x | 3.60x / 2.96x | 6.87x / 6.80x |
| gpucc-opt2-inline-off | 4.27x / 3.35x | 11.31x / 16.80x | 8.12x / 9.80x | 5.89x / 5.19x | 4.79x / 4.65x | 4.48x / 3.61x | 4.64x / 3.44x | 6.35x / 6.35x | 10.10x / 10.28x | 14.74x / 14.28x |
<!-- /gccstudy -->

- From -O0 (2.83x) the unswitchable core alone reaches 1.70x, and that figure is inflated by two artefacts of
  switching things off: zstd without any inlining (2.41x) and SQLite's opcode switch compiled as a compare chain
  (2.90x; jump tables **or** branch probabilities bring it to 1.3x-1.4x). With inlining and jump tables back:
  **1.24x / 1.26x**.
- The whole SSA scalar optimiser on top of that is worth 5% (1.24x to 1.18x), the RTL cleanups another 4%, the
  rest of -O1 another 5%, -O2 6%, -O3 2%.
- gpucc (2.38x) is between -O0 and the bare core. The distance from gpucc to the bare core is the stack, regmove,
  arith and load classes of table 1.4.

Bare -O1 plus one flag, % change against bare -O1:

<!-- gccstudy:bareplus -->
| variant | zlib | zstd | mbedtls | lua | lua_mix | sqlite | sqlite_mix | five (geo) | loops (geo) | PolyBench (geo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| O1bare+ssa-core+inline+jt+gbp+rtl | -4.2 / -12.0 | -53.2 / -74.0 | -9.6 / -9.6 | -18.2 / -17.8 | -13.4 / -3.2 | -60.8 / -50.7 | -58.1 / -44.0 | -33.5 / -39.1 | -4.9 / -27.4 | -7.5 / -1.5 |
| O1bare+ssa-core+inline+jt+gbp | -5.4 / -17.0 | -52.1 / -75.5 | -2.5 / -1.6 | -15.5 / -9.5 | -6.1 / +0.5 | -57.9 / -49.3 | -54.8 / -42.6 | -30.9 / -38.0 | -4.0 / -11.1 | -4.8 / +0.1 |
| O1bare+inline+jt+gbp | +1.3 / -8.5 | -47.4 / -71.6 | 0 / +0.5 | -8.6 / -7.0 | -4.1 / -1.1 | -57.9 / -50.1 | -54.6 / -42.9 | -27.2 / -34.4 | -2.1 / -1.1 | -6.3 / -2.4 |
| O1bare+inline+jt | 0 / +1.7 | -47.5 / -69.0 | 0 / +0.4 | -7.4 / -4.5 | -1.8 / +0.3 | -57.4 / -45.8 | -54.1 / -39.4 | -27.0 / -30.4 | +11.6 / +18.9 | -1.2 / -0.4 |
| O1bare+ssa-core+inline | -6.2 / +3.0 | -52.2 / -73.7 | -2.6 / -3.0 | -13.8 / -8.2 | -3.4 / -1.0 | -28.9 / -24.7 | -27.5 / -22.3 | -23.2 / -28.9 | +10.7 / +13.6 | +1.0 / +3.7 |
| O1bare+jump-tables | 0 / -0.3 | 0 / -3.5 | 0 / -0.1 | 0 / -0.6 | -0.3 / +1.4 | -55.1 / -42.7 | -51.8 / -35.6 | -14.8 / -11.4 | 0 / +0.2 | 0 / -0.1 |
| O1bare+guess-branch-probability | 0 / -0.3 | +0.6 / -3.4 | 0 / +0.2 | -0.3 / -0.8 | -1.5 / +3.7 | -52.1 / -41.3 | -48.7 / -34.3 | -13.6 / -10.9 | 0 / -0.6 | -0.7 / +6.7 |
| O1bare+inline | 0 / +0.2 | -43.8 / -66.2 | 0 / 0 | -7.4 / -7.0 | -1.0 / +2.3 | 0 / +0.4 | 0 / +0.3 | -12.2 / -20.6 | 0 / +0.1 | 0 / 0 |
| O1bare+ssa-core | -6.2 / -1.8 | -0.6 / -2.5 | -2.6 / -3.0 | -6.1 / -3.9 | -2.8 / +0.9 | -26.7 / -22.6 | -25.3 / -19.3 | -9.0 / -7.1 | -6.2 / -2.8 | +2.2 / +3.1 |
| O1bare+tree-dominator-opts | -0.6 / +0.4 | +1.3 / -1.0 | -0.4 / -2.0 | +2.1 / +0.4 | -2.1 / -0.1 | -26.1 / -22.9 | -24.4 / -19.3 | -5.4 / -5.5 | -4.0 / -2.4 | -1.9 / -2.2 |
| O1bare+tree-ter | -5.2 / +3.1 | -2.8 / -3.1 | -4.5 / -3.7 | -8.5 / -1.6 | -2.1 / -0.1 | -0.8 / 0 | -0.9 / -0.2 | -4.4 / -1.1 | -8.3 / -7.9 | -0.5 / +0.1 |
| O1bare+loops | -4.2 / -3.8 | -2.3 / -4.5 | -12.6 / -17.4 | 0 / -0.4 | -0.4 / 0 | -0.2 / -0.7 | -0.1 / +0.1 | -4.0 / -5.6 | -28.7 / -16.9 | -49.0 / -26.6 |
| O1bare+compare-elim | -1.3 / +45.3 | 0 / +25.7 | 0 / +55.7 | -0.3 / +70.8 | -0.4 / +53.8 | -13.0 / -4.1 | -12.2 / -3.0 | -3.1 / +36.0 | 0 / +0.3 | 0 / -0.1 |
| O1bare+dce | -1.3 / -0.9 | -1.6 / -2.0 | -0.4 / -0.3 | -8.5 / -1.5 | -1.8 / +3.3 | -0.5 / +0.2 | -0.6 / -0.2 | -2.5 / -0.9 | -3.1 / -1.2 | -2.7 / -2.6 |
| O1bare+omit-frame-pointer | 0 / +4.8 | -6.9 / -2.7 | +1.3 / -3.5 | -3.5 / -2.6 | -8.8 / +0.1 | -2.1 / -0.8 | -2.2 / -1.8 | -2.3 / -1.0 | 0 / +0.1 | 0 / +1.1 |
| O1bare+forward-propagate | 0 / -0.2 | -0.2 / -1.8 | -1.0 / -4.8 | -6.9 / -3.0 | -0.8 / +1.2 | -0.3 / -0.3 | -0.3 / -0.5 | -1.7 / -2.0 | -3.1 / -1.4 | 0 / -0.2 |
| O1bare+tree-forwprop | -2.0 / -2.4 | +0.3 / -1.7 | 0 / -0.1 | -2.7 / +1.6 | -2.2 / +1.4 | -0.1 / +2.0 | -0.2 / +1.7 | -0.9 / -0.1 | 0 / +0.6 | +2.1 / +2.5 |
| O1bare+dse | 0 / +4.2 | -0.1 / -0.5 | -3.5 / -6.3 | 0 / -0.6 | 0 / +1.3 | 0 / +0.4 | 0 / 0 | -0.7 / -0.6 | 0 / +0.6 | 0 / +0.1 |
| O1bare+cprop-registers | -1.3 / -0.6 | -0.5 / -4.6 | -0.6 / -0.8 | -0.3 / -0.5 | -3.1 / -2.7 | -0.3 / -1.5 | -0.3 / -0.3 | -0.6 / -1.6 | 0 / +0.4 | -0.6 / -0.4 |
| O1bare+tree-ch | 0 / -0.1 | -0.6 / -2.8 | -0.3 / +0.1 | -1.6 / -0.8 | 0 / +2.8 | -0.3 / -1.1 | -0.2 / -0.5 | -0.6 / -0.9 | -0.1 / -0.4 | -4.5 / -2.0 |
| O1bare+shrink-wrap | 0 / +0.8 | -0.6 / -3.8 | 0 / -0.1 | 0 / -0.4 | -1.6 / +2.1 | -1.2 / +0.1 | -1.1 / -0.6 | -0.4 / -0.7 | 0 / +0.3 | 0 / +1.3 |
| O1bare+tree-coalesce-vars | -1.7 / -0.6 | -0.8 / +0.5 | 0 / -3.1 | +0.8 / +0.6 | +0.7 / +1.1 | 0 / +2.6 | -0.1 / +0.6 | -0.4 / 0 | 0 / 0 | 0 / -0.1 |
| O1bare+reorder-blocks | +0.4 / +0.5 | +0.4 / -1.2 | +0.8 / +0.4 | -2.7 / -1.2 | -2.4 / -1.9 | 0 / +0.8 | +0.1 / +0.7 | -0.2 / -0.2 | +8.6 / +18.9 | -4.7 / -1.2 |
| O1bare+tree-loop-optimize | 0 / +5.0 | -0.5 / -2.1 | 0 / -0.1 | 0 / +0.8 | -0.1 / -0.7 | 0 / 0 | 0 / -0.9 | -0.1 / +0.7 | 0 / +0.3 | 0 / -0.1 |
| O1bare+tree-dce | 0 / +4.3 | -0.3 / +1.4 | 0 / 0 | 0 / -0.9 | +0.1 / +1.7 | 0 / -0.1 | -0.1 / +0.3 | -0.1 / +0.9 | 0 / +0.4 | 0 / 0 |
| O1bare+tree-dse | 0 / +1.0 | -0.3 / -1.5 | 0 / 0 | 0 / +0.4 | +0.1 / +1.3 | 0 / +1.0 | 0 / -0.4 | -0.1 / +0.2 | 0 / +0.2 | 0 / 0 |
| O1bare+tree-sra | 0 / +4.4 | -0.2 / -0.9 | 0 / -0.1 | 0 / -0.6 | 0 / +1.4 | 0 / +1.0 | -0.1 / -0.3 | 0 / +0.7 | 0 / +0.2 | 0 / -0.1 |
| O1bare+ssa-phiopt | 0 / +0.4 | -0.1 / -1.9 | 0 / 0 | 0 / -0.7 | +0.1 / -0.1 | 0 / -0.6 | 0 / -0.9 | 0 / -0.6 | -0.3 / -10.7 | 0 / 0 |
| O1bare+tree-ccp | 0 / +4.9 | +0.1 / -2.7 | 0 / 0 | 0 / +0.1 | 0 / +1.1 | -0.2 / 0 | -0.1 / -0.2 | 0 / +0.4 | 0 / +0.3 | 0 / -0.1 |
| O1bare+tree-fre | -1.5 / +2.2 | +1.3 / -1.6 | -0.4 / -1.9 | -0.2 / -1.5 | -3.0 / -1.6 | +0.8 / +0.7 | +0.7 / +1.2 | 0 / -0.5 | -2.0 / -6.3 | -3.1 / -3.9 |
| O1bare+defer-pop | 0 / -0.2 | 0 / -4.1 | 0 / -0.1 | 0 / +0.2 | 0 / +0.9 | 0 / -0.4 | 0 / 0 | 0 / -0.9 | 0 / +0.4 | 0 / -0.1 |
| O1bare+combine-stack-adjustments | 0 / -0.5 | 0 / -2.7 | 0 / -0.3 | 0 / +0.5 | +0.1 / +0.4 | 0 / +0.2 | 0 / -0.3 | 0 / -0.6 | 0 / 0 | 0 / 0 |
| O1bare+ivopts | 0 / +1.0 | 0 / +0.9 | 0 / -0.1 | 0 / -0.2 | 0 / -0.6 | 0 / +0.2 | 0 / 0 | 0 / +0.3 | 0 / +0.4 | 0 / -0.1 |
| O1bare+tree-copy-prop | 0 / +0.2 | 0 / -0.2 | 0 / 0 | 0 / 0 | +0.1 / -0.3 | 0 / -0.1 | 0 / +0.1 | 0 / 0 | 0 / +0.5 | 0 / 0 |
| O1bare+tree-bit-ccp | 0 / +1.5 | 0 / -0.3 | 0 / 0 | 0 / -0.1 | 0 / +1.2 | 0 / -0.2 | 0 / +0.1 | 0 / +0.2 | 0 / +0.4 | 0 / +9.5 |
| O1bare+tree-slsr | 0 / +0.6 | +0.1 / -3.0 | 0 / -0.2 | 0 / +0.9 | -0.1 / -0.3 | 0 / +0.9 | 0 / +0.3 | 0 / -0.2 | -3.0 / -2.2 | -2.1 / 0 |
| O1bare+tree-loop-im | 0 / -0.1 | 0 / -0.9 | 0 / +0.7 | 0 / +0.9 | 0 / -0.1 | +0.1 / +1.0 | 0 / +0.5 | 0 / +0.3 | -3.4 / -5.1 | -25.8 / -18.9 |
| O1bare+tree-sink | 0 / -0.6 | +0.1 / -4.8 | 0 / -0.3 | +0.6 / -0.2 | -0.3 / +2.8 | +0.1 / +0.1 | +0.1 / -0.9 | +0.2 / -1.2 | 0 / +0.5 | 0 / 0 |
| O1bare+move-loop-invariants | 0 / -0.4 | 0 / -3.1 | 0 / 0 | +0.6 / -0.4 | -0.1 / -0.2 | +0.2 / +1.1 | +0.1 / -0.3 | +0.2 / -0.6 | -5.6 / -0.5 | -31.0 / -11.6 |
| O1bare+tree-pta | +1.7 / +1.6 | +0.2 / -3.0 | 0 / -0.1 | +1.1 / +0.4 | 0 / -0.2 | 0 / +0.9 | 0 / +0.8 | +0.6 / -0.1 | 0 / +0.4 | 0 / 0 |
| O1bare+tree-reassoc | 0 / +5.1 | +0.4 / -1.9 | +2.9 / -1.8 | 0 / +1.0 | +0.1 / -1.1 | +0.2 / -0.6 | +0.2 / -0.7 | +0.7 / +0.3 | 0 / +0.2 | 0 / 0 |
| O1bare+if-conversion | +6.5 / -5.0 | -0.1 / -3.8 | 0 / 0 | 0 / -1.1 | +1.7 / +1.8 | +0.5 / -1.0 | +0.3 / -0.6 | +1.3 / -2.2 | +2.7 / -13.7 | 0 / -0.1 |
<!-- /gccstudy -->

### 1.6 Leave-one-out at -O3 (% change when one flag is turned off)

Sorted by the largest slowdown on any column. Only flags that move some column by more than 1% are listed.

<!-- gccstudy:loo -->
| variant | zlib | zstd | mbedtls | lua | lua_mix | sqlite | sqlite_mix | five (geo) | loops (geo) | PolyBench (geo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -fno-inline | 0 / +2.9 | +54.2 / +190.6 | 0 / +0.6 | +0.6 / +2.9 | +12.8 / +28.0 | +10.7 / +17.3 | +11.6 / +14.0 | +11.4 / +29.4 | -72.1 / -73.4 | 0 / +1.8 |
| -fno-tree-loop-optimize | +9.5 / +13.9 | +2.3 / +2.7 | +6.0 / +6.0 | -0.4 / -0.2 | +0.5 / -0.3 | +1.0 / +4.4 | +1.7 / +2.2 | +3.6 / +5.3 | +112.4 / +77.2 | +73.8 / +53.8 |
| -fno-tree-ch | -0.2 / +0.1 | +2.8 / +2.6 | +3.4 / +1.4 | +0.6 / +19.8 | +0.5 / +0.1 | +1.0 / -1.1 | +1.5 / -1.0 | +1.5 / +4.3 | +86.3 / +61.9 | +43.3 / +71.5 |
| -fno-tree-loop-vectorize | +9.3 / +15.4 | +1.9 / +5.5 | +2.8 / +1.5 | 0 / -0.6 | +0.1 / +2.7 | +0.2 / +2.3 | +0.9 / +5.1 | +2.8 / +4.6 | +50.1 / +60.1 | +41.8 / +48.2 |
| -fno-tree-vectorize | +9.1 / +14.6 | +1.9 / +2.6 | +2.8 / +0.8 | 0 / -0.5 | +0.2 / +1.3 | -0.1 / -1.8 | +0.7 / -0.2 | +2.7 / +3.0 | +50.6 / +59.7 | +41.8 / +47.4 |
| -fno-ivopts | -0.7 / +0.3 | +0.5 / +3.3 | +2.8 / +4.8 | +0.9 / +3.6 | +0.7 / +1.5 | +0.6 / -1.6 | +0.5 / -1.3 | +0.8 / +2.1 | +16.3 / +10.3 | +32.0 / +14.4 |
| -fno-inline-small-functions | 0 / +0.5 | +0.2 / +0.1 | 0 / 0 | -2.6 / -0.2 | +11.9 / +29.6 | +6.3 / +6.0 | +7.5 / +7.1 | +0.8 / +1.3 | 0 / +0.2 | 0 / +0.3 |
| -fno-inline-functions | 0 / +2.5 | -1.4 / +2.3 | 0 / +0.7 | -2.6 / -4.8 | +8.8 / +28.8 | +3.2 / +3.7 | +3.6 / +3.6 | -0.2 / +0.8 | 0 / +0.7 | 0 / +1.2 |
| -fno-peephole2 | 0 / +0.6 | -0.3 / +0.5 | 0 / +0.2 | +2.8 / +21.5 | +0.3 / 0 | -0.6 / +0.2 | -0.5 / +0.1 | +0.4 / +4.3 | 0 / +0.3 | -0.1 / 0 |
| -fno-optimize-sibling-calls | 0 / +1.1 | 0 / -0.5 | +0.1 / -0.1 | 0 / +20.5 | +1.5 / +0.1 | +0.5 / 0 | +0.8 / +0.6 | +0.1 / +3.9 | 0 / +0.2 | 0 / +0.2 |
| -fno-strict-aliasing | +1.7 / +17.1 | +0.2 / +1.5 | 0 / +0.2 | -0.9 / +6.2 | +0.3 / +4.1 | -0.1 / -0.6 | 0 / +0.7 | +0.2 / +4.7 | 0 / 0 | 0 / +0.1 |
| -fno-math-errno | 0 / +0.9 | 0 / +1.1 | 0 / 0 | 0 / +15.8 | 0 / +2.7 | 0 / +0.6 | 0 / -0.3 | 0 / +3.5 | 0 / 0 | 0 / 0 |
| -fno-ipa-sra | 0 / +0.3 | 0 / -0.3 | 0 / -0.4 | 0 / +14.0 | -0.5 / -0.6 | +0.1 / +0.7 | +0.1 / -0.2 | 0 / +2.7 | 0 / +0.1 | 0 / +0.3 |
| -fno-predictive-commoning | 0 / +0.5 | 0 / -0.1 | -5.9 / -5.1 | 0 / +2.0 | 0 / +1.7 | 0 / -0.2 | 0 / +0.4 | -1.2 / -0.6 | +3.3 / +12.0 | 0 / +0.4 |
| -fno-forward-propagate | +0.8 / +0.1 | -2.1 / -0.7 | +0.2 / +0.2 | 0 / +11.3 | 0 / +0.2 | +0.2 / -1.8 | +0.3 / -0.2 | -0.2 / +1.7 | 0 / +0.3 | 0 / -0.2 |
| -fno-cse-follow-jumps | +0.2 / -0.5 | +0.2 / +0.2 | 0 / -0.4 | 0 / +11.3 | +0.2 / +0.7 | 0 / -0.6 | +0.1 / -0.5 | +0.1 / +1.9 | 0 / +0.2 | 0 / -0.2 |
| -fno-guess-branch-probability | +2.1 / +2.1 | +2.7 / +10.2 | +3.4 / +1.3 | +2.8 / -6.0 | +7.6 / +0.5 | +2.9 / +6.0 | +3.1 / +4.2 | +2.8 / +2.6 | +1.1 / +4.9 | -0.2 / +8.4 |
| -fno-shrink-wrap-separate | 0 / +1.6 | +0.2 / +0.5 | 0 / +0.3 | +1.3 / +10.0 | +5.2 / +0.8 | +0.9 / -0.8 | +0.8 / -0.9 | +0.5 / +2.2 | 0 / +0.3 | 0 / -0.1 |
| -fno-tree-forwprop | 0 / +1.7 | -1.6 / +0.5 | +0.1 / +0.3 | +1.3 / +9.3 | -0.5 / -1.1 | +0.2 / -1.0 | +0.3 / -1.3 | 0 / +2.1 | 0 / 0 | 0 / +0.2 |
| -fno-tree-sra | 0 / +0.5 | -0.3 / +9.1 | 0 / +0.1 | 0 / +2.0 | +0.1 / +1.9 | -0.1 / -1.0 | -0.1 / -0.7 | -0.1 / +2.1 | 0 / +0.3 | 0 / +0.1 |
| -fno-move-loop-stores | 0 / +2.0 | 0 / +1.0 | +0.7 / -1.2 | -0.4 / +1.0 | -0.2 / +4.2 | -0.1 / -1.0 | +0.7 / +0.8 | 0 / +0.4 | +8.9 / +6.5 | 0 / +1.1 |
| -fno-tree-loop-im | 0 / +2.1 | 0 / +1.2 | +0.7 / -2.1 | -0.4 / +0.4 | -0.3 / +3.1 | -0.1 / +1.2 | +0.6 / +2.6 | 0 / +0.6 | +8.9 / +6.5 | 0 / +1.7 |
| -fno-tree-fre | -0.2 / +1.2 | +0.2 / +8.8 | +0.2 / +1.5 | -0.6 / +7.8 | 0 / +0.9 | -0.2 / -1.7 | -0.5 / +0.1 | -0.1 / +3.4 | 0 / +0.3 | 0 / +0.4 |
| -fno-ira-share-spill-slots | 0 / +1.1 | 0 / -0.1 | 0 / -0.1 | 0 / +8.0 | +0.2 / +3.6 | +0.1 / +1.3 | +0.1 / +2.6 | 0 / +2.0 | 0 / +0.4 | 0 / +0.4 |
| -fno-ree | +1.7 / +1.1 | +2.2 / +0.4 | 0 / -0.3 | 0 / +7.4 | +0.3 / +0.2 | +1.0 / +0.9 | +1.2 / -0.6 | +1.0 / +1.9 | 0 / +0.1 | 0 / +0.2 |
| -fno-tree-dce | +1.7 / +0.3 | +0.2 / +2.4 | -0.6 / +0.7 | -0.9 / +7.0 | 0 / -0.4 | +0.2 / -1.7 | +0.2 / -1.0 | +0.1 / +1.7 | +0.6 / +0.1 | -0.1 / -0.9 |
| -fno-tree-pre | -3.3 / +6.8 | -0.2 / +0.2 | 0 / -0.2 | 0 / -0.3 | -3.0 / -1.0 | -0.4 / -0.1 | -0.2 / -0.4 | -0.8 / +1.2 | 0 / +0.3 | 0 / -0.1 |
| -fno-caller-saves | +1.7 / +2.5 | -0.2 / +2.4 | 0 / +1.1 | +6.8 / -3.9 | +4.3 / +0.9 | +1.1 / +3.6 | +1.6 / +2.4 | +1.8 / +1.1 | 0 / +0.6 | 0 / +0.7 |
| -fno-jump-tables | 0 / +2.0 | 0 / +0.1 | 0 / -0.2 | 0 / +0.8 | +0.2 / +1.7 | +6.7 / +5.0 | +6.7 / +6.1 | +1.3 / +1.5 | 0 / +0.4 | 0 / +0.8 |
| -fno-align-functions | 0 / +2.5 | 0 / +1.2 | 0 / 0 | -0.4 / -0.3 | +0.1 / +6.3 | 0 / +0.1 | 0 / +0.4 | -0.1 / +0.7 | 0 / +0.5 | 0 / +0.8 |
| -fno-late-combine-instructions | +0.5 / -0.4 | +0.1 / +0.1 | +3.6 / +2.1 | +0.4 / +6.0 | +0.8 / +0.4 | +1.1 / +0.1 | +1.2 / +0.3 | +1.1 / +1.5 | 0 / +0.5 | 0 / +0.1 |
| -fno-shrink-wrap | 0 / +2.1 | +0.2 / +2.1 | 0 / +0.5 | +1.3 / -0.8 | +5.9 / +3.0 | +1.4 / +1.2 | +1.3 / +1.3 | +0.6 / +1.0 | 0 / +0.5 | 0 / +1.5 |
| -fno-tree-sink | +2.3 / +1.9 | +2.1 / +4.4 | 0 / +0.7 | -1.9 / -3.9 | +1.5 / +2.8 | +0.5 / +1.2 | +0.4 / +1.6 | +0.6 / +0.8 | +5.9 / +4.8 | 0 / +1.6 |
| -fno-ipa-cp | 0 / +2.5 | -2.3 / +0.8 | 0 / +0.9 | 0 / +1.9 | 0 / +5.5 | +0.5 / 0 | +0.5 / +2.9 | -0.4 / +1.2 | 0 / +1.2 | 0 / +2.1 |
| -fno-align-jumps | 0 / +2.1 | 0 / +5.1 | 0 / 0 | 0 / -1.1 | +0.1 / +0.3 | +0.1 / +2.4 | +0.1 / +4.7 | 0 / +1.7 | 0 / +0.4 | 0 / +1.4 |
| -fno-unroll-completely-grow-size | 0 / +2.2 | 0 / +5.0 | 0 / -0.1 | 0 / +1.2 | +0.1 / +1.7 | 0 / +3.2 | 0 / +2.4 | 0 / +2.3 | 0 / +0.5 | 0 / +1.1 |
| -fno-split-paths | 0 / +2.1 | 0 / +5.0 | 0 / 0 | 0 / +1.4 | +0.1 / +2.7 | 0 / +2.4 | +0.1 / +2.3 | 0 / +2.2 | 0 / +0.5 | 0 / +1.1 |
| -fno-inline-functions-called-once | 0 / +1.2 | +0.5 / +5.0 | 0 / 0 | 0 / -0.1 | +0.2 / +2.2 | -0.1 / -0.2 | -0.1 / +0.4 | +0.1 / +1.2 | 0 / +0.3 | 0 / +0.6 |
| -fno-optimize-strlen | 0 / +0.9 | 0 / -0.4 | 0 / +0.1 | 0 / +0.5 | +0.1 / +1.1 | 0 / +4.9 | 0 / +1.8 | 0 / +1.2 | 0 / +0.3 | 0 / 0 |
| -fno-gcse | 0 / +1.8 | +0.7 / +4.9 | +0.1 / +0.3 | +0.4 / +2.2 | -0.2 / +1.7 | +1.5 / +0.3 | +1.5 / +0.7 | +0.5 / +1.9 | +0.1 / +1.0 | 0 / +0.4 |
| -fno-ipa-ra | 0 / +2.5 | 0 / +4.9 | 0 / +0.4 | 0 / -0.8 | +0.1 / +1.8 | +0.3 / -0.2 | +0.2 / +1.1 | +0.1 / +1.3 | 0 / +0.6 | 0 / +1.2 |
| -fno-fold-mem-offsets | 0 / +2.0 | 0 / +2.4 | 0 / +0.3 | 0 / +1.2 | 0 / +2.9 | 0 / +3.0 | 0 / +4.8 | 0 / +1.8 | 0 / +0.5 | 0 / +1.8 |
| -fno-builtin | 0 / +0.9 | 0 / +1.1 | -0.5 / +0.6 | 0 / +4.8 | +1.1 / +1.9 | +1.0 / +0.4 | +3.4 / +3.3 | +0.1 / +1.5 | 0 / +0.3 | 0 / +0.2 |
| -fno-tree-switch-conversion | 0 / +2.3 | 0 / +4.7 | 0 / +0.1 | 0 / +1.3 | 0 / +2.9 | 0 / +0.7 | 0 / +2.7 | 0 / +1.8 | 0 / +0.3 | 0 / +1.1 |
| -fno-thread-jumps | +0.2 / -0.3 | -2.1 / -3.8 | 0 / -0.1 | +0.6 / +4.5 | +0.8 / +0.3 | +1.3 / +0.6 | +1.5 / -0.7 | 0 / +0.1 | 0 / +0.2 | 0 / +0.3 |
| -fno-delete-null-pointer-checks | 0 / +2.0 | 0 / +2.2 | 0 / +0.3 | 0 / +1.1 | +0.2 / +2.7 | -0.7 / -1.0 | -0.4 / +0.4 | -0.1 / +0.9 | +4.5 / -10.6 | 0 / +1.5 |
| -fno-tree-pta | 0 / +1.4 | 0 / -0.1 | +0.8 / -1.6 | 0 / +1.2 | 0 / +1.7 | -0.6 / +0.7 | -0.3 / +1.6 | 0 / +0.3 | +4.5 / -11.3 | 0 / +0.6 |
| -fno-omit-frame-pointer | +0.2 / +3.0 | 0 / +4.4 | +2.0 / +2.0 | +2.6 / +1.8 | +0.4 / +2.2 | +2.2 / +2.2 | +2.1 / +2.2 | +1.4 / +2.7 | 0 / +0.9 | 0 / +1.5 |
| -fno-ipa-vrp | 0 / +2.0 | 0 / +2.5 | +0.1 / +0.5 | 0 / +3.1 | 0 / +4.3 | 0 / +1.8 | +0.1 / +1.1 | 0 / +2.0 | 0 / +0.8 | 0 / +0.8 |
| -fno-reorder-functions | 0 / +1.9 | 0 / +4.3 | 0 / +0.5 | 0 / +2.7 | +0.1 / +2.9 | 0 / +3.3 | 0 / +1.0 | 0 / +2.5 | 0 / +0.5 | 0 / +1.2 |
| -fno-store-merging | 0 / +2.1 | 0 / +4.1 | 0 / +0.1 | 0 / -1.1 | +0.1 / +2.7 | +0.2 / -2.1 | +0.2 / +0.9 | 0 / +0.6 | 0 / +0.8 | 0 / +2.6 |
| -fno-aggressive-loop-optimizations | 0 / +2.2 | 0 / +4.1 | 0 / -0.4 | 0 / 0 | +0.1 / +3.1 | +0.2 / +2.4 | +0.1 / +1.7 | 0 / +1.6 | 0 / +1.0 | 0 / +2.1 |
| -fno-trapping-math | 0 / +4.1 | 0 / +2.2 | 0 / -0.2 | 0 / +2.1 | +0.1 / +3.2 | 0 / +1.4 | 0 / +3.1 | 0 / +1.9 | 0 / +0.4 | 0 / +1.1 |
| -fno-compare-elim | 0 / +2.3 | 0 / +1.4 | 0 / -0.2 | 0 / +2.2 | 0 / +3.9 | 0 / +2.1 | 0 / +1.5 | 0 / +1.6 | 0 / +0.6 | 0 / +1.3 |
| -fno-unswitch-loops | 0 / +2.6 | +0.9 / +2.7 | 0 / -0.1 | 0 / -0.1 | +0.2 / +3.9 | 0 / -0.9 | -0.1 / +2.6 | +0.2 / +0.8 | 0 / +0.8 | 0 / +1.2 |
| -mbranch-cost=0 | 0 / +0.6 | 0 / +3.9 | 0 / -0.3 | -2.1 / -3.7 | 0 / +1.4 | -0.2 / -0.3 | -0.3 / +1.3 | -0.5 / 0 | 0 / +0.2 | 0 / 0 |
| -fno-ssa-phiopt | 0 / +2.6 | -0.5 / +1.6 | 0 / +0.3 | 0 / -4.3 | +0.1 / +2.3 | -0.1 / +1.5 | +0.1 / +0.8 | -0.1 / +0.3 | +2.9 / +3.8 | 0 / +0.8 |
| -fno-tree-scev-cprop | +1.5 / +3.8 | +0.1 / +3.5 | 0 / +0.8 | 0 / -0.4 | -0.3 / +3.1 | +0.1 / +2.5 | +0.1 / +2.9 | +0.3 / +2.0 | 0 / +0.4 | 0 / +1.0 |
| -fno-schedule-fusion | 0 / +2.4 | 0 / +2.4 | 0 / +0.4 | 0 / +0.5 | 0 / +3.8 | 0 / +1.9 | 0 / +1.9 | 0 / +1.5 | 0 / +0.5 | 0 / +1.4 |
| -fno-partial-inlining | 0 / +2.3 | 0 / +3.7 | 0 / +1.5 | 0 / +2.4 | +0.1 / +0.5 | 0 / +0.1 | +0.2 / +1.0 | 0 / +2.0 | 0 / +0.6 | 0 / +1.2 |
| -fno-ext-dce | 0 / +2.3 | 0 / +1.3 | 0 / +0.2 | 0 / +2.4 | 0 / +3.7 | 0 / +2.9 | 0 / +3.1 | 0 / +1.8 | 0 / +0.5 | 0 / +1.1 |
| -fno-ssa-backprop | 0 / +2.3 | 0 / +0.9 | 0 / +0.7 | 0 / +1.5 | 0 / +3.7 | 0 / +0.3 | 0 / +0.7 | 0 / +1.1 | 0 / +0.6 | 0 / +1.5 |
| -fno-ipa-pure-const | 0 / +2.7 | +0.2 / +3.7 | 0 / 0 | 0 / +1.5 | +0.3 / +3.1 | +0.1 / -1.1 | +0.1 / +1.8 | +0.1 / +1.3 | 0 / +0.7 | 0 / +1.4 |
| -fno-schedule-insns2 | 0 / +3.6 | 0 / -2.0 | 0 / -1.3 | 0 / -2.1 | +0.1 / +1.4 | +0.1 / +0.5 | +0.1 / +1.7 | 0 / -0.3 | 0 / +0.8 | 0 / -0.1 |
| -fno-function-cse | 0 / +1.8 | 0 / +3.2 | 0 / +0.3 | 0 / +1.3 | +0.1 / +3.6 | 0 / +0.5 | 0 / +1.8 | 0 / +1.4 | 0 / +1.0 | 0 / +0.6 |
| -fno-expensive-optimizations | 0 / +2.7 | -2.1 / +2.0 | +1.0 / +3.4 | +2.3 / +0.8 | +0.3 / +0.1 | -0.1 / +1.9 | +0.2 / +3.6 | +0.2 / +2.1 | 0 / +1.0 | 0 / +1.2 |
| -fno-tree-ter | +2.2 / +3.3 | +1.4 / +1.2 | +2.8 / +3.6 | 0 / +1.7 | +0.3 / +1.6 | +0.9 / +0.9 | +1.2 / +3.2 | +1.4 / +2.1 | 0 / +0.9 | 0 / +1.5 |
| -fno-tree-partial-pre | 0 / +1.2 | 0 / +0.6 | 0 / +0.3 | 0 / +2.8 | +0.2 / +1.9 | -0.3 / +0.4 | -0.2 / +3.6 | -0.1 / +1.1 | 0 / +0.1 | 0 / +0.8 |
| -fno-tree-vrp | 0 / +0.4 | 0 / -0.2 | +0.1 / -0.3 | 0 / +3.6 | +0.1 / +1.3 | -0.3 / +2.0 | +0.2 / +1.4 | -0.1 / +1.1 | 0 / +0.3 | 0 / +0.3 |
| -fno-tree-dse | 0 / +1.8 | -2.1 / -1.8 | 0 / +0.8 | 0 / +1.9 | 0 / +3.6 | +0.3 / -1.4 | +0.2 / +2.1 | -0.4 / +0.3 | 0 / +0.8 | 0 / +0.9 |
| -fno-ipa-icf-functions | 0 / +2.3 | 0 / +1.7 | 0 / -0.2 | 0 / +2.0 | +0.1 / +3.5 | 0 / +0.2 | 0 / +1.7 | 0 / +1.2 | 0 / +0.4 | 0 / +1.2 |
| -fno-tree-slsr | 0 / +2.3 | -0.1 / +3.3 | 0 / -0.1 | 0 / +1.6 | 0 / +2.6 | 0 / -2.0 | 0 / +1.6 | 0 / +1.0 | 0 / +0.7 | 0 / +0.9 |
| -fno-move-loop-invariants | +2.5 / +2.6 | -0.1 / +3.3 | 0 / +0.2 | 0 / +1.0 | +0.2 / +0.4 | -0.1 / -0.8 | 0 / -0.7 | +0.5 / +1.3 | +1.3 / +2.1 | 0 / +0.6 |
| -fno-gcse-after-reload | 0 / +1.5 | -0.2 / +0.4 | 0 / -0.2 | 0 / +1.2 | 0 / +1.8 | 0 / +1.0 | 0 / +3.3 | 0 / +0.8 | 0 / +0.4 | 0 / +1.4 |
| -fno-tree-loop-distribute-patterns | 0 / +2.2 | 0 / +0.8 | -0.5 / +1.0 | 0 / +0.6 | +0.1 / +3.3 | -0.1 / +0.7 | 0 / +2.1 | -0.1 / +1.1 | 0 / +0.7 | 0 / +1.5 |
| -fno-early-inlining | 0 / +1.7 | -0.9 / +3.3 | 0 / 0 | +1.5 / -0.7 | -0.1 / +1.6 | +1.3 / -0.2 | +1.8 / +1.9 | +0.4 / +0.8 | 0 / +0.7 | 0 / +1.2 |
| -fno-reorder-blocks | 0 / +2.1 | 0 / +2.1 | 0 / 0 | 0 / +1.5 | +0.1 / +3.3 | 0 / +0.4 | 0 / +1.5 | 0 / +1.3 | 0 / +0.6 | 0 / +1.3 |
| -fno-ipa-icf | 0 / +2.4 | 0 / +3.2 | 0 / +0.6 | 0 / +2.7 | 0 / +3.2 | 0 / +1.2 | 0 / +2.7 | 0 / +2.0 | 0 / +0.8 | 0 / +1.1 |
| -fno-loop-unroll-and-jam | 0 / +2.5 | 0 / +1.1 | 0 / +0.3 | 0 / +1.5 | 0 / +2.2 | 0 / +0.8 | 0 / +1.3 | 0 / +1.2 | +3.2 / +2.1 | 0 / +1.3 |
| -fno-align-labels | 0 / +3.1 | 0 / +3.1 | 0 / +0.8 | 0 / +2.3 | 0 / +2.9 | 0 / +1.2 | 0 / +1.0 | 0 / +2.1 | 0 / +0.4 | 0 / +1.1 |
| -fno-ira-hoist-pressure | 0 / +1.9 | 0 / +3.1 | 0 / +0.3 | 0 / +1.4 | 0 / +2.4 | 0 / +0.2 | 0 / +1.2 | 0 / +1.4 | 0 / +0.3 | 0 / +1.4 |
| -fno-tree-slp-vectorize | -0.2 / +2.4 | 0 / +2.6 | -0.2 / +0.7 | 0 / +0.1 | +0.1 / +3.1 | -0.2 / +0.5 | -0.2 / +0.8 | -0.1 / +1.2 | 0 / +1.1 | 0 / +0.5 |
| -fno-indirect-inlining | 0 / +2.6 | 0 / +2.3 | 0 / +1.1 | 0 / +2.3 | +0.1 / +3.1 | 0 / -0.3 | 0 / +1.2 | 0 / +1.6 | 0 / +0.8 | 0 / +1.7 |
| -fno-cprop-registers | 0 / +1.8 | +0.5 / +1.6 | 0 / +0.9 | 0 / -0.8 | +0.2 / +3.0 | +0.2 / +0.6 | +0.4 / +1.8 | +0.1 / +0.8 | 0 / +0.8 | 0 / +1.3 |
| -fno-ipa-strict-aliasing | 0 / +2.6 | 0 / +2.3 | 0 / +0.3 | 0 / +2.1 | +0.3 / +2.6 | 0 / +3.0 | 0 / +2.9 | 0 / +2.1 | 0 / +1.1 | 0 / +1.0 |
| -fno-loop-interchange | 0 / +2.2 | 0 / +1.5 | 0 / 0 | 0 / +1.7 | 0 / +3.0 | 0 / +1.1 | 0 / +2.8 | 0 / +1.3 | -3.5 / -16.2 | 0 / +1.0 |
| -fno-split-loops | 0 / +2.3 | 0 / +3.0 | 0 / 0 | 0 / +2.1 | 0 / +2.0 | 0 / +0.8 | 0 / +1.4 | 0 / +1.6 | 0 / +0.8 | +0.1 / +1.1 |
| -fno-defer-pop | 0 / +1.8 | 0 / +0.7 | 0 / -0.1 | 0 / +1.3 | +0.1 / +3.0 | 0 / +1.6 | 0 / +3.0 | 0 / +1.1 | 0 / +0.3 | 0 / +0.9 |
| -fno-tree-bit-ccp | 0 / +2.2 | 0 / +1.4 | 0 / +0.9 | 0 / +2.3 | +0.1 / +3.0 | 0 / +0.2 | 0 / +1.8 | 0 / +1.4 | 0 / +0.4 | 0 / +1.0 |
| -fno-gcse-lm | 0 / +1.9 | 0 / +1.7 | 0 / 0 | 0 / +1.1 | 0 / +2.9 | 0 / +0.7 | 0 / +1.6 | 0 / +1.1 | 0 / +0.3 | 0 / +1.0 |
| -fno-ipa-reference | 0 / +2.3 | 0 / +1.5 | 0 / +0.1 | 0 / +2.9 | 0 / +2.1 | 0 / +0.7 | 0 / +2.3 | 0 / +1.5 | 0 / +0.8 | 0 / +0.7 |
| -fno-tree-phiprop | 0 / +2.0 | 0 / +2.9 | 0 / +0.4 | 0 / +2.1 | +0.1 / -0.5 | +0.1 / +1.7 | 0 / +2.2 | 0 / +1.8 | 0 / +0.6 | 0 / +0.8 |
| -mno-red-zone | 0 / +1.7 | 0 / +2.1 | 0 / +0.3 | 0 / +1.8 | +0.1 / +2.1 | 0 / +0.8 | 0 / +2.9 | 0 / +1.4 | 0 / +1.2 | 0 / +0.7 |
| -fno-combine-stack-adjustments | 0 / +1.9 | 0 / +1.8 | 0 / 0 | 0 / +2.5 | +0.1 / +2.8 | 0 / +1.3 | 0 / +1.8 | 0 / +1.5 | 0 / +0.9 | 0 / +0.8 |
| -fno-branch-count-reg | 0 / +2.3 | 0 / +1.3 | 0 / +0.2 | 0 / +2.7 | +0.2 / +2.8 | 0 / +0.6 | 0 / +1.0 | 0 / +1.4 | 0 / +0.5 | 0 / +1.2 |
| -fno-auto-inc-dec | 0 / +1.4 | 0 / +0.6 | 0 / +0.4 | 0 / +0.9 | 0 / +2.7 | 0 / +1.2 | 0 / +2.3 | 0 / +0.9 | 0 / +0.4 | 0 / +0.4 |
| -fno-peel-loops | 0 / +2.7 | 0 / +1.9 | 0 / +0.4 | 0 / +2.5 | +0.2 / +1.4 | 0 / -1.2 | 0 / +1.7 | 0 / +1.2 | 0 / +0.8 | 0 / +1.4 |
| -fno-ipa-modref | +0.1 / +2.2 | 0 / +1.2 | 0 / +0.5 | 0 / +0.7 | +0.3 / +2.7 | -0.8 / +0.9 | -0.5 / +0.9 | -0.1 / +1.1 | 0 / +0.4 | 0 / +1.2 |
| -fno-tree-ccp | 0 / +2.3 | 0 / +1.9 | 0 / 0 | -0.2 / +2.6 | +0.1 / +2.0 | +0.1 / +1.2 | +0.1 / +2.6 | 0 / +1.6 | 0 / +0.9 | 0 / +0.6 |
| -fno-crossjumping | 0 / -0.1 | 0 / +2.6 | 0 / -0.4 | -2.3 / -4.7 | -0.1 / +1.2 | 0 / -2.1 | 0 / -0.3 | -0.5 / -1.0 | 0 / +0.4 | 0 / 0 |
| -fno-code-hoisting | 0 / +2.6 | -0.5 / +1.0 | 0 / +0.5 | +0.9 / +0.1 | 0 / +1.3 | +0.1 / -0.4 | 0 / +1.6 | +0.1 / +0.7 | 0 / +0.7 | 0 / +1.2 |
| -fno-tree-loop-distribution | 0 / +0.4 | 0 / +2.6 | 0 / 0 | 0 / +2.1 | +0.1 / +1.0 | 0 / +1.2 | 0 / +2.4 | 0 / +1.3 | 0 / +0.5 | 0 / +0.3 |
| -fno-tree-copy-prop | 0 / +2.0 | 0 / +2.3 | 0 / +0.6 | 0 / +1.1 | 0 / +2.0 | +0.1 / 0 | 0 / +2.6 | 0 / +1.2 | 0 / +0.5 | 0 / +1.1 |
| -fno-lra-remat | 0 / +1.7 | 0 / +0.1 | 0 / +0.4 | 0 / +2.5 | 0 / +1.4 | 0 / +1.5 | 0 / +0.3 | 0 / +1.2 | 0 / +0.3 | 0 / +0.3 |
| -fno-ipa-profile | 0 / +2.3 | 0 / +2.4 | 0 / -0.2 | 0 / +1.4 | 0 / +1.8 | 0 / +1.6 | 0 / +1.6 | 0 / +1.5 | 0 / +0.7 | 0 / +1.5 |
| -fno-isolate-erroneous-paths-dereference | 0 / +2.4 | 0 / +0.6 | 0 / +0.3 | 0 / -0.1 | 0 / +0.8 | 0 / +0.4 | 0 / -0.1 | 0 / +0.7 | 0 / +0.6 | 0 / +0.6 |
| -fno-tree-dominator-opts | 0 / +2.1 | -0.2 / +1.1 | +0.5 / +0.5 | 0 / -2.7 | -2.9 / +2.0 | -0.5 / +2.4 | -0.3 / +2.1 | -0.1 / +0.7 | 0 / +0.5 | 0 / +1.5 |
| -fno-split-ivs-in-unroller | 0 / +2.0 | 0 / +2.2 | 0 / 0 | 0 / +0.3 | 0 / +2.1 | 0 / +0.1 | 0 / +2.4 | 0 / +0.9 | 0 / +0.7 | 0 / +1.5 |
| -fno-align-loops | 0 / +2.4 | -0.5 / +2.2 | 0 / +0.3 | -1.7 / +1.5 | 0 / +1.0 | -0.3 / -0.2 | -0.3 / +0.9 | -0.5 / +1.2 | 0 / +0.6 | -0.1 / +0.6 |
| -fno-tree-loop-ivcanon | 0 / +2.3 | 0 / +2.2 | 0 / +1.2 | 0 / +2.2 | 0 / +0.4 | 0 / +0.1 | 0 / +2.3 | 0 / +1.6 | 0 / +1.0 | 0 / +0.5 |
| -fno-tree-builtin-call-dce | 0 / +2.3 | 0 / +1.9 | 0 / +0.1 | 0 / +1.7 | 0 / +2.0 | 0 / +0.6 | 0 / +1.9 | 0 / +1.3 | 0 / +0.7 | 0 / +1.8 |
| -fno-sched-spec | 0 / +2.2 | 0 / +1.7 | 0 / -0.1 | 0 / +1.0 | 0 / +2.3 | 0 / 0 | 0 / +2.2 | 0 / +1.0 | 0 / +0.7 | 0 / +0.7 |
| -fno-tree-reassoc | +1.2 / +0.7 | -0.5 / +0.4 | -1.9 / +2.3 | +0.4 / -1.5 | 0 / +2.3 | +0.1 / 0 | +0.1 / +2.0 | -0.1 / +0.4 | 0 / +0.7 | 0 / +1.6 |
| -fno-sched-interblock | 0 / +1.9 | 0 / +1.5 | 0 / -0.3 | 0 / +0.8 | 0 / +2.3 | 0 / +1.0 | 0 / +1.9 | 0 / +1.0 | 0 / +0.5 | 0 / +1.0 |
| -fno-dse | 0 / +1.9 | 0 / +1.0 | +0.1 / +0.4 | 0 / +1.1 | +0.1 / +2.2 | +0.3 / +0.9 | +0.2 / +1.3 | +0.1 / +1.0 | 0 / +1.4 | 0 / +1.1 |
| -fno-dep-fusion | 0 / +2.1 | 0 / +1.9 | 0 / -0.1 | 0 / +1.8 | +0.1 / +2.2 | 0 / +0.5 | 0 / +1.2 | 0 / +1.2 | 0 / +0.7 | 0 / +1.5 |
| -fno-split-wide-types | 0 / +2.2 | 0 / 0 | 0 / +0.2 | 0 / +1.1 | 0 / +1.6 | +0.3 / +2.1 | +0.2 / +1.7 | +0.1 / +1.1 | 0 / +0.3 | 0 / +0.6 |
| -fno-if-conversion | 0 / +2.1 | -3.3 / +1.0 | 0 / 0 | -1.7 / -0.8 | +0.1 / +1.3 | -0.4 / -0.5 | -0.3 / +1.9 | -1.1 / +0.4 | 0 / +1.0 | 0 / +1.6 |
| -fno-tree-coalesce-vars | -0.6 / +1.2 | +0.7 / +1.2 | 0 / +0.5 | +1.9 / +0.6 | -3.4 / +1.4 | 0 / +2.1 | +0.1 / +1.5 | +0.4 / +1.1 | 0 / +0.5 | 0 / +0.9 |
| -fno-ipa-bit-cp | 0 / +0.5 | 0 / -0.3 | 0 / +0.3 | 0 / +1.1 | +0.1 / +2.1 | +0.1 / -1.0 | 0 / -0.1 | 0 / +0.1 | 0 / +0.5 | 0 / -0.1 |
| -fno-optimize-crc | 0 / +0.6 | 0 / -0.4 | 0 / +0.2 | 0 / +2.1 | +0.1 / +1.5 | 0 / +1.1 | 0 / +1.1 | 0 / +0.7 | 0 / +0.4 | 0 / +0.7 |
| -fno-rerun-cse-after-loop | +0.2 / +1.5 | +0.2 / +2.0 | 0 / +0.3 | 0 / +0.6 | +1.5 / +1.7 | 0 / -0.5 | 0 / +1.2 | +0.1 / +0.7 | 0 / +0.8 | 0 / +0.7 |
| -fno-peephole | 0 / +1.0 | 0 / +0.8 | 0 / -0.3 | 0 / +1.2 | 0 / +1.9 | 0 / +0.4 | 0 / +1.3 | 0 / +0.6 | 0 / +0.7 | 0 / +1.1 |
| -fno-ira-share-save-slots | 0 / +0.9 | 0 / +0.6 | 0 / +0.3 | 0 / +0.9 | +0.1 / +1.8 | 0 / +0.6 | 0 / +0.8 | 0 / +0.7 | 0 / +0.3 | 0 / +0.5 |
| -fno-version-loops-for-strides | 0 / +1.2 | 0 / -0.1 | 0 / +0.3 | 0 / +1.7 | +0.2 / +1.7 | 0 / -0.8 | 0 / -1.0 | 0 / +0.5 | 0 / +0.2 | 0 / +0.1 |
| -fno-bit-tests | 0 / +1.6 | 0 / +0.3 | 0 / 0 | 0 / +1.4 | +0.1 / +1.4 | -0.7 / -1.3 | -0.7 / +0.6 | -0.1 / +0.4 | 0 / +0.3 | 0 / +0.6 |
| -fno-hoist-adjacent-loads | 0 / +0.5 | 0 / -0.2 | 0 / -0.3 | 0 / +1.0 | +0.1 / +1.3 | 0 / -1.2 | 0 / -0.3 | 0 / -0.1 | 0 / -0.1 | 0 / -0.1 |
| -fno-reorder-blocks-and-partition | 0 / +0.4 | 0 / -0.6 | 0 / 0 | 0 / +1.0 | 0 / +0.8 | 0 / +1.3 | 0 / +1.2 | 0 / +0.4 | 0 / +0.1 | 0 / +0.4 |
| -fno-dce | 0 / +0.1 | 0 / -1.0 | 0 / -0.1 | 0 / -0.7 | +0.3 / +1.2 | +0.3 / -0.6 | +0.2 / +0.7 | +0.1 / -0.5 | 0 / +0.2 | 0 / 0 |
| -fno-tree-tail-merge | 0 / +0.2 | 0 / -0.2 | 0 / -0.4 | -0.4 / -2.5 | 0 / +0.6 | +0.1 / +0.3 | +0.1 / +1.2 | -0.1 / -0.5 | 0 / 0 | 0 / +0.4 |
| -fno-if-conversion2 | 0 / +0.1 | 0 / -0.4 | 0 / -0.4 | 0 / +1.0 | 0 / -0.5 | -0.1 / -1.2 | -0.1 / -0.8 | 0 / -0.2 | 0 / +0.2 | 0 / -0.3 |

Within 1 percent of -O3 on every program and on both suite means (1 flags): ipa-cp-clone
<!-- /gccstudy -->

Flags are highly redundant with each other at -O3: with FRE, PRE, DOM, GCSE and code hoisting all off at once
(`O3-no-redund-all` below) the five programs lose 0.1% of instructions, because the local CSE pass and the
combiner, which have no switch, pick up what was local. Leave-one-out therefore understates a pass that has an
understudy; tables 1.5 and 1.8 are the cross-check.

### 1.7 Groups, language-rule switches, register starvation and parameters at -O3 (% change vs -O3)

<!-- gccstudy:groups -->
| variant | zlib | zstd | mbedtls | lua | lua_mix | sqlite | sqlite_mix | five (geo) | loops (geo) | PolyBench (geo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| O3-no-inline-all | 0 / +0.8 | +52.6 / +185.7 | 0 / 0 | +0.6 / -5.5 | +15.9 / +28.4 | +11.2 / +15.0 | +12.1 / +13.9 | +11.3 / +25.6 | -72.1 / -73.8 | 0 / +0.3 |
| O3-vect-very-cheap | +9.3 / +14.9 | 0 / +1.5 | 0 / +0.3 | 0 / -0.3 | +0.2 / +3.4 | -0.1 / +0.9 | 0 / +2.1 | +1.8 / +3.3 | +10.0 / +10.2 | +41.8 / +48.0 |
| O3-no-ipa | +0.1 / +0.4 | -2.1 / -4.9 | +0.1 / +0.1 | 0 / +5.6 | -0.2 / +1.7 | +0.1 / -0.7 | +0.5 / +1.6 | -0.4 / 0 | 0 / +0.3 | 0 / +0.3 |
| O3-no-unroll-peel | +0.1 / +2.2 | -0.4 / 0 | +0.2 / -0.8 | -0.4 / -0.6 | +0.1 / +1.8 | +0.2 / 0 | +0.1 / +2.7 | -0.1 / +0.2 | 0 / +1.0 | 0 / +0.9 |
| O3-wrapv | +0.9 / +2.3 | 0 / +2.8 | 0 / +0.2 | +0.6 / +1.0 | -0.1 / +3.7 | +1.0 / -0.3 | +1.9 / +2.0 | +0.5 / +1.2 | 0 / +0.6 | 0 / +1.8 |
| O3-fast-math ! | 0 / +2.7 | 0 / +2.7 | 0 / +0.1 | 0 / +0.6 | 0 / +2.0 | 0 / +1.3 | 0 / +1.6 | 0 / +1.5 | -5.4 / -8.0 | -1.3 / +0.8 |
| O3-no-jumptab-bittests | 0 / +2.7 | 0 / +3.8 | 0 / +0.5 | 0 / +1.9 | +0.2 / +2.3 | +6.4 / +40.5 | +6.5 / +4.8 | +1.2 / +8.9 | 0 / +1.0 | 0 / +0.9 |
| O3-no-ifcvt-all | +3.3 / +10.0 | -3.8 / -5.0 | 0 / -0.3 | -2.1 / -1.4 | +0.1 / +0.1 | -0.8 / -0.5 | -0.4 / +1.2 | -0.7 / +0.4 | +15.7 / +54.3 | 0 / 0 |
| O3-no-redund-all | -0.2 / +25.1 | +2.5 / +0.6 | +1.3 / +1.7 | -1.1 / -3.8 | -4.8 / +1.2 | -2.2 / +0.4 | -1.7 / +0.6 | +0.1 / +4.3 | +0.1 / +0.2 | 0 / +0.5 |
| O3-no-rtl-cse | 0 / +1.6 | +1.2 / -0.1 | +0.1 / +0.8 | +0.9 / +1.5 | +1.2 / +0.6 | +1.8 / -0.6 | +2.2 / +0.1 | +0.8 / +0.6 | +0.1 / +0.3 | 0 / -0.2 |
| O3-no-loopopt-all | +9.5 / +13.9 | +1.6 / +0.3 | +12.8 / +13.4 | -0.9 / +0.2 | +0.5 / +0.1 | +0.9 / -0.4 | +1.7 / +0.8 | +4.7 / +5.3 | +113.0 / +76.9 | +78.4 / +56.2 |
| O3-no-threading-all | +0.3 / +0.8 | -2.1 / -2.9 | +0.5 / +0.1 | +0.6 / +4.6 | -2.3 / +1.3 | +0.5 / +1.6 | +1.1 / +1.2 | 0 / +0.8 | 0 / +0.6 | 0 / +1.1 |
| O3-no-layout | -0.1 / +4.8 | +0.2 / +0.2 | 0 / -0.1 | -1.5 / +0.5 | +1.5 / +2.7 | +0.5 / +6.8 | +1.2 / +6.3 | -0.2 / +2.4 | 0 / +0.1 | -0.1 / +0.4 |
| O3-no-align | 0 / +1.6 | -0.5 / +2.7 | 0 / +0.2 | -1.7 / -0.1 | 0 / +4.6 | -0.2 / +1.4 | -0.2 / +1.1 | -0.5 / +1.2 | 0 / +0.6 | -0.1 / +1.1 |
| O3-fschedule-insns | +1.3 / +0.6 | +3.4 / +4.4 | +5.2 / +4.7 | -0.4 / +5.6 | +0.4 / +0.5 | +0.6 / -1.0 | +0.9 / -0.3 | +2.0 / +2.8 | 0 / +0.3 | 0 / +0.1 |
| O3-no-sched | 0 / +3.2 | 0 / -1.4 | 0 / -1.3 | 0 / -2.5 | 0 / +0.9 | +0.1 / +0.7 | +0.1 / +0.6 | 0 / -0.3 | 0 / +0.9 | 0 / -1.3 |
| O3-frame-pointer | +0.2 / +1.2 | 0 / +4.8 | +2.0 / +1.2 | +2.6 / +1.0 | +0.2 / +3.3 | +2.2 / -0.1 | +2.1 / -0.2 | +1.4 / +1.6 | 0 / +0.2 | 0 / +0.3 |
| O3-fixed-r15 | +0.2 / +2.4 | +0.7 / +3.0 | +1.9 / +1.4 | +1.7 / +2.2 | -1.5 / -0.1 | +0.4 / -0.2 | +0.4 / +1.5 | +1.0 / +1.7 | 0 / +0.5 | 0 / +1.4 |
| O3-fixed-r14-15 | +0.5 / +3.2 | +2.1 / +7.9 | +3.9 / +2.6 | +3.0 / +0.7 | -2.1 / +1.8 | +0.8 / -0.7 | +0.8 / +1.5 | +2.1 / +2.7 | 0 / +0.6 | 0 / +0.1 |
| O3-fixed-r12-15 | +1.1 / +2.4 | +3.5 / +9.1 | +5.2 / +4.9 | +3.4 / -1.7 | -2.2 / -0.7 | +1.5 / +2.3 | +1.6 / +1.7 | +2.9 / +3.3 | 0 / +0.2 | 0 / +0.3 |
| O3-ira-priority | +0.8 / +2.0 | +1.8 / +5.7 | +6.2 / +4.5 | +1.5 / +2.2 | +1.3 / +0.4 | +1.1 / +1.0 | +1.3 / +2.5 | +2.3 / +3.0 | +1.5 / +0.9 | +2.0 / +1.5 |
| O3-fixed-r10-15 | +2.2 / +3.4 | +8.5 / +14.2 | +10.5 / +6.8 | +9.6 / +5.0 | -0.9 / +0.2 | +2.0 / +2.6 | +2.1 / +1.4 | +6.5 / +6.3 | 0 / +0.2 | +0.1 / +0.3 |
| O3-ira-region-all | 0 / +1.5 | 0 / +1.0 | 0 / -0.1 | 0 / +0.9 | +0.2 / +1.9 | 0 / -0.3 | 0 / +1.0 | 0 / +0.6 | 0 / +0.4 | 0 / +0.6 |
| O3-inline-limit-0 | 0 / +0.3 | +15.0 / +26.5 | 0 / -0.3 | -4.7 / +1.0 | +11.6 / +26.8 | +5.0 / +3.6 | +6.0 / +5.3 | +2.9 / +5.8 | 0 / +0.1 | 0 / 0 |
| O3-ira-region-mixed | 0 / +1.3 | 0 / +1.4 | 0 / +0.2 | 0 / +0.9 | +0.1 / +0.7 | 0 / +0.1 | 0 / +1.9 | 0 / +0.8 | 0 / +0.4 | 0 / +1.0 |
| O3-inline-auto-10 | 0 / +0.5 | -1.4 / -3.0 | 0 / -0.1 | -3.4 / -4.9 | -2.1 / +0.8 | +1.1 / -0.3 | +1.2 / +1.6 | -0.7 / -1.6 | 0 / +0.2 | 0 / +0.2 |
| O3-no-ira-shares | +1.6 / +2.7 | -0.2 / +2.2 | 0 / +0.6 | +6.4 / -3.6 | +4.5 / +0.9 | +1.1 / +4.4 | +1.5 / +4.0 | +1.7 / +1.2 | 0 / +1.0 | 0 / +2.2 |
| O3-inline-auto-60 | 0 / +2.4 | +0.4 / +7.8 | 0 / +0.5 | +0.9 / +0.6 | -0.1 / +4.2 | +1.3 / +2.5 | +1.2 / +1.6 | +0.5 / +2.7 | 0 / 0 | 0 / +0.1 |
| O3-early-inline-only | 0 / +0.7 | +8.8 / +30.5 | 0 / 0 | -4.1 / +4.9 | +13.3 / +27.0 | +10.7 / +15.3 | +11.6 / +12.6 | +2.9 / +9.7 | -72.1 / -73.7 | 0 / -0.2 |
| O3-unroll-all | -1.7 / +3.2 | +0.8 / +2.6 | -3.9 / -2.5 | -0.9 / +1.3 | -0.4 / +4.1 | -0.3 / +2.1 | -0.4 / +2.7 | -1.2 / +1.3 | -38.4 / -14.3 | -26.4 / -5.4 |
| O3-unroll-all-loops | -1.7 / +2.8 | +0.8 / -0.2 | -3.9 / -2.9 | -0.9 / -2.2 | -0.3 / -0.1 | -0.5 / +0.2 | -0.5 / +0.4 | -1.2 / -0.5 | -38.4 / -14.8 | -26.4 / -5.9 |
| O3-inline-big | 0 / +2.2 | 0 / +2.5 | 0 / +0.5 | +1.1 / -3.4 | -0.6 / +1.3 | -1.3 / -1.8 | -1.0 / +1.8 | -0.1 / 0 | 0 / +0.4 | 0 / +1.4 |
| O3-peel0 | +0.1 / +2.3 | -0.5 / +0.7 | +0.2 / -0.5 | 0 / -0.4 | +0.1 / +2.3 | +0.2 / +2.3 | +0.1 / +3.2 | 0 / +0.9 | 0 / +0.5 | 0 / +0.9 |
| O3-unroll1 | 0 / +2.0 | 0 / +2.4 | 0 / +0.1 | -0.4 / +1.2 | +0.1 / +2.3 | 0 / +1.8 | 0 / +2.9 | -0.1 / +1.5 | 0 / +0.5 | 0 / +1.1 |
| O3-stringop-libcall | 0 / +2.2 | 0 / +2.6 | 0 / +0.3 | 0 / -0.3 | 0 / +1.0 | -0.2 / +2.6 | -0.1 / +2.8 | 0 / +1.5 | 0 / +1.0 | 0 / +1.2 |
| O3-branch-cost-5 | 0 / +2.0 | +0.7 / +5.0 | 0 / +0.4 | 0 / +3.1 | -0.6 / +0.8 | +0.9 / +0.8 | +1.0 / +3.2 | +0.3 / +2.2 | 0 / +0.9 | 0 / +1.8 |
| O3-loop-ifcvt-off | +3.3 / +9.9 | 0 / 0 | 0 / -0.4 | 0 / +0.9 | +0.1 / +1.5 | -0.1 / -0.5 | 0 / +1.1 | +0.6 / +1.9 | 0 / 0 | 0 / +0.1 |
| O3-prefetch | -2.8 / +2.3 | +0.3 / +0.3 | +0.3 / +0.8 | +1.3 / -1.6 | +0.3 / +1.8 | +0.1 / -0.5 | +0.2 / +1.7 | -0.1 / +0.3 | -16.5 / -5.3 | -5.0 / -1.3 |
| O3-tracer | 0 / +0.2 | -4.9 / -6.3 | 0 / -0.2 | -2.1 / -0.3 | -1.7 / -2.0 | -0.8 / +1.6 | -0.5 / +2.3 | -1.6 / -1.0 | 0 / +0.1 | 0 / +0.5 |
| O3-gcse-sm-las | 0 / +1.6 | +0.5 / +0.2 | 0 / +0.2 | 0 / +1.5 | +0.1 / +2.0 | 0 / -0.9 | 0 / -0.5 | +0.1 / +0.5 | 0 / 0 | 0 / +0.2 |
| O3-no-unroll-loops-x86 | 0 / +0.8 | 0 / -0.3 | 0 / +0.3 | -0.4 / +1.5 | +0.1 / +1.0 | 0 / -1.2 | 0 / +3.2 | -0.1 / +0.3 | 0 / +0.1 | 0 / +0.2 |

- `O3-no-inline-all`: `-O3 -fno-inline -fno-inline-functions -fno-inline-small-functions -fno-early-inlining -fno-inline-functions-called-once -fno-partial-inlining -fno-ipa-cp-clone -fno-ipa-sra`
- `O3-vect-very-cheap`: `-O3 -fvect-cost-model=very-cheap`
- `O3-no-ipa`: `-O3 -fno-ipa-cp -fno-ipa-cp-clone -fno-ipa-sra -fno-ipa-icf -fno-ipa-modref -fno-ipa-pure-const -fno-ipa-ra -fno-ipa-reference -fno-ipa-vrp -fno-ipa-bit-cp -fno-ipa-profile -fno-ipa-strict-aliasing`
- `O3-no-unroll-peel`: `-O3 -fno-unroll-loops -fno-peel-loops -fno-tree-loop-ivcanon --param max-completely-peel-times=0`
- `O3-wrapv`: `-O3 -fwrapv`
- `O3-fast-math`: `-O3 -ffast-math`
- `O3-no-jumptab-bittests`: `-O3 -fno-jump-tables -fno-bit-tests -fno-tree-switch-conversion`
- `O3-no-ifcvt-all`: `-O3 -fno-if-conversion -fno-if-conversion2 -fno-ssa-phiopt -fno-tree-loop-if-convert`
- `O3-no-redund-all`: `-O3 -fno-tree-fre -fno-tree-pre -fno-tree-dominator-opts -fno-gcse -fno-code-hoisting -fno-tree-partial-pre`
- `O3-no-rtl-cse`: `-O3 -fno-gcse -fno-rerun-cse-after-loop -fno-cse-follow-jumps -fno-gcse-after-reload -fno-cprop-registers`
- `O3-no-loopopt-all`: `-O3 -fno-tree-loop-optimize -fno-move-loop-invariants -fno-tree-loop-im -fno-ivopts -fno-tree-vectorize -fno-unroll-loops -fno-peel-loops`
- `O3-no-threading-all`: `-O3 -fno-thread-jumps -fno-tree-dominator-opts -fno-tree-vrp -fno-split-paths`
- `O3-no-layout`: `-O3 -fno-reorder-blocks -fno-reorder-blocks-and-partition -fno-reorder-functions -fno-align-functions -fno-align-loops -fno-align-jumps -fno-align-labels`
- `O3-no-align`: `-O3 -fno-align-functions -fno-align-loops -fno-align-jumps -fno-align-labels`
- `O3-fschedule-insns`: `-O3 -fschedule-insns`
- `O3-no-sched`: `-O3 -fno-schedule-insns2 -fno-schedule-fusion`
- `O3-frame-pointer`: `-O3 -fno-omit-frame-pointer`
- `O3-fixed-r15`: `-O3 -ffixed-r15`
- `O3-fixed-r14-15`: `-O3 -ffixed-r14 -ffixed-r15`
- `O3-fixed-r12-15`: `-O3 -ffixed-r12 -ffixed-r13 -ffixed-r14 -ffixed-r15`
- `O3-ira-priority`: `-O3 -fira-algorithm=priority`
- `O3-fixed-r10-15`: `-O3 -ffixed-r10 -ffixed-r11 -ffixed-r12 -ffixed-r13 -ffixed-r14 -ffixed-r15`
- `O3-ira-region-all`: `-O3 -fira-region=all`
- `O3-inline-limit-0`: `-O3 --param max-inline-insns-single=1 --param max-inline-insns-auto=1 --param max-inline-insns-small=1 --param early-inlining-insns=1`
- `O3-ira-region-mixed`: `-O3 -fira-region=mixed`
- `O3-inline-auto-10`: `-O3 --param max-inline-insns-auto=10`
- `O3-no-ira-shares`: `-O3 -fno-ira-share-save-slots -fno-ira-share-spill-slots -fno-caller-saves`
- `O3-inline-auto-60`: `-O3 --param max-inline-insns-auto=60`
- `O3-early-inline-only`: `-O3 -fno-inline-functions -fno-inline-small-functions -fno-inline-functions-called-once -fno-partial-inlining`
- `O3-unroll-all`: `-O3 -funroll-loops -mno-unroll-only-small-loops`
- `O3-unroll-all-loops`: `-O3 -funroll-all-loops`
- `O3-inline-big`: `-O3 --param max-inline-insns-auto=200 --param max-inline-insns-single=1000 --param inline-unit-growth=200 --param large-function-growth=500`
- `O3-peel0`: `-O3 --param max-completely-peel-times=0 --param max-peel-times=0`
- `O3-unroll1`: `-O3 --param max-unroll-times=1`
- `O3-stringop-libcall`: `-O3 -mstringop-strategy=libcall`
- `O3-branch-cost-5`: `-O3 -mbranch-cost=5`
- `O3-loop-ifcvt-off`: `-O3 -fno-tree-loop-if-convert`
- `O3-prefetch`: `-O3 -fprefetch-loop-arrays`
- `O3-tracer`: `-O3 -ftracer`
- `O3-gcse-sm-las`: `-O3 -fgcse-sm -fgcse-las`
- `O3-no-unroll-loops-x86`: `-O3 -fno-unroll-loops -mno-unroll-only-small-loops`
<!-- /gccstudy -->

- **Registers**: taking away 4 of the 15 general registers costs 2.9% of instructions, taking away 6 costs 6.5%
  (zstd 8.5%, SHA-256 10.5%, Lua 9.6%). Nine allocatable registers are within 7% of fifteen. The number of
  registers is not what separates gpucc from GCC; keeping values in whichever registers there are is.
- **Inlining**: none at all costs 11% (zstd +54%, SQLite +11%, lua_mix +13%). With every size limit set to one
  instruction, so that only forced (`always_inline`) and shrinking inlines remain (`O3-inline-limit-0`), zstd
  still loses 15%. The size limits around the
  default make no difference (auto limit 10 or 60 instead of 30: within 1.5%); raising all limits gains nothing.
- **Unrolling**: GCC's default -O3 only unrolls small loops completely; unrolling every loop
  (`O3-unroll-all`) cuts 38% of the instructions and 14% of the cycles on loops.c, 26% / 5% on PolyBench, 1% of
  the instructions on the programs. This is a place where plain -O3 leaves speed on the table.
- **Language rules**: `-fno-strict-aliasing`, `-fwrapv`, `-fno-delete-null-pointer-checks` each cost under 1% on
  the five programs. gpucc loses nothing by not exploiting undefined behaviour.
- Alignment and the scheduler: no instruction change and no cycle change above the noise. Block reordering,
  partitioning, function reordering and alignment all off together (`O3-no-layout`): SQLite +6% to +7% cycles,
  the other programs within noise.

### 1.8 -O2 plus one -O3-only flag (% change vs -O2)

<!-- gccstudy:o2plus -->
| variant | zlib | zstd | mbedtls | lua | lua_mix | sqlite | sqlite_mix | five (geo) | loops (geo) | PolyBench (geo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| O2+gcse-after-reload | 0 / -0.4 | 0 / +2.6 | 0 / -0.3 | 0 / +0.2 | 0 / -2.6 | 0 / -2.1 | 0 / -2.1 | 0 / 0 | 0 / -0.2 | 0 / -0.5 |
| O2+loop-interchange | 0 / -0.6 | 0 / -1.4 | 0 / -0.2 | 0 / +0.3 | 0 / -1.6 | 0 / -2.9 | 0 / -0.5 | 0 / -1.0 | -1.2 / +14.0 | 0 / -0.6 |
| O2+ipa-cp-clone | 0 / -0.5 | 0 / 0 | 0 / +1.1 | 0 / +1.4 | -5.5 / -2.8 | -0.3 / -2.0 | -0.4 / -1.1 | -0.1 / 0 | 0 / -0.3 | 0 / -0.4 |
| O2+loop-unroll-and-jam | 0 / -0.3 | 0 / +0.3 | 0 / -0.1 | 0 / +0.3 | -0.1 / -2.5 | 0 / -1.8 | 0 / -1.0 | 0 / -0.3 | -7.6 / -6.7 | 0 / -0.4 |
| O2+peel-loops | 0 / -0.3 | 0 / -0.9 | 0 / -0.2 | 0 / +0.7 | 0 / -1.5 | -0.4 / -0.2 | -0.2 / -0.7 | -0.1 / -0.2 | 0 / -0.3 | 0 / -0.3 |
| O2+predictive-commoning | 0 / -0.2 | 0 / +4.2 | 0 / -0.2 | 0 / +0.1 | -0.1 / -2.4 | 0 / -2.0 | 0 / -1.5 | 0 / +0.3 | 0 / -0.4 | 0 / -0.5 |
| O2+split-loops | 0 / -0.2 | 0 / +0.8 | 0 / -0.2 | 0 / +0.1 | -0.1 / -1.8 | 0 / +0.3 | 0 / -1.1 | 0 / +0.1 | 0 / -0.6 | -0.1 / -0.7 |
| O2+split-paths | -2.9 / +2.3 | -0.7 / +1.6 | 0 / 0 | 0 / +0.3 | -0.1 / -1.9 | 0 / -0.8 | 0 / -0.6 | -0.7 / +0.7 | 0 / -0.4 | 0 / -0.5 |
| O2+tree-loop-distribution | 0 / -1.3 | 0 / -1.8 | 0 / -0.1 | 0 / +0.3 | 0 / -2.0 | 0 / -2.9 | 0 / -1.3 | 0 / -1.2 | 0 / -0.2 | 0 / -0.8 |
| O2+tree-partial-pre | 0 / -0.2 | 0 / -0.5 | 0 / -0.3 | 0 / +0.3 | -0.1 / -0.4 | 0 / -1.5 | -0.1 / -2.0 | 0 / -0.5 | 0 / -0.2 | 0 / -0.7 |
| O2+unroll-completely-grow-size | 0 / -0.1 | 0 / -0.3 | 0 / -0.1 | 0 / +0.2 | -0.1 / -2.5 | 0 / -2.7 | 0 / -1.3 | 0 / -0.6 | 0 / -0.4 | 0 / -0.5 |
| O2+version-loops-for-strides | 0 / -0.4 | 0 / -0.8 | 0 / +0.1 | 0 / +0.2 | -0.1 / -2.7 | 0 / -1.7 | 0 / -1.6 | 0 / -0.5 | 0 / -0.9 | 0 / -0.9 |
| O2+unswitch-loops | 0 / -0.5 | -0.2 / -1.4 | 0 / -0.3 | 0 / 0 | 0 / -2.7 | +0.1 / -3.2 | 0 / -1.4 | 0 / -1.1 | 0 / -0.5 | 0 / -0.6 |
| O2+tree-vectorize-dynamic | -11.1 / -9.1 | 0 / -1.1 | 0 / -0.3 | 0 / +2.8 | -0.2 / -1.8 | 0 / -3.1 | 0 / -1.4 | -2.3 / -2.2 | -9.0 / -8.9 | -29.5 / -32.0 |
| O2-no-tree-vectorize | 0 / -1.1 | +0.4 / -1.8 | -2.0 / -4.8 | 0 / +0.2 | -0.1 / -3.5 | 0 / -2.0 | +0.7 / -2.3 | -0.3 / -1.9 | +59.8 / +70.3 | 0 / -1.0 |
| O3 | -11.2 / -11.1 | +0.5 / -0.6 | 0 / -0.2 | +3.5 / +4.9 | -10.7 / -17.7 | -2.0 / -2.6 | -2.5 / -3.0 | -2.0 / -2.0 | -12.9 / +2.1 | -29.5 / -32.9 |
<!-- /gccstudy -->

The -O2 to -O3 step is the vectoriser's cost model (`very-cheap` to `dynamic`: zlib -11%, loops.c -9%,
PolyBench -30%) and more inlining (lua_mix, SQLite). None of the thirteen -O3-only flags matters alone.

### 1.9 -O1 plus one flag, and -O1 minus one flag (% change vs -O1)

<!-- gccstudy:o1plus -->
| variant | zlib | zstd | mbedtls | lua | lua_mix | sqlite | sqlite_mix | five (geo) | loops (geo) | PolyBench (geo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| O3 | -15.4 / -19.9 | -6.6 / -8.3 | -0.3 / +3.9 | -5.6 / +4.6 | -25.9 / -31.1 | -10.6 / -15.4 | -13.3 / -15.8 | -7.8 / -7.6 | -45.1 / -41.2 | -30.9 / -46.4 |
| O2 | -4.7 / -10.0 | -7.0 / -7.7 | -0.3 / +4.1 | -8.9 / -0.3 | -17.1 / -16.3 | -8.8 / -13.2 | -11.0 / -13.2 | -6.0 / -5.6 | -36.9 / -42.4 | -1.9 / -20.0 |
| O1+peel-unroll | -9.1 / -4.6 | +0.9 / -3.6 | -4.5 / -0.8 | 0 / +0.3 | -0.4 / +1.2 | +0.1 / +0.5 | -0.9 / +0.3 | -2.6 / -1.6 | -34.2 / -7.8 | -28.6 / -17.7 |
| O1+inline-functions | 0 / -0.1 | -2.8 / -5.0 | 0 / +0.1 | -2.4 / +6.7 | -4.4 / -8.6 | -4.9 / -10.9 | -5.5 / -10.4 | -2.0 / -2.0 | 0 / 0 | 0 / +0.1 |
| O1+caller-saves | 0 / +0.8 | -0.2 / -4.0 | 0 / 0 | -6.2 / +2.7 | -3.1 / +0.4 | -1.8 / -3.8 | -1.4 / -3.1 | -1.7 / -0.9 | 0 / +0.1 | 0 / +0.2 |
| O1+tree-vectorize | -10.6 / -6.4 | -0.4 / +1.5 | +5.1 / +6.3 | 0 / +2.5 | -0.1 / +1.9 | +0.2 / +0.7 | -0.6 / +1.0 | -1.3 / +0.8 | -41.7 / -47.1 | -30.8 / -46.5 |
| O1+tree-vectorize-vcheap | -10.6 / -6.9 | -0.4 / +0.8 | +5.1 / +6.3 | 0 / +0.1 | 0 / +2.0 | +0.2 / +0.2 | -0.6 / +0.7 | -1.3 / 0 | -41.7 / -47.2 | -30.8 / -46.7 |
| O1+inline-small | 0 / +0.8 | -2.8 / -6.4 | 0 / 0 | 0 / -0.6 | 0 / -2.1 | -1.9 / -5.7 | -2.7 / -5.4 | -0.9 / -2.4 | 0 / -0.2 | 0 / +0.1 |
| O1+expensive-optimizations | 0 / +0.2 | -0.9 / -6.3 | 0 / 0 | -1.2 / -1.6 | -1.0 / +1.0 | +0.2 / -0.8 | +0.1 / +0.4 | -0.4 / -1.7 | 0 / +0.1 | 0 / +0.2 |
| O1+sibling-calls | 0 / +0.5 | 0 / 0 | -0.1 / 0 | 0 / -1.6 | -2.1 / -4.6 | -1.6 / -1.5 | -2.0 / -1.9 | -0.3 / -0.5 | 0 / -0.4 | 0 / +0.1 |
| O1+reorder-blocks-stc | -1.4 / -0.1 | +0.2 / +0.3 | 0 / 0 | -0.2 / 0 | -1.0 / +0.7 | -0.2 / +0.3 | -0.6 / +1.0 | -0.3 / +0.1 | 0 / -0.1 | 0 / +0.2 |
| O1+tree-slp-vectorize | 0 / +1.3 | -0.6 / -0.8 | -0.3 / 0 | 0 / -1.1 | 0 / +1.0 | +0.2 / -0.5 | +0.1 / -0.2 | -0.2 / -0.2 | 0 / -0.9 | 0 / +0.1 |
| O1+peephole2 | -2.8 / +1.0 | +0.5 / -0.7 | 0 / -0.2 | +0.8 / -0.1 | +0.1 / +2.5 | +0.8 / -1.6 | +0.5 / -0.7 | -0.1 / -0.3 | 0 / -0.2 | 0 / -0.2 |
| O1+gcse | 0 / +0.7 | -0.2 / -2.2 | +0.4 / -0.1 | 0 / -1.6 | -2.8 / -0.4 | -0.8 / +1.0 | -0.7 / -0.2 | -0.1 / -0.5 | 0 / +0.1 | -2.0 / -20.1 |
| O1+unswitch | 0 / +0.4 | -0.4 / -1.3 | 0 / 0 | 0 / +0.6 | 0 / +1.4 | 0 / -0.6 | 0 / -1.1 | -0.1 / -0.2 | 0 / -0.3 | 0 / +0.4 |
| O1+schedule-insns2 | 0 / -1.4 | 0 / -6.3 | 0 / +0.7 | 0 / -0.7 | 0 / +1.2 | -0.1 / +0.5 | -0.1 / -0.7 | 0 / -1.5 | 0 / -2.1 | 0 / -0.4 |
| O1+tree-vrp | 0 / +0.3 | 0 / +0.9 | 0 / -0.1 | 0 / -0.6 | -0.1 / +0.9 | 0 / +0.5 | -0.2 / +0.7 | 0 / +0.2 | 0 / 0 | 0 / 0 |
| O1+lra-remat | 0 / +0.5 | 0 / 0 | 0 / +0.1 | 0 / +0.1 | +0.1 / +1.1 | 0 / -0.1 | 0 / -0.1 | 0 / +0.1 | 0 / -0.1 | 0 / +0.2 |
| O1+thread-jumps | 0 / +0.2 | 0 / -0.2 | 0 / +0.1 | 0 / -0.9 | 0 / +1.4 | 0 / +0.3 | 0 / +0.7 | 0 / -0.1 | 0 / 0 | 0 / +0.3 |
| O1+isolate-paths | 0 / +1.0 | 0 / +0.6 | 0 / +0.3 | 0 / +1.2 | 0 / +1.2 | 0 / -0.2 | 0 / +0.9 | 0 / +0.6 | 0 / -0.1 | 0 / +0.1 |
| O1+switch-conv | 0 / +0.2 | 0 / -0.1 | 0 / 0 | 0 / +2.2 | 0 / +0.9 | 0 / +0.2 | 0 / +2.6 | 0 / +0.5 | 0 / -0.2 | 0 / +0.1 |
| O1+hoist-adjacent-loads | 0 / +0.1 | 0 / +0.1 | 0 / +0.2 | 0 / +0.5 | 0 / +1.1 | 0 / -0.2 | 0 / -0.4 | 0 / +0.1 | 0 / +0.1 | 0 / +0.1 |
| O1+tree-tail-merge-crossjumping | 0 / +1.0 | 0 / -3.6 | 0 / 0 | 0 / +1.1 | -0.1 / +0.5 | 0 / -1.9 | 0 / +0.5 | 0 / -0.7 | 0 / 0 | 0 / 0 |
| O1+store-merging | 0 / +0.9 | 0 / +0.6 | 0 / 0 | 0 / -0.7 | +0.1 / +1.0 | 0 / -0.8 | 0 / -0.2 | 0 / 0 | 0 / -0.1 | 0 / 0 |
| O1+strict-aliasing | -1.4 / -6.3 | -0.2 / -4.4 | 0 / -0.1 | +1.6 / -0.6 | -0.2 / +0.3 | +0.6 / +1.2 | +0.3 / +0.3 | +0.1 / -2.1 | 0 / -0.1 | 0 / +0.1 |
| O1+align | 0 / +0.9 | +0.4 / +1.9 | 0 / -0.1 | 0 / -1.3 | +0.1 / +1.7 | +0.2 / -2.3 | +0.1 / -1.9 | +0.1 / -0.2 | 0 / -0.2 | 0 / +0.2 |
| O1+ipa-cp | 0 / +0.9 | 0 / +1.3 | 0 / 0 | 0 / -1.0 | -1.5 / -1.5 | +1.1 / -0.6 | +0.9 / -0.2 | +0.2 / +0.1 | +0.8 / +0.1 | 0 / +0.1 |
| O1+tree-pre | 0 / +0.4 | -0.2 / +1.4 | +0.5 / +2.3 | +0.2 / -1.6 | +0.6 / -2.2 | +1.3 / -2.4 | +1.0 / -0.1 | +0.4 / 0 | 0 / -0.2 | -1.9 / -20.2 |
<!-- /gccstudy -->

<!-- gccstudy:o1minus -->
| variant | zlib | zstd | mbedtls | lua | lua_mix | sqlite | sqlite_mix | five (geo) | loops (geo) | PolyBench (geo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| O1-no-inline | 0 / +0.4 | +90.1 / +262.4 | 0 / 0 | +5.2 / +2.3 | +0.4 / +4.4 | +5.7 / +2.9 | +5.2 / +3.9 | +16.2 / +30.8 | -73.4 / -73.4 | 0 / -0.2 |
| O1-no-inline-functions-called-once | 0 / +0.9 | +10.6 / +23.6 | 0 / -0.1 | -2.4 / -0.4 | +0.1 / +2.1 | +5.7 / +2.8 | +5.2 / +4.5 | +2.7 / +5.0 | -73.4 / -73.4 | 0 / -0.2 |
| O1-no-tree-loop-optimize | +0.1 / +1.4 | +0.9 / +1.6 | +7.5 / +11.7 | 0 / +0.9 | +0.2 / +0.2 | +0.4 / +0.8 | +0.3 / +2.0 | +1.7 / +3.2 | +23.1 / +10.9 | +29.1 / +5.5 |
| O1-no-omit-frame-pointer | +0.4 / +0.7 | +0.4 / -2.5 | +3.1 / +2.4 | +1.4 / +2.0 | +7.9 / +2.2 | +3.0 / +0.3 | +3.4 / +1.5 | +1.7 / +0.6 | 0 / +0.1 | 0 / 0 |
| O1-no-ivopts | +0.1 / +1.8 | +0.8 / +2.5 | +7.2 / +12.6 | 0 / +2.3 | +0.2 / +0.5 | +0.2 / -1.5 | +0.1 / +0.6 | +1.6 / +3.4 | +23.2 / +10.9 | +30.1 / +6.0 |
| O1-no-tree-ter | +3.4 / +4.1 | +0.9 / -3.7 | +2.2 / +2.3 | 0 / +1.7 | +0.2 / +1.6 | +1.0 / -1.4 | +1.1 / -0.1 | +1.5 / +0.6 | 0 / +0.1 | 0 / +0.3 |
| O1-no-tree-forwprop | +0.3 / +1.3 | 0 / -2.8 | +0.7 / +0.5 | +4.2 / +3.5 | +1.0 / +2.4 | +1.0 / -1.0 | +0.7 / -0.9 | +1.2 / +0.3 | 0 / 0 | 0 / +0.4 |
| O1-no-jump-tables | 0 / +0.3 | 0 / +2.1 | 0 / 0 | 0 / +1.2 | +0.1 / +0.8 | +5.9 / +5.0 | +5.5 / +3.4 | +1.2 / +1.7 | 0 / -0.2 | 0 / +0.1 |
| O1-no-tree-coalesce-vars | +1.9 / -1.2 | +3.0 / -4.8 | 0 / -0.1 | 0 / +0.3 | -0.8 / -0.1 | +0.6 / +2.8 | +0.4 / +0.8 | +1.1 / -0.6 | 0 / -0.2 | 0 / 0 |
| O1-no-tree-sink | +1.8 / +1.5 | +2.2 / -3.3 | 0 / -0.1 | +0.4 / -0.4 | +0.4 / +1.9 | +0.5 / -1.2 | +0.3 / -0.9 | +1.0 / -0.7 | 0 / -0.1 | 0 / 0 |
| O1-no-tree-ch | -0.1 / +0.5 | +0.7 / -4.6 | +2.2 / +3.4 | +0.8 / +1.5 | +0.2 / +0.5 | +0.7 / -0.9 | +0.3 / +1.1 | +0.9 / -0.1 | 0 / +0.2 | +0.8 / -0.1 |
| O1-no-tree-sra | 0 / 0 | +3.7 / +11.8 | 0 / 0 | 0 / -0.5 | -0.1 / +1.2 | +0.1 / +0.2 | +0.1 / -1.0 | +0.7 / +2.2 | 0 / 0 | 0 / 0 |
| O1-no-tree-dominator-opts | 0 / +1.0 | -0.3 / +0.5 | -0.2 / 0 | +3.6 / -3.0 | -0.1 / +2.5 | +0.4 / -0.5 | +0.7 / +1.1 | +0.7 / -0.4 | 0 / 0 | 0 / +0.2 |
| O1-no-move-loop-invariants | +2.8 / +3.4 | +0.1 / -4.4 | -0.1 / +0.7 | 0 / +0.6 | +0.1 / +0.9 | +0.2 / -2.2 | +0.2 / -1.1 | +0.6 / -0.4 | 0 / +4.5 | +1.6 / +12.5 |
| O1-no-cprop-registers | +1.4 / +0.6 | 0 / -5.0 | +0.5 / +0.2 | +0.2 / -0.5 | +0.4 / +0.1 | +0.6 / -1.4 | +0.5 / -1.0 | +0.6 / -1.2 | 0 / -0.1 | 0 / +0.1 |
| O1-no-shrink-wrap | 0 / +0.5 | 0 / +0.8 | 0 / -0.1 | 0 / -2.2 | +0.9 / +4.5 | +2.5 / -1.3 | +2.0 / -0.2 | +0.5 / -0.5 | 0 / -0.2 | 0 / +0.1 |
| O1-no-forward-propagate | -0.1 / -0.1 | +1.5 / -4.6 | 0 / -0.1 | 0 / -2.0 | 0 / +0.7 | +0.5 / -0.9 | +0.4 / -1.6 | +0.4 / -1.6 | 0 / -0.2 | 0 / +0.2 |
| O1-no-compare-elim | +1.4 / +0.5 | 0 / -0.3 | 0 / 0 | 0 / -1.1 | +0.1 / +0.9 | +0.4 / +0.3 | +0.3 / -0.5 | +0.4 / -0.1 | 0 / -0.3 | 0 / 0 |
| O1-no-tree-fre | 0 / +0.9 | +0.9 / -0.1 | 0 / 0 | 0 / -0.4 | -0.2 / +0.8 | +0.2 / -0.6 | 0 / -0.2 | +0.2 / -0.1 | -0.7 / +6.4 | 0 / +0.1 |
| O1-no-dce | 0 / +1.0 | +0.2 / +2.0 | 0 / +0.4 | 0 / -1.0 | +0.1 / +0.9 | +0.5 / +0.5 | +0.3 / +1.9 | +0.2 / +0.6 | 0 / -0.1 | 0 / 0 |
| O1-no-guess-branch-probability | +0.2 / +2.3 | +0.7 / -2.6 | -1.1 / 0 | -0.4 / -2.2 | +2.4 / +1.8 | +1.3 / +3.0 | +1.6 / +2.9 | +0.1 / +0.1 | +6.8 / +14.4 | +1.6 / +13.1 |
| O1-no-reorder-blocks | -1.4 / +2.2 | 0 / -5.6 | 0 / +0.2 | +1.2 / +1.2 | +1.3 / -2.9 | +0.7 / +4.5 | +1.0 / +3.5 | +0.1 / +0.5 | 0 / -0.2 | 0 / -0.2 |
| O1-no-tree-dse | 0 / +0.7 | 0 / +2.3 | 0 / +0.4 | 0 / +2.2 | 0 / +1.5 | +0.4 / +2.1 | +0.3 / +0.6 | +0.1 / +1.5 | 0 / +0.1 | 0 / +0.2 |
| O1-no-split-wide-types | 0 / 0 | 0 / -0.2 | 0 / -0.1 | 0 / -0.1 | 0 / +0.9 | +0.1 / +0.6 | +0.1 / -0.3 | 0 / 0 | 0 / -0.1 | 0 / 0 |
| O1-no-tree-copy-prop | 0 / +0.1 | 0 / -0.1 | +0.1 / +0.3 | 0 / -0.7 | 0 / +1.1 | 0 / -0.4 | +0.1 / -0.3 | 0 / -0.2 | 0 / -0.1 | 0 / 0 |
| O1-no-if-conversion2 | 0 / -0.3 | 0 / -0.3 | 0 / 0 | 0 / -1.0 | 0 / +1.0 | +0.1 / -1.0 | 0 / -1.1 | 0 / -0.5 | 0 / 0 | 0 / -0.1 |
| O1-no-tree-slsr | 0 / +0.6 | -0.1 / -0.1 | 0 / +0.1 | 0 / -1.2 | +0.1 / +1.1 | +0.1 / +0.7 | +0.1 / +0.3 | 0 / 0 | 0 / -0.2 | 0 / 0 |
| O1-no-tree-ccp | 0 / +0.7 | 0 / -0.2 | 0 / 0 | 0 / -1.0 | 0 / +1.0 | +0.1 / -0.7 | 0 / -0.6 | 0 / -0.2 | 0 / +0.1 | 0 / +0.2 |
| O1-no-combine-stack-adjustments | 0 / -0.2 | 0 / +1.7 | 0 / -0.1 | 0 / +1.7 | 0 / +1.0 | 0 / -0.1 | 0 / -0.9 | 0 / +0.6 | 0 / -0.2 | 0 / +0.3 |
| O1-no-dse | 0 / +0.3 | 0 / +0.9 | 0 / -0.1 | 0 / -1.3 | 0 / +1.2 | 0 / +0.1 | 0 / -0.5 | 0 / 0 | 0 / +0.3 | 0 / +0.2 |
| O1-no-defer-pop | 0 / +0.1 | 0 / -0.2 | 0 / +0.1 | 0 / -1.1 | 0 / +0.8 | 0 / -0.5 | 0 / -1.3 | 0 / -0.3 | 0 / -0.1 | 0 / +0.1 |
| O1-no-ipa-profile | 0 / +0.3 | 0 / +0.2 | 0 / 0 | 0 / -1.0 | 0 / +0.7 | 0 / +0.3 | 0 / +0.4 | 0 / 0 | 0 / -0.3 | 0 / -0.1 |
| O1-no-ssa-backprop | 0 / -0.2 | 0 / -0.1 | 0 / 0 | 0 / -0.1 | -0.1 / +0.9 | 0 / 0 | 0 / +0.5 | 0 / 0 | 0 / -0.1 | 0 / 0 |
| O1-no-branch-count-reg | 0 / +0.3 | 0 / +0.1 | 0 / +0.1 | 0 / -0.2 | 0 / +1.3 | 0 / -0.2 | 0 / +0.3 | 0 / 0 | 0 / -0.1 | 0 / +0.2 |
| O1-no-ipa-reference | 0 / -0.1 | 0 / -0.2 | 0 / 0 | 0 / -0.2 | 0 / +0.8 | 0 / +0.5 | 0 / +0.2 | 0 / 0 | 0 / -0.1 | 0 / -0.2 |
| O1-no-tree-bit-ccp | 0 / +0.3 | 0 / +1.9 | 0 / 0 | 0 / -1.0 | 0 / +0.9 | 0 / +0.6 | 0 / 0 | 0 / +0.4 | 0 / -0.2 | 0 / +0.1 |
| O1-no-tree-builtin-call-dce | 0 / 0 | 0 / -0.1 | 0 / -0.1 | 0 / -0.5 | 0 / +0.7 | 0 / -0.2 | 0 / +0.2 | 0 / -0.2 | 0 / -0.3 | 0 / 0 |
| O1-no-auto-inc-dec | 0 / -0.2 | 0 / -0.3 | 0 / 0 | 0 / -1.0 | +0.1 / +1.2 | 0 / +0.3 | 0 / +1.2 | 0 / -0.2 | 0 / -0.2 | 0 / -0.1 |
| O1-no-tree-phiprop | 0 / +0.1 | 0 / -0.1 | 0 / 0 | 0 / +10.1 | 0 / +0.8 | 0 / 0 | 0 / -1.0 | 0 / +2.0 | 0 / -0.4 | 0 / 0 |
| O1-no-tree-dce | 0 / +0.4 | 0 / +0.4 | 0 / +0.2 | 0 / -1.7 | +0.1 / +1.5 | 0 / +0.6 | 0 / -0.5 | 0 / 0 | 0 / -0.1 | 0 / +0.2 |
| O1-no-ipa-pure-const | 0 / +0.3 | 0 / +2.3 | 0 / +0.2 | 0 / +0.2 | +0.1 / -0.5 | -0.2 / -0.7 | -0.3 / +0.4 | 0 / +0.5 | 0 / -0.1 | 0 / +0.1 |
| O1-no-tree-loop-ivcanon | 0 / -0.1 | 0 / -0.2 | -0.2 / 0 | 0 / -0.5 | 0 / +1.1 | 0 / -0.2 | 0 / +1.1 | 0 / -0.2 | 0 / -0.3 | 0 / +0.1 |
| O1-no-tree-pta | 0 / +0.3 | -0.6 / +2.5 | 0 / -0.1 | 0 / -1.2 | +0.1 / +0.9 | +0.3 / -0.9 | +0.3 / -0.7 | -0.1 / +0.1 | 0 / 0 | 0 / 0 |
| O1-no-early-inlining | 0 / +0.1 | -0.4 / -1.5 | 0 / 0 | 0 / -0.7 | -0.1 / +1.0 | 0 / -0.3 | 0 / 0 | -0.1 / -0.5 | 0 / -0.1 | 0 / 0 |
| O1-no-ipa-modref | 0 / +0.5 | -0.6 / +0.7 | 0 / 0 | 0 / +1.2 | 0 / -0.1 | +0.1 / +1.1 | +0.3 / -0.2 | -0.1 / +0.7 | 0 / -0.3 | 0 / 0 |
| O1-no-tree-scev-cprop | 0 / -0.1 | 0 / -0.2 | -0.9 / -0.9 | 0 / -1.0 | +0.1 / +1.9 | 0 / +0.3 | 0 / -0.7 | -0.2 / -0.4 | 0 / -0.3 | 0 / +0.1 |
| O1-no-if-conversion | -1.4 / -3.4 | +0.4 / -3.8 | 0 / 0 | 0 / -0.5 | -2.8 / +0.5 | -0.4 / -1.0 | -0.3 / -0.4 | -0.3 / -1.7 | 0 / -0.4 | 0 / 0 |
| O1-no-ssa-phiopt | 0 / -0.3 | -0.2 / -0.8 | 0 / -0.1 | -1.6 / -3.0 | +0.1 / +0.4 | +0.1 / -1.1 | 0 / -0.8 | -0.4 / -1.0 | +0.1 / +5.5 | 0 / 0 |
| O1-no-tree-loop-im | 0 / +0.7 | 0 / -2.7 | -2.1 / +1.1 | 0 / +2.1 | +0.1 / +1.4 | +0.1 / -1.0 | +0.2 / -0.4 | -0.4 / 0 | 0 / 0 | +7.9 / +2.6 |
| O1-no-tree-reassoc | -0.9 / +0.7 | 0 / -1.4 | -2.3 / +4.6 | 0 / +1.1 | -0.1 / +1.1 | 0 / -0.4 | +0.1 / +0.7 | -0.6 / +0.9 | 0 / -0.2 | 0 / 0 |
<!-- /gccstudy -->

### 1.10 Loop kernels and PolyBench per kernel (ratio to gcc -O3)

<!-- gccstudy:kernels -->
| kernel | O0 | O1 | O2 | O3-znver4 | O3-no-tree-loop-vectorize | O3-no-ivopts | O3-unroll-all | gpucc-9867434 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| loops:sum_u32 | 4.80x / 10.89x | 2.00x / 3.03x | 1.00x / 1.01x | 0.30x / 0.60x | 2.00x / 3.19x | 1.10x / 1.32x | 0.74x / 0.99x | 2.40x / 2.89x |
| loops:dot_i32 | 2.86x / 3.06x | 1.00x / 1.05x | 1.00x / 1.01x | 0.27x / 0.22x | 1.00x / 1.00x | 1.14x / 1.25x | 0.63x / 0.87x | 1.29x / 1.32x |
| loops:saxpy_f32 | 12.16x / 3.06x | 3.41x / 0.50x | 0.97x / 0.17x | 1.00x / 1.00x | 1.00x / 1.00x | 1.00x / 1.00x | 0.56x / 1.00x | 5.84x / 0.93x |
| loops:dot_f64 | 5.71x / 8.02x | 1.71x / 2.00x | 1.00x / 1.01x | 0.25x / 0.25x | 1.71x / 2.01x | 1.14x / 1.00x | 0.63x / 1.01x | 3.14x / 2.00x |
| loops:matmul_f64 | 13.02x / 18.05x | 2.54x / 2.07x | 1.46x / 1.18x | 0.16x / 0.69x | 1.99x / 2.01x | 1.55x / 1.38x | 0.76x / 0.88x | 8.32x / 7.33x |
| loops:stencil_f32 | 21.27x / 17.15x | 2.84x / 2.91x | 3.12x / 2.92x | 0.18x / 0.74x | 3.12x / 2.93x | 1.42x / 1.03x | 0.83x / 1.01x | 15.88x / 10.76x |
| loops:histogram | 3.20x / 4.26x | 1.00x / 1.03x | 1.00x / 1.02x | 1.00x / 1.03x | 1.00x / 1.01x | 1.20x / 1.10x | 0.48x / 0.99x | 2.00x / 1.90x |
| loops:prefix_sum | 4.80x / 5.57x | 1.00x / 1.39x | 1.00x / 1.04x | 1.00x / 1.03x | 1.00x / 1.05x | 1.20x / 1.16x | 0.48x / 0.91x | 2.40x / 1.82x |
| loops:xorshift_mix | 1.94x / 2.62x | 1.00x / 1.00x | 1.00x / 1.00x | 1.00x / 1.00x | 1.00x / 1.00x | 1.12x / 1.00x | 0.86x / 1.00x | 1.44x / 1.05x |
| loops:count_if | 6.23x / 26.27x | 3.67x / 5.34x | 1.00x / 1.00x | 0.31x / 0.50x | 3.67x / 4.42x | 1.08x / 1.00x | 0.78x / 0.81x | 3.70x / 13.13x |
| loops:byte_scale | 6.48x / 19.55x | 2.46x / 2.24x | 1.19x / 1.18x | 1.00x / 1.00x | 1.00x / 1.00x | 1.01x / 0.99x | 0.20x / 0.28x | 5.42x / 3.44x |
| loops:nbody_f64 | 5.48x / 6.72x | 1.74x / 1.75x | 1.00x / 1.02x | 0.61x / 0.69x | 1.68x / 1.60x | 1.10x / 1.08x | 0.95x / 1.01x | 4.64x / 3.80x |
| pb:gemm | 9.95x / 13.00x | 1.99x / 2.30x | 1.99x / 2.34x | 0.19x / 0.57x | 1.99x / 2.32x | 1.37x / 1.52x | 0.66x / 0.88x | 6.96x / 6.76x |
| pb:heat-3d | 14.96x / 11.99x | 1.70x / 1.87x | 1.70x / 1.87x | 0.18x / 0.59x | 1.70x / 1.86x | 1.32x / 1.10x | 0.92x / 1.06x | 12.64x / 11.16x |
| pb:lu | 4.72x / 4.70x | 1.13x / 3.91x | 1.00x / 1.00x | 1.00x / 1.00x | 1.00x / 1.00x | 1.31x / 1.07x | 0.58x / 1.00x | 3.79x / 6.03x |
| pb:fdtd-2d | 8.54x / 8.59x | 1.69x / 1.70x | 1.69x / 1.72x | 0.18x / 0.71x | 1.69x / 1.71x | 1.41x / 1.19x | 0.77x / 1.02x | 8.48x / 7.83x |
| pb:floyd-warshall | 4.32x / 3.84x | 1.00x / 0.95x | 1.00x / 0.94x | 1.00x / 0.76x | 1.00x / 0.94x | 1.11x / 1.01x | 0.70x / 0.75x | 4.39x / 4.38x |
| pb:jacobi-2d | 8.92x / 7.00x | 1.42x / 1.55x | 1.42x / 1.56x | 0.18x / 0.68x | 1.42x / 1.54x | 1.43x / 1.06x | 0.83x / 1.00x | 8.50x / 6.18x |
<!-- /gccstudy -->

- Kernels that gcc -O3 does not vectorise with SSE2 (the `-fno-tree-loop-vectorize` column is 1.00x): dot_i32,
  histogram, prefix_sum, xorshift_mix, lu, floyd-warshall. gpucc is at 1.3x to 4.4x on those too, so the kernel
  gap is not only the vectoriser: it is the same register and addressing work as on the programs, inside loops.
- Unrolling every loop (`-funroll-loops` without the x86 small-loop restriction) removes 30% to 50% of the
  instructions of the kernels that were not vectorised, but cycles follow only on some (floyd-warshall 0.75x,
  dot_i32 0.87x, prefix_sum 0.91x; histogram and lu unchanged).
- One outlier in the reference: saxpy_f32 at -O3 needs about as many cycles as instructions and six times the
  cycles of the -O2 code with the same instruction count. The cause was not investigated (the two float arrays
  come from consecutive `malloc` calls of the same size, which invites address aliasing between the load and
  store streams). It makes gpucc's saxpy look level with -O3 in cycles at 5.8x the instructions; against -O2 it
  is not.

### 1.11 What GCC's passes did, statically, in the hot files (-fdump-statistics, gcc -O3)

| counter | sqlite3.c | lvm.c (Lua) | zstd_double_fast.c | zstd_decompress_block.c |
|---|---:|---:|---:|---:|
| combine: successful merges of 2-3 instructions into one | 22,479 | 613 | 1,024 | 769 |
| CCP: copies propagated / statements removed | 22,528 / 21,816 | 560 / 596 | 2,133 / 580 | 600 / 557 |
| FRE: redundant computations and loads eliminated | 13,694 | 412 | 289 | 666 |
| PRE: eliminated / inserted on a path / hoisted | 10,614 / 9,641 / 2,643 | 76 / 47 / 35 | 690 / 393 / 319 | 384 / 270 / 99 |
| jumps threaded (all threading passes) | 13,945 | 367 | 280 | 136 |
| forwprop: statements removed | 5,208 | 974 | 62 | 653 |
| sink: statements moved into the branch that uses them | 3,978 | 67 | 540 | 574 |
| SRA: aggregate expressions replaced by scalars | 606 | 0 | 0 | 834 |
| loops vectorised | 0 listed | 0 | 19 | 27 |
| calls inlined (-fopt-info-inline lines) | not counted | not counted | 240 | 201 |

The static counts are large for passes whose removal costs nothing at run time (jump threading: 13,945 jumps
in SQLite, 0% of instructions): most of GCC's work happens in code that the benchmarks do not execute often.

### 1.12 Absolute counters for gcc -O3

<!-- gccstudy:abs -->
| workload | instructions | cycles | IPC | branches | branch misses | hot .text bytes |
|---|---:|---:|---:|---:|---:|---:|
| zlib | 5036038108 | 1286925834 | 3.91 | 525011547 | 419072 | 108156 |
| zstd | 1699928424 | 367718536 | 4.62 | 190204749 | 28276 | 447493 |
| mbedtls | 4117910378 | 779468664 | 5.28 | 27307759 | 20007 | 10943 |
| lua | 7002840623 | 1743959465 | 4.02 | 1090021642 | 3592387 | 315784 |
| lua_mix | 61528928 | 18584297 | 3.31 | 15392203 | 142698 | 315784 |
| sqlite | 4536121227 | 1650819307 | 2.75 | 1032542701 | 570892 | 1394496 |
| sqlite_mix | 346652916 | 146139680 | 2.37 | 78422289 | 424721 | 1394496 |
| loops:sum_u32 | 524288667 | 79572768 | 6.59 |  |  |  |
| loops:dot_i32 | 1468007862 | 378466352 | 3.88 |  |  |  |
| loops:saxpy_f32 | 431029923 | 451146637 | 0.96 |  |  |  |
| loops:dot_f64 | 734004309 | 315451483 | 2.33 |  |  |  |
| loops:matmul_f64 | 372008674 | 67904047 | 5.48 |  |  |  |
| loops:stencil_f32 | 294645726 | 74092527 | 3.98 |  |  |  |
| loops:histogram | 1048580329 | 223956916 | 4.68 |  |  |  |
| loops:prefix_sum | 524288176 | 115345128 | 4.55 |  |  |  |
| loops:xorshift_mix | 1677722670 | 419593622 | 4.00 |  |  |  |
| loops:count_if | 629146817 | 104937777 | 6.00 |  |  |  |
| loops:byte_scale | 852193165 | 214321489 | 3.98 |  |  |  |
| loops:nbody_f64 | 325680419 | 91546117 | 3.56 |  |  |  |
| pb:gemm | 5310913407 | 889925191 | 5.97 |  |  | 2303 |
| pb:heat-3d | 143968455 | 32036322 | 4.49 |  |  | 2991 |
| pb:lu | 171864346 | 54625871 | 3.15 |  |  | 1927 |
| pb:fdtd-2d | 82142251 | 16354851 | 5.02 |  |  | 2910 |
| pb:floyd-warshall | 1129256225 | 256509853 | 4.40 |  |  | 1072 |
| pb:jacobi-2d | 86900045 | 20614482 | 4.22 |  |  | 1887 |
<!-- /gccstudy -->

### 1.13 Top passes by measured worth

Worth = executed instructions lost when the pass is removed (leave-one-out at -O3 unless noted); cycles in
parentheses where they differ from the instruction figure by more than the noise.

| # | pass or group | five programs | worst program | loops.c | PolyBench | how measured |
|---:|---|---:|---|---:|---:|---|
| 1 | the unswitchable -O1 core: scalars in SSA names, expansion, combine, local CSE, IRA/LRA | 2.83x to 1.70x (to 1.24x with 2 and 6) | zstd 5.0x to 2.4x | 5.9x to 2.5x | 7.8x to 3.3x | -O0 vs bare -O1 |
| 2 | inlining (all of it) | +11.4% (+29% cycles) | zstd +54% (+191% cycles) | -72% (see note) | 0 | -fno-inline; at -O1: +16%, zstd +90% |
| 3 | loop header copying (do-while form) | +1.5% | mbedtls +3.4% | +86% | +43% | -fno-tree-ch |
| 4 | loop vectoriser | +2.8% | zlib +9.3% | +50% | +42% | -fno-tree-loop-vectorize; with AVX-512: loops.c 0.47x, PolyBench 0.33x of -O3 |
| 5 | induction-variable optimisation | +0.8% | mbedtls +2.8% (+7.2% at -O1) | +16% | +32% | -fno-ivopts |
| 6 | switch lowering: jump tables | +1.3% | SQLite +6.7%; +123% on the bare core | 0 | 0 | -fno-jump-tables; bare -O1 +jump-tables |
| 7 | static branch probabilities (drive layout, inlining, spill weights) | +2.8% | lua_mix +7.6%; SQLite 2.9x to 1.4x on the bare core | +1.1% | 0 | -fno-guess-branch-probability |
| 8 | registers: 9 instead of 15 | +6.5% | SHA-256 +10.5% | 0 | 0 | -ffixed-r10..r15 |
| 9 | caller-save allocation (values in call-clobbered registers across calls) | +1.8% | Lua +6.8% | 0 | 0 | -fno-caller-saves |
| 10 | if-conversion, all forms | -0.7% | zlib +3.3% | +16% (+54% cycles) | 0 | group; zlib part is if-conversion for the vectoriser |
| 11 | loop-invariant motion incl. store motion | 0 | zlib +2.5% (RTL) | +8.9% | 0 (-26% on the bare core) | -fno-tree-loop-im, -fno-move-loop-invariants |
| 12 | expression substitution at expansion (TER) and RTL forward propagation | +1.4% | SHA-256 +2.8%; Lua -8.5% on the bare core | 0 (-8% bare) | 0 | -fno-tree-ter; bare +tree-ter, +forward-propagate |
| 13 | frame-pointer omission | +1.4% | Lua +2.6% | 0 | 0 | -fno-omit-frame-pointer |
| 14 | late combine, redundant-extension elimination | +1.1%, +1.0% | SHA-256 +3.6%, zstd +2.2% | 0 | 0 | -fno-late-combine-instructions, -fno-ree |
| 15 | sinking, shrink-wrapping | +0.6%, +0.6% | zlib +2.3%, lua_mix +5.9% | +5.9%, 0 | 0 | -fno-tree-sink, -fno-shrink-wrap |

Note on row 2: without inlining loops.c executes 72% *fewer* instructions, because the kernels stay separate
small functions and are vectorised more aggressively than when they are inlined into `main`; gpucc met the same
effect from the other side (commit 9867434 stopped inlining helpers that contain loops).

Below the table: SSA redundancy elimination as a group (FRE+PRE+DOM+GCSE) 0.1%, jump threading as a group 0%,
all IPA passes other than the inliner -0.4%, peephole2 0.4% (Lua 2.8%), sibling calls 0.1% (lua_mix 1.5%), block
reordering and alignment 0% of instructions.

## 2. The passes: what they do, what they need, what ports

Source: GCC 16.2.1 (`releases/gcc-16`), directory `gcc/`. File and function names are pointers for whoever
implements a port; the descriptions are in this document's own words and no GCC code, comment, table or
machine-description pattern is reproduced. **GCC is GPLv3 and gpucc-lab is MIT: implement from the idea, from
the cited paper, or from LLVM (Apache-2.0 with LLVM exception), not from GCC's text.** The function names were
checked against the 16.2.1 tree; the inliner's decision code, IRA's design notes, the invariant-motion driver,
the jump-table and if-conversion profitability tests were read in full, the other passes were read for
structure and checked against their `-fdump-statistics` counters on our files (table 1.11).

Classification:
(a) already in gpucc, (b) ports directly as an in-place pass over the x86-level IR, (c) needs infrastructure
(**F** = front-end facts in the IR, **I** = insertion of ops, **V** = virtual registers, see section 3),
(d) belongs in the code generator or the source level, (e) not worth it here.
Benefit = executed instructions on the five programs / loops.c / PolyBench from section 1.
Effort: small = days of one agent job, medium = one job of the size of today's regalloc, large = several.
Compile-time risk is against the optimizer stage of about 75 ms on SQLite.

Facts about gpucc that the classification rests on (checked in `src/gpu_ir.cuh`, `src/gpu_ir_opt2.cuh`,
`src/gpu_func_codegen.cuh`): an op is 16 bytes (opcode, two register bytes, flags, a 32-bit aux, a 64-bit
immediate) and already names a physical register; IR indices are branch targets, so opt2 rewrites in place or
turns ops into NOPs; value tracking is local to one of the 32 chunks a function is cut into and knows constants,
base+offset, copies, zero extension and up to 12 frame slots; the frame-slot allocator handles the 32 most-used
slots, gives each allocation unit one register for its whole life and cannot split a live range; a load through
a pointer is never removed because nothing says what it may alias.

### 2.1 Getting values into registers

**1. Scalars as SSA names, expression substitution, expansion** (always on from -O1; `tree-into-ssa.cc`,
`tree-ssa-coalesce.cc: coalesce_ssa_name`, `tree-ssa-ter.cc: find_replaceable_exprs`,
`cfgexpand.cc: expand_gimple_basic_block`, `partition_stack_vars`).
Needs: the CFG, dominance frontiers, and for each local the fact that its address is not taken.
Does: every local whose address never escapes stops being a memory object and becomes a set of values, one per
assignment, joined at merges. When leaving SSA the values of one variable are glued back into as few virtual
registers as their live ranges allow. A value with one use in the same block is not given a register at all:
its expression is substituted into the use, so the expander sees a tree and can pick an addressing mode or a
combined instruction for it. Locals that do stay in memory share stack slots when their scopes do not overlap.
Profit: no load or store for a scalar anywhere; the allocator later sees one live range per value instead of one
slot per variable. Reference: Cytron et al. 1991 (SSA construction), Sreedhar et al. 1999 and Boissinot et al.
2009 (leaving SSA); LLVM `mem2reg` (`PromoteMemoryToRegister.cpp`).
Measured: this is the largest part of row 1 of table 1.13. TER alone: +1.4% at -O3, 4.4% on the bare core
(Lua 8.5%, zlib 5.2%).
gpucc: **(c), V.** Today's substitutes are push/pop-to-move conversion and the frame-slot allocator: they recover
registers after the code generator has already chosen memory. stack2 widens that. What it cannot recover in
place: one register per *value* rather than per variable, and expression trees for instruction selection.
Effort: large (it is the architectural change of section 4). Compile-time risk: high if done as a new stage,
offset by removing work from opt2.

**2. Register allocation: IRA and LRA** (`ira.cc: ira`, `ira-build.cc: ira_build`,
`ira-costs.cc: find_costs_and_classes`, `ira-lives.cc: process_bb_node_lives`,
`ira-color.cc: color_pass, push_allocnos_to_stack, assign_hard_reg, improve_allocation`,
`lra.cc: lra`, `lra-constraints.cc: curr_insn_transform, process_alt_operands, inherit_in_ebb, split_reg`,
`lra-assigns.cc`, `lra-spills.cc`, `lra-remat.cc`; flags -fcaller-saves, -fira-*, -flra-remat).
Needs: virtual registers, liveness, the loop tree, execution-frequency estimates per block, for each instruction
the register classes its operands accept.
Does: computes for every virtual register a cost per register class and per hard register (memory cost weighted
by block frequency; a call-clobbered register costs a save and restore around every call in the live range;
a register that is the other side of a copy gets a bonus). Builds conflicts from live ranges. Colours by
Chaitin-Briggs with optimistic colouring, region by region from the outermost loop inwards, so a value can sit
in memory outside a hot loop and in a register inside it (live-range splitting at loop borders). Coalescing is
not a separate step: copies only lower the cost of giving both sides the same register. After colouring it
tries to improve single assignments. LRA then makes every instruction satisfy its operand constraints, inserting
reloads, reusing a reload within an extended block (inheritance), splitting a register around a region where it
conflicts, recomputing a cheap value instead of reloading it (rematerialisation), and assigning spill slots that
are shared between non-overlapping ranges. Reference: Briggs, Cooper, Torczon 1994; Makarov, "The Integrated
Register Allocator for GCC" (GCC Summit 2007); for a cheaper design Poletto and Sarkar 1999 (linear scan) and
Wimmer and Franz 2010 (linear scan on SSA), LLVM `RegAllocGreedy.cpp`.
Measured: part of row 1. Separately: caller-save allocation +1.8% (Lua +6.8%); priority instead of
graph-colouring order +2.3% (SHA-256 +6.2%); 9 registers instead of 15: +6.5%; rematerialisation, slot sharing,
hoist pressure, regional variants: 0.
gpucc: **(a) in part**, by the frame-slot allocator and stack2. What GCC's does that theirs will miss:
(i) cost-driven choice between a call-clobbered register with saves and a call-preserved one, per value;
(ii) spill weights from loop depth, so the right values lose when registers run out; (iii) splitting a range
at loop borders and around calls; (iv) copy-driven register preference, which is what removes register moves;
(v) every temporary is a candidate, not only the 32 most-used frame slots. (ii) needs F, (iii) needs I, (iv) and
(v) need V or the temporary-renaming pass of roadmap step 3.
(2026-12-31: (iii) and most of the 32-slot limit are done, see [ranges.md](ranges.md); (i) is open.)
Effort: medium for (i), (ii), (iv) on the current allocator; large for the full thing. Risk: medium (an
allocation unit count above 64 changes the bit-per-slot dataflow into something wider).

**3. Scalar replacement of aggregates** (`tree-sra.cc: scan_function, analyze_all_variable_accesses,
sra_modify_function_body`; `ipa-sra.cc` for parameters).
Needs: types and field offsets of local aggregates, the set of accesses to each, escape information.
Does: a local struct or small array whose address does not escape and which is only read and written field by
field is replaced by one scalar per field; copies of whole structs become copies of the scalars.
Measured: -fno-tree-sra 0 at -O3 and at most 3.7% (zstd) at -O1, because FRE and store-to-load forwarding
cover it when SRA is off. For gpucc the effect is larger than GCC's own ablation says: SHA-256 keeps its eight
working variables in a local array and gpucc executes 2.4 billion frame moves there against 0.1 billion for
gcc -O1.
gpucc: **(d).** The code generator knows the type and whether `&` was applied; it can allocate a local struct
field or a constant-index array element as its own slot from the start, so the slot allocator sees scalars.
Effort: small to medium. Risk: none (fewer ops).

**4. Frame layout: frame-pointer omission, shrink-wrapping, prologue and epilogue** (`function.cc`,
`shrink-wrap.cc: try_shrink_wrapping, try_shrink_wrapping_separate`, target hooks in `config/i386/i386.cc`).
Does: addresses the frame from the stack pointer, which frees one register and removes two instructions per
call; emits no frame at all in a leaf function that needs none; saves a call-preserved register only on the
paths that use it (the early-exit path of a function pays nothing).
Measured: frame pointer +1.4% (Lua +2.6%, SQLite +2.2%; +1.7% at -O1); shrink-wrapping +0.6% (lua_mix +5.9%).
gpucc: **(b).** Every gpucc function, including an empty leaf, runs `push rbp; mov; sub; ... leave`. Dropping
the frame of a leaf function that touches no slot after allocation is an in-place NOP-out. Keeping RBP but
skipping the `sub` when no slot is left is the second step. Full RSP-relative frames are not worth their
complexity here. Effort: small. Risk: none.

**5. Cleanup after allocation** (`regcprop.cc: copyprop_hardreg_forward_1`, `ree.cc: find_and_remove_re`,
`compare-elim.cc: try_eliminate_compare`, `postreload.cc: reload_cse_regs`, `postreload-gcse.cc`).
Does: forwards hard-register copies within a block; deletes a zero or sign extension when the defining
instruction can produce the extended value itself; deletes a compare when the preceding arithmetic already set
the flags; reuses a value still present in another register.
Measured: -fno-ree +1.0% (zstd +2.2%, zlib +1.7%); compare elimination 0.4% at -O1, 13% on SQLite on the bare
core; register copy propagation 0.1-0.6%.
gpucc: **(b)**, largely the tidy job. GCC's version handles an extension whose source is defined in another
block (it walks the reaching definitions) and merges the extension into a load; tidy's is local.
Effort: small. Risk: low.

### 2.2 Expression quality

**6. Folding before code is generated** (`fold-const.cc`, `match.pd`, `gimple-fold.cc`,
`tree-ssa-forwprop.cc: pass_forwprop::execute, forward_propagate_into_comparison`).
Needs: typed expression trees; for the forwprop part, single-use definition chains.
Does: the front end folds every constant subexpression while building the tree, in the type the language gives
it, including through casts and unary operators. A table of several thousand rewrite rules is then applied
wherever an expression is built or changed: algebraic identities, comparison canonicalisation (`!(a == b)`
becomes `a != b`), multiplication and division by constants, narrowing, bit tests. Forward propagation feeds a
definition into its single use so that the rules see larger expressions.
Measured: forwprop +1.2% at -O1 (Lua +4.2%); not separable from the front end otherwise.
gpucc: **(d).** Verified gaps: `~((~(unsigned)0) << 8)` is computed with four instructions at run time (Lua pays
this in every instruction decode), `~` of a constant is not folded, `x * 16` is `imul` plus a sign extension,
`i * 2 + 1` as an index is `imul; add; movslq`, `!(a == b)` materialises two booleans. All of these are
decisions the recursive-descent generator can make when it has the operand in hand: fold if both sides are
constants after casts, pick a shift or `lea` for a constant multiplier, invert a comparison instead of testing
its result, branch on a comparison directly when the context is a condition.
Effort: small to medium, in `gpu_func_codegen.cuh`. Risk: none (fewer ops reach opt2).

**7. The instruction combiner** (`combine.cc: combine_instructions, try_combine, combine_simplify_rtx,
recog_for_combine, make_compound_operation, simplify_comparison`; `late-combine.cc`; `fwprop.cc`).
Needs: within a block, links from each use to the single definition that feeds it; a way to ask "is this
merged instruction valid on the target, and what does it cost".
Does: takes a definition and its only use (up to four instructions in a chain), substitutes, simplifies the
result algebraically, and asks the target whether one instruction matches. This is where a shift and an add
become a scaled address, a load and an add become an add with a memory operand, a compare against zero after an
`and` becomes a `test`, an `and` with a mask after a shift becomes a bit-field extract. Late combine repeats the
idea after allocation for moves and address computations.
Measured: no switch. 22,479 successful merges in sqlite3.c. Late combine alone: +1.1% (SHA-256 +3.6%).
gpucc: **(b).** opt2's value tracking already folds address arithmetic and immediates within a chunk. Missing:
load-plus-operation into a memory operand (stack2 has it for frame slots; pointers too), scaled-index
formation from `imul`/`shl`, compare-with-zero removal after flag-setting arithmetic, three-operand `lea` to
avoid a copy before an add. All are single-use substitutions inside a block and rewrite in place.
Effort: medium. Risk: low to medium (more state in the value pass has slowed the kernel before; a separate
small pass over single-use chains is safer than widening `O2Vals`).

**8. x86 instruction selection and costs** (`config/i386/i386.md` patterns and splitters,
`i386.cc: ix86_rtx_costs, ix86_address_cost, ix86_decompose_address, ix86_legitimate_address_p`,
`i386-expand.cc: ix86_expand_int_movcc, ix86_expand_setcc, ix86_expand_branch`, `expmed.cc: synth_mult,
expand_mult, expand_divmod, choose_multiplier`, tuning in `x86-tune.def` and `x86-tune-costs.h`).
Does: multiplication by a constant as the cheapest sequence of shifts, adds and `lea` (searched with a cost
table per CPU); division by a constant as a multiply-high and shifts (Granlund and Montgomery 1994; Warren,
"Hacker's Delight"); `setcc` directly into the destination, conditional moves for select, `bt` for single-bit
tests, `rorx`/`shlx`/`andn`/`bextr` under BMI, `xor` zeroing placed before the flag-setting instruction, `test`
instead of `cmp $0`, `movzx` avoided by 32-bit operations.
Measured: `-mbmi -mbmi2`: SHA-256 -15% instructions (-4% cycles), others 0. Division and multiplication by
constants are not separable by flag.
gpucc: **(d)** for multiply, divide and select, which the code generator emits; **(b)** for the rest.
Effort: small each. Risk: none.

**9. Local common-subexpression elimination, including loads** (`cse.cc: cse_main, cse_insn, fold_rtx`;
runs at -O1 without a switch; -fcse-follow-jumps, -fgcse are extensions).
Needs: for a memory value, when a store or a call invalidates it. GCC answers with the base object, offset, size
and alias set of both references.
Does: walks an extended basic block (a path without joins) with a hash table of expressions computed so far,
keyed by operator and the value numbers of the operands. A recomputation is replaced by the register that still
holds the value; a load is a recomputation as long as no store that may overlap and no call has intervened.
Constants and copies are propagated on the way and compares against known values folded.
Reference: Cocke and Schwartz value numbering; Briggs, Cooper, Simpson, "Value Numbering" (1997);
LLVM `EarlyCSE.cpp` is the closest small implementation, with the same scoped hash table.
Measured: no switch for the pass itself. Its extensions are worth little (-fcse-follow-jumps +0.1%, -fgcse
+0.5%). The size of the prize for gpucc is the load class of table 1.4: +7% to +33% of gcc's instruction count.
gpucc: **(c), F.** The value pass is this algorithm restricted to registers and 12 frame slots. To cover loads
through pointers it must know whether an intervening store can hit the loaded location. The front end can say:
"field at offset 8 of a `TValue`", "element of the array `W`", "through `char *`". Without that tag every store
kills every remembered load and the pass finds little.
Effort: medium once F exists. Risk: medium (a per-chunk table of remembered loads is exactly the kind of state
that slowed the kernel; give it 8 entries and measure).

**10. Peephole2** (`recog.cc: peephole2_optimize`, patterns in `i386.md`). Window rewrites after allocation
that need a free scratch register or dead flags. Measured: +0.4% (Lua +2.8%). gpucc: **(b)**, opt2's
in-place updates are the same kind of thing. Effort: small, pattern by pattern, only where a profile shows one.

**11. Block copies and stores** (`builtins.cc: expand_builtin_memcpy`, `expr.cc: emit_block_move_hints,
move_by_pieces, store_by_pieces`, `i386-expand.cc: ix86_expand_set_or_cpymem, decide_alg`,
`gimple-ssa-store-merging.cc`). Small constant-size copies become a few wide moves; adjacent narrow stores
merge into one. Measured: forcing library calls for all block operations changes nothing (0.0%); store merging
0. gpucc: **(a)**, small constant copies are already plain moves.

### 2.3 Scalar optimisation across blocks

**12. Constant, copy and range propagation** (`tree-ssa-ccp.cc: ccp_lattice_meet, evaluate_stmt,
bit_value_binop`, engine in `tree-ssa-propagate.cc`; `tree-ssa-copy.cc`; `tree-vrp.cc: execute_ranger_vrp`
with `gimple-range*.cc`, `range-op.cc`).
Needs: SSA; ranges additionally need the CFG with edge conditions.
Does: sparse conditional constant propagation (Wegman and Zadeck 1991) over a lattice that also tracks known
bits; value ranges derived from conditions on the path, used to delete tests and narrow operations.
Measured: -fno-tree-ccp 0, -fno-tree-vrp -0.1%, 0 on the bare core.
gpucc: **(a)** for the local part (constants, known flags, constant branch folding). The global part is **(e)**:
nothing to gain on these programs.

**13. Global redundancy elimination: FRE, DOM, PRE, code hoisting** (`tree-ssa-sccvn.cc: do_rpo_vn,
visit_stmt, vn_reference_lookup, vn_reference_lookup_3`; `tree-ssa-dom.cc` with `tree-ssa-scopedtables.cc`;
`tree-ssa-pre.cc: compute_avail, compute_antic, do_pre_regular_insertion, do_hoist_insertion`).
Needs: SSA with memory versions, dominators, the alias oracle.
Does: value numbering over the whole function in reverse post-order (Cooper and Simpson's SCC-based scheme,
simplified), where a load gets the value of an earlier load or store of the same location if every memory
definition in between can be shown not to alias. PRE additionally inserts a computation on the paths where it
is missing so that it becomes redundant on all (Morel and Renvoise 1979; the SSA formulation is VanDrunen and
Hosking 2004). LLVM: `GVN.cpp`, `NewGVN.cpp`.
Measured: the four together +0.1% at -O3 (zstd +2.5%, SQLite -2.2%); DOM 5.4% on the bare core (SQLite 26%,
the others within 2%); FRE alone 0.
gpucc: the part inside a block is item 9; **the global part is (e)** for these programs. Revisit if a workload
shows up where table 1.4's load class survives item 9.

**14. Dead code and dead stores** (`tree-ssa-dce.cc: mark_stmt_if_obviously_necessary,
propagate_necessity, eliminate_unnecessary_stmts`; `tree-ssa-dse.cc: dse_classify_store`; `dce.cc`, `dse.cc`).
Mark-and-sweep from instructions with effects; a store is dead if every path overwrites it before a read.
Measured: 0 to 0.2% at -O3; RTL DCE 2.5% on the bare core. gpucc: **(a)** (liveness DCE, frame dead stores).

**15. Jump threading** (`tree-ssa-threadbackward.cc: back_threader::maybe_thread_block,
find_paths_to_names, back_threader_profitability::profitable_path_p`; `tree-ssa-threadupdate.cc`;
`cfgcleanup.cc: try_forward_edges`).
Needs: SSA, ranges along a path, block duplication.
Does: finds a path on which a later branch's outcome is already decided and copies the blocks on it so the
path jumps straight to the outcome (Mueller and Whalley 1995; Bodik, Gupta, Soffa 1997).
Measured: all threading off: 0.0% (-2.1% on zstd, i.e. it costs there). 13,945 jumps threaded in sqlite3.c.
gpucc: **(a)** for the cheap case (a jump to a test of a known constant); the rest **(e)**.

**16. If-conversion** (`tree-ssa-phiopt.cc: match_simplify_replacement, value_replacement,
cond_store_replacement`; `ifcvt.cc: noce_try_cmove, noce_try_cmove_arith, noce_try_store_flag, noce_try_addcc,
cond_move_process_if_block, default_noce_conversion_profitable_p`; `tree-ssa-ifcombine.cc`).
Does: a diamond or triangle that only selects between two values becomes straight-line code with a conditional
move, a `setcc`, an add-with-carry or a min/max. Converted when the new sequence costs no more than the branch
it replaces, where the branch's cost depends on its predictability and a per-CPU branch cost.
Measured: 0 on the five programs (zlib +3.3% only through the vectoriser), +16% instructions and +54% cycles
on loops.c (count_if, byte_scale).
gpucc: **(a)** (cmov conversion). GCC's does more forms (store-flag, add-with-carry, conditional store,
conditional load when the address is known safe) and declines when the branch is predictable.

**17. Switch lowering** (`tree-switch-conversion.cc: switch_decision_tree::analyze_switch_statement,
jump_table_cluster::find_jump_tables, can_be_handled, is_beneficial, bit_test_cluster::find_bit_tests,
balance_case_nodes, switch_conversion::expand`).
Does: sorts the case values and partitions them into clusters by dynamic programming: a cluster becomes a jump
table when it has at least 4-5 cases and its value range is at most 8 times its case count (speed setting); a
cluster with few distinct targets and a range within a machine word becomes a bit test; what is left becomes a
decision tree balanced by case probability. Separately, a switch that only assigns constants becomes an
indexed load from a constant array.
Measured: -fno-jump-tables +6.7% on SQLite, 0 elsewhere; on the bare core SQLite goes 2.90x to 1.30x.
Bit tests and switch-to-array: 0.
gpucc: **(b)**, checked by tidy. gpucc emits a binary search for larger switches; a table is one bounds check
and one indirect jump. What tidy should take from GCC: the density rule (so sparse switches keep the tree),
clusters (a dense run inside a sparse switch still gets a table), and weighting the tree by which cases sit in
loops when no table is used. Effort: small to medium (the table is data, so it needs relocations from the
encoder). Risk: low.

**18. Tail and sibling calls** (`tree-tailcall.cc: find_tail_calls`, `calls.cc: expand_call`,
`i386.cc: ix86_function_ok_for_sibcall`). A call followed only by the return becomes a jump after the frame is
released; self-recursion in tail position becomes a loop. Measured: +0.1% (lua_mix +1.5%, SQLite +0.5-0.8%).
gpucc: **(b)**: `call f; leave; ret` with all arguments in registers rewrites in place to `leave; jmp f`.
Effort: small. Low priority.

**19. Sinking, reassociation, straight-line strength reduction** (`tree-ssa-sink.cc`,
`tree-ssa-reassoc.cc`, `gimple-ssa-strength-reduction.cc`). Measured: sinking +0.6% (zlib 2.3%, zstd 2.1%,
loops.c 5.9%), the others 0. gpucc: **(e)**.

### 2.4 Across functions

**20. The inliner** (`ipa-inline.cc: early_inliner, want_early_inline_function_p, inline_small_functions,
want_inline_small_function_p, edge_badness, big_speedup_p, can_inline_edge_p, caller_growth_limits,
inline_to_all_callers`; `ipa-fnsummary.cc: analyze_function_body`; `ipa-inline-analysis.cc:
do_estimate_edge_time`; `tree-inline.cc: expand_call_inline`; partial inlining in `ipa-split.cc`).
Needs: the call graph of the translation unit; for each function a size and time estimate with conditions
attached ("this part disappears if parameter 2 is a constant"); call-site frequencies.
Does, in three rounds. Early, bottom-up, per function: callees that are no larger than the call they replace
(growth up to 14 instructions) are inlined before the function itself is optimised, so later estimates are for
cleaned-up bodies. Then, for the whole unit, a greedy loop over all call sites ordered by estimated time saved
per instruction of growth: the saving includes the call overhead and the part of the callee that the known
arguments switch off. A candidate must fit size limits (about 30 instructions for a function not declared
`inline`, 200 for one that is; relaxed when the estimate says the speedup is large or a hint applies, such as
"a loop bound becomes constant"), and the unit may grow by 40% in total. Finally a function with exactly one
caller is inlined whatever its size, since nothing grows. Reference: Hubicka's GCC Summit papers on the inliner;
LLVM `InlineCost.cpp` (a threshold with bonuses, simpler and closer to what gpucc can afford).
Measured: no inlining +11.4% (zstd +54%, SQLite +11%, lua_mix +13%); +16% at -O1 (zstd +90%). Early inlining
alone recovers most of it for zstd (+8.8% left) but not for SQLite (+10.7% left). With all size limits at one
instruction: zstd +15%. Called-once inlining: +2.7% at -O1 (zstd +10.6%). The exact limits do not matter.
gpucc: **(d)**, done at token level with budgets. gpucc without its inliner is at 3.23x instead of 2.38x, so
the existing one is already worth 36%. What GCC's does that it misses: (i) the size of a
callee is measured after the callee was simplified, not in tokens, so a long function that folds to little
qualifies; (ii) constant arguments are credited: zstd's `FORCE_INLINE_TEMPLATE` functions take flags that
select one variant, and only the selected one costs anything; (iii) a static function with one call site is
always inlined; (iv) the order is by benefit per growth over the whole file, so a budget is spent on hot sites
first; (v) bodies with loops are inlined when the site is hot (gpucc turned this off in commit 9867434 because
the inlined loop lost its registers, which is the allocator's problem, item 2). Remaining call overhead in
gpucc's output: 8% of gcc's instruction count on zstd, 6% on SQLite, 19% on lua_mix (table 1.4).
Effort: medium, front end. Compile-time risk: real, since inlining multiplies the tokens that every later stage
sees (the first inlining job moved SQLite's ParseIR from about 30 to about 50 ms).

**21. Other interprocedural passes** (`ipa-cp.cc`, `ipa-sra.cc`, `ipa-pure-const.cc`, `ipa-modref.cc`,
`ipa-icf.cc`, -fipa-ra). Constant propagation into clones, removing unused parameters, discovering functions
without side effects, merging identical functions, using callee register-usage to skip saves.
Measured: all twelve off: -0.4%. gpucc: **(e)**. (One cheap piece is worth keeping in mind for item 9: knowing
that a called function is pure keeps remembered loads alive across the call.)

### 2.5 Loops

**22. Loop header copying** (`tree-ssa-loop-ch.cc: should_duplicate_loop_header_p`). The test of a `while` or
`for` loop is duplicated in front, so the loop body ends with the test and runs one branch per iteration.
Measured: +1.5% on the programs, +86% on loops.c, +43% on PolyBench (mostly because every later loop pass,
the vectoriser included, requires this form). gpucc: **(a)** (loop inversion).

**23. Loop-invariant motion and store motion** (`tree-ssa-loop-im.cc: loop_invariant_motion_in_fun,
compute_invariantness, move_computations_worker, store_motion_loop, hoist_memory_references,
ref_indep_loop_p`; RTL: `loop-invariant.cc: find_invariants, best_gain_for_invariant, move_invariants`).
Needs: the loop tree with preheaders, dominators (does the statement run on every iteration?), alias facts for
loads and stores, a register-pressure estimate.
Does: a computation whose operands do not change in the loop moves to the preheader, at the outermost level
where that is still true; a division or a load that might trap moves only if it was certain to execute. Store
motion keeps a memory location that is read and written in the loop in a register for the duration and writes
it back on exit, which requires that no other reference in the loop can alias it. The RTL pass moves what
expansion created (address constants, materialised immediates) and stops when the loop has no registers left.
Measured: 0 on the programs (zlib +2.5% from the RTL pass), +8.9% on loops.c (store motion), -26% on PolyBench
on the bare core.
gpucc: **(c), I and F**, the loop-hoist job. It needs a place to put the hoisted op (I: reserved holes in the
preheader are enough) and, for loads and store motion, alias facts (F). What GCC's does that a first version
will miss: store motion (histogram- and accumulator-style loops), hoisting to the outermost possible level,
and the register-pressure brake.

**24. Induction variables** (`tree-scalar-evolution.cc`, `tree-ssa-loop-ivopts.cc:
tree_ssa_iv_optimize_loop, find_induction_variables, find_interesting_uses, find_iv_candidates,
determine_group_iv_costs, get_address_cost, find_optimal_iv_set, may_eliminate_iv, rewrite_groups`;
`tree-ssa-loop-ivcanon.cc`; final-value replacement in `tree-scalar-evolution.cc`).
Needs: the loop tree, SSA, a closed form for each variable's value per iteration, the target's addressing-mode
costs, the number of iterations when it can be derived.
Does: lists every use of an induction variable in the loop (addresses, the exit test, other arithmetic),
proposes candidate variables (the original counters, a pointer per array stream, a counter that runs down to
zero), prices each use under each candidate with the target's address and add costs plus a register-pressure
term, and picks the cheapest set by greedy search with improvement steps. The exit test is rewritten onto a
chosen candidate so the original counter can disappear. Reference: Cooper, Simpson, Vick, "Operator Strength
Reduction" (2001); LLVM `LoopStrengthReduce.cpp` uses the same cost-driven formulation.
Measured: +0.8% on the programs (SHA-256 +2.8%, +7.2% at -O1), +16% on loops.c, +32% on PolyBench.
gpucc: **(c), I and F**, the loop-hoist job. What GCC's does that a simpler one misses: it chooses between
"one index register with scaled addressing" and "one pointer per stream" by cost, which on x86 usually means
keeping the index; it eliminates the counter by rewriting the exit test; it knows the trip count, which
unrolling and the vectoriser then use.

**25. Unrolling and peeling** (`tree-ssa-loop-ivcanon.cc: try_unroll_loop_completely,
estimated_unrolled_size`; `loop-unroll.cc: decide_unrolling, unroll_loop_runtime_iterations`).
Does: a loop with a small constant trip count is replaced by its iterations (up to 16, if the result is not
larger than 200 instructions); with -funroll-loops a loop body is repeated up to 8 times with a remainder loop,
induction variables split so the copies do not depend on each other.
Measured: default -O3 unrolling 0 to -0.1% on everything. Unrolling all loops: -38% instructions / -14% cycles
on loops.c, -26% / -5% on PolyBench, -1% on the programs.
gpucc: **(c), I** (it duplicates code). Low priority for parity; listed in section 5 as a way past gcc -O3.

**26. The vectoriser** (`tree-vect-loop.cc: vect_analyze_loop, vect_is_simple_reduction,
vect_estimate_min_profitable_iters, vect_transform_loop`; `tree-vect-data-refs.cc:
vect_analyze_data_ref_dependences, vect_prune_runtime_alias_test_list`; `tree-vect-loop-manip.cc:
vect_do_peeling, vect_loop_versioning`; `tree-vect-stmts.cc`; `tree-vect-patterns.cc`;
`tree-if-conv.cc: tree_if_conversion`; SLP in `tree-vect-slp.cc: vect_slp_function, vect_build_slp_tree`;
costs in `i386.cc`).
Needs: the loop in do-while form with a computable trip count, each memory reference as base + offset + step,
dependence distances or a runtime overlap test, types.
Does: checks that every statement has a vector form and every cross-iteration dependence is a recognised
reduction or induction; picks a vector width by cost; emits the vector loop, a scalar or narrower-vector
epilogue, and when aliasing cannot be excluded a runtime overlap test in front that selects the scalar copy.
Around that: branches in the body are first converted to selects; idioms are recognised (widening multiply,
multiply-high, averaging, saturating arithmetic, dot product, sum of absolute differences); accesses with
stride or interleaving are handled by permutes; SLP vectorises straight-line groups of isomorphic statements.
Reference: Nuzman and Zaks' GCC papers; Larsen and Amarasinghe 2000 (SLP); LLVM `LoopVectorize.cpp`,
`SLPVectorizer.cpp`.
Measured: loop vectoriser +2.8% on the programs (zlib +9.3%), +50% / +59% cycles on loops.c, +42% / +48% on
PolyBench. SLP: 0. With AVX2 or AVX-512 instead of SSE2 the kernels need 0.47x-0.59x the instructions and
0.65x-0.67x the cycles of plain -O3.
gpucc: **(c), F and I**, the vector job (AVX2, runtime overlap test). What GCC's does that a first version will
miss: integer reductions (floating-point reductions only under -ffast-math, since their order is otherwise
fixed), widening multiplies, bodies with a branch (converted to selects first), the vector epilogue, and the
cost model that leaves short loops alone. Table 1.10 shows per kernel how much of gcc -O3 is the vectoriser.

**27. Other loop transformations** (`tree-loop-distribution.cc` incl. memset/memcpy idioms,
`tree-predcom.cc`, `tree-ssa-loop-unswitch.cc`, `gimple-loop-interchange.cc`, `tree-ssa-loop-split.cc`,
`gimple-loop-jam.cc`). Measured: each 0 on the programs; predictive commoning makes SHA-256 5.9% *worse*;
unroll-and-jam and predictive commoning +3% each on loops.c. gpucc: **(e)**.

### 2.6 Layout and scheduling

**28. Branch probabilities, block order, alignment** (`predict.cc: tree_estimate_probability,
combine_predictions_for_bb, estimate_bb_frequencies`, heuristics in `predict.def`;
`bb-reorder.cc: reorder_basic_blocks_software_trace_cache, find_traces, connect_traces`; `final.cc:
compute_alignments`).
Needs: the CFG and loop tree; no profile.
Does: guesses each branch from its shape (loop back edges taken, comparisons of pointers with null not equal,
calls to error paths unlikely, and so on; Ball and Larus 1993, combined as in Wu and Larus 1994), derives block
and loop frequencies, then lays blocks out along the likeliest paths so that the common case falls through
(Pettis and Hansen 1990; the trace-building variant is the "software trace cache"). Loop heads and jump targets
are aligned when reached often enough.
Measured: probabilities +2.8% (2.1% to 3.4% on every program, lua_mix +7.6%), because the allocator's spill
weights, the inliner and the switch tree all read them; SQLite goes from 2.9x to 1.4x on the bare core when
they are turned on. Block reordering, hot/cold partitioning, function reordering and all alignment together:
0% instructions, +6% to +7% cycles on SQLite, nothing above noise elsewhere.
gpucc: frequencies are **(c), F**: the code generator knows the loop depth of every op and which branch of an
`if` ends in `return`, `break` or a call to a `noreturn` function; a 4-bit depth per op gives the allocator its
spill weights and the inliner its hot sites. Reordering blocks is **(e)** on this evidence.

**29. Instruction scheduling** (`haifa-sched.cc`, `sched-rgn.cc`, -fschedule-insns2, -fschedule-fusion).
Orders instructions inside a block for the CPU's pipeline model and keeps compare-and-branch adjacent for
macro-fusion. Measured: 0% instructions, no cycle change above noise on an out-of-order Zen 4. gpucc: **(e)**
(keep compare and branch adjacent, which the code generator already does).

### 2.7 The analysis everything else leans on

**30. Alias analysis** (`tree-ssa-alias.cc: refs_may_alias_p_1` (the oracle), `alias.cc: get_alias_set,
alias_sets_conflict_p` (type-based), `tree-ssa-structalias.cc` (points-to), `ipa-modref.cc`).
Does: answers "can these two references touch the same memory" from, in order: are they based on different
named objects; same base with non-overlapping offset ranges; does the points-to set of one pointer exclude the
other object; do their types allow them to alias under the language rules.
Measured: type-based rules +0.2% (zlib +1.7%); points-to analysis 0 (loops.c +4.5%). The cheap rules
(different objects, different offsets, a local whose address never escaped) have no switch and carry items 9,
13, 14, 23 and 26.
gpucc: **(c), F.** The frame-slot allocator already has the escape analysis for locals. Missing is any fact
about a reference through a pointer. See section 3.

### 2.8 Classification summary

| class | count | items |
|---|---:|---|
| (a) already in gpucc, in part | 6 | 2 register allocation (stack2 extends), 11 block copies, 12 constant propagation (local), 14 dead code and stores, 16 if-conversion, 22 loop inversion |
| (b) ports directly, in place | 6 | 4 leaf frames and prologue, 5 post-allocation cleanup (tidy), 7 combiner, 10 peephole2, 17 jump tables (tidy), 18 sibling calls |
| (c) needs infrastructure | 8 | 1 scalars as values (V), 9 local CSE of loads (F), 23 invariant and store motion (I, F; loop-hoist), 24 induction variables (I, F; loop-hoist), 25 unrolling (I), 26 vectoriser (F, I; vector), 28 frequencies (F), 30 alias facts (F) |
| (d) code generator or source level | 4 | 3 scalar replacement of local aggregates, 6 folding, 8 instruction selection for multiply/divide/select, 20 inliner |
| (e) not worth it here | 6 | 13 global FRE/PRE, 15 jump threading beyond the constant case, 19 sinking and reassociation, 21 IPA other than inlining, 27 other loop transformations, 29 scheduling |

## 3. The infrastructure question

Which one or two additions to gpucc unlock the most of the measured benefit, and at what cost?

First what needs **no** infrastructure, because it is the larger share on the five programs: the arithmetic,
`lea` and register-move classes of table 1.4 (+23% to +117% of gcc's instruction count per program) come from
decisions in the code generator and from missing single-use substitution. Items 3, 4, 6, 7, 8 and the
register-preference part of item 2 are (b) or (d). No new data structure is required to stop computing `0xFF`
at run time.

The (c) items group by what they share:

| infrastructure | items it unlocks | measured benefit behind them | compile-time cost | memory |
|---|---|---|---|---|
| **F: front-end facts per op** (alias class, value kind, loop depth, cold-path bit) | 9 local CSE of loads, 30 alias facts, 23 hoisting loads and store motion, 26 vectoriser legality, 28 frequencies, spill weights for 2 | load class: +7% to +33% of gcc's instructions per program; probabilities +2.8% in GCC; store motion 8.9% on loops.c | about nothing: the generator writes one more word per op it emits | 4 bytes per op (+25% of the IR) |
| **I: inserting ops** (reserved holes, later a relayout kernel) | 23 invariant motion, 24 induction variables, 25 unrolling, 26 vector loop and epilogue, live-range splitting for 2 | loops.c: ivopts 16%, invariant motion 9%, vectoriser 50%, unroll-all 38%; PolyBench: 32%, 26% (bare), 42%, 26%; five programs: under 3% | holes: none; relayout: one prefix sum and one scatter over the op array, estimated 1-2 ms on SQLite (not measured) | holes: a few ops per loop; relayout: a second op buffer while it runs |
| **V: virtual registers** (the generator names values, an allocator picks registers afterwards) | 1 scalars as values, the rest of 2, and it makes 7 and 9 simpler | what is left of the stack and register-move classes after the in-place work: estimated 10-15% of gcc's instructions (section 4) | unknown; a new allocation stage over every value of every function. This is the item that can cost tens of ms | wider register fields or a side array |

**Recommendation: F first, I second, V only as the decision described in section 4.**

### 3.1 F: front-end facts in the IR

The single-pass code generator knows, at the moment it emits a load or store, things that GCC spends whole
passes rediscovering and that opt2 cannot rediscover at all from x86-level ops:

- **what the access is**: a named global, a field at offset k of struct type T, an element of an array of T,
  a `char` access, an access through a pointer of unknown provenance;
- **what kind of value it is**: signed or unsigned, its width, pointer or not, floating point;
- **where it is**: loop nesting depth, the head and the preheader position of the innermost loop, whether the
  op is on a path that ends in `return`, `break`, `goto` or a call to a `noreturn` function;
- for a call: whether the callee is declared `const`/`pure`, or was seen in this file and has no stores.

Proposal: a side array parallel to the ops, 4 bytes each: 16 bits alias class, 4 bits loop depth, 4 bits value
kind, 8 flag bits (cold path, loop head, preheader hole, call-without-stores). `IrOp` itself has no room: `aux`
is taken by indexed addressing and call arguments, `flags` by the branch-target and segment bits. The alias
class is a hash of (struct type, field offset) or (named object), with class 0 meaning "may alias anything"
(character types, unions, casts, anything the generator is unsure about). Two references can overlap only if
their classes are equal or one is 0. This is the type-based rule and the distinct-object rule of item 30 in
one comparison. It relies on C's effective-type rule, so `-fno-strict-aliasing` and kernel mode must set every
pointer access to class 0 and keep only named objects and non-escaping locals distinct; GCC loses 0.2% under
that restriction (1.7% on zlib).

What it buys, in order of measured size: remembered loads in the value pass (item 9); loop-depth weights for
the slot allocator, so that the 32-slot limit and any register shortage hit cold values first (item 2 ii);
hot-site information for the inliner (item 20 iv); loads and store motion in loop-hoist (item 23); and the
vectoriser can skip its runtime overlap test when the classes differ (item 26).

Cost: the generator sets a register or two more per emitted op. opt2 passes that do not use the array do not
pay for it, which matters given that extra per-chunk state has slowed the optimizer kernel before. Risk: a
wrong class is a silent wrong-code bug; the conservative default (class 0) and a `GPUCC_OPT2` bit to ignore the
array make it bisectable.

### 3.2 I: inserting ops

Every loop optimisation and any allocator that splits a live range must put an op where there is none. Two
stages:

1. **Holes.** The generator emits a short run of NOP ops at each loop preheader (after the inverted loop's
   guard test) and after the prologue. NOPs cost nothing in the output. This is enough for invariant motion and
   for initialising a strength-reduced induction variable, and it is what loop-hoist needs today.
2. **A relayout kernel.** A pass records "n new ops before op i" in a side array; one kernel computes the new
   position of every op by prefix sum, copies the ops there, and rewrites branch targets through the same
   array. Passes then fill the gaps. This is data-parallel in exactly the way the existing kernels are; the
   sequential part is nil. It serves unrolling, the vector loop with its epilogue, spill and split code, and
   block reordering if that is ever wanted.

Cost of the relayout kernel: linear in the op count, one extra op buffer while it runs; my estimate is 1-2 ms
on SQLite, to be measured when it exists. It should run at most once or twice per function, with all requests
of a stage batched.

### 3.3 What about a CFG with dominators, or SSA?

Not recommended as infrastructure for its own sake. The passes that need them in GCC are the global ones
(items 12, 13, 15, 19), and GCC's own ablation puts all of those together under 3% on the five programs once
the local versions exist. gpucc's generator emits structured code in source order, so "the innermost loop of
this op", "the preheader", and "this block is only reached from the one before it" are available as facts (F)
without building anything. The one global analysis gpucc does need, liveness, it has.

## 4. Roadmap

Gap = executed instructions relative to gcc -O3. (gpucc's cycle gap is currently smaller than its instruction
gap, 2.16x against 2.38x, because many of its extra instructions are cheap moves; as those go, the two converge.)
The "after" numbers are **estimates**: each is today's measured excess by class (table 1.4) minus the share of
a class that the step can plausibly remove, and that share is a judgement, stated in the right-hand column.
Treat every figure as plus or minus 0.15. The class table should be re-measured after each merge
(`scripts/gccstudy/mix.py`), which turns the next estimate into a measurement.

| step | job | class | zlib | zstd | SHA-256 | Lua | SQLite | five (geo) | assumption |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| today | merge-next 9867434 (measured) | | 2.12 | 2.99 | 2.66 | 2.46 | 1.83 | **2.38** | |
| 0 | in flight: stack2, tidy, loop-hoist, vector | a, b, c | 1.7 | 2.25 | 2.3 | 2.0 | 1.5 | **1.9** | 70% of the stack class, 60% of extensions, half of compare/test, a third of register moves, half of zlib's vector deficit |
| 1 | fold and select in the code generator: constants through casts and unary operators, shift/`lea` for constant multiplies, inverted comparisons, branch-on-compare, index scaling into the address, local aggregates as scalar slots, no frame in leaf functions (items 3, 4, 6, 8) | d, b | 1.55 | 2.05 | 1.85 | 1.8 | 1.4 | **1.7** | half of the arithmetic and `lea` excess; SHA-256's array elements become slots |
| 2 | combiner and temporary renaming in opt2: single-use substitution into memory operands and addresses, compare elimination, computing a value directly in the register that wants it (items 7, 5, 2 iv) | b | 1.3 | 1.75 | 1.55 | 1.65 | 1.35 | **1.5** | 60% of the register-move excess, another 15% of arithmetic |
| 3 | F, then remembered loads in the value pass and loop-depth weights in the slot allocator (items 30, 9, 28, 2 ii) | c (F) | 1.2 | 1.55 | 1.4 | 1.5 | 1.3 | **1.37** | 60% of the load excess (zlib counted against gcc -O1, since part of its excess is work gcc vectorised) |
| 4 | inliner: one-caller statics, size after folding, credit for constant arguments, hot sites first (item 20) | d | 1.2 | 1.45 | 1.4 | 1.5 | 1.23 | **1.34** | the call/ret class plus half as much again from exposed folding |
| 5 | allocator completion on I: split around calls and loop borders, cost-based choice of call-clobbered registers; jump tables where tidy left trees (items 2 i, iii, 17) | c (I), b | 1.16 | 1.33 | 1.36 | 1.35 | 1.19 | **1.27** | half of the stack class that step 0 left; half of Lua's remaining compare/branch excess |
| 6 | V: the generator emits virtual registers, allocation and selection run on values (item 1) | c (V) | 1.1 | 1.2 | 1.15 | 1.2 | 1.15 | **1.15** | by construction the level of GCC's bare core plus steps 1-5: GCC measures 1.13 for that combination (table 1.5, last `O1bare` row) |
| - | within 10% | | | | | | | 1.10 | not reached by this plan |

Compile-time expectations: step 1 removes ops before opt2 sees them (faster, if anything); steps 2 and 3 add
one light pass each (single-use chains; a small load table), estimated a few ms on SQLite and to be gated on
measurement; step 4 is the expensive one in the front end (the first inlining job cost about 20 ms of ParseIR
on SQLite); step 5 adds the relayout kernel; step 6 is unknown.

Order: steps 1 and 2 before anything else, because they are cheap, need no infrastructure, and are the largest
remaining classes once stack2 lands. F (step 3) can start now in parallel since it only touches the generator.

For the loop kernels the ladder is GCC's own: bare core 2.5x / 3.3x (loops.c / PolyBench), plus header
copying, invariant motion and induction variables 1.8x / 1.65x, -O1 1.8x / 1.45x, -O2 1.15x / 1.4x, -O3 1.0x,
-O3 with AVX-512 0.47x / 0.33x in instructions and 0.65x / 0.72x in cycles. gpucc is at 3.6x / 6.9x.
loop-hoist done well lands at the -O1 line; everything below it is the vectoriser. PolyBench is floating
point, so it also needs XMM values in registers across the loop, which stack2 lists.

### What cannot be reached without changing the architecture

Steps 0-5 work on code in which every value already has a physical register or a frame slot, chosen by the
generator one expression at a time. Each step recovers part of what that choice lost; none recovers all of it,
and the shares compound: this plan's estimate for the plateau is about **1.25x-1.3x**.

GCC's bare core gets its 1.24x differently: nothing has a register until all values of the function are known,
then the allocator sees them together, with costs. The equivalent in gpucc is step 6: `gpu_func_codegen.cuh`
stops using RAX/RCX as an accumulator pair with push and pop and instead numbers its temporaries and locals;
a new allocation stage (linear scan over live intervals with loop-depth weights is the affordable choice on a
GPU; graph colouring as in IRA is not) assigns registers; opt2's push/pop conversion, slot allocator and part
of the value pass become unnecessary. That is a rewrite of the emit layer of a 9,000-line generator and a new
kernel. It should be decided when step 5 is in and the class table shows what is actually left, not before.

And beyond that, **the last 5-10% is not one thing**. Between GCC's bare core plus inlining plus the cheap
passes (1.13x) and -O3 (1.00x) lie some forty passes worth 0.1% to 1% each on these programs. Matching that
tail pass by pass is the "decades" part and this plan does not propose it. A realistic target for the five
programs is 1.15x-1.2x in executed instructions.

## 5. Where gpucc can go past gcc -O3 (briefly)

- **gcc -O3 does not use the CPU by default.** Plain -O3 emits SSE2. The same GCC with `-march=znver4` runs
  loops.c in 0.65x and PolyBench in 0.72x the cycles. gpucc defaults to znver4, so a vectoriser that emits
  AVX2 competes with plain -O3 from ahead on any loop it handles. Against `-O3 -march=znver4` it is level.
- **gcc -O3 does not unroll.** `-funroll-loops` on all loops is worth 14% of cycles on loops.c and 5% on
  PolyBench in GCC's own hands. gpucc can afford to unroll by measurement, since a recompile costs milliseconds.
- **Runtime-checked speculation.** GCC inserts runtime overlap tests mainly for the vectoriser, and only up to
  a fixed number of pointer pairs per loop. The same guard can license remembered loads and store motion across
  stores that cannot be proven distinct, which is where F's conservative class 0 otherwise gives up.
- **Measurement in the loop.** GCC's layout, inlining and spill weights run on guessed branch probabilities, and
  the guess alone is worth 2.8%. The profiler job gives gpucc real ones at a compile cost that makes
  profile-compile-measure a normal build step; autotune can search switch-lowering and inlining limits per
  program, which GCC fixes globally (and this study found GCC's inlining limits flat around their defaults).
- **Whole-program by default.** The benchmark builds, like most builds, give GCC one file at a time and no
  LTO; it cannot inline a function defined in another file. gpucc compiles all files of a program in one
  invocation and could. Not measured here.
- **GPU offload** of recognised loop nests, already prototyped (`docs/gpu-offload.md`).

## 6. Limits of this study

- No gpucc code was changed and no GPU timing was taken: every compile-time figure for a proposed pass is an
  estimate. The roadmap gaps are estimates built on measured class excesses.
- GCC passes without a switch (the combiner, the local CSE pass, IRA itself, SSA construction, expansion)
  could only be measured together, as the difference between -O0 and bare -O1.
- Cycles were measured on a shared machine. After two extra measurement passes nine in ten identical-code
  builds are within 4% (table 1.3); single cells can still carry an outlier, and on Lua code placement alone
  moves cycles by several percent. Instruction counts are exact.
- The class profile (table 1.4) uses non-precise sampling, corrected by spreading each sample over its basic
  block; blocks reached through jump tables may be merged with their neighbours. Totals agree with the exact
  counters to 0.1%.
- One compiler version, generic x86-64 tuning plus the znver4 step, per-file compilation without LTO, seven
  program workloads and eighteen kernels. A workload with deep call chains in C++ style or heavy floating-point
  scalar code would rank the passes differently.
- GCC's source was read for structure and decision rules, not line by line; where a description rests on prior
  knowledge of the algorithm rather than on reading the 16.2.1 code, the cited functions were at least confirmed
  to exist and the pass's statistics counters on our files were checked for consistency with the description.
