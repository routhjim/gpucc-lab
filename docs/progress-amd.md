# Generated-code speed on the AMD port: starting point and progress

Machine: Ryzen 9 8945HX (Zen 4), RX 7900 XTX, GCC 16.2.1. Baseline compiler for comparison: `gcc -O3`.
All gpucc output below was checked against gcc's output (checksums or byte-identical results).

Measurements were taken while other jobs ran on the machine. Wall times are good to 5-10%; a job on
the benchmark core's SMT sibling can cost 25-47% (measured), memory traffic on other cores under 3%.
Executed-instruction counts (hardware counter, user mode) do not depend on load and are the
preferred score.

## 1. The very first measurement (2026-12-30, fresh port, before any optimisation work)

The original short workloads of `scripts/bench_runtime_hip.py`:

| program | gcc -O3 | gpucc | gap | .text gpucc / gcc (KB) |
|---|---:|---:|---:|---:|
| zlib | 0.0170 s | 0.0637 s | 3.7x | 140.4 / 105.6 |
| Lua | 0.0796 s | 0.4042 s | 5.1x | 497.3 / 308.4 |
| zstd | 0.0055 s | 0.0262 s | 4.8x | 791.9 / 821.3 |
| mbedTLS | 0.0445 s | 0.3641 s | 8.2x | 1335.3 / 775.1 |
| SQLite | 0.0111 s | 0.0383 s | 3.5x | 2411.4 / 1657.3 |

Compile speed at that point: SQLite 177 ms GPU time cold (the upstream project reports 57.8 ms on an
RTX 3090); Linux 6.12.6 defconfig, 2,806 C files, 2.7 s cold (gcc `make -j32 vmlinux`: 65 s).

The workloads were then lengthened (runs of a few milliseconds were too noisy), so the table above
is not comparable with the ones below.

## 2. Reproducible starting point on today's workloads

Today's compiler with everything added by this fork switched off
(`GPUCC_OPT2=0 GPUCC_INLINE_SMALL=0 GPUCC_OLD_PROM=5`). Code sizes equal the first measurement's to
within 0.3 KB, so this is the original compiler's output.

| program | gcc -O3 | original gpucc | gap |
|---|---:|---:|---:|
| zlib | 0.279 s | 0.925 s | 3.3x |
| Lua | 0.354 s | 1.720 s | 4.9x |
| zstd | 0.085 s | 1.397 s | 16.5x |
| mbedTLS | 0.177 s | 1.634 s | 9.3x |
| SQLite | 0.376 s | 1.341 s | 3.6x |

Loop kernels (`tests/hip/loops.c`, ms, minimum of 3 pinned runs):

| kernel | gcc -O3 | original gpucc | gap |
|---|---:|---:|---:|
| sum_u32 | 15.4 | 245.1 | 16x |
| dot_i32 | 77.2 | 350.4 | 4.5x |
| saxpy_f32 | 87.6 | 601.8 | 6.9x |
| dot_f64 | 62.1 | 563.4 | 9.1x |
| matmul_f64 | 14.2 | 309.3 | 22x |
| stencil_f32 | 16.3 | 561.7 | 34x |
| histogram | 45.3 | 251.8 | 5.6x |
| prefix_sum | 24.7 | 139.5 | 5.7x |
| xorshift_mix | 82.5 | 195.0 | 2.4x |
| count_if | 20.8 | 716.4 | 34x |
| byte_scale | 42.8 | 812.3 | 19x |
| nbody_f64 | 17.9 | 270.3 | 15x |

First suite results (before the wrong-code fixes): PolyBench/C 30/30 correct, geometric mean 2.86x of
gcc -O3; LLVM SingleSource 193/228; GCC torture 1167/1589. See [suites-amd.md](suites-amd.md).

## 3. Progress log

One row per state of `hip-port`. Times in seconds (five programs) as gap to gcc -O3 measured in the
same run; "loaded" means other jobs were running.

| date | commit | what landed | zlib | Lua | zstd | mbedTLS | SQLite | conditions |
|---|---|---|---:|---:|---:|---:|---:|---|
| 12-30 | (section 2) | original compiler | 3.3x | 4.9x | 16.5x | 9.3x | 3.6x | loaded |
| 12-30 | f8b6a93 | dataflow optimizer (opt2), small-helper inlining, loop passes | 2.3x | 2.1x | 6.6x | 2.7x | 2.4x | loaded |
| 12-30 | 569a70f | plain static helpers inlined; frame slots in registers | 1.6x | 1.7x | 3.2x | 2.4x | 1.9x | loaded, two passes |

| 12-30 | (this merge) | loop stage: invariant code moved out of loops, counters as indices | - | - | - | - | - | five programs unchanged within noise (agent) |
| 12-31 | step2 | combiner stage (copies computed in place, memory operands, immediates, address folding, short branch-free arms, extensions): [combiner.md](combiner.md) | 1.45x | 1.51x | 2.10x | 1.40x | 1.53x | loaded, minimum of 5; executed instructions: 1.46x / 1.49x / 2.02x / 1.38x / 1.51x (were 1.67x / 1.68x / 2.33x / 1.63x / 1.68x) |

PolyBench/C after the loop stage (agent's measurement, all 30 kernels correct): geometric mean 1.97x of
gcc -O3 (was 2.67x on the same base) and 1.09x of gcc -O1; heat-3d 8.1x -> 1.9x, fdtd-2d 4.3x -> 1.4x,
gemm 6.4x -> 3.1x. Loop kernel set: 25.5 billion instructions executed (30.1 before).

| 12-31 | 573cdfb | second register round integrated with tidy, loop stage, vectoriser hooks and core1 (local aggregates in place, frameless functions) | 1.60x | 1.48x | 2.14x | 1.35x | 1.68x | loaded, one pass (0.450/0.281, 0.537/0.364, 0.172/0.080, 0.261/0.194, 0.594/0.353 s) |
| 12-31 | 785338b | five branches merged onto the integrated optimizer (front-end fixes and computed goto, library math in line, target table with znver4 instruction selection and placement, vectoriser extensions (off by default), kernel-boot fixes), then the code-generator fixes of docs/cgfix.md | 1.55x | 1.41x | 2.22x | 1.37x | 1.61x | one pass, minimum of 5 pinned runs, other jobs running (0.422/0.273, 0.510/0.362, 0.180/0.081, 0.245/0.179, 0.539/0.334 s) |
| 12-31 | 580d7d0 | combiner stage (docs/combiner.md) and front-end facts with remembered memory (docs/facts.md) merged onto the state above | 1.41x | 1.40x | 2.22x | 1.30x | 1.54x | user-mode **cycles**, median over 10 link addresses (`scripts/bench_cycles.py`; before: 1.53x / 1.41x / 2.33x / 1.40x / 1.60x); executed instructions 1.38x / 1.48x / 2.01x / 1.32x / 1.52x |

Executed instructions at 573cdfb against gcc -O3 (benchmark workloads, integration agent's measurement):
zlib 8.39 vs 5.04 billion (1.67x), Lua 11.75 vs 7.00 (1.68x), zstd 3.97 vs 1.70 (2.33x), mbedTLS SHA-256
6.71 vs 4.12 (1.63x), SQLite 7.62 vs 4.53 (1.68x), xz 19.8 vs 10.5 (1.90x), x264 126.9 vs 29.0 (4.38x).
The sporadic start-up hangs and crashes of gpucc were traced to a race in the ROCm runtime library and
are guarded against from this commit on (docs/amd-toolchain.md).

Executed instructions at 785338b (billions): the merge of the bugs, builtins, target, vector2 and kernel
branches onto 573cdfb, with hip-port's code-generator fixes (cc39069) merged in. Columns: 573cdfb, hip-port
at cc39069 (573cdfb plus the code-generator fixes, without the five branches), the merge, the merge with
`-fvectorize`, gcc -O3 and gcc -O3 -march=znver4:

| workload | 573cdfb | cc39069 | merge | merge -fvectorize | gcc -O3 | gcc znver4 | merge / gcc -O3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| zlib | 8.386 | 8.304 | 8.220 | 8.220 | 5.036 | 3.935 | 1.63x |
| Lua | 11.751 | 11.751 | 11.930 | 11.930 | 7.003 | 7.197 | 1.70x |
| zstd | 3.969 | 3.971 | 3.942 | 3.914 | 1.700 | 1.761 | 2.32x |
| mbedTLS SHA-256 | 6.712 | 6.336 | 6.120 | 6.120 | 4.118 | 3.500 | 1.49x |
| SQLite | 7.624 | 7.590 | 7.625 | 7.625 | 4.529 | 4.735 | 1.68x |
| loop kernels (`tests/hip/loops.c`) | 24.328 | 24.341 | 24.132 | 9.559 | 8.948 | 5.823 | 2.70x (1.07x vectorised) |
| xz | 19.80 | | 19.45 | 19.45 | 10.45 | 10.46 | 1.86x |
| x264 | 126.85 | | 127.85 | 86.73 | 28.98 | 23.56 | 4.41x (2.99x vectorised) |

Lua, SQLite and x264 execute more instructions than the better of the two inputs because the znver4
placement pads loop heads with NOPs, some of which are executed. With `--target=generic` the merged
compiler is at or below cc39069 on all five programs (8.303, 11.751, 3.955, 6.335, 7.584).
Cycles (millions, minimum of 5 pinned runs, two passes; 573cdfb / cc39069 / merge): zlib 2067-2083 /
1897-1902 / 2002-2008, Lua 2482-2518 / 2451-2461 / 2449-2451, zstd 819-821 / 876-879 / 848-855, SHA-256
1157 / 1084 / 1090, SQLite 2625-2629 / 2588-2602 / 2550-2553. Cycles follow code placement as much as
instruction counts here: zlib is 5% slower than at cc39069 with 1% fewer instructions, and zstd is 4%
slower than at 573cdfb with fewer instructions (cc39069 alone: 7%); neither is explained yet.
The vectoriser stays off by default. Suites on this state: PolyBench/C 30/30 with the vectoriser off and
on, LLVM SingleSource 201 match gcc and 26 are refused (`flops.c` prints a timing-derived value and
is left out when gcc's own two runs disagree), GCC torture 1434 of 1589 (1177 at 573cdfb; one file that
matched there by accident, 920415-1.c with a nested function, does not). Linux 6.12.6 (1,977 of 1,980 C files from gpucc) boots in QEMU and passes the init's 42 checks
(docs/linux-kernel.md).
Compile time, SQLite two files, median of 7 (573cdfb / cc39069 / merge): GPU total 301.0 / 308.3 / 318.4 ms;
of the difference to 573cdfb, 7.6 ms are the optimizer stage (150.6 -> 158.2, the same for
`--target=generic`: not explained), 1.7 ms the lowering (instruction selection and placement) and about
4 ms the parse stage.

### Combiner and remembered memory on the merged state (580d7d0)

Columns: hip-port at 2e9335b, the combiner alone on its older base (step2, f8d0e58), the merge, gcc 16.2.1. The
merge has the znver4 target. Rows without `-fvectorize` are with the vectoriser off (`GPUCC_VECTORIZE=0`; it is
on by default since 8d333d4, which changes the loops.c and x264 rows only). Executed instructions, billions:

| workload | 2e9335b | step2 alone | merge | gcc -O3 | gcc -O3 znver4 | merge / 2e9335b | merge / gcc -O3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| zlib | 8.220 | 7.369 | 6.954 | 5.036 | 3.935 | -15.4% | 1.38x |
| Lua | 11.930 | 10.452 | 10.362 | 7.003 | 7.197 | -13.1% | 1.48x |
| zstd | 3.942 | 3.433 | 3.409 | 1.700 | 1.761 | -13.5% | 2.01x |
| mbedTLS SHA-256 | 6.120 | 5.674 | 5.434 | 4.118 | 3.500 | -11.2% | 1.32x |
| SQLite | 7.625 | 6.849 | 6.880 | 4.529 | 4.735 | -9.8% | 1.52x |
| loops.c, 12 kernels | 24.018 | 20.112 | 19.925 | 8.881 | 5.772 | -17.0% | 2.24x |
| loops.c, -fvectorize | 9.445 | | 8.099 | 8.881 | 5.772 | -14.2% | 0.91x |
| xz | 19.451 | 17.32 | 17.023 | 10.445 | 10.457 | -12.5% | 1.63x |
| x264 | 127.851 | 109.91 | 110.764 | 28.979 | 23.563 | -13.4% | 3.82x |
| x264, -fvectorize | 86.73 | | 74.892 | 28.979 | 23.563 | -13.6% | 2.58x |

User-mode cycles, billions. The five programs: median over 8 to 10 link addresses of the minimum of 3 runs
(`scripts/bench_cycles.py`), builds taking turns; loops.c, xz and x264: one binary, minimum of 5. Other
jobs were running.

| workload | 2e9335b | step2 alone | merge | gcc -O3 | gcc -O3 znver4 | merge / 2e9335b | merge / gcc -O3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| zlib | 1.988 | 1.983 | 1.833 | 1.298 | 1.115 | -7.8% | 1.41x |
| Lua | 2.458 | 2.520 | 2.432 | 1.740 | 1.736 | -1.1% | 1.40x |
| zstd | 0.855 | 0.792 | 0.814 | 0.367 | 0.366 | -4.7% | 2.22x |
| mbedTLS SHA-256 | 1.089 | 1.137 | 1.016 | 0.780 | 0.763 | -6.7% | 1.30x |
| SQLite | 2.566 | 2.547 | 2.464 | 1.600 | 1.662 | -3.9% | 1.54x |
| loops.c, 12 kernels | 5.657 | 5.115 | 4.592 | 2.544 | 1.855 | -18.8% | 1.81x |
| loops.c, -fvectorize | | | 2.281 | 2.544 | 1.855 | | 0.90x |
| xz | 8.358 | | 8.162 | 6.035 | 6.094 | -2.3% | 1.35x |
| x264 | 26.477 | | 24.411 | 8.486 | 7.883 | -7.8% | 2.88x |
| x264, -fvectorize | | | 17.197 | 8.486 | 7.883 | | 2.03x |

**Cycles fall by about half as much as instructions**, because most of what went were register moves, which
Zen 4 removes at rename. Of the merge's instructions the combiner accounts for 10% to 13% on the
five programs (`GPUCC_OPT2B=-0x7F80`), remembered memory for 4.6% on zlib, 1.4% on Lua, 0.9% on zstd and nothing on
SHA-256 and SQLite (`-0x20000`); in cycles (measured on an earlier commit of the
merge) remembered memory gave 4% on zlib, 6% on Lua and 3% on zstd. Two results that only cycles show:

- One link of a program is a sample, not a measurement. Lua ran 2.42 G cycles in 9 of 10 links of one set of
  objects and 4.7 G in the tenth, at the same instruction count: one always-taken branch in the dispatch
  loop was missing from the branch target buffer 30 million times (found with the core's branch records). Alignment settings do not prevent it;
  any shift of the program does. Hence `bench_cycles.py`.
- A frame slot as the operand of an arithmetic op defeats the core's memory renaming (SHA-256: 5% more cycles), as
  the operand of a compare it saves cycles (Lua 5%).

Not explained: the xorshift_mix kernel takes 12% more cycles with 5% fewer instructions (4.5 instead of 4.0 per iteration).

Compile time, SQLite two files, median of 7, 2e9335b / merge: optimizer stage 158.1 / 153.7 ms, parse stage
62.2 / 67.4 (recording the facts), GPU total 312.6 / 316.1, wall 344.6 / 348.8.

Executed instructions at 9867434 against gcc -O3 (short test workloads): zstd round trip 5.08 vs 1.70
billion (3.0x); Lua `tests/hip/lua_mix.lua` 144 vs 62 million (2.3x); SQLite `tests/hip/sqlite_mix.sql`
686 vs 347 million (2.0x). Instructions per cycle are the same or slightly higher for gpucc: the gap
is instruction count.

Loop kernels at 9867434 (ms, minimum of 3, loaded; gcc measured in the same session):

| kernel | gcc -O3 | gpucc | gap | original gap |
|---|---:|---:|---:|---:|
| sum_u32 | 17 | 49 | 2.9x | 16x |
| dot_i32 | 82 | 111 | 1.4x | 4.5x |
| saxpy_f32 | 95 | 93 | 1.0x | 6.9x |
| dot_f64 | 69 | 139 | 2.0x | 9.1x |
| matmul_f64 | 15 | 109 | 7.3x | 22x |
| stencil_f32 | 18 | 175 | 9.7x | 34x |
| histogram | 51 | 93 | 1.8x | 5.6x |
| prefix_sum | 26 | 46 | 1.8x | 5.7x |
| xorshift_mix | 92 | 95 | 1.0x | 2.4x |
| count_if | 23 | 294 | 13x | 34x |
| byte_scale | 47 | 160 | 3.4x | 19x |
| nbody_f64 | 20 | 75 | 3.8x | 15x |

Whole kernel set: 30.1 billion instructions executed.

Other results:
- `-fgpu-offload` (f1a9c1e): matrix-multiply loop nests run on the GPU behind a runtime guard.
  PolyBench 3mm EXTRALARGE: gcc -O3 19.06 s, gpucc 57.26 s, with offload 0.23 s. See [gpu-offload.md](gpu-offload.md).
- Wrong-code fixes (77edb3f): LLVM SingleSource silent wrong output 21 -> 2 files, run-time crashes 6 -> 0.

Regressions caught after merging, and their fixes (9867434):
- Inlining a helper that contains a loop into a large caller made loop kernels up to 4x slower
  (dot_f64 139 -> 547 ms). Such helpers are not inlined by default until register priorities are
  loop-weighted.
- The scan for unsupported constructs refused zstd because of an unused `_Complex` typedef in a
  system header.

### 2026-12-31: clean baseline (nothing else running; candidate = steps 2 and 3, loop tricks, vectoriser on)

Compilers took turns on one pinned core. PolyBench: kernel seconds, minimum of 5 (3 for the long ones), LARGE, or MEDIUM for the
programs that take long. `start` is 2e9335b without the vectoriser, `start+vec` the same with it. syrk and syr2k were measured
again after the exchange that gave no vector loop was taken back (1.58 and 1.59 s before). No language model used.

| program | gcc -O3 | gcc znver4 | start | start+vec | now | now / gcc -O3 |
|---|---:|---:|---:|---:|---:|---:|
| correlation | 0.8047 | 0.8056 | 2.2326 | 0.1146 | 0.1138 | 0.14 |
| covariance | 0.8049 | 0.8045 | 2.2277 | 2.2159 | 0.1141 | 0.14 |
| 2mm | 0.0073 | 0.0073 | 0.0290 | 0.0011 | 0.0011 | 0.15 |
| 3mm | 0.0114 | 0.0113 | 0.0450 | 0.0021 | 0.0021 | 0.18 |
| atax | 0.0031 | 0.0030 | 0.0104 | 0.0092 | 0.0091 | 2.91 |
| bicg | 0.0093 | 0.0098 | 0.0090 | 0.0090 | 0.0090 | 0.97 |
| doitgen | 0.2563 | 0.2558 | 1.0549 | 0.0336 | 0.0333 | 0.13 |
| mvt | 0.0054 | 0.0054 | 0.0178 | 0.0095 | 0.0096 | 1.77 |
| gemm | 0.1695 | 0.1009 | 0.6928 | 0.0944 | 0.0944 | 0.56 |
| gemver | 0.0076 | 0.0068 | 0.0214 | 0.0112 | 0.0112 | 1.48 |
| gesummv | 0.0037 | 0.0041 | 0.0037 | 0.0010 | 0.0010 | 0.26 |
| symm | 0.5129 | 0.5010 | 0.6810 | 0.6853 | 0.6517 | 1.27 |
| syr2k | 0.6264 | 0.6077 | 0.9589 | 1.5858 | 0.7186 | 1.15 |
| syrk | 0.2925 | 0.2891 | 0.4764 | 1.5634 | 0.3918 | 1.34 |
| trmm | 0.4284 | 0.4304 | 1.2922 | 0.0419 | 0.0412 | 0.10 |
| cholesky | 0.0050 | 0.0050 | 0.0199 | 0.0200 | 0.0206 | 4.10 |
| durbin | 0.0016 | 0.0014 | 0.0057 | 0.0052 | 0.0050 | 3.18 |
| gramschmidt | 1.1168 | 1.1144 | 2.1768 | 2.1760 | 0.1595 | 0.14 |
| lu | 0.0102 | 0.0102 | 0.0398 | 0.0208 | 0.0208 | 2.05 |
| ludcmp | 0.0099 | 0.0100 | 0.0112 | 0.0111 | 0.0104 | 1.05 |
| trisolv | 0.0012 | 0.0012 | 0.0044 | 0.0012 | 0.0012 | 1.01 |
| deriche | 0.1091 | 0.1132 | 0.2187 | 0.2161 | 0.2157 | 1.98 |
| floyd-warshall | 0.0487 | 0.0369 | 0.1033 | 0.1030 | 0.0082 | 0.17 |
| nussinov | 0.0108 | 0.0060 | 0.0167 | 0.0167 | 0.0167 | 1.55 |
| adi | 0.0503 | 0.0450 | 0.0627 | 0.0627 | 0.0630 | 1.25 |
| fdtd-2d | 0.5556 | 0.4290 | 1.3624 | 0.5008 | 0.5066 | 0.91 |
| heat-3d | 0.0060 | 0.0034 | 0.0385 | 0.0055 | 0.0054 | 0.89 |
| jacobi-1d | 0.0004 | 0.0002 | 0.0007 | 0.0002 | 0.0002 | 0.60 |
| jacobi-2d | 0.6747 | 0.5213 | 1.5905 | 0.5507 | 0.5495 | 0.81 |
| seidel-2d | 0.0889 | 0.0901 | 0.1153 | 0.1154 | 0.1172 | 1.32 |

Geometric means over gcc -O3 (znver4): start 2.39 (2.67), start+vec 0.99 (1.10), now 0.70 (0.78).

loops.c (ms, minimum of 5): geometric mean over gcc -O3 (znver4): start 2.47 (3.79), start+vec 0.74 (1.14), now 0.71 (1.09).

User-mode cycles, median of 8 link positions [range], minimum of 3 runs each (`scripts/bench_cycles.py`):

| program | gcc -O3 | gcc znver4 | start | now | now / gcc -O3 | instructions now / gcc -O3 |
|---|---:|---:|---:|---:|---:|---:|
| zlib | 1.289 [1.287-1.291] | 1.112 [1.110-1.113] | 1.990 [1.983-1.994] | 1.821 [1.814-1.868] | 1.41 | 1.38 |
| lua | 1.743 [1.721-1.780] | 1.729 [1.719-1.734] | 2.460 [2.443-2.511] | 2.432 [2.429-2.543] | 1.40 | 1.48 |
| zstd | 0.367 [0.366-0.367] | 0.366 [0.365-0.367] | 0.854 [0.847-0.857] | 0.809 [0.809-0.812] | 2.20 | 1.99 |
| mbedtls | 0.779 [0.777-0.782] | 0.763 [0.762-0.764] | 1.089 [1.089-1.089] | 1.016 [1.016-1.017] | 1.30 | 1.32 |
| sqlite | 1.602 [1.568-1.651] | 1.654 [1.629-1.676] | 2.552 [2.531-2.584] | 2.485 [2.447-2.496] | 1.55 | 1.52 |

Time over gcc -O3, candidate only: xz 1.31, x264 2.02, Olden 1.62 (10 programs), lattice-Boltzmann 1.77, Rodinia hot regions
1.97 (10 programs, without nn and myocyte; heartwall and backprop as whole programs).

Compile time of sqlite3.c, wall, median of 7: start 0.48 s, now 0.51 s; gcc -O3 18.5 s (median of 3).

A copied compiler binary needs the repository's `include/` directory next to its own directory; without it xz, x264 and Rodinia do not build.

### 2026-12-31: loops where gcc -O3 was still ahead (branch vec3)

| cause | programs | fix |
|---|---|---|
| floating-point locals stayed in the stack frame, so a sum went through memory in every step | atax, mvt, gemver, cholesky, deriche, bicg, nbody | `o2_xslot_stage` (src/gpu_ir_xslot.cuh): up to 32 frame slots to XMM0..13, per live range; `GPUCC_XSLOT=0` turns it off |
| no vector loop or promoted element next to a column, flat or reversed reference | lu, ludcmp, syrk, syr2k, durbin | linear subscripts |
| a scalar sum inside a nest that walks a column | symm, deriche | private scalars as rows |
| a stored value reloaded in the next step | seidel-2d, adi | carried elements |
| maximum written with `?:` | nussinov | conditional maximum |
| load, add, store as three operations | histogram | `op [m],x` in the combiner |

Kernel seconds (minimum; busy machine, taken while the changes were being made, not all on the final tree):

| program | gcc -O3 | before | after | before / gcc | after / gcc |
|---|---:|---:|---:|---:|---:|
| atax | 0.00325 | 0.00943 | 0.00299 | 2.90 | 0.92 |
| mvt | 0.00598 | 0.01035 | 0.00359 | 1.73 | 0.60 |
| gemver | 0.00782 | 0.01153 | 0.00495 | 1.47 | 0.63 |
| cholesky | 0.00512 | 0.02099 | 0.00516 | 4.10 | 1.01 |
| lu | 0.01035 | 0.02113 | 0.00682 | 2.04 | 0.66 |
| syrk | 0.29966 | 0.39893 | 0.30097 | 1.33 | 1.00 |
| symm | 0.51974 | 0.66558 | 0.12992 | 1.28 | 0.25 |
| durbin | 0.00163 | 0.00511 | 0.00191 | 3.14 | 1.17 |
| nussinov | 0.01147 | 0.01765 | 0.00533 | 1.54 | 0.46 |
| deriche | 0.11187 | 0.22077 | 0.11283 | 1.97 | 1.01 |
| adi | 0.05200 | 0.06405 | 0.04747 | 1.23 | 0.91 |
| seidel-2d | 0.09063 | 0.11889 | 0.09538 | 1.31 | 1.05 |

Still behind: Rodinia (kmeans: rows through `float**` and a call per point; particlefilter: `findIndex` is not
inlined; srad_v1: integer temporaries as subscripts; heartwall: everything is a struct member) and nbody (struct fields).

### 2026-12-31: floating-point locals in registers, column loops, values carried between steps (branch vec3)

`scripts/quick.py` (PolyBench at MEDIUM size), new = this state, old = the clean baseline before the syrk fix:

```
over gcc -O3       new cycles  new instr   old cycles  old instr
zlib                     1.42       1.38         1.48       1.38
lua                      1.37       1.48         1.37       1.48
zstd                     2.22       1.96         2.24       1.99
mbedtls                  1.31       1.32         1.31       1.32
sqlite                   1.53       1.51         1.55       1.52
five, mean               1.54       1.52         1.56       1.52
PolyBench, mean          0.46                    0.82           
slowest: syr2k 1.1, seidel-2d 1.0, deriche 1.0, trisolv 1.0, cholesky 1.0, syrk 1.0
changed over 7% (new/old): syrk 0.10, symm 0.19, syr2k 0.22, cholesky 0.24, bicg 0.26, mvt 0.26, atax 0.28, nussinov 0.30, durbin 0.31, gemver 0.31, lu 0.32, deriche 0.43, ludcmp 0.63, adi 0.74, seidel-2d 0.79, covariance 0.92
build 33 s, waited 0 s, measured 6 s
```

Checks: gate 303, PolyBench 30/30, LLVM SingleSource 201 and GCC torture 1434 matching (as before), Rodinia as before, kernel boots.

### 2026-12-31: local structs and arrays in registers (GPUCC_OPT2B bit 15)

What kept them in memory. In mbedTLS's SHA-256 three places need `local.A[]` in memory: the fill loop with a variable index, the output
loop, and the wipe at the end. Rewriting one or two of them by hand helps little, all three gives 872 instructions instead of
1107 (gcc -O3: 983). In zstd's sequence encoder it was something else: the address of the bit stream sat in the parameter slots of inlined
helpers, the code generator uses those slots for ordinary values as well, and dead `if (MEM_32bits())` arms added more uses.

What was built (`src/gpu_ir_opt2.cuh`, comment "splitting"): a slot may change between register and memory on the way, with the moves
in front of and behind loops; addresses in slots are followed along the flow (`o2_addrflow_stage`); unreachable code goes first.

Cycles against ed3671f, two to four link positions, minimum of 2 runs: zstd -16.7%, mbedTLS -10.6% (instructions -7.9%, -17.2%);
zlib and Lua within 1%. SQLite was 4% slower at first: a 2-byte store followed by an 8-byte load of the same slot
(no store forwarding) in the parser. Such slots are not split any more, and SQLite is within the spread of link positions.
Of the -16.7% in zstd about 12 come from the address and dead-code stages alone. These numbers were
taken before the 6000-op limit went in. Compile time of sqlite3.c: about +20 ms (loaded machine, minimum 510 -> 528 ms).

On the tree with vec3 merged, `scripts/quick.py` against gcc -O3 (old = ed3671f, which has neither): zstd 2.06 -> 1.75, mbedTLS 1.30 -> 1.14,
SQLite 1.51 -> 1.50, Lua 1.38 -> 1.36, zlib 1.44 -> 1.45. (The PolyBench change in that run is vec3's.)

Two older defects of the stage went with it. Volatile locals were given registers; now they stay in memory (tests/hip/vollocal.c, counted in the
object code). And in a function of fewer than 1024 ops the locals behind a large array get registers too: the slot table skips
the parts of the frame no access names.

Left: a hot loop that touches a slot once keeps it in memory in the whole loop; `FSE_initCState2` is not inlined, so the three
`FSE_CState_t` of the encoder really escape; functions of 6000 IR ops or more (`sqlite3VdbeExec`) are not split.

### 2026-12-31: calls, recursion and floating-point code outside array loops (branch fpcode)

Olden power, bh and treeadd. What the extra instructions were:

| cause | programs | fix |
|---|---|---|
| loops of 2 or 3 iterations over small local arrays: counter, guard and branch every time, and an indexed array cannot live in registers | power, bh | written out by the code generator (`try_unroll_for`, [inlining.md](inlining.md)) |
| a recursive function runs one level per call | treeadd, bisort, health | copies of the function inside itself (`inl5_self_levels`) |
| `if (p == NULL) return 0;` behind a full prologue | treeadd | early exits in front of the prologue (`src/gpu_ir_exit.cuh`) |
| only `static` functions were inlined | power | external ones too, except weak ones and with `-fPIC` |
| `1 / (1 + x)`: the integer constant converted at run time; copies made with `movsd r,r`, which waits for the old target | power | constant folded in the value pass; `movaps` |

Billions of user-mode cycles (middle of 3 runs, busy machine; before and after not in the same minute):

| program | gcc -O3 | before | after | before / gcc | after / gcc | instructions after / gcc |
|---|---:|---:|---:|---:|---:|---:|
| power | 1.65-1.67 | 3.94 | 2.43 | 2.38 | 1.46 | 2.67 |
| bh | 4.43-4.66 | 8.56 | 8.11 | 1.93 | 1.74 | 2.01 |
| treeadd | 8.88-9.40 | 20.57 | 11.91 | 2.32 | 1.27 | 0.98 |

Not better: heartwall (3 frames) takes 12% fewer instructions and 5 to 8% more cycles; not explained (not the loop alignment).
sqlite3.c: `.text` +9%, compile time unchanged within the noise.

Left: struct copies of a parameter passed by value (bh: the frame-slot stage's field work); values that live across the `sqrt` errno
call stay in memory although the call is almost never made; address of a local array handed to an inlined function stays a pointer;
pairs of divisions that gcc does in one `divpd`; `fabs` through a general register.

Found on the way, older than this branch: decimal floating-point literals are not always rounded correctly (`1e300`, `1e23`, `1e50` are one unit off,
`2.2250738585072014e-308` becomes 0).

### 2026-12-31: the same command gave different code (branch unstable)

A kernel batch (1,778 files, 18 waves) compiled `drivers/pci/remove.c` right once and wrong from then on, with the same binary: a
call that `CONFIG_OF=n` makes dead stayed, and the kernel did not link. Two defects in `k_fx_vol`, the pass that collects the
names of volatile objects ([facts.md](facts.md)), and one found on the way:

| defect | effect | fix |
|---|---|---|
| its threads read the filter that other threads were filling | the set depended on timing; since volatile type names mark locals (branch sroa) that decides whether a local's value is known | rounds that read the previous round's filter, until nothing is added |
| it took type names, parameters and initialisers for declared names | `bool`, `device`, `device_node` became volatile and fed the next `typeof`; more than half of the filter's bits were set in two waves | only declared names: about 200 to 300 bits per wave |
| a typedef of a typedef of a typedef of a volatile type could be missed (fixed number of rounds) | accesses merged that must not be | the same rounds |
| the code generator's `DeclScratch` header was never initialised | right only while fresh GPU memory is zero; crash or hang otherwise | `dscr.init()` per worker |

The batch's code: 11,201 KB before, 11,086 KB now, the same functions in every run. Still open: the order of functions in `.text` differs in about 40 of the
1,778 objects from run to run (their code does not), as does the order of literals.

### 2026-12-31: a register per live range (GPUCC_RANGES)

`o2_range_stage` ([ranges.md](ranges.md)): what the frame-slot stage left in memory gets registers live range by live range, and a value may be
in memory only around a call in an unlikely arm. Cycles over gcc -O3, before -> after: Lua 1.37 -> 1.20 (median of six link positions); minimum
of 3 runs at one position: zstd 1.90 -> 1.75; SQLite 1.48 -> 1.49, zlib 1.36 -> 1.36 and mbedTLS 1.03 -> 1.06 are within the noise of such a run.
Instructions: Lua -6.6%, zstd -2.5%, SQLite -1.1%. Compile time of sqlite3.c and shell.c 606 -> 640 ms. Functions of more than 16384 IR ops are left out.

### 2026-12-31: wrong code from the front end ([frontend-fixes.md](frontend-fixes.md))

Twelve defects, all from the first commit. Before: 18 of 36 programs of `tests/hip/fuzz_front.py` and 1 in 25 to 30 of the simpler generator differed from gcc. After: see
the table there. The C programs of the LLVM test-suite's MultiSource part: before, oggenc crashed and no other program that builds differed.
