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

Executed instructions at 573cdfb against gcc -O3 (benchmark workloads, integration agent's measurement):
zlib 8.39 vs 5.04 billion (1.67x), Lua 11.75 vs 7.00 (1.68x), zstd 3.97 vs 1.70 (2.33x), mbedTLS SHA-256
6.71 vs 4.12 (1.63x), SQLite 7.62 vs 4.53 (1.68x), xz 19.8 vs 10.5 (1.90x), x264 126.9 vs 29.0 (4.38x).
The sporadic start-up hangs and crashes of gpucc were traced to a race in the ROCm runtime library and
are guarded against from this commit on (docs/amd-toolchain.md).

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
