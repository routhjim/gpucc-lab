# Closing the gap to gcc -O3: what GCC does, what it is worth here, what ports

Status: work in progress on branch `gcc-study`. Section 1 (measurements) is filled in first; the per-pass
analysis, the infrastructure recommendation and the roadmap follow in later commits.

## 1. Ablation: which GCC optimisations matter on our workloads

### 1.1 Method

- Compiler: gcc 16.2.1 (the installed one). Flag list from `gcc -O3 -Q --help=optimizers`; every flag that
  -O3 turns on and that names an optimisation was turned off alone (`-O3 -fno-<name>`), plus groups,
  parameter changes, each -O3-only flag added to -O2, and flags added to / removed from -O1.
- Driver: `scripts/gccstudy/ablate.py` (variants in `scripts/gccstudy/variants.txt`, raw numbers in
  `scripts/gccstudy/results.csv`, tables by `scripts/gccstudy/report.py`).
- Metric: user-mode hardware counters of the benchmark process, read with `perf_event_open`
  (`scripts/gccstudy/cnt.c`). **Executed instructions are exact** (identical builds repeat to within 1e-5).
  **Cycles are the minimum of 3 runs** on a core that runs nothing else of ours; the machine was shared with
  other jobs, and three identical -O3 builds differed by up to 2% on the programs and up to 5% on the small
  kernels (table 1.3). A cycle difference under about 3% is therefore not evidence of anything. Wall time is
  not reported.
- Workloads: the five programs with the sources, defines and test drivers of `scripts/bench_runtime_hip.py`
  (zlib 4 MB compress+uncompress x20; zstd level 3 x60; mbedTLS SHA-256 of 64 MB; Lua `fib(35)`; SQLite
  300k-row insert plus two aggregates), two broader scripts (`tests/hip/lua_mix.lua`, `tests/hip/sqlite_mix.sql`),
  the twelve kernels of `tests/hip/loops.c` and six PolyBench/C kernels (gemm LARGE; heat-3d, lu, fdtd-2d,
  floyd-warshall, jacobi-2d MEDIUM, so that cache misses do not hide the compiler). For loops.c and PolyBench
  only the timed kernel is counted (`scripts/gccstudy/kclock.c` samples the counters at the program's own
  timer calls).
- Only code that executes is rebuilt per variant. Files that are linked but never run in the benchmark
  (zstd's lazy/opt/ldm/mt strategies, SQLite's shell.c, mbedTLS apart from sha256.c and platform_util.c,
  PolyBench's polybench.c, the test drivers) are compiled once with gcc -O2 and shared by all variants,
  gpucc's included. Each source file is compiled separately (no LTO), as in the benchmark script.
- Every program's output is compared with the -O3 output; `!` marks a variant whose output differs
  (in this study only floating-point kernels under FMA contraction or -ffast-math).
- gpucc: the merge-next build of 2026-12-30 (commit 9867434), default options, same sources and drivers.

Reading the tables: every cell is `instructions / cycles`.

### Levels (ratio to gcc -O3; instructions / cycles)

| variant | zlib | zstd | mbedtls | lua | lua_mix | sqlite | sqlite_mix | five (geo) | loops (geo) | PolyBench (geo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| O0 | 2.58x / 3.17x | 5.01x / 7.45x | 1.85x / 2.03x | 2.10x / 2.28x | 2.50x / 2.88x | 3.63x / 3.59x | 3.55x / 3.17x | 2.83x / 3.30x | 5.89x / 7.80x | 7.84x / 7.40x |
| Og | 1.22x / 1.22x | 1.46x / 1.59x | 1.17x / 1.20x | 1.15x / 0.95x | 1.34x / 1.45x | 1.20x / 1.27x | 1.24x / 1.29x | 1.23x / 1.23x | 2.37x / 2.69x | 2.99x / 3.12x |
| O1 | 1.18x / 1.24x | 1.07x / 1.12x | 1.00x / 0.97x | 1.06x / 0.95x | 1.35x / 1.45x | 1.12x / 1.16x | 1.15x / 1.17x | 1.08x / 1.08x | 1.82x / 1.70x | 1.45x / 1.87x |
| Os | 1.12x / 1.21x | 1.27x / 1.42x | 0.95x / 0.93x | 1.04x / 0.97x | 1.25x / 1.35x | 1.03x / 1.12x | 1.06x / 1.17x | 1.08x / 1.12x | 1.94x / 1.98x | 1.48x / 2.02x |
| O2 | 1.13x / 1.10x | 1.00x / 0.97x | 1.00x / 1.00x | 0.97x / 0.93x | 1.12x / 1.18x | 1.02x / 1.01x | 1.03x / 1.00x | 1.02x / 1.00x | 1.15x / 0.97x | 1.42x / 1.48x |
| O3 | 1.00x / 1.00x | 1.00x / 1.00x | 1.00x / 1.00x | 1.00x / 1.00x | 1.00x / 1.00x | 1.00x / 1.00x | 1.00x / 1.00x | 1.00x / 1.00x | 1.00x / 1.00x | 1.00x / 1.00x |
| O2-znver4 ! | 0.84x / 0.89x | 0.97x / 0.99x | 0.85x / 0.98x | 0.98x / 0.96x | 1.12x / 1.13x | 1.03x / 0.98x | 1.03x / 0.99x | 0.93x / 0.96x | 0.45x / 0.57x | 1.29x / 1.33x |
| O3-mtune-znver4 | 1.02x / 1.00x | 1.00x / 1.00x | 1.01x / 1.01x | 1.01x / 1.01x | 1.00x / 0.98x | 0.99x / 1.01x | 1.00x / 1.01x | 1.01x / 1.01x | 1.00x / 1.00x | 1.00x / 0.99x |
| O3-bmi | 0.98x / 1.00x | 1.00x / 1.03x | 0.85x / 0.96x | 1.00x / 0.98x | 1.00x / 1.01x | 1.00x / 1.02x | 1.00x / 1.01x | 0.96x / 1.00x | 1.00x / 1.00x | 1.00x / 1.01x |
| O3-avx2 ! | 0.80x / 0.89x | 1.03x / 1.08x | 0.85x / 0.94x | 1.01x / 0.92x | 1.01x / 1.00x | 1.04x / 1.03x | 1.03x / 1.04x | 0.94x / 0.97x | 0.59x / 0.67x | 0.50x / 0.76x |
| O3-x86-64-v3 ! | 0.80x / 0.89x | 1.03x / 1.01x | 0.85x / 0.94x | 1.01x / 0.95x | 1.01x / 0.99x | 1.04x / 1.05x | 1.02x / 1.02x | 0.94x / 0.97x | 0.59x / 0.66x | 0.50x / 0.68x |
| O3-x86-64-v3-nofma | 0.80x / 0.89x | 1.03x / 1.00x | 0.85x / 0.94x | 1.01x / 0.93x | 1.01x / 0.99x | 1.04x / 1.05x | 1.02x / 1.02x | 0.94x / 0.96x | 0.60x / 0.66x | 0.53x / 0.70x |
| O3-znver4 ! | 0.78x / 0.87x | 1.04x / 1.06x | 0.85x / 0.98x | 1.03x / 0.95x | 1.00x / 0.97x | 1.04x / 1.05x | 1.02x / 1.03x | 0.94x / 0.98x | 0.47x / 0.65x | 0.33x / 0.72x |
| O3-znver4-nofma | 0.78x / 0.87x | 1.04x / 1.00x | 0.85x / 0.98x | 1.03x / 0.97x | 1.01x / 0.98x | 1.04x / 1.01x | 1.02x / 1.01x | 0.94x / 0.97x | 0.48x / 0.66x | 0.35x / 0.70x |
| O3-znver4-256 ! | 0.80x / 0.87x | 1.03x / 1.00x | 0.85x / 0.98x | 1.03x / 0.96x | 1.00x / 0.96x | 1.03x / 1.03x | 1.01x / 1.02x | 0.94x / 0.97x | 0.58x / 0.68x | 0.50x / 0.74x |
| O3-znver4-512 ! | 0.78x / 1.24x | 1.04x / 1.49x | 0.85x / 0.98x | 1.03x / 0.91x | 1.00x / 0.96x | 1.04x / 1.07x | 1.02x / 1.03x | 0.94x / 1.12x | 0.47x / 0.65x | 0.33x / 0.70x |
| O3-znver4-novec ! | 1.08x / 1.12x | 1.02x / 1.01x | 0.88x / 1.00x | 1.03x / 1.08x | 1.01x / 0.98x | 1.00x / 0.97x | 1.01x / 1.00x | 1.00x / 1.03x | 1.42x / 1.53x | 1.29x / 1.33x |
| O3-znver4-novec-nofma | 1.08x / 1.11x | 1.02x / 1.01x | 0.88x / 0.99x | 1.03x / 1.09x | 1.01x / 0.99x | 1.00x / 0.97x | 1.01x / 1.00x | 1.00x / 1.03x | 1.47x / 1.57x | 1.38x / 1.43x |
| gpucc-9867434 | 2.12x / 1.63x | 2.99x / 3.08x | 2.66x / 2.79x | 2.46x / 1.85x | 2.34x / 1.94x | 1.83x / 1.72x | 1.90x / 1.62x | 2.38x / 2.14x | 3.60x / 2.90x | 6.87x / 8.72x |

### Repeatability (identical -O3 builds, % difference from the first)

| variant | zlib | zstd | mbedtls | lua | lua_mix | sqlite | sqlite_mix | five (geo) | loops (geo) | PolyBench (geo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| O3-rep2 | 0 / +0.1 | 0 / -0.1 | 0 / -0.2 | 0 / -1.5 | +0.1 / -0.7 | 0 / -0.5 | 0 / -0.7 | 0 / -0.4 | 0 / 0 | 0 / +0.9 |
| O3-rep1 | 0 / +0.8 | 0 / +4.8 | 0 / +0.1 | 0 / -1.0 | 0 / 0 | 0 / +0.4 | 0 / +0.8 | 0 / +1.0 | 0 / +1.5 | 0 / +5.5 |
| O3-rep3 | 0 / +0.3 | 0 / +3.9 | 0 / +0.5 | 0 / -1.1 | +0.1 / +1.2 | 0 / -1.4 | 0 / +1.8 | 0 / +0.4 | 0 / +0.5 | 0 / 0 |

### Leave-one-out at -O3 (% change when the flag is turned off; instructions / cycles)

| variant | zlib | zstd | mbedtls | lua | lua_mix | sqlite | sqlite_mix | five (geo) | loops (geo) | PolyBench (geo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -fno-inline | 0 / +0.5 | +54.2 / +180.7 | 0 / +0.2 | +0.6 / +0.2 | +12.8 / +24.5 | +10.7 / +15.0 | +11.6 / +11.1 | +11.4 / +26.6 | -72.1 / -73.5 | 0 / +1.3 |
| -fno-align-functions | 0 / +0.2 | 0 / -2.2 | 0 / -0.4 | -0.4 / -1.9 | +0.1 / +68.9 | 0 / +0.8 | 0 / -1.3 | -0.1 / -0.7 | 0 / -0.1 | 0 / +1.4 |
| -fno-ipa-bit-cp | 0 / +49.9 | 0 / +56.8 | 0 / +60.1 | 0 / +36.7 | +0.1 / +56.7 | +0.1 / +58.6 | 0 / +47.7 | 0 / +52.2 | 0 / +37.8 | 0 / +13.7 |
| -fno-crossjumping | 0 / +40.5 | 0 / +19.5 | 0 / -0.6 | -2.3 / -7.1 | -0.1 / +1.7 | 0 / -1.5 | 0 / +0.8 | -0.5 / +8.8 | 0 / +0.5 | 0 / +4.1 |
| -fno-if-conversion2 | 0 / +35.5 | 0 / +9.7 | 0 / +0.2 | 0 / -0.1 | 0 / -2.5 | -0.1 / -2.3 | -0.1 / -2.1 | 0 / +7.8 | 0 / 0 | 0 / +0.2 |
| -fno-inline-small-functions | 0 / 0 | +0.2 / -1.5 | 0 / -0.3 | -2.6 / -0.9 | +11.9 / +28.7 | +6.3 / +6.3 | +7.5 / +7.3 | +0.8 / +0.7 | 0 / -0.1 | 0 / +29.5 |
| -fno-hoist-adjacent-loads | 0 / +0.1 | 0 / -0.6 | 0 / -0.2 | 0 / -1.4 | +0.1 / -0.6 | 0 / -3.0 | 0 / -1.6 | 0 / -1.0 | 0 / -0.1 | 0 / +26.7 |
| -fno-inline-functions | 0 / +0.1 | -1.4 / -1.2 | 0 / +0.3 | -2.6 / -7.2 | +8.8 / +25.3 | +3.2 / +1.6 | +3.6 / +0.9 | -0.2 / -1.3 | 0 / +0.1 | 0 / +0.8 |
| -fno-cse-follow-jumps | +0.2 / -1.2 | +0.2 / -1.2 | 0 / -0.6 | 0 / +16.5 | +0.2 / -1.6 | 0 / -0.4 | +0.1 / -1.1 | +0.1 / +2.4 | 0 / +0.2 | 0 / +1.7 |
| -fno-ipa-cp-clone | 0 / +11.2 | 0 / -0.4 | 0 / -0.5 | 0 / +2.3 | 0 / +0.1 | +0.3 / -0.8 | +0.3 / +0.7 | +0.1 / +2.3 | 0 / +0.2 | 0 / +3.9 |
| -fno-guess-branch-probability | +2.1 / +1.4 | +2.7 / +8.0 | +3.4 / +1.6 | +2.8 / -7.5 | +7.6 / -2.0 | +2.9 / +6.9 | +3.1 / +6.5 | +2.8 / +1.9 | +1.1 / +4.5 | -0.2 / +10.1 |
| -fno-forward-propagate | +0.8 / -0.1 | -2.1 / -2.2 | +0.2 / +0.4 | 0 / +9.2 | 0 / -1.7 | +0.2 / -2.2 | +0.3 / -0.9 | -0.2 / +0.9 | 0 / +0.4 | 0 / +0.9 |
| -fno-caller-saves | +1.7 / +0.2 | -0.2 / -1.0 | 0 / +0.7 | +6.8 / -6.3 | +4.3 / -1.9 | +1.1 / +1.5 | +1.6 / -0.2 | +1.8 / -1.1 | 0 / 0 | 0 / +0.3 |
| -fno-auto-inc-dec | 0 / +0.4 | 0 / +1.0 | 0 / +4.9 | 0 / -1.3 | 0 / -0.1 | 0 / -0.8 | 0 / -0.2 | 0 / +0.8 | 0 / +1.4 | 0 / +0.4 |
| -fno-bit-tests | 0 / -0.1 | 0 / +0.5 | 0 / +1.9 | 0 / -0.1 | +0.1 / +1.4 | -0.7 / +3.9 | -0.7 / 0 | -0.1 / +1.2 | 0 / +0.1 | 0 / +1.3 |
| -fno-dce | 0 / -0.4 | 0 / -3.6 | 0 / -0.5 | 0 / -2.9 | +0.3 / +0.2 | +0.3 / -2.5 | +0.2 / -0.8 | +0.1 / -2.0 | 0 / -0.1 | 0 / +3.6 |
| -fno-inline-functions-called-once | 0 / -0.3 | +0.5 / +3.4 | 0 / -0.1 | 0 / +1.5 | +0.2 / 0 | -0.1 / -2.1 | -0.1 / -1.3 | +0.1 / +0.4 | 0 / +0.1 | 0 / +1.0 |
| -fno-expensive-optimizations | 0 / +0.4 | -2.1 / -1.5 | +1.0 / +3.0 | +2.3 / -1.8 | +0.3 / -2.7 | -0.1 / -0.1 | +0.2 / +1.0 | +0.2 / 0 | 0 / +0.4 | 0 / +0.8 |
| -fno-ipa-cp | 0 / +0.2 | -2.3 / -2.6 | 0 / +0.5 | 0 / -0.7 | 0 / +2.6 | +0.5 / -2.0 | +0.5 / +0.3 | -0.4 / -0.9 | 0 / +0.6 | 0 / +1.7 |
| -fno-fold-mem-offsets | 0 / -0.4 | 0 / -1.1 | 0 / 0 | 0 / -1.4 | 0 / +0.1 | 0 / +0.9 | 0 / +2.2 | 0 / -0.4 | 0 / -0.1 | 0 / +1.4 |
| -fno-align-jumps | 0 / -0.2 | 0 / +1.6 | 0 / -0.4 | 0 / -3.7 | +0.1 / -2.4 | +0.1 / +0.4 | +0.1 / +2.0 | 0 / -0.5 | 0 / -0.2 | 0 / +1.0 |
| -fno-early-inlining | 0 / -0.6 | -0.9 / -0.2 | 0 / -0.4 | +1.5 / -3.3 | -0.1 / -1.1 | +1.3 / -2.2 | +1.8 / -0.7 | +0.4 / -1.3 | 0 / +0.1 | 0 / +0.8 |
| -fno-aggressive-loop-optimizations | 0 / -0.1 | 0 / +0.6 | 0 / -0.8 | 0 / -2.6 | +0.1 / +0.2 | +0.2 / +0.3 | +0.1 / -0.9 | 0 / -0.5 | 0 / +0.3 | 0 / +1.7 |
| -fno-gcse | 0 / -0.5 | +0.7 / +1.3 | +0.1 / -0.1 | +0.4 / -0.5 | -0.2 / -1.1 | +1.5 / -1.8 | +1.5 / -1.9 | +0.5 / -0.3 | +0.1 / +0.4 | 0 / 0 |
| -fno-indirect-inlining | 0 / +0.2 | 0 / -1.2 | 0 / +0.7 | 0 / -0.3 | +0.1 / +0.3 | 0 / -2.4 | 0 / -1.4 | 0 / -0.6 | 0 / +0.2 | 0 / +1.3 |
| -fno-if-conversion | 0 / -0.2 | -3.3 / -2.4 | 0 / -0.4 | -1.7 / -3.4 | +0.1 / -1.5 | -0.4 / -2.5 | -0.3 / -0.7 | -1.1 / -1.8 | 0 / +0.4 | 0 / +1.2 |
| -fno-compare-elim | 0 / 0 | 0 / -2.0 | 0 / -0.6 | 0 / -0.4 | 0 / +1.1 | 0 / 0 | 0 / -1.1 | 0 / -0.6 | 0 / 0 | 0 / +0.8 |
| -fno-dep-fusion | 0 / -0.2 | 0 / -1.6 | 0 / -0.5 | 0 / -0.9 | +0.1 / -0.6 | 0 / -1.5 | 0 / -1.4 | 0 / -0.9 | 0 / +0.1 | 0 / +1.1 |
| -fno-gcse-after-reload | 0 / -0.8 | -0.2 / -3.0 | 0 / -0.5 | 0 / -1.4 | 0 / -1.0 | 0 / -1.1 | 0 / +0.7 | 0 / -1.4 | 0 / -0.2 | 0 / +1.0 |
| -fno-cprop-registers | 0 / -0.5 | +0.5 / -1.9 | 0 / +0.5 | 0 / -3.4 | +0.2 / +0.2 | +0.2 / -1.5 | +0.4 / -0.8 | +0.1 / -1.3 | 0 / +0.2 | 0 / +0.9 |
| -fno-ext-dce | 0 / 0 | 0 / -2.1 | 0 / -0.2 | 0 / -0.2 | 0 / +0.9 | 0 / +0.8 | 0 / +0.5 | 0 / -0.3 | 0 / -0.1 | 0 / +0.7 |
| -fno-code-hoisting | 0 / +0.3 | -0.5 / -2.4 | 0 / +0.1 | +0.9 / -2.5 | 0 / -1.5 | +0.1 / -2.5 | 0 / -1.0 | +0.1 / -1.4 | 0 / +0.1 | 0 / +0.8 |
| -fno-branch-count-reg | 0 / -0.1 | 0 / -2.1 | 0 / -0.2 | 0 / +0.1 | +0.2 / 0 | 0 / -1.4 | 0 / -1.5 | 0 / -0.7 | 0 / -0.2 | 0 / +0.8 |
| -fno-align-labels | 0 / +0.8 | 0 / -0.4 | 0 / +0.4 | 0 / -0.4 | 0 / +0.1 | 0 / -0.9 | 0 / -1.6 | 0 / -0.1 | 0 / -0.2 | 0 / +0.6 |
| -fno-function-cse | 0 / -0.5 | 0 / -0.3 | 0 / -0.1 | 0 / -1.3 | +0.1 / +0.8 | 0 / -1.6 | 0 / -0.8 | 0 / -0.8 | 0 / +0.4 | 0 / +0.2 |
| -fno-dse | 0 / -0.4 | 0 / -2.4 | +0.1 / 0 | 0 / -1.5 | +0.1 / -0.6 | +0.3 / -1.2 | +0.2 / -1.2 | +0.1 / -1.1 | 0 / +0.8 | 0 / +0.6 |
| -fno-ipa-icf-functions | 0 / 0 | 0 / -1.8 | 0 / -0.6 | 0 / -0.6 | +0.1 / +0.7 | 0 / -1.8 | 0 / -0.9 | 0 / -1.0 | 0 / -0.2 | 0 / +0.7 |
| -fno-gcse-lm | 0 / -0.4 | 0 / -1.7 | 0 / -0.3 | 0 / -1.5 | 0 / +0.1 | 0 / -1.4 | 0 / -1.0 | 0 / -1.1 | 0 / -0.3 | 0 / +0.6 |
| -fno-defer-pop | 0 / -0.5 | 0 / -2.7 | 0 / -0.5 | 0 / -1.3 | +0.1 / +0.1 | 0 / -0.5 | 0 / +0.3 | 0 / -1.1 | 0 / -0.3 | 0 / +0.5 |
| -fno-combine-stack-adjustments | 0 / -0.4 | 0 / -1.7 | 0 / -0.4 | 0 / -0.2 | +0.1 / 0 | 0 / -0.7 | 0 / -0.8 | 0 / -0.7 | 0 / +0.3 | 0 / +0.4 |
| -fno-align-loops | 0 / 0 | -0.5 / -1.2 | 0 / -0.1 | -1.7 / -1.1 | 0 / -1.8 | -0.3 / -2.2 | -0.3 / -1.6 | -0.5 / -0.9 | 0 / 0 | -0.1 / +0.2 |

Within 1 percent of -O3 on every program and on both suite means (1 flags): ipa-icf

### Loop kernels and PolyBench, per kernel (ratio to gcc -O3; instructions / cycles)

| kernel | O0 | O1 | O2 | O3 | O3-znver4 | gpucc-9867434 |
|---|---:|---:|---:|---:|---:|---:|
| loops:sum_u32 | 4.80x / 10.83x | 2.00x / 3.03x | 1.00x / 1.01x | 1.00x / 1.00x | 0.30x / 0.60x | 2.40x / 2.87x |
| loops:dot_i32 | 2.86x / 3.05x | 1.00x / 1.05x | 1.00x / 1.00x | 1.00x / 1.00x | 0.27x / 0.22x | 1.29x / 1.33x |
| loops:saxpy_f32 | 12.16x / 3.06x | 3.41x / 0.51x | 0.97x / 0.17x | 1.00x / 1.00x | 1.00x / 1.00x | 5.84x / 0.94x |
| loops:dot_f64 | 5.71x / 7.95x | 1.71x / 2.00x | 1.00x / 1.00x | 1.00x / 1.00x | 0.25x / 0.25x | 3.14x / 2.01x |
| loops:matmul_f64 | 13.02x / 18.04x | 2.54x / 2.08x | 1.46x / 1.18x | 1.00x / 1.00x | 0.16x / 0.69x | 8.32x / 7.34x |
| loops:stencil_f32 | 21.27x / 17.07x | 2.84x / 2.93x | 3.12x / 2.91x | 1.00x / 1.00x | 0.18x / 0.76x | 15.88x / 10.77x |
| loops:histogram | 3.20x / 4.26x | 1.00x / 1.04x | 1.00x / 1.02x | 1.00x / 1.00x | 1.00x / 1.03x | 2.00x / 1.93x |
| loops:prefix_sum | 4.80x / 5.35x | 1.00x / 1.34x | 1.00x / 1.00x | 1.00x / 1.00x | 1.00x / 0.99x | 2.40x / 1.76x |
| loops:xorshift_mix | 1.94x / 2.62x | 1.00x / 1.00x | 1.00x / 1.00x | 1.00x / 1.00x | 1.00x / 1.00x | 1.44x / 1.06x |
| loops:count_if | 6.23x / 26.22x | 3.67x / 5.34x | 1.00x / 1.00x | 1.00x / 1.00x | 0.31x / 0.50x | 3.70x / 13.16x |
| loops:byte_scale | 6.48x / 19.44x | 2.46x / 2.24x | 1.19x / 1.18x | 1.00x / 1.00x | 1.00x / 0.99x | 5.42x / 3.43x |
| loops:nbody_f64 | 5.48x / 6.71x | 1.74x / 1.75x | 1.00x / 1.02x | 1.00x / 1.00x | 0.61x / 0.69x | 4.64x / 3.81x |
| pb:gemm | 9.95x / 12.77x | 1.99x / 2.27x | 1.99x / 2.30x | 1.00x / 1.00x | 0.19x / 0.62x | 6.96x / 6.74x |
| pb:heat-3d | 14.96x / 11.99x | 1.70x / 1.89x | 1.70x / 1.87x | 1.00x / 1.00x | 0.18x / 0.59x | 12.64x / 17.77x |
| pb:lu | 4.72x / 4.70x | 1.13x / 3.91x | 1.00x / 1.00x | 1.00x / 1.00x | 1.00x / 1.01x | 3.79x / 6.39x |
| pb:fdtd-2d | 8.54x / 8.59x | 1.69x / 1.71x | 1.69x / 1.72x | 1.00x / 1.00x | 0.18x / 0.71x | 8.48x / 11.46x |
| pb:floyd-warshall | 4.32x / 3.83x | 1.00x / 0.95x | 1.00x / 0.94x | 1.00x / 1.00x | 1.00x / 0.76x | 4.39x / 5.67x |
| pb:jacobi-2d | 8.92x / 6.96x | 1.42x / 1.54x | 1.42x / 1.55x | 1.00x / 1.00x | 0.18x / 0.68x | 8.50x / 8.82x |

### Absolute counters, gcc -O3

| workload | instructions | cycles | IPC | branches | branch misses | hot .text bytes |
|---|---:|---:|---:|---:|---:|---:|
| zlib | 5036038108 | 1316746756 | 3.82 | 525011547 | 419072 | 108156 |
| zstd | 1699928424 | 380585488 | 4.47 | 190204749 | 28276 | 447493 |
| mbedtls | 4117910378 | 782507593 | 5.26 | 27307759 | 20007 | 10943 |
| lua | 7002840623 | 1789992222 | 3.91 | 1090021642 | 3592387 | 315784 |
| lua_mix | 61528928 | 19107284 | 3.22 | 15392203 | 142698 | 315784 |
| sqlite | 4536121227 | 1684924973 | 2.69 | 1032542701 | 570892 | 1394496 |
| sqlite_mix | 346652916 | 149958702 | 2.31 | 78422289 | 424721 | 1394496 |
| loops:sum_u32 | 524288667 | 80056354 | 6.55 |  |  |  |
| loops:dot_i32 | 1468007862 | 379877751 | 3.86 |  |  |  |
| loops:saxpy_f32 | 431029923 | 451515141 | 0.95 |  |  |  |
| loops:dot_f64 | 734004309 | 317884173 | 2.31 |  |  |  |
| loops:matmul_f64 | 372008674 | 67924294 | 5.48 |  |  |  |
| loops:stencil_f32 | 294645726 | 74466975 | 3.96 |  |  |  |
| loops:histogram | 1048580329 | 223956916 | 4.68 |  |  |  |
| loops:prefix_sum | 524288176 | 120029055 | 4.37 |  |  |  |
| loops:xorshift_mix | 1677722670 | 420562607 | 3.99 |  |  |  |
| loops:count_if | 629146817 | 105136292 | 5.98 |  |  |  |
| loops:byte_scale | 852193165 | 215580981 | 3.95 |  |  |  |
| loops:nbody_f64 | 325680419 | 91623509 | 3.55 |  |  |  |
| pb:gemm | 5310913407 | 905829598 | 5.86 |  |  | 2303 |
| pb:heat-3d | 143968455 | 32036322 | 4.49 |  |  | 2991 |
| pb:lu | 171864346 | 54625871 | 3.15 |  |  | 1927 |
| pb:fdtd-2d | 82142251 | 16354851 | 5.02 |  |  | 2910 |
| pb:floyd-warshall | 1129256225 | 256789587 | 4.40 |  |  | 1072 |
| pb:jacobi-2d | 86900045 | 20736421 | 4.19 |  |  | 1887 |

