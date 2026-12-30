# Benchmark-suite scripts

Three free suites, each with one script that rebuilds the numbers in `docs/suites-amd.md`.
All paths are relative to the repository; `benchmarks/` is the data root.

| script | suite | data it expects |
|---|---|---|
| `polybench.py` | PolyBench/C 4.2.1, 30 kernels | `benchmarks/PolyBenchC-4.2.1` |
| `rodinia.py` | Rodinia 3.1, the C programs under `openmp/` | `benchmarks/gpu-rodinia` and the data set (below) |
| `llvm_ts.py` | llvm-test-suite, single-file C programs | `benchmarks/llvm-test-suite` |
| `nondet_scan.py` | same files as `llvm_ts.py`, each compiled N times | same |

Run them from the repository root with the build environment set up, for example

    scripts/suites/polybench.py            # correctness, then timing
    scripts/suites/polybench.py --no-time gemm lu
    scripts/suites/rodinia.py
    scripts/suites/llvm_ts.py              # SingleSource/Benchmarks and UnitTests
    scripts/suites/llvm_ts.py --torture    # SingleSource/Regression/C (GCC C torture tests)
    scripts/suites/nondet_scan.py 6

Each prints markdown tables and writes them, with the raw records as JSON, to `results/suites/`.

Environment: `GPUCC` (default `build-hip/gpucc`), `GCC`, `JOBS`, `SUITES_WORK` (scratch directory,
default a new one under `$TMPDIR`), `SUITES_OUT`, and per script `TIME_JOBS`, `LARGE_LIMIT`,
`RODINIA_DATA`.

## Method

- Every source file is compiled by its own `gpucc -c` process and gcc links, because of the open
  nondeterminism bug (several files in one invocation often give a wrong object).
- A program that does not reproduce the gcc result is rebuilt and rerun, three attempts in all.
  "flaky" means a later attempt matched; a failure listed without that word failed every time.
- The reference is always `gcc -O1 -ffp-contract=off`.

## Getting the data

    git clone --depth 1 https://github.com/yuhc/gpu-rodinia benchmarks/gpu-rodinia
    git clone --depth 1 https://github.com/llvm/llvm-test-suite benchmarks/llvm-test-suite

PolyBench/C 4.2.1 is the tarball from the PolyBench project page, unpacked as
`benchmarks/PolyBenchC-4.2.1`.

The Rodinia inputs are not in the git repository. Its README names a 378 MB archive
(`rodinia-3.1-data.tar.gz`, SHA-256 `b90994d5...4fce8cd8`); unpack the directories `b+tree heartwall
hotspot3D kmeans leukocyte lud myocyte nn srad` into `benchmarks/rodinia-data/` (or into
`benchmarks/gpu-rodinia/data/`, or point `RODINIA_DATA` at them). Programs whose input is missing are
built and reported as "built, not run".

## Rodinia specifics

The programs are built without OpenMP. `rodinia_stub/omp.h` and `omp_stub.c` supply the few OpenMP
runtime calls; `fixed_time.c` replaces `time()` for lavaMD and particlefilter, which seed `rand()`
from the clock; myocyte prints nothing checkable, so its own commented-out result print is switched
on in a scratch copy. The stubs are compiled with gcc for both builds.
