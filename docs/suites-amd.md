# Three free benchmark suites on the AMD port

How gpucc (HIP build, RX 7900 XTX, branch `hip-port` at f8b6a93) does on PolyBench/C 4.2.1, the C
programs of Rodinia 3.1 `openmp/`, and the single-file C programs of the LLVM test-suite. Section 8 adds
SPEC-like programs (xz, x264, Olden, a lattice-Boltzmann kernel).
Correctness first, then run time of the generated code. Measured 2026-12-30 on a Ryzen 9 8945HX with
gcc 16.2.1 as the reference compiler. The scripts are in `scripts/suites/` (see its README), the
small reproducers for the defects found were in `tests/hip/findings/` and are now regression tests (section 7).

Method, the same for all three: every source file gets its own `gpucc -c` process and gcc links;
the reference is `gcc -O1 -ffp-contract=off`; a program that does not reproduce the reference is
rebuilt and rerun, three attempts in all. "flaky" = a later attempt matched (failed sometimes);
everything else listed as a failure failed on all attempts.

Caveats that apply to every number here:

- gpucc has an open nondeterminism bug: the same single file does not always compile to the same
  object, and some of the variants are wrong (section 4). A "match" therefore means "matched within
  three tries", and a program that is wrong in a minority of compiles can pass unnoticed.
- Other jobs were using the same GPU and CPU while these ran, so run times are good to roughly 10%,
  not better. Timings are single runs (Rodinia: best of two).
- During the runs gpucc itself sometimes died in bursts (SIGSEGV inside `libhsa-runtime64.so`, or
  `terminate called after throwing an instance of 'rocr::AMD::hsa_exception'`), also on a
  hello-world file that compiled 100+ times without trouble otherwise. The retries absorb this; it
  is listed under section 5, not counted against any program.

## Summary

| suite | programs | match first time | flaky | fail every time | not checkable |
|---|---:|---:|---:|---:|---:|
| PolyBench/C 4.2.1 (SMALL, array dump) | 30 | 30 | 0 | 0 | 0 |
| Rodinia 3.1 openmp, C programs | 12 | 10 | 0 (heartwall flaky in 2 of 3 earlier runs) | 1 (backprop does not link) | 1 (myocyte) |
| LLVM SingleSource Benchmarks + UnitTests | 228 | 193 | 3 | 32 | - |
| LLVM SingleSource/Regression/C (GCC torture; extra) | 1589 | 1167 | 3 | 419 | - |

Generated-code speed, gpucc time over gcc time (geometric mean): PolyBench 2.86x of `gcc -O3` and
1.60x of `gcc -O1`; Rodinia whole-program 1.6x to 4.2x of `gcc -O3`, lud 8.5x (programs running
for milliseconds left aside);
46 LLVM SingleSource benchmarks that run 0.2 s or longer: 1.95x of `gcc -O1` (0.96x to 4.46x).

## 1. PolyBench/C 4.2.1

`scripts/suites/polybench.py`. Correctness: `-DPOLYBENCH_DUMP_ARRAYS -DSMALL_DATASET`, the dump must
be byte-identical to gcc -O1's.

All 30 kernels match on the first attempt in the recorded run. In an earlier run of the same script
gramschmidt crashed on the first attempt and matched on the second (the nondeterminism bug), so
29 + 1 flaky is an equally fair reading.

Speed: `-DPOLYBENCH_TIME`, LARGE_DATASET where gcc -O3 needs under 10 s, else MEDIUM (only
seidel-2d). Seconds are the kernel time the program prints. The timing binaries also dump their
arrays after the timed region, and the gpucc dump is compared with gcc -O3's at this size too
(last column).

| kernel | dataset | gcc -O1 s | gcc -O3 s | gpucc s | gpucc / gcc -O3 | gpucc / gcc -O1 | gpucc output vs gcc -O3 |
|---|---|---:|---:|---:|---:|---:|---|
| correlation | LARGE | 2.3153 | 0.8691 | 2.4278 | 2.79 | 1.05 | match |
| covariance | LARGE | 2.3084 | 0.8769 | 2.4158 | 2.75 | 1.05 | match |
| 2mm | LARGE | 3.7000 | 0.9717 | 3.8341 | 3.95 | 1.04 | match |
| 3mm | LARGE | 6.0639 | 1.5950 | 6.1677 | 3.87 | 1.02 | match |
| atax | LARGE | 0.0101 | 0.0034 | 0.0117 | 3.47 | 1.15 | match |
| bicg | LARGE | 0.0098 | 0.0095 | 0.0098 | 1.04 | 1.00 | match |
| doitgen | LARGE | 1.0729 | 0.2693 | 1.1818 | 4.39 | 1.10 | match |
| mvt | LARGE | 0.0183 | 0.0056 | 0.0189 | 3.38 | 1.03 | match |
| gemm | LARGE | 0.4096 | 0.1764 | 1.1896 | 6.74 | 2.90 | match |
| gemver | LARGE | 0.0225 | 0.0106 | 0.0266 | 2.51 | 1.18 | match |
| gesummv | LARGE | 0.0038 | 0.0039 | 0.0040 | 1.02 | 1.04 | match |
| symm | LARGE | 0.6395 | 0.5605 | 1.1417 | 2.04 | 1.79 | match |
| syr2k | LARGE | 0.7007 | 0.6650 | 1.2402 | 1.87 | 1.77 | match |
| syrk | LARGE | 0.3396 | 0.3072 | 0.6955 | 2.26 | 2.05 | match |
| trmm | LARGE | 1.3326 | 0.4629 | 1.4359 | 3.10 | 1.08 | match |
| cholesky | LARGE | 3.0638 | 0.8240 | 3.0162 | 3.66 | 0.98 | match |
| durbin | LARGE | 0.0020 | 0.0017 | 0.0036 | 2.16 | 1.81 | match |
| gramschmidt | LARGE | 2.2792 | 1.2319 | 2.6849 | 2.18 | 1.18 | match |
| lu | LARGE | 6.1238 | 1.6570 | 9.4617 | 5.71 | 1.55 | match |
| ludcmp | LARGE | 1.7389 | 1.7129 | 4.1624 | 2.43 | 2.39 | match |
| trisolv | LARGE | 0.0049 | 0.0019 | 0.0050 | 2.59 | 1.03 | match |
| deriche | LARGE | 0.1237 | 0.1250 | 0.2539 | 2.03 | 2.05 | match |
| floyd-warshall | LARGE | 8.9454 | 9.4874 | 34.7207 | 3.66 | 3.88 | match |
| nussinov | LARGE | 2.3457 | 2.3473 | 6.6230 | 2.82 | 2.82 | match |
| adi | LARGE | 9.0832 | 7.3305 | 9.8277 | 1.34 | 1.08 | match |
| fdtd-2d | LARGE | 0.7827 | 0.5749 | 3.3007 | 5.74 | 4.22 | match |
| heat-3d | LARGE | 2.1610 | 1.1761 | 10.1501 | 8.63 | 4.70 | match |
| jacobi-1d | LARGE | 0.0006 | 0.0004 | 0.0015 | 3.57 | 2.48 | match |
| jacobi-2d | LARGE | 1.0901 | 0.8460 | 3.4965 | 4.13 | 3.21 | match |
| seidel-2d | MEDIUM | 0.1149 | 0.0891 | 0.1205 | 1.35 | 1.05 | match |

Geometric mean of gpucc time over gcc -O3: 2.86; over gcc -O1: 1.60 (30 kernels).

Largest gaps to gcc -O3: heat-3d 8.6x, gemm 6.7x, fdtd-2d and lu 5.7x. Closest: gesummv, bicg
(1.0x), adi and seidel-2d (1.3x). Why each kernel lands where it does was not analysed.

## 2. Rodinia 3.1, `openmp/` C programs, built without OpenMP

`scripts/suites/rodinia.py`. Inputs are the commands in each program's `run` file (lud uses the
2048.dat input instead of `-s 8000`). The data set is the 378 MB archive the Rodinia README points
to (checksum verified), unpacked to `benchmarks/rodinia-data/`. Output compared: stdout without its
timing lines, plus every file the program writes (`-DOUTPUT` where the program has it).
"hot region" is the time the program itself prints for its kernel; these are the candidates for
opportunistic GPU execution.

| program | C files | gpucc build | output vs gcc -O1 | attempts | exit code | gcc -O3 s | gpucc s | ratio | hot region gcc -O3 s | hot region gpucc s | hot ratio |
|---|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|
| b+tree | 5 | ok | pass | match | same | 0.442 | 1.039 | 2.35 | 0.0153 | 0.0259 | 1.69 |
| backprop | 4 | link | gpucc-link |  | - | 0.014 | - | - | - | - | - |
| heartwall | 3 | ok | pass | match | gcc 0, gpucc 51 | 11.350 | 47.892 | 4.22 | - | - | - |
| hotspot3D | 1 | ok | pass | match | same | 1.445 | 2.601 | 1.80 | 0.3680 | 0.9980 | 2.71 |
| kmeans | 4 | ok | pass | match | same | 1.337 | 3.006 | 2.25 | 0.9580 | 2.6073 | 2.72 |
| lavaMD | 4 | ok | pass | match | same | 1.318 | 2.897 | 2.20 | 1.2559 | 2.8334 | 2.26 |
| leukocyte | 66 | ok | pass | match | same | 5.223 | 8.505 | 1.63 | 1.1966 | 2.2463 | 1.88 |
| lud | 3 | ok | pass | match | same | 0.521 | 4.410 | 8.47 | 0.1846 | 4.0678 | 22.03 |
| myocyte | 1 | ok | not comparable | wrong wrong wrong | gcc 0, gpucc 17 | 0.006 | 0.002 | 0.33 | 0.0054 | 0.0015 | 0.27 |
| nn | 1 | ok | pass | match | same | 0.004 | 0.004 | 1.05 | 0.0034 | 0.0036 | 1.03 |
| particlefilter | 1 | ok | pass | match | same | 0.200 | 0.459 | 2.30 | 0.1941 | 0.4504 | 2.32 |
| srad_v1 | 1 | ok | pass | match | gcc 0, gpucc 17 | 0.164 | 0.551 | 3.35 | 0.1492 | 0.5340 | 3.58 |

Not attempted (C++): bfs, cfd, hotspot, nw, pathfinder, streamcluster, mummergpu, srad_v2.

Notes per program:

- **backprop** does not link: `undefined reference to 'shared'`, `'private'`, `'firstprivate'`.
  The file has DOS line endings, and gpucc does not treat backslash CR LF as a line continuation, so
  the continuation lines of a multi-line `#pragma omp` are compiled as code. gpucc accepts the
  result without a diagnostic (reproducer: `crlf_continuation` in `tests/hip/findings/run.sh`).
- **heartwall** matched first time in the recorded run. In two earlier runs the first build crashed
  at run time (SIGSEGV) and the rebuild matched. Compiling `heartwall/AVI/avilib.c` alone 30 times
  gave 30 different objects, one of which crashed. Its exit code differs (gpucc 51, gcc 0) because
  `main` ends without `return`.
- **myocyte** is no correctness check: with its result print enabled, gcc -O1, -O2 and -O3 each
  print different numbers (and the -O0 build prints nothing), so the program depends on undefined
  behaviour. gpucc's numbers differ from all of them. Its timing row is meaningless for the same
  reason.
- **srad_v1**, **heartwall**, **myocyte**: exit code differs only because gpucc does not return 0
  from a `main` that reaches its closing brace (C99 5.1.2.2.3).
- **lavaMD**, **particlefilter** seed `rand()` from `time()`; a fixed `time()` is linked in.
- **lud** is the one large gap: 8.5x whole program, about 20x in the kernel (`lud_omp`). Not analysed.
- backprop, nn and myocyte run for milliseconds with the suite's inputs; their ratios are noise.

## 3. LLVM test-suite, single-file C programs

`scripts/suites/llvm_ts.py`. Reference: stdout and exit code of the gcc -O1 build. Included: every
`.c` file with a `main` under `SingleSource/Benchmarks` and `SingleSource/UnitTests`. Left out:
420 files for other architectures (LoongArch, PowerPC, AArch64, MIPS, Hexagon), 72 AVX-512 files,
the 32 PolyBench copies (section 1), 5 SetjmpLongjmp files the suite itself disables, and 18 files
gcc cannot build (17 use clang's `__attribute__((bitwidth))` or `__builtin_isfpclass`, 1 is AArch64 only).

| result | files |
|---|---:|
| compiles and matches (first attempt) | 193 |
| compiles and matches on a later attempt (flaky) | 3 |
| compiles but wrong output | 21 |
| compiles, program dies on a signal | 6 |
| gpucc fails to compile (all five are link errors, gpucc itself printed no diagnostic) | 5 |
| gpucc crashes or times out (120 s) | 0 |
| total | 228 |

| directory | files | match | flaky | wrong-exit | wrong-output | compile-fail | crash | timeout | run-crash | run-timeout |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SingleSource/Benchmarks/BenchmarkGame | 8 | 6 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 |
| SingleSource/Benchmarks/CoyoteBench | 3 | 2 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| SingleSource/Benchmarks/Dhrystone | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| SingleSource/Benchmarks/Linpack | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| SingleSource/Benchmarks/McGill | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| SingleSource/Benchmarks/Misc | 27 | 21 | 2 | 0 | 3 | 0 | 0 | 0 | 1 | 0 |
| SingleSource/Benchmarks/Shootout | 14 | 14 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| SingleSource/Benchmarks/Stanford | 11 | 10 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| SingleSource/UnitTests | 93 | 81 | 0 | 0 | 7 | 1 | 0 | 0 | 4 | 0 |
| SingleSource/UnitTests/HashRecognize | 15 | 15 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| SingleSource/UnitTests/Integer | 30 | 30 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| SingleSource/UnitTests/SignlessTypes | 6 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| SingleSource/UnitTests/Threads | 2 | 1 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| SingleSource/UnitTests/Vector | 12 | 0 | 0 | 0 | 7 | 4 | 0 | 0 | 1 | 0 |

### Failure groups

Every group below was confirmed with a reduced test (`tests/hip/findings/`), unless marked
otherwise. In every group gpucc compiles the file **without any diagnostic**; the failure shows
only at link or run time.

| cause | files | examples | what gpucc does |
|---|---:|---|---|
| GNU vector extension (`vector_size`) | 9 | UnitTests/Vector/build.c, simple.c, sumarray.c, BenchmarkGame/partialsums.c | wrong values or empty output; multiplies.c crashes |
| SSE intrinsics (`xmmintrin.h`) | 4 | Vector/SSE/sse.expandfft.c, sse.isamax.c, sse.shift.c | `_mm_add_ps` etc. left as undefined functions (link error) |
| bit-field layout: `#pragma pack`, `packed`, `ms_struct`, old `field:` designators | 7 | 2020-01-06-coverage-006.c, ms_struct-bitfield.c, 2009-04-16-BitfieldInitialization.c, 2006-01-23-UnionInit.c | wrong field values; the four ms_struct tests abort on their own layout check (only the `#pragma pack` case was reduced to a test) |
| static initializer that is a floating constant *expression* | 2 | BenchmarkGame/n-body.c, CoyoteBench/almabench.c | `double a = 2.0 * 3.5;` gives 2, `4 * 3.14` gives 12, `1.0 / 3.0` gives 1; later array/struct members shift |
| negative zero | 2 | 2004-02-02-NegativeZero.c, Misc/flops.c | `-x` and `-0.0` give +0.0 |
| `_Complex` | 2 | Misc/mandel.c, mandel-2.c | `sizeof(double _Complex)` is 8; wrong values, mandel.c crashes |
| `va_arg` with a struct type | 2 | 2003-05-07-VarArgs.c, 2003-08-11-VaListArg.c | wrong members |
| computed goto (`&&label`, `goto *p`) | 1 | Misc/evalloop.c | jumps to the wrong label |
| `__thread` | 1 | Threads/tls.c | treated as an ordinary global |
| tentative array definition completed later (`int A[]; int A[32];`) | 1 | 2002-10-09-ArrayResolution.c | writes land on a neighbouring variable |
| `__sync_*` atomic builtins | 1 | AtomicOps.c | left as undefined functions (link error) |

Not hit by these files but found while probing (`tests/hip/findings/`): `long double` arithmetic
gives 0; `sizeof` of a VLA and indexing a VLA parameter (`double a[n][m]`) are wrong; `main`
without `return` exits with a garbage code.

### Programs that fail sometimes

| class | file | attempts | detail |
|---|---|---|---|
| flaky | SingleSource/Benchmarks/Misc/matmul_f64_4x4.c | wrong-output wrong-output match | wrong-output: line 3: gcc `   73.20   99.92   92.08  136.12` gpucc `   73.20    0.00    0.00    0.00` ; wrong-output: line 1: gcc `   77.52   78.96   93.52  112 |
| flaky | SingleSource/Benchmarks/Misc/salsa20.c | wrong-output match | wrong-output: line 1: gcc `got:       f655703d` gpucc `got:       330614f8` |
| flaky | SingleSource/Benchmarks/Stanford/Towers.c | wrong-output match | wrong-output: line 1: gcc `16383` gpucc ` Error in Towers: disc size error` |

A second pass (`scripts/suites/nondet_scan.py 6`) compiled each of the 228 files six times:

228 files, 6 compiles each: 23 files gave more than one distinct object, 5 gave more than one outcome.

| file | lines | distinct objects | outcomes over 6 compiles |
|---|---:|---:|---|
| SingleSource/Benchmarks/Misc/matmul_f64_4x4.c | 72 | 2 | match 5, wrong-output 1 |
| SingleSource/Benchmarks/Misc/salsa20.c | 75 | 3 | match 2, wrong-output 4 |
| SingleSource/Benchmarks/Stanford/Towers.c | 218 | 2 | match 5, wrong-output 1 |
| SingleSource/UnitTests/2006-12-11-LoadConstants.c | 320 | 5 | match 5, timeout 1 |
| SingleSource/Benchmarks/Linpack/linpack-pc.c | 1226 | 4 | match 3, run-crash 3 |
| SingleSource/UnitTests/Vector/build.c | 17 | 5 | wrong-output 6 |
| SingleSource/UnitTests/2002-05-03-NotTest.c | 23 | 2 | match 6 |
| SingleSource/UnitTests/Vector/sumarray-dbl.c | 23 | 2 | wrong-output 6 |
| SingleSource/UnitTests/Vector/sumarray.c | 23 | 4 | wrong-output 6 |
| SingleSource/UnitTests/2002-05-19-DivTest.c | 32 | 3 | match 6 |
| SingleSource/UnitTests/Vector/multiplies.c | 35 | 5 | run-crash 6 |
| SingleSource/UnitTests/Vector/simple.c | 45 | 4 | wrong-output 6 |
| SingleSource/UnitTests/2003-05-31-CastToBool.c | 49 | 5 | match 6 |
| SingleSource/UnitTests/2003-07-06-IntOverflow.c | 53 | 3 | match 6 |
| SingleSource/UnitTests/2003-07-09-SignedArgs.c | 63 | 2 | match 6 |
| SingleSource/UnitTests/2003-08-11-VaListArg.c | 96 | 4 | wrong-output 6 |
| SingleSource/UnitTests/Vector/build2.c | 100 | 4 | wrong-output 6 |
| SingleSource/UnitTests/2005-05-11-Popcount-ffs-fls.c | 121 | 3 | match 6 |
| SingleSource/Benchmarks/Shootout/lists.c | 231 | 3 | match 6 |
| SingleSource/Benchmarks/McGill/exptree.c | 389 | 6 | match 6 |
| SingleSource/Benchmarks/McGill/chomp.c | 429 | 4 | match 6 |
| SingleSource/Benchmarks/Misc/flops.c | 1180 | 6 | wrong-output 6 |
| SingleSource/UnitTests/Vector/constpool.c | 5019 | 5 | wrong-output 6 |

Rates from 30 compiles each, one file per gpucc process: matmul_f64_4x4.c wrong 10/30 (3 distinct
objects), salsa20.c wrong 17/30 (3 distinct objects), Towers.c wrong 13/30 (6 distinct objects),
Shootout/hello.c 0/30 (1 object). matmul_f64_4x4.c (72 lines) and salsa20.c (75 lines) are the
smallest single-file reproducers of the nondeterminism bug found here.

### Extra: SingleSource/Regression/C (GCC C torture "execute" tests)

`scripts/suites/llvm_ts.py --torture`. Not part of the assignment; run because the files are
self-checking and plentiful. 1589 files with a reference (136 multi-file builtin tests left out).

| result | files |
|---|---:|
| match (first attempt) | 1167 |
| flaky | 3 |
| stdout identical, exit code differs | 13 |
| wrong output | 6 |
| program dies on a signal (mostly the test's own `abort()`) | 102 |
| program runs over 120 s | 1 |
| link error (no gpucc diagnostic) | 297 |
| gpucc crashes or times out | 0 |

Link errors: 216 of the 297 are `undefined reference to '__builtin_abort'` and nothing else;
61 more are other `__builtin_*` names (printf, malloc, strcmp, strcpy, longjmp, isunordered,
copysign, inf, signbit, fabs, isless, classify_type, ...), 7 are `alloca`, 13 are nested functions
and similar. With `--gpucc-flag -D__builtin_abort=abort` the files that mention `__builtin_abort`
(239) give: 191 match, 4 wrong exit code, 21 die on a signal, 23 still fail to link on another
builtin. So about 190 of the 297 are lost to that one missing builtin.

Run-time failures by the first feature their source uses (a text search, not a verified cause):
none of the listed features 27, va_arg 16, floating point 14, vector extension 13, bit-field 12,
computed goto 11, attribute or pragma 9, `_Complex` 8, long double 5, wide characters 5, other
builtins 2. Flaky: 20051113-1.c (run-crash match), pr35390.c (crash match), pr45695.c (timeout match).

## 4. What the suites say about the nondeterminism bug

- It is not limited to multi-file invocations: 23 of 228 single-file programs compiled to more than
  one distinct object in six tries, and 4 of those gave wrong programs in some tries
  (matmul_f64_4x4.c, salsa20.c, Towers.c, linpack-pc.c). Most files (205) were byte-stable.
- Object bytes differing does not imply wrong code: 13 of the 23 matched in all six tries.
- Rodinia `heartwall/AVI/avilib.c`: 30 compiles, 30 distinct objects, 1 wrong.

## 5. gpucc crashes and hangs seen

None of these is tied to one input file; all went away on retry.

- Bursts of `SIGSEGV` in gpucc (kernel log: `segfault at 0 ... in libhsa-runtime64.so.1`) and of
  `terminate called after throwing an instance of 'rocr::AMD::hsa_exception'` (thrown from
  `rocr::core::Runtime::AsyncEventsLoop`). Seen on arbitrary files including
  `SingleSource/Benchmarks/Shootout/hello.c`; several in a few seconds, then none for minutes.
  Other gpucc builds from other work trees were using the GPU in between (serialized by the lock),
  so a fault left behind by another process is a possible cause. Not reproduced in isolation:
  40 serial and 48 six-at-a-time compiles of hello.c all succeeded.
- `tests/hip/findings/vector_size.c` (GNU vector types) made gpucc abort with the hsa_exception in
  3 of 12 compiles and segfault once.
- Two compiles ran over 120 s, not counting the wait for the GPU lock:
  `SingleSource/UnitTests/2006-12-11-LoadConstants.c` (1 of 6 compiles in the scan) and
  `gcc-c-torture/execute/pr45695.c` (first attempt; the retry took under a second).
  Command form: `gpucc -c -I <dir of the file> <file> -o <obj>`.

## 6. Not measured

- LLVM `MultiSource/Benchmarks` (1350 C files): not attempted.
- Rodinia C++ programs; Rodinia with OpenMP enabled.
- LLVM files needing other architectures, AVX-512, or clang-only extensions.
- Compile time: nothing here measures how fast gpucc compiles.
- Per-file causes for the 122 torture run-time failures (only the text-search hint above).

## 7. After the `correctness` branch

The failure groups of section 3 were worked through on the branch `correctness`: each one is now
either compiled correctly or refused with `gpucc: error: <file>: unsupported: ...` and a non-zero
exit status. The reduced cases moved from `tests/hip/findings/` to `tests/hip/correct/` (output must
equal gcc's) and `tests/hip/correct/errors/` (the message must appear); `tests/hip/regress.sh` runs
both.

| group | now |
|---|---|
| static initializers that are floating constant expressions | fixed |
| negative zero | fixed (unary minus flips the sign bit) |
| `main` without `return` | fixed |
| backslash CR LF continuation | fixed |
| tentative array definition completed later | fixed |
| `va_arg` of a struct type | fixed |
| bit-field layout under `#pragma pack` / `packed`; attributes after a libc header | fixed (glibc defined `__attribute__` away); a packed field wider than its unit can reach is an error |
| VLA `sizeof`; `T a[n]` | fixed; other variably modified types (`a[n][m]`, pointers to VLA) are an error |
| GNU vector types, SSE intrinsics, `_Complex`, `__thread`, computed goto, `__sync_*`, `ms_struct`, unknown `__builtin_*` | error |
| `long double` | the 80-bit format (docs/longdouble.md); `_Float128`: computed in double precision inside a file, passing one to another file is an error |

LLVM SingleSource Benchmarks + UnitTests, 228 files, same script (2026-12-30, other jobs on the GPU):

| result | before (section 3) | after |
|---|---:|---:|
| match on the first attempt | 193 | 198 |
| match on a later attempt | 3 | 1 |
| wrong output | 21 | 2 |
| program dies on a signal | 6 | 0 |
| refused or not linked | 5 (link errors, no diagnostic) | 27 (all with an `unsupported:` message) |

Still wrong without a message: `Benchmarks/Misc/flops.c` (one printed value differs in the sign of
a rounded zero) and `UnitTests/2006-01-23-UnionInit.c` (a string member of a union initializer is
empty). `Stanford/Treesort.c` timed out once and matched on the retry. PolyBench: 30 of 30 match, as
before.

## 8. SPEC-like programs: xz, x264, Olden, a lattice-Boltzmann kernel

`scripts/suites/speclike.py` (2026-12-30, compiler = `hip-port` at 77edb3f plus the fix of 8.4).
The question was whether our benchmark set covers what SPEC CPU 2017's C programs cover. It did
not in three places, and SPEC cannot be bought for this, so the open-source programs SPEC itself
was built from were added, with inputs the script generates:

| SPEC CPU 2017 | what it stresses | here | how the workload differs from SPEC's |
|---|---|---|---|
| 557.xz_r | a second compressor: match finder over a large window, range coder | xz 5.8.5 (liblzma + the tool), release tarball | SPEC: an older xz linked into a harness that works in memory on several large inputs. Here: the command-line tool, `-6` on 8 MB of generated mixed data (text-like, binary records, noise, edited repeats: 3.17:1), then `-d`; 1.7 s |
| 525.x264_r | media code, short integer loops gcc vectorises | x264 `stable` (commit b35605a), `--disable-asm` | SPEC: an older x264, two-pass and CRF encodes of a 1280x720 film clip (it decodes the input first). Here: one CRF 23 encode, preset medium, of 90 generated 640x360 frames (moving gradient, two moving textured blocks, noise); 1.9 s |
| 505.mcf_r | pointer chasing over data larger than the cache | the ten Olden programs from the LLVM test-suite | mcf is one network-simplex solver over a few hundred MB of arcs and nodes. Olden is ten small programs over trees, lists and graphs; sizes chosen so that eight of them use 67 to 837 MB (L3 is 32 MB) |
| 519.lbm_r | memory-bound floating-point stencil | `scripts/suites/speclike_lbm.c`, written for this repository | SPEC: D3Q19 on a grid of about 100x100x130 cells for thousands of steps. Ours: the same lattice and collision model, own code and geometry, 160x96x90 cells (2 x 200 MB), 12 steps. It is ours, not SPEC's |

Not covered still: 500.perlbench and 538.imagick (8.6), 502.gcc, 544.nab; C++ and Fortran are out
of scope for a C compiler. The SPEC column is from SPEC's public descriptions as remembered, not
checked against the suite (we do not have it).

Method: each program is built twice from the same configuration, by `gcc -O3` and by gpucc (gpucc
compiles, gcc links). Both builds run the same input and the outputs must be identical: the
compressed bytes and the round trip for xz, the H.264 bitstream for x264, standard output for the
rest. Executed instructions, cycles and cache misses are user-mode counts from `perf_event_open`
(`scripts/suites/cnt.c`); time is the minimum of 5 runs pinned to one core, gcc and gpucc
alternating, under the timing lock. Other agents were using the machine: 16 of the 65 rounds were
dropped because gcc's own time was more than 5% above its best. Instruction counts repeat to the
three digits shown between runs; treat cycles and times as good to a few per cent.

Configuration choices, the same for both compilers: xz without assembler, without CLMUL CRC and
intrinsics headers, with the C range decoder (`-DLZMA_RANGE_DECODER_CONFIG=0`: the x86-64 default is
inline assembly), single thread. x264 with `--disable-asm`, no threads, GNU vector types off
(`HAVE_VECTOREXT 0`), and plain `-O3` in place of x264's own `-O3 -ffast-math -fno-tree-vectorize`.
gpucc additionally gets `-D__GNUC__=7 -D__GNUC_MINOR__=5 -D__USER_LABEL_PREFIX__=
"-D_Float128=long double" "-D__builtin_isfinite(x)=((x)-(x)==0)"`, so that glibc and the programs
take their GCC paths (`__builtin_clz`, `__builtin_bswap32`, `__builtin_expect`, ...).

### 8.1 Result

All 13 programs build with gpucc and give the same output as the gcc build. One file of 208 is
left to gcc (x264 `common/tables.c`, constant tables only, no code: bug 1 of 8.4).

| program | stands in for | workload | result | instructions gcc -O3 | gpucc | ratio | cycles gcc -O3 | gpucc | ratio | time gcc -O3 s | gpucc s | ratio | files by gcc |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| xz | 557.xz_r | xz -6 then xz -d on 8 MB generated mixed data | pass | 10.45 G | 22.82 G | 2.18 | 7.63 G | 11.63 G | 1.52 | 1.671 | 2.570 | 1.54 | none |
| x264 | 525.x264_r | encode 90 generated 640x360 frames, --preset medium --crf 23 --threads 1 | pass | 28.98 G | 176.50 G | 6.09 | 8.71 G | 50.92 G | 5.85 | 1.880 | 11.069 | 5.89 | common/tables.c (data only) |
| olden-bh | 505.mcf_r (kind) | bh 40000 30 | pass | 7.86 G | 26.95 G | 3.43 | 4.51 G | 14.61 G | 3.24 | 0.987 | 3.150 | 3.19 | none |
| olden-bisort | 505.mcf_r (kind) | bisort 3000000 | pass | 5.74 G | 11.65 G | 2.03 | 5.63 G | 8.48 G | 1.51 | 1.241 | 1.849 | 1.49 | none |
| olden-em3d | 505.mcf_r (kind) | em3d 2048 1000 125 | pass | 14.29 G | 30.14 G | 2.11 | 3.38 G | 6.08 G | 1.80 | 0.779 | 1.385 | 1.78 | none |
| olden-health | 505.mcf_r (kind) | health 10 40 1 | pass | 4.85 G | 8.70 G | 1.79 | 5.91 G | 7.65 G | 1.29 | 1.523 | 1.884 | 1.24 | none |
| olden-mst | 505.mcf_r (kind) | mst 4000 | pass | 2.18 G | 4.39 G | 2.01 | 2.90 G | 4.57 G | 1.57 | 0.809 | 1.152 | 1.42 | none |
| olden-perimeter | 505.mcf_r (kind) | perimeter 11 | pass | 2.77 G | 5.02 G | 1.81 | 1.44 G | 2.04 G | 1.41 | 0.474 | 0.604 | 1.27 | none |
| olden-power | 505.mcf_r (kind) | power  | pass | 1.71 G | 10.05 G | 5.89 | 1.65 G | 3.99 G | 2.41 | 0.347 | 0.851 | 2.46 | none |
| olden-treeadd | 505.mcf_r (kind) | treeadd 24 | pass | 30.66 G | 64.41 G | 2.10 | 9.22 G | 25.17 G | 2.73 | 2.237 | 5.685 | 2.54 | none |
| olden-tsp | 505.mcf_r (kind) | tsp 2048000 | pass | 3.58 G | 11.01 G | 3.07 | 3.00 G | 6.12 G | 2.04 | 0.667 | 1.341 | 2.01 | none |
| olden-voronoi | 505.mcf_r (kind) | voronoi 1000000 20 32 7 | pass | 8.28 G | 14.72 G | 1.78 | 3.67 G | 5.39 G | 1.47 | 1.095 | 1.458 | 1.33 | none |
| lbm | 519.lbm_r (kind; our own kernel) | D3Q19, 160x96x90 cells, 12 steps | pass | 18.63 G | 65.73 G | 3.53 | 6.20 G | 17.58 G | 2.83 | 1.356 | 3.662 | 2.70 | none |

"ratio" is gpucc over gcc -O3. Olden as a group (geometric mean of the ten): 2.40x the
instructions, 1.78x the time; the eight with a heap larger than L3: 1.59x the time.

Reading:

- **xz: 1.54x.** 2.18x the instructions but only 1.52x the cycles: the match finder
  (`bt_find_func`, `lzma_mf_bt4_find`, `bt_skip_func`: 62% of the time) waits for memory and
  mispredicted branches, which both compilers pay equally (79 M branch misses each).
- **x264: 5.9x, the largest gap of any program we have.** Two separate causes. gcc built with
  `-fno-tree-vectorize` (x264's own default) executes 62.4 G instructions in 14.4 G cycles, so
  gcc's vectoriser is worth 1.70x in cycles here. Against
  that unvectorised gcc build gpucc is still 2.83x in instructions and 3.53x in cycles, more than
  on any other program, and it executes 15.8 G branches where gcc executes 2.7 G (1.4 G when
  vectorised): the pixel loops have constant trip counts of 4, 8 or 16 and gcc unrolls them
  completely, gpucc runs them as loops (`x264_pixel_sad_16x16`: gcc 123 instructions with one
  jump, gpucc 58 with four jumps and a call). In addition 10.7% of the gpucc run is spent inside libc's
  `abs()`, which gpucc calls as a function (gcc expands it inline).
- **Pointer chasing: the gap shrinks as the data outgrows the cache.** L1D misses are the same for
  both compilers to within 1-7% (they are a property of the data structure), so the more a
  program waits for memory, the less the extra instructions cost: health 1.24x in time at 1.79x
  the instructions, perimeter 1.27x, voronoi 1.33x, mst 1.42x, bisort 1.49x. The exceptions
  are the ones whose work is arithmetic, not chasing: bh (3.19x) and power (2.46x at 5.89x the
  instructions) are floating-point code, tsp (2.01x) too, and treeadd (2.54x) spends 92% in one small recursive function
  (`TreeAdd`; 6.1 M branch misses against gcc's 0.7 M).
  In bh, power and tsp 6 to 18% of the gpucc time is in libm's `sqrt()`: gpucc calls it, gcc emits
  `sqrtsd` inline.
- **lbm: 2.70x**, with the same cache misses. One loop nest (`step`, 87%); 3.5x the instructions.

| program | L1D misses gcc -O3 | gpucc | ratio | branch misses gcc -O3 | gpucc |
|---|---:|---:|---:|---:|---:|
| xz | 92.4 M | 95.6 M | 1.03 | 79.0 M | 79.3 M |
| x264 | 92.0 M | 108.6 M | 1.18 | 14.3 M | 71.0 M |
| olden-bh | 48.2 M | 54.1 M | 1.12 | 16.6 M | 21.5 M |
| olden-bisort | 59.2 M | 62.2 M | 1.05 | 13.3 M | 13.3 M |
| olden-em3d | 25.1 M | 26.4 M | 1.05 | 6.8 M | 5.6 M |
| olden-health | 181.2 M | 182.6 M | 1.01 | 31.5 M | 31.5 M |
| olden-mst | 84.5 M | 87.7 M | 1.04 | 0.3 M | 0.3 M |
| olden-perimeter | 22.9 M | 24.6 M | 1.07 | 3.9 M | 4.6 M |
| olden-power | 1.1 M | 1.2 M | 1.15 | 0.0 M | 0.2 M |
| olden-treeadd | 855.6 M | 868.3 M | 1.01 | 0.7 M | 6.1 M |
| olden-tsp | 42.9 M | 45.0 M | 1.05 | 3.4 M | 17.8 M |
| olden-voronoi | 81.6 M | 86.2 M | 1.06 | 20.9 M | 22.0 M |
| lbm | 355.3 M | 336.3 M | 0.95 | 0.3 M | 0.4 M |

### 8.2 Where the time goes in the gpucc builds

Sampling profile (`tests/hip/sampling_prof.c`), share of samples; `[libc/libm]` is everything
outside the program's own code:

- xz: bt_find_func 32.0%, lzma_mf_bt4_find 16.2%, bt_skip_func 13.8%, helper2 11.1%, rc_encode 4.3%, get_literal_price 4.0%
- x264: x264_pixel_sad_x4_16x16 11.6%, x264_pixel_satd_8x4 11.3%, [libc/libm] 10.7%, x264_pixel_sad_16x16 8.2%, get_ref 8.0%, x264_pixel_sad_x4_8x8 7.4%
- olden-bh: gravsub 42.4%, walksub 26.9%, subdivp 18.3%, [libc/libm] 7.3%, grav 1.0%, loadtree 0.7%
- olden-bisort: Bimerge 49.7%, mult 28.0%, Bisort 7.6%, InOrder 7.6%, random 2.6%, [libc/libm] 1.8%
- olden-em3d: make_neighbors 90.2%, [libc/libm] 5.3%, fill_from_fields 1.8%, check_percent 1.3%, gen_number 1.1%, compute_nodes 0.3%
- olden-health: check_patients_waiting 37.5%, [libc/libm] 17.2%, check_patients_inside 14.2%, sim 9.5%, generate_patient 5.5%, check_patients_assess 4.6%
- olden-mst: HashLookup 68.8%, HashInsert 15.1%, AddEdges 10.7%, hashfunc 2.3%, [libc/libm] 1.7%, MakeHash 0.9%
- olden-perimeter: gtequal_adj_neighbor 37.3%, [libc/libm] 28.6%, CountTree 13.9%, perimeter 9.9%, MakeTree 6.0%, CheckIntersect 4.2%
- olden-power: optimize_node 24.3%, find_gradient_f 21.1%, [libc/libm] 20.4%, make_orthogonal 13.8%, find_dd_grad_f 8.5%, find_gradient_h 4.8%
- olden-treeadd: TreeAdd 92.0%, [libc/libm] 6.2%, TreeAlloc 1.8%
- olden-tsp: conquer 51.0%, merge 23.9%, [libc/libm] 18.5%, median 3.9%, build_tree 2.0%, makelist 0.8%
- olden-voronoi: [libc/libm] 37.9%, incircle 15.2%, splice 10.0%, ccw 9.0%, do_merge 8.9%, valid 5.9%
- lbm: step 86.8%, report 8.4%, [libc/libm] 2.6%, init 2.2%

What `[libc/libm]` is, resolved separately: x264 `abs` (10.7%); power, tsp, bh `sqrt` (18%, 13%,
6%) and `fabs`; voronoi, perimeter, health, treeadd `malloc` (library code, not gpucc's).

For the optimisation work, in order of what these programs would gain:

1. Expand `abs`, `labs`, `fabs`, `sqrt` inline (x264 about 10%, power and tsp 13-18%).
2. Unroll loops with a small constant trip count completely (x264: 6x gcc's branch count).
3. Vectorise byte and 16-bit reductions of the SAD kind, `sum += abs(a[i] - b[i])` (x264: gcc gains
   1.70x from its vectoriser; `pixel_sad_*`, `pixel_satd_*`, `get_ref`, `mc_chroma` lead the profile).
4. Floating-point expression code: bh, power, lbm are at 3.4-5.9x the instructions of gcc.

### 8.3 Compile time

| program | C files | by gpucc | gcc -O3 build, wall s (`make -j16`) | gpucc, one process per file, s | gpucc, batched, s (processes) |
|---|---:|---:|---:|---:|---:|
| xz | 95 | 95 | 1.42 | 22.42 | 0.68 (2) |
| x264 | 76 | 75 | 5.53 | 23.34 | 2.25 (6) |
| olden-bh | 4 | 4 | 0.30 | 0.89 | - |
| olden-bisort | 2 | 2 | 0.12 | 0.42 | - |
| olden-em3d | 5 | 5 | 0.24 | 1.06 | - |
| olden-health | 4 | 4 | 0.13 | 0.86 | - |
| olden-mst | 4 | 4 | 0.11 | 0.85 | - |
| olden-perimeter | 3 | 3 | 0.16 | 0.62 | - |
| olden-power | 3 | 3 | 0.14 | 0.64 | - |
| olden-treeadd | 3 | 3 | 0.13 | 0.59 | - |
| olden-tsp | 4 | 4 | 0.16 | 1.11 | - |
| olden-voronoi | 4 | 4 | 0.23 | 0.94 | - |
| lbm | 1 | 1 | 0.11 | 0.23 | - |

gcc: wall time of the whole build (for xz and x264 `make -j16`, links included; one gcc command for
the others). gpucc, one process per file: the sum of the gpucc process times as the build system
ran them, 0.24 to 0.31 s each, nearly all of it start-up and device initialisation (they run one
at a time: one GPU). gpucc, batched: the same files again in as few gpucc processes as their flags
allow, objects discarded: 95 xz files in 0.68 s (two flag sets), 75 x264 files in 2.25 s (six flag
sets: 8-bit and 10-bit variants of the same sources). So gpucc is 2.1x and 2.5x faster than a
16-way parallel gcc when it gets the files at once, and 4 to 16 times slower when a makefile
starts it once per file; `gpucc-client` with the daemon (docs/daemon.md) is the answer to that and
was not measured here. Other jobs were using the GPU during these runs.

### 8.4 gpucc defects found

Fixed on this branch (three lines in `gpu_func_codegen.cuh`):

- **Wrong code, silent.** `if (a) x; else if (1) return n;` followed by more statements: the
  statements after the chain were dropped, because the constant-true `return` link marked the
  whole chain as ending the block. x264's `TRELLIS_COEF` macros expand to exactly this, so the
  encoder ran and wrote a different bitstream. Found by linking gcc and gpucc objects in halves,
  then gcc and gpucc versions of single functions. Now `tests/hip/correct/else_if_const_chain.c`
  (gate: 55 checks).

Open, one reduced file each in `tests/hip/findings/`:

| # | kind | defect | file | workaround in the script |
|---|---|---|---|---|
| 1 | wrong data, silent | an integer array of 5 or more elements initialised with `(int)(floating constant expression)`: the floating operands are truncated first, `(int)(5.737*256+.5)` becomes 1280 instead of 1469 (x264's `FIX8` tables: different bitstream) | `int_array_float_const_init.c` | `common/tables.c` compiled by gcc |
| 2 | wrong object, silent until the link | `_Float128` is not known; `typedef _Float128 _Float128_t;` (glibc `<math.h>` under `__GNUC__ >= 7`) defines a global variable of that name in every object: "multiple definition" | `float128_typedef.c` | `-D_Float128=long double` |
| 3 | build failure (assembler error) | an inline-asm template longer than about 4 KB is cut off mid-instruction (xz's x86-64 range decoder) | `asm_long_template.c` | C range decoder for both compilers |
| 4 | missing | `__USER_LABEL_PREFIX__` is not predefined; glibc's `__asm__` renames then ask for `__USER_LABEL_PREFIX____isoc23_strtoull` | `user_label_prefix.c` | `-D__USER_LABEL_PREFIX__=` |
| 5 | FIXED (was: missing, clear error) | `__builtin_assume_aligned` | now `tests/hip/correct/builtin_assume_aligned.c` | none needed any more |
| 6 | FIXED (was: missing, clear error) | `__builtin_isfinite`, `__builtin_isnan`, `__builtin_isinf_sign`: glibc's `isfinite()` etc. under `__GNUC__` | now `tests/hip/correct/builtin_isfinite.c` | none needed any more |
| 7 | missing, silent | `-fcommon` is accepted and ignored (Olden bh keeps its globals in a header without `extern`) | `fcommon_ignored.c` | bh linked with `--allow-multiple-definition` |
| 8 | object quality | every declared function gets an undefined symbol, called or not (98 for `<stdio.h>`): linker warnings about `tempnam`, `gets`, ... on every gpucc object, and static-library members pulled in for nothing | `unused_extern_decl.c` | none needed |

Also seen: with `-D__GNUC__=4` (the zstd recipe) every file that includes a glibc header is now
refused with "unsupported: _Complex types" (`<bits/floatn.h>` declares `__cfloat128` for GCC before
7), which is why these builds say 7.5. gpucc not defining `__GNUC__` by itself costs it the
`__builtin_clz` / `__builtin_bswap` paths in xz and x264 unless the build passes the defines.

### 8.5 Reproducing

    scripts/suites/speclike.py                       # everything; about 15 minutes on an idle machine
    scripts/suites/speclike.py --no-time --only xz   # build, verify, one counted run

The script downloads xz (release tarball, SHA-256 checked) and x264 (GitLab archive of one commit,
commit id checked) into `benchmarks/speclike/`; Olden comes with `benchmarks/llvm-test-suite`.
Nothing from those projects is in this repository (x264 is GPL, xz 0BSD, Olden under the LLVM
test-suite's terms).

### 8.6 Not done: Perl and ImageMagick

Left out on purpose (size). Estimates, not measurements:

- **500.perlbench -> Perl 5.** About 70 core C files and 250,000 lines; `Configure` probes the
  compiler a few hundred times (run it with gcc and override `CC` for `make`, as here), and the
  build runs `miniperl` to generate parts of itself, so one miscompiled function stops the build
  early and the object-mixing bisection used for x264 has to work on a half-built tree. It needs
  the same `__GNUC__` defines, a static build (`-Uusedl`, no XS modules) and a workload of our own
  (regex, hash, sort and string scripts; SPEC's are SpamAssassin and mail tools). Expect a handful
  to a dozen new gpucc defects, most in rarely used C (bit-fields in unions, `sigsetjmp`, large
  switch statements, long macros). One to two agent-days.
- **538.imagick -> ImageMagick.** About 400,000 lines; configure with every delegate library, OpenMP
  and OpenCL off and HDRI off. The hot code is per-pixel floating-point filtering (resize, blur,
  shear), so the expected gap is the lbm/bh one (3x or more) until floating-point code improves.
  Likely obstacles: `long double` passed to libm in a few places (gpucc refuses that), `_Complex`
  in the Fourier code (can be configured out), the 640 KB cap on initialised data per file for the
  colour tables. About one agent-day.

## 9. Recount after the `bugs` branch (2026-12-31)

Compiler: branch `bugs` at a18ec73 (`hip-port` at 36a772a plus the fixes listed in 9.1), default
settings. Same scripts as before. The machine was shared with five other jobs and one GPU: every
gpucc process waits for the GPU lock, and a wait of over two minutes shows up as "timeout". Each
timeout was rerun and is counted by its rerun; the times are minima but still carry a few per cent
of noise. Executed-instruction counts do not depend on load.

| suite | programs | match first time before | now | does not match now |
|---|---:|---:|---:|---|
| PolyBench/C 4.2.1 (SMALL, array dump) | 30 | 30 | 30 | - |
| Rodinia 3.1 openmp, C programs | 12 | 10 | 11 | myocyte (not a compiler defect: 9.3) |
| LLVM SingleSource Benchmarks + UnitTests | 228 | 198 (section 7) | 201 of 227 | 26 refused with a message, none wrong; flops.c dropped from the set (9.3) |
| LLVM SingleSource/Regression/C (GCC torture) | 1589 | 1167 | 1429 | 97 refused or not linked, 63 wrong at run time (9.4) |
| SPEC-like (xz, x264, ten Olden, lbm) | 13 | 13, one file by gcc | 13, every file by gpucc | - |

Speed against `gcc -O3`: PolyBench geometric mean 2.19x (was 2.86x; 1.28x of `gcc -O1`, was
1.60x); Rodinia geometric mean of the nine programs that run for more than a few milliseconds
2.28x (was 2.76x); x264 3.30x in time and 4.71x in instructions (was 5.89x / 6.09x); Olden 1.68x
in time (was 1.78x); xz 1.53x (1.54x); lbm 2.38x (2.70x). These gains come from the optimizer
work merged since the first run (loop hoisting, register allocation, tidy passes, inlined abs),
not from this branch, which changed correctness only.

### 9.1 What was fixed on the branch

Each has a test in `tests/hip/correct/` (output compared with gcc), `tests/hip/correct/errors/`
or `tests/hip/obj/` (`tests/hip/objchecks.sh`), all run by `tests/hip/regress.sh` (118 checks).

| defect | kind | test |
|---|---|---|
| integer array of 5+ elements initialised with `(int)(floating constant expression)` truncated the operands first (x264 FIX8 tables) | wrong data, silent | `int_array_float_const_init.c` |
| inner braces left out of an initialiser (`int m[2][3] = {1,2,3,4,5,6}`, `struct {char c; int v[2];} s = {'x',8,9}`): static objects kept only the first value, local ones crashed | wrong data, silent | `brace_elision.c` |
| enumerators declared inside a function were entered at file scope; the last definition of a name won in every function | wrong code, silent | `local_enum.c` |
| `field: value` (old GNU designator) not understood; in a local initialiser the rest of the function vanished | wrong code, silent | `old_designator_flex_string.c` |
| flexible array member initialised from a string got no bytes | wrong data, silent | same |
| unnamed bit-field consumed an initialiser | wrong data, silent | `brace_elision.c` |
| backslash-newline inside a string literal of a macro body kept the newline | wrong data, silent | `string_continuation.c` |
| `typedef _Float128 T;` defined a global variable `T` in every object | wrong object | `float128_typedef.c`, objchecks |
| inline-asm template over 4 KB cut mid-instruction | assembler error | `asm_long_template.c`, `errors/asm_too_long.c` (over 16 KB: refused) |
| `__USER_LABEL_PREFIX__`, `__REGISTER_PREFIX__` not predefined | link error | `user_label_prefix.c` |
| every declared function got an undefined symbol (98 for `<stdio.h>`) | object quality | objchecks |
| `-fcommon` ignored | link error | objchecks (`obj/fcommon_*.c`) |
| computed goto refused | missing feature | `computed_goto.c`, `docs/computed-goto.md` |
| `__builtin_abort`, `__builtin_printf`, `__builtin_mem*`/`str*`, ... refused | missing feature | `builtin_library_calls.c` |
| `alloca()` by its plain name left an undefined reference | link error | `alloca_plain.c` |

Still open, reduced: `tests/hip/findings/` (`__LINE__` after a continued string in a macro
argument; `"\\<newline>"`; the two builtins the `builtins` branch is adding).

### 9.2 PolyBench, Rodinia, SPEC-like in numbers

PolyBench: 30 of 30 match on the first attempt, also at the timed size. Worst ratios to `gcc -O3`:
heat-3d 4.61, gemm 4.06, 2mm 4.01, lu 3.91, doitgen 3.62 (matrix loops gcc vectorises; the
vectoriser of this compiler is off by default). Four kernels are at or below 1.1: gesummv 0.91,
ludcmp 0.94, bicg 1.06, symm 1.14.

Rodinia (time, gpucc / gcc -O3; in brackets the first run): b+tree 1.50 (2.35), backprop 1.06
(did not link: CR LF continuations), heartwall 4.33 (4.22), hotspot3D 1.52 (1.80), kmeans 1.97
(2.25), lavaMD 2.02 (2.20), leukocyte 1.66 (1.63), lud 4.61 (8.47; its hot loop 9.8x, was 22x),
nn 1.04, particlefilter 1.81 (2.30), srad_v1 3.07 (3.35). Exit codes now agree with gcc everywhere
(`main` without `return`).

SPEC-like, gpucc / gcc -O3 (instructions, cycles, time):

| program | instructions | cycles | time | first run (instr., time) |
|---|---:|---:|---:|---|
| xz | 2.08 | 1.56 | 1.53 | 2.18, 1.54 |
| x264 | 4.71 | 3.33 | 3.30 | 6.09, 5.89 |
| olden-bh | 2.96 | 3.24 | 3.20 | 3.43, 3.19 |
| olden-bisort | 1.82 | 1.43 | 1.42 | 2.03, 1.49 |
| olden-em3d | 1.74 | 1.75 | 1.75 | 2.11, 1.78 |
| olden-health | 1.61 | 1.27 | 1.23 | 1.79, 1.24 |
| olden-mst | 1.70 | 1.32 | 1.26 | 2.01, 1.42 |
| olden-perimeter | 1.69 | 1.36 | 1.24 | 1.81, 1.27 |
| olden-power | 5.23 | 2.35 | 2.39 | 5.89, 2.46 |
| olden-treeadd | 1.99 | 2.17 | 2.04 | 2.10, 2.54 |
| olden-tsp | 2.84 | 1.91 | 1.91 | 3.07, 2.01 |
| olden-voronoi | 1.61 | 1.38 | 1.25 | 1.78, 1.33 |
| lbm | 3.26 | 2.51 | 2.38 | 3.53, 2.70 |

Olden as a group: 2.15x the instructions (was 2.40x), 1.68x the time. All 208 files are compiled
by gpucc now: x264's `common/tables.c` no longer goes to gcc, and Olden bh links with `-fcommon`
instead of `--allow-multiple-definition`. The script still passes `-D__GNUC__=7` and a macro for
`__builtin_isfinite` (9.5).

### 9.3 Two results that are not compiler defects

- **`Benchmarks/Misc/flops.c`** was listed as "wrong, silent" in section 7. Its output is the same
  as that of `gcc -O0` and of `gcc -O3`; only the `gcc -O1` reference differs, in the sign of a
  zero that the program computes from its own run times ("-0.0000" in the time columns). In this
  run the script itself dropped the file because two reference runs disagreed.
- **Rodinia myocyte** now dies on a signal where it ran before. Built without OpenMP the program
  reads `th_id`, which only `omp_get_thread_num()` would set, to decide whether to assign four
  offsets, then indexes arrays with them (`master.c`). What happens depends on what the stack
  holds; `gcc -O1` and `gcc -O3` already print different results. It crashes the same way with
  the optimizer off and with the compiler of the base commit.

### 9.4 What still fails, largest group first

LLVM SingleSource, 26 files, all refused with a message: GNU vector types 9, `ms_struct` 5, SSE
intrinsics 4, `_Complex` 3, `__thread` 2, `long double` to the C library 1, `__sync_*`/`__atomic_*`
1, a variable-length array form 1.

GCC torture, 97 files refused or not linked:

| files | reason |
|---:|---|
| 24 | a `__builtin_*` gpucc does not implement: floating-point comparison builtins (`isunordered`, `isless`, ...), `__builtin_mul_overflow` and friends, `setjmp`/`longjmp`, bit operations (`clrsb`, `parity`, `ffs`), `classify_type`, `apply`, vector builtins |
| 23 | GNU vector types (`__attribute__((vector_size))`) |
| 18 | `_Complex` |
| 13 | link errors: nested functions that are called from outside their block or use the enclosing function's variables (`undefined reference to 'nested'`), one 1,000-variable file |
| 12 | `long double` passed to the C library |
| 3 | variable-length array forms |
| 2 | packed bit-field wider than its storage unit |
| 2 | a function too large for the IR buffer (`pr20621-1.c`, `pr28982b.c`) |

GCC torture, 63 files that compile and then give a wrong result (56 die on a signal, mostly the
test's own `abort()`; 5 wrong exit codes, 1 wrong output, 1 runs forever). Grouped by a text search
of the sources, so read the groups as hints; the starred examples were looked at:

| files | group | examples |
|---:|---|---|
| 12 | assorted single causes | `921019-1.c`* (`&("X"[0])` in a static initialiser), `20021127-1.c`* (a `llabs` the file defines itself is replaced by the inline one), `scope-1.c`* (`extern int v;` inside a block that has a local `v`) |
| 10 | bit-fields: signedness of `int` fields, fields over 32 bits, promotion rules | `bitfld-1.c`, `bf-sign-2.c`, `20000914-1.c` |
| 8 | nested functions and `__label__`, accepted without a message | `20030501-1.c`*, `20040520-1.c`*, `921017-1.c`* |
| 8 | `__complex__` / `__real__`, `_Decimal64`, `__int128`, accepted without a message | `20030910-1.c`*, `pr80692.c`* |
| 5 | attributes and pragmas: `constructor`, `aligned` on a function, `push_macro` | `ConstructorDestructorAttributes.c`, `pushpop_macro.c` |
| 5 | wide characters and strings | `widechar-2.c`, `wchar_t-1.c` |
| 4 | `alloca` in loops and inlined functions, VLA side effects in parameter lists | `pr77767.c`* (`int b[a++]` as a parameter) |
| 4 | variadic functions: `va_arg` of structs with many arguments | `va-arg-22.c` |
| 7 | other builtins with their own semantics (`__builtin_constant_p`, `prefetch`, `types_compatible_p`), floating-point compares | `bcp-1.c`, `cmpsf-1.c` |

The second and third groups from the top of this last table are the ones to take next. Sixteen of
the 63 are constructs gpucc should refuse (nested functions, `__complex__`, `_Decimal64`,
`__int128`) and today compiles into something else without a word. More generally gpucc reports no
semantic errors: an undeclared identifier in an expression compiles (as 0), which is how a
misparsed construct turns into silent wrong code instead of a diagnostic.

### 9.5 Experiment: what if gpucc defined `__GNUC__` itself?

gpucc does not predefine `__GNUC__`, so glibc and most programs take their portable paths, and the
benchmark recipes pass `-D__GNUC__=4` or `7` plus workaround macros by hand. For this experiment a
wrapper removed those and added `-D__GNUC__=13 -D__GNUC_MINOR__=2 -D__GNUC_PATCHLEVEL__=0` to
every command line, which is what a predefinition would do. The default was not changed.

| set | without | with `__GNUC__` = 13 | what breaks |
|---|---|---|---|
| zlib, Lua, zstd, mbedTLS (176 files) | all correct | all correct | nothing. Instructions: zstd -1.8%, the others unchanged to three digits |
| SQLite | correct | `sqlite3.c` refused | `__atomic_load_n` / `__atomic_store_n` (17 uses each), `__sync_synchronize`: SQLite's memory barrier and atomic reads when `__GNUC__` >= 4.7 |
| LLVM SingleSource (227) | 201 match, 26 refused | the same | nothing |
| GCC torture (1589) | 1420 match (on the compiler before the last commit) | 1421 | nothing: one file differs each way |
| PolyBench (30) | 30 | 30 | nothing |
| Rodinia (12) | 11 | 11, myocyte refused | `__builtin_isnan`, `__builtin_isinf_sign` (glibc's `isnan()` / `isinf()` macros) |
| xz (95 files) | pass with the recipe's macros | pass with none of them | nothing |
| x264 (76 files) | pass | `encoder/ratecontrol.c` refused | `__builtin_isfinite` (glibc's `isfinite()`) |
| Olden (38 files) | pass | `bh/newbh.c`, `voronoi/output.c` refused | `__builtin_isnan` |

So three things stand between gpucc and predefining `__GNUC__`, by number of files hit in this
set: `__builtin_isnan` / `__builtin_isinf_sign` / `__builtin_isfinite` (4 files; the `builtins`
branch is adding them), and the `__atomic_*` / `__sync_*` family (1 file, but it is SQLite, and
every program that includes `<stdatomic.h>`). Nothing else in these programs needed a GNU feature
gpucc lacks; in particular `__USER_LABEL_PREFIX__`, `_Float128`, the `__asm__` renames of glibc,
`__builtin_bswap*` / `clz` / `ctz` / `expect` / `constant_p` and `__attribute__` in headers all
work now.

Two effects of the switch worth knowing before flipping it. Lua's interpreter loop changes from a
`switch` to computed goto (`ljumptab.h`, 83 labels): it runs correctly and executes the same number
of instructions, with 11 dispatch tables of its own and the rest of the sites going through the
shared dispatcher (`docs/computed-goto.md`), so the threaded-dispatch benefit is not there yet.
And the Linux kernel sources already see `__GNUC__` (the kernel recipe passes 13.3), so nothing
changes there.
