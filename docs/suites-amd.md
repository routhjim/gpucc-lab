# Three free benchmark suites on the AMD port

How gpucc (HIP build, RX 7900 XTX, branch `hip-port` at f8b6a93) does on PolyBench/C 4.2.1, the C
programs of Rodinia 3.1 `openmp/`, and the single-file C programs of the LLVM test-suite.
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
| `long double` | computed in double precision inside a file; passing one to the C library or another file is an error |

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
