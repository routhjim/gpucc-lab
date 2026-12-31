# Opportunistic GPU execution: `-fgpu-offload`

A prototype. With `-fgpu-offload`, when the program being compiled contains a matrix-multiply loop
nest, the compiled program asks a small run-time library to do that multiply on the GPU. The library
says yes only when it is safe and worth it; otherwise the program runs its own loop, which is always
still there. Matrix multiply is the only kernel so far.

Off by default, and it has to stay opt-in: a GPU BLAS adds the products in a different order than
the source loop, so results agree to rounding, not bit for bit (the same reason gcc needs
`-ffast-math` to reorder a sum). Without the flag gpucc's output is unchanged.

Numbers below: RX 7900 XTX, Ryzen 9 8945HX, gcc 16.2.1, ROCm 7.10 (rocBLAS 5.2), 2026-12-30, with
other jobs using the same CPU and GPU (run times good to roughly 10%).

## Using it

    runtime/build.sh                       # once: build-hip/libgpucc_offload.so and .a (ROCM set as for build-hip.sh)
    gpucc -fgpu-offload prog.c -o prog     # gpucc links the library and sets an rpath to it
    gpucc -fgpu-offload-report prog.c ...  # same, and lists the loop nests it recognised

Objects compiled with `-c` and linked by another compiler need the library on the link line:

    gpucc -c -fgpu-offload prog.c -o prog.o
    gcc prog.o -o prog -L<dir> -lgpucc_offload -Wl,-rpath,<dir> -lm           # shared
    gcc prog.o <dir>/libgpucc_offload.a -o prog -lm -ldl -lpthread            # static

`<dir>` is where `runtime/build.sh` put the library (next to the gpucc binary by default; gpucc
looks there, or in `GPUCC_OFFLOAD_LIBDIR`). The library does not link against ROCm. It loads
`libamdhip64.so` and `librocblas.so` with `dlopen` the first time a multiply qualifies, from
`GPUCC_OFFLOAD_ROCM_LIB` if set, else from the `$ROCM/lib` it was built with, else from the loader's
search path. On a machine without them, or without a GPU, the program runs its own loops.

Run-time switches (environment of the compiled program):

| variable | meaning | default |
|---|---|---|
| `GPUCC_OFFLOAD=0` | never use the GPU | on |
| `GPUCC_OFFLOAD_MIN` | smallest n·m·k sent to the GPU | 262144 (64³) |
| `GPUCC_OFFLOAD_MIN_FIRST` | the GPU is started only once the multiplies that qualified so far add up to this much n·m·k | 1e8 |
| `GPUCC_OFFLOAD_WARM=1` | start the GPU from a background thread at program start instead | off |
| `GPUCC_OFFLOAD_MAX_MB` | largest total size of the three matrices | 4096 |
| `GPUCC_OFFLOAD_ROCM_LIB` | directory with the HIP and rocBLAS libraries (nothing else is tried) | |
| `GPUCC_OFFLOAD_VERBOSE` | 1: one line on stderr per call and why; 2: adds timings | 0 |
| `GPUCC_OFFLOAD_MIN_CPUS` | the GPU is not started when the process may run on fewer CPUs than this | 1 (no limit) |

The library defines `pthread_create` for the whole program, to hold back the two service threads
that the HSA runtime starts during the first HIP call until that call has returned
(docs/amd-toolchain.md, "A start-up race in the HSA runtime"; gpucc guards its own start the same
way). Without it a program pinned to one CPU (`taskset -c 3`) hung in the start-up every time (6
runs of 6 with this library's own test, 12 of 12 with a kernel test), pinned to two CPUs in 8 runs
of 12; with it, 10 of 10 run in both cases. Every other `pthread_create` goes straight through.

Loop nests with a GPU kernel from a sidecar file (`-fgpu-kernels=`, docs/llm-gpu-kernels.md) use
the same library and the same switches, plus `GPUCC_OFFLOAD_KMIN`, `GPUCC_OFFLOAD_KERNEL_DIR`,
`GPUCC_OFFLOAD_RESERVE_MB` and `GPUCC_OFFLOAD_WHOLE_COPYBACK` (described there and at the top of
`runtime/gpucc_offload.c`). rocBLAS is loaded only when a matrix multiply qualifies.

## Design

Recognition is a host-side rewrite of the preprocessed source text, between gpucc's preprocessor and
its lexer (`offload_rewrite_pp` in `src/frontend.cu`, the recogniser in
`src/gpu_offload_rewrite.hpp`). gpucc's preprocessor leaves ordinary C text on the device and the
lexer reads it from there, so the hook copies the text to the host, wraps each recognised nest, and
copies it back; translation units after a changed one get new offsets. A nest

    for (i = 0; i < ni; i++) for (j = 0; j < nj; j++) for (k = 0; k < nk; k++) C[i][j] += A[i][k] * B[k][j];

becomes

    { if (<types are right> && <not tiny> && gpucc_rt_gemm(...) == 0) { i = (ni); j = (nj); k = (nk); }
      else <the nest, untouched> }

Why there, and not in the code generator or the optimizer:

- The code generator (`src/gpu_func_codegen.cuh`) is single-pass code running in a GPU kernel. It
  could spot the pattern, but would then have to emit a 14-argument call with stack arguments and a
  dozen type tests from inside that pass. As source text, the test is compiled by the same compiler
  like any other C.
- The recogniser needs no type information. It matches the shape of the nest only; every question
  about types is written into the test as `_Generic` / `sizeof` / `__builtin_types_compatible_p`
  on the program's own variables, and the compiler proper answers it. A nest whose types are wrong
  compiles to a test that is false and runs its own loop.
- It is plain C++ with no GPU or gpucc dependency: 600 lines, testable alone
  (`tests/hip/offload/rewrite_filter.cpp` turns it into a filter whose output gcc can compile, which
  is how the generated test is cross-checked against a second compiler).
- It touches no file other agents were working in: a 40-line hook in `frontend.cu`, flag parsing and
  the link step in `main.cu`.
- The x86-level IR has lost the loop structure and the array shapes; recognising there is the
  hardest option and gains nothing for this kernel.

Costs of the choice: with the flag on, the text of every input goes to the host and is scanned
there (the SQLite amalgamation, which has no such nest: 177 ms without the flag, 225 ms with it,
wall time inside gpucc, two runs each), and recognition is limited to what can be seen in the text
of the nest itself.

## What is recognised

Three nested `for` loops inside a function, where every statement in the nest is one of those
described here. Any of the six loop orders.

- **Loop header**: `for (v = 0; v < bound; step)`.
  `v` is declared in the header (`int`, `unsigned`, `unsigned int`, `long`, `unsigned long`, or one
  type name such as `size_t`) or earlier. Counters declared earlier get their final values assigned
  on the GPU path. `bound` is one identifier or one integer constant, parentheses allowed. `step`
  is `v++`, `++v`, `v += 1` or `v = v + 1`.
- **Matrix element**: `X[r][c]` or flattened `X[r*ld + c]`, `X[ld*r + c]`, `X[c + r*ld]`,
  `X[c + ld*r]`; `X` an identifier, `r` and `c` two different loop counters, `ld` an identifier or an
  integer constant. The three matrices may mix the two spellings.
- **The multiply**, in the innermost loop: `C[p][q] += P;`, `C[p][q] = C[p][q] + P;` or
  `C[p][q] = P + C[p][q];` where `P` is a product (`*` only, any order, parentheses allowed) of
  exactly two matrix elements and any number of scalars. One element must be indexed by `p` and the
  third counter, the other by `q` and the third counter, in either index order, so `A[i][k]*B[k][j]`,
  `A[k][i]*B[k][j]` (A transposed), `A[i][k]*B[j][k]` (B transposed) and both are all accepted.
  Scalars are identifiers from outside the nest or numeric constants; together they form alpha.
- **Hoisted temporaries**: `[const] double|float t = <product>;` at any level of the nest, used later
  in the product (`double aik = a[i*n+k];` as in `tests/hip/loops.c`).
- **Scaling or clearing C first** (beta), one of `C[p][q] = 0;` (any zero constant),
  `C[p][q] *= s;`, `C[p][q] = s * C[p][q];`, placed either in the body of the second loop before
  the innermost loop (which must then run over the summation index: PolyBench 2mm, 3mm), or in a
  loop of its own over C's second index, inside the outermost loop and before the other two loops
  (PolyBench gemm).
- **Scalar accumulator**: `double|float s = 0;` in the body of the second loop, `s += P;` (or
  `s = s + P;`) in the innermost loop, then `C[p][q] = s;` or `C[p][q] += s;`.

The test compiled into the program then requires, all at compile time:

- C's elements are `double` or `float`, and A's and B's have the same type (`const` allowed);
- for `X[r][c]`: `X` is an array of arrays or a pointer to rows (`double X[N][M]`, a parameter
  `double X[N][M]`, `double (*X)[M]`), not an array of row pointers (`double **`, `double *X[N]`);
- temporaries and the accumulator have the element type;
- counters declared outside the nest, the bounds and the row strides have type `int`, `unsigned`,
  `long`, `unsigned long`, `long long` or `unsigned long long`.

Separately, a nest is dropped when any declaration or statement in the file that mentions one of
its names also mentions `volatile`, `_Atomic`, `typeof`, or a typedef name defined with one of
those (gpucc's `_Generic` does not tell `volatile double*` from `double*`, so this cannot be left
to the compiled test).

**Not recognised** (the nest is compiled as before): a start other than 0, `<=` or `!=`
conditions, steps other than 1, counting down; a bound that is an expression (`n - 1`, `p->n`,
`dims[0]`) or depends on another counter (triangular loops); `while` and `do` loops; matrices that
are not plain identifiers (`m->data[i][j]`, `(*p)[i][j]`); subscripts other than the forms above
(`a[i*n + k + 1]`, `a[(i + 1)*n + k]`); `-=`, division, an added term (`... + D[i][j]`), three
matrix factors; any other statement in the nest (a call, an `if`, a second assignment, a counter
update); clearing C in a separate loop nest before the multiply (the multiply nest itself is then
still recognised, as `C += A*B`); an accumulator declared outside the nest or stored scaled
(`C[i][j] = 2 * s`); matrix-vector products and anything with two loops; unrolled code such as
`matmul_f64_4x4.c`. Recognised in shape but refused by the compiled test: `int`, `long`, complex
or `long double` elements; mixed `float` and `double`; rows of pointers; `short` or `char`
counters; a floating-point bound. `tests/hip/offload/nearmiss.c` and `guarded.c` hold one function
per case.

Sources checked: `tests/hip/loops.c` (`k_matmul`: 1 nest), PolyBench `gemm` (1), `2mm` (2), `3mm`
(3), `SingleSource/Benchmarks/Misc/matmul_f64_4x4.c` (0: it has no loop nest, and its object is the
same with and without the flag), `tests/hip/offload/forms.c` (25 forms).

## The guard

In the program, before the nest (`gpucc_rt_gemm_min_dim` is the cube root of the threshold):

    <the compile-time type tests above>
    && (n >= gpucc_rt_gemm_min_dim || m >= gpucc_rt_gemm_min_dim || k >= gpucc_rt_gemm_min_dim)
    && gpucc_rt_gemm(type, transA, transB, n, m, k, alpha, &A[0][0], lda, &B[0][0], ldb, beta, &C[0][0], ldc) == 0

In `gpucc_rt_gemm` (`runtime/gpucc_offload.c`), in this order; any "no" returns nonzero and the
program's loop runs:

1. Element type `double` or `float`; n, m, k between 1 and INT_MAX; every row stride at least the
   row length; n·m at least 2
   (a one-element result could legally be the same object as a scalar the loop reads).
2. n·m·k at least `GPUCC_OFFLOAD_MIN`.
3. The three matrices fit the memory budget.
4. The bytes of C (first to last element, gaps between rows included) do not intersect those of
   A or of B. A and B may overlap each other.
5. If the GPU is not started yet: add n·m·k to a running total and refuse until the total reaches
   `GPUCC_OFFLOAD_MIN_FIRST` (so a program with one mid-sized multiply never pays the start-up).
6. Start the GPU once: `dlopen` HIP and rocBLAS, `hipInit`, a device exists, a rocBLAS handle.
   A failure is remembered and never retried.
7. Copy A and B (and C unless beta is 0) to device buffers kept between calls, `rocblas_dgemm` /
   `rocblas_sgemm`, wait, copy the result to a host staging buffer, and only then copy the elements
   the loop would have written into C. A failure at any step leaves C as it was.

C row-major `C = A·B` is passed to the column-major BLAS as `Cᵀ = Bᵀ·Aᵀ`: the operands swap and
each keeps its own transpose flag; no data is rearranged.

## Timings: one nest, square and one non-square

`tests/hip/offload/bench.sh`: `C (n×m) += A (n×k) · B (k×m)`, `double`, flattened arrays, loop
order i,k,j, wall time of the nest in ms. CPU columns: best of 3 calls (2 at 1024 and 1000×3000×500,
1 from 2048). "first": first GPU call of the process, start-up included. "steady": best of the
later calls, copies included. Last three columns: one steady call split into copy to the device,
`rocblas_dgemm`, copy back (the direct cost of the GPU BLAS; the rest of "steady" is the call
overhead and the final copy into C).

| size | gcc -O3 | gpucc | offload, first call | offload, steady | copy in | multiply | copy out |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32 | 0.006 | 0.037 | 118.2 | 0.144 | 0.08 | 0.04 | 0.02 |
| 48 | 0.013 | 0.124 | 124.0 | 0.105 | 0.04 | 0.05 | 0.01 |
| 64 | 0.044 | 0.293 | 125.0 | 0.116 | 0.05 | 0.06 | 0.01 |
| 96 | 0.097 | 1.000 | 127.4 | 0.148 | 0.06 | 0.07 | 0.02 |
| 128 | 0.260 | 2.394 | 123.9 | 0.195 | 0.08 | 0.08 | 0.03 |
| 192 | 0.757 | 7.980 | 123.3 | 0.260 | 0.12 | 0.09 | 0.04 |
| 256 | 1.818 | 18.89 | 122.9 | 0.378 | 0.16 | 0.16 | 0.06 |
| 512 | 15.93 | 154.6 | 120.2 | 1.150 | 0.27 | 0.73 | 0.15 |
| 1024 | 125.3 | 1206 | 130.0 | 3.374 | 0.94 | 1.89 | 0.54 |
| 2048 | 2761 | 9918 | 159.0 | 22.48 | 3.89 | 15.29 | 3.30 |
| 4096 | 25084 | 86837 | 365.2 | 151.5 | 14.40 | 122.9 | 14.14 |
| 1000×3000×500 | 167.8 | 1581 | 160.7 | 6.921 | 1.65 | 2.73 | 2.54 |

The checksums (sum and sum of squares of C) of the offload build agree with gcc's to 1e-9 relative
at every size.

Reading it:

- **Steady state crossover**: against gpucc's own code for the loop, the GPU call wins from
  n ≈ 48 (0.105 ms against 0.124 ms); against gcc -O3's, from n ≈ 120 (between 96 and 128). The
  loop that runs when the library says no is gpucc's, so the default threshold is 64³, just above
  gpucc's break-even. At n = 64 that is 2.5 times faster than gpucc's loop and 2.6 times slower
  than what gcc -O3 would have made of it; from n = 128 it beats both. If gpucc's loop code gets
  faster the threshold should move up with it.
- **Start-up**: the first GPU call costs about 0.12 s more (HIP start, rocBLAS handle, first kernel
  load), as much as gpucc's loop needs for n ≈ 480 or gcc -O3's for n ≈ 1000. Hence
  `GPUCC_OFFLOAD_MIN_FIRST` = 1e8: the GPU is started only when the multiplies seen so far would
  have paid for it at gpucc's speed.
- **Copy against compute**: up to n = 256 the copies are half or more of a GPU call; from 512 the
  multiply dominates (64% at 512, 81% at 4096). At 4096 the copies are 28.5 ms of 151.5 ms
  (384 MB up, 128 MB back, pageable host memory). The split is taken from timestamps around
  `hipMemcpy` and assumes it returns when the data has arrived; if HIP defers part of an upload,
  that part is counted under "multiply". The total is not affected.
- At n = 4096: gcc -O3 25.1 s, gpucc 86.8 s, GPU path 0.15 s (166× and 573×).

## Timings: PolyBench gemm, 2mm, 3mm

`tests/hip/offload/polybench.sh`: kernel time in seconds as the program prints it
(`-DPOLYBENCH_TIME`), one run each, default thresholds. The GPU start-up is inside the offload
times, since each program is one process. Results are dumped with 17 significant digits (PolyBench's
own format keeps two decimals, which would hide differences) and compared with the gcc -O3 build's
dump. Tolerance: |a−b| / (|b|+1) ≤ 1e-10 on every element; the largest value seen is in the table.

| kernel | dataset | gcc -O3 | gpucc | gpucc -fgpu-offload | same with `GPUCC_OFFLOAD_WARM=1` | nests on the GPU | gpucc vs gcc -O3 | offload vs gcc -O3, largest difference |
|---|---|---:|---:|---:|---:|---:|---|---:|
| gemm | LARGE | 0.184 | 1.236 | 0.126 | 0.101 | 1 of 1 | bit-identical | 2.1e-14 |
| 2mm | LARGE | 1.012 | 4.044 | 0.129 | 0.093 | 2 of 2 | bit-identical | 6.0e-15 |
| 3mm | LARGE | 1.585 | 6.169 | 0.144 | 0.115 | 3 of 3 | bit-identical | 5.9e-15 |
| gemm | EXTRALARGE | 4.634 | 11.89 | 0.166 | 0.086 | 1 of 1 | bit-identical | 3.6e-14 |
| 2mm | EXTRALARGE | 12.64 | 36.84 | 0.187 | 0.126 | 2 of 2 | bit-identical | 8.9e-15 |
| 3mm | EXTRALARGE | 19.06 | 57.26 | 0.226 | 0.158 | 3 of 3 | bit-identical | 8.5e-15 |

Most of every offload time is the one-off start-up (about 0.12 s): 3mm EXTRALARGE spends roughly
0.1 s computing. With `GPUCC_OFFLOAD_WARM=1` the start-up overlaps the program's own
initialisation, which helps only as far as that initialisation lasts.

## Tests

`tests/hip/offload/run.sh` (run by `tests/hip/regress.sh`; needs a GPU for the GPU-path checks):

- the library alone, every transpose combination, padded rows, float and double, refusals, and
  `beta = 0` over a C full of NaN (`rt_direct.c`);
- 25 recognised forms: all reported, all run on the GPU, results within 1e-12 (double) and 1e-5
  (float) of a reference computed with `while` loops, counters after the nest equal to gcc's
  (`forms.c`);
- the same program takes the CPU path and prints output bit-identical to gcc's when it is under
  the threshold, with `GPUCC_OFFLOAD=0`, with the GPU libraries missing, with no GPU device, and
  in a forked child;
- `-c` objects linked by gcc against the shared and the static library; five files in one
  invocation;
- 30 near misses: none recognised, object the same as without the flag, output bit-identical to
  gcc's (`nearmiss.c`);
- 18 cases that must stay on the CPU (wrong element type, rows of pointers, overlap
  with A, C the same as B, stride under the row length, `short` counters, floating-point bound,
  narrowing temporary, `volatile` operands, a one-element result, tiny and thin products): never
  "ran on the GPU", output bit-identical to gcc's (`guarded.c`);
- deferred start: of the 8 multiplies in `tests/hip/loops.c` the first 5 run on the CPU;
- PolyBench gemm, 2mm, 3mm (MEDIUM) on the GPU within 1e-10 of gcc, on the CPU path bit-identical;
- with `BASE_GPUCC` set: objects compiled without the flag are the same as those of a compiler
  built without this change; with `HOSTCXX` set: the rewrite as a filter, its output compiled by
  gcc with `-Wall -Werror`.

"Same object" is tested as "of four compiles each way, some object is common to both": gpucc's
object bytes are not fully reproducible (for `tests/hip/loops.c` and `matmul_f64_4x4.c` two
variants turn up from run to run, with the unchanged compiler as well).

## Limits and open questions

- **Floating point**: results differ from the loop's in rounding (measured above). Beyond rounding:
  the sign of a zero result can differ; a sum whose partial sums overflow in one order and not in
  another can differ in Inf/NaN; floating-point exception flags are not reproduced; alpha is
  applied to the finished sum instead of to every product.
- **`volatile` and `_Atomic`** operands are excluded by a textual rule, not by the type system
  (see above). The rule errs towards refusing, but it is a rule about text.
- **Other threads**: the result is written to C at the end of the call, not element by element, and
  the gaps between the rows of A, B and C are read (never written). A program whose other threads
  read C while the loop runs was racy already, but would now see a different pattern.
- **A program with undefined behaviour** (indexes past a row into the next, a result that really
  overlaps an input through a pointer the guard cannot see through) can behave differently on the
  two paths. The guard assumes subscripts stay inside the matrices.
- **A forked child** gets no GPU (its loops run on the CPU). A GPU fault that the HIP runtime turns
  into `abort()` (seen on this machine under contention, in gpucc itself) cannot be caught and
  takes the program down.
- **Memory**: device buffers (up to the budget) and one host staging buffer the size of C are kept
  until the program exits.
- **Not measured**: `float` timings; compile-time cost on many-file builds (one file: see Design);
  behaviour with several threads multiplying at once (calls are serialised by a lock);
  pinned host memory for the copies; machines other than this one; gpucc's daemon mode.
- **VLAs** (`double a[n][m]` parameters) are accepted by the recogniser, but gpucc's own VLA
  indexing is wrong today (see `docs/suites-amd.md`), so they were not tested.

## Extending it

- **Other library kernels** (matrix-vector, rank-k update, triangular solve, LU, Cholesky, FFT):
  each needs a recogniser for its loop shapes and one run-time entry. The plumbing (text hook,
  compile-time type tests, guard, deferred start, device buffers, fallback) is shared. The
  recognisers are the work: LU and Cholesky in the wild have pivoting, triangular bounds and
  in-place updates, so their loop shapes vary far more than matmul's, and the rewriter's statement
  grammar (today: `for`, `=`, `+=`, `*=`, products) has to grow to subtraction, division and
  bounds that depend on outer counters. A text matcher will not scale to that; a small loop-nest
  IR built by the same parser (affine bounds, affine subscripts, a statement list) with patterns
  matched on the IR would.
- **Stencils and other loops with no library equivalent**: the GPU code has to be generated from
  the loop body. That needs (1) a dependence test that proves the iterations independent (or
  finds the usual Jacobi shape: read one array, write another), (2) a generator from the loop body
  to a GPU kernel, for which the practical route is emitting HIP/OpenCL C text for the body and
  compiling it at program start or at build time with the ROCm compiler, since gpucc's own back end
  emits x86 only, (3) the same guard idea (no overlap between written and read arrays, trip count
  over a threshold, GPU present) and (4) a cost model, because a stencil sweep does far less work
  per byte copied than a matrix multiply. A time-stepped stencil only pays if the arrays stay on
  the device across steps, which needs the recogniser to see the time loop and to prove that
  nothing else reads the arrays in between.
- **Keeping data on the device** is the general next step for matmul chains too (3mm copies E and F
  back and then up again): a small cache keyed by host address with invalidation is unsafe without
  knowing who writes the host copy, so it needs compiler help (the nests are adjacent in the same
  function) rather than a run-time trick.
