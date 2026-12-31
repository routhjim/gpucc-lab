# GPU offload

When a program contains a matrix-multiply loop nest, gpucc compiles it so that the program can hand
the multiply to an AMD GPU at run time. **On by default** for hosted builds. The program's own loop is
always still there and runs whenever the GPU is absent, busy, short of memory or not worth it. The
result is the same **bit for bit** either way. Matrix multiply (float, double, 32- and 64-bit integers)
is the only class so far; the survey below says what comes next. docs/gpu-offload-research.md is the
reading behind the design.

Numbers: RX 7900 XTX, Ryzen 9 8945HX, gcc 16.2.1, ROCm 7.10, 2026-12-31, on a machine that other jobs
were using.

## Using it

Nothing to do: `build-hip.sh` also builds the run-time library (`runtime/build.sh`) next to gpucc, and
gpucc links it into a program when, and only when, one of its objects contains a candidate nest.

| option | |
|---|---|
| `-fno-gpu-offload`, or `GPUCC_GPU_OFFLOAD=0` when compiling | off; the compile is the one of a gpucc without the feature |
| `-fgpu-offload` | on, at `-O0` too |
| `-fgpu-offload-report` | on, and lists the nests found |
| `-ffast-math` | lets rocBLAS do floating-point multiplies: results equal to rounding only |

Always off: kernel mode (`-mcmodel=kernel`), `-mno-sse`, `-ffreestanding`, `-nostdlib`, and `-O0` unless
asked for. Shared objects and static programs get the test but not the library.

Objects may be linked by any compiler. Without the library they run their own loops; with it:

    gcc prog.o <dir>/libgpucc_offload.o -o prog -lm -ldl -lpthread
    gcc prog.o -o prog -L<dir> -lgpucc_offload -Wl,-rpath,<dir> -lm

The library is linked statically (95 KB, half of it GPU code), so the program needs no file of gpucc's
to start. It loads `libamdhip64.so` with `dlopen` when a multiply is worth starting the GPU for: from
`GPUCC_OFFLOAD_ROCM_LIB` if set, else the `$ROCM/lib` it was built with, else the loader's search path.
Its kernels are built for the architectures in `GPU_ARCH` (default gfx1100); on others the program
runs its own loops, and so it does when the library was built without ROCm.

Environment of the compiled program:

| variable | meaning | default |
|---|---|---|
| `GPUCC_OFFLOAD=0` | never use the GPU | on |
| `GPUCC_OFFLOAD_VERBOSE` | 1: one line on stderr per call and why; 2: adds timings | 0 |
| `GPUCC_OFFLOAD_MIN` | send every multiply of at least this many steps (n·m·k) to the GPU | cost model |
| `GPUCC_OFFLOAD_MIN_FIRST` | with `_MIN`: start the GPU once the multiplies that qualified add up to this | 1e8 |
| `GPUCC_OFFLOAD_WARM=1` | start the GPU from a background thread at program start | off |
| `GPUCC_OFFLOAD_MAX_MB` | largest total size of the three matrices | 4096 |
| `GPUCC_OFFLOAD_RESERVE_MB` | GPU memory that must stay free | 2048 |
| `GPUCC_OFFLOAD_ROCM_LIB` | directory with the HIP and rocBLAS libraries (nothing else is tried) | |
| `GPUCC_OFFLOAD_MIN_CPUS` | the GPU is not started when the process may run on fewer CPUs than this | 1 |

Loop nests with a GPU kernel from a sidecar file (`-fgpu-kernels=`, docs/llm-gpu-kernels.md) use the same
library; their extra variables are at the top of `runtime/gpucc_offload.c`.

## Same results, bit for bit

A GPU BLAS adds the products of an element in another order than the loop, which changes the last bits.
The library's own kernels (`runtime/gpucc_offload_kernels.hip`) do not: every element of C is computed by
one thread that adds its products for z = 0, 1, 2, ... exactly as the loop does, and only different
elements run in parallel. In all six loop orders the additions to one element happen in ascending z, so
one kernel serves them all. The rest of the argument, each part with a test:

- **No fused multiply-add**: compiled with contraction off, and the compiled code contains none.
- **Grouping**: floating-point multiplication does not associate. The recogniser keeps where the scalar
  stands, `(s*a)*b`, `(s*b)*a` or `(a*b)*s`, and the kernels compute that. Scalars in two places
  (`x*a*y*b`) are not offloaded. `c - p` is `c + (-s)*a*b`, which is exact.
- **Width**: a `double` scalar among `float` elements makes the loop compute in double: not offloaded.
- **Start**: clearing, scaling (also by 0, which is not clearing: NaN, -0) and sums in a separate variable
  added at the end are different computations and are kept apart.
- **Denormals and infinities** are treated as x86 does (checked on data whose products are denormal). If
  the program has changed rounding, flush-to-zero or exception masks (MXCSR), it runs its own loop.
- **NaN**: which NaN comes out differs between x86 and the GPU, and even between two compilers. When a
  result contains a NaN, the GPU's result is dropped and the loop runs. After two such results the
  program stops trying.
- **Integers** are exact modulo 2^32 or 2^64 whatever the order.
- Not reproduced: the floating-point exception *flags* the loop would raise. A file that mentions
  `FENV_ACCESS` is not offloaded.

`-ffast-math` allows reordering; then rocBLAS is used. It is no faster here (3mm: 0.23 s both ways).

## Is it worth it?

Per call the library estimates both times from the number of steps and the bytes to copy, with
measured constants: the CPU loop at its best (0.047 ns a step for float, 0.10 double, 0.054 int, 1.5 for
64-bit integers, which measured 2.6), the GPU at 0.001 to 0.004 ns a step plus 0.12 ns a byte copied plus
0.25 ms. Starting the GPU costs about 0.1 s, once. It is started when the savings missed so far for want
of it, this call's included, exceed that. A program therefore never loses more than about one start.

Whole process, one `double` multiply of n cubed, seconds, three runs:

| n | own loop | default | |
|---:|---|---|---|
| 1000 | 0.117 0.123 0.119 | 0.121 0.123 0.119 | not started |
| 1150 | 0.164 0.164 0.168 | 0.123 0.112 0.134 | GPU |
| 1300 | 0.278 0.272 0.265 | 0.126 0.123 0.131 | GPU |
| 1600 | 0.596 0.595 0.624 | 0.151 0.141 0.147 | GPU |

(Measured with a start charge of 0.15 s; it is 0.11 s now, which moves the switch to about n = 1000.)
Small multiplies pay three comparisons with a variable: at n = 16, 32 and 100 no difference was
measurable (20,000 calls each: 14.7 against 14.6 ms, 92.6 against 94.5, 2060 against 2061).

PolyBench EXTRALARGE, the program's own kernel time, start-up included; gcc and "gpucc" one run, offload
three runs. "Process" is the wall time of the whole process, initialisation and exit included. The two CPU columns
come from different runs (single runs of 2mm took 3.6 and 4.7 s):

| | gcc -O3 | gpucc without | gpucc | process without | process |
|---|---:|---:|---|---:|---|
| gemm | 5.53 | 4.14 | 0.154 0.144 0.153 | 4.16 | 0.27 - 0.28 |
| 2mm | 18.5 | 4.74 | 0.180 0.179 0.170 | 3.65 | 0.31 - 0.36 |
| 3mm | 27.1 | 6.04 | 0.230 0.266 0.238 | 5.57 | 0.36 - 0.41 |

At LARGE these programs need 0.11 to 0.22 s on the CPU, about what a GPU start costs: little to gain.

**Compile time**: the search for candidates takes 0.7 ms on SQLite (2.7 MB preprocessed); the text is
copied to the host for the vectoriser anyway.

## Survey: where else could it pay?

PolyBench LARGE, seconds with gpucc's own code (one run), against at least 0.1 s for a start plus copies.
The cost model counts copies at 8 GB/s, while one core runs saxpy over memory at 45 GB/s
(docs/llm-gpu-kernels.md: 600 MB in 13.3 ms): a nest that touches its data once or twice can never win,
whatever the GPU does.

| nests | CPU time | could it pay? |
|---|---|---|
| **time-stepped stencils**: jacobi-2d 0.82, heat-3d 1.07, fdtd-2d 0.69, adi 6.7; Rodinia hotspot3D, hotspot, srad | high | **yes, first**: with the data kept on the GPU over the time loop 3 to 9 times faster than the best CPU code (measured in docs/llm-gpu-kernels.md); per sweep never |
| seidel-2d 13.2 | highest | yes, but only as wavefronts (diagonals in time and space); results stay exact. Largest single gain, hardest |
| floyd-warshall 2.7 (integers) | high | **yes**: n sweeps over one array |
| lu 1.05, ludcmp 1.14, cholesky 0.79, gramschmidt 0.19 | high | yes at these sizes: an outer loop that stays on the GPU, triangular inner loops |
| syr2k 0.74, syrk 0.31, symm 0.15, covariance and correlation 0.12, trmm 0.04 | medium | yes above LARGE: the present kernels with triangular bounds |
| nussinov 1.18 (integers) | high | yes as anti-diagonals |
| nbody (loops.c), lattice-Boltzmann step | high | **yes**: much work per byte, 8 and 3 times (docs/llm-gpu-kernels.md) |
| lavaMD | high | not by default: `exp` differs in the last bit |
| kmeans, streamcluster, backprop | medium | distances yes, floating-point sums over points no (order) |
| deriche 0.12, doitgen 0.03, durbin, jacobi-1d; atax, bicg, mvt, gemver, gesummv, trisolv (1 to 5 ms) | low | no: one pass over the data |
| saxpy, single stencil sweeps, histogram, byte loops (loops.c) | low | no: slower at every size (docs/llm-gpu-kernels.md) |
| nw, pathfinder, bfs, lud | - | read only, not timed |

## Design

Recognition is a host-side rewrite of the preprocessed source text, between gpucc's preprocessor and
its lexer (`offload_rewrite_pp` in `src/frontend.cu`, the recogniser in
`src/gpu_offload_rewrite.hpp`). gpucc's preprocessor leaves ordinary C text on the device and the
lexer reads it from there, so the hook copies the text to the host, wraps each recognised nest, and
copies it back; translation units after a changed one get new offsets. A nest

    for (i = 0; i < ni; i++) for (j = 0; j < nj; j++) for (k = 0; k < nk; k++) C[i][j] += A[i][k] * B[k][j];

becomes

    { if (<types are right> && <not tiny> && gpucc_rt_mm_p(...) == 0) { i = (ni); j = (nj); k = (nk); }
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

The cost of the choice: recognition is limited to what can be seen in the text of the nest itself.

`gpucc_rt_mm_p` is a pointer to the library's function, and "not tiny" compares the sizes with the
variable `gpucc_rt_gemm_min_dim`. Every rewritten file carries *weak definitions* of the two (null, and a
limit no size reaches). Without the library the test is false after three comparisons and nothing is
left undefined for any linker; the library's object holds the real definitions, which win. gpucc
decides whether to link it by looking for the name in the objects and archives on its command line
(not in `-l` libraries).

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
- **The multiply**, in the innermost loop: `C[p][q] += P;`, `C[p][q] -= P;`, `C[p][q] = C[p][q] + P;` or
  `C[p][q] = P + C[p][q];` where `P` is a product (`*` only, any order, parentheses allowed) of
  exactly two matrix elements and any number of scalars. One element must be indexed by `p` and the
  third counter, the other by `q` and the third counter, in either index order, so `A[i][k]*B[k][j]`,
  `A[k][i]*B[k][j]` (A transposed), `A[i][k]*B[j][k]` (B transposed) and both are all accepted.
  Scalars are identifiers from outside the nest or numeric constants, in one place of the product
  (see "Same results"; anywhere with `-ffast-math`).
- **Hoisted temporaries**: `[const] <type> t = <product>;` at any level of the nest, used later
  in the product (`double aik = a[i*n+k];` as in `tests/hip/loops.c`).
- **Scaling or clearing C first** (beta), one of `C[p][q] = 0;` (any zero constant),
  `C[p][q] *= s;`, `C[p][q] = s * C[p][q];`, placed either in the body of the second loop before
  the innermost loop (which must then run over the summation index: PolyBench 2mm, 3mm), or in a
  loop of its own over C's second index, inside the outermost loop and before the other two loops
  (PolyBench gemm).
- **Scalar accumulator**: `<type> s = 0;` in the body of the second loop, `s += P;` (or
  `s = s + P;`) in the innermost loop, then `C[p][q] = s;` or `C[p][q] += s;`.

The test compiled into the program then requires, all at compile time:

- C's elements are `double`, `float` or a 32- or 64-bit integer, and A's and B's have the same type (`const` allowed);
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
(`a[i*n + k + 1]`, `a[(i + 1)*n + k]`); division, an added term (`... + D[i][j]`), three
matrix factors; any other statement in the nest (a call, an `if`, a second assignment, a counter
update); `C = C - P`; clearing C in a separate loop nest before the multiply (the multiply nest itself is then
still recognised, as `C += A*B`); an accumulator declared outside the nest or stored scaled
(`C[i][j] = 2 * s`); matrix-vector products and anything with two loops; unrolled code such as
`matmul_f64_4x4.c`. Recognised in shape but refused by the compiled test: complex
or `long double` elements; mixed element types; scalars that would widen the arithmetic; rows of pointers; `short` or `char`
counters; a floating-point bound. `tests/hip/offload/nearmiss.c` and `guarded.c` hold one function
per case.

Sources checked: `tests/hip/loops.c` (`k_matmul`: 1 nest), PolyBench `gemm` (1), `2mm` (2), `3mm`
(3), `SingleSource/Benchmarks/Misc/matmul_f64_4x4.c` (0: it has no loop nest, and its object is the
same with and without the flag), `tests/hip/offload/forms.c` (25 forms).

## The guard

In `gpucc_rt_mm` (`runtime/gpucc_offload.c`), in this order; any "no" returns nonzero and the program's
loop runs:

1. A known element type; n, m, k between 1 and INT_MAX; every row stride at least the row length; n·m at
   least 2 (a one-element result could legally be the same object as a scalar the loop reads).
2. Too small whatever else holds; or larger than the memory budget.
3. The bytes of C (first to last element, gaps between rows included) do not intersect those of A or
   of B. A and B may overlap each other.
4. The floating-point mode is the default one.
5. No other thread is using the GPU (that thread's work would have to be waited for).
6. The estimate above says the GPU is worth it, and worth starting.
7. Memory, before anything is started or allocated: what is needed plus a reserve of 2 GB is free on the
   card according to the kernel driver, and 2 GB more than the result's size on the host; asked again
   through HIP before allocating. An over-committed card does not fail, it evicts into system memory.
8. Nothing speaks against starting a GPU run-time in this process: `/dev/kfd` is accessible, the address
   space is not limited, there is no seccomp sandbox. A failed start is remembered.
9. Copy in, compute, check for NaNs, copy to a host staging buffer, and only then write the elements the
   loop would have written. A failure at any step leaves C as it was, and the GPU is not asked again.

A launch does at most 2^34 steps (some 60 ms), so that a card that also draws the desktop keeps
answering. Buffers over 256 MB are given back after each call.

**What the process sees.** The threads of the GPU run-time are created with all signals blocked. Files it
opens are closed in programs the program starts, and environment variables that ROCm's libraries add
are taken out again (both only if the program had one thread when the GPU was started). errno is kept.
A forked child runs its own loops. The library defines `pthread_create` (weakly) for the program, to hold
back the service threads of the HSA runtime until its first call has returned (docs/amd-toolchain.md, "A
start-up race in the HSA runtime"); every other call goes straight through.

## Tests

`tests/hip/offload/run.sh` (part of `tests/hip/regress.sh`). "Identical" means byte for byte.

- `rt_exact.c`: the kernels alone, 4 types × 4 transpose combinations × 4 scalar positions × 5 ways to start,
  on ordinary values, exponents spread over the range, and denormals: 2560 multiplies identical to the
  loop, again when cut into many launches; NaN results refused and C untouched; changed MXCSR refused.
- `forms.c`, 25 loop forms, and `exact.c`, 24 groupings and types on three kinds of data: all on the GPU, all
  identical to gcc. With NaNs and infinities: identical to gpucc's own loop.
- `process.c`: errno, signal mask, signals, environment, inherited files, four threads at once, a forked
  child, also pinned to one CPU.
- Fallbacks, output identical: switched off, no libraries, no device, under the threshold, too little free
  GPU memory (simulated by a huge reserve), over the budget, limited address space.
- Linking: by gcc with the library as object or shared, and without it (also `-pie`, `-no-pie`); gpucc
  finding the nest in an object made earlier; no library in a program without a candidate; every switch
  that must turn it off.
- `nearmiss.c`, 30 look-alikes not recognised; `guarded.c`, wrong types, overlap, `volatile`, short strides.
- PolyBench gemm, 2mm, 3mm (MEDIUM) and `loops.c`: on the GPU, identical to gcc.
- With `BASE_GPUCC`: `-fno-gpu-offload` gives the baseline compiler's objects. With `HOSTCXX`: the rewritten text
  compiled by gcc with `-Wall -Werror`.

gpucc's object bytes are not fully reproducible (the data section comes out in different orders), so "same
object" is tested as "of four compiles each way, some object is common to both".

## Limits and open questions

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
  takes the program down. The library asks HIP to return an error instead
  (`HIP_SKIP_ABORT_ON_GPU_ERROR`), but no GPU fault was provoked to test it: the machine is shared.
- **More threads than the program made**: once the GPU has started, calls that need a single-threaded
  process (`unshare(CLONE_NEWUSER)`) fail. File descriptor numbers handed out later are higher.
- **Not tested**: other AMD cards, `-static` (no static C library here), `-shared` with a program that has the
  library, a system that is really short of memory, gpucc's daemon mode.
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
