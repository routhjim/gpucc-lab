# GPU offload

When a program contains a matrix multiply or a time-stepped loop over arrays (a stencil, say), gpucc
compiles it so that the program can hand that work to an AMD GPU at run time. **On by default** for hosted builds. The program's own loop is
always still there and runs whenever the GPU is absent, busy, short of memory or not worth it. The
result is the same **bit for bit** either way. Two classes so far: matrix multiply, with kernels in the
library, and time loops over affine nests, with kernels generated from the source (section "Time-stepped
loops"); the survey below says what comes next. docs/gpu-offload-research.md is the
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

`gpucc a.o b.o -o prog` adds the library by itself. Objects may be linked by any compiler. Without the library they run their own loops; with it:

    gcc prog.o <dir>/libgpucc_offload.o -o prog -lm
    gcc prog.o -o prog -L<dir> -lgpucc_offload -Wl,-rpath,<dir> -lm

The library is linked statically (125 KB, most of it the helper described below), so the program needs no
file of gpucc's to start. The HIP library is looked for when the GPU is first worth starting: in
`GPUCC_OFFLOAD_ROCM_LIB` if set, else in the `$ROCM/lib` the library was built with, else on the loader's
search path. The kernels are built for the architectures in `GPU_ARCH` (default gfx1100); on others the
program runs its own loops, and so it does when the library was built without ROCm.

Environment of the compiled program:

| variable | meaning | default |
|---|---|---|
| `GPUCC_OFFLOAD=0` | never use the GPU | on |
| `GPUCC_OFFLOAD_VERBOSE` | 1: one line on stderr per call and why; 2: adds timings | 0 |
| `GPUCC_OFFLOAD_MIN` | send every multiply of at least this many steps (n·m·k), and every time loop of this many operations, to the GPU | cost model |
| `GPUCC_OFFLOAD_MIN_FIRST` | with `_MIN`: start the GPU once the multiplies that qualified add up to this | 1e8 |
| `GPUCC_OFFLOAD_WARM=1` | start the GPU when the program starts | off |
| `GPUCC_OFFLOAD_MAX_MB` | largest total size of the three matrices | 4096 |
| `GPUCC_OFFLOAD_RESERVE_MB` | GPU memory that must stay free | 2048 |
| `GPUCC_OFFLOAD_ROCM_LIB` | directory with the HIP and rocBLAS libraries (nothing else is tried) | |
| `GPUCC_OFFLOAD_PATIENCE_MS` | how long the GPU may take for an answer beyond ten times the estimate | 10000 |
| `GPUCC_OFFLOAD_MIN_CPUS` | the GPU is not started when the process may run on fewer CPUs than this | 1 |

Loop nests with a GPU kernel from a sidecar file (`-fgpu-kernels=`, docs/llm-gpu-kernels.md) use the same
library; their extra variables are at the top of `runtime/gpucc_offload.c`.

## The helper: what happens when the GPU fails

The program never touches the GPU itself. The run-time library carries a second executable, starts it from
memory (`memfd_create`, `execveat`) and lets that process hold the GPU.

The reason is what a GPU failure looks like from inside. On 2026-12-31 a faulty kernel of another program made
the driver reset this machine's card. The core dump of the process that caused it shows no error code
from any HIP call: a thread of the HSA runtime (`VMFaultHandler`) called `abort()`, while the main thread
was still spinning in `hsa_signal_wait`, which would never have returned. The names in that library suggest the same for
a process that is merely present at a reset ("HW Exception by GPU node"). HIP's `HIP_SKIP_ABORT_ON_GPU_ERROR`
applies to another layer. So a program with a GPU context can be ended by somebody else's mistake, even
long after its own work on the GPU. That is not acceptable for something nobody asked for.

With the helper, the abort ends the helper. The program notices (it looks every 50 ms while it waits), has
changed nothing of its own yet, runs its loop, and does not try the GPU again. An answer that does not come
within ten times the estimate plus 10 s counts as a failure too. Both are tested by simulation
(`GPUCC_OFFLOAD_TEST`): the helper aborts, or stops, at different points of the work. A real reset was not provoked.

- The arrays go straight from the program's memory into the helper's transfer buffers and back
  (`process_vm_writev`, `process_vm_readv`, 8 MB at a time while the previous piece is on its way to the card).
- Parts of a time loop that must run in order run in the program, when the helper asks for them.
- The helper is not a child of the program: no SIGCHLD, nothing for `wait()`. It holds none of the program's
  files, has its own session, writes no core file, ends when the program ends (within 0.1 s) or after 30 s
  without work, and is started again when needed.
- The program gets no threads, no new environment variables, no open files and no replaced functions.

**Start-up.** Normally 0.04 to 0.07 s for HIP. After the driver errors of that day every process on the machine
needed 1.1 s, blocked in the kernel in `open("/dev/kfd")`. A program cannot know this beforehand, so it waits
for the start at most a quarter of the time it expects to gain (0.2 s at least), then goes on with its own loop;
later calls find the helper ready.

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
measured constants (time loops: 0.05 ns an operation in double, 0.025 in float, plus 0.01 ns for every byte of arrays
that do not fit the inner caches; multiplies: the CPU loop at its best, 0.047 ns a step for float, 0.10 double, 0.054 int, 1.5 for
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

These were taken when the GPU still ran inside the program. With the helper process (one run each): gemm 0.18, 2mm
0.23, 3mm 0.30.

At LARGE these programs need 0.11 to 0.22 s on the CPU, about what a GPU start costs: little to gain.

**Compile time**: the searches for candidates take 0.7 and 6.5 ms on SQLite (2.7 MB preprocessed); the text is
copied to the host for the vectoriser anyway.

## Time-stepped loops

    for (t = 0; t < steps; t++) {
        for (i = 1; i < n - 1; i++) for (j = 1; j < m - 1; j++) B[i][j] = 0.2 * (A[i][j] + A[i][j-1] + ...);
        for (i = 1; i < n - 1; i++) for (j = 1; j < m - 1; j++) A[i][j] = B[i][j];
    }

`src/gpu_nest_rewrite.hpp`, a pass of its own over the preprocessed text, takes the whole time loop. The
arrays are copied to the GPU once, all steps run there, and the results come back once: that is what
makes it pay (docs/llm-gpu-kernels.md: one kernel call per sweep never did). PolyBench LARGE, seconds,
start-up included, one run each, on the final version with the helper process:

| | gcc -O3 | gpucc without | gpucc |
|---|---:|---:|---|
| jacobi-2d | 1.12 | 0.85 | 0.14 |
| heat-3d | 1.26 | 1.12 | 0.19 |
| fdtd-2d | 0.74 | 0.58 | 0.16 |
| adi | 6.93 | 6.27 | 1.31 |
| jacobi-1d (0.4 ms) | 0.0004 | 0.0003 | 0.0003 (not worth it) |

Whole processes around the break-even (jacobi-2d n = 500, 650, 800; heat-3d 60, 80; adi 250, 400): no size at
which the default was slower beyond the noise; heat-3d gains from n = 80 on (0.23 to 0.13 s).

Rodinia, the program's own figure for the computation, output files identical to gcc's and to gpucc's without
offload: hotspot3D (512 x 512 x 8, 100
steps) 0.37 s with gcc -O3, 0.63 without offload, 0.13 with; srad_v1 (100 steps) at 502 x 458 0.16, 0.25 and 0.15, at
2048 x 2048 5.0, 9.9 and 2.7 (one run each; the CPU times of the last vary by half between runs).

**What is taken.** Steps: `for` that counts up by 1, `do ... while` and `while` with a condition over scalars. In a step,
in any number:

- *Loop nests*, with bounds made of integer scalars, counting up or down by 1. In them: assignments (all
  operators), temporaries, `if` / `else`, `?:`, `&&`, `||`, `continue`, inner loops that end early, `+ - * / %`, bit operations,
  shifts by constants, casts, `fabs`, `sqrt`. Elements are 8- to 64-bit integers, `float` or `double`; arrays have constant
  dimensions (typedefs included), are pointers to rows, or are flat (`a[(i-1)*n + j]`, `a[z*n*n + y*n + x]`).
  Counters may be 32-bit unsigned or `size_t`.
- *Calls* of functions of the same file: void functions, whose bodies are put in place (with the nests they hold),
  and functions that are one `return`.
- *Sums of integers*, and *minima and maxima* (`if (x > m) m = x;`) of anything, over a whole nest.
- *Parts that must run in order*, if they only read arrays: a floating-point sum, say. They run on the CPU, on a copy
  the GPU sends back for them, and what they compute goes to the next nest. Order and result are the source's.
- *A pointer swap*, `tmp = a; a = b; b = tmp;`, behind all nests.

**What is not** (the report says which, `-fgpu-offload-report`): other calls, stores through other arrays
(`a[ix[i]] = ...`), scalars that carry a value from one iteration to a later one, `volatile`, plain `char`, structs, variable-length arrays, `break` out of a parallel loop,
a `return` inside. Also a loop that walks an array afresh at every step (`y[j] += A[t][j] * x[t]`): that is a single pass over
the data and never pays. A program with only such loops gets neither kernels nor library.

Rodinia's *hotspot* is refused, and has to be: its `delta` is only set for cells on the border, and the cells beside
them in the same block add whatever an earlier cell left in it. In ten steps on 256 x 256, 107,550 cells used
the value of an earlier cell of their block and 35,850 one of an earlier block (counted with an instrumented copy).
Blocks computed at the same time would give other numbers. (It is also C++, which gpucc does not compile.)

**The proof.** A loop over x may run in parallel when any two accesses to one array, at least one a store, are
apart whenever x differs: some subscript position holds x + c in both with the same c, or holds constants that
differ. Scalars set in the nest must be set before they are used, on every path of an iteration, and must not be needed
after the loop. The pass takes up to three loops from the outside in; what is inside them runs in order within
one GPU thread, so that recurrences along a row are fine (adi). seidel-2d fails this test and runs as wavefronts (below).

**Accesses.** Those that surely happen (no condition, subscript known) define the memory that is copied, and the
generated code checks beforehand that they stay inside their dimension. All others are checked by the kernel at the
moment they happen: an access outside the copied memory is not made. Then, as after a division by zero or a
conversion that does not fit, the GPU's result is dropped, the program's own loop does the work, and this
loop is not tried again. So a neighbour that does not exist (`i > 0 ? a[i-1] : 0`) is not read on the GPU either, and no
kernel can cause a page fault on the device by itself. The library checks that no stored array overlaps another.

**The kernels** contain the statements word for word, one thread per iteration, compiled by the ROCm clang when
gpucc compiles the file, with contraction off, and stored in the object as a constant (about 10 KB for two
nests). A file with such a loop takes about 0.1 s longer to compile (0.20 against 0.10 s for jacobi-2d), half of it
the ROCm compiler; others pay for the search only (6.5 ms on SQLite). gpucc finds that compiler beside the HIP library it runs on, or at
`GPUCC_OFFLOAD_CLANG`; the architecture is that of the compiling machine's GPU, or `GPUCC_OFFLOAD_ARCH` (a list).
**Without a ROCm compiler gpucc works as before: the loops stay on the CPU and the report says so.** On a GPU of
another architecture the program runs its own loops.

**Same results.** The element is computed by the source's own expression. Division is correctly rounded on
this GPU (12,600 pairs of random bit patterns in the tests); the square root is corrected to that (12,600 as well).
A largest or smallest value that is a zero whose sign depends on the order is left to the loop. The other rules are those above: any stored
NaN, or an unusual floating-point mode, and the program's own loop does the work. Only the elements the nests store
are written back (stores under a condition: only what changed); `nest.c` has the others on read-only pages.

**Cost when the GPU is not used.** The test is a function of its own, so that it takes no registers from the loop;
it gets its values as plain arguments (arrays of them, as in an earlier version, made gpucc keep the function's floating-point variables in memory: seidel-2d's own loop took 21 s instead of 13);
the loop itself is untouched. Vectorised stencils run at the same speed as without the feature; hotspot3D, whose loop
is not vectorised, was 4% slower (0.570 against 0.550 s; 9% with the test in place).

What the declarations say is read from the text as a guess, and the generated test makes the compiler verify
it (`_Generic`, `sizeof`). `volatile` is the exception, since gpucc's `_Generic` does not see it: the pass looks up the
declaration in scope and refuses.

Tests: `nest.c` (51 functions whose loops must be taken, by name, look-alikes that must not, all fallbacks) and `fuzz_nest.py`, random time loops with all of the
above and, for half of them, triangles, factorisation steps and nests by themselves; many are not parallel. An earlier version of the pass was run with its dependence test broken on
purpose, in two ways: the fuzzer reported 5 of 5 programs.

## Triangles, factorisations, nests by themselves

The same pass (`src/gpu_nest_rewrite.hpp`) also takes:

- **Bounds that change with the step or with an outer counter** (`for (i = k + 1; ...)`, `for (j = 0; j <= i; ...)`): LU and
  Cholesky step by step, trmm, symm, Crout as in Rodinia's lud. The start and count of every kernel follow the step; a
  triangle is launched as the box around it, and threads outside end at once. Two accesses are also apart when their ranges are
  (`j > k` against `k`).
- **A row and a column that everybody reads and the step also stores to** (`path[i][k]`, `path[k][j]` in
  Floyd-Warshall). They keep their values during the step unless there is a negative cycle. The kernel compares each
  such store with what was there; the first that changes something ends the attempt, and the program's own loop runs.
- **A nest by itself**, without steps, when no array has as many counters in its subscripts as there are loops: much work
  for every byte copied. syrk, syr2k, covariance, all pairs of bodies. Where the loop inside the parallel one is
  `for (k) { t = ...; for (j) ... }`, the loops over j become a second parallel loop.
- **Factorisations written row by row** (PolyBench's lu, ludcmp, cholesky). Hardly anything in that form can run in parallel,
  since a row depends on itself. Recognised literally, with its few spellings, it is replaced (for the GPU only) by the form
  that goes step by step over k. Every element gets the same operations on the same operands in the same order, so
  every bit is the same.
- **Single stores between nests** (`b[0] = 0;`).

Loop bounds and dimensions may be constants of an `enum`. Arrays that hang on a structure may be written out in the loop
(next section). Small pointers (`docs/ptr32.md`) in the structure make no difference: the loop sees the full address. `small.c` tests both in one program.

PolyBench LARGE, seconds, the program's own figure, one run each, start-up included:

| | gpucc, GPU off | gpucc | |
|---|---:|---:|---:|
| floyd-warshall | 2.62 | 0.28 | 9.2x |
| lu | 1.12 | 0.20 | 5.7x |
| ludcmp | 1.15 | 0.21 | 5.4x |
| cholesky | 0.84 | 0.19 | 4.4x |
| syr2k | 0.71 | 0.15 | 4.7x |
| syrk | 0.34 | 0.13 | 2.7x |
| symm, trmm, covariance, correlation, gramschmidt | 0.05 - 0.19 | the same | stay on the CPU |

With everything forced onto the GPU and arrays printed in full (`%a`), all 30 programs give the bits of gcc -O1 at LARGE; 19
of them ran on the GPU. `scripts/suites/` used to link with gcc, so that its results before this class
say nothing about offload; it now links objects with offload in them with gpucc.

All 30 programs were run both ways after the last change of the estimates, or had no candidate: none is slower with the GPU
allowed, beyond the noise. Before that change four were (correlation 0.59 against 0.14 s, symm 0.35 against 0.16).

Rodinia's C programs at the suite's sizes, one run each way: hotspot3D 0.14 s with the GPU against 0.67 without, srad_v1 0.16
against 0.26 (the programs' own figures). The other programs do not gain; their differences are within the noise. Rodinia's lud, blocked by
16, stays on the CPU: of its loops only the 16x16 diagonal is a candidate. myocyte crashes either way; it reads an
uninitialised variable (`docs/suites-amd.md`, 9.3).

**Every access is checked** against the memory that was copied, also those that the proof says are inside. In a sequential
inner loop one check does for all iterations of an access that surely happens and is linear in the loop's counter: the kernel works out the
first and the last place in front of the loop, from the same subscripts and variables as the loop's body, and both have to be inside
and as far apart as the stride says (so that nothing wrapped around in between). Otherwise the loop does not run. Everything else is
checked at the access. In adi the steps take 1173 ms this way, 1181 without any check and 1391 with a check at every access (one
run each). For kernels with one thread a point the check at the access stays; what it costs there is not clearly above the noise of single runs (jacobi-2d 47 ms without, 52 to 54 with). `ends.cpp` tests the
checks on the CPU. The reason is a mistake that was made
here: a counter declared twice in a generated kernel, so that an uninitialised value became an index. The test saw a wrong
number. On this hardware it might as well have been a page fault, which can end in a reset of the card. The kernels are
also compiled with use of uninitialised variables as an error.

## Members of structures

`g->b[i * g->w + j]`, `s.in->d[i]`, `G.x[i][j]`, and bounds like `i < g->n`. The structure's definition has to be in the file, and the
loop may do nothing else with `g`. Each path gets a name of its own before the loop is parsed; the rest of the pass does not know about it.
The generated test checks types with the real path (`_Generic`, `sizeof`), and two more things:

- **Nobody changes the pointer.** The nest sees one value of `g->b` and `g->n` from start to end. The address and size of every pointer and
  value on the paths go to the test, and no range that is stored to may touch them. That is a test of addresses, not an argument about types, so
  it also holds for stores of bytes, with `-fno-strict-aliasing`, and for small pointers.
- **No pointer is followed that the program would not follow.** `g->b` is read in front of the loop only if the loop's own
  header looks at `g` first, or after the test has found that the loops around some certain access run at least once. Otherwise
  the loop is not taken.

Fields of array elements (`p[i].x`), pointers to rows (`double **`) and members the loop changes are refused.

What it brings in real programs: next to nothing so far. In Rodinia, MultiSource, x264 and zstd (1810 files that could be preprocessed) the pass took 10 loops before and takes 11 now; the
new one is small (`floor1_look` in oggenc). What keeps the hot loops of these programs on the CPU is something else: rows
reached through a pointer each (kmeans, leukocyte), functions of several statements (kmeans), fields of array elements and `exp`, whose last bit
has to be the C library's (lavaMD).

The pre-check that looks at every loop without parsing knows what the pass always refuses; SQLite costs 10 ms (7 before), 33 files of x264 117 ms (101).

## Rows through pointers: looked at, not built

kmeans (Rodinia) reaches its points through `float **` and searches the nearest centre in functions of several statements. Before writing
that class its best case was measured, with flat arrays that the pass takes already: 15 to 20 ms a round (copying the 67 MB of points 10 to
12, the search 1.5, results 3.5), plus about 10 ms that have to run in order on the CPU. Now a round takes 53 ms with gpucc and 27 ms with
gcc -O3. The points would go to the GPU in every round, because the loop calls functions of another file. So the GPU would end about where gcc is without it. A count
of such nests in the other programs found one more that runs for long, mafft: 4950 alignments of 1 ms each, whose waves
would cost more to launch than to compute. The class would serve one program, so it was not built.

## Wavefronts

In a Gauss-Seidel sweep or a table of dynamic programming every element depends on neighbours that were stored a moment ago;
no loop is parallel. When nothing else works, the pass looks for small factors such that the points with the same sum, say
`4*t + 2*i + j` for seidel-2d and `j - i` for nussinov, do not touch each other's elements, and that of two points which do
touch the same element the one that comes first in the program has the smaller sum. The sums then run one after the
other, the points of one in parallel. Conditions: each store is to the element of its own point (counter plus constant in each
dimension), at most one loop around that is in no subscript, and every other access is at a known distance or on a known side. A mirrored
or looked-up neighbour, or a sum in order, is refused. The operations of each element and their operands are the same,
and so is every bit.

Two things came with it and help other kernels as well. An element that an inner loop stores to again and again stays in a register
for the loop, and the loop is unrolled, so that several loads are under way at once (steps of nussinov 1062 -> 196 ms, correlation 476 -> 112,
trmm 146 -> 113; one run each). And conditions on counters alone (`if (i + 1 < n && i < j - 1)`) count as bounds when the
pass works out which memory to copy. Plain `char` is accepted, if it is signed as in the kernels.

## What comes back

Every store of a nest gives a box of its own: all places it can have, from its own subscripts and the loops around it, whatever
condition it is under. No store stands for another one. The first version of the triangular class let a conditional store
be represented by a certain one to the same element in a deeper loop (`if (c) x[i][j] = ...; for (k = i + 1; k < j; k++) x[i][j] += ...`);
where that loop had nothing to do, the conditional store was lost. `stores.c` has the cases and `fuzz_nest.py` makes
them at random (it finds the old fault in 2 of 8 programs). Of a box whose stores may not all happen, only elements that changed on the GPU
are written, and a store outside the copied memory ends the attempt.

## Survey: which computations are worth it

State of 2027-01-01. The unit is a **computation** and the **phase** it lives in: consecutive computations on the same arrays, copied in once and
out once. `scripts/suites/gpu_survey.py` measures, `scripts/gpushape/` holds the rest: the catalogue (`kinds.*`), the labels, the features, the recognisers.

### A. Kinds, and what makes them win

One core (gcc -O3 -march=znver4) against the GPU, 4 million `double` unless noted, one run on the core, best of three on the GPU, results identical in all 14:

| kind | items x rounds | core ms | kernels ms | with copies and a start: does it pay? |
|---|---|---:|---:|---|
| map, light (`a*x+y`) | 4M x 1 | 3.7 | 0.15 | never: copying takes longer than computing |
| map, heavy (100 operations) | 4M x 1 | 16.6 | 1.8 | hardly |
| stencil, one round | 4M x 1 | 2.6 | 0.14 | never |
| stencil, 100 rounds | 4M x 100 | 253 | 5.0 | yes |
| matrix times vector | 4096 x 1024 | 2.6 | 0.09 | never alone, yes in rounds |
| all pairs | 16384 x 16384 | 67 | 10.6 | from about twice this size |
| gather, one round; 50 rounds | 4M | 14; 760 | 0.25; 9.1 | no; yes |
| sparse rows, 100 rounds | 262144 x 16 | 1601 | 21 | yes, strongly |
| search in a large table | 4M x 22 steps | 1040 | 4.2 | yes, strongly |
| independent trials (integer generator) | 4M x 200 | 258 | 10.8 | yes: nothing to copy in |
| escape time (uneven items) | 4M x up to 1000 | 2380 | 59 | yes |
| wavefronts | 2048 x 4096 | 60 | 13.7 | 3.3 microseconds a front: only fronts of thousands |
| one chain of additions in order | 262144 | 0.17 | 7.8 | never: one GPU thread is 46 times slower |

The rule behind the table: with W the core's time for the phase and B the bytes that go in or out, it pays when W > 0.085 s (start, once) + 0.12 ns x B + 3 to 10
microseconds a kernel. So a phase needs rounds on the same data, or items with much work of their own. Irregular *reading* is no obstacle, it is where
the GPU is furthest ahead. What kills it: results that depend on the order of floating-point additions across items, `exp`, `atan`, `sin` (the C library's last bit), and small data.

### Where the time is

207 real programs (LLVM MultiSource and SingleSource, Rodinia's C programs, the lattice-Boltzmann kernel; without PolyBench and TSVC), gcc -O3, one run each: 142.7 s together, 98 of them over 0.2 s.
The phases that could move, and the seconds that would save. **Measured**: IRSmk, hotspot3D. The others are estimates from table A, for an ideal implementation; bmm, lbm, dt and IRSmk
are counted against gpucc's own code, the rest against gcc -O3 (so lbm can save more than gcc needs: gpucc takes 2.1 s).

| program | s | phase | what is in the way | saves, s |
|---|---:|---|---|---:|
| heartwall | 11.3 | 51 tracked points a frame, each a chain of 2-D convolutions and sums in order | 40 loops in one function, structure of pointers, frame reading between | 9.5 |
| mafft | 9.1 | 4950 alignments of independent pairs, each a dynamic program | needs effects of ten functions, static buffers made private, 1 MB an item | 6.8 |
| IRSmk | 3.9 | 27-point stencil, 5000 rounds | rounds are in the caller, in another file; 29 arrays (12 allowed) | 1.9 |
| lbm | 1.4 | collision and streaming, rounds | rounds in the caller, pointer swap, `memcpy` | 1.9 |
| perlin | 1.3 | heavy map, then one sum in order | the sum must run on the CPU over the map's results | 1.0 |
| hotspot3D | 1.7 | stencil, 100 rounds | nothing, done | 0.85 |
| AMGmk | 2.8 | sparse rows, rounds | rounds in the caller, in another file (its Gauss-Seidel part stays) | 0.5 |
| NPB is | 3.2 | histogram, 10 rounds | integer counters at looked-up places | 0.4 |
| ffbench | 0.6 | FFT | butterflies with a stride that changes | 0.4 |
| lud | 0.6 | blocked LU | calls a block | 0.35 |
| dt, mandel-2 | 1.1 | map in rounds; escape time | 2048 items only; `complex` and printing | 0.4 |
| srad, srad_v1, leukocyte's first part | | stencils, items | small | 0.3 |
| SciMark, oourafft, himeno, matrix | | SOR, sparse, LU, FFT, stencil | data of a few KB; SciMark runs for a fixed time anyway | 0 |
| **together** | **142.7** | | | **24.3 (17%)** |

- Two programs hold two thirds of it (16.3 s), and they are the hardest. Without them 8 s in 13 programs remain, 6% of the time.
- **Another 9 s are shut off by the C library's last bit**: leukocyte (`atan`, 5.9 s), almabench (`sin`, `cos`, 2), lavaMD (`exp`, 1.4).
- **Start-up is not the lever here**: if it cost nothing, the programs above would gain 0.085 s each, 1.3 s together (programs that only then become worth it are not counted).
- PolyBench at LARGE, 73 s, is another matter: the 12 programs gpucc already moves save about 26 s by the tables above. But that is the suite this was built on.

### One phase by hand: IRSmk, end to end

The program unchanged but for the phase (27 coefficient arrays, x and b copied in, 5000 rounds, b copied back), HIP inside the process, whole process, three runs, every bit of b equal:

| gcc -O3 | gpucc | phase on the GPU | of this |
|---|---|---|---|
| 3.81 3.82 3.67 s | 2.03 2.01 2.03 s | 0.144 0.142 0.143 s | HIP 27 ms, copies 33, all 5000 rounds 41 |

14 times faster than gpucc's best CPU code, on a grid of only 25 x 25 x 25. Nothing in it is new to the offload but where the rounds are: in `main`, around a call into another file.

### B, C. The shape of a function, and a first recogniser

`features.py` computes 26 numbers for a function from clang's syntax tree, names and text left out: loops, depth, rounds around and loops inside the best loop to spread over threads; values
one iteration hands to the next; arrays written, subscripts through arrays, neighbours; sums and their type; operations (loops count ten times), divisions, branches, memory; calls by effect
(unknown, writes memory, C library function without exact counterpart, recursion); exits. gpucc would take the same facts from its own tree.

The 150 functions with the most time were labelled by reading (`labels.py`): 26 exportable, 5 more but for the C library, 108 not, 11 parts of a caller's phase (left out). One reader, mostly from
shortened sources. The tree is asked only about programs it was not trained on. **The rules were written after the labels were known, on the same functions: their figures are what they
can express, not what they would find elsewhere.** "Seconds" counts the savings above.

| | found of 26 | missed | proposed wrongly | seconds of 24.3 |
|---|---:|---:|---:|---:|
| today's matcher | 5 | 21 | 0 | 1.1 |
| static rules | 19 | 7 | 18 | 15.0 |
| trained tree, depth 3 | 18 | 8 | 35 | 19.5 |

- Of today's five, two (bmm, dt) are refused at run time, rightly. What it really saves here is hotspot3D and srad.
- **The model finds nothing that no rule expresses.** It alone proposes G__align11 (mafft), lbm and SciMark's LU. The last two are missing facts: what `memcpy` writes, and a `return` in the outer loop of a pivot
  search. G__align11 it hits for the wrong reason (its best loop is a trivial one). 26 positives are too few for a model, and it proposes twice as much that is wrong.
- A wrong proposal costs compile time only: 18 functions, for instance Gauss-Seidel over sparse rows and Reed-Solomon tables of 255 entries; the proof or the run-time estimate has to turn them down.

### What follows

The recogniser is not what is missing; proving and moving whole phases is. The smallest form that covers most of what is not out of reach: **for every function its effects (which parameter's memory it reads and writes, which
ranges, as functions of its arguments), and a phase as a list of such computations with the loop around it, also across calls and files of one program.** It opens IRSmk, lbm, AMGmk and lud, about 4.7 s here, and is the
first step to heartwall (9.5) and mafft (6.8). Across files it needs a decision when linking, or a run-time form: the callee reports its computation to the library, which keeps the arrays on the GPU until somebody else needs
them; that is only safe if every other access is known, so the first is preferred.

### Data for a learned recogniser

26 positives by one reader and a tree of three questions showed nothing about learning. `scripts/gpudata/` builds a set where labels are facts, and keeps two of them apart:

- **PORTED**: somebody moved it. `fetch.sh` takes 99 repositories (`sources.txt`: collections, proxy applications, courses, libraries with a CPU and a GPU side; 15 ordinary C programs) at
  one commit each, source and licence files only, nothing of them is run. `extract.py` parses them. A function counts as moved if its loops carry an OpenMP target or OpenACC directive (removed from
  the text), or if a CUDA, HIP or OpenCL kernel of the same program shares most of its text, or if the suite has both versions. The rest of the same programs stayed on the CPU.
  Duplicates (80% of the 5-token pieces) are merged across sources; the split is by program family; Rodinia and PolyBench, also their copies inside other collections, are test only.
- **MEASURED**: `measure.py`, for a unit = function + data that grow with n + the same work cut into items. *Legal*: on three inputs and two sizes the items give the function's bits forward, backward, shuffled and in
  lanes, and no item touches what another one of the step writes (every load and store is looked up). Evidence, not proof. *Worth it*: function with gcc -O3 against copies and kernels, sizes doubled up to 0.6 s or 192 MB, same bits.
  Before the GPU every size runs on the CPU with index, address and overflow checks; there it runs with index checks and a step limit before it is timed.

The units come from a local language model (`gen.py`): half around real functions, which go in as they stand (none of the held-out part), a tenth from an idea in two or three sentences of ours (`ideas.txt`, for code without a usable
licence; counted as generated), the rest from a plan of 40 kinds and 20 look-alikes. What the plan hopes for is never a label. `units.sh start|stop|status` runs both halves as user units; a GPU fault in the kernel log stops them.

State of 2027-01-01, functions without duplicates:

| | moved | of these permissive or public domain | stayed | ordinary programs |
|---|---:|---:|---:|---:|
| training, 458 families with moved functions | 1764 | 1586 | 15360 | 7721 |
| test (Rodinia, PolyBench) | 98 | 98 | 669 | 17 |

What is wrong with PORTED: 469 of the 1764 are small conformance tests and course examples; "stayed" includes functions nobody thought about; HeCBench alone gives 736, and most files there have no licence notice of their own, only that of the
collection. 4300 of 6300 kernels have no CPU version beside them.

A first look (`probe.py`, permissive part, families never split): chance is an average precision of 0.11 over unseen families. The number of loops gives 0.17, boosted trees on 30 counts 0.42, a linear model on pairs of syntax-tree nodes 0.54.
On the test part (chance 0.13) the trees went 0.42, 0.46, 0.47, 0.54, 0.56 with 74, 147, 430, 786 and 1579 moved functions: there is a signal, and it still grew with the data. That one look at the held-out part was taken
before it was decided to keep it closed until the rules are fixed; only these totals were seen, nothing was tuned on them. A braces-only remainder of the removed directives had raised the linear model to 0.60; such traces are now skipped.

**First use: compile-time rules.** `facts.py` puts every moved training function back among its program's macros, types and helpers, derives what a compiler could check, and asks the recogniser itself (`tests/hip/offload/survey_filter.cpp`), once as
the code stands and once with rounds put around the loop, which shows whether the *proof* would go through. `rules.py` counts. 1730 functions in 463 programs (34 were not found again); 742 in 130 without HeCBench and OpenMP_VV, which are in brackets:

| kind | functions | programs | taken today | proof goes through | main reason against it |
|---|---:|---:|---:|---:|---|
| light map | 1013 (381) | 303 (88) | 9 (4) | 243 (80) | calls: effects of a function in the same file |
| work grows faster than the data | 254 (106) | 147 (37) | 14 (10) | 23 (18) | the same (C library's last bit) |
| only a sum, minimum or maximum | 165 (66) | 85 (35) | 0 | 1 (0) | floats added in order |
| stencil | 158 (105) | 59 (20) | 4 (4) | 26 (24) | other places of the same array (structures and templates) |
| sparse or gather | 53 (27) | 27 (8) | 0 | 0 | members of structures |
| scatter | 52 (34) | 23 (11) | 0 | 0 | writes at looked-up places |
| heavy items | 23 (14) | 15 (7) | 0 | 0 | calls (types lost) |
| histogram | 12 (9) | 9 (6) | 0 | 0 | adds at looked-up places |
| **all** | **1730 (742)** | **463 (130)** | **27 (18), 13 (7) programs** | **293 (122), 63 (23) programs** | |

*Allowed* (has to be proved). Programs with at least one provable function, each ability added to those above it:

| ability | programs | needs |
|---|---:|---|
| today | 63 | |
| calls of functions of the same file with more than one expression | 155 | effects of each function: what it reads and writes through which parameter |
| structures, vectors and templates as element types | 201 | types from the compiler proper, not from the text |
| `exp`, `sin`, `pow` .. with the C library's last bit | 236 | functions of our own that give the same bits on both sides |
| sums of floats in order | 265 | terms computed on the GPU, added up on the CPU |
| loops refused without a reason (conditions, private arrays, inner bounds) | 289 | read case by case |
| calls into other files | 310 | the same effects, written into the object and joined by the link step |

Without the two large collections the order changes: 23, then structures and templates 53, sums in order 67, calls in the same file 78, calls without a visible body 83, looked-up writes 88. The first places are few programs apart, and a
function of 85 (50) could not be judged because a type was lost when it was lifted out of its file.

*Worth it* (depends on the size, tested at run time: work, bytes moved, start-up). What is known before: 532 of the 1730 have rounds around the loop or work that grows faster than the data. 460 in 167 programs have rounds only through a caller that
loops over the call; for them the arrays must stay on the GPU across calls. The rest are single passes, mostly light maps, which never pay alone: people moved them because the data were there already.

*Model against rules*, moved or stayed, families never split, a fifth of those that stayed: the six abilities propose 1662 functions, 969 of them moved (310 programs); boosted trees on the same facts, as many proposals, 1110 (346). Without the
two collections 385 (89) against 474 (87). The model proves nothing: of the 394 that only it finds, most are refused for a good reason or could not be judged. What it knows better is which *allowed* loops are not worth a try, and that can be said as rules:

- a light map or sum, one loop deep, one pass, no caller that loops: leave it. Drops 329 of 693 stayed functions, and 254 of 969 moved ones.
- two loops deep or more, something stored, more than four operations: try it first. 247 moved against 29 stayed (of a fifth, so about 145).

"Moved" is somebody's decision, no measurement; the timed units have to confirm both.

### Start-up, measured

85 ms from the start of HIP to the first usable state: loading the library 12, `hipInit` 29, two 8 MB transfer buffers 6.5, the first stream 26, the second 12. Limiting the hardware queues changes nothing. The
layer below (HSA) gets to a queue, 64 MB on the card and 16 MB of pinned memory in 48. Cheapest step: answer after the first stream and make the second behind it (about 12 ms). The 8 GB limit on a process's data
(`ulimit -d`) does not stop the GPU from being used: jacobi-2d ran there under it, 0.16 s.

### PolyBench and single loops (2026-12-31)

PolyBench LARGE, seconds with gpucc's own code (one run), against at least 0.1 s for a start plus copies.
The cost model counts copies at 8 GB/s, while one core runs saxpy over memory at 45 GB/s
(docs/llm-gpu-kernels.md: 600 MB in 13.3 ms): a nest that touches its data once or twice can never win,
whatever the GPU does.

| nests | CPU time | could it pay? |
|---|---|---|
| time-stepped stencils: jacobi-2d 0.82, heat-3d 1.07, fdtd-2d 0.69, adi 6.7 | high | **done**, see above. Rodinia's hotspot3D and srad_v1 and the stencil of loops.c too; hotspot cannot (above) |
| seidel-2d 13.0 | highest | **done**, as wavefronts: 13.0 -> 0.34 |
| floyd-warshall 2.7; lu 1.05, ludcmp 1.14, cholesky 0.79; syr2k 0.74, syrk 0.31 | high | **done**, section above |
| gramschmidt 0.19, symm 0.15, covariance and correlation 0.12, trmm 0.04 | medium | taken where the size makes it pay, not at LARGE |
| nussinov 1.18 (integers) | high | **done**, as wavefronts: 1.2 -> 0.30 |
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
8. Nothing speaks against starting the helper: `/dev/kfd` is accessible, address space and file size are
   not limited, there is no seccomp sandbox. A failed start is remembered.
9. Copy in, compute, check for NaNs, copy to a host staging buffer, and only then write the elements the
   loop would have written. A failure at any step leaves C as it was, and the GPU is not asked again.

A launch does at most 2^34 steps (some 60 ms), so that a card that also draws the desktop keeps
answering. Buffers over 256 MB are given back after each call.

errno is kept. A forked child runs its own loops.

## Tests

`tests/hip/offload/run.sh` (part of `tests/hip/regress.sh`). "Identical" means byte for byte.

- `rt_exact.c`: the kernels alone, 4 types × 4 transpose combinations × 4 scalar positions × 5 ways to start,
  on ordinary values, exponents spread over the range, and denormals: 2560 multiplies identical to the
  loop, again when cut into many launches; NaN results refused and C untouched; changed MXCSR refused.
- `forms.c`, 25 loop forms, and `exact.c`, 24 groupings and types on three kinds of data: all on the GPU, all
  identical to gcc. With NaNs and infinities: identical to gpucc's own loop.
- `process.c`: errno, signal mask, signals, environment, inherited files, four threads at once, a forked
  child, also pinned to one CPU.
- The helper aborts or stops at different moments: ten runs, right output every time; no helper left behind.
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
- **Not tested**: a real GPU fault or reset (see "The helper"), other AMD cards, `-static` (no static C library here), `-shared` with a program that has the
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
- **Keeping data on the device** is the general next step for matmul chains too (3mm copies E and F
  back and then up again): a small cache keyed by host address with invalidation is unsafe without
  knowing who writes the host copy, so it needs compiler help (the nests are adjacent in the same
  function) rather than a run-time trick.
