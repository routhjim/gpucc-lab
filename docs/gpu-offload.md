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

## Survey: where else could it pay?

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
