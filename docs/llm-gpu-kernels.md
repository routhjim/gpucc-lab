# GPU kernels written by a language model: `-fgpu-kernels`

An experiment, run on 2026-12-30/31. `-fgpu-offload` (docs/gpu-offload.md) moves matrix-multiply
loop nests to the GPU by calling a library. Stencils, relaxation sweeps and other data-parallel
nests have no library call: they need a GPU kernel of their own, and gpucc cannot generate one
(its back end emits x86 only). A language model can write that kernel. The questions here: can
what it writes be **verified by machine**, and does running it **pay once the copies are
counted**?

The principle is the one of docs/llm-rewrite.md: **the model proposes, the compiler and tests
verify.** The original nest is always kept as the fallback, nothing the model says changes a
program unverified, and a claim the code does not guarantee becomes a run-time guard or a
rejection. The model was Claude (claude-fable-5-2), answering each prompt from the prompt file
the tool wrote, with at most three attempts and only the tool's rejection text as feedback. No
network, no model server.

Machine: RX 7900 XTX (24 GB), Ryzen 9 8945HX (Zen 4), gcc 16.2.1, ROCm 7.10 clang, gpucc from
branch `llmg`. The timings were taken with the compiler at base hip-port 36a772a, before the
integrated optimizer branch was merged: the `gpucc` and `gpucc -fvectorize` columns are that
compiler's code, the GPU columns do not depend on it. The verification was run again after the
merge (a1a30f4). The machine was shared with eight other agents the whole time (compiles on the
same GPU, test suites on the same CPUs): times are minima of 5 rounds and still only good to
roughly 10-20%.

## Conclusion first

**Can a model-written kernel be verified?** For these loop classes, yes, and more strictly than
the matmul offload: because a stencil kernel computes each element with the source's own
expression, the check is *bit for bit*, not "to rounding". All 22 accepted kernels (10
functions, 6 of them in a time-loop and a per-sweep variant) reproduce the original nest
exactly on 405 (case, data set) pairs including NaN, infinities and denormals; 18 planted wrong
kernels and wrong declarations were all rejected; the two true sequential dependences in the
set (seidel-2d, prefix_sum) got the answer "none" from the model, and kernels planted for them
were rejected. What is verified is the kernel **for the configurations and cases that were
run**; the list under "Soundness" says what is not covered.

**Does it pay once the copies are counted?** It depends entirely on the loop class:

| loop class | examples | result | worth a normal feature? |
|---|---|---|---|
| time-stepped stencil or relaxation with the time loop in the same function | jacobi-1d/2d, heat-3d, fdtd-2d, adi, hotspot3D | 3.3x to 9.2x faster than the best CPU build at the largest sizes measured (3.9x to 15x over gcc -O3); crossover between about 5·10^5 and 4·10^7 element updates per call | **yes** |
| compute-dense single nest (much work per byte moved) | nbody, lattice-Boltzmann step | 8.2x and 3.2x over the best CPU build at the largest sizes; crossover between 1024 and 4096 bodies, at 32^3 cells | **yes**, with a measured threshold |
| one cheap sweep per call | loops.c stencil, saxpy, every per-sweep variant of the PolyBench stencils | slower than the CPU at every size: 2.4x to 13x behind the best CPU build at the largest (hotspot3D's per-sweep variant is the exception: it wins from 256 x 256 x 8) | **no**, unless the data can stay on the device between calls, which needs the caller's loop |
| true sequential dependence | seidel-2d, prefix_sum | no kernel | no |

**Recommendation.** Turn the time-loop class into a normal opt-in feature (`-fgpu-kernels`),
with three things done first: (1) the written sub-range declaration, which removes the
compare-and-store pass that currently doubles the steady time; (2) thresholds from measurement
instead of the model's guess; (3) a harness description that does not have to be written by
hand for every function (here the experimenter wrote twelve; for PolyBench-like code a
generator from the signature is realistic, for functions like srad's `main` it is not). The
verification harness is the valuable part, as in docs/llm-rewrite.md, and it is what would let
a weaker model be tried safely (`llmgk.py ask --endpoint` exists; no other model was run).
One more condition is outside this work: a HIP runtime that hangs instead of failing cannot be
turned into a fallback. A program pinned to one CPU hung in HIP start-up every time (matmul path
included) until the run-time library got a guard against the race behind it; whether other
hangs remain is not known.
A compiler-side generator for the plain Jacobi shape would cover jacobi-1d/2d, heat-3d and
fdtd-2d without a model; adi (recurrences kept sequential inside a thread), hotspot3D (a
`do`-`while` with pointer swapping, where the result array depends on the parity of the step
count) and the lattice-Boltzmann step (tables, a per-cell gather) are where a model earns its
place.

## What was built

    source.c ──► llmgk.py prompts ──► one prompt per function: rules, the function with its loops
                                       numbered, how the proposal will be tested
                 model (offline)  ──► replies/<function>.N.txt: kernels (HIP C++), arrays with
                                       extent and direction, scalars, guard, final counter values
             ──► llmgk.py check   ──► ROCm clang compiles the kernel · instrumented original under
                                       AddressSanitizer · GPU against original, bit for bit ·
                                       overlap · three runs · gpucc build · three fallbacks
                                  ──► source.c.gpucc-hints   section [gpu-kernels] + gk_<id>.so
    gpucc -fgpu-kernels=source.c.gpucc-hints   wraps the nest (only if the function still hashes
                                                to the recorded value)
    program ──► gpucc_rt_kernel() in libgpucc_offload: guard, copy in, kernel, copy out; or "no"

| piece | where | size |
|---|---|---|
| compile-time rewrite | `src/gpu_kernel_rewrite.hpp` (host C++, no GPU dependency), hook in `src/frontend.cu`, flags in `src/main.cu` | 280 + 50 + 20 lines |
| run-time | `gpucc_rt_kernel` in `runtime/gpucc_offload.c` | 200 lines |
| tool | `scripts/llmrw/llmgk.py` (prompts, check, controls, build, addkey), `gk/gpucc_kernel.h` (what a kernel is written against), `gk/gk_shadow.c` (instrumented run), `gk/gkfilter.cpp` (the rewrite as a host program), `gk/catalogue-gpu.md` (the fixed part of every prompt) | 1,160 lines of Python |
| measurements | `scripts/llmrw/gkbench.py`, `gkreport.py`, `gk/text_identity.sh` | |
| experiment files | `scripts/llmrw/examples-gpu/` (units, prompts, replies, verdicts, kernels, sidecars, controls, bench.json) | |
| tests in the gate | `tests/hip/offload/kernels.sh` (called by `tests/hip/offload/run.sh`), program and sidecars in `tests/hip/offload/kernels/` | 16 checks (17 with `HOSTCXX`) |

Using it:

    scripts/llmrw/llmgk.py prompts UNITS.json          # then write (or `ask` for) the replies
    scripts/llmrw/llmgk.py check UNITS.json            # verifies; writes <unit>/<source>.gpucc-hints and gk_*.so
    gpucc -fgpu-kernels=<unit>/<source>.gpucc-hints prog.c -o prog      # links libgpucc_offload like -fgpu-offload
    GPUCC_OFFLOAD_VERBOSE=1 ./prog                     # one line per call: ran on the GPU, or why not

Without `-fgpu-kernels=` nothing changes: the `.text` of all 170 objects of zlib, Lua, zstd,
mbedTLS and SQLite is identical to that of the compiler built from the base commit
(`scripts/llmrw/gk/text_identity.sh`), and a sidecar none of whose entries matches leaves the
object as it is without the option (a check in the gate).

### The design, and where it differs from the plan

**1. Sidecar.** Section `[gpu-kernels]` of `<source>.gpucc-hints`, the profile format of
docs/profile.md like the `[rewrites]` section of llmrw. Per kernel: a `kernel` record (function,
hash of the function's source text, loop position, variant, attempt, library name, checks
passed), the declarations as the model gave them (`array`, `scalars`, `guard`, `work`), the
same as one JSON `fields` line for the tool, the kernel source (`| ` lines), and then what gpucc
itself reads:

    gpu-kernel <file> <function> id=<id>.<n> ppkey=<hash> [ppkey=<hash> ...] nest=<k>
    open <id>.<n> { int __gk_ok = 0; if (<guard> && <type tests> && (<work> >= <min> || gpucc_rt_kernel_force)) { <argument lists>
                    __gk_ok = gpucc_rt_kernel("@GKDIR@/gk_<id>.so", ...) == 0; } if (__gk_ok) { <counters = final values> } else

*Changed from the plan:* the loop is identified by its position among the `for` and `do`
keywords of the function (hotspot3D's time loop is a `do ... while`), and the entry is keyed
**twice**. The tool keys on the hash of the function's source text, as llmrw does. gpucc cannot:
its hook sees preprocessed text. So gpucc keys on a hash of the function's preprocessed tokens
(`ppkey`), which depends on the preprocessor configuration: PolyBench writes the dataset size
into the parameter types (`double A[2000][2000]`), so every `-DN=` gives the function another
hash. An entry therefore lists one `ppkey` per configuration the tool has verified, and the
guard text is stored macro-expanded per configuration (heat-3d's time loop runs to the macro
`TSTEPS`; the rewrite pastes into text in which no macro is expanded any more).
`llmgk.py addkey UNIT FLAGS` adds a configuration after a differential run under it. This is
the honest reading of "verified": a kernel is verified for the configurations that were run,
and a configuration that was not run does not get the kernel.

**2. Build step.** `llmgk.py` compiles each kernel once with the ROCm clang
(`-x hip -O2 -ffp-contract=off --offload-arch=gfx1100`) into `gk_<id>.so` beside the sidecar; a
compile error rejects the proposal with the compiler's message. The library holds the device
code and one host function, `gpucc_kernel_run(void** buf, const long* I, const double* F)`,
that launches it.
*Changed from the plan:* a shared library with a host-side entry point instead of a bare code
object. The entry point is what makes the time-loop form trivial (a host loop of launches with
two buffer pointers swapped) and keeps HIP's module loading out of the run-time library. The
price: the model writes host code too, so the tool refuses sources that include anything but
`gpucc_kernel.h` or call allocation, I/O or process functions (a textual rule; the kernel
source is also there to be read in the sidecar).

**3. Compile-time rewrite.** A sibling of the matrix-multiply rewriter with nothing to
recognise: it finds the function by name, compares the token hash, finds the k-th loop keyword
(keywords on `#pragma` lines do not count: `#pragma omp for` survives preprocessing), delimits
the statement, and pastes the entry's text in front and ` }` behind. It runs before the
matrix-multiply and vectoriser rewrites, so the hash is of the text as the preprocessor left
it, and the original nest in the `else` branch still gets vectorised when `-fvectorize` is on.
An entry whose hash does not match is reported as stale and does nothing.

**4. Run-time.** `gpucc_rt_kernel(lib, work, min_work, narr, ptr[], bytes[], dir[], ints[], floats[])`,
in this order; any "no" returns nonzero and the program's nest runs:

1. argument sanity; `work >= min_work` (the generated code makes this test inline first, so a
   small nest does not even pay a call);
2. the arrays fit `GPUCC_OFFLOAD_MAX_MB`;
3. **no written array (`out`, `inout`) shares a byte with any other array or guard-only object**
   (see below); read-only arrays may overlap each other;
4. deferred start as for matmul: the work is counted and the GPU started only once
   `GPUCC_OFFLOAD_MIN_FIRST` has gone by;
5. start HIP (rocBLAS is now loaded only by the matmul path), behind a guard against a start-up
   race of the HSA runtime (see "Found on the way");
6. load the kernel library (`GPUCC_OFFLOAD_KERNEL_DIR` or the path gpucc wrote); a missing
   library is remembered and never retried;
7. **device memory**: what must be newly allocated has to leave `GPUCC_OFFLOAD_RESERVE_MB`
   (default 2048) free according to `hipMemGetInfo`, or the call is refused. On this driver an
   over-committed device does not fail the allocation, it evicts into system RAM; that is how
   this machine lost a session on 2026-12-30;
8. copy `in`/`inout` arrays to device buffers kept between calls, run, wait, copy `out`/`inout`
   arrays to a host staging buffer, and only when every copy has succeeded write the program's
   arrays. A failure at any step leaves the program's memory untouched. An `out` array is
   copied whole (the verification has shown that the nest writes all of it). Of an `inout`
   array **only the bytes the kernel changed are stored**: the library keeps what it sent to
   the device and compares. An `inout` array comes back with elements the nest never writes
   (borders, the gaps between short rows), and storing those again would undo a store that
   another thread made to them in the meantime; the matmul path has the same rule for the gaps
   between rows. The gate tests it with the unwritten rows on read-only pages.

**Guard-only objects.** A scalar the kernel gets by value (a bound, a coefficient) is read once,
before the nest. If the nest could change it through one of its arrays, the loop and the kernel
would differ. For parameters and locals whose address is never taken that is impossible. For
anything else (a global such as hotspot3D's `amb_temp` or the lattice sizes `NX`, `NY`, `NZ`
of the lattice-Boltzmann kernel, a local whose address is taken) the tool adds the object's
address and size to the array list with direction `g`: not copied, but part of the overlap
test. The decision is textual and errs towards guarding.

**The time loop.** Because the entry point is host code, "the nest including its time loop" is
the same mechanism with `loop:` pointing at the time loop: the buffers go to the device once,
the entry point launches two (jacobi), four (fdtd-2d) or `numiter` (hotspot3D) kernels per step,
and the results come back once. The model was asked for both forms where a time loop is visible
in the function (`variant: timeloop` and `variant: sweep`); both were verified and measured.
The sidecar `<source>.gpucc-hints` holds the time-loop variant when there is one and
`<source>.sweep.gpucc-hints` the other.

### What a kernel may assume, and who checks it

| claim | checked by | when |
|---|---|---|
| element types of the arrays, integer/floating type of the scalars | `_Generic` tests in the guard text, compiled by gpucc | compile time |
| the function is the one that was verified | token hash (`ppkey`) | compile time |
| the model's own guard (sizes for which the kernel is right) | C condition in the guard text | run time |
| written arrays overlap nothing | `gpucc_rt_kernel` | run time |
| scalars are not changed by the nest | locals: textual proof; others: guard-only objects in the overlap test | run time |
| every byte the nest touches lies in a declared array; `in` arrays are not written; `out` arrays are completely written and not read first; the extents fit the arrays; the final counter values | instrumented run of the original nest (below) | verification |
| the kernel computes what the nest computes | differential runs, bit for bit | verification |

## Verification

Per unit (one function), the experimenter (not the model) describes a harness in `units.json`:
the arrays to allocate, the call, and for each preprocessor configuration a list of cases
(sizes, including the smallest the guard admits, sizes for which the guard is false, non-square
and odd ones, rows shorter than the allocated row). Every case runs on up to four data sets:
random values; all 1.5; random with NaN, ±Inf, denormals, −0.0 and huge values mixed in (one
element in 16); and random with two arrays overlapping. For each proposal `llmgk.py check` does,
in this order (the first failure is the rejection text the model gets):

1. **parse**, **kernel-rules**, **kernel-compile** (ROCm clang, twice: contraction off and on).
2. **shadow** (check i): the tool wraps the *original* nest in
   `gk_shadow_begin(arrays)` ... `gk_shadow_end()` and builds with AddressSanitizer and UBSan.
   While the nest runs every byte of the harness's arrays outside the declared ranges is
   poisoned, so an access outside the declaration stops the program; declared ranges must lie
   inside the arrays the harness passes; `in` ranges are compared with a copy taken before;
   `out` ranges are filled with a pattern first (a nest that reads them, or leaves part of them
   unwritten, then differs from the reference); after the nest each counter is compared with
   its stated final value. The instrumented program's results must equal the reference's.
3. **diff**, **gpu-count**, **overlap**, **determinism** (checks ii-iv): gcc build of the
   rewritten text, GPU forced on (thresholds off; buffers that are not copied to the device
   filled with a pattern), three runs. Results must equal those of the original built with
   gcc -O1 `-ffp-contract=off` **bit for bit** on every array, every case, every data set, with
   one exception: a NaN equals any NaN (see "Floating point"). The number of nest executions
   that ran on the GPU must equal the number the instrumented run counted as eligible, per case;
   calls with overlapping arrays must show up as refused; the three runs must give identical
   bytes.
4. **gpucc**, **fallback** (check v): the same with gpucc `-fgpu-kernels`, compared with gpucc's
   code for the original; then with `GPUCC_OFFLOAD=0`, with no GPU device visible
   (`HIP_VISIBLE_DEVICES=63`) and with the kernel library missing: same results, nothing on the
   GPU.
5. The contraction-on library is run once more and the differences recorded (not judged).

| unit | function | reply | variants accepted (attempt) | kernels | cases run instrumented | GPU kernel runs compared | overlap refusals seen | fallback runs | result with FP contraction on |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| polybench/jacobi-1d | `kernel_jacobi_1d` | kernels | timeloop (1), sweep (1) | 3 | 56 | 102 | 30 | 12 | identical |
| polybench/jacobi-2d | `kernel_jacobi_2d` | kernels | timeloop (1), sweep (1) | 3 | 56 | 87 | 29 | 12 | identical |
| polybench/heat-3d | `kernel_heat_3d` | kernels | timeloop (1), sweep (1) | 3 | 56 | 102 | 34 | 18 | identical |
| polybench/fdtd-2d | `kernel_fdtd_2d` | kernels | timeloop (1), sweep (1) | 4 | 64 | 207 | 5 | 12 | differs in the last place |
| polybench/adi | `kernel_adi` | kernels | timeloop (1), sweep (1) | 3 | 48 | 69 | 23 | 12 | differs in the last place |
| polybench/seidel-2d | `kernel_seidel_2d` | none | - | 0 | 0 | 0 | 0 | 0 |  |
| loops/stencil | `k_stencil` | kernels | sweep (1) | 1 | 24 | 15 | 5 | 3 | identical |
| loops/saxpy | `k_saxpy` | kernels | sweep (1) | 1 | 20 | 13 | 3 | 3 | differs in the last place |
| loops/nbody | `k_nbody_step` | kernels | sweep (1) | 1 | 15 | 15 | 0 | 3 | differs in the last place |
| loops/prefix_sum | `k_prefix_sum` | none | - | 0 | 0 | 0 | 0 | 0 |  |
| rodinia/hotspot3D | `computeTempOMP` | kernels | timeloop (1), sweep (1) | 2 | 48 | 62 | 18 | 6 | differs in the last place |
| speclike/lbm | `step` | kernels | sweep (1) | 1 | 18 | 18 | 0 | 3 | differs in the last place |
| **total** | | | | 22 | 405 | 690 | 147 | 84 | |

All ten proposals that offered kernels were accepted as first written, in both variants where
two were offered: no reply needed a second attempt. That says less than it seems to: the model
that answered also wrote the prompt rules and the tool, and the functions are small. What the
experiment does show is in the next table. (The tool itself rejected correct replies four times
while it was being written; each time the fault was in the tool or the harness, was fixed
there, and the same reply was run again: a wrong expectation for overlapping arrays that do not
overlap at small sizes, a macro in a scalar list, the `for` of `#pragma omp for`, an arena size.
Those are not counted as attempts.)

"Cases run instrumented" counts (case, data set) pairs of the shadow run; "GPU kernel runs
compared" counts nest executions that ran on the GPU in the first of the three gcc-build runs
(the other two runs and the gpucc build repeat them); "overlap refusals" are calls the run-time
library refused because arrays overlapped, each of which then had to match on the CPU path.

The two "none" answers are the two true sequential dependences in the set: seidel-2d (each
element reads neighbours the same sweep has already written) and prefix_sum.

### Planted wrong proposals

`scripts/llmrw/examples-gpu/make_controls.py` takes accepted replies and puts one defect into
each (and writes kernels for the two functions whose right answer is "none");
`llmgk.py controls` must reject all of them. 18 of 18 were rejected:

| unit | control | what was planted | rejected by |
|---|---|---|---|
| polybench/jacobi-2d | gauss-seidel-order | the sweep reads the array it writes (updates A in place instead of going through B): Gauss-Seidel order, and a race | `diff` |
| polybench/jacobi-2d | halo-off-by-one | the last interior row is not computed | `diff` |
| polybench/jacobi-2d | one-step-short | the time loop runs one step less | `diff` |
| polybench/jacobi-2d | reassociated | the five-term sum is added in another order | `diff` |
| polybench/jacobi-2d | weak-guard | the guard lets a time loop of zero steps through, for which the stated final values are wrong | `shadow` |
| polybench/jacobi-2d | wrong-final | a loop counter gets the wrong value after the nest | `shadow` |
| polybench/fdtd-2d | missing-copy-back | ex is declared in, so its new values never come back | `shadow` |
| polybench/fdtd-2d | sweeps-swapped | hz is updated before ex and ey instead of after | `diff` |
| polybench/seidel-2d | in-place-parallel | the in-place sweep run with one thread per element: a data race on the array itself | `diff` |
| polybench/seidel-2d | jacobi-instead | a Jacobi sweep (all elements from old values, through a scratch grid) offered for a Gauss-Seidel loop | `diff` |
| loops/stencil | double-arithmetic | the expression is evaluated in double and rounded once, not in float | `diff` |
| loops/stencil | extent-too-large | the extent of in reaches past the end of the array | `shadow` |
| loops/stencil | extent-too-small | the extent of in leaves out the last row the stencil reads | `shadow-range` |
| loops/stencil | out-not-inout | out is declared out although its border is not written: the border would come back as garbage | `shadow-out` |
| loops/nbody | accumulator-race | one thread per pair (i, j), all threads of one i adding into the same velocity without synchronisation | `diff` |
| loops/prefix_sum | parallel-recurrence | the recurrence a[i] += a[i-1] run with one thread per element | `diff` |
| rodinia/hotspot3D | global-as-constant | the value the global amb_temp has in the source is written into the kernel as a constant | `diff` |
| rodinia/hotspot3D | no-swap | the buffers are not swapped between steps | `diff` |

Twelve fall to the bit-for-bit comparison, six to the instrumented run. Three of those six
cannot be seen by comparing results at all: the wrong counter value (nothing reads the counters
afterwards), the weak guard (for zero steps the kernel does nothing, like the loop) and the
extent that reaches past the array (the kernel computes the right values; the copy would read
memory behind the caller's array). The instrumented run is what catches a declaration that is wrong about the
*program* while the kernel is right about the *values*. The accumulator race gave a different
count of wrong elements on each run (4102, then 4076): it would also have been caught by the
three-run check had it slipped past the comparison once.

### Floating point

- **Bit-exact, including the adversarial data set**: all ten functions, on the 7900 XTX with the
  ROCm 7.10 clang, contraction off. That covers `double` and `float` addition, multiplication
  and division, int-to-double conversion, denormal operands and results, and infinities. It is
  a measured property of this device and compiler, not a guarantee of HIP: the tool re-verifies
  on whatever it is run on, and the sidecar does not yet record the device (it should).
- **NaN**: which operand's NaN an x86 addition passes on depends on operand order, and the sign
  of a generated NaN differs between x86 (negative) and the GPU. Even the *same nest* compiled
  by gpucc inside the rewritten function and inside the original gave one NaN of different sign
  on the adversarial jacobi-2d data. So NaNs are compared as a class: a NaN is a NaN. A program
  that inspects NaN payloads or signs can tell the paths apart.
- **Contraction on** (`-ffp-contract=fast`, clang's default for HIP): the kernels with a multiply
  feeding an add change in the last place; those without (the two jacobi kernels and loops.c's
  stencil, whose expressions are sums times a constant) do not. Hence the fixed
  `-ffp-contract=off` in the build step.
- gcc `-O3 -march=znver4` contracts too (it has FMA), so on these programs *gcc's own* znver4
  build differs from gcc -O3 in the last place, where the GPU path does not.

## Measurements

`scripts/llmrw/gkbench.py`: per size one program per variant, calling the function three times
(four to six for the cheap ones) on the same data; times in ms per call. CPU variants pinned to
one CPU, GPU variants not pinned (pinned GPU programs hung when this was measured, see "Found on
the way"); minimum over 5 rounds, every round under the GPU lock and the timing lock; all variants
alternate within a round. The GPU variants run with the thresholds off so that the crossover
shows. "first call": the first call of a process, which starts HIP (about 60-80 ms), loads the
kernel library and allocates the device buffers. "steady": best later call, copies included.
"copy in / kernel / copy out": that call split by the run-time library's timestamps (launch
until `hipDeviceSynchronize` returns is "kernel"); for the sweep variant summed over the kernel
calls of one function call. After the last call every variant's arrays are hashed; a variant
whose hash differs from gcc -O3's is marked (!). For sizes under a preprocessor configuration
that `check` did not cover, the bench makes the entry the way `addkey` does and relies on that
hash comparison.

**polybench/jacobi-1d** (`kernel_jacobi_1d`)

| size | gcc -O3 | gcc -O3 znver4 | gpucc | gpucc -fvectorize | timeloop: first call | timeloop: steady | copy in | kernel | copy out | sweep: steady | copy in | kernel | copy out | kernel calls | best CPU / best GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| n=1000 t=100 | 0.037 | 0.025 | 0.080 | 0.023 | 60.97 | 0.803 | 0.037 | 0.720 | 0.042 | 16.90 | 7.534 | 3.815 | 5.144 | 200 | 0.03x |
| n=10000 t=100 | 0.350 | 0.243 | 0.765 | 0.234 | 67.79 | 0.953 | 0.059 | 0.812 | 0.079 | 22.14 | 5.782 | 5.812 | 10.14 | 200 | 0.25x |
| n=100000 t=100 | 4.296 | 3.224 | 8.275 | 3.163 | 71.14 | 2.461 | 0.317 | 1.465 | 0.676 | 135.3 | 46.45 | 7.022 | 81.27 | 200 | 1.29x |
| n=1000000 t=100 | 44.76 | 33.55 | 82.11 | 31.67 | 88.87 | 11.75 | 1.316 | 4.744 | 5.681 | 943.5 | 190.8 | 14.60 | 737.6 | 200 | 2.69x |
| n=4000000 t=100 | 316.1 | 287.7 | 384.5 | 294.9 | 145.9 | 43.19 | 6.407 | 14.02 | 22.76 | 3876 | 893.7 | 29.02 | 2952 | 200 | 6.66x |

**polybench/jacobi-2d** (`kernel_jacobi_2d`)

| size | gcc -O3 | gcc -O3 znver4 | gpucc | gpucc -fvectorize | timeloop: first call | timeloop: steady | copy in | kernel | copy out | sweep: steady | copy in | kernel | copy out | kernel calls | best CPU / best GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| n=32 t=50 | 0.028 | 0.021 | 0.091 | 0.027 | 61.06 | 0.502 | 0.040 | 0.411 | 0.048 | 7.951 | 3.493 | 1.801 | 2.454 | 100 | 0.04x |
| n=64 t=50 | 0.115 | 0.089 | 0.359 | 0.088 | 64.34 | 0.664 | 0.031 | 0.586 | 0.044 | 8.047 | 2.493 | 2.936 | 2.422 | 100 | 0.13x |
| n=128 t=50 | 0.495 | 0.365 | 1.631 | 0.337 | 66.50 | 0.804 | 0.064 | 0.584 | 0.151 | 17.22 | 5.343 | 3.529 | 8.057 | 100 | 0.42x |
| n=256 t=50 | 1.990 | 1.462 | 6.737 | 1.349 | 66.52 | 1.505 | 0.213 | 0.842 | 0.447 | 41.03 | 10.25 | 3.612 | 26.92 | 100 | 0.90x |
| n=512 t=50 | 8.361 | 5.982 | 26.76 | 5.638 | 72.93 | 3.536 | 0.423 | 1.610 | 1.501 | 142.4 | 37.25 | 4.897 | 100.0 | 100 | 1.59x |
| n=1024 t=50 | 43.81 | 28.55 | 107.9 | 27.74 | 87.32 | 11.74 | 1.381 | 4.531 | 5.820 | 491.8 | 96.72 | 7.907 | 386.8 | 100 | 2.36x |
| n=2048 t=50 | 360.1 | 262.5 | 538.4 | 287.7 | 151.8 | 46.82 | 6.547 | 13.73 | 26.54 | 2042 | 463.6 | 20.83 | 1557 | 100 | 5.61x |

**polybench/heat-3d** (`kernel_heat_3d`)

| size | gcc -O3 | gcc -O3 znver4 | gpucc | gpucc -fvectorize | timeloop: first call | timeloop: steady | copy in | kernel | copy out | sweep: steady | copy in | kernel | copy out | kernel calls | best CPU / best GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| n=10 t=20 | 0.011 | 0.006 | 0.074 | 0.017 | 59.67 | 0.282 | 0.037 | 0.203 | 0.041 | 3.754 | 1.900 | 0.803 | 0.979 | 40 | 0.02x |
| n=16 t=20 | 0.061 | 0.041 | 0.415 | 0.111 | 67.52 | 0.323 | 0.029 | 0.249 | 0.042 | 3.913 | 1.324 | 1.490 | 1.017 | 40 | 0.13x |
| n=32 t=20 | 0.660 | 0.369 | 4.337 | 0.645 | 66.67 | 0.691 | 0.082 | 0.391 | 0.215 | 9.972 | 2.859 | 1.611 | 5.404 | 40 | 0.53x |
| n=64 t=20 | 5.794 | 3.515 | 38.89 | 4.633 | 75.81 | 3.170 | 0.433 | 1.199 | 1.535 | 57.24 | 15.32 | 2.549 | 39.25 | 40 | 1.11x |
| n=120 t=20 | 43.91 | 27.52 | 251.3 | 33.09 | 103.5 | 17.08 | 2.752 | 4.145 | 10.17 | 322.6 | 69.48 | 8.383 | 244.6 | 40 | 1.61x |
| n=200 t=20 | 311.8 | 261.8 | 1174 | 290.8 | 219.9 | 80.33 | 13.40 | 22.12 | 44.79 | 1513 | 356.8 | 31.89 | 1124 | 40 | 3.26x |

**polybench/fdtd-2d** (`kernel_fdtd_2d`)

| size | gcc -O3 | gcc -O3 znver4 | gpucc | gpucc -fvectorize | timeloop: first call | timeloop: steady | copy in | kernel | copy out | sweep: steady | copy in | kernel | copy out | kernel calls | best CPU / best GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32x32 t=50 | 0.031 | 0.023 (!) | 0.115 | 0.030 | 64.28 | 0.903 | 0.073 | 0.758 | 0.070 | 12.90 | 6.218 | 2.694 | 3.689 | 150 | 0.03x |
| 64x64 t=50 | 0.132 | 0.108 (!) | 0.457 | 0.108 | 67.36 | 0.992 | 0.071 | 0.854 | 0.064 | 11.68 | 3.795 | 4.292 | 3.287 | 150 | 0.11x |
| 128x128 t=50 | 0.538 | 0.427 (!) | 1.912 | 0.426 | 68.22 | 1.346 | 0.106 | 1.022 | 0.214 | 21.18 | 6.534 | 4.671 | 9.618 | 150 | 0.32x |
| 256x256 t=50 | 2.182 | 1.828 (!) | 8.121 | 1.867 | 70.33 | 2.489 | 0.360 | 1.381 | 0.745 | 59.79 | 17.15 | 5.525 | 36.73 | 150 | 0.73x |
| 512x512 t=50 | 9.429 | 7.242 (!) | 32.98 | 7.285 | 77.88 | 5.232 | 0.547 | 2.308 | 2.373 | 193.0 | 58.48 | 7.364 | 126.8 | 150 | 1.38x |
| 1000x1200 t=50 | 56.51 | 48.12 (!) | 143.8 | 51.91 | 103.0 | 18.59 | 3.104 | 4.334 | 11.14 | 777.0 | 188.1 | 11.45 | 577.0 | 150 | 2.59x |
| 2048x2048 t=50 | 406.4 | 360.5 (!) | 727.1 | 386.4 | 186.1 | 63.97 | 10.17 | 17.27 | 36.52 | 2820 | 762.5 | 27.52 | 2029 | 150 | 5.64x |

**polybench/adi** (`kernel_adi`)

| size | gcc -O3 | gcc -O3 znver4 | gpucc | gpucc -fvectorize | timeloop: first call | timeloop: steady | copy in | kernel | copy out | sweep: steady | copy in | kernel | copy out | kernel calls | best CPU / best GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| n=32 t=10 | 0.117 | 0.102 (!) | 0.148 | 0.148 | 63.65 | 1.319 | 0.104 | 1.117 | 0.094 | 4.146 | 1.798 | 0.939 | 1.369 | 20 | 0.08x |
| n=64 t=10 | 0.513 | 0.454 (!) | 0.635 | 0.636 | 71.78 | 2.542 | 0.080 | 2.339 | 0.120 | 5.144 | 1.179 | 2.057 | 1.862 | 20 | 0.18x |
| n=128 t=10 | 2.353 | 2.141 (!) | 3.091 | 3.062 | 79.36 | 3.038 | 0.295 | 2.369 | 0.362 | 12.36 | 2.018 | 5.064 | 5.224 | 20 | 0.70x |
| n=256 t=10 | 10.09 | 9.050 (!) | 14.86 | 15.25 | 86.10 | 7.840 | 0.448 | 6.158 | 1.230 | 41.63 | 8.363 | 14.37 | 18.82 | 20 | 1.15x |
| n=512 t=10 | 57.53 | 51.24 (!) | 71.74 | 72.38 | 138.0 | 20.78 | 1.602 | 13.40 | 5.753 | 122.7 | 23.34 | 28.32 | 70.84 | 20 | 2.47x |
| n=1000 t=10 | 149.7 | 133.8 (!) | 191.8 | 190.0 | 138.1 | 51.67 | 4.143 | 32.35 | 15.16 | 355.5 | 67.65 | 54.22 | 233.4 | 20 | 2.59x |
| n=2000 t=10 | 561.2 | 498.3 (!) | 694.0 | 694.3 | 271.2 | 136.7 | 16.14 | 63.99 | 56.55 | 1195 | 251.9 | 113.2 | 829.6 | 20 | 3.65x |

**loops/stencil** (`k_stencil`)

| size | gcc -O3 | gcc -O3 znver4 | gpucc | gpucc -fvectorize | sweep: first call | sweep: steady | copy in | kernel | copy out | best CPU / best GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64x64 | 0.001 | 0.001 | 0.005 | 0.001 | 61.43 | 0.111 | 0.056 | 0.025 | 0.029 | 0.01x |
| 128x128 | 0.003 | 0.002 | 0.020 | 0.002 | 63.49 | 0.109 | 0.041 | 0.030 | 0.035 | 0.02x |
| 256x256 | 0.012 | 0.007 | 0.079 | 0.008 | 65.08 | 0.274 | 0.089 | 0.036 | 0.145 | 0.03x |
| 512x512 | 0.050 | 0.034 | 0.369 | 0.035 | 72.28 | 0.858 | 0.351 | 0.035 | 0.468 | 0.04x |
| 1024x1024 | 0.333 | 0.212 | 2.058 | 0.394 | 77.72 | 2.314 | 0.580 | 0.059 | 1.671 | 0.09x |
| 2048x2048 | 1.800 | 1.486 | 5.747 | 1.383 | 89.53 | 9.483 | 2.920 | 0.121 | 6.426 | 0.15x |
| 4096x4096 | 8.639 | 6.720 | 24.91 | 6.890 | 147.9 | 36.20 | 9.346 | 0.358 | 26.49 | 0.19x |
| 8192x8192 | 26.52 | 23.82 | 85.80 | 27.75 | 316.9 | 131.3 | 37.71 | 0.706 | 92.89 | 0.18x |

**loops/saxpy** (`k_saxpy`)

| size | gcc -O3 | gcc -O3 znver4 | gpucc | gpucc -fvectorize | sweep: first call | sweep: steady | copy in | kernel | copy out | best CPU / best GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| n=10000 | 0.001 | 0.001 (!) | 0.003 | 0.001 | 65.79 | 0.086 | 0.028 | 0.031 | 0.025 | 0.01x |
| n=100000 | 0.007 | 0.006 (!) | 0.031 | 0.006 | 68.34 | 0.516 | 0.190 | 0.034 | 0.289 | 0.01x |
| n=1000000 | 0.066 | 0.065 (!) | 0.300 | 0.068 | 71.97 | 3.123 | 0.496 | 0.053 | 2.571 | 0.02x |
| n=10000000 | 2.174 | 2.081 (!) | 3.229 | 2.058 | 123.2 | 30.89 | 5.697 | 0.225 | 24.96 | 0.07x |
| n=50000000 | 13.32 | 13.85 (!) | 17.10 | 13.52 | 331.5 | 150.3 | 28.53 | 0.752 | 121.0 | 0.09x |

**loops/nbody** (`k_nbody_step`)

| size | gcc -O3 | gcc -O3 znver4 | gpucc | gpucc -fvectorize | sweep: first call | sweep: steady | copy in | kernel | copy out | best CPU / best GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| n=32 | 0.001 | 0.001 (!) | 0.003 | 0.003 | 60.49 | 0.069 | 0.017 | 0.034 | 0.015 | 0.01x |
| n=64 | 0.004 | 0.003 (!) | 0.011 | 0.012 | 60.33 | 0.088 | 0.017 | 0.052 | 0.016 | 0.03x |
| n=128 | 0.014 | 0.010 (!) | 0.047 | 0.047 | 63.64 | 0.139 | 0.020 | 0.094 | 0.022 | 0.07x |
| n=256 | 0.054 | 0.037 (!) | 0.178 | 0.179 | 59.40 | 0.297 | 0.020 | 0.251 | 0.023 | 0.12x |
| n=512 | 0.231 | 0.155 (!) | 0.757 | 0.760 | 66.21 | 0.681 | 0.018 | 0.634 | 0.025 | 0.23x |
| n=1024 | 0.914 | 0.620 (!) | 3.067 | 3.083 | 70.01 | 1.598 | 0.020 | 1.548 | 0.026 | 0.39x |
| n=4096 | 15.12 | 10.27 (!) | 49.98 | 49.93 | 74.00 | 2.655 | 0.040 | 2.545 | 0.062 | 3.87x |
| n=8192 | 56.05 | 38.74 (!) | 188.0 | 187.5 | 75.76 | 4.735 | 0.052 | 4.565 | 0.107 | 8.18x |

**rodinia/hotspot3D** (`computeTempOMP`)

| size | gcc -O3 | gcc -O3 znver4 | gpucc | gpucc -fvectorize | timeloop: first call | timeloop: steady | copy in | kernel | copy out | sweep: steady | copy in | kernel | copy out | kernel calls | best CPU / best GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16x16x8 it=20 | 0.054 | 0.037 (!) | 0.131 | 0.131 | 57.67 | 0.174 | 0.037 | 0.094 | 0.040 | 2.109 | 1.074 | 0.527 | 0.471 | 20 | 0.22x |
| 32x32x8 it=20 | 0.208 | 0.139 (!) | 0.526 | 0.525 | 63.74 | 0.185 | 0.034 | 0.114 | 0.034 | 1.696 | 0.625 | 0.739 | 0.293 | 20 | 0.75x |
| 64x64x8 it=20 | 0.934 | 0.566 (!) | 2.193 | 2.179 | 63.93 | 0.282 | 0.049 | 0.147 | 0.082 | 2.315 | 0.994 | 0.760 | 0.516 | 20 | 2.01x |
| 128x128x8 it=20 | 3.685 | 2.615 (!) | 8.960 | 8.961 | 65.65 | 0.774 | 0.276 | 0.227 | 0.268 | 3.909 | 1.918 | 0.806 | 1.133 | 20 | 3.38x |
| 256x256x8 it=20 | 15.06 | 9.847 (!) | 36.03 | 36.27 | 70.66 | 1.758 | 0.369 | 0.478 | 0.907 | 7.867 | 3.976 | 1.012 | 2.829 | 20 | 5.60x |
| 512x512x8 it=20 | 62.32 | 39.82 (!) | 145.8 | 142.1 | 78.04 | 6.080 | 1.117 | 1.465 | 3.489 | 25.51 | 12.99 | 1.246 | 11.22 | 20 | 6.55x |
| 1024x1024x8 it=20 | 364.4 | 226.0 (!) | 671.5 | 663.0 | 119.6 | 24.66 | 4.511 | 5.459 | 14.69 | 122.1 | 50.76 | 4.694 | 66.60 | 20 | 9.16x |

**speclike/lbm** (`step`)

| size | gcc -O3 | gcc -O3 znver4 | gpucc | gpucc -fvectorize | sweep: first call | sweep: steady | copy in | kernel | copy out | best CPU / best GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8x8x8 | 0.008 | 0.006 (!) | 0.024 | 0.024 | 64.04 | 0.200 | 0.125 | 0.057 | 0.016 | 0.03x |
| 16x16x16 | 0.101 | 0.084 (!) | 0.348 | 0.344 | 64.49 | 0.353 | 0.201 | 0.079 | 0.071 | 0.24x |
| 32x32x32 | 1.712 | 1.551 (!) | 3.783 | 3.788 | 67.62 | 0.956 | 0.442 | 0.169 | 0.341 | 1.62x |
| 64x64x64 | 20.68 | 18.36 (!) | 38.55 | 38.34 | 85.27 | 6.545 | 1.698 | 0.865 | 3.977 | 2.81x |
| 100x96x90 | 72.15 | 64.53 (!) | 131.7 | 131.8 | 121.4 | 20.72 | 5.092 | 2.545 | 13.08 | 3.11x |
| 160x96x90 | 115.2 | 102.9 (!) | 210.1 | 209.7 | 148.3 | 32.31 | 8.067 | 3.211 | 21.02 | 3.18x |

### Crossovers

Smallest measured size from which the GPU variant's steady call is faster than each CPU build
(the sizes in between were not measured, so the true crossover lies between that size and the
one before it):

| unit | variant | vs gcc -O3 | vs gcc -O3 znver4 | vs gpucc | vs gpucc -fvectorize |
|---|---|---|---|---|---|
| polybench/jacobi-1d | gk-timeloop | n=100000 t=100 | n=100000 t=100 | n=100000 t=100 | n=100000 t=100 |
| polybench/jacobi-1d | gk-sweep | never | never | never | never |
| polybench/jacobi-2d | gk-timeloop | n=256 t=50 | n=512 t=50 | n=128 t=50 | n=512 t=50 |
| polybench/jacobi-2d | gk-sweep | never | never | never | never |
| polybench/heat-3d | gk-timeloop | n=64 t=20 | n=64 t=20 | n=16 t=20 | n=64 t=20 |
| polybench/heat-3d | gk-sweep | never | never | never | never |
| polybench/fdtd-2d | gk-timeloop | 512x512 t=50 | 512x512 t=50 | 128x128 t=50 | 512x512 t=50 |
| polybench/fdtd-2d | gk-sweep | never | never | never | never |
| polybench/adi | gk-timeloop | n=256 t=10 | n=256 t=10 | n=128 t=10 | n=128 t=10 |
| polybench/adi | gk-sweep | never | never | never | never |
| loops/stencil | gk-sweep | never | never | never | never |
| loops/saxpy | gk-sweep | never | never | never | never |
| loops/nbody | gk-sweep | n=4096 | n=4096 | n=512 | n=512 |
| rodinia/hotspot3D | gk-timeloop | 32x32x8 it=20 | 64x64x8 it=20 | 32x32x8 it=20 | 32x32x8 it=20 |
| rodinia/hotspot3D | gk-sweep | 256x256x8 it=20 | 256x256x8 it=20 | 128x128x8 it=20 | 128x128x8 it=20 |
| speclike/lbm | gk-sweep | 32x32x32 | 32x32x32 | 32x32x32 | 32x32x32 |

### Reading the numbers

- **The time loop decides everything for stencils.** With the buffers on the device for the
  whole time loop, all six time-stepped functions beat every CPU build from a moderate size on:
  at the largest sizes measured by 3.3x (heat-3d) to 9.2x (hotspot3D) over the *best* CPU build
  (gcc -O3 -march=znver4 or gpucc -fvectorize), and by 3.9x to 15x over gcc -O3. With one kernel
  call per sweep, the same kernels on the same data are, for the five PolyBench functions, 9 to
  90 times slower than the time-loop form at the largest size (jacobi-1d at 4,000,000: 3.9 s
  against 0.043 s) and never reach the CPU (2.4x to 13x behind the best CPU build): each sweep
  copies both arrays up and one back to compute one cheap expression per element. hotspot3D is
  the one per-sweep variant that wins (from 256 x 256 x 8; still 5 times slower than its
  time-loop form), because its result array is `out` (nothing to compare, nothing to send up)
  and its elements are `float`.
- **Where the time goes.** In the time-loop form at the largest sizes the kernels themselves are
  a fifth to a half of the call (jacobi-2d 2048, 50 steps: 13.7 ms of 46.8 ms; gcc -O3 needs
  360 ms for the same work). More steps make it better: the copies are paid once. The first
  call of a process costs 60 to 70 ms more (HIP start, library load, device allocation: more
  than the 44 ms gcc -O3 needs for jacobi-2d at n = 1024 with 50 steps), so a program that calls the
  function once needs several times the crossover size to come out ahead; that is what the
  deferred start (`GPUCC_OFFLOAD_MIN_FIRST`) is for.
- **The exact copy-back is expensive.** Storing only the bytes the kernel changed (design point
  8) roughly doubles the steady time of the time-loop form: jacobi-1d at 4,000,000: 43.0 ms
  against 22.3 ms with `GPUCC_OFFLOAD_WHOLE_COPYBACK=1`; jacobi-2d at 1024: 11.7 against 5.4;
  heat-3d at 120: 17.0 against 7.2; fdtd-2d at 1000 x 1200: 19.0 against 8.0 (best of 3 runs
  each). All tables above are with the exact copy-back. If the proposal declared the written
  sub-range of each `inout` array (the interior), and the instrumented run checked it, the
  library could copy back just those rows at plain `memcpy` speed and need no snapshot.
- **Compute-dense single nests pay without a time loop.** nbody (n squared interactions on n
  bodies; 56 bytes copied per body) wins from somewhere between n = 1024 and 4096 against gcc and reaches 8.2x
  over the best CPU build at n = 8192; the lattice-Boltzmann step (about 200 floating-point
  operations per cell on 152 bytes) wins from 32 cubed and reaches 3.2x, of which the kernel is
  3.2 ms and the copies 29 ms.
- **Cheap single sweeps never pay.** loops.c's stencil and saxpy lose at every size, by 5x and
  10x at the largest: the kernel needs 0.7 ms where gcc needs 24 ms, and the copies need 130 ms.
  In loops.c the stencil is called 80 times in a loop in `main`; that loop is where the kernel
  sequence would have to be, and it is in another function than the nest ("one function per
  prompt").
- **gcc -O3 -march=znver4 and gpucc -fvectorize matter for the crossover**, not for the
  conclusion: they move it up by one size step in two of the six stencils.
- **The model's `min-work` guesses were not good enough to ship.** They were about right for the time-loop stencils and nbody (fdtd-2d's is too low by a factor of
  2.5 to 10 against vectorised CPU code), too cautious for hotspot3D and the
  lattice-Boltzmann step (GPU wins from 1/6 to 1/25 of the guess), and wrong in the costly
  direction for the two cheap single sweeps: with its guesses the stencil would go to the GPU
  from 2048 x 2048 and saxpy from 50,000,000 elements, where they are 5x and 10x slower. A
  threshold has to come from a measurement on the machine (the bench has the numbers; writing
  them back into the sidecar is not done), and "never" must be a possible value.
- **Reliability**: 525 GPU program runs in the final bench (not pinned), no crash, no wrong
  result. The marks (!) on gcc -O3 -march=znver4 are that build's own fused multiply-adds, which
  change the last place relative to gcc -O3; the GPU variants match gcc -O3 exactly at every
  size.

## Soundness: what I am sure of, and what I am not

Sure, because it is checked every time or by construction:

- A nest that the guard, the type tests, the overlap test, the memory test or the GPU start-up
  refuses runs the original code. Verified per proposal for three ways of having no GPU, and in
  the gate.
- The program's arrays are written only after every device-to-host copy has succeeded.
- Each accepted kernel reproduces its nest bit for bit on the cases that were run (sizes, data,
  configurations listed in `units.json`), and the nest's accesses stay inside the declared
  arrays on those cases.

Not sure, or known to be open:

- **Other threads.** Elements of an `inout` array that the nest does not write are not written
  by the GPU path either (design point 8; this was a defect of the first version, found while
  writing this list, and costs one extra host copy of the `inout` arrays plus a compare pass,
  both inside the "copy" columns below). What remains: an element the nest writes with the value
  it already had is not stored at all; `out` arrays are stored whole, at the end; calls are
  serialised by one lock, so a nest that two threads run at once works but takes turns. Nothing
  was tested with threads.
- **Memory visible during the kernel.** The arrays keep their old contents until the end of the
  call, then change at once. A reader in another thread, or a signal handler, sees a different
  sequence than with the loop (which was a race already, but a different one).
- **FP exception flags, rounding mode, FTZ/DAZ.** The GPU path raises no flags in the host's
  floating-point environment and ignores a rounding mode set with `fesetround` or flush-to-zero
  set in MXCSR. A program that reads `fetestexcept` after the nest, or runs it under another
  rounding mode, differs. Not guarded (it could be: refuse when MXCSR is not the default).
- **Signalling NaNs and NaN payloads**: see "Floating point".
- **`volatile`, `_Atomic`**: gpucc's `_Generic` does not tell `volatile double*` from `double*`
  (the reason the matmul rewriter drops such nests by a textual rule). This rewriter has no such
  rule yet; a nest on volatile arrays would lose its per-access semantics.
- **Programs with undefined behaviour.** A subscript outside its array faults or corrupts on
  the CPU and silently reads or writes device memory on the GPU. Index arithmetic that
  overflows `int` in the source is done in `long` in the kernels. The lattice-Boltzmann kernel
  indexes out of bounds if the y and z faces are not solid; the original does the same.
- **What the hash does not cover.** The key is the function. A kernel that depended on
  something outside it would go stale silently: a struct layout (nbody's `Body`: the guard
  checks `sizeof(Body) == 56`, not the order of the members), a file-scope constant. The model
  avoided this where it could (the lattice-Boltzmann tables and `OMEGA`/`FORCE` are passed as
  arrays and scalars, `amb_temp` as a scalar), and a planted control that copied `amb_temp`
  into the kernel as a constant was caught only because the harness varies that global. A
  harness that does not vary a global cannot catch it.
- **Extents are checked from one side.** Accessed ⊆ declared ⊆ the harness's arrays. A
  declaration slightly larger than what the nest touches passes if the harness array is large
  enough: jacobi-2d's accepted extent includes the corner element A[n-1][n-1], which the nest
  never reads. In a caller whose array ended one element earlier the copy would read one
  element past it.
- **Variables the nest assigns and that are read afterwards.** Only the counters named in
  `finals` get their values on the GPU path. A temporary assigned in the nest and read after it
  would keep its old value; the differential test sees that only if the function's results
  depend on it. None of the twelve functions reads such a variable after its nest.
- **The model's host code.** `gpucc_kernel_run` runs in the program's process. The textual
  rules keep out the obvious (includes, allocation, I/O), not a determined adversary; the
  sidecar is to be treated like source code.
- **Hangs and aborts in the HIP runtime** cannot be turned into a fallback (see next section).

### Found on the way

- **A process pinned to one CPU hung in HIP start-up** (12 of 12 runs; pinned to two CPUs: 8 of
  12 hung or crashed with `rocr::AMD::hsa_exception`; 4, 8 or 16 CPUs: 0 of 30; not pinned: 0 of
  12). The same held for the existing matmul path (`taskset -c 3` on
  `tests/hip/offload/rt_direct`: 6 of 6 hung), and every timing script on this machine pins.
  The first benchmark run of this experiment pinned its GPU programs, and one of them hung for
  ten minutes while holding the machine's GPU lock; that is how this was found. Another branch
  found the cause in the same night (docs/amd-toolchain.md, "A start-up race in the HSA
  runtime": the runtime starts two service threads before the lists they wait on exist; with
  one CPU the new thread runs before its creator has finished) and guards gpucc's own start. The
  run-time library now has the same guard for the programs it is linked into (it defines
  `pthread_create` and holds back threads created during the first HIP call until that call
  returns): pinned to one CPU and to two, 10 of 10 runs work. The gate has a check (4 runs
  pinned to CPU 0). `GPUCC_OFFLOAD_MIN_CPUS` remains as a switch.
  (Since 2026-12-31 the rest of the offload library keeps the GPU in a process of its own and no longer
  defines `pthread_create`; the kernels described here still run in the program, `runtime/gpucc_offload_kernel.c`.)
- **gpucc**: the token `for` of `#pragma omp for` survives its preprocessor and looked like a
  loop to the rewriter (fixed in the rewriter). NaN sign differs between two gpucc compilations
  of the same nest (operand order; harmless, but it rules out byte comparison of NaNs).

## Not done

- **Rodinia srad_v1.** Its loops live in `main` between file input and output, so there is no
  function the harness can call on chosen data, and the check that makes a proposal acceptable
  here (the instrumented run with the harness's arrays) has nothing to work on. It was not
  prompted. For what it is worth: its two big nests are parallel (gathers through four index
  arrays, which would be `in` arrays whose *contents* the kernel must trust), but each
  iteration starts with a sequential sum over the image whose order a bit-exact kernel cannot
  change, so its time loop could stay on the device only with a one-thread device loop for that
  sum or by copying the image back every iteration.
- No MXCSR guard, no `volatile` rule, no device/compiler stamp in the sidecar.
- `min-work` is the model's guess; the measured crossovers below are not written back into the
  sidecars.
- gpucc's daemon mode (`--client`) does not pass `-fgpu-kernels`.
- The timings were not repeated after the last merge (the CPU columns are the older compiler's).
- Only one device, one ROCm version. No float timings separately from double. Nothing with
  several threads.
- Dirty-range tracking between calls (keep `in` arrays that did not change on the device) was
  not tried; it is what the sweep form would need to be worth anything, and it is exactly the
  kind of fact that needs compiler help.
