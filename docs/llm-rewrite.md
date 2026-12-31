# An LLM pre-compile step for the loop recognisers

An experiment, run on 2026-12-30. Question: gpucc's two loop recognisers (the AVX2 vectoriser of
docs/vectorize.md and the matrix-multiply offload of docs/gpu-offload.md) match the text of a loop
and reject whatever is slightly off-pattern. Can a language model, run offline before the
compiler, rewrite rejected loops into accepted forms, with every proposal checked by machine, and
is the gain worth building into the normal workflow?

The principle throughout: **the model proposes, the compiler and tests verify.** The model never
builds compiler data structures and nothing it says changes a program unchecked. For this
experiment the model was Claude (claude-fable-5-2), answering each prompt once and, after a
rejection, again from the tool's rejection message, at most three times; the attempt counts
below are honest counts of that loop. The tool is `scripts/llmrw/` (its README has the mechanics).

Machine: Ryzen 9 8945HX (Zen 4), gcc 16.2.1, gpucc from branch `vector` at 8b7d1d2 (its base is
hip-port 77edb3f: no loop-invariant hoisting, no register work from later merges), other jobs
running. Times are the minimum of 5 pinned runs with all variants alternating under the timing
lock; executed instructions are user-mode counts from one run.

## Conclusion first

**Does it widen the recognisers' reach enough to matter?** On dense linear-algebra code, yes, and
by much more than expected; on everything else, barely.

- Baseline: the recognisers accept **50 of 169** innermost loops of the hot functions as written
  (30%; 34% with `-fvectorize-fp-reassoc`). After the verified rewrites: **85 of 189** (45%; 54% with
  the switch). 43 functions were sent to the model; it proposed a rewrite for 24 and said "no
  equivalent rewrite" for 19. All 24 were accepted in the end: 20 on the first attempt, 4 on the
  second, none needed a third.
- Speed, same compiler and flags with and without the sidecar: geometric mean **7.6x** over the 23
  programs that got a rewrite (18 PolyBench kernels, 3 Rodinia programs, lbm, loops.c). 17 of the 23
  now run faster than gcc -O3 does on the original source (before: 2.58x of gcc -O3's time,
  geometric mean; after: 0.34x).
- **But most of the gain is the rewrite itself, not the recogniser.** The big wins are loop
  interchanges and accumulators moved out of memory, made legal by a run-time no-overlap guard
  that no compiler here would assume. gcc -O3 gets 2.1x (geometric mean) from the very same
  rewritten sources. The honest reading: an LLM step is a way to get guarded source-level loop
  restructuring that neither gpucc nor gcc -O3 does, and the recognisers then finish the job.
- **No first proposal was wrong in its results.** Four were rejected: three because the
  vectoriser ran out of registers on a correct rewrite, one because the model's own fuzz ranges
  left the original's defined behaviour. Eight deliberately wrong controls were all rejected;
  five of them pass every run of the benchmark itself, on all five data sets, and fall only to
  the function-level fuzz with overlapping pointers and bit-exact comparison.
- **Where it does nothing:** recurrences, gathers, arrays of structs, loops around calls. That is
  9 of 12 Rodinia programs, x264's pixel functions, and what is left of loops.c (histogram, nbody,
  the prefix sum).

**Is it worth building into the normal workflow?** As an optional, offline, cached step for
numeric kernels: yes. The verification harness is the valuable part and should be built first;
it is also what would let a weaker local model be tried safely. As a general substitute for
compiler analysis: no. Nine of the 24 rewrites (the accumulator ones) and several rejections
point at small recogniser extensions that would do the same job at compile time for every
program, with no model (section 6); those should be done first, and the model kept for what is
left: interchange, distribution and peeling under facts that only a guard can establish.

## What was built

    source.c ──► llmrw.py inventory ──► which loops each recogniser accepts, and why not
             ──► llmrw.py prompts   ──► one prompt per function with a rejected innermost loop
                                         (rules + catalogue of accepted forms + the function + the report)
                  model (offline)   ──► replies/<function>.N.txt: rewritten function, guards, facts, fuzz spec
             ──► llmrw.py check     ──► parse · facts covered? · gcc accepts · recognisers accept more ·
                                         same output with gcc -O1 and gpucc on every input · sanitizers ·
                                         1000 random calls of the function incl. overlapping pointers
                                    ──► source.c.gpucc-hints  (accepted rewrites, keyed by a hash of the original function)
    gpucc ◄── llmrw.py cc / apply   ──  replaces a function only if its text still has that hash

The model is asked for a whole rewritten function, not a patch. When a rewrite depends on a fact
the code does not guarantee, the reply names the fact and a guard (a C condition over the
function's parameters), and the tool emits

    static T f__llmrw_orig(params) { original body }
    static T f__llmrw_fast(params) { rewritten body }
    T f(params) { if (guard) return f__llmrw_fast(args); return f__llmrw_orig(args); }

so the original is always there as the fallback. Overlap between what an accepted loop stores and
what it reads is left to the vectoriser's own run-time test.

One change to the compiler: `gpucc_vec::Options::report_pos` makes the vectoriser's report carry
the byte offset of each loop and a line for loops whose header did not match (off inside gpucc;
`-fvectorize-report` prints what it printed before). `scripts/llmrw/recog.cpp` runs both
recognisers on preprocessed text on the host, without a GPU, which is what makes the
propose-check loop take milliseconds per attempt.

## 1. Baseline: what the recognisers accept without help

"Innermost loop" = a `for`, `while` or `do` with no loop inside. A loop counts as accepted when the
vectoriser's report says so, or when it lies inside a nest the offload recogniser wraps. "Hot
functions" are the functions that carry the program's run time: the `kernel_*` function of each
PolyBench program (not `init_array` / `print_array`), the twelve kernels of `tests/hip/loops.c`,
and for Rodinia the functions named in `scripts/llmrw/examples/make_units.py` (chosen from the
programs' own timed regions and by reading the code).

| program | innermost loops in the file | in the hot functions | accepted as is | with fp-reassoc | after rewrites: loops | accepted | with fp-reassoc | replies: rewrite accepted / none / rejected |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| loops | 13 | 13 | 8 | 9 | 14 | 9 | 10 | 1 / 2 / 0 |
| speclike/lbm | 5 | 2 | 0 | 0 | 3 | 2 | 2 | 1 / 0 / 1 |
| polybench/correlation | 6 | 4 | 0 | 0 | 10 | 8 | 8 | 1 / 0 / 0 |
| polybench/covariance | 5 | 3 | 1 | 1 | 7 | 6 | 6 | 1 / 0 / 0 |
| polybench/2mm | 7 | 2 | 2 | 2 | 2 | 2 | 2 | 0 / 0 / 0 |
| polybench/3mm | 8 | 3 | 3 | 3 | 3 | 3 | 3 | 0 / 0 / 0 |
| polybench/atax | 6 | 3 | 2 | 2 | 3 | 2 | 3 | 1 / 0 / 0 |
| polybench/bicg | 6 | 2 | 1 | 1 | 2 | 1 | 2 | 1 / 0 / 0 |
| polybench/doitgen | 5 | 2 | 1 | 1 | 3 | 3 | 3 | 1 / 0 / 0 |
| polybench/mvt | 5 | 2 | 0 | 0 | 2 | 1 | 2 | 1 / 0 / 0 |
| polybench/gemm | 6 | 2 | 2 | 2 | 2 | 2 | 2 | 0 / 0 / 0 |
| polybench/gemver | 6 | 4 | 2 | 2 | 4 | 3 | 4 | 1 / 0 / 0 |
| polybench/gesummv | 3 | 1 | 0 | 0 | 1 | 0 | 1 | 1 / 0 / 0 |
| polybench/symm | 5 | 1 | 0 | 0 | 3 | 3 | 3 | 1 / 0 / 0 |
| polybench/syr2k | 5 | 2 | 1 | 1 | 2 | 1 | 2 | 1 / 0 / 0 |
| polybench/syrk | 5 | 2 | 1 | 1 | 2 | 1 | 2 | 1 / 0 / 0 |
| polybench/trmm | 4 | 1 | 0 | 0 | 2 | 2 | 2 | 1 / 0 / 0 |
| polybench/cholesky | 8 | 2 | 0 | 0 | 2 | 0 | 2 | 1 / 0 / 0 |
| polybench/durbin | 5 | 3 | 1 | 1 | 3 | 1 | 1 | 0 / 1 / 0 |
| polybench/gramschmidt | 8 | 4 | 0 | 0 | 5 | 3 | 3 | 1 / 0 / 0 |
| polybench/lu | 8 | 2 | 0 | 0 | 1 | 1 | 1 | 1 / 0 / 0 |
| polybench/ludcmp | 11 | 4 | 0 | 2 | 3 | 1 | 3 | 1 / 0 / 0 |
| polybench/trisolv | 3 | 1 | 0 | 0 | 1 | 0 | 1 | 1 / 0 / 0 |
| polybench/deriche | 8 | 6 | 2 | 2 | 6 | 2 | 2 | 0 / 1 / 0 |
| polybench/floyd-warshall | 3 | 1 | 0 | 0 | 2 | 2 | 2 | 1 / 0 / 1 |
| polybench/nussinov | 4 | 1 | 0 | 0 | 1 | 0 | 0 | 0 / 1 / 0 |
| polybench/adi | 6 | 4 | 1 | 1 | 4 | 1 | 1 | 0 / 1 / 0 |
| polybench/fdtd-2d | 9 | 4 | 4 | 4 | 4 | 4 | 4 | 0 / 0 / 0 |
| polybench/heat-3d | 4 | 2 | 2 | 2 | 2 | 2 | 2 | 0 / 0 / 0 |
| polybench/jacobi-1d | 4 | 2 | 2 | 2 | 2 | 2 | 2 | 0 / 0 / 0 |
| polybench/jacobi-2d | 4 | 2 | 2 | 2 | 2 | 2 | 2 | 0 / 0 / 0 |
| polybench/seidel-2d | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 0 / 0 / 0 |
| rodinia/bptree | 2 | 2 | 0 | 0 | 2 | 0 | 0 | 0 / 1 / 0 |
| rodinia/backprop | 14 | 2 | 0 | 0 | 2 | 0 | 0 | 0 / 2 / 0 |
| rodinia/heartwall | 17 | 13 | 0 | 0 | 13 | 0 | 0 | 0 / 1 / 0 |
| rodinia/hotspot3D | 5 | 2 | 0 | 0 | 6 | 2 | 2 | 2 / 0 / 2 |
| rodinia/kmeans | 12 | 12 | 1 | 2 | 12 | 2 | 3 | 1 / 1 / 0 |
| rodinia/lavaMD | 1 | 1 | 0 | 0 | 1 | 0 | 0 | 0 / 1 / 0 |
| rodinia/leukocyte | 50 | 6 | 0 | 1 | 6 | 0 | 2 | 1 / 1 / 0 |
| rodinia/lud | 8 | 8 | 4 | 4 | 8 | 4 | 4 | 0 / 2 / 0 |
| rodinia/myocyte | 10 | 10 | 0 | 0 | 10 | 0 | 0 | 0 / 1 / 0 |
| rodinia/nn | 4 | 4 | 0 | 0 | 4 | 0 | 0 | 0 / 1 / 0 |
| rodinia/particlefilter | 30 | 14 | 6 | 8 | 14 | 6 | 8 | 0 / 1 / 0 |
| rodinia/srad_v1 | 7 | 7 | 0 | 0 | 7 | 0 | 0 | 0 / 1 / 0 |
| **total** | 348 | 169 | 50 | 57 | 189 | 85 | 103 | |

Without help: **50 of 169** innermost loops of the hot functions are accepted
(30%), 57 with `-fvectorize-fp-reassoc` (34%). Over all functions of the files
(initialisation, printing, I/O included) it is 58 of 348.

Why loops are rejected (all innermost loops of these files):

| reason given by the vectoriser | loops | typical source |
|---|---:|---|
| counter used as a value | 102 | `a[i] = i`, `x = i * h`: initialisation and print loops mostly |
| statement | 39 | a body statement that is none of store / reduction / min-max / temporary (a plain assignment to a scalar, `continue`, an `if` block) |
| member access or increment | 31 | `p[i].x`, `m->n` in the bound, `*p++` |
| subscript is not counter + invariant | 30 | the counter is not the last subscript (a column walk `A[k][j]` over `k`), or runs backwards (`r[k-i-1]`) |
| array shape or element type | 16 | `float **` matrices (`w[i][j]` through row pointers), arrays of structs |
| not reached by the recogniser | 14 | K&R function definitions (Rodinia backprop): the recogniser skips the whole function |
| call | 12 | `sqrt`, `exp`, `abs`, `fabs`, I/O |
| assignment target | 8 | the target of a store is an invariant element used as accumulator (`x[i] += A[i][j] * y[j]` over `j`) |
| unary operator | 6 | `!`, `&`, `*` |
| not a `for` statement (while loop) | 5 |  |
| header is not `for (i = start; i < bound; i++)` over a local int/long counter | 4 | counting down, two increments in the header |
| indirect subscript | 3 | `hist[data[i]]` |
| declaration in the body | 3 | a declaration the temporary form does not cover (several declarators, an array, a pointer) |
| a name read in the loop is global or has its address taken, and the loop stores to memory | 2 | a file-scope scalar read in a loop that stores |
| remainder | 2 | `%` |
| conditional store | 2 | `if (c) a[i] = ...` |
| invariant element read under a condition | 1 | `c ? x : A[i][k]` with `A[i][k]` invariant |

Two more programs from the `speclike` set were inventoried:

- **Lattice-Boltzmann kernel** (`scripts/suites/speclike_lbm.c` on branch `speclike`, copied to
  `scripts/llmrw/examples/src/`): the time step has two loops over the 19 directions per cell.
  Neither was accepted: one gathers through tables (indirect), the other read a file-scope
  constant while storing. It is in the tables as `speclike/lbm`.
- **x264** (`common/pixel.c`, C only, 8-bit; preprocessed with a hand-written `config.h` because
  the tree is configured out of place): 46 innermost loops in 90 functions, 15 accepted (sum of
  squared differences, variance). Rejected: the SAD loops (`i_sum += abs(pix1[x] - pix2[x])`:
  a call), the SATD / Hadamard loops (trip count 4 or 8 with pointer bumps in the `for` header and
  nested blocks: a job for straight-line vectorisation, not for a loop vectoriser), 12 headers
  with two increments. No rewrite was attempted: every one of these functions is generated by a
  macro (`PIXEL_SAD_C`, `PIXEL_SATD_C`), so there is no function text in the file to replace, and
  the trip counts (8 or 16 bytes per row) are at or below the vectoriser's minimum of two vectors.
  The right fix is in the recogniser (section 6).

## 2. The rewrites

| program | function | kinds | guard | gain needs fp-reassoc | accepted on attempt | innermost loops accepted (with reassoc) | class | what |
|---|---|---|---|---|---:|---|---|---|
| loops | `k_xorshift_mix` | loop-split | no | no | 1 | 0 of 1 → 1 of 2 | mechanical | the hash is a recurrence, the element update is not: two loops |
| speclike/lbm | `step` | hoist-const-global, loop-split, scalar-expansion | no | no | 2 | 0 of 2 → 2 of 3 | mechanical, then reasoning | `static const` global into a local; after the register rejection, the loop split in two with a 19-element temporary |
| polybench/correlation | `kernel_correlation` | interchange, loop-split, hoist-call | yes | no | 1 | 0 of 4 → 8 of 10 | reasoning | column sums interchanged to row order; sum of squares likewise; `sqrt(float_n)` hoisted only when the nest runs; correlation row accumulated with j innermost, mirror stores after the row |
| polybench/covariance | `kernel_covariance` | interchange, loop-split | yes | no | 1 | 1 of 3 → 6 of 7 | reasoning | as correlation |
| polybench/atax | `kernel_atax` | local-accumulator | yes | yes | 1 | 2 of 3 → 3 of 3 | mechanical + guard | `tmp[i]` in a local over its row |
| polybench/bicg | `kernel_bicg` | local-accumulator | yes | yes | 1 | 1 of 2 → 2 of 2 | mechanical + guard | `q[i]` in a local; the store to `s[j]` stays in the loop |
| polybench/doitgen | `kernel_doitgen` | interchange, loop-split | yes | no | 1 | 1 of 2 → 3 of 3 | reasoning | loops over p and s interchanged so that `C4[s][p]` runs along a row |
| polybench/mvt | `kernel_mvt` | local-accumulator, interchange | yes | no | 1 | 0 of 2 → 2 of 2 | mechanical + guard / reasoning | first nest: local accumulator; second nest (`A[j][i]`): interchange |
| polybench/gemver | `kernel_gemver` | interchange, local-accumulator | yes | no | 1 | 2 of 4 → 4 of 4 | mechanical + guard / reasoning | as mvt |
| polybench/gesummv | `kernel_gesummv` | local-accumulator | yes | yes | 1 | 0 of 1 → 1 of 1 | mechanical + guard | two local accumulators |
| polybench/symm | `kernel_symm` | interchange, scalar-expansion | yes | no | 1 | 0 of 1 → 3 of 3 | reasoning | j and k interchanged; the scalar `temp2` becomes one accumulator per column |
| polybench/syr2k | `kernel_syr2k` | interchange, local-accumulator | yes | yes | 1 | 1 of 2 → 2 of 2 | reasoning | k and j interchanged, then `C[i][j]` in a local over k |
| polybench/syrk | `kernel_syrk` | interchange, local-accumulator | yes | yes | 1 | 1 of 2 → 2 of 2 | reasoning | as syr2k |
| polybench/trmm | `kernel_trmm` | interchange, loop-split | yes | no | 1 | 0 of 1 → 2 of 2 | reasoning | j and k interchanged, scaling in a loop of its own |
| polybench/cholesky | `kernel_cholesky` | local-accumulator | no | yes | 1 | 0 of 2 → 2 of 2 | reasoning (no guard needed) | local accumulators; one array only, and the indices show the accumulator is never an element its loop reads |
| polybench/gramschmidt | `kernel_gramschmidt` | interchange, loop-split | yes | no | 1 | 0 of 4 → 3 of 5 | reasoning | the loop over j split in three and the loops over i moved outside it |
| polybench/lu | `kernel_lu` | reorder-elimination, interchange | no | no | 1 | 0 of 2 → 1 of 1 | reasoning | row i eliminated column by column (k outer) instead of element by element: same operations on each element in the same order, inner loop along a row |
| polybench/ludcmp | `kernel_ludcmp` | reorder-elimination, interchange | no | no | 1 | 2 of 4 → 3 of 3 | reasoning | as lu; the two substitution loops untouched |
| polybench/trisolv | `kernel_trisolv` | local-accumulator | yes | yes | 1 | 0 of 1 → 1 of 1 | mechanical + guard | `x[i]` in a local over its row |
| polybench/floyd-warshall | `kernel_floyd_warshall` | peel, hoist-load | no | no | 2 | 0 of 1 → 2 of 2 | reasoning | `path[i][k]` is read by every iteration and stored by iteration j == k: loop split there, the middle iteration kept as written |
| rodinia/hotspot3D | `computeTempCPU` | peel, hoist-invariant-index, hoist-global, merge-equal-invariants | yes | no | 2 | 0 of 1 → 1 of 3 | reasoning | x == 0 and x == nx-1 peeled; neighbour offsets depend on y, z only; global `amb_temp` into a local (guarded); equal-valued coefficients merged after the register rejection |
| rodinia/hotspot3D | `computeTempOMP` | peel, hoist-invariant-index, hoist-global, merge-equal-invariants | yes | no | 2 | 0 of 1 → 1 of 3 | reasoning | as computeTempCPU |
| rodinia/kmeans | `kmeans_clustering` | row-pointer | no | no | 1 | 1 of 10 → 2 of 10 | reasoning (argument, no guard) | row pointers of two `float **` matrices loaded before the loop; legal because the stored row comes from this function's own `calloc` |
| rodinia/leukocyte | `ellipsematching` | body-temporary | no | yes | 1 | 1 of 5 → 2 of 5 | mechanical | a scratch variable reused as loop temporary declared in the body instead |

"Mechanical" = a fixed recipe a pattern-matcher could apply once it knows the fact that makes it
legal. "Reasoning" = the rewrite needs an argument about the algorithm: which elements a loop can
touch, in what order each element receives its operations, what a value is equal to.

The kinds, counted over accepted rewrites:

| kind of rewrite | accepted rewrites using it |
|---|---:|
| interchange | 12 |
| local-accumulator | 9 |
| loop-split | 7 |
| peel | 3 |
| scalar-expansion | 2 |
| reorder-elimination | 2 |
| hoist-invariant-index | 2 |
| hoist-global | 2 |
| merge-equal-invariants | 2 |
| hoist-const-global | 1 |
| hoist-call | 1 |
| hoist-load | 1 |
| row-pointer | 1 |
| body-temporary | 1 |

No rewrite produced a nest for the GPU offload: the matmul-shaped nests of these programs are
either accepted already (2mm, 3mm, gemm, `k_matmul`) or triangular (syrk, syr2k, symm, trmm), and
triangular bounds are outside what a GEMM call computes.

### Where no rewrite was proposed

- **loops** `k_histogram`: hist[data[i]]++ is an indirect store (two iterations may hit the same bin); never accepted.
- **loops** `k_nbody_step`: every element is a struct member (b[j].x); the recogniser has no struct support and a struct-of-arrays layout would change the caller.
- **polybench/durbin** `kernel_durbin`: the two rejected loops read r[k-i-1] and y[k-i-1]: the counter runs backwards through one operand, which the vectoriser never accepts; no equivalent form avoids it.
- **polybench/deriche** `kernel_deriche`: all four rejected loops are recurrences (each iteration needs the value the previous one computed: ym1, ym2, yp1, yp2); two also run along a column.
- **polybench/nussinov** `kernel_nussinov`: the k loop is a maximum kept in an array element and reads table[k+1][j] down a column; a local accumulator would leave the column stride.
- **polybench/adi** `kernel_adi`: the rejected loops are recurrences (p[i][j] from p[i][j-1], v[j][i] from v[j+1][i]); nothing to vectorise without changing the algorithm.
- **rodinia/bptree** `kernel_cpu`: both innermost loops are tree searches: indirect subscripts through struct members with a conditional store; never accepted.
- **rodinia/backprop** `bpnn_adjust_weights`: interchanging k and j would give row-wise loops over w[k][] and oldw[k][], but that is only valid if no row of w or oldw overlaps delta, ly or another row; the rows are separate allocations behind float** and no cheap guard can test them all. Also a K&R definition, which the recogniser skips entirely.
- **rodinia/backprop** `bpnn_layerforward`: conn[k][j] is walked with k: one element from each separately allocated row (float**), i.e. a gather; interchanging would need one accumulator per unit and reorder nothing, but then the store l2[j] = squash(sum) (a call) blocks it; no accepted form.
- **rodinia/heartwall** `main`: every loop in main walks arrays through members of the `public` / `private` structs and calls the kernel; the arithmetic is in kernel.c (included by main.c), whose loops also take their bounds and arrays from struct members.
- **rodinia/kmeans** `find_nearest_point`: the loop calls euclid_dist_2 (whose own loop is accepted) and tracks the position of a minimum.
- **rodinia/lavaMD** `kernel_cpu`: the innermost loop works on arrays of structs (rA[i].x, fA[i].v, a struct temporary d) and calls exp() per pair; neither is ever accepted, and a struct-of-arrays layout would change the callers.
- **rodinia/leukocyte** `dilate_f`: the innermost loop reads the image through m_get_val (struct member, row pointer array) under bounds checks and a conditional maximum over two nested structuring-element loops.
- **rodinia/lud** `lud_diagonal_omp`: the first k loop could be interchanged with j to run along a row, but the block size is 16: the inner loops run at most 16 - i times, below the vectoriser's minimum of two vectors of 8 floats, so nothing would ever take the vector path; the second k loop walks a column.
- **rodinia/lud** `lud_omp`: the interior update (sum[j] += temp_left * temp_top), where the time goes, is accepted already; the two perimeter loops are sums of at most 15 terms with a column operand: below the vectoriser's minimum trip count and with a stride.
- **rodinia/myocyte** `main`: the loops in main allocate, read parameters and call the solver once per workload item; the arithmetic is in other files: ecc, cam and fin are long straight-line formulas with exp/pow and no loops, and embedded_fehlberg_7_8.c has short loops over the 91 equations through row pointers, which are not part of this unit.
- **rodinia/nn** `main`: the distance loop calls sqrt per record, reads struct members and stores under a condition; the k-nearest update loops have trip count k = 5.
- **rodinia/particlefilter** `particleFilter`: the loops over particles that are simple are accepted already; the rest call randu/randn/exp/log/roundDouble or search (findIndex).
- **rodinia/srad_v1** `main`: the two stencil loops address their neighbours through index arrays (iN[i], iS[i], jW[j], jE[j]): indirect subscripts. That these arrays hold i-1 / i+1 except at the border is a fact about values set elsewhere in main, and the loops with exp() are calls.

## 3. Verification

Every accepted rewrite passed, in this order: the recognisers accept more innermost loops than
before; the patched program and the original give identical output with gcc -O1 and with gpucc
-fvectorize on every input (PolyBench: MINI, SMALL, an odd-sized and a 1-sized data set, and
LARGE; Rodinia: the suite's workload plus two more sizes for the three programs that got a
rewrite; loops.c and lbm: their own workload, lbm also 9x8x11 and 8x8x8 grids); both programs
clean under `-fsanitize=address,undefined`; and, for the functions whose arguments are scalars and
arrays (all PolyBench kernels, both hotspot3D functions, `k_xorshift_mix`), 1000 random calls
of the function alone, original against rewrite, bit-identical in return value and in every byte
of the arena the pointers point into, plain and under the sanitizers. In about four trials of ten
two pointer arguments share a start or overlap partly, on purpose: that is what tests the guards.
Floating-point test values have full mantissas, so a reordered sum rounds differently and shows.
The other three (`kmeans_clustering`, `ellipsematching`, lbm's `step`) take `float **`, structs or
globals, which the harness cannot drive: they rest on the program runs and the sanitizers alone.

Rewrites whose gain exists only under `-fvectorize-fp-reassoc` are marked `fp-reassoc=yes` by the
tool (not by the model) and `apply` uses them only with that switch. The rewrite itself never
reorders a sum: with gcc and with gpucc without the switch it is bit-identical, checked as above.
With the switch the vectoriser reorders, and the output must agree with the original's to a
relative 1e-9 plus one unit of the last digit the program prints (PolyBench prints two decimals).

- functions with a reply: 43; replies read: 47
- no rewrite proposed: 19
- rewrites accepted: 24 (20 on attempt 1, 4 on attempt 2)
- replies rejected: 4 (recogniser: 3, fuzz-spec: 1)

### First proposals that a check rejected

Four replies of the 47 read were rejected; each function was accepted on its second attempt.

| function | rejected by | what was wrong | second attempt |
|---|---|---|---|
| hotspot3D `computeTempCPU` | recogniser: "out of vector registers" | the rewrite was correct but useless: the interior loop needed nine broadcast values (seven coefficients, `dt/Cap`, `ct*amb`) and the vectoriser keeps eight | `cw`, `cs`, `cb` replaced by the equal-valued `ce`, `cn`, `ct` (assigned together in the source), `dt/Cap` and `ct*amb` computed once: six values |
| hotspot3D `computeTempOMP` | the same | the same | the same |
| lbm `step` | recogniser: "out of vector registers" | reading `OMEGA` into a local was right, but the relaxation loop then needed nine broadcast values | loop split in two around a 19-element temporary: four values and five |
| floyd-warshall `kernel_floyd_warshall` | fuzz-spec (sanitizer inside the *original* function) | the rewrite was right; the fuzz ranges the model chose (weights from -1000) let the original itself overflow `int` on negative cycles, so the comparison meant nothing | same code, `n <= 12` and weights -5..1000 |

The floyd-warshall case is worth a second look. The first version of the tool reported it as
"fuzz mismatch", i.e. as a wrong rewrite: gcc compiles the two (equivalent) functions differently
once the input is undefined. Only running the sanitizer build first, and looking at whose code it
stops in, told the two situations apart. A checker that cannot tell "your rewrite is wrong" from
"your test is wrong" sends the model the wrong message.

No first proposal changed a program's results. That is one model on 24 functions; it says little
about a weaker model, and the checks must not depend on it. So:

### Controls: deliberately wrong rewrites

`scripts/llmrw/examples/controls/` holds eight replies with a mistake put in on purpose, each the
kind a careless or weaker model would make. All eight are rejected:

| control | the mistake | rejected by |
|---|---|---|
| atax-no-guard | local accumulator for `tmp[i]` without the no-overlap guard | fuzz (trial 4); all five program inputs pass |
| mvt-no-guard | loop interchange without guard | fuzz (trial 1); all five program inputs pass |
| mvt-fact-uncovered | the same, fact stated as needed but `covered: none` | unguarded-fact, before anything is compiled |
| floyd-hoist | `path[i][k]` read once per row (wrong when `path[k][k] < 0`) | fuzz (trial 54); all five program inputs pass |
| cholesky-index-slip | `A[k][j]` for `A[j][k]` | program output, gcc -O1, first input |
| gemver-two-sums | a row sum split into two partial sums (reorders a floating-point sum) | fuzz (trial 1); all five program inputs pass (the program prints two decimals) |
| hotspot-no-peel | interior loop also takes the last column | program output, first input |
| trisolv-sum-then-subtract | `b[i] - sum` instead of subtracting term by term | fuzz (trial 2); all five program inputs pass |

Five of the eight pass every run of the benchmark itself: the benchmark never calls its kernel
with overlapping arrays, never has a negative diagonal, and prints two decimals. The
function-level fuzz with overlapping pointers and bit-exact comparison is the check that carries
the safety argument; program output alone is not enough. (The checks run in the order of
section 3, so a control rejected by the fuzz has passed everything before it.)

### Faults found in the tool while doing this

- The tolerance for fp-reassoc runs was a pure relative 1e-9. PolyBench prints `%0.2lf`; a value on
  a rounding boundary prints differently after any change in rounding (21.79 / 21.80). Four correct
  rewrites (gesummv, syr2k, syrk, cholesky) were rejected until one unit of the last printed digit
  was allowed. Counted as tool faults, not as model attempts.
- The compile check treated implicit function declarations as errors; hotspot3D's own source has
  one. The check now applies only what the original file passes.
- During one run the shared scratch file system hit its quota. gcc's "error writing ...: Disk quota
  exceeded" was recorded as a build failure of the rewrite, and the unit's sidecar was removed.
  `check` now stops without recording anything when a message looks like a failure of the machine.
  A checker that rejects is safe; a checker that rejects for the wrong reason still loses work.
- The first fuzz values were multiples of 1/8, for which sums of products are exact and a
  reordered sum would not differ. Replaced by full-mantissa values; every rewrite and control was
  checked again with them.

## 4. Results

| program | data | reassoc switch | gcc -O3 s | gpucc s | gpucc + rewrites s | speed-up | of gcc -O3 before | after | gap closed | instructions before | after | time in the rewritten functions (before) | rewrite alone, recognisers off s | gcc -O3 on the rewritten source s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| loops | own | off | 0.496 | 0.924 | 0.893 | 1.03x | 1.86x | 1.80x | 7% | 14.22e9 | 11.95e9 | 17% | 2.128 | 0.505 |
| polybench/correlation | LARGE | off | 0.899 | 2.497 | 0.126 | 19.86x | 2.78x | 0.14x | all (now faster than gcc -O3) | 28.48e9 | 1.45e9 | 99% | 1.551 | 0.229 |
| polybench/covariance | LARGE | off | 0.921 | 2.572 | 0.128 | 20.15x | 2.79x | 0.14x | all (now faster than gcc -O3) | 27.38e9 | 1.56e9 | 99% | 0.981 | 0.188 |
| polybench/atax | LARGE | on | 0.0033 | 0.0162 | 0.0013 | 12.04x | 4.98x | 0.41x | all (now faster than gcc -O3) | 0.26e9 | 0.15e9 | 35% | 0.0052 | 0.0032 |
| polybench/bicg | LARGE | on | 0.0098 | 0.0098 | 0.0017 | 5.75x | 1.00x | 0.17x | all (now faster than gcc -O3) | 0.31e9 | 0.15e9 | 24% | 0.0047 | 0.0031 |
| polybench/doitgen | LARGE | off | 0.279 | 1.197 | 0.0393 | 30.45x | 4.29x | 0.14x | all (now faster than gcc -O3) | 13.62e9 | 1.03e9 | 98% | 0.558 | 0.0687 |
| polybench/mvt | LARGE | off | 0.0072 | 0.0211 | 0.0112 | 1.88x | 2.95x | 1.57x | 71% | 0.30e9 | 0.20e9 | 39% | 0.0062 | 0.0044 |
| polybench/gemver | LARGE | off | 0.0102 | 0.0232 | 0.0132 | 1.76x | 2.28x | 1.30x | 77% | 0.34e9 | 0.22e9 | 34% | 0.0127 | 0.0067 |
| polybench/gesummv | LARGE | on | 0.0041 | 0.0041 | 0.0007 | 5.94x | 1.00x | 0.17x | all (now faster than gcc -O3) | 0.17e9 | 0.12e9 | 9% | 0.0015 | 0.0011 |
| polybench/symm | LARGE | off | 0.613 | 1.203 | 0.305 | 3.95x | 1.96x | 0.50x | all (now faster than gcc -O3) | 27.15e9 | 3.50e9 | 97% | 1.057 | 0.368 |
| polybench/syr2k | LARGE | on | 0.780 | 1.634 | 0.133 | 12.26x | 2.09x | 0.17x | all (now faster than gcc -O3) | 33.29e9 | 1.41e9 | 97% | 0.953 | 0.447 |
| polybench/syrk | LARGE | on | 0.324 | 0.768 | 0.0478 | 16.06x | 2.37x | 0.15x | all (now faster than gcc -O3) | 21.01e9 | 0.74e9 | 96% | 0.516 | 0.409 |
| polybench/trmm | LARGE | off | 0.523 | 1.698 | 0.0506 | 33.56x | 3.25x | 0.10x | all (now faster than gcc -O3) | 16.30e9 | 1.10e9 | 98% | 0.600 | 0.0848 |
| polybench/cholesky | LARGE | on | 0.835 | 3.203 | 0.138 | 23.29x | 3.83x | 0.16x | all (now faster than gcc -O3) | 332.29e9 | 297.36e9 | 20% | 3.137 | 0.808 |
| polybench/gramschmidt | LARGE | off | 1.260 | 2.729 | 0.184 | 14.85x | 2.17x | 0.15x | all (now faster than gcc -O3) | 42.60e9 | 2.49e9 | 99% | 1.477 | 0.265 |
| polybench/lu | LARGE | off | 1.766 | 8.915 | 0.318 | 28.06x | 5.05x | 0.18x | all (now faster than gcc -O3) | 377.57e9 | 300.15e9 | 40% | 2.314 | 0.506 |
| polybench/ludcmp | LARGE | off | 1.654 | 4.193 | 0.338 | 12.40x | 2.54x | 0.20x | all (now faster than gcc -O3) | 275.04e9 | 220.24e9 | 33% | 2.408 | 0.485 |
| polybench/trisolv | LARGE | on | 0.0015 | 0.0049 | 0.0008 | 6.04x | 3.24x | 0.54x | all (now faster than gcc -O3) | 0.13e9 | 0.10e9 | 16% | 0.0048 | 0.0016 |
| polybench/floyd-warshall | MEDIUM | off | 0.0544 | 0.234 | 0.0102 | 22.84x | 4.30x | 0.19x | all (now faster than gcc -O3) | 5.00e9 | 0.28e9 | 93% | 0.194 | 0.0134 |
| rodinia/hotspot3D | own | off | 0.383 | 0.919 | 0.0770 | 11.94x | 2.40x | 0.20x | all (now faster than gcc -O3) | 67.49e9 | 16.40e9 | 71% | 0.796 | 0.0980 |
| rodinia/kmeans | own | off | 1.021 | 2.647 | 2.190 | 1.21x | 2.59x | 2.15x | 28% | 75.89e9 | 65.56e9 | 13% | 2.362 | 1.053 |
| rodinia/leukocyte | own | on | 1.339 | 2.386 | 2.142 | 1.11x | 1.78x | 1.60x | 23% | 133.63e9 | 131.74e9 | 7% | 2.716 | 1.343 |
| speclike/lbm | own | off | 1.528 | 4.014 | 2.819 | 1.42x | 2.63x | 1.85x | 48% | 65.55e9 | 47.54e9 | 87% | 4.559 | 1.469 |

Reading the table:

- **Same compiler, same flags, with and without the sidecar**: geometric mean speed-up 7.6x over the
  23 programs that got a rewrite; 16 of them by 5x or more. Before, these programs ran at 2.58x the
  time of gcc -O3 (geometric mean); after, at 0.34x. 17 of 23 are now faster than gcc -O3 compiling
  the *original* source, so for them the gap is closed and more. The exceptions: loops (1.86x -> 1.80x), polybench/mvt (2.95x -> 1.57x), polybench/gemver (2.28x -> 1.30x), rodinia/kmeans (2.59x -> 2.15x), rodinia/leukocyte (1.78x -> 1.60x), speclike/lbm (2.63x -> 1.85x).
- **Most of that is the rewrite, not the recogniser, and gcc benefits too.** Column "rewrite
  alone": the rewritten source compiled by gpucc with the vectoriser off is already 1.7x faster
  than the original (geometric mean, loops.c left out because that column turns off every vector
  loop of the file). Column "gcc -O3 on the rewritten source": gcc gains 2.1x from the same
  rewrites. Loop interchange turns a walk down a column of a 2000-wide matrix (a new cache line, often a
  new page, per element) into a walk along a row; a local accumulator removes a store and a reload from every
  iteration. gcc -O3 does neither here, because both are only legal if the arrays do not overlap,
  which the guard tests at run time and gcc does not assume.
- **Against gcc on the same rewritten source** gpucc is at 0.72x of gcc -O3's time (geometric mean):
  ahead where the vectoriser applies, because this gcc baseline is plain `-O3` for generic x86-64
  (SSE2, two doubles per vector) and gpucc emits AVX2 with two to four vectors per pass; behind on
  kmeans, leukocyte, mvt, gemver and loops.c, where most of the time is in code no recogniser
  touches. The comparison that would be fair to gcc under the reassociation switch, `gcc -O3
  -ffast-math -march=native` on the rewritten source, was not run.
- **Reassociation**: the rows with the switch "on" (atax, bicg, gesummv, syr2k, syrk, cholesky,
  trisolv, leukocyte) get their gain from floating-point sums the vectoriser may only split under
  `-fvectorize-fp-reassoc`; results then agree to rounding, not bit for bit. Without the switch
  those entries are not applied at all. `gcc -O3 -ffast-math` on the original source was measured
  next to them and gains nothing on the PolyBench ones (the memory accumulator blocks it); on
  leukocyte it is 2.2x faster than plain gcc -O3 (0.606 s), far ahead of gpucc there.
- **Instruction counts are whole-program**, initialisation included. For cholesky, lu and ludcmp
  PolyBench's own set-up is an O(n^3) loop that dwarfs the kernel, which is why their counts move
  little while the kernel time (the columns in seconds) drops 12x to 28x. "Time in the rewritten
  functions" is kernel time over whole-program time for PolyBench, and the share of profiler
  samples in the function for the others.
- **Small kernels**: atax, bicg, mvt, gemver, gesummv and trisolv run for 1 to 25 ms at LARGE. Their
  ratios are real but rest on millisecond timings.
- **mvt and gemver** are slower with the vectoriser on than with the rewrite alone (11 ms against
  6 ms for mvt). Their entries are not fp-reassoc (one of their two loops gains without it), so the
  run was made without the switch and the reduction loop stays scalar; inside a function that also
  holds vector code that scalar loop came out slower. Not investigated; worth a look on the vector
  branch.
- **loops.c**: only `xorshift_mix` changed: 116.7 ms -> 87.1 ms (gcc -O3: 81.2 ms). What remains is
  the hash recurrence.
- **lbm**: 1.4x from vectorising the relaxation loop; the gather loop, which no rewrite reaches, is
  the rest of the step.

## 5. What failed, and what the step cannot do

- **Whole classes of loop are out of reach of any equivalent rewrite**: recurrences (deriche, adi,
  seidel-2d, prefix sums, the hash in xorshift), gathers and histograms (srad's neighbour index
  arrays, lbm's streaming step, `hist[data[i]]`, leukocyte's image sampling), arrays of structs
  (nbody, lavaMD, heartwall), loops whose body is a call (`exp`, `sqrt`, `log`: particlefilter,
  srad, nn), backwards operands (durbin). 19 of the 43 prompts ended in "no rewrite", and those 19
  functions hold most of Rodinia's run time. On Rodinia the step moved 3 programs of 12, one of
  them by a lot (hotspot3D 11.9x) and two by 10 to 20 %.
- **Facts no cheap guard can test.** backprop's weight update would vectorise after an interchange,
  but that is legal only if no row of two `float **` matrices overlaps two vectors or another row.
  Hundreds of separately allocated rows cannot be tested at function entry. The model said so and
  proposed nothing. kmeans has the same shape and was rewritten only because the rows in question
  are allocated by the function itself: an argument from reading the code, which the tool cannot
  check except by running the program (3 inputs, sanitizers, no fuzz: the function takes
  `float **`). That one accepted entry rests on less evidence than the others and is marked so here.
- **Short trip counts.** Rodinia lud works on 16x16 blocks, x264 on 4- to 16-pixel rows. A rewrite
  into the accepted form is possible and pointless: the vectoriser wants two full vectors.
- **Macro-generated functions** (all of x264's pixel functions) have no text to replace.
- **Register pressure in the vectoriser** rejected three correct first attempts (nine invariants).
  The retries found ways round it, but this is the recogniser's limit leaking into the prompt.
- **Function-level guards duplicate the function** (original clone, fast clone, dispatcher). Fine
  for kernels, wasteful for a 150-line function with one hot loop (kmeans_clustering).
- **Loop counts understate and overstate.** After the rewrites 85 of 189 innermost loops of the hot
  functions are accepted (45%, from 30%; with fp-reassoc 54%, from 34%), but a loop "accepted"
  by the text matcher may still run scalar (seidel-2d and prefix_sum are accepted and never take
  the vector path: each iteration reads what the previous one stored).

## 6. Recogniser extensions that would make rewrites unnecessary

Ordered by how many of the rewrites above each would replace. None of these was made here (the
vectoriser belongs to the `vector` branch); the first four are cheap.

| extension | replaces | notes |
|---|---|---|
| Promote an invariant element used as accumulator (`x[i] += A[i][j] * y[j]` over `j`) to a register, adding "the element lies outside every range the loop reads" to the run-time guard | the local-accumulator rewrites: atax, bicg, gesummv, trisolv, mvt (first nest), gemver (last nest), cholesky, and the inner step of syrk / syr2k | the guard the model wrote by hand is exactly this test; the vectoriser already has the pointers. Biggest single item: 9 of the 24 rewrites |
| Treat `static const` scalars (and any `const`-qualified object) as invariant in loops that store | lbm | a store cannot change them in a defined program |
| Read a non-const global scalar once before the loop, with "the global is outside every stored range" in the guard | hotspot3D's `amb_temp` | same shape as the invariant-element test that exists |
| Spill broadcast invariants: when more than eight are needed, keep the rest in memory operands (`vmulpd ymm, ymm, [rsp+k]`) or recompute cheap ones | the three "out of vector registers" rejections (hotspot3D twice, lbm) | also: recognise that two invariants are the same variable or were assigned together |
| `abs`, `fabs`, `sqrt` (and `labs`) as expression operators (`vpabsd`, `vandpd`, `vsqrtpd`) | x264 SAD, part of correlation's standard-deviation loop, several Rodinia loops | hip-port already wants `abs` / `fabs` / `sqrt` inlined for scalar code |
| A lower trip-count threshold with a masked or 128-bit remainder (16 bytes at a time for 8- and 16-wide blocks) | x264 SAD / SSD / variance rows, Rodinia lud's 16x16 blocks | needs AVX-512 masks or an SSE-width body |
| A temporary assigned in the body but declared outside (`sum = Grad[n] - mean; var += sum * sum;`) when it is dead after the loop | leukocyte | needs "not read after the loop": the rewriter sees the whole function text |
| `float **` matrices: load the row pointer before the loop, with the row-pointer cell in the guard's overlap tests | kmeans; makes backprop's loops at least reachable | type-based reasoning (a `float` store cannot change a `float *`) is not something this compiler assumes, so it has to be a test |
| K&R function definitions in the rewriter's scanner | Rodinia backprop (14 loops never looked at) | parsing only |
| Peel the iterations in which a `?:` index selects the boundary (`x == 0 ? c : c - 1`) | hotspot3D | a classic; one first and one last iteration |
| Loop interchange for a perfect nest whose inner counter is the first subscript, legality by run-time overlap tests of the stored array against the others | mvt and gemver second nests, trmm, doitgen | the legality argument "each element receives its operations in the same order" holds whenever the stored element depends on the outer counter only; the remaining interchanges (correlation, covariance, gramschmidt, symm) also need loop distribution |

Also worth passing on: `tests/hip/vector/forms.c` could take the 24 accepted rewrites as extra
cases (they are real loops that passed), and the report's reasons are good enough to drive a model:
all four retries were steered by the rejection text alone.

What stays with a rewriting step even after all of these: loop interchange and distribution that
are only legal under a no-overlap fact (correlation, covariance, doitgen, trmm, gramschmidt, symm,
mvt, gemver), the reordered elimination of lu / ludcmp, and the peeling in floyd-warshall and
hotspot3D. Those are the cases with the largest gains.

## 7. One file format with the profiler branch

The sidecar uses the profile format of docs/profile.md (branch `profiler`): first line
`gpucc-profile 1`, `#` comments, `[unverified]` claims with the `<file> <function> +<line>` key.
Added: a `[rewrites]` section (`rewrite` record, `guard` records, the replacement text on lines
starting with `| `). `prof_load` skips record words it does not know and leaves any section but
`[unverified]` to the same parser, so such a file already loads as a profile; the run-time
profile writer keeps lines it does not own. For the two to be one format, docs/profile.md needs:

1. a rule that a line starting with `|` continues the record above it (the format is otherwise
   one record per line), and that readers skip sections they do not know;
2. `key=<hash>` as a second kind of key. Profile counts are keyed by position (`+line`) so that
   they survive edits elsewhere; a rewrite must *not* survive an edit of its function, so it is
   keyed by the function's text;
3. the fields `needed=yes|no` and `covered=guard|recogniser-guard|none` on `[unverified]` lines,
   next to the `a=` / `b=` fields `scripts/hints/hints.py` writes for `noalias`. Here a fact's
   position is `+0` (the whole function); a production version should carry the loop's `+line`;
4. `src=predicted` on `rewrite` lines as on predictions, plus `checks=` naming what verified them.

`scripts/hints/` and `scripts/llmrw/` have the same shape (prompts out, replies in, optional
OpenAI-compatible `ask`) and could share the function finder, the site keys and the `ask` command.

## 8. In the compiler instead of a wrapper

The experiment applies rewrites with `llmrw.py cc`, which patches a temporary copy of the source.
An in-compiler hook would sit in `src/frontend.cu` immediately before `offload_rewrite_pp` and
`vectorize_rewrite_pp` (same place, same manner: preprocessed text to the host, edited, back):

- `-fhints=<file>` (default: `<source>.gpucc-hints` when it exists) parsed once by the driver;
- the hook walks the function definitions of the preprocessed text (the vectoriser's scanner
  already does), hashes each one, and replaces those with a matching entry;
- consequence: the key and the replacement must both be in **preprocessed** form. `check` should
  then store, per entry, the preprocessed replacement and the hash of the preprocessed original
  for each configuration it verified. That also closes the gap named in the README (a macro
  changed in a header changes the preprocessed text, so the entry goes stale by itself);
- cost per compile: one hash over the text that is already on the host for the other two
  rewrites; nothing when the switch is off or no sidecar exists;
- fp-reassoc entries only when `-fvectorize-fp-reassoc` is on, as now.

## 9. A production version

**Cost per function.** The prompt is a fixed part (`catalogue.md`, 9.9 kB, about 2,500 tokens,
identical for every function and therefore cacheable) plus the function as written, as
preprocessed, and its loop report: 14.3 kB on average over the 43 prompts here (about 3,700
tokens), 48 kB for the largest. A reply with a rewrite is about 1.7 kB (500 tokens of answer,
plus whatever the model spends thinking). This experiment: 43 functions, 47 replies, roughly
175,000 tokens in and 20,000 out, before reasoning tokens. The check takes longer than the model:
about a minute per PolyBench function (five data sets up to LARGE, three builds each, sanitizers, fuzz), several
minutes for a Rodinia program with 40 source files.

**Caching.** The sidecar is the cache: one entry per function, keyed by the hash of its text.
A build looks functions up and never calls the model; only a function whose hash is not in the
file (new or edited) goes to the model, offline, between builds. Entries that ended in "no
rewrite" should be stored too (they are not yet: 19 functions here would be asked again), with the
recogniser's version in the key, because a better recogniser changes both what needs rewriting
and what a rewrite achieves. Each accepted entry should record the configurations it was verified
under.

**What must be in place before it is routine.**

1. The in-compiler hook of section 8, keyed on preprocessed text.
2. A fuzz harness for more signatures (`float **`, structs, globals), or a rule that a function the
   harness cannot drive gets no rewrite. In the controls, five of eight wrong rewrites passed every
   run of the benchmark and were caught only by the fuzz.
3. Inputs. The checks are as good as the unit's inputs and the fuzz spec, and the fuzz spec comes
   from the model. A wrong spec is caught when it leaves the original's defined range (the
   sanitizer sees it) but not when it is too narrow: sizes that never reach the vector loop, values
   that never trigger the special case. The tool should measure coverage of the rewritten
   function under the fuzz and refuse a rewrite whose new lines did not run.
4. Per-loop guards and per-loop replacement instead of three copies of the function.
5. A patch format for large functions. The model returned whole functions; for the 150-line
   kmeans function that is 150 lines of transcription to change four.

**Where a weaker local model would likely fail** (marked from the experience of doing these by
hand; the scoring against Qwen4 / Glimmer has not been run):

- *Would probably manage, perhaps with a retry*: the mechanical ones: local accumulator (atax,
  bicg, gesummv, trisolv, cholesky), body temporary (leukocyte), const global (lbm, first step),
  simple loop split (xorshift). 8 of 24. The typical slip is forgetting the guard; the fuzz catches it on the
  first overlapping trial and the retry message says what to add.
- *Coin toss*: plain interchanges with a guard (mvt, gemver, trmm, doitgen, syrk, syr2k).
  6 of 24. The move is standard; the model must see which arrays the guard has to separate and that each
  element keeps its order of operations.
- *Unlikely*: lu and ludcmp (reordering an elimination), floyd-warshall (the obvious hoist is wrong
  and passes every benchmark input), symm (scalar expansion plus interchange), gramschmidt
  (distribution across a dependence), correlation / covariance (four coordinated changes),
  hotspot3D twice (peeling, plus noticing that three coefficients equal three others), kmeans (an
  argument from where memory was allocated). 10 of 24, and they include the largest gains.
- *Independent of rewriting skill*: writing a fuzz spec that stays inside the original's defined
  behaviour and still exercises the rewrite, and saying "no rewrite" instead of inventing one. A
  model that proposes something for each of the 19 hopeless functions costs checker time only;
  nothing wrong gets through, as long as the checks above stand.

Because wrong proposals are filtered, a weaker model costs coverage and retries, not correctness.
That is the property that makes it reasonable to try a local model here at all.

## 10. Not done

- The model was one model, and it was also the author of the tool. The prompts were written
  before the replies, and attempts were not tuned against the recogniser beyond the tool's own
  retry loop, but an independent run (another model, or the same one through `llmrw.py ask`) is
  what would make the attempt counts a measurement.
- No run through `--endpoint`: no network use and no model server were allowed here. `ask` is
  written and untested.
- No in-compiler hook: `llmrw.py cc` patches a temporary copy of the source.
- No rewrite targeted the GPU offload.
- x264: inventory only. xz and the Olden programs of the speclike set: not looked at (no array
  loops of the recognised kinds).
- Rodinia: one file per program was inventoried. For three programs that is not where all the
  time goes: leukocyte's second hot file (`track_ellipse.c`, the MGVF iteration), heartwall's
  `kernel.c` (included by main.c) and myocyte's solver (`embedded_fehlberg_7_8.c`: 29 short loops
  over 91 equations through row pointers, a candidate for the row-pointer rewrite) were not made
  units.
- Speed was measured for the programs with accepted rewrites only, on the `vector` branch's
  compiler, which predates loop-invariant hoisting and the later register work on hip-port; the
  "before" column would be lower on a merged compiler and the ratios smaller.
- `gcc -O3 -ffast-math -march=native` on the rewritten sources: not measured.
- Per-loop time shares: the shares given are per function.
- The regression gate was run on the one commit that touches the compiler (the report switch);
  the later commits change `scripts/` and `docs/` only.

## Licences of the excerpts

`scripts/llmrw/examples/` contains prompts, replies and sidecars, which quote single functions:

- `polybench/`: functions from PolyBench/C 4.2.1, under its licence (Ohio State University
  Software Distribution License, BSD-style; `LICENSE.txt` in the PolyBench distribution);
- `rodinia/`: functions from Rodinia 3.1 (`openmp/`), under the Rodinia licence (University of
  Virginia, BSD-style; `LICENSE` in the distribution);
- `loops/`, `speclike/lbm`, `src/speclike_lbm.c`: this repository's own code, MIT.

No whole upstream file is stored. x264 (GPL) is described in the text only; nothing of it is in
the repository.
