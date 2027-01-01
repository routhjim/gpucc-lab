# AMD's own compiler (AOCC): what it does for Zen 4, and what of it is worth having here

Question: AMD ships an optimising C compiler of its own. What does it do for Zen 4 that gcc -O3 and gpucc do not, and what should gpucc take over as an idea?

AOCC itself was **not** installed or run: its licence has to be accepted by a person (last section). What it does is taken from AMD's public documents, and only the ideas: no text, no code.
What could be measured was measured with two stand-ins that are free: the clang 22 of the ROCm toolchain, which compiles for x86-64 and has AMD's upstream scheduling model for Zen 4 but none of AOCC's additions, and gcc 16 with `-march=znver4`.

## Short answer

1. **Straight-line code put into vectors** (no loop: four subtractions, four additions in a row) is the largest thing clang has and we do not. Without it clang's x264 takes 1.8 times the cycles, its power 1.1 times. AMD improved this very pass.
2. **A call that only reads memory is made once, not in every turn of a loop.** clang does it, gcc does not, and we did not: 20 times faster on treeadd. In small form it is `strlen(s)` in a loop's condition. Cheap to build here. **Built**, see "Calls that only read".
3. **AMD's best-known trick, structures taken apart and made smaller, has little left to give on our programs**: the small pointers ([ptr32.md](ptr32.md)) are the part of it that pays, and ours go further (they need no promise from the programmer).
   Its relative, turning an array of records into an array per member, paid on the one program that has such an array (lbm, by hand).
4. Most of the distance to clang is not a trick at all: values kept in the frame, as with gcc ([common-gaps.md](common-gaps.md)).

## What AMD says AOCC does

Sources: AOCC user guide 4.2 (publication 57222), the flag descriptions AMD gave to SPEC for AOCC 5.0 (spec.org, `aocc500-flags`), the quick reference for EPYC 9004, the AOCC 6.0 web page (based on LLVM 21.1.8), and the talk "An Introduction to
AMD Optimizing C/C++ Compiler" (D. Das, European LLVM meeting 2018). AMD gives **no number for any single optimisation** in them; the talk has only SPEC totals. The columns for gcc and gpucc are from their documents and from memory, not tested one by one.

"Whole program" means: only with `-flto`. Most of it is off unless asked for.

| optimisation | for which programs, as AMD describes it | on by itself? | gcc -O3 | gpucc |
|---|---|---|---|---|
| **Memory layout** | | | | |
| structures taken apart (hot and cold members in arrays of their own), dead members removed, members reordered | large arrays of structures of which a loop uses a few members | no, whole program | no | no |
| pointers in structures stored in 32 or 16 bits | linked data | no, whole program | no | 32 bits, by default |
| 64-bit integers in structures stored in 32 or 16 bits; two levels check that values fit, two others do not | the same | no, whole program | no | no |
| one-dimensional array of records stored member by member (`a[i]` becomes `a[(i%m)*n + i/m]`) | lattice-Boltzmann is the example in the talk | no, whole program | no | no |
| computations on array elements that nobody reads, or that are zero, left out | not said | no, whole program | no | no |
| allocator of its own (from jemalloc), huge pages | many allocations | a library to link | no | with small pointers only |
| **Loops** | | | | |
| exchange, fusion, distribution, tiling, strip-mining | numerical nests | with `-zopt` | partly | exchange |
| a condition that stays the same on one path taken out of the loop; also by how often a condition is tested | loops with flags | with `-zopt` / `-Ofast` | whole conditions only | no |
| loop split where the counter passes a value, also a value known from the caller | `if (i < k)` in a loop | -O3 | yes | yes |
| two versions of a loop, with and without overlapping pointers, to move loads out | pointer arguments | with `-zopt` | no | for vector loops |
| function copied for arguments that do not overlap | the same | no | no | no |
| **Vectors** | | | | |
| every second, third... element; gather and scatter where it pays | pixels, complex numbers | option | partly | partly |
| loops with conditions: compare as a vector, then masked instructions, skipped when no element needs them | searches, sparse updates | -O3 | partly | partly, no masks |
| the rest of a loop in smaller vectors | short loops | LLVM's default | yes | no |
| straight-line code, also with operands in another order | media code | LLVM's default, more with `-zopt` | yes, weaker | no |
| sums of absolute differences, averages as one instruction | video | LLVM's default | yes | yes |
| `sin`, `exp`, `pow`... on vectors from AMD's library | numerical code | option, and the library | with `-ffast-math` | no |
| **Calls** | | | | |
| recursive functions put into themselves, up to 10 deep | tree walks | option | yes | 3 deep |
| call through a pointer turned into a test and a direct call; function copied per function pointer | callbacks such as `qsort`'s | option, whole program | with a profile | no |
| **Single instructions** | | | | |
| `prefetch` in tight loops | large arrays | no | no | no |
| stores past the cache when the loop is known to be long | copies, fills | no | no | no |
| no fused multiply-add in a chain of additions | sums of products | option | yes, tuned | not generated by default |
| approximate `1/x` and `1/sqrt(x)` with one correction | with `-ffast-math` | option | the same | no |
| a constant used often kept in a register | code size | option | yes | partly |
| conditions reordered, cheap one first | `a() && b` | the simple form | no | no |

For Zen 4 with gcc, AMD's sheet recommends `-O3 -march=znver4`, and as extras `-flto`, unrolling of all loops, `-fprefetch-loop-arrays` and a profile.

AMD's upstream description of the processor in LLVM (`X86.td`, Zen 4) says what its authors think matters: compare and jump together (they fuse); `lzcnt`, `sqrt`, variable shuffles and long NOPs are fast; 64-bit division is slow (test for small
operands first); `sbb r,r` breaks a dependency; `vpcompress` to memory is very slow; `vpcompress` and `vpexpand` wait for the old value of their target; `vzeroupper` is needed. We never emit `vpcompress`; we do divide 64-bit numbers without the test. AMD's Zen 4 optimisation guide (57647) could not be fetched;
what docs/placement.md cites from it is all this study knows of it.

## Measured: clang and gcc for Zen 4

`scripts/gccstudy/compilers.py`, second machine (the same processor), **one run each, several other jobs running**. Take differences under 10% in cycles as zero, and single results of up to 30% with care: `xz` by the same clang took 3.1 and 5.5 G cycles in two runs, zstd
0.37 and 0.61. Instructions are exact. gpucc is batch3 (1ce9909). FMA contraction is off for all. Ratios to gcc -O3; z: `-march=znver4`. PolyBench at MEDIUM size. Left out: Rodinia's nn did not run in this set-up, myocyte was not tried.

| program | gcc -O3, M cycles | gccz, cycles | clang, cycles | clangz, cycles | gpucc, cycles | gccz, instr. | clang, instr. | clangz, instr. | gpucc, instr. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| zlib | 1326 | 0.86 | 0.93 | 1.39 | 0.98 | 0.78 | 0.80 | 0.76 | 0.95 |
| zstd | 371 | 1.01 | 0.99 | 0.96 | 1.59 | 1.04 | 1.03 | 0.96 | 1.49 |
| lua | 423 | 1.18 | 1.32 | 0.94 | 1.03 | 1.03 | 1.07 | 1.03 | 1.29 |
| sqlite | 1741 | 1.05 | 0.99 | 1.01 | 1.27 | 1.05 | 1.06 | 1.06 | 1.35 |
| mbedtls | 1022 | 0.88 | 0.81 | 0.90 | 1.04 | 0.85 | 0.91 | 0.74 | 0.84 |
| x264 | 2462 | 0.78 | 0.60 | 0.80 | 1.52 | 0.81 | 0.92 | 0.70 | 1.57 |
| xz | 5018 | 1.12 | 1.10 | 1.11 | 1.58 | 1.00 | 1.01 | 0.99 | 1.35 |
| lbm | 11925 | 0.97 | 1.18 | 1.05 | 1.40 | 0.84 | 1.22 | 1.07 | 1.65 |
| bh | 1480 | 1.41 | 1.56 | 1.35 | 1.28 | 0.69 | 1.00 | 0.72 | 1.52 |
| em3d | 902 | 0.40 | 0.63 | 0.99 | 0.62 | 0.37 | 1.00 | 1.00 | 1.04 |
| power | 1683 | 1.01 | 0.77 | 0.80 | 1.22 | 0.78 | 0.83 | 0.63 | 1.94 |
| tsp | 717 | 1.06 | 1.08 | 1.08 | 0.86 | 0.95 | 1.01 | 0.87 | 1.65 |
| bisort | 1422 | 0.86 | 0.73 | 0.73 | 0.67 | 1.00 | 0.99 | 0.97 | 1.56 |
| health | 811 | 0.98 | 0.99 | 1.13 | 0.64 | 1.01 | 1.14 | 1.14 | 1.11 |
| mst | 1070 | 1.04 | 0.94 | 0.98 | 1.01 | 1.00 | 1.06 | 1.05 | 1.76 |
| perimeter | 349 | 1.01 | 0.95 | 1.54 | 1.99 | 1.01 | 1.14 | 1.13 | 1.41 |
| treeadd | 2028 | 0.96 | 0.12 | 0.12 | 1.27 | 1.00 | 0.19 | 0.19 | 2.19 |
| voronoi | 2194 | 1.00 | 1.00 | 0.98 | 0.92 | 0.98 | 0.98 | 0.95 | 1.25 |
| backprop | 55 | 0.99 | 1.31 | 1.30 | 0.98 | 0.97 | 0.98 | 0.94 | 1.19 |
| b+tree | 3087 | 0.28 | 0.78 | 0.81 | 0.73 | 0.28 | 0.85 | 0.88 | 1.08 |
| heartwall | 51812 | 1.01 | 1.00 | 1.01 | 1.11 | 0.80 | 1.50 | 1.49 | 2.67 |
| hotspot3D | 7771 | 0.89 | 1.00 | 0.82 | 0.47 | 0.90 | 1.03 | 0.78 | 0.41 |
| kmeans | 6636 | 0.97 | 1.24 | 1.22 | 1.12 | 0.81 | 1.10 | 1.04 | 1.13 |
| lavaMD | 6679 | 0.96 | 1.10 | 1.09 | 1.16 | 0.97 | 1.05 | 1.06 | 1.40 |
| leukocyte | 27788 | 1.00 | 1.05 | 1.02 | 1.11 | 0.99 | 0.99 | 0.96 | 1.21 |
| lud | 2925 | 0.84 | 1.11 | 1.48 | 1.02 | 0.74 | 1.07 | 0.84 | 1.09 |
| particlefilter | 1050 | 1.02 | 0.52 differs | 0.61 differs | 1.60 | 0.99 | 0.61 | 0.59 | 1.11 |
| srad_v1 | 1138 | 0.39 | 0.64 | 0.44 | 0.40 | 0.40 | 0.63 | 0.27 | 0.36 |
| **others, mean** | | 0.88 | 0.88 | 0.92 | 1.03 | 0.82 | 0.93 | 0.83 | 1.25 |
| cholesky | 183 | 0.98 | 0.99 | 1.18 | 1.38 | 0.56 | 0.80 | 0.26 | 1.86 |
| deriche | 15 | 0.95 | 0.98 | 0.96 | 1.33 | 0.82 | 0.83 | 0.50 | 0.91 |
| floyd-warshall | 261 | 0.76 | 0.83 | 0.72 | 0.18 | 1.00 | 0.83 | 0.70 | 0.19 |
| adi | 278 | 0.99 | 0.78 | 0.72 | 0.88 | 0.79 | 0.92 | 0.63 | 1.78 |
| fdtd-2d | 17 | 0.69 | 1.02 | 0.68 | 0.77 | 0.23 | 0.89 | 0.19 | 0.45 |
| **PolyBench, mean** | | 0.84 | 0.99 | 0.88 | 0.59 | 0.59 | 0.88 | 0.42 | 0.61 |

Where clang beats both gcc builds and gpucc, and it is more than noise: **treeadd** (8 times), **x264**, **power**, **adi**. mbedTLS (0.81) is within reach of the noise. gcc for Zen 4 is far ahead of everybody in **b+tree** (0.28): search loops with vector compares and masks.

`differs`: output not equal to gcc -O3's. gpucc's was equal everywhere. Only particlefilter differs, and **clang's 0.52 there is not a gain**: its search loop `findIndex` has the same six instructions as ours and runs 470 instead of 800 million times.
The program multiplies two random numbers from calls whose order C leaves open, presumably that is why; so clang works on other data.

### clang with single passes off

Million cycles / million instructions, one run each:

| | -O3 | no straight-line vectors | no loop vectors | no unrolling |
|---|---:|---:|---:|---:|
| x264 | 1430 / 5477 | 2536 / 11272 | 2039 / 7209 | 2104 / 7026 |
| power | 1288 / 1417 | 1419 / 1472 | 1289 / 1417 | 1704 / 2992 |
| adi | 216 / 204 | 215 / 207 | 214 / 204 | 231 / 221 |
| mbedtls | 787 / 3746 | 827 / 3747 | 787 / 3746 | 785 / 3786 |

With `-march=znver4`: x264 1321 / 4158, without straight-line vectors 2535 / 11155. In SQLite, zstd and xz none of the three changes the instructions by more than 4%.

## The functions where clang beats us most

Million cycles by samples, one run (`funcdiff.py` of the common-gaps study, clang -O3 without `-march`).

| function | ours | clang | what differs in the machine code | technique | elsewhere too? |
|---|---:|---:|---|---|---|
| treeadd `TreeAdd` | 2695 | 44 | the same function, called once instead of 100 times from `main` | calls that only read | `strlen` in loops; see below |
| power `optimize_node`, `make_orthogonal` | 2040 | 1283 | `P` and `Q` are one register of two doubles: one division instead of two; all loops over 2 elements written out; globals not reloaded | straight-line vectors; values kept in registers | x264 |
| zstd `ZSTD_decompressSequences_body` | 226 | 124 | 18 of 63 extra instructions are frame accesses | registers | all integer programs |
| zstd `..._doubleFast`, `ZSTD_encodeSequences_body` | 257 | 183 | frame accesses, address arithmetic | registers | same |
| SQLite `sqlite3RunParser` | 484 | 162 | parser inlined into one loop, state in registers | registers, inlining | |
| x264 `x264_pixel_satd_8x4` | 497 | 278 | 8 pixel differences and the butterflies as vectors of 4 | straight-line vectors | `pixel_hadamard_ac` 124 / 68, `sub8x8_dct8` 42 / 16, `hpel_filter` 63 / 20 |
| x264 `get_ref`, `pixel_avg` | 328 | 167 | vectors without a frame | loop vectors | `mc_weight` 45 / 4 |
| x264 `sub4x4_dct` | 199 | 50 | differences computed without a buffer and a loop | unrolling, buffer in registers | `x264_pixel_sad_8x8` 61 / 9 |
| adi `kernel_adi` | 240 | 213 | `a*p + b` computed once for the two divisions, row addresses not computed again | common values in a block | lavaMD, bisort |

(lbm: 10206 against 8300 for the whole program, frame accesses and moves in `step`. Totals of functions that clang inlined elsewhere are compared by hand.)

## By hand

| technique | program | before | after | |
|---|---|---:|---:|---|
| calls that only read | treeadd 22, gpucc | 3152 | 154 | -95%; the loop around the call made to run once |
| records stored member by member | lbm, gpucc | 16891 | 11416 | -32%, although it executes 29% more instructions |
| | lbm, gcc -O3 | 12058 | 11379 | -6% |
| stores past the cache (one double at a time) | lbm, gcc -O3 | 12058 | 17630 | **+46%** |
| straight-line vectors | x264, clang, by switch | 2536 | 1430 | -44% |
| | power, clang, by switch | 1419 | 1288 | -9% |

Million cycles, one run each. The lbm rows are one program of our own, and why gpucc gains five times as much as gcc was not looked into.

## Ranked

| | technique | where it pays | effort | place in gpucc | by itself? |
|---|---|---|---|---|---|
| 1 | straight-line code in vectors, from groups of neighbouring loads or stores | x264 (up to -44% in clang), power -9% | large: a new pass; integer widths 8 to 32 and doubles, with shuffles | behind the loop vectoriser as a text pass for the simple groups; the general form needs values by name (register redesign) | yes |
| 2 | calls that only read memory made once per loop | treeadd -95%; rare elsewhere, see below | **small: built** | text pass, on the proof of `-fidle-cores` | yes, whole program or one file |
| 3 | records stored member by member; unused members dropped; members reordered | lbm -32% by hand; nothing found in Olden beyond small pointers | large; safe only with the whole program | next to `src/ptr32_select.hpp`, which already proves that nobody else sees a layout | yes, whole program |
| 4 | common values in a block | adi about -10%, lavaMD -2% | medium | value pass; number 4 of common-gaps.md | yes |
| 5 | search loops with vector compares | b+tree: gcc for Zen 4 takes 0.28 | medium; in work (search loops) | loop vectoriser | yes |
| 6 | a condition that is constant on one path moved out of the loop; functions copied for constant arguments | not measured | medium | front end | yes |
| 7 | 64-bit integers in structures stored in 32 bits | not measured; reading Olden's structures, none would get into a smaller size class | medium | `src/ptr32_select.hpp` | needs a proof of the range |
| - | stores past the cache, prefetch | a loss on lbm; prefetch: docs/idle-cores.md | | | |
| - | vector mathematics library | no program of ours calls it in a vectorisable loop that was seen | | | |
