# The widest gaps outside the five programs, and what closing each would be worth

Measured 2026-12-31 (branch vregs 6756005, `GPUCC_VREGS=1 GPUCC_RANGES=2`), Ryzen 9 8945HX, one pinned core on a busy machine, user-mode cycles, lowest of 3 unless noted.
"By hand" means: the source (or, for `tsp`, the machine code) was changed to what the compiler would have to produce, and compiled with the same gpucc; outputs compared for tsp, power, bh, x264.
Built so far: numbers 1, 3 and a part of 2, see the sections below.

## Ranked by worth over all programs

27 programs: the five, x264, xz, ten Olden, ten Rodinia. "Mean" is the gain spread over the geometric mean of all 27, if no other program moved.

| | what gcc does and we do not | program | now / gcc | by hand | mean |
|---|---|---|---|---|---:|
| 1 | a pointer that a loop loads again and again is loaded (and decoded, if small) once in front of it | em3d | 1.74 | 1.37 (-21%); 0.99 with `GPUCC_P32CMP` | |
| | | leukocyte | 1.24 | 1.07 (-14%); its main loop 7.0 -> 2.8 G | 1.4% |
| 2 | a struct passed by value is used where the caller put it, not copied into the frame first | bh | 1.60 | 1.19 (-27%) | 1.2% |
| 3 | `if (x < min) { min = x; best = p; }` on doubles without a branch | tsp | 1.36 | 1.12 (-18%) | 0.7% |
| 4 | floating-point arithmetic on constants, with `sqrt`, done by the compiler | power | 1.43 | 1.18 (-18%) | 0.7% |
| 5 | `(a-b)*(a-b)` computes `a-b` once; **done**, but the gain came from computing the terms of the sum in vectors (docs/vectorize.md): 1.23 | kmeans | 1.64 | 1.44 (-12%) | 0.5% |
| | | tsp | | nothing measurable | |
| 6 | loops over 8 bytes or words with a vector of 8; **done** for averages (`vpavgb`): 1.31 | x264 | 1.38 | 1.31 (-5%) for `pixel_avg` alone | 0.2% |

(By hand for bh: both callees take a pointer, which also saves the caller's copies. gcc keeps the copies in the caller and gets 1.00, so leaving out only the callee's copy should give most of it. That was not measured by itself.)

## Program by program

- **em3d.** All of it is small pointers: with `-fno-ptr32` it is 1.01. `for (k = 0; k < j; k++) if (other == cur->to_nodes[k]) break;` loads and decodes `cur->to_nodes` in every iteration, 11 instructions and 4 branches instead of 5 and 2.
  The loop stage hoists the load when pointers are wide and does not when a decode follows. The rest of the gap (1.37) is the decode of each element.
- **leukocyte.** `M->me[i][j]` for 8 matrices in one loop: 3 loads each, every iteration. gcc loads the row pointers once (they cannot overlap the doubles stored). We run out of registers, and have to keep such pointers in the frame: one load instead of three.
  In `heaviside` the loop calls `atan`, which ends our loop stage; there the hand version gained little (2.7 -> 2.5 G).
- **bh.** `hgstruct` is 64 bytes and passed and returned by value through `walksub`, `gravsub`, `subdivp`. 39% of all instructions move it. Inlining is not the point: gcc with `-fno-inline` is as fast.
- **tsp.** 4.4 million mispredicted branches against 0.8. gcc without if-conversion takes 872 instead of 625.
- **power.** `find_gradient_h` is a function of constants only: gcc turns it into three numbers. What is left after that is values in the frame (23% of the instructions) and constants built in general registers (17%): XMM registers in the redesign, not measured by hand.
- **kmeans.** One dependent addition per element in both; the second subtraction and the call per row are ours.
- **particlefilter** 1.68: `findIndex`, a search loop that gcc turns into vector code with an early exit. Done, 0.87: see `GPUCC_SEARCH`.
- **lud** 1.38, half of it in libc: the inner loop is vector code already, its addresses are computed anew for every row of 16 elements. Not tried by hand.
- **lavaMD** 1.20: the addresses of `rA[i]`, `rB[j]`, `fA[i]` computed for every member. Done, 1.06: see `GPUCC_BLOCKCSE`. The rest is registers saved around the call of `exp`, which looks slower in our build only because it waits for
  what the caller computed (same function, same arguments; no AVX code runs in the program, so no upper halves are involved).
- **heartwall** 1.09 (2.7 times the instructions, limited by the same additions).
- **perimeter** 1.13, **bisort** 1.11. **voronoi** 0.98, **mst** 0.78, **health** 0.76: nothing to do.
- **treeadd** is not a gap of its own: 0.90 with 20 levels, 1.64 with 21, 1.47 with 22. We inline the recursion three deep, and whether the last call is one for an empty subtree depends on the depth. A test for an empty subtree in front of each
  call, by hand, helped with 21 levels and hurt with 22.
- **xz**: mispredictions are equal; its gap is frame traffic and is the redesign's.

The first table of these programs (one run each) overstated some: bisort 1.31 is 1.11.

## Loads that do not change (`GPUCC_INVLOAD`, on)

`src/gpu_ir_invload.cuh`. The loop stage always moved computations of invariant values in front of a loop, in a register or a frame slot, but no loads through pointers: behind the passes that read the front end's facts, nothing says what a
pointer may reach. A new stage marks such loads while the facts are there, and the loop stage takes them like any other operation. So a chain moves as one: the pointer, its decoding if it is small, the row it leads to. A loop
may now keep 16 values in the frame per nesting depth instead of 2. Needs neither `GPUCC_VREGS` nor `GPUCC_RANGES`.

Marked are ordinary loads (no volatile or atomic access in the loop) that no store of the loop may overlap by type, and that are certain to run once the loop is entered. Loops with calls are left alone, except calls known not to write memory.

| million cycles | gcc -O3 | before | now |
|---|---:|---:|---:|
| em3d, with the redesign | 4580 | 7990 | 6270 to 6420 |
| em3d, without it | 4580 | 7930 | 6270 |
| em3d, without it, `-fno-ptr32` | 4580 | 4607 | |
| leukocyte, main loop (`MGVF`) | | 7030 | 3520 |
| leukocyte, whole | 27900 | 34500 | 31600 |

No other program moved beyond the noise of a busy machine (five programs, Olden, Rodinia's kmeans, particlefilter, lavaMD, heartwall, lud, b+tree); outputs of all of them equal gcc's.

**Small pointers, Olden and Lua, `-fptr32` against `-fno-ptr32`:** em3d is the only one that is slower, 1.37 times with this stage (1.72 before). bh and power are level, the others gain: mst and treeadd 0.95, tsp 0.93, bisort 0.90, perimeter 0.88,
voronoi 0.82, health 0.42, Lua 0.81 (`fib`) and 0.85 (second program). What was left in em3d was a test per element
of `to_nodes[]`, loaded only to be compared: see the next part. With it em3d is at 0.99 of gcc, like the build with wide pointers.

## Small pointers compared as they are stored (`GPUCC_P32CMP`, on)

`src/gpu_ir_p32cmp.cuh`, in front of the loop stage. `if (x == a[k])` in a loop decoded every element. An address has one stored form (docs/ptr32.md), so the stored form of `x` is compared instead. It does not change in the loop
and moves in front of it. What is left is `cmp r32,[mem]; je; add; cmp; jl`, as with wide pointers, and the array is half as large.

em3d (2048 1000 125), seconds of CPU time, best of five:

| gcc -O3 | wide pointers | small, before | small, now |
|---:|---:|---:|---:|
| 0.688 | 0.680 | 0.942 | 0.678 |

Only for `==` and `!=`, in loops without calls, for an `x` the loop does not change: encoding an address of the stack or from `mmap` gives it a number in the table, which should happen once and not per element.
Of the Olden programs only em3d and voronoi change.

## The smallest and its place (`GPUCC_FMIN`, on)

`src/gpu_ir_fminmax.cuh`, behind the loop stage and again behind the late folding. `if (x < best) { best = x; place = p; }` on `double` or `float` becomes `ucomisd; cmova; minsd`. `minsd x,best` is `x < best ? x : best`: the best so far stays when
the two are equal (0.0 and -0.0 are) or one is a NaN, which is what the source says. `<=` and `>=` keep their branch, since no instruction gives their answer for a NaN. So does a search whose place is read again in the loop:
a conditional move would make the next load wait for the compare.

Only searches: the best value must not be made anew in the loop. `if (t > limit) t = limit;` is a branch that is mostly guessed right; without it power was 6% slower.

tsp: 1112 -> 903 million cycles in one run on a busy machine (mispredictions 4.4 -> 0.9 million). A plain search over random numbers, million cycles for 200 million elements, off / on / gcc -O3:

| elements per search | 8 | 32 | 128 | 1000 | 20000 |
|---|---|---|---|---|---|
| `x = v[i]` | 2159 / 650 / 384 | 1741 / 791 / 522 | 1292 / 756 / 530 | 1107 / 785 / 549 | 1013 / 691 / 546 |
| `x` a sum of two squares | 2979 / 1247 / 904 | 2017 / 1057 / 817 | 1454 / 940 / 835 | 1206 / 844 / 864 | 1142 / 963 / 810 |

## Arguments passed in memory (`GPUCC_ARGHOME`, on)

`src/gpu_ir_arghome.cuh`. The code generator copies an argument that is passed in memory into the frame, so that its parts can get registers. Behind the register stages, what still lives in such a slot is renamed to the place where the caller put it, and
the copy goes. Using that place from the start was tried as well: as fast on bh, but members that a loop uses then lose their registers (13% more instructions in a small loop).

bh: 1471 -> 1341 million cycles (-9%; gcc 913), 2900 -> 2763 million instructions. The hand version gave -27%, but it also left out every copy the *callers* make: 1087. What is left of that:

- `hg = walksub(..., hg, ...)` returns into a temporary that is then copied into `hg`; gcc returns into `hg`.
- gcc copies 16 bytes at a time. With 8 bytes at a time it loses about 10% as well (1673 -> 1840 in one run on a loaded machine).

Neither is built: only bh passes structs of this size in a hot place.

## Loops that look for an element (`GPUCC_SEARCH`, on)

`for (i = 0; i < n; i++) if (v[i] >= x) break;`, `while (i < n && key > k[i]) i++;`, `while (p != e && *p != c) p++;`: in front of such a loop goes code that runs ahead 32 bytes at a time, and the loop starts at the element that ends it
(`src/gpu_ir_search.cuh`, on the finished registers, so the form of the source does not matter). Elements of 1, 2, 4, 8 bytes, float and double; bytes and shorts for equality, integers signed or for equality, floating point for the orders
(not `==`, which is two branches). The loop may do nothing else that carries over: no store, no call, no second counter. It needs a bound, so `while (*p) p++` stays. Needs AVX2, BMI1 and BMI2.

Nothing is read that could fault: the first vector is the aligned 32 bytes that contain the first element, which the loop reads in any case; what lies in front of it is shifted out. From a multiple of 256 bytes on, four vectors share a branch.

Million cycles, second machine, lowest of 2:

| | gcc -O3 | before | now |
|---|---:|---:|---:|
| particlefilter | 1050 | 1722 | 920 |
| b+tree | 2085 | 2080 | 790 |

SQLite, Lua, zlib, zstd, mbedtls: the same instructions to 0.2% and the same cycles within 0.4%; they have 12, 0, 0, 1 and 4 functions with such a loop, none of them hot. Short searches, cycles per call, length random between n/2 and n:

| n | 2 | 4 | 8 | 16 | 32 | 64 | 300 | 1000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `char ==`, before | 10 | 13 | 25 | 27 | 36 | 69 | 196 | 622 |
| now | 15 | 14 | 14 | 16 | 21 | 20 | 29 | 33 |
| gcc -O3 | 4 | 7 | 18 | 21 | 29 | 42 | 144 | 449 |
| `double >=`, before | 12 | 13 | 27 | 33 | 44 | 71 | 269 | 449 |
| now | 17 | 17 | 18 | 21 | 23 | 26 | 38 | 93 |

A first version walked to an aligned address one element at a time and left the hit to the loop: 25% slower than the plain loop for 48 to 64 bytes.

## Values computed again in the same run of code (`GPUCC_BLOCKCSE`, on)

`a[i].x`, `a[i].y`, `a[i].z` with structs of 32 bytes: `i << 5` every time. The value pass finds a repeated value only while a register still holds it, and the code generator makes every address in the same register. A stage behind the loop stage
(`src/gpu_ir_blockcse.cuh`) gives such a value a frame slot, and the register redesign, which comes next, gives the slot a register, also across a call. Two parts:

- Within a straight run of code, up to the next label, values of plain operations on general registers are numbered. One that is computed again is kept when that saves two operations or more in all. What counts is what is repeated at the
  second place, not the length of the whole computation: a first version kept `i + 1`, which is one `lea`, and the index of a round of SHA-256 cost mbedtls 3%. Copies count nothing.
- The loop stage hoists `&a[i].x`, `&a[i].y`, ... one by one. Of slots written once, in the same run, with values that differ by a constant, one stays, and the constant goes into the accesses.

- Products with a constant, shifts by `cl` and `xor` count as plain operations since the evening of 2027-01-01: `(b & M << (j + i * 6)) == M << (j + i * 6)` (FreeBench fourinarow) -18% instructions.

lavaMD: 35535 -> 28456 million instructions, 7827 -> 6843 million cycles (gcc 6482; one pointer per struct in the source gave 6882). Floating-point values are not covered, nor anything across a label.

## zstd: where the cycles go (2027-01-01)

Branch zstdgap from cce3593. Before: 1.49 times gcc's cycles, 1.47 times its instructions. Million events, ours / gcc:

| | instructions | cycles | mispredicted | loads that wait for a store (event 0x224) |
|---|---:|---:|---:|---:|
| decoding sequences (`ZSTD_decompressSequences`, `execSequence`, `BIT_reloadDStream`, `wildcopy`) | 1042 / 638 | 235 / 122 | 0 / 0 | 9.5 / 14.3 |
| match finder (`ZSTD_compressBlock_doubleFast`, `count`, `storeSeq`) | 683 / 456 | 131 / 98 | 0 / 0 | 0.9 / 0.7 |
| `ZSTD_encodeSequences` | 517 / 416 | 123 / 84 | 0 / 0 | **30.6 / 0.1** |
| `ZSTD_seqToCodes` | 91 / 67 | 25 / 21 | 0 / 0 | 0 / 0 |
| all | 2494 / 1699 | 563 / 375 | 0.03 / 0.02 | 46.5 / 19.3 |

Nothing is mispredicted here (the benchmark repeats its data), so `if` / `else` to `cmov` is not zstd's largest cause in this measurement. By hand, in finished machine code, five rounds in turn:

| cause | by hand, cycles (instructions) | state |
|---|---:|---|
| a structure of two `int` copied as 8 bytes, its halves read one by one, in the encoder three times per sequence | -5% (-1.4%) | **built**, `GPUCC_SPLITCOPY` |
| a value in the frame loaded again although a register still has it | with the next row -2.5% (-2.2%) | **built** in part, `VR_NEAR` (below) |
| `64 - a - b` as a shift count (the count is taken modulo 64: `-(a + b)`, and `a + b` is needed anyway), six times per decoded sequence | see above | open |
| `mls`, a constant argument of a forced-inline function of 1000 tokens, tested at every hash (`ZSTD_compressBlock_doubleFast_noDict_generic`) | -1 to -2% (-1.8%) | **built**: copies for `always_inline` functions ([inlining.md](inlining.md)) |
| call of `ZSTD_execSequence`: eight arguments, five saved registers | tried before, -2% | dropped ([common-gaps.md](common-gaps.md)) |

After both: 1.41 to 1.44 times gcc's cycles, 1.45 times its instructions; decoder +25% of zstd's cycles over gcc, match finder +5, encoder +5.

**The benchmark's data hides the largest gap.** It is a short pattern, which the match finders hardly touch. On real text (sqlite3.c, 4 MB) gcc needs, for levels 1 / 3 / 5 / 7 / 12, 0.76 / 0.83 / 0.47 / 0.46 / 0.47 of our cycles: from level 5 on we are 2.1 times slower.
Nearly all of it is in `ZSTD_RowFindBestMatch`, `ZSTD_row_nextCachedHash` and `ZSTD_row_getMatchMask` (1248, 446 and 266 of 2414 million cycles at level 7; gcc has them in one function, 859). **Done for the most part**: 1.3 to 1.4 times gcc's cycles now.

The reason was not the missing SSE2 path of the row matcher. gcc's own zstd without it (`-DZSTD_NO_INTRINSICS`) needs 2 to 4% more instructions and 0 to 4% more cycles. It was constants in `const` locals that were read from memory and tested in
loops, a hash function with nine parameters that was called at every position, and prefetches that were dropped ([inlining.md](inlining.md), "Constants in locals"). What is left in `ZSTD_RowFindBestMatch`: a 4-byte spill read
back with 8 bytes, which waits for the store (11 million times at level 7, gcc 4), the 8-byte loop over the tags that gcc unrolls (two passes), and values kept on the stack.

### By level, and what the rules of `GPUCC_LATE2` do (2027-01-01, night)

Against gcc -O3, 4 MB of sqlite3.c, in %: instructions, and cycles as the lowest of eight runs in turn. "Before" is de75e0e; "now" is dev of 22:10 with the second batch of these rules, so other changes of that evening are in it as well. A mixed file (text, machine code, words; 6 MB) gives the same picture.

| level | 1 | 3 | 5 | 7 | 9 | 12 | 19 | decompression |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| instructions, before | +34 | +41 | +48 | +43 | +41 | +19 | +38 | +47 |
| instructions, now | +23 | +29 | +28 | +22 | +21 | +6 | +33 | +48 |
| cycles, before | +13 | +13 | +36 | +34 | +33 | +27 | not measured so | +45 |
| cycles, now | +8 | +10 | +27 | +25 | +22 | +16 | +9 | +44 |

Compiled with `-D__GNUC__=4 -D__GNUC_MINOR__=8`. Until def15e0 gpucc did not define `__GNUC__` by itself, and zstd compiled without these flags took 1.8 to 2.1 times gcc's cycles at levels 5 to 12: its bit scans were the portable `ZSTD_countTrailingZeros32_fallback`, and its `always_inline` was gone.

The rules are in [latefold.md](latefold.md). Over the 174 programs, each part against the same compiler without it, instructions / cycles: copies -0.11 / -0.09%, shifts in the base of an address -0.29 / -0.04%, needless cuts -0.08 / +0.19%, `blsr`, rotates and tests -0.01 / +0.19%, shift and multiplication 0 / -0.09%;
the second batch (`64 - (n + 8)`, `31 - clz`, multiplications and constants kept in a run) -0.18 / -0.07%. Differences in cycles of that size are noise here: programs whose instructions do not change move by 10 to 25%. Most of them: fannkuch -12% instructions, rc4 -10%, `uudecode` -6%, pcompress2 -5%.

The 4-byte spill read back as 8 bytes is gone; what event 0x224 still shows in the row matcher are loads that miss the cache, and gcc has nearly as many (7 million at level 9, ours 8 to 11).

**Left**, in this order:

1. **Decompression**, +48% instructions, +44% cycles. `seqState` is a structure in the frame whose address goes into inlined helpers only; gcc keeps `bitContainer` and `bitsConsumed` in registers, we load and store them six times per sequence. `BIT_reloadDStream` stays a call because it takes the address of a `static const` object; with that object at file scope
   it was put in line in some places and the whole got 3% more instructions and 3 to 8% more cycles, so the structure has to come first.
2. **Levels 5 to 9**, +21 to +28% instructions, +22 to +27% cycles: the row matcher is 70% of them. In the loop that inserts positions, the hash shift and two loads are made again every round; `ZSTD_count` is called for every candidate, with two registers saved around it.
3. **`ZSTD_compressBlock_opt_generic`** (level 19, +33% instructions, +9% cycles): 1.6 times gcc's instructions together with its price helpers. `&opt[pos]`, with 28 bytes an element, is multiplied out again behind every label.
4. `ZSTD_encodeSequences_body` (levels 1 and 3, +23 and +29% instructions, +8 and +10% cycles): the tables and the states of the coder live in the frame.

### SSE intrinsics: the functions work, the macros are not defined yet

`<emmintrin.h>` and the headers up to `<smmintrin.h>` and `<wmmintrin.h>` are there and tested ([intrinsics.md](intrinsics.md), with what is next). `__SSE2__` is defined since 2027-01-01. By speed they are worth little in zstd (2 to 4% of instructions, measured with gcc, see above).

- Uses in the sources of zstd, mbedtls, the speclike programs and the MultiSource suites, most frequent first: `xor_si128` 47, `aeskeygenassist_si128` 26, `slli_si128` 18, `set_epi64x` 16, `load_ps` 16,
  `loadu_si128` 14, `clmulepi64_si128` 12, `slli_epi64` 9, `shuffle_epi32` 8, `prefetch` 7, `srli_epi64`, `add_ps` 6, `srli_si128`, `or_si128` 5, `add_epi64` 4, then 35 more with 1 to 3 each. mbedtls needs AES-NI and PCLMUL, zstd
  `set1_epi8`, `loadu`, `cmpeq_epi8`, `movemask_epi8`. SingleSource has AVX-512 tests only.
- Files that look at `__SSE2__` or `__SSE__`: zstd `compiler.h` and `xxhash.h`, xz `memcmplen.h` and `lz_decoder.h`, x264 `rectangle.h`, `common/x86/util.h`, `extras/cl_platform.h`, `encoder.c`, Lua's `luaconf.h` in MultiSource, `stb_image.h`. All switch code paths
  the day the macro exists; x264's `util.h` has inline assembly behind it.

### Copies in halves (`GPUCC_SPLITCOPY`, on)

`src/gpu_ir_splitcopy.cuh`. `T const t = table[i];` with `struct { int a; unsigned b; }` is a load and a store of 8 bytes. The local is then read in halves, so the stages that give slots a register left it in the frame,
and the load of the upper half waited for the store. The copy becomes two loads and two stores of 4 bytes, each half a slot of its own, if up to the end of the scope or the next store only parts are read, the upper
half among them, and no address is taken. Nothing volatile may be named in the statement. zstd: -3% cycles, instructions the same. SQLite, x264, zlib, Lua, bh, power, tsp, bisort, kmeans: the same instructions.
Test: `tests/hip/splitcopy.c`. Left: where only the upper half is read, the load of the lower one stays.

### A register that still has the value (`VR_NEAR`, `VR_LATE`, on)

Two parts of the register stage that only `GPUCC_VREG_EARLY` used ([vregs.md](vregs.md), section 11) are on everywhere: loads of a slot that stayed in memory read a register that still has its value, as long as nothing can have
written the slot; and values loaded through a pointer stay longer. `GPUCC_VREGS=0x90000001` switches both off. Behind the change above: zstd -2.5% cycles, -1.6% instructions; bh -1.8% instructions; none of the other nine gains more than 0.2% instructions or loses any.

## SQLite's small loops (paused 2027-01-01)

SQLite runs 1.35 times gcc's instructions (6122 against 4528 million). Per 100 of gcc's: call 7, frame 7, arithmetic 6, extensions 3, branches 3, repeats 3. The parser alone (`sqlite3RunParser`, `sqlite3Parser`, `yy_reduce`, `yy_find_shift_action`, `yy_shift`)
is 1377 against 880. Three patterns were counted in what runs, in % of each program's instructions:

| pattern | SQLite | zstd | zlib | Lua | where |
|---|---:|---:|---:|---:|---|
| 1. an extension of something extended already, or whose upper half nobody reads | 0.6 | 0.13 | 0.01 | 0 | `quickscan`; zstd's `ZSTD_decompressSequences_body`. **Done** within a run of code (`o2f_ext2`): 0.2 left |
| 1c. the same extension again | 0.6 | 0 | 0.03 | 0 | `yy_find_shift_action` (`movzx ecx,di` and `movzx ecx,si`, twice each), `sqlite3VdbeAddOp3`, `sqlite3BtreeTableMoveto`. `GPUCC_BLOCKCSE` keeps only what saves two operations |
| 2. a loaded value only tested | 0.7 | 0.03 | 0 | 0 | `quickscan` (`and $0x2000` of a word), `vdbeSorterCompareInt`. **Done** (`testb $imm,1(m)`; 64-bit tests of zero-extended loads): 0.06 left |
| 3. the same load every time round, behind the first exit | 0.5 | 0 | 0 | 0 | `quickscan`'s `*__ctype_b_loc()`, `vdbeSorterCompareInt` |

1 and 2 together: SQLite 6122 -> 6046 million instructions (-1.24%), Lua -0.3%, zstd -0.1%, zlib 0. Test: `tests/hip/memtest.c`. Counted with `scripts/gccstudy/patterns.py`.

Most of SQLite's extensions are of another kind: 5.4% of its instructions are register extensions, 2.0% of gcc's. They are needed as the code stands: an `int` used as an index or added to a pointer. `sqlite3RunParser` (`zSql += n`, 1.1%), `local_getline`
(`while (zLine[n]) n++`, 0.4%), `sqlite3_complete` (`for (nId = 1; IdChar(zSql[nId]); nId++)`, 0.2%). The loop stage drops the extension only for counters with a bound. For one without, it would have to know that the addition is of a signed `int`, which
must not overflow; the IR does not say so (`FE_NO_WIDE_INDEX` is the front end's rule inside one subscript).

By hand in the source (all four link positions, median; before 1 and 2 were built):

| change | instructions | cycles |
|---|---:|---:|
| `quickscan`: table pointer read once per scan (pattern 3) | -0.2% | 0 |
| ... and the character as an unsigned byte, tested in memory (1, 2) | -0.9% | -0.6% |
| `sqlite3_complete`: `long nId` | -0.2% | +0.3% |
| `local_getline`: a `long` counter | -0.4% | -0.7% |
| `yy_find_shift_action`: state, token and index as 64-bit values | -0.3% | -0.7% |
| all | -1.8% | -0.9% |

1 and 2 as built: -1.3% and -0.5%.

So what is left here is worth about 1% of SQLite and nothing elsewhere; the order would be unbounded `int` counters, then 1c, then 3 (only by peeling the first round, or the load might fault). The larger pieces are register saves on entry (the parser) and the frame.

## SQLite: what gcc inlines, and the frame of short functions (`GPUCC_SHRINK`, on)

SQLite executed 1.33 times gcc's instructions. Counted exactly (every instruction of a small run, `scripts/gccstudy/step.c`, `exact.py`; the samples of `calls.py` put too much on the first instructions of a function), millions, gcc -O3 / gpucc:
entry and exit 292 / 570, call and ret 127 / 221, across calls 209 / 338, other frame accesses 94 / 135, all 4029 / 5423. So functions gcc takes in cost 372, not 510. They are (`whocalls.py`; calls in millions, from a build with `-finstrument-functions`):

| function | calls | tokens | entry, exit, call | why gcc takes it, we not |
|---|---:|---:|---:|---|
| `sqlite3Parser` | 3.6 | 247 | 72 | one call place; size, a loop |
| `sqlite3DbMallocRawNN` | 5.4 | 289 | 40 | 21 call places: gcc keeps a call for the slow end and copies the rest; size |
| `sqlite3DbNNFreeNN` | 5.4 | 214 | 27 | the same, 17 callers; size |
| `yy_shift` | 3.6 | 98 | 26 | one call place; size (limit 96) |
| `sqlite3VdbeAddOp3` | 4.5 | 140 | 23 | 33 call places, slow part apart already; size |
| `yy_find_shift_action` | 9.0 | 216 | 9 | one call place; a loop |
| `codeInteger`, `sqlite3_aggregate_context` | 0.6, 1.0 | 259, 59 | 9, 7 | one call place, size; external and not in a loop |

By hand, in the source (`always_inline`), instructions and cycles of the whole benchmark (relinking alone moves cycles by 1 to 2%; rows marked * are the mean of four link positions):

| inlined | instructions | cycles |
|---|---:|---:|
| `yy_find_shift_action` | -1.6% | -0.7% |
| and `yy_shift` | -2.3% | -0.2%* |
| and `sqlite3Parser` | -2.1% | -2.0% |
| `sqlite3DbNNFreeNN` / `sqlite3DbMallocRawNN` / `sqlite3VdbeAddOp3` | +0.1 / -0.1 / 0.0% | -1.5 / +0.1 / -0.6% |
| `codeInteger` / `sqlite3_aggregate_context` / twelve more with one caller | -0.2 / 0.0 / -0.2% | -1.8 / -0.3 / -1.1% |
| all but the twelve | -1.7% | +1.0% |
| by rule: one call place, up to 256 tokens without loops / with loops | 0.0 / -1.5% | +1.7 / +0.8%* |
| by rule: one call place, and that in a loop, up to 256 tokens, without / with loops | +0.1 / -1.3% | +2.8 / 0.0%* |

The best sum is under 3%, and no rule gives more than the two functions of the parser do. **Not built.** What the calls save, the larger function loses in registers.

But a look at the same functions showed something else: their short way needs no frame. `sqlite3DbMallocRawNN` takes a block off a list, 15 instructions, and around them `push; mov; sub; mov rbx` and `mov rbx; leave; ret`. 38 of the 82 million entries
with a frame went through without a call, a frame slot or a saved register: 177 million instructions, and 41 million jumps to a `ret`. Three functions changed by hand in the finished program: -1.3% and -2.4%.

`src/gpu_ir_shrink.cuh` does it for every function up to 6000 operations, as the last step of the optimizer: from the entry it follows the code up to the first operations that need the frame. If a `ret` is among what it has seen, this part runs without a frame, and prologue,
parameter moves and the rest stand where it is left. An exit that both parts share is written twice (at most 16 operations). A parameter the short part reads from its saved register gets a free one there. Jumps to `ret`, or to `leave; ret` with at most one register to restore, become that.

| | instructions | cycles |
|---|---:|---:|
| SQLite | 6015 -> 5882 (-2.2%) | -3.3%* |
| recursive | 4337 -> 4065 (-6.3%) | -5 to -7% |
| richards | 5809 -> 5576 (-4.0%) | 0 |
| perimeter | -0.7% | -2 to -4% |
| Lua, bh, zlib, zstd, ackermann | 0 | within noise |
| treesort, health | +2.4%, +0.5% | +1%, -1% |

SQLite's code grows by 0.5%; its compile time does not change measurably (0.86 to 0.89 s both ways). treesort: a loop became short enough to be aligned, and the padding is executed at every entry. Off: `GPUCC_SHRINK=0`. Tests: `tests/hip/shrink.c`, `tests/hip/fuzz_shrink.py`.

With `yy_shift` and `yy_find_shift_action` inlined by hand on top: -4.3% instructions, -2% to -3.7% cycles.

**Left**: (1) `luaD_precall` (2% of Lua) and `tak`-like functions put values of the short way into saved registers although no call is near: the register stage would have to know which way is short. (2) `Ack` (4.6% of ackermann's instructions) is not taken; not looked into, probably more than
six places that need the frame. (3) The rest of SQLite's gap by class, millions: frame 276, branches 206 (101 of them unconditional jumps, before this change), moves 150, arithmetic 121, addresses 85, extensions 75. (4) McGill queens `find`, 3100 million frame accesses: not started.

## The order of the blocks (`GPUCC_BLOCKORDER`)

Exact counts on dev be40a07 (two small runs, difference times 750), million instructions, gcc -O3 / gpucc: all 4029 / 5310. By class, what we have more: entry and exit 160, moves 131, arithmetic 113, across calls 108, conditional jumps 105,
calls 96, addresses 86, unconditional jumps 74, extensions 70, loads 66, repeated in loops 64, repeated 57, compares 53, stores 35, other frame accesses 34. The parser (five functions) has 364 of the 1281, `quickscan` 98, `sqlite3VdbeExec` 63.

The cycles are lost elsewhere. gcc takes 611 million jumps, we 874; of ours 280 are forward conditional jumps that are mostly taken (gcc 155) and 110 unconditional ones forward (gcc 18). Requests that miss the instruction cache: 171 against 278 million.
By hand, on the assembly output (`-S`, reassembled; mean of four link positions, million cycles; gcc 1650 to 1666):

| | cycles | instructions | taken jumps |
|---|---:|---:|---:|
| as it is | 2191 to 2204 | 5828 | 888 |
| short jumps (gas; text -11%) | -0.6 to +0.7% | -0.6% | 888 |
| blocks that never ran behind the function | -13.6% | -0.5% | 685 |
| best order, with the measured edges | -18.0% | -1.9% | 543 |
| order guessed, weights fitted to other programs only | -2.3 to -4.0% | -0.7% | 800 |

So short jumps are not worth building, and the order of the blocks is the largest single item found in SQLite. Its limit is the guess: with what the machine code shows, 71% of the branches of 43 programs are guessed right (each program by weights
fitted without it), 61% of SQLite's. `-fprofile-use` could have the 18%.

`src/gpu_ir_blockorder.cuh` does it, last of all in `opt2_tail`, with weights fitted to 41 programs (without SQLite, Lua, zlib). Besides the order:
- a jump counts more than a conditional jump of the same frequency when blocks are joined, since it goes away altogether. So a loop tested at its top gets the test to its bottom (instructions -0.6% instead of -0.3% in the model below);
- a jump to a return of at most four ops is replaced by a copy of them.
Both together: SQLite -4.2% cycles without, -6.0% with them.

**With a profile** (`-fprofile-use`, [profile.md](profile.md)) the stage gets the measured odds: taken jumps of SQLite 746 to 545 M, cycles -12%.
**Found on the way, 2027-01-02:** the stage leaves every function alone that holds an `IR_RIPMEM` (a named object in the operand, GPUCC_RIPMEM): the op came later and is unknown to
`o2_du`. That is half of SQLite's functions, `sqlite3RunParser` among them. With a profile they are taken; `GPUCC_BLOCKORDER=3` takes them in a plain compile too.

174 programs (on against off, 2 to 3 rounds): 152 change, all with the same output, cycles -0.55%, instructions -0.34%. SQLite -6.5% cycles (1.35 to 1.27 of gcc -O3), instructions -0.8%, taken jumps 874 to 822 M, requests that miss the instruction cache 284 to 253 M; zstd -2.1%,
Lua -1.9%, zlib -1.8%, SHA-256 level; compile time of sqlite3.c the same. Measured again on the dev it was merged with (de75e0e, which moves a `return` out of a loop by itself and is 3% faster on SQLite without this stage): SQLite -3.2%, 2161 to 2093 M. The run was made in front of the last change (no alignment of a loop head that a block falls into); SQLite, zstd, Lua and zlib were measured again behind it.
Slower there by 3 to 13%, level when measured again by hand: `mst`, `tsp`, `ft`, `voronoi`, `lists`. Really slower: `fib2` +4.5% (a recursion of a few instructions; wrong guesses of the processor 2.8 to 4.5 M), `nsieve-bits` +2 to 3% (the test in front of a loop is
guessed to skip the loop). Not looked at: `srad` +4%, `XSBench` +4%, `LinearDependence_dbl` +3%, `Shootout/hash` +3% (too noisy to tell).
A weight for "this arm begins a loop" (fitted: +0.94) repairs `nsieve-bits` in principle, but in the model below 9 programs gain, 9 lose and the mean goes from 0.738 to 0.750: left out.

**What does not help the guess** (a model of the layout over 43 programs with measured edges: taken jumps, lines of 64 bytes that hold code which ran; source order = 1, these weights 0.74, the measured edges 0.51):
| | taken jumps |
|---|---:|
| as built | 0.743 |
| use of the tested register in the arm, where the tested value comes from (call, load, argument), same target as the branch in front | 0.743 to 0.755 |
| branches weighted by how often they ran (powers 0.25 to 1) | 0.745 to 0.771 |
| other limits for cold code, loop factors 4 to 16, finer or coarser frequency steps, old order preferred | 0.739 to 0.818 |
| boosted trees instead of weights (combinations of everything; guessed right 70.1 instead of 71.4%) | not run |
Also nothing: voting between equal tests of a program, known names (`exit`, `fprintf`), how often a function is called in the text, pairs of features. What is wrong in SQLite is particular to it (the limits of its tables, flags of its cells), not a class of tests.

**Functions that never ran, in a section of their own** (by hand, measured): no gain, with the blocks as they are or with cold blocks moved (1906 and 1950 M cycles). So whether a function is called from cold places only need not be known.

**Entry and exit**: of the 160 M instructions, 90 are `mov rbp, rsp` and `leave` in 45 M calls, the rest mostly 48 M calls that gcc takes in. gcc with a frame pointer is as fast on SQLite (docs/common-gaps.md), so the first part is not worth a stage.

**Values across calls** (108 M) belong to the register stages and are open. The guess of this stage would be of use there: a value need not stay out of the caller-saved registers because of a call in an unlikely arm.

An earlier build let functions grow past the places reserved for them and ended in GPU page faults (2027-01-01 15:49): whoever changes how long a function may become asks `vr_span`, both when reserving and when filling.

## SQLite: what is left, counted again (2027-01-01 evening, dev ceadb6b)

Exact counts (`scripts/gccstudy/step.c`, `exactdiff.py`), million instructions, gcc -O3 / gpucc 4029 / 5068. What we have more: in the frame across calls 196, branches 138, repeated 115, arithmetic 105, entry and exit 104, addresses 78, moves 65,
calls 56, compares 51, other frame accesses 49, extensions 49, loads 44, stores 28. Register moves are no longer a cause of their own (460 against 395; followed through the code, 9 are dead and 10 could be propagated away). By function: `sqlite3RunParser`
161, `quickscan` 98 (shell.c), `yy_reduce` 86, `sqlite3VdbeExec` 64, `sqlite3VdbeAddOp3` 47, `sqlite3GetToken` 43; the rest are functions gcc takes in.

**Frequencies in a `switch`** (`GPUCC_BLOCKORDER=2`, the default; 1: as before). The dispatch stands behind its cases, so its jumps went backward: the stage for the order of the blocks took every case for a loop, no frequency reached any of them, and loops
inside cases kept their test at the top with a jump at the bottom (`sqlite3GetToken`, `yy_reduce`, `sqlite3VdbeExec`, `sqlite3RunParser` all have such a dispatch). `obo_perm` counts the dispatch in front of the cases. SQLite, lowest cycles at each of
four link positions: 2052, 2083, 2067, 2060 -> 2014, 1985, 2038, 2035 M (-2.3%), instructions -0.2%, jumps taken 503 to 481 M; two more positions gave less: -0.4% in the run over the 174 programs, and +1% in `scripts/quick.py` (1.28 to 1.29 of gcc -O3), so the gain is about 1 to 2% and smaller than what placement alone moves. Over the 174 programs it is level: 30 change, same output, cycles +0.04%,
instructions 0.00%; the outliers (miniGMG, SIBsim4, `perimeter`, zlib) change sign from run to run, `perimeter` was slower by 1 to 2% in all three. Compile time the same. Dividing the frequency of a large table by 8 instead of by its entries is no better (2018, 2023, 2044, 2022).
Test: `tests/hip/swcases.c`.

Tried and left out: a jump table for up to 8 entries per case (gcc's limit; now 4, `jtab_density`). `quickscan` has 9 cases over 63 values and runs through compares. SQLite: instructions -1.4%, cycles between -0.6% and +0.7%; 11 of 174 programs change, mean +0.02%.

Open, with what they are worth at most:
- (Done: frequencies of the register stage and addresses of locals in callee-saved registers; SQLite 5075 -> 4914 M, [vregs.md](vregs.md) section 13, with what is left there.)
- **Addresses made in front of a loop that are used behind it, or in one arm**: `sqlite3RunParser` computes `&yy_default[x]` and `&yy_shift_ofst[x]` for a loop that runs once, 20 M.
- `lea table(%rip)`: 129 M, needed as long as the code must fit position-independent programs.
- `int` counters without a bound (`for (i = 1; class[z[i]] & 2; i++)`) are extended in every round: about 45 M. Over all programs extensions are 4.4 points (docs/causes.md). Not begun. A way: the front end marks
  signed additions of a constant (`FE_NO_WIDE_INDEX` says when they may wrap), and `osx_stage` makes such an addition a 64-bit one, for nothing, if its input is extended already and nobody wants the flags (the carry differs).

## The slowest programs of the table of 18:36 (2027-01-01, evening)

Million cycles, gcc -O3 / dev before / now. Not all from one run: the machine was shared, and the memory-bound programs move by 20% and more between runs (gcc's CoMD 3486 to 5098). Rules: [vectorize.md](vectorize.md), "Reads ahead of the store"; [combiner.md](combiner.md), "Choices by a bit".
All of it together, 174 programs: cycles -2.9%, instructions -5.0%, 110 programs change, every output the same.

| program | what it does | gcc / before / now | largest cause left | next |
|---|---|---|---|---|
| SimpleMOC | neutron transport, loops of 10 `float` | 2167 / 4350 / 3151 | one load of 32 bytes behind eight stores of 4 (`expVal`, filled by a scalar loop) has 23% of all samples; gcc has the same stall with loads of 16 bytes, 27% of its samples | make the table look-up `interpolateTable` (an `if` and a table of two columns) a vector loop; then half a vector (4 `float`) for what is left of 10 |
| CoMD | molecular dynamics | 3486 / 6812 / 5309 | 12715 against 8584 M instructions: `real3 dr` stays in the frame, each element stored and loaded twice in the distance test, and `s->atoms->r` is loaded anew for each of the three coordinates | elements of a small local array in registers although a call follows on the unlikely way; then the repeated loads |
| miniGMG | multigrid solver | 883 / 1125 / 1064 | half of our samples (546 M, gcc 236) lie outside the program's own code, in libc or the kernel; `smooth` itself is faster than gcc's (301 to 428). 4.4 against 0.2 M wrong guesses | find out which library function that is and who calls it; not looked at |
| adpcm | speech decoder | 134 / 383 / 272 | one branch on a random bit stays (`if (d & 2) v += s >> 1`), 5.5 against 0.1 M wrong guesses | there is no free register for the test: an IR op `test r, constant` would spare it |
| matmul 4x4 | product of 4 by 4 matrices | 1571 / 3859 / 1455 | none, ahead of gcc | |
| TSVC Equivalencing (float) | loops over overlapping parts of one array | 767 / 2293 / 1385 | `s424`, 42% of the samples: not looked at | |
| PathFinder | searches signatures in graphs | 3212 / 3527 / 3509 | 11505 against 9526 M instructions; not profiled | profile |
| XSBench | table look-ups of a reactor code | 5349 / 5512 / the same | mostly waits for memory | nothing: 1.03, the 1.71 was the busy machine |
| mst | spanning tree over hash tables | 81 / 106 to 113 / the same | 208 against 136 M instructions, in `HashLookup` | compare that loop |
| treeadd, em3d | sum over a tree; graph of random neighbours | 2338 / 268; 4643 / 2040 | fair: treeadd adds up the same unchanged tree 100 times and prints the last sum, and a call without side effects whose inputs do not change runs once. em3d's search of an array for a pointer runs 32 bytes at a time | |

**XSBench, CoMD and mst were not slower because of a change of that day.** XSBench and CoMD had the same instructions as in the morning or fewer. Inlining of functions with one call place (`GPUCC_FE_OFF=1024` off), alone on the machine, six link positions, lowest of 6 and 3 runs:
mst without 97 to 126, with 101 to 125 (means 106 and 113): the position moves it more than the rule. PathFinder 3445 to 3625 and 3463 to 3558 (3527 and 3509), the same 11505 M instructions: no effect.

**What was in the way in CoMD**: `movl $0` of a loop counter that had been written out lay in the place of a `double`; the stage that puts doubles into registers took the store for a read and put a store and a load of 8 bytes around it. A load of 8 bytes behind a store of 4 waits: 48% of the samples.

**Slower with it**: TSVC Expansion (double) +14% cycles with 8.5% fewer instructions (alone on the machine; +11 to +12% in two runs over all programs; `float` +2%). Cause not looked for: compare its loops with `GPUCC_VECTOR_NEAR=0` and one bit at a time. ReedSolomon and adpcm execute 1 to 4% more instructions and are faster.

In this order: (1) small local arrays in registers over an unlikely call (CoMD); (2) conditional table look-ups as vectors (SimpleMOC); (3) miniGMG's time outside the program; (4) `test r, constant` (adpcm); (5) coupled counters, `j++; a[j] = ..; j++; a[j] = ..;` (TSVC InductionVariable, 1.5 to 1.8).

## Measured and left out

- **Table addresses in programs that are not position-independent.** gcc writes `table(,%rcx,2)`, we write `lea table(%rip),%rax` and then the access, which fits both kinds of program. That `lea` is 1.9% of the instructions SQLite executes and
  1.4% of zstd's. With it folded into the accesses in finished machine code (92 of them in 33 functions of SQLite, 5 in 3 of zstd; functions with jump tables could not be lifted): instructions -0.6% and -0.3%, cycles -0.4% and +1.6%, both inside the 1 to 2% that
  relinking alone moves. gcc itself loses 1.2% and 2.4% with `-fPIE`, but it also changes its jump tables then.
- **Moving the elements of an array up by one** (`for (i = n; i > k; i--) a[i] = a[i - 1];`) as vectors: in none of the programs is such a loop hot. In b+tree, where it stands behind the search, the keys arrive in order; gcc leaves it scalar.

## Floating-point arithmetic on constants (`GPUCC_FPFOLD`, on; off with `-frounding-math`)

`src/gpu_ir_fpfold.cuh`. Only the cheap part: both operands are constants built in the same piece of straight code, as in `0.05 * 0.05`, `(float)0.1`, `-5.0`. Results are those of the processor, rounded to nearest, and nothing is folded that would raise a flag other than
inexact. `x / 4.0` becomes `x * 0.25`. bh executes 1.8% fewer instructions, with no difference in cycles that could be told from noise; power does not change.

**power needs more.** Its constants go into an array in the frame (`gradient[0] = 1.0`), come back out of it, pass a square root with the check behind it, and leave through a pointer. Folding that takes a memory of frame cells, the branch behind `sqrt` decided at compile
time, and the square root itself. It would be worth 18% on power and nothing measured elsewhere.

## Tools

`scripts/gccstudy/survey.py` (with `esamp.c`): instruction shares by pattern and where the mispredictions are.

## Found on the way

- A second definition of the same function in one file is accepted without a message.
- Inline assembly: an operand with constraint `x` is given a general register, which the assembler refuses.
