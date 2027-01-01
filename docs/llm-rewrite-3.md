# LLM rewrites of hot functions: third round (NemoChonk as a scout)

2027-01-01, second machine (Ryzen 9 8945HX, other jobs running), model NemoChonk Nano 95B at low effort. The first rounds are
[llm-rewrite-branchy.md](llm-rewrite-branchy.md) and [llm-rewrite-branchy2.md](llm-rewrite-branchy2.md). The register redesign was on. What counts is the
list of tricks that gpucc misses; the best ones were built ("What was built").

**In short.** The comparison function by function found more than the model did: three of the four things built come from reading the two
machine codes next to each other, the fourth from a rewrite that was correct and three times slower. 19 answers, 2 accepted.

## The functions, gpucc against gcc -O3

Million cycles, compiler 5404239, one sampling run each on a busy machine: differences under about 20% mean nothing. gcc's column is the
time of the source function, code inlined into others included (`scripts/llmrw/byfunction.py`); where two figures
stand, they come from two runs.

| program (total / gcc) | function | gpucc | gcc -O3 | share of the program | why |
|---|---|---:|---:|---:|---|
| particlefilter 1.67 | `findIndex` | 901 | 462 | 51% | search loop, one element at a time |
| kmeans 1.56 | `euclid_dist_2`, `find_nearest_point`, `kmeans_clustering` | 8585 | 4729-4988 | 82% | `a - b` computed twice, one chain of additions |
| lavaMD 1.31 | outside the program, mostly `exp` | 5852 | 3982-4029 | 62% | not found here; passed on |
| | `kernel_cpu` | 3535 | 2540-2964 | 38% | `index << 5` computed again for every member |
| lud 1.52 | `lud_omp` | 3033 | 1633-2132 | 59% | `sum[16]` stored and loaded in every pass |
| zlib 1.26 | `slide_hash` | 508 | 212 | 30% | loop that counts down, not vectorised |
| | `longest_match` | 431 | 348-356 | 25% | |
| | `deflate_slow` | 467 | 513-516 | 28% | no gap |
| x264 1.32 | `pixel_avg` | 1696 | 468 | 14% | 8 bytes wide, built elsewhere |
| | `mc_chroma` | 1152 | 759-776 | 9% | sign extensions of the counter, six per step |
| | `sad_16x16`, `sad_8x8` | 1007 | 177-236 | 8% | lanes added up in every row, a dead rest loop |
| | `pixel_hadamard_ac` | 617 | 264-301 | 5% | |
| | `pixel_sub_wxh` | 411 | 68 | 3% | overlap tests and set-up in every row |
| | `satd_8x4` | 2355 | 2717-2821 | 19% | no gap |
| SQLite 1.37 | `RunParser`, `Parser`, `yy_reduce`, `yy_find_shift_action` | 469-514 | about 317 | 21% | more instructions, no single cause: see "SQLite's parser" |
| | `sqlite3_complete` | 85 | 49-55 | 4% | |
| | `quickscan` | 80 | 50 | 4% | |
| zstd 1.56 | decoding a sequence, with its helpers | 235 | 164 | 39% | frame traffic |
| | `encodeSequences_body` | 119 | 99 | 20% | |

## The model's answers

13 functions, 19 answers (110 s each on average, 2090 s in all, 372,000 tokens written). `seqToCodes` was asked by mistake and not checked.
The checks ran on compilers that already had some of the changes below, so the answers for `slide_hash`, `findIndex`
and `lud_omp` competed with loops that were fixed already.

| function | answer | cycles of the program | gcc -O3 on the same source |
|---|---|---:|---:|
| `find_nearest_point` | four points side by side: **accepted** | -25.4%; with the new sums in order (fpreuse) **-7.2%** | -12.9%, -7.9% |
| `longest_match` | compare 2 and 8 bytes at a time: **accepted** | +192%, then **-5.0%** (the `sizeof` fault) | -5.0%, -2.2% |
| `mc_chroma`, second | | -2.9%, just under the line | -5.3% |
| `mc_chroma`, first | 64-bit counter | -1.1% | +0.7% |
| `execSequence`, `encodeSequences_body` | | -1.1%, +1.7% | -0.4%, +0.1% |
| `pixel_sub_wxh` | copies for widths 4, 8, 16 | -0.7% | 0.0% |
| `pixel_hadamard_ac`, second | | -0.4% | +9.9%, +5.2% (two runs) |
| `slide_hash`, `findIndex` | by hand unrolled | +1.8%, +66% against the new code | -6.8%, +14% |
| `quickscan` | spaces without the table | 0.0% | +0.3% |
| `sqlite3_complete` | none | | |
| `pixel_hadamard_ac` first, `pixel_sub_wxh` second | vector types, intrinsics: refused by gpucc | | |
| `kernel_cpu`, `lud_omp` | the patch does not match the file | not checked | |

- `longest_match` was measured without the guard that the model gave (the tool could not wrap this function), so the rewrite as measured is not
  proven for every state. The guards and facts of `encodeSequences_body` and `quickscan` were taken out by hand too.
- The second answers of zstd were not checked: at that time zstd did not build (a typedef of a system header).
- "Accepted" means equal output with gcc -O1 and gpucc on every input. No function was run alone on random arguments.

## The tricks, ranked

Worth is the change of the whole program, switch off against on, outputs equal. Places: our eight programs.

| # | trick | pattern | safe when | places | worth | gcc | effort |
|---:|---|---|---|---:|---|---|---|
| 1 | Search loops in blocks | `for (..) if (a[x] op v) { ..; break; }` | blocks are aligned, so they never touch a page of their own; nothing is stored before the hit | not counted | particlefilter 1769 -> 996 (with 2 and 3 in the same build) | does it | built twice; the version on the final code (`gpu_ir_search.cuh`) stays |
| 2 | Registers kept over the loop around a constant trip count, elements broadcast from memory | accumulators, or `sum[0..15]` loaded and stored in every pass | the outer loop does nothing but step integers and pointers; no overlap test needed | 12 (x264 11, lud 1) | lud -19.0%, x264 -3.1% | does it | **built** |
| 3 | Countdown loops as counted loops | `do { m = *--p; *p = e(m); } while (--n);` | each step touches its own element only | 2 (zlib) | zlib -29.2% | does it | **built** |
| 4 | Interleave the outer loop | a sum per row, rows independent | the rows are only read; the sums keep their own order | 1 known (kmeans) | -7.2% by hand | does not | medium to large; not built, under the line of 10% |
| 5 | Compare bytes in words | `a[0] == b[0] && a[1] == b[1] ..` | all bytes are known to be readable | not counted | zlib -5.0% by hand | does not (-2.2%) | medium: the proof that the bytes are readable |
| 6 | Values computed again in one block | `movslq %esi` six times, `index << 5` per member | always | 1221 places | upper bound: 5% of lavaMD, 4 to 5% of x264 | does it | medium: registers for the shared values |
| 7 | Set-up of a vector loop once, not per row | overlap tests and lane constants inside the outer loop | bounds and strides do not change | not counted | `pixel_sub_wxh`: 411 against 68 | does it | medium; with the gpuoff agent |
| 8 | Inline static functions that are called once, loops included | `yy_find_shift_action` | no state of their own, no `goto` | 237 in SQLite | SQLite -3% by hand, within the noise | does it | not built |

Places of number 6 are blocks with samples in them, counted by `scripts/llmrw/recomputed.py`; its time shares are spread evenly over a block's instructions.

## What was built

All in [vectorize.md](vectorize.md), section "Constant trip counts, countdowns"; `GPUCC_VECTOR_TIGHT=0` turns it off.

| program | off | on | gcc -O3 |
|---|---:|---:|---:|
| lud | 1.31 | 1.06 | 1 |
| x264 | 1.27 | 1.24 | 1 |
| zlib | 1.34 | 0.95 | 1 |

- **lud's 8.5 cycles.** With `sum[16]` in registers the loop still took 8.5 cycles a pass, gcc 2.9. The element to broadcast was loaded with `movss`, which keeps
  the upper half of `ymm0`: the sum of the pass before. Every mix of such scalar loads with 32-byte vectors, without `vzeroupper` in between, has this risk.
- **`memcpy(&v, p, sizeof v)`** called the library; only `sizeof(v)` was understood. None of our programs writes it that way.

## Limits

- The machine was busy; a function's share moves by 20% between runs, whole programs by 3%.
- The off/on figures come from two runs at three link addresses each. lud was measured again without reading its input file: 2402 -> 1570, gcc 1450 (medians of 5).
- Tested: `tests/hip/vector/run.sh` and 100 random programs of `fuzz_tight.py` (50 after the last change). lud's result matrix is equal in every bit to that of gcc -O0 and -O3 without contraction for five sizes.
  Sizes that are not a multiple of 16 are undefined in lud itself.

To run it again: `LLMRW_TMP=<scratch> python3 scripts/llmrw/llmrw.py bhot scripts/llmrw/examples-3/programs.json`, then `bprompts`, `bask`, `bcheck`. `scripts/llmrw/switchcmp.py
GPUCC_VECTOR_TIGHT=0 zlib lud x264` measures a switch. The two accepted answers are in `examples-3/`; x264's are not stored (GPL).

## SQLite's parser

Looked at afterwards, because the first version of the table gave gcc 229 to 253 million cycles: its `yy_reduce` is called `yy_reduce.isra.0` there and was left out. The
four functions take 514 against 317 million cycles (samples), 1490 against 940 million instructions with the tokeniser; that is a third of
all instructions that SQLite executes more than with gcc (6094 against 4508).

| tried | result |
|---|---|
| `Token` by value: `n` is stored as 4 bytes and loaded as 8 with its padding, which the store buffer cannot serve. 6 to 9% of all samples sit behind this load, with gcc too. Loaded as 4 bytes instead | **nothing**: 2315 against 2315 (21 paired runs of two binaries that differ in this one byte). The samples move to other functions. Not kept |
| `yy_find_shift_action` inlined (called once, has a loop, so our inliner refuses it) | -1.7% (by address -0.3, -2.1, -0.9%); one address alone had shown -3.5% |
| all static functions called once, up to 120 / 250 / 600 tokens (112, 170, 219 of them) | +0.1%, -3.0%, -2.8%; single addresses between -5.4% and +2.5%; file up to 3.8% larger |
| `GPUCC_INLINE_MAX_TOKS=384`, `COLD_TOKS=384`, `INLINE_LOOPS=1` | SQLite -0.1%, zlib -0.5%; zstd -4.7% in one comparison on a busy machine. **Not confirmed:** four rounds with a newer compiler gave +3% |
| absolute addresses for tables instead of `lea table(%rip)` | not tried: 1.3% of the instructions |

So there is no one cause. Of SQLite's instructions 14% touch the frame, 8% are register copies, 7% calls, returns and pushes, 5% sign
or zero extensions: the work of the slot stage. gcc's wrong guesses and table look-ups are the same as ours.

**For the next one who samples:** a place with many cycle samples may cost nothing. The processor waits there while it does other work, and without the wait
it would wait elsewhere. Change the one instruction in the binary and compare runs before building anything.
