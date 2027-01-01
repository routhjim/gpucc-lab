# Straight-line code in vectors: what it would reach

Counted and tried by hand before building anything. Times in ns per call, second machine, lowest of 9, under the timing lock; the hand versions compiled by gcc with AVX2, all results equal.

## By hand

| function (x264) | gpucc | gcc -O3, AVX2 | clang -O3 | clang, no straight-line vectors | clang, AVX2 | by hand |
|---|---:|---:|---:|---:|---:|---:|
| `satd_8x4` | 18.3 | 22 | 14.2 | 26.5 | 9.2 | **9.5 to 9.8**; only the second loop as vectors: 22.5 |
| `sub4x4_dct` | 23 to 25 | 8.7 | 14.4 | 14.4 | 8.2 | 7.0 to 8.1 |

1. **Half of it is worth nothing.** With four neighbouring stores or loads turned into one vector and the other half left scalar, `satd_8x4` stays where it is: four 4-byte stores followed by one
   16-byte load of the same bytes cannot be forwarded in the processor. It pays when the small array disappears and its rows stay in vector registers from one loop to the next.
2. **SSE2 is not enough**: the same hand version took 27 ns without AVX2 (no 32-bit multiplication).
3. **`sub4x4_dct` is another problem.** Straight-line vectors change nothing there in clang, and gcc takes 8.7 without the hand version: loops written out and the small arrays in registers do it.

## Reach

| program | functions | share of our time | if they come to the hand versions (estimate) |
|---|---|---:|---:|
| x264 | `satd_8x4`, and the same butterflies in `hadamard_ac`; `satd_4x4`, `sa8d_8x8` not profiled lately | 26% (the first two) | -12 to -13% |
| x264 | `sub4x4_dct` (also by scalar means) | 5% | -3% |
| power | pairs on `[0]` and `[1]`, `P` and `Q` in `optimize_node` and what it calls | not counted here | clang: 1419 to 1288 M cycles, -9%; its loops of 2 have to be written out first |
| zstd | nothing found: with and without, clang's instructions differ by less than 4% | | 0 |

`hadamard_ac` and power were not tried by hand. SQLite and xz: as zstd.

## What follows for the design

Groups of stores alone are too small a unit. The unit is a block with the short counted loops in it written out and its small local arrays taken apart into values:

1. Walk the block symbolically: every element of a local array whose address goes nowhere is a value; what remains are loads, stores, and scalars used afterwards.
2. Start at 4 (integers of 32 bits, `float`), 8 (16 bits) or 2 (`double`) results of the same form, go back operand by operand. Four loads side by side are one load, one value four times is
   a broadcast, four lanes of values already in vectors are a shuffle; a sum over all lanes ends in a horizontal addition.
3. Cost: vector operations plus shuffles against scalar operations; any group that has to be put together lane by lane from scalars counts as four. No gain, no change.
4. Stores and loads are only moved across each other when both go through the same pointer with different constants, or the array is local. `double` only where every operation stays the same operation.

Its place is in front of the code generator, as text, like the loop vectoriser: the instructions and the register choice for vectors exist there already.

## State and plan (step 2 paused; not for dev yet)

Step 1, short loops over small local arrays written out, is done ([inlining.md](inlining.md)). Step 2 is `src/gpu_block_vec.hpp`, on by default on this branch, `GPUCC_VECTOR_BLOCK=0` switches it off:
four lanes of 32-bit integers; results are long sums and groups of four stores (16 or 32 bits); loads of 8 to 32 bits; mixed sums and differences, permutations, 4x4 transposes, every second byte; a cost rule
(vectors at most two thirds of the operations); registers by next use, moves to the stack. Only functions in which a small local array disappears.

Measured once: `satd_8x4` 18.3 -> 8.8 ns, `sub4x4_dct` 16.0 -> 6.9 ns, x264 as a whole 0.91 of gcc's cycles and 1.07 of its instructions (1.11 and 1.39 before, in an earlier run; the comparison run with
the switch off was stopped). Taken in x264: `satd_8x4`, `satd_4x4`, `sa8d_8x8`, `dct4x4dc`, `sub4x4_dct`.
Checked: 550 random programs on the host with a stand-in for the vector builtin (2110 vector functions, 0 wrong; two planted bugs were both found), 12 with gpucc itself
(42 functions, 0 wrong), three older tests.

To do, in this order:

1. Before dev: merge dev, integration test, vector suite (`tests/hip/vector/run.sh`; its expectations may change), `sameobj.sh`, compile time and size of sqlite3.c, 100 seeds of
   `tests/hip/vector/fuzz_block.py` with gpucc; put a few seeds into `run.sh`; a small test of its own with look-alikes that must stay scalar (volatile, overlapping pointers, `goto` into the block).
2. `hadamard_ac`: evaluated completely, but 489 against 736 operations just misses the cost rule once moves are added. Look for repeated rows in `across()` first, not at the rule.
3. Reads and stores through different pointers are refused when a store stands in between; `sub8x8_dct8` and `add4x4_idct` stop there or for want of a group (`GPUCC_BLOCK_TRACE=1` says where).
4. `double` in pairs for power: the evaluation knows only 32-bit integers today. Floating-point sums must keep their order.

Profile of x264 after the lanes of 16 bits ([vectorize.md](vectorize.md)), share of samples: `satd_8x4` 18%, `hadamard_ac` 7.5% (gcc needs half the time for it: item 2), `pixel_avg` 7.5%, `mc_chroma` 6%, `sub8x8_dct8` 3%
(gcc half: item 3). Items 2 and 3 are next, at most 3.5% and 1.5% of x264.
