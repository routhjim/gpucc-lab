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
