# The widest gaps outside the five programs, and what closing each would be worth

Measured 2026-12-31 (branch vregs 6756005, `GPUCC_VREGS=1 GPUCC_RANGES=2`), Ryzen 9 8945HX, one pinned core on a busy machine, user-mode cycles, lowest of 3 unless noted.
"By hand" means: the source (or, for `tsp`, the machine code) was changed to what the compiler would have to produce, and compiled with the same gpucc; outputs compared for tsp, power, bh, x264.
Nothing here is built yet.

## Ranked by worth over all programs

27 programs: the five, x264, xz, ten Olden, ten Rodinia. "Mean" is the gain spread over the geometric mean of all 27, if no other program moved.

| | what gcc does and we do not | program | now / gcc | by hand | mean |
|---|---|---|---|---|---:|
| 1 | a pointer that a loop loads again and again is loaded (and decoded, if small) once in front of it | em3d | 1.74 | 1.37 (-21%) | |
| | | leukocyte | 1.24 | 1.07 (-14%); its main loop 7.0 -> 2.8 G | 1.4% |
| 2 | a struct passed by value is used where the caller put it, not copied into the frame first | bh | 1.60 | 1.19 (-27%) | 1.2% |
| 3 | `if (x < min) { min = x; best = p; }` on doubles without a branch | tsp | 1.36 | 1.12 (-18%) | 0.7% |
| 4 | floating-point arithmetic on constants, with `sqrt`, done by the compiler | power | 1.43 | 1.18 (-18%) | 0.7% |
| 5 | `(a-b)*(a-b)` computes `a-b` once | kmeans | 1.64 | 1.44 (-12%) | 0.5% |
| | | tsp | | nothing measurable | |
| 6 | loops over 8 bytes or words with a vector of 8 | x264 | 1.38 | 1.31 (-5%) for `pixel_avg` alone | 0.2% |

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
- **particlefilter** 1.68: `findIndex`, a search loop that gcc turns into vector code with an early exit. Unrolled four times by hand: 1764 -> 1634 only. Needs the vectoriser.
- **lud** 1.38, half of it in libc: the inner loop is vector code already, its addresses are computed anew for every row of 16 elements. Not tried by hand.
- **lavaMD** 1.23, **heartwall** 1.09 (2.7 times the instructions, limited by the same additions).
- **perimeter** 1.13, **bisort** 1.11. **voronoi** 0.98, **mst** 0.78, **health** 0.76: nothing to do.
- **treeadd** is not a gap of its own: 0.90 with 20 levels, 1.64 with 21, 1.47 with 22. We inline the recursion three deep, and whether the last call is one for an empty subtree depends on the depth. A test for an empty subtree in front of each
  call, by hand, helped with 21 levels and hurt with 22.
- **xz**: mispredictions are equal; its gap is frame traffic and is the redesign's.

The first table of these programs (one run each) overstated some: bisort 1.31 is 1.11.

## Tools

`scripts/gccstudy/survey.py` (with `esamp.c`): instruction shares by pattern and where the mispredictions are.

## Found on the way

- A second definition of the same function in one file is accepted without a message.
- Inline assembly: an operand with constraint `x` is given a general register, which the assembler refuses.
