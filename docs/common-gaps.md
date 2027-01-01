# What the remaining gaps have in common

Question: 15 programs are 3% to 70% behind gcc -O3. Is there something they share, so that one technique closes several gaps?
Measured 2027-01-01 on batch2 (5404239), default options, Ryzen 9 8945HX. Instructions are exact totals, spread over basic blocks by samples. Cycles are
the lowest of 3 on a busy machine: take differences under 4% as zero. Single causes are in [gaps.md](gaps.md), older flag-by-flag numbers in
[gcc-gap-plan.md](gcc-gap-plan.md); neither was measured again.

## Short answer

1. **Values in the frame are the largest shared class**: in 8 of 15 programs they are 6 or more of the extra instructions per 100 of gcc's. In the integer programs that is the register
   redesign's work. In the floating-point ones one cause was nobody's: **a call in the live range kept a `double` in memory for its whole life**, and every `sqrt` contains
   a call, for negative operands, that never runs. Built, see "Values around calls".
2. **Values computed again inside one block** come second: seven programs, but only two with more than 10 per 100, and worth little time: 2% for lavaMD by hand.
3. **Better instructions** exist for few things that run often. Floating-point constants matter for power (-7% by hand) and bh (-1%); everything else is under 1%.
4. **Scalar loops that gcc has as vectors** (kmeans, particlefilter, zlib, x264) share the word, not the cause: each needs another extension of the vectoriser.
5. em3d, bisort and lud have a cause each. No shared technique reaches them.

## Classes of extra instructions

Extra instructions per 100 of gcc's, by class. `repeat`: the same value was computed on the way to here and nothing changed since. `invar`: the same value in every iteration of the innermost
loop. `addr`: `lea`, and arithmetic only used as an address. `lib`: outside the program.

| program | instr. / gcc | frame | move | extend | addr | const | repeat | invar | cmp, set | branch | call, push | load | store | arith | fp | simd | lib |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| particlefilter | 1.12 | +4 | +1 | +2 | 0 | -1 | +1 | +1 | 0 | 0 | 0 | -2 | 0 | +4 | +1 | -1 | +1 |
| kmeans | 1.79 | +5 | -6 | +1 | +2 | 0 | +27 | +1 | +12 | +11 | +1 | +15 | +2 | +11 | +26 | -28 | +1 |
| bh | 1.73 | +48 | +5 | +2 | 0 | +2 | 0 | +1 | +7 | +5 | +8 | +2 | +8 | +1 | -2 | -14 | 0 |
| zstd | 1.50 | +21 | +7 | +1 | +3 | +1 | +1 | +2 | +2 | +3 | +6 | +1 | +6 | +3 | 0 | -5 | 0 |
| em3d | 1.52 | +2 | +1 | +1 | 0 | +1 | 0 | 0 | +9 | +8 | +1 | +17 | 0 | +7 | 0 | 0 | +6 |
| power | 2.42 | +62 | +18 | 0 | +6 | +11 | +17 | -1 | +2 | +2 | +1 | +6 | +3 | +4 | +21 | -10 | 0 |
| SQLite | 1.35 | +6 | +2 | +3 | +2 | 0 | +3 | +2 | +1 | +3 | +7 | +1 | 0 | +3 | 0 | 0 | +2 |
| x264 | 1.80 | +9 | -1 | +7 | +3 | +7 | +6 | +1 | +4 | +7 | +2 | +4 | +3 | +35 | +3 | -11 | +1 |
| lud | 1.25 | +4 | -1 | +4 | +9 | +6 | 0 | 0 | +2 | +2 | 0 | -2 | 0 | +5 | 0 | -4 | 0 |
| zlib | 1.21 | -1 | +2 | +2 | +9 | 0 | -1 | -1 | +4 | +10 | 0 | +4 | +2 | +4 | 0 | -13 | 0 |
| lavaMD | 1.43 | +3 | +11 | 0 | 0 | 0 | +8 | +1 | 0 | 0 | 0 | +3 | 0 | +1 | +1 | 0 | +15 |
| leukocyte | 1.23 | +6 | +1 | +1 | 0 | 0 | 0 | +1 | +1 | 0 | 0 | +2 | 0 | +1 | +1 | 0 | +9 |
| tsp | 1.67 | +20 | +16 | 0 | 0 | +1 | +5 | 0 | +20 | +9 | +1 | +13 | -1 | 0 | -11 | 0 | -6 |
| bisort | 1.56 | +2 | +8 | +7 | -4 | -5 | +7 | +3 | +8 | +12 | +13 | +2 | 0 | +5 | 0 | 0 | -2 |
| Lua | 1.29 | +9 | +8 | -3 | 0 | -1 | +1 | -1 | +2 | +2 | +2 | -1 | +3 | +7 | 0 | 0 | 0 |

The `lib` entries of lavaMD and leukocyte are not explained: both builds call the same libm the same number of times (the blocks around the calls ran equally often), results are equal. Part of it is samples
that land behind a call instead of in front of it.

Functions that hold the gaps: particlefilter `findIndex`; kmeans `euclid_dist_2`; bh `walksub`, `subdivp`, `gravsub`; em3d `make_neighbors`; power `optimize_node`; lud `lud_omp`; zlib
`slide_hash`, `longest_match`, `inflate_fast`; lavaMD `kernel_cpu`; leukocyte `MGVF`, `heaviside`; tsp `conquer`, `merge`; bisort `Bimerge`, `skiprand`; Lua `luaD_precall`, `luaV_execute`; zstd
`ZSTD_encodeSequences_body`, `ZSTD_decompressSequences_body`, `ZSTD_compressBlock_doubleFast`; SQLite the parser; x264 is spread out, `pixel_avg` first.

## gcc with passes off

Executed instructions, % over -O3 (only those that change something by 2% or more; cycles were too noisy to use):

| off | particlefilter | kmeans | bh | em3d | power | lud | lavaMD | leukocyte | tsp | bisort |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| vectoriser | +1 | +43 | -3 | 0 | -4 | +58 | 0 | 0 | 0 | 0 |
| redundancy elimination (fre, pre, gcse, dominator, cse follow-ups) | +1 | +2 | +1 | 0 | +1 | 0 | 0 | 0 | -1 | 0 |
| loop-invariant motion, pre | 0 | +12 | +1 | 0 | -1 | +1 | 0 | +8 | 0 | 0 |
| induction variables (ivopts) | +19 | +10 | +1 | +16 | 0 | +4 | +6 | +2 | 0 | 0 |
| forward propagation | 0 | +2 | 0 | 0 | 0 | +2 | 0 | +1 | 0 | -3 |
| inlining, constant clones | 0 | +4 | +1 | 0 | +31 | 0 | 0 | 0 | +16 | +23 |
| if-conversion | +1 | +1 | -1 | 0 | -1 | 0 | 0 | 0 | -7 | 0 |
| complete unrolling, peeling | 0 | +9 | +1 | 0 | +22 | +12 | 0 | 0 | 0 | +2 |
| caller saves, register use across calls, shrink-wrapping | 0 | +2 | +2 | 0 | +10 | 0 | 0 | 0 | +2 | +1 |
| reassociation, strength reduction, sinking | +9 | 0 | 0 | 0 | +1 | 0 | 0 | 0 | 0 | +5 |
| struct scalarisation; coalescing; scheduling | 0 | 0 to +3 | 0 | 0 | 0 to +1 | 0 to +1 | 0 | 0 | 0 | 0 |

Redundancy elimination can be switched off and nothing happens: the redundancy never arises in gcc, or its allocator-side clean-up takes it. So the shared part of the gap (frame, moves, repeats) is, as in
the first study, the part of gcc without a switch: values have names until registers are assigned. The switchable passes with a large effect have it in one to four programs each. Loop addressing
(ivopts) is the broadest, but our loops in those four programs do not lose there: they use indexed addresses, and `addr` is 0 to 2 (lud: +9).

## By hand

`scripts/gccstudy/handasm.py` rewrites the hot functions in finished machine code. Million cycles; the gpucc of this table is older than the one in the results below and linked from objects.

| | gcc | gpucc | values around calls | constants | values kept in a block, copies, memory operands | all, with VEX forms |
|---|---:|---:|---:|---:|---:|---:|
| tsp | 708 | 806 | 706 | 0 | 0 | 715 |
| bh | 961 | 1549 | 1436 | -1% | -6% | 1454 |
| power | 1653 | 2530 | 2425 | -7% | -12% | 2106 |
| lavaMD | 6442 | 7916 | 7935 | | -2% | 7468 |
| particlefilter | 1047 | 1737 | 1739 | | | 1685 |
| leukocyte | 27807 | 30620 | 30511 | | | 30506 |
| kmeans | 6592 | 10258 | 10142 | | | 10133 |

## Ranked

| | technique | programs, cycles | what we have | place | effort, risk |
|---|---|---|---|---|---|
| 1 | a floating-point value stays in its register around a call, if moves at the call cost less than the accesses | tsp -12%, bh -7%, power -4% by hand | `o2_xslot_stage`: whole live ranges without a call only | in that stage | small; **built** |
| 2 | floating-point values by block: a stored or loaded value is not loaded again, loads become operands, copies go | power -12%, bh -6%, lavaMD -2% | the remembered-memory stage leaves XMM values out on purpose; the combiner folds loads where nothing is in between | remembered memory plus the combiner; or XMM webs in the register redesign, which would cover 1 and 2 | medium; the redesign's agent should decide where |
| 3 | floating-point constants, signs and zero without general registers | power -7%, bh -1% | nothing (`xor; movq`, `movabs; movq`) | instruction selection, with a pool of constants behind the function | small |
| 4 | local common subexpressions with the sign extensions and address shifts in them | instructions: bisort 7, x264 6, lavaMD 8, SQLite 3 per 100; cycles 2% at most on lavaMD | the value pass finds a value only while a register still holds it | value pass plus a free register, or on webs | medium |
| 5 | sign extensions whose upper half nobody reads | 0.75% of our instructions: bisort 4.5, x264 2.3, SQLite 0.6 | forward facts (`o2f_facts_stage`), no backward ones | next to the forward facts | small |

**Not common** (one program each): the small-pointer test per element (em3d), the vector loops entered for 16 elements with addresses made anew (lud), a search loop with an early exit (particlefilter), the saturating
subtraction loop `slide_hash` (zlib), `n / m` and `n % m` computed twice and five registers saved on every entry (bisort), 64-byte structs copied by callers (bh), averages and sums over 8 or 16 bytes (x264).

## Kinds of instructions

Latency and operations on Zen 4 from Agner Fog's instruction tables (agner.org, "AMD Zen 4", Ryzen 9 7900X). "Runs" is the share of gpucc's executed instructions, averaged over the 15 programs, then the programs with most.

| we emit | better | why | runs | saves |
|---|---|---|---|---|
| `movabs $c,r; movq r,x` | `movsd c(%rip),x`, or `c(%rip)` as the operand | `movq x,r` is 2 operations with latency 4; the pair is 3, a load is 1 | 0.8%: power 6.8, bh 2.2 | 2 to 3 of 3 operations; power -7% cycles together with the next two |
| `xor r,r; movq r,x` for 0.0 | `pxor x,x` | 3 operations to 1 | in the row above | |
| sign or `fabs` through `movq`, two shifts, `movq` | `andpd`/`xorpd` with a constant | latency 9 to 1 | 0.07%: power 0.8 | |
| `load; op` on XMM | memory operand | 2 operations to 1 | 0.9%: power 5.7, bh 2.9 | part of number 2; power -4% |
| `movaps D,S; op D,X` | `vop X,S,D` | the copy has latency 0 but takes a place | 0.9%: bh 3.8, tsp 3.6, power 2.4 | nothing measurable (power, tsp, bh) |
| `movslq` nobody needs | nothing, or `mov` | 1 operation, latency 1, four per cycle | 0.75%: bisort 4.5, x264 2.3 | not measured; at most a part of the share |
| `movslq 4(..)` from memory | `mov` | the same: 1 operation | 0.5% | one cycle of latency or less |
| `lea (a,b),a` | `add b,a` | the same cost; one byte | 0.9%: zlib 8.3 | nothing |
| `mov c,%ecx; shl %cl` | `shlx` | `shl %cl` costs the same as `shlx`; the copy has latency 0 | 0.15% | nothing |
| compare apart from its jump | together | fuses | 0.01% (gcc: 0.25%) | nothing |
| `load, op, store`; load, then extend or compare | one instruction | | under 0.02% each | done already |
| `cvtsi2sd`, `sqrtsd` into a register with an old value | `pxor` first | false dependency | 0.09%: particlefilter 0.9 | not measured |
| `mulsd; addsd` | FMA | changes results; only where contraction is allowed | 1.6% | not by default |

What gcc -O3 -march=znver4 does differently in these programs is mostly vector width (em3d 0.37 times the instructions of -O3, bh 0.69, lud 0.74) and the VEX forms. BMI, `cmov`, `adc` and `rep movs` play no part in these 15 programs.

## Values around calls (`GPUCC_XCALL`, on)

`src/gpu_ir_xslot.cuh`. A frame slot that holds a `double` or `float` gets a register even if a call lies in its life. In front of the call the value is stored, behind it loaded, if that costs less than the accesses it saves. How often a
place runs comes from the same guess as in [ranges.md](ranges.md): an arm of an `if` that makes a call runs less often than the other one. The moves are laid by the frame-slot stage's `o2s_lay_moves`. Only calls that are entered from the op above and go on to the op
below are split; a slot whose address is taken stays in memory as before.

- The op in front of the call must leave the registers alone too, since the stores stand behind it. Forgetting that gave wrong results in 6 of 200 random programs, which is what `tests/hip/fuzz_xcall.py` is for.
- The search without a branch (`GPUCC_FMIN`) took the load behind the call for a second writer of the smallest value and kept its branch: tsp got 24% slower. It looks for the call in front of the load now.

Million cycles and instructions, batch2 ebb8598, off and on, lowest of 3 in the last of three rounds on a busy machine (the first round was 10 to 35% slower throughout; the differences had the same sign in all three):

| | gcc -O3 | off | on | change | on / gcc |
|---|---:|---:|---:|---:|---:|
| tsp, cycles | 696 | 758 | 645 | -15% | 0.93 |
| bh, cycles | 914 | 1343 | 1232 | -8% | 1.35 |
| power, cycles | 1653 | 2379 | 2309 | -3% | 1.40 |
| tsp, instructions | 877 | 1458 | 1457 | 0 | 1.66 |
| bh, instructions | 1667 | 2695 | 2580 | -4% | 1.55 |
| power, instructions | 1708 | 4154 | 3908 | -6% | 2.29 |

kmeans, em3d, lud, lavaMD and bisort get the same code. In particlefilter and x264 code changes that hardly runs (same number of instructions). Less than by hand in power, because there ten slots got a register and here the
stage shares XMM0 to 13 with what the code already uses. Not measured: compile time.

## Tools

- `scripts/gccstudy/gapclass.py`: builds the 15 programs, samples them, prints the tables above (`table`, `funcs`, `hist`, `idioms`, `ablate`, `list`).
- `scripts/gccstudy/handasm.py`: the rewriting by hand.
