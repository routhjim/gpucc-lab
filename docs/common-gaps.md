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
| 3 | floating-point constants, signs and zero without general registers | power -7%, bh -1% by hand | nothing (`xor; movq`, `movabs; movq`) | behind late folding, with a pool of constants behind the function | small; **built**, power -11% |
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

## Constants, signs and zero (`GPUCC_FPCONST`, on)

`src/gpu_ir_fpconst.cuh`, behind late folding; the patterns are at the head of that file. One new op, `IR_FPC`, carries the constant. The lowering puts the constants of a function behind its code, equal ones once, at a multiple of 16
bytes (`fpc_pool` in `src/gpu_ir.cuh`), so no relocation is needed; the host encoder does the same, the text emitter uses `.rodata`. A line of their own for the constants was tried: no difference.

| million, lowest of 3, batch2 6399e9a, off and on | gcc -O3 | off | on | change |
|---|---:|---:|---:|---:|
| power, cycles | 1654 | 2312 | 2057 | -11% |
| bh, cycles | 914 | 1263 | 1300 | +3%, see below |
| tsp, cycles | 695 | 616 | 618 | 0 |
| power, instructions | 1708 | 3908 | 3320 | -15% |
| bh, instructions | 1667 | 2580 | 2528 | -2% |
| lavaMD, instructions | 25379 | 36199 | 35535 | -2% |
| leukocyte, instructions | 71523 | 87236 | 86233 | -1% |

bh: with its two hot files mixed from both builds, either file alone is as fast or faster with the stage (1241 to 1272 and 1232 to 1275, against 1250 to 1413 without), both together 1267 to 1324. So it is taken for the place of the two files
relative to each other, not for a cost of the constants; that is an inference, the place itself was not varied. lavaMD and particlefilter ran once each on a busy machine: nothing to say about their cycles.

Removing a `xor` also removed the proof the early-exit stage (`gpu_ir_exit.cuh`) uses that the flags are dead; it looks further now. bh's `subdivp` had lost its exit in front of the prologue.

## Integer values still in the frame

`gapclass.py frame`. Default options (`GPUCC_VREG_EARLY` off), batch2 ebb8598; zstd from the older build of 5404239, because batch2 does not compile it with the benchmark's flags at the moment. Share of each program's own executed
instructions that access an integer slot of the frame, each slot under the first reason that holds:

| | all, ours | all, gcc | saves of callee-saved registers | address taken | lives across a call | no register free all its life | two widths or overlapping | other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| zstd | 24.0 | 13.6 | 2.3 | 8.3 (gcc 0.8) | 8.9 (gcc 5.0) | 0.9 (gcc 4.6) | 1.6 (gcc 2.2) | 2.1 |
| SQLite | 14.9 | 13.5 | 6.2 | 4.9 (gcc 3.7) | 3.1 (gcc 3.8) | 0 | 0 (gcc 2.7) | 0.6 |
| Lua | 9.4 | 6.6 | 4.2 | 0 | 2.9 (gcc 0.8) | | 0 (gcc 4.7) | 2.3, one function with a jump table |
| x264 | 8.6 | 7.0 | 2.3 | 1.3 | 1.6 | 2.1 | 0.1 | 1.2 |
| bh | 41.1 | 2.2 | 7.5 | 5.2 | 3.7 | 0 | 0.3 | 24.4, struct arguments |
| bisort | 1.8 | | 1.2 | 0 | 0.6 | 0 | 0 | 0 |

Saves are not comparable with gcc here: gcc mostly uses `push` and `pop`, which are not counted (nor are ours). "Address taken" means a `lea` of a place up to 64 bytes below the slot, so a neighbour's address counts too; the places below were checked by hand.

The ten hottest places, in % of their program:

| | place | share | why in memory |
|---|---|---:|---|
| 1 | bh `walksub`, `gravsub`, `subdivp`: 64-byte structs by value | about 24 | aggregate: copied 8 bytes at a time into argument places |
| 2 | Lua `luaV_execute`, four slots: -8, -0x10 (100 calls in their life, run 2 M times), -0x18, -0x20 | 5.5 | -8 and -0x10: rarely run calls; -0x18 and -0x20 cross no call as far as the tool sees, but it does not follow the jump table |
| 3 | Lua `luaD_precall`: five saves and restores | 2.4 or more | callee-saved registers saved on every entry |
| 4 | zstd `ZSTD_encodeSequences_body`, three `FSE_CState_t` (-0xa0, -0xc0, -0xe0) | 1.6 | address passed to `FSE_initCState2` in front of the loop; no call in the loop |
| 5 | zstd `ZSTD_decompressSequences_body`, `BIT_DStream_t` (-0x108, -0x100) | 1.4 | address passed to `BIT_reloadDStream`, called in the loop (8 M times); gcc has it inlined |
| 6 | SQLite `sqlite3RunParser` -0x30 | 1.3 | address passed to `sqlite3GetToken`, 33 M calls |
| 7 | zstd `ZSTD_compressBlock_doubleFast` -0xc0, -0xb8, -0xa8 | 1.2 | life contains `ZSTD_count` and `ZSTD_storeSeq`, 5 to 9 M calls; jump tables |
| 8 | zstd `ZSTD_encodeSequences_body` -0x1b8, -0x198, -0x180 | 1.1 | two halves: stored as 8 bytes, loaded as 4 (a struct of two `int` copied whole) |
| 9 | zstd `ZSTD_encodeSequences_body` -0x150, -0x138 | 0.9 | pressure: no register free all their life |
| 10 | SQLite `sqlite3RunParser` -0x9e8 and -0x38 | 1.0 | -0x9e8: part of an object whose address is passed to `getToken`; -0x38: one call, 2 M times, and no register free |

What follows: pressure is a small part. Saves on entry (3, and 6.2% of SQLite) need shrink-wrapping or registers chosen by it. Places 4 and 5 are inlining, not allocation: with `FSE_initCState2` and `BIT_reloadDStream` in line no address is left. Place 8 needs halves of a struct copy.

## Rounds: the same functions, ours and gcc's

A standing job. `scripts/gccstudy/funcdiff.py all` ranks the functions in which we execute most more than gcc -O3; `funcdiff.py <program>` shows their blocks side by side. Each round: the table, the
cheapest general fix by hand, then built. Cycles come from samples on a shared machine: differences under 5 points say little.

### 2027-01-01, batch3 1ce9909 with the rule for tables below

Cycles were taken in the timing slot; for the five programs with empty cells other work was running beside it.

| program | instr. ours / gcc | cycles ours / gcc |
|---|---:|---:|
| particlefilter | 1.11 | 1.60 |
| kmeans | 1.13 | 1.09 |
| bh | 1.52 | 1.31 |
| zstd | 1.47 | 1.66 |
| em3d | 1.04 | 0.93 |
| power | 1.94 | 1.24 |
| sqlite | 1.35 | 1.36 |
| x264 | 1.57 | 1.26 |
| lud | 1.09 | 1.06 |
| zlib | 0.95 | 0.95 |
| lavaMD | 1.40 | |
| leukocyte | 1.21 | |
| tsp | 1.66 | |
| bisort | 1.56 | |
| lua | 1.29 | |

| program | function | instr. ours | gcc | cycles ours | gcc | gap, % of the program's cycles | extra instructions by class, % of the program's |
|---|---|---:|---:|---:|---:|---:|---|
| power | `optimize_node` | 2835 | 1143 | 1497 | 1120 | +22.7 | frame +38.3, fp +24.8, repeat +13.9, load +6.3, addr +5.4, move +5.1, cond +2.4, branch +2.4, store +1.6 |
| tsp | `tsp` +conquer +merge +reverse | 1218 | 622 |  |  |  | move +30.2, load +16.5, cond +11.3, repeat +8.6, branch +7.3, fp -4.6, store -1.6 |
| bisort | `Bimerge` | 1304 | 718 |  |  |  | call +12.0, branch +11.9, load +7.6, cond +6.3, move +6.1, const -4.3, extend +4.3, arith +1.9, store -0.7 |
| zstd | `ZSTD_decompressSequences` +ZSTD_execSequence +BIT_reloadDStream +ZSTD_wildcopy | 1030 | 637 | 253 | 131 | +32.8 | frame +10.4, simd -4.6, store +4.1, call +4.1, load +3.2, move +1.9, cond +1.8, branch +1.5, invar +1.1, const +0.7 |
| bh | `walksub` | 1157 | 775 | 732 | 352 | +38.5 | frame +16.7, store +4.2, cond +2.1, simd -1.9, addr -1.2, extend +1.1, move -0.9, call +0.7 |
| lua | `luaD_precall` | 821 | 500 |  |  |  | frame +6.6, move +4.5, call +2.4, store +2.3, branch +1.4, nop +1.3, addr +1.1, repeat +0.8, arith -0.6 |
| particlefilter | `particleFilter` +findIndex | 3910 | 3006 | 1250 | 546 | +67.0 | arith +8.0, frame +7.3, load -4.1, fp +2.5, extend +2.2, repeat +1.2, simd -1.0, move +0.8 |
| bh | `gravsub` | 1085 | 790 | 428 | 540 | -11.4 | frame +9.9, simd -8.9, fp +8.7, store +2.8, branch +2.3, cond +2.3, load +1.2, move -0.7, call +0.6 |
| zstd | `ZSTD_compressBlock_doubleFast` +ZSTD_compressBlock_doubleFast_noDict_generic +ZSTD_count +ZSTD_storeSeq | 686 | 454 | 160 | 101 | +15.7 | frame +3.2, move +2.5, addr +2.0, load -1.9, call +1.9, branch +1.7, arith +1.5, store +0.9, repeat +0.7, extend +0.7, invar +0.7 |
| leukocyte | `ellipsetrack` +MGVF +heaviside | 21466 | 11750 |  |  |  | frame +6.1, load +3.7, fp +1.6, move +0.8 |
| x264 | `get_ref` +pixel_avg | 1075 | 307 | 236 | 86 | +8.5 | frame +2.4, addr +2.1, branch +1.9, arith +1.4, cond +1.2, move +1.2, fp +0.8, extend +0.6 |
| kmeans | `kmeans_clustering` +euclid_dist_2 +find_nearest_point | 19584 | 16799 | 5659 | 5130 | +7.8 | fp +20.1, simd -13.7, move -6.2, addr +4.9, frame +3.7, arith -2.4, repeat +1.8, branch -1.7, const +1.7, store +1.5, load +1.2, cond -1.2, call +1.1, extend +0.9 |
| bisort | `RandTree` +skiprand +mult | 590 | 450 |  |  |  | repeat +6.0, addr -3.3, invar +2.2, arith +1.5, extend +1.5, move +1.3, frame +0.9, call +0.6 |
| lua | `luaV_execute` | 1314 | 1153 |  |  |  | arith +8.3, move +3.3, frame +2.4, extend -2.4, load -0.7, branch +0.6 |
| bh | `subdivp` | 181 | 22 | 52 | 17 | +3.5 | fp +2.4, move +2.1, frame +1.5, call +1.0, cond +0.9, load +0.8 |
| x264 | `sub4x4_dct` +pixel_sub_wxh | 709 | 198 | 154 | 64 | +5.1 | frame +3.1, arith +2.7, simd -1.5, addr +1.4, branch +1.0, cond +0.9 |
| lud | `lud_omp` | 4993 | 3987 | 1173 | 1022 | +5.6 | simd -6.7, addr +6.2, arith +5.4, extend +4.9, load -1.8, invar +1.2, repeat +0.6 |
| sqlite | `sqlite3RunParser` +yy_find_shift_action +sqlite3Parser +yy_shift | 1088 | 715 | 387 | 243 | +8.6 | repeat +2.2, addr +1.3, load -1.2, arith +1.2, cond +1.1, call +1.1, extend +1.0, move +0.7, store -0.7 |
| zlib | `longest_match` | 1189 | 834 | 440 | 348 | +7.0 | addr +4.0, extend +1.7, invar -1.6, load +0.7, cond +0.7 |
| x264 | `pixel_hadamard_ac` | 633 | 237 | 128 | 55 | +4.1 | arith +3.7, move +1.0, simd -0.9, repeat +0.7 |

What the pairs of blocks show:

- **A table's numbers counted as code.** `ZSTD_LLcode` (a table of 64 numbers and one `return`) was called twice per sequence. Their tokens do not count any more ([inlining.md](inlining.md)). By hand, in the timing slot,
  four rounds, all the same way: zstd 577 -> 543 M cycles (-6%), 2539 -> 2499 M instructions. Built: 585 -> 554.
- **zstd's other helpers.** `BIT_reloadDStream` is refused because it takes the address of a `static const` object, `FSE_initCState2` for 102 tokens at a call outside a loop. In line, `ZSTD_encodeSequences_body` is left without
  any address of a slot, and nothing is gained: no register is free for the slots all their life. Lowest of four rounds against 577: decompressor with the address moved out and a larger budget 566, `ZSTD_count` in the
  match loop 559, `ZSTD_storeSeq` as well 575. The symbol table's two halves read one by one: 7% slower, one register more each.
- **`GPUCC_INLINE_MAX_TOKS=384`, `COLD_TOKS=384`, `LOOPS=1` for everything: zstd 595, 3% slower.** An earlier -4.7% for the same settings did not hold up.
- A shift count `64 - a - b`: gcc adds and negates, since the count is taken modulo 64; we load 64 and subtract twice. Three times per sequence in zstd's decompressor. Not built.
- **bh's `walksub` copied into itself**: 1312 -> 1160 M cycles (-12%), four rounds. It had 129 tokens and a loop, and the limit for recursive functions was that for all others. Built.
- Dropped after measuring: inlining a static function with a single caller whatever its size (SQLite between +2% and -1.5%, kmeans +0.5%); functions that call and use slots without `rbp` (two instructions per call are 1.9% of
  SQLite's and under 1% of the others', and gcc itself is as fast with a frame pointer, 1639 against 1644 M cycles on SQLite).
- `ZSTD_execSequence`: nine stores into the frame in front of its first compare (five saved registers, parameters).

### 2027-01-01, second round: zstd and SQLite (6cf7c67)

Nothing was built in this round. What was tried, in the timing slot unless noted, so that nobody tries it again:

- **We execute two to three times as many calls as gcc**: SQLite 138 M against 68 M, x264 47 M against 16 M, zstd 23 M against almost none. Putting more in line does not pay, though: see the limits above, and small bodies with loops
  ([inlining.md](inlining.md)).
- **zstd's bit reader in registers.** `BIT_DStream_t` stays in the frame because calls of `BIT_reloadDStream` get its address, and every read loads and stores it. By hand, with its fast path written out at every place and the
  rare path working on a copy, so that no address leaves: 565 to 577 M cycles against 552 to 622 (one of three rounds disturbed), no gain. The registers are missing elsewhere then.
- **SQLite does not wait for instructions.** Cycles in which the front end delivered nothing (event 0xA9): 530 M, gcc 419 M, of 2206 and 1630. Our code is smaller than gcc's (1.61 against 1.72 MB), and function alignment 16 or 32, no
  loop alignment or a smaller inlining budget are 1 to 7% slower. Cycles follow instructions (1.35 both). The 1.11 without such cycles in [vregs.md](vregs.md), section 8, no longer holds.
- **Saving callee-saved registers**, with `push` and `pop`, million instructions: SQLite 501 against gcc's 168 (a fifth of its gap), x264 269 against 68, zstd 80 against 4. Twice as many entries, and more registers per entry
  (`x264_pixel_satd_8x4` 6 against 1). Looked at on the same day: Lua gains 1 to 2%, SQLite about 1% ([vregs.md](vregs.md), section 9).
  The rest is needed where it stands: we enter twice as many functions.

## Tools

- `scripts/gccstudy/gapclass.py`: builds the 15 programs, samples them, prints the tables above (`table`, `funcs`, `hist`, `idioms`, `ablate`, `list`).
- `scripts/gccstudy/handasm.py`: the rewriting by hand.
- `scripts/gccstudy/funcdiff.py`: function by function against gcc, blocks side by side.
- `scripts/gccstudy/evcnt.c`: counts of raw Zen events for one run.
