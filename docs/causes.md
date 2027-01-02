# Where the extra instructions come from, over the whole set

`scripts/gccstudy/causes.py` (2027-01-01, dev a2a2060): 175 programs compiled with gcc -O3 and gpucc, each run once under the processor's own sampler of retired operations (`opsamp.c`; precise addresses, 8000 samples or more), 20 minutes at 3 jobs on a busy machine.
Samples become counts per block, blocks are scaled to the exact instruction count, and every instruction gets one class (`gapclass.py`, `calls.py`). Every program weighs the same: figures are % of the instructions of gcc's build. Against the exact count of SQLite
(docs/gaps.md), in %: branches 3.4 / 3.4, arithmetic 2.8 / 2.6, repeated and in loops 3.2 / 2.9, calls 1.3 / 1.4, extensions 1.1 / 1.2, loads 1.2 / 1.1, frame across calls 3.6 / 4.9, entry and exit 1.6 / 2.6, compares 2.4 / 1.3 (with conditional moves here).

Mean extra: 34% over all, 42% over the 111 programs in which vectors are under 5% of the instructions with either compiler (95 of them over 10%; an arithmetic mean, the geometric one is 1.25 over all). Of those 42 points:

| cause | points | largest cause in | what is missing |
|---|---:|---:|---|
| registers as a whole: moves 5.9, frame across calls 2.9, other frame 2.0, entry and exit 1.1 | 11.8 | 35 | weights by block frequency (branch rfreq); copies that could share a register |
| values made again: repeated 2.9, the same in every round of a loop 2.1, other addresses of globals 1.1 | 6.1 | 9 | value numbering over blocks; `lea table(%rip)` alone is 2.8 |
| compares and jumps | 5.0 | 7 | 1.3 from two Dhrystones and dt |
| extensions 3.4, `mov eax,eax` 0.8, repeated ones 0.3 | 4.4 | 7 | `int` kept extended; `movsxd` is over 1% in 48 programs |
| arithmetic | 4.4 | 19 | |
| loads | 2.8 | 5 | |
| addresses (without globals) | 1.7 | 9 | |
| library 2.3, calls 1.3, stores 1.3, jumps 0.8, constants 0.7 | 6.4 | | calls: what gcc takes in |

Counted causes overlap a little: the move in front of a repeated shift counts as a move. Median programs look the same with smaller numbers (moves 2.7, arithmetic 1.9, addresses 1.3, loads 1.1, extensions 1.0).

**Against docs/gcc-gap-plan.md, part 2** (judged on five programs): it filed value numbering over blocks under "not worth it here". On the wide set values made again are the largest group outside register allocation.

## For the register stage

% of gcc's instructions; "over 5" counts programs.

| | all 175 | without vectors | over 5 | largest |
|---|---:|---:|---:|---|
| moves | 4.0 | 5.9 | 54 | flops_7 +55, flops_4 +50, perlin +39, yacr2 +32, tsp +29, methcall +29 |
| frame across calls | 2.3 | 2.9 | 21 | analyzer +46, McGill queens +38, Dhrystone fldry +36, bh +21, fib2 +20, power +20 |
| other frame accesses | 1.9 | 2.0 | 20 | mason +41, McGill queens +40, Dhrystone fldry +35, salsa20 +26, perlin +26, McCat 08 +25 |
| entry and exit | 0.8 | 1.1 | 9 | fib2 +16, Dhrystone fldry +15, SPASS +8, yacr2 +8, Dhrystone dry +8, mst +6 |
| all four | 9.0 | 11.8 | 82 | Dhrystone fldry +112, perlin +81, McGill queens +78, analyzer +57, flops_7 +55, flops_4 +50 |

`causes.py prog DIR program` shows the functions, `causes.py list DIR program gpucc function` the hot blocks with the class of each instruction, `causes.py detail DIR` why a move is there (copy for a two-address operation 1.4, source still read in the block 1.1,
source dead and then changed 0.8, zero extension of itself 0.8, source dead and read in the block 0.7, parameter at the entry 0.3).

## Built from this table

**Addresses in the operand** (`GPUCC_ABSADDR=0` switches it off; `FE_NONPIE`, `IR_ABSMEM`, `src/gpu_ir_ripmem.cuh`). `mov table(,%rcx,4)` in place of `lea table(%rip),R; mov (R,%rcx,4)`, where gcc does it too: no `-fPIC`, `-fPIE`, `-pie`, `-static-pie`, `-shared`,
not the kernel model, and the system's gcc makes fixed programs by default (asked once, kept in `~/.cache/gpucc/default-pie`) or `-fno-pie` is given. Objects then link where gcc's do and no longer in a `-pie` program without `-fPIE`. Variables of
other files are reached directly as well; weak names and functions of other files still come from the table of addresses (a function of a library must have one address everywhere, and `lea f(%rip)` does not give that; `tests/hip/pic.sh` shows it).
`GPUCC_ABSADDR=0` against on, 174 programs, all with the same output: instructions -1.14%; best sieve -17, 3des -15, aha -14, typeset -12%; worse huffbench +7.8, AMGmk +3.4, hash +2.1%, not looked into. docs/gaps.md had left it out after looking at SQLite and zstd.

**Value numbering over blocks** (`GPUCC_GVN=0` switches it off; `src/gpu_ir_gvn.cuh`, on functions of up to 12000 IR ops, no compile time that could be measured on sqlite3.c: 1.00 to 1.03 s on and off). How it finds what is known at a label is described in the file. Also there:
32-bit operations see through extensions, extensions that change nothing go, and every `lea` of an object and every constant has one number. 174 programs: -1.48% for both together, 56 of them by more than 0.5%, 6 worse by as much (CoMD and nsieve_bits about +1.4% from this one); best url -15, imp -14, bmm -8%.
`GPUCC_GVN=2` and `3` keep values that save less: the same mean, but 28 programs over 0.5% worse instead of 12 (a value of one operation costs a copy or a register), so 1 is the default.

**Measured and left out: the block order for functions that access a global by name.** The op of `GPUCC_RIPMEM` is unknown to `src/gpu_ir_blockorder.cuh`, which leaves every function alone that holds one, by accident. Letting it in (one condition in `obo_stage`):
instructions -0.03% over 174 programs, but cycles of TSVC Packing +76 and +93% (instructions +9.7%), SPASS +8%, ControlFlow +4.5%, queens +4%, against obsequi -7%, lua, zstd and SQLite -1 to -2%. Why Packing loses that much has to be found first (a likely arm behind the
function costs two taken jumps in every round); then it is worth 1 to 2% on the large programs.

With these two (and the block order, which hardly changes counts) the table reads, without vectors: 42.0 -> 36.8 points; repeated 2.9 -> 1.3, in loops 2.1 -> 1.3, addresses 2.8 -> 1.6, moves 5.9 -> 5.6, arithmetic 4.4 -> 3.9, extensions 3.4 -> 3.4.

Cycles were measured on 24 programs only (the largest changes in both directions and the big ones), not on all 174: mean -0.7%, instructions -4.9%. imp -14, 3des, url, obsequi, aha and SPASS about -5, typeset -3, lua -1.7, zstd -0.2, zlib +0.5, SQLite +1.7, bmm +2.9%.
bisort and hash came out between -9 and +27% in repeated runs of the same two programs with the same instructions, so nothing can be said about them. A `lea` is cheap: sieve runs 17% fewer instructions in 1% fewer cycles.

## Left, in order, and how it could be built

1. **Extensions** (4.2 points: `movsxd` 2.2, `movzx` 0.8, `movsx` 0.6, `mov eax,eax` 0.7). Of the `movsxd` between registers (2.85 of gcc's instructions in all): 0.2 have an upper half that nobody reads, 0.9 come right behind an `add` in the same block, 0.3 behind a `lea`, 1.2
   have their source in another block; 1.2 are for an address. So dropping unread halves is small, and the work is to keep an `int` extended: a local whose every definition is a constant, a sign-extending load or `x + c`, and which is
   read extended somewhere, lives extended (signed arithmetic does not wrap, `FE_NO_WIDE_INDEX` off); `movsxd(x + c)` becomes `movsxd(x) + c`. `GPUCC_SXDEF` does a part of it and GPUCC_RANGES knows bounds: start by asking why they refuse AMGmk, uudecode, imp, rc4, url,
   fourinarow (`int` steps in `while` loops). The IR does not say which 32-bit additions are signed; the front end has to mark them.
   `o2g_ext` in `gpu_ir_gvn.cuh` already tells what is known of an upper half, over blocks; a value that must be `>= 0` by a compare is not used yet.
2. **Values in loops, 1.3**: mostly floating-point loads of globals (flops: 12 to 22%): `movsd one(%rip),x0; addsd x1,x0` should be `addsd one(%rip),x1`; that is a commuted fold in the combiner, not motion out of the loop. The loop stage hoists a value of one cheap operation
   only if it is the only writer of its register.
3. **Value numbering, what it leaves (1.3)**: floating-point values (CoMD, himeno, matmul, tsp) have no numbers at all; memory is numbered only within a run (locals) or not (pointers); nothing is moved up where it is computed in both arms or only behind a loop's test. `add $0,%ecx` stays
   when its 32-bit result is needed (unrolled `j + i * 6`).
4. Loads (2.9) have not been looked at.

Ruled out: lowering what a value must save (`GPUCC_GVN=2, 3`, above); reaching functions of other files without the table of addresses.

## Found on the way

- **No block order in functions that access a global by name.** The stage that puts the address into the operand (`GPUCC_RIPMEM`) makes an op that the block order did not know, and it then left the whole function alone. See "Measured and left out" above.
- Measuring: `ab.py` waits for timing slots; with six of them on the machine one run took over an hour. `tools/iab.py` counts instructions only, any number of variants at once, without slots: 174 programs, four variants, 9 minutes.
