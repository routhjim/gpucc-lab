# Values instead of registers: the design of step 6

Step 6 of [gcc-gap-plan.md](gcc-gap-plan.md). Today the code generator picks a physical register or a frame slot for every
value while it parses; the later stages repair that choice, each for the 32 most used slots, one register bank at a time
([ranges.md](ranges.md), Limits). This page describes the replacement: the whole function is turned into *values*, and registers are
assigned to all of them together. On by default; `GPUCC_VREGS=0` turns it off (the output is then byte for byte that of the compiler without it).

**State (2026-12-31):** steps 1 and 2 of section 6 are built and on by default. `GPUCC_VREGS_STAT=1` says how each
function left it. "Results" and "What came out differently" (sections 8 and 9) are measurements; sections 1 to 7 are the plan as it was written before.

## 1. What is worth gaining

Executed instructions, millions, sampled on 2026-12-31 (compiler: commit 4244f91; `scripts/gccstudy/mix.py`):

| | zlib | zstd | SHA-256 | Lua | SQLite |
|---|---:|---:|---:|---:|---:|
| gpucc / gcc -O3, all instructions | 6126 / 5036 | 2912 / 1700 | 3560 / 4118 | 10302 / 7003 | 6629 / 4529 |
| ... moves to and from the stack, and operations on it | 35 / 77 | 924 / 257 | 631 / 1250 | 3211 / 711 | 1737 / 726 |
| ... register to register moves and extensions | 574 / 335 | 223 / 104 | 192 / 679 | 838 / 940 | 659 / 479 |
| gpucc / gcc -O3 in cycles | 1.41 | 1.92 | 1.02 | 1.27 | 1.49 |

Where the stack traffic is: `luaD_precall` 1361 (gcc 102), `luaV_execute` 1771 (620), `ZSTD_decompressSequences` 363 (137),
`ZSTD_encodeSequences` 346 (91), `sqlite3VdbeExec` 350 (85), `sqlite3Insert` 146 (52). Looked at one by one, the values are in
memory because (a) the slot is one of too many, (b) a call in an arm that never runs lies in the live range, (c) the value is a
copy of a copy, each in a slot of its own, (d) the function is too long for the stages that could help.

**Two places by hand.** One `FSE_encodeSymbol` in the main loop of `ZSTD_encodeSequences` (three per iteration):

| | instructions | of them stack |
|---|---:|---:|
| today (`movzbl -0x148(%rbp)` ... `mov %rax,-0xa0(%rbp)`) | 28 | 15 |
| this design: `mov tt,%rcx; mov (%rcx,ml,8),%r11; mov %r11,%rax; shr $32,%rax; add st,%rax; sar $16,%rax; mov %eax,%r14d; lea mask,%rcx; mov (%rcx,%r14,4),%eax; and st,%rax; mov bp,%ecx; shl %cl,%rax; or %rax,bc; lea (%r14,bp),bp; sarx %r14,st,st; movslq %r11d,%rcx; add %rcx,st; mov tab,%rcx; movzwl (%rcx,st,2),st` | 19 | 2 |
| gcc -O3 | 17 | 2 |

About 22 values are live in that loop, so gcc too keeps the six table pointers in memory. The line with `shr $32` needs the two halves
of an 8-byte struct copy as one value; until the lift does that, they stay in memory and the count is 20 with 4 on the stack.

One opcode dispatch of `sqlite3VdbeExec` (`lea 0x18(%rbx),%rbx` to `jmp *%rax`) and the header loop's exit in `OP_Column`:

| | dispatch | of them stack | `OP_Column` piece | of them stack |
|---|---:|---:|---:|---:|
| today | 15 | 4 | 19 | 9 |
| this design | 11 | 0 | 13 | 0 |
| gcc -O3 | 6 | 1 | not matched | |

The other 5 in the dispatch are not allocation: gcc indexes the jump table with an absolute address and duplicates nothing else.

**What that adds up to.** If stack traffic falls to 1.3x gcc's (gcc has the stronger selection and 15 registers) and the excess of moves and
extensions halves, the five programs execute 1.17, 1.35, 0.86, 1.15 and 1.25 times gcc's instructions: 1.14 in the mean instead of 1.31. In
**cycles** the gain is smaller: a reload that hits the store buffer is often free, zlib's gap is a loop gcc
vectorises (`slide_hash`) and a loop it unrolls, and `quickscan` loses on compare chains, not on registers. Counting half of the
instruction gain, the mean goes from 1.39 to **about 1.25**. The plan's 1.15 is supported for instructions, not for cycles.

## 2. Where the values come from

The plan says "the code generator emits virtual registers". I propose to get them by **lifting**: the code generator keeps
emitting what it emits, and a stage recovers the values from that IR. A value is a *web*: definitions and uses connected by the flow
of control. Two unrelated uses of RAX, or of one frame slot, are two webs, as if the code generator had numbered them. Reasons:

- Nothing is lost. What the generator knows beyond the ops (object extents, volatility, access class, loop depth, cold paths) is in the
  operands, markers and facts already.
- 12,000 lines of generator stay as they are, and byte-identical output without the switch is free.
- It works on the output of any stage. So it can start behind all the scalar passes, where it is easiest to test, and move forward
  stage by stage until the slot stages have nothing left to do (section 6). Emitting numbered temporaries directly stays possible; it
  would save compile time (the pair pass), not change the code.

Input is the IR behind the loop stage, 772,000 ops for sqlite3.c, of which about 300,000 are not NOPs; the largest function has 37,000 and 17,000.

### The form

The `IrOp` stays 16 bytes. Next to it stands a record of four words per op: the webs of `r1`, `r2`, the index and the frame slot
it accesses. `r1`/`r2` keep the register number the value has now, until the assignment is written back.

- **Not SSA.** A web may have several definitions. Two-operand instructions tie `r1` as source and destination, so it is one web by
  construction; phi functions would have to be taken out again with copies and another coalescing pass. What SSA would give (sparse value
  numbering, constant propagation) the chunk passes do locally, and GCC's ablation puts the global rest under 3%.
- **Fixed registers.** An operand the op does not name (shift count, division, `rep movs`, call arguments and results, return value, incoming
  parameters) makes its web *pinned*: it stays where it is. The generator surrounds those places with copies, and coalescing removes the copy
  when it can. A call marks the caller-saved registers as taken at the point behind it.
- **Widths.** A web is a 64-bit register; the op says what it reads and writes (32-bit writes clear the upper half, as in the machine). A slot web
  is 1, 2, 4 or 8 bytes wide, always written in full, read at its width or narrower. Byte registers need no class: the encoder adds the
  REX prefix.
- **XMM.** The same form with a second bank of 16, no callee-saved ones. Second in the order of work.
- **Memory.** Slots whose address is taken, that are volatile, accessed with an index or in overlapping ways stay in memory, by the rules
  the frame-slot stage has now (`o2_lea_cover`, `IR_FRAME_KILL`). Aggregates stay there except fields that behave like scalars.
- **Inline asm, `setjmp`, computed stack pointers:** the function keeps the present path.

## 3. The allocator

One wave (or, for long functions, one workgroup of 32 waves, as now) per function, `SY` abstracting the difference. All tables are
arrays sized from counts made beforehand, all loops have bounds, and a function that exceeds one keeps the present path.

1. **Compaction.** The live ops move together (prefix sum over 32 chunks). Everything below costs by live ops. The result is written
   with the moves between ops in place, so "inserting" needs no holes.
2. **Liveness** per basic block, one bit per variable (16 registers and up to 992 slots), iterated to the fixed point.
3. **Webs.** Every definition and every live-in variable of a block is a node; an edge of the control flow joins the node a variable has at the end of
   the block with the one at the start of the next. Lock-free union-find, hooking the larger number under the smaller: the representative is the
   smallest node, whatever the order in which lanes arrive. That is what makes the result deterministic.
4. **Occupation.** One word per program point: which registers are taken. A web is a list of stretches. Whether a register is free for a web is the
   OR of the words over its stretches, 32 stretches at a time, for all registers at once.
5. **Assignment.** It starts from the registers the code has: that is a valid assignment, and every step leaves a valid one. Webs that are in memory
   ask for a register in the order of weight (accesses times frequency, ties by number). A web takes, in this order:
   a free register, preferring one that makes a copy disappear; a register whose present owners can all move to another one (owners of one register
   never overlap each other, so they can all go to the same one); a register free but for calls, if saving it around them costs less than it gains; a register
   whose owners weigh less than it does, which go to memory. Each step is a scan by all lanes and one decision; no step
   undoes an earlier one, so the number of steps is the number of webs that ask.
6. **Coalescing.** For each copy, heaviest first: give one side the register of the other if it is free there.
7. **Writing back**: new op list, moves, home slots, save area.

Colouring by simplification (Chaitin, Briggs) needs the interference graph and a stack order; linear scan needs one sorted sweep and is poor at exactly the
holes that matter here. Asking the occupation by priority is the approach of LLVM's greedy allocator as its documentation describes it, and it is the one whose
inner loop is a wide OR.

- **Calls and loops.** Saving around a call is a store in front (left out if memory already has the value) and a load behind. Splitting at a loop border is the
  same with the loop's entry and exits as places. Both use the home slot of the web.
- **Rematerialisation.** A web whose only definition is a constant, `lea sym(%rip)` or `lea d(%rbp)` has no home; its reload is the definition again.
- **Callee-saved registers** cost a store and a load at the frequency of the entry, and are claimed only if the web is worth more. Saving them only in the region that
  needs them (gcc does this in `luaD_precall` and `vdbeSorterCompareInt`) comes later: it is the same split, with the register's incoming value as the web.
- **RBP** becomes a register once frames are addressed from RSP; 14 registers until then.
- **Frequencies**: loop depth, cold marks, arms with calls (`o2r_freq`), and the counters of `-fprofile-use` where there are any.
- **`sqlite3VdbeExec`**: 17,000 live ops, about 4,000 blocks, a few hundred slot variables: 16 words of liveness per block, a word per point, 4 per op: about 1 MB.
  Steps are in proportion to the webs in memory, in the low thousands, each a scan of the web's stretches. Estimated 20 to 40 ms as a workgroup; that kernel
  runs beside nothing else, so it is the risk for the compile time. The cap on asking webs is the brake.

## 4. What happens to the present stages

| stage | fate |
|---|---|
| pairs, value pass, branch threading, if-conversion, loop inversion and hoisting, remembered memory | stay in front, unchanged |
| frame-slot stage, address slots, ranges, xslot, `GPUCC_OLD_PROM` | run in front at first; go one by one as the lift moves forward. Ranges is off already |
| combiner, late folding | behind the allocation, unchanged: they work on registers, and the copies and reloads the allocation leaves are their input. On webs they would be simpler (single use is a count) but that is not needed to win |
| jump clean-up, callee-saved trim, frame removal, early exit | behind, unchanged |
| vectoriser (`IR_VEX`) | functions with it fall back until XMM webs exist |
| small pointers (`IR_P32_*`), profile counters | ordinary ops with known operands |
| kernel mode | same stage, no red zone; off there until the boot test has run with it |

## 5. Proving an assignment

- **In the stage, always.** Before the result replaces the old code, a check that shares nothing with the assignment but the webs: at the start of every block each live-in web is
  in its place; walk the block, ops, moves and clobbers included; every read must find the web it names in the register or slot it reads, and at the end
  every web the next block expects must be in its place there. Linear, block-parallel. A function that fails keeps the present path and is counted;
  the gate demands a count of zero.
- **The webs themselves.** `GPUCC_VREGS_CHECK=1` runs a plain single-threaded implementation on the host over the same input (dumped by the kernel) and compares liveness and
  webs. The fuzzers run with it.
- **The programs.** All generators of `tests/hip/fuzz_*.py` with the switch on, against gcc.

## 6. Steps

Each is merged switched off, and measured on its own.

1. **End to end**: integer registers and slots, free register or owners that move, coalescing, check, fallback per function. Runs behind the loop stage.
2. Saving around calls; new callee-saved registers; displacing lighter webs; rematerialisation.
3. XMM bank. Fields of structs (two halves of a copy).
4. Widen by share of executed instructions in the five programs; then on by default if it wins.
5. Move the lift in front of the slot stages, and remove them: this pays back the compile time.
6. RBP as a register, saves per region.

## 7. Risks

- **Compile time.** sqlite3.c takes about 0.65 s; the limit is 0.8 s. Steps 1 to 4 only add work, estimated 40 to 80 ms; step 5 takes the slot stages away.
- **Cycles move less than instructions.** Section 1. To be seen after step 2; if Lua, zstd and SQLite together gain under 5% then, the rest is not worth building.
- **Wrong liveness is silent.** An op that reads something `o2_du` does not say breaks the check's premise too. `o2_du` has carried the present stages for weeks, which is the best evidence there is.
- **The compiler for the device.** New code goes into a kernel and a build part of its own (`GPUCC_PART_VREG`), stages as separate functions, so that the code of the existing kernels does not change.

## 8. Results

Cycles over gcc -O3, minimum of 3, off -> on, both without the ranges stage (base: next13, 6b3f941). "Rest" is the cycles without those in which the
core's op queue was empty (Zen 4, event 0xA9), see section 9.

| | cycles | rest | instructions |
|---|---|---|---|
| Lua (see section 12: luck included) | 1.37 -> 1.25 | 1.34 -> 1.15 | 1.47 -> 1.32 |
| zstd | 1.93 -> 1.55 | 1.89 -> 1.51 | 1.71 -> 1.51 |
| SQLite | 1.50 -> 1.40 | 1.11 -> 1.03 | 1.45 -> 1.36 |
| SHA-256 | 1.03 -> 0.99 | | 0.87 -> 0.84 |
| zlib | 1.29 -> 1.29 | 1.21 -> 1.28 | 1.22 -> 1.22 |

Again after the merge of hip-port ffaa796, off -> on, minimum of 3, over gcc -O3 (these programs are linked from separate objects, so without small pointers):

| | cycles | instructions |
|---|---|---|
| Lua | 1.38 -> 1.24 | 1.47 -> 1.32 |
| zstd | 1.91 -> 1.54 | 1.71 -> 1.51 |
| SQLite | 1.53 -> 1.39 | 1.45 -> 1.36 |
| mbedtls (SHA-256) | 1.03 -> 1.00 | 0.87 -> 0.84 |
| zlib | 1.29 -> 1.29 | 1.22 -> 1.21 |

Both Lua builds have a piece of the dispatch across a 64-byte line (section 12), so both contain that loss. Compile time of sqlite3.c just before this merge, in the timing slot: 0.45 -> 0.55 s.

After the merge of next16 (c21f565: jump tables within a line, ranges on by default), cycles / instructions over gcc -O3, minimum of 3. Both pieces of Lua's dispatch lie within a line in all three builds:

| | ranges only | this stage only | both (default) |
|---|---|---|---|
| Lua | 1.17 / 1.38 | 1.04 / 1.31 | 1.02 to 1.03 / 1.29 |
| zstd | 1.77 / 1.63 | 1.54 / 1.50 | 1.55 / 1.50 |
| SQLite | 1.48 / 1.43 | 1.41 to 1.42 / 1.35 | 1.38 to 1.39 / 1.35 |
| mbedtls (SHA-256) | 1.02 / 0.86 | 0.99 / 0.84 | 0.99 / 0.84 |
| zlib | 1.29 / 1.22 | 1.30 / 1.21 | 1.29 / 1.21 |
| compile time of sqlite3.c, s (two sessions, medians) | 0.68, 0.71 | 0.74, 0.78 | 0.79, 0.81 |

Ranges stay on beside the stage for the 1 to 3% on Lua and SQLite; they cost 30 to 45 ms there.

Executed accesses to the stack, millions (loads, stores, operations on it, and saves of callee-saved registers), and register moves with extensions:

| | accesses off -> on | gcc | moves off -> on | gcc |
|---|---|---|---|---|
| Lua | 3130 -> 840 | 711 | 860 -> 1140 | 940 |
| zstd | 970 -> 640 | 261 | 220 -> 240 | 104 |
| SQLite | 1620 -> 1050 | 734 | 690 -> 760 | 479 |

Compile time of sqlite3.c: about 145 ms more (GPU 407 -> 551 ms), 104 of them `sqlite3VdbeExec` alone, which runs by itself while the rest of the GPU waits.
Scratch memory: 64 words per IR op of a long function, 26 of a short one, about 200 MB for sqlite3.c.

## 9. What came out differently from the plan

- **From nothing, not from the present assignment** (section 3, step 5). Both were built. In instructions they are equal within 1%; the version that starts from nothing was
  faster on Lua. The present assignment is still the last resort: a value that must have a register and finds none gets a second attempt in front of the others, then a third one
  starts from the registers the code has.
- **Order.** Webs inside one block first, all blocks at once (nine of ten webs); then values that have no frame slot; then slots, by accesses per occupied point.
  Serving the values without a slot by weight alone was worse (zstd, Lua).
- **Scopes matter more than registers.** Most of what stayed in memory at first did so because an address taken in one `case` of a `switch` met all others in the dispatch. What
  ended that: addresses are followed through registers, and a jump across a scope's marker ends the scope's variables.
- **Addresses must not be hoisted in front.** The loop stage used to move `lea d(%rbp)` out of loops; the address then outlives the scopes inside, and the stage took a local
  for unreachable. With the stage on, the loop stage leaves these alone.
- **Saving callee-saved registers only where needed** (`VR_LAZY`) is on since 2027-01-01, together with a correction: the stage assigns everything anew, but counted the registers that the older frame-slot stage had given
  away as saved already, so any cold value could have one for nothing. Now each has to earn its store and load (`vr_paid`; `GPUCC_VREGS=0x20001` is the old way, `0x401` saves at the entry). Lowest of three rounds at each of
  four function placements, million cycles: Lua 427 to 430 -> 420 to 423, instructions -1.3%; SQLite 2256, 2250, 2271, 2308 -> 2185, 2239, 2281, 2289, which is 1% on average and less than placement alone moves it. zstd, zlib, bh,
  bisort, x264 and power stay within 1%. Compile time of sqlite3.c: the same.
  What is left was estimated and not built: letting the copies of parameters sink below the entry. Counted from samples, 256 M of SQLite's 470 M saves are on paths that do not need them, but that number is mostly noise
  from functions that are rarely entered: saving lazily should have removed 70 M of them by the same count, and the exact number of instructions fell by 1 M.
- **The slot stage in front has to stay for now**, see section 11.
- **The cycles of Lua say little by themselves**, see section 12.

Not done: XMM registers, halves of a struct copy, RBP, rematerialisation, kernel mode, use of `-fprofile-use` counters (the stage counts loops and arms
only), steps 4 to 6.

## 10. Testing

- `tests/hip/vreg_host.sh`, `vreg_host.cu`: the stage on the host with one thread, over dumps of the GPU's input (`GPUCC_DUMP_DIR`, `GPUCC_DUMP_STAGES=4head,4vreg`); the result must be the same op
  by op. Built with `EXTRA=-DVR_WHY` it also says why each access is still in the frame.
- The check inside the stage runs always. What it cannot see is a wrong idea of which memory a pointer reaches, or of an op's operands.
- Therefore `vreg_host` also executes the old and the new code side by side, on made-up registers and memory, along random ways through the function
  (`VR_WAYS`, 100 by default): stores through pointers, operands of calls and jumps, return values, and every local whose address has gone out must be equal. Of wrong registers
  put into the new code on purpose (`VR_MUTATE=<k>` per function) it notices 83 to 92%; a fault that `fuzz_frame.py` had found once, put back into the host's
  copy of the stage, parts the two in 51 functions of 12 random programs. It assumes what the stage assumes about the ends of scopes. A way ends where the old code leaves the local
  it has an address of: made-up indices do that, real programs do not. With 200 ways it executes 68% (zlib), 71% (SQLite), 85% (mbedTLS), 87% (Lua) and 92% (zstd) of the ops, without a difference.
- The gate with the stage on found one more: `IR_P32_ENC` got the same register for the pointer and its stored form. That is correct code, but its stub then has no register left to test
  for the window in line and calls the run-time library every time, which a program without the library does not survive. The source now lives past the op, so the two differ.
- `fuzz_frame.py` has shapes for the faults found so far: addresses taken anew in every iteration, small structs moved as a whole, interpreters with a scope per case.
- `GPUCC_VREGS_LO` / `GPUCC_VREGS_HI` limit the stage to a range of functions. `GPUCC_VREGS=0x101` runs the two halves of the optimizer without it.

## 11. In the place of the old slot stage (`GPUCC_VREG_EARLY`, off)

`GPUCC_VREG_EARLY=1`: the optimizer stops where the frame-slot stage would run, this stage gives the slots their registers, and the optimizer goes on behind it (`k_vreg_rest`)
with remembered memory, loop memory and the loop stage, which find registers as they always did. Frame-slot and ranges stages do not run. `=2` runs this stage a second time behind
the loop stage; that was not better.

Simply leaving the old stage out cost 7% (zlib) to 30% (SHA-256) of instructions. What this stage had to learn:

- **Memory in some blocks only** (`vr_split`). One read by a variable index kept an array element in memory wherever its web went. Now an edge between a block that needs memory and one that does not
  joins nothing, and the value is loaded or stored there: at the entry of a block if all edges into it are alike, else at the end of the block before.
- **Accesses touch the object of their pointer** (`VR_TOBJ`), if the address was made by one `lea` of the block. Before, every address in reach counted.
- **Addresses in slots** (`VT`). An address stored into another private slot, usually the parameter of an inlined function, is no way out; loading it gives the address back.
- **One register for a parameter and its slot** (`vr_share`), as long as the two are equal wherever both live.
- **Stores move behind the last read of their register** (`vr_sink`), so that the old and the new value of a stepped pointer do not overlap.
- (`VR_NEAR` and `VR_LATE` are on without this mode too since 2027-01-01, see [gaps.md](gaps.md).)
- **Two spare callee-saved registers in functions with loops**, for the loop stages; what they leave is trimmed.
- **Words loaded through a pointer stay longer**: the register that is written again last. For all values this made SHA-256 and zstd worse.
- **Functions with vector code** were refused. That did not show as long as the old stage had been there before; it helps the default as well.

Cycles over gcc -O3, medians of 5 on a busy machine, and instructions, on batch2 at 52c2a83; "default" is this stage behind the old ones:

| | cycles, default -> early | instructions, default -> early |
|---|---|---|
| zlib | 0.924 -> 0.942 | 0.950 -> 0.960 |
| zstd | 1.566 -> 1.608 | 1.484 -> 1.503 |
| SHA-256 | 0.988 -> 0.979 | 0.841 -> 0.855 |
| Lua (`fib(32)` for cycles) | 1.043 -> 1.031 | 1.292 -> 1.232 |
| SQLite | 1.390 -> 1.372 | 1.349 -> 1.343 |

Compile time of sqlite3.c, medians on the second machine with the GPU lock held: 0.84 -> 0.72 s. What is left there is two long functions of 21000 and 37000 ops, each about 75 ms in this stage.
Tried without gain: both steps for the long functions back to back on a stream of their own; making that stream (14 ms) in a thread during the parse.

The gate runs the host's copy of the stage against the GPU's in this mode too. That found that the addresses in slots depended on which lane came first; random programs had not noticed.

Open: zstd (+3% cycles) and zlib (+2%), and the time of the two long functions.

## 12. Code placement in Lua (not allocation)

Two builds of Lua with the same 2,192.87 million instructions for `fib(32)` (`GPUCC_VREGS=1` and `0x81`) take 550 and 486 million cycles. The cause was found on branch `lualuck` (`docs/placement.md` there):
`luaV_execute` has one shared dispatch, and Lua is 12 to 20% slower when the fetch piece or the 29-byte dispatch that ends in `jmp *%rcx` crosses a 64-byte line. This stage matters there only by the length of the code in front of them
(r14 for r15, for instance).

What this page said before was wrong in one point: the 8 shifts by 16 bytes and the 8 link orders did not show that the difference is independent of placement. `.text` is aligned to 64 and the linker rounds the shifts up,
so these tests never moved the code within its line. The means "over 8 placements" are therefore means over one placement within the line, and the gains in cycles given for Lua contain this luck, in an unknown direction.

So for Lua compare instructions, or compare cycles only between builds in which both pieces lie within one line each (`scripts/placement/runs.py -rule` on that branch tells). Subtracting the cycles with an empty op queue
(event 0xA9) is not enough: some bad builds look nearly good by it. SQLite's `sqlite3VdbeExec` does not react to this.

## 13. Frequencies from the graph of the blocks, and what they changed (2027-01-01 night)

**Off by default since 2027-01-01 23:55**: over the five programs instructions level and cycles 1.3% worse (four link positions), Pathfinder +9.2% and dijkstra +9.1% instructions. `GPUCC_VREGS=<1 + bits>` switches one on: `0x40001` the frequencies, `0x80001` steps, `0x100001` several regions, `0x200001` addresses, `0x3C0001` all four.
With measured counts (`-fprofile-use`) the frequencies are on by themselves ([profile.md](profile.md)).

- **Frequencies** (`VR_BFREQ`, `vr_bfreq`; the old rule `vr_freq` serves when there is no room). `obo_graph` and `obo_odds` are those of the stage for the order of the blocks; `obo_freq` works in integers. The odds are halved (`z / 2`): with
  the full ones SQLite is the same and Lua and zstd are worse, since a wrong guess costs more here than in the layout. What goes into a loop comes out of it, its rounds follow from its ways out (2 to 8; always 8 made Lua worse). No op weighs more than 2^31 / ops. A dispatch behind every handler
  (`goto *tab[i]`) makes one loop of all handlers, not dozens nested in each other (Lua +2.7% -> +0.7% instructions).
- **Steps** (`VR_STEP`): `lea r,[p+4]` would like r to be p, a quarter of a copy. Without it pointers changed their register in every step, and the late folding found nothing (`inflate_fast` +17%).
- **Several regions for a saved register** (`VR_ISLES`): each of RBX, R12 .. R15 is saved around the smallest region, around the one that is entered once, or at the entry, whichever is least by frequency.
- **Addresses of locals** (`VR_ADDR`, `vr_addrs`): a web that is always the same `lea d(%rbp)`, also through the slot of a parameter, goes; accesses name the frame, copies become the `lea`. Then variables, liveness and webs are made anew (an access of another width may have come).
- **Blocks of functions that are taken in end their locals**: `IR_FRAME_KILL` with r1 = 3 names a range of bytes and is for this stage only, since temporaries of the calling expression may be alive. One address that got out in such a block had kept every variable that shared its bytes in memory.
- In `gpu_ir_shrink.cuh`: what leads nowhere but to the frame is not part of the short way, so the frame is made once in front of it (`sqlite3DbMallocRawNN` had 8 such places, the limit is 6).

Instructions, against the dev commit it was merged with: 174 programs -0.22% on average, same output; single runs, so the cycles of that run say nothing. SQLite -2.9% (counted exactly 5075 -> 4914 M, gcc 4039), SHA-256 -0.3%, zstd +0.6%, Lua +0.7%, **zlib +1.9%**.
Compile time of sqlite3.c: +0 to 2%.

**Cycles do not follow** (measured after it was shipped; lowest of 3 at each of four link positions, mean, dev before -> after, of gcc -O3): SQLite 1.239 -> 1.236, zlib 0.923 -> 0.940, Lua 1.124 -> 1.155, zstd 1.196 -> 1.224, SHA-256 0.979 -> 0.981. With the four parts
switched off in the same build: 1.230, 0.923, 1.133, 1.242, 0.984. So over the five it is a loss of about 1.3%, in zstd no more than placement moves. `VR_BASE_MODE 0x48000200` (with its `static_assert`) is the old behaviour.

**It also lost**: Pathfinder +9.2%, bisort +4.6%, tsp +3.5%, XSBench +3.4%, zlib +3.1%, Fhourstones +3.0%. Switched off for a few hours; on again with the repairs below.

### Each part alone, and what was wrong with the frequencies (2027-01-02)

174 programs, instructions against all four off (`tools/iab.py`, exact counts, one run):

| part | mean | programs 0.5% better / worse | largest |
|---|---:|---|---|
| frequencies `0x40001` | -0.19% | 34 / 22 | lavaMD -7.6, fib2 -5.0, SPASS -4.6; Pathfinder +9.2, bisort +4.6 |
| steps `0x80001` | -0.00% | 1 / 0 | lists -1.0 |
| several regions `0x100001` | +0.03% | 0 / 1 | fannkuch +5.0 with the old frequencies only |
| addresses `0x200001` | -0.01% | 1 / 0 | SQLite -1.1 |
| all four | -0.21% | 36 / 22 | |

So only the frequencies had losers, by wrong guesses:

- **A function that calls itself** (`IR_CALL_SELF`, `vr_self`): each start of it makes less than one such call on average, or it would never end. A loop around such a call is taken once per start, and the arms that lead to one become
  less likely until the sum is at most one. In Pathfinder `findNextLabel` the samples show just that: 0.92 recursive calls per start, where the guess had been two rounds and more of everything in the loop.
- **Ways out**: an arm that only returns is the rare one (half a unit of log odds).
- **The mean of both rules** (`vr_guess`): the graph and the old rule are far off in different programs. On the first 70 programs, all with the two repairs above: graph alone -0.36%, 18 better / 15 worse, bisort +4.9; geometric mean -0.25%, 18 / 7;
  arithmetic mean **-0.45%, 18 / 4**. At least 3 rounds per loop instead of 2: siod +3.9%.
- **Stores in front of calls that change nothing** (`VR_KNOWN`, `GPUCC_VREGS=0x201` switches it off; `vr_known`). A value saved around several calls was stored in front of each. Its place has it behind the first, until an op writes the value;
  a forward analysis over the blocks finds where the store can go, and the same count decides whether stores behind the definitions (`VR_SAVEDEF`) would be fewer. Test: `tests/hip/regsaves.c`.

Tried and left out: a callee-saved register priced by the most frequent place where the value lives (SQLite +0.6%, Lua +0.7%); always 8 or 4 rounds per loop; a bonus for a block that falls into the next one in the order of the blocks (level).

### Left for registers, over the whole set, in order

(Points: extra instructions against gcc, mean over 111 programs, docs/causes.md; counted before this section's work.)

(1, 3 and part of 2 done, see above and section 14.)

1. **Moves, 5.9** (54 programs; flops, perlin, yacr2, tsp): copies whose two sides could share a register. Not touched here.
2. **Frame across calls, 2.9** (21 programs; analyzer, McGill queens, Dhrystone, bh). In SQLite still 158 M of the 875 M gap (367 against 209).
3. **The programs above that became slower**; start with Pathfinder and dijkstra, small and far off. Then the steps of the block order (zlib).
4. **Other frame accesses, 2.0** (mason, McGill queens, salsa20).
5. **Entry and exit, 1.1** (fib2, Dhrystone, SPASS). In SQLite 81 M, mostly calls that gcc takes in.
6. `-fprofile-use` counters are not used here. They would also show what perfect frequencies are worth, which nobody has measured.

## 14. Copies that one register can serve (`GPUCC_XCOPY=0` switches it off, `1` XMM registers only; `src/gpu_ir_xcopy.cuh`)

Half of the 5.9 points of moves are XMM copies (3.0; general registers 2.9), in few programs but there 20 to 55% of the instructions (flops, n-body, tsp, perlin). By reason (`causes.py detail`, points above gcc): copy for a two-address operation whose source lives on
2.1, source read again in the block 1.25, source dead and then changed 0.9, zero extension of itself 0.74, source dead and read in the block 0.7. Behind every stage that makes or folds ops, in each run of code (labels end it, conditional jumps do not):

- `movaps D,S; op D,T` with a commutative op and T dead behind it: `op T,S`, and T for D from there on, or T's value is made in D from its beginning.
- `movsd D,[m]; op D,T`, the same: `op T,[m]`, if nothing in between writes memory.
- S dead behind the copy: one register for both, whichever is free as long as the two live.
- Neither written while D lives: the readers of D read S.

An op gets a new name only if `o2_du` says that it reads and writes exactly the renamed register; small pointers' two forms (`IR_P32_ENC`) are left alone. Faults found while building it, both by the 174 programs and not by the test: the last op of a run is a jump, so what
lives behind it is what lives at its target; a shift count of the same number as the register was renamed with it. Test: `tests/hip/xcopy.c`.

**Results**, 174 programs against the same build with sections 13 and 14 switched off (exact instruction counts, one run, outputs all the same):

| | mean | 0.5% better / worse | best | worst |
|---|---:|---|---|---|
| section 13 alone | -0.38% | 33 / 13 | fib2 -9.0, lavaMD -8.5, SPASS -5.4 | tsp +3.7 (gone with the copies), recursive +2.8 |
| with XMM copies | -3.34% | 97 / 6 | flops_7 -36, flops_4 -34, bisect -28, n-body -21 | recursive +2.4, whetstone +1.1 |
| with general registers | **-3.50%** | 103 / 5 | the same, drop3 -8.6 | recursive +2.4, whetstone +1.1 |

Cycles follow much less, since the core renames copies away: n-body 1.218 -> 1.191 G (lowest of three, measured alone) at 21% fewer instructions; over all about -0.8% in the noise of a busy machine. Compile time of sqlite3.c 1.14 to 1.18 s on and off.
160 random programs the same as gcc's; host and GPU agree on lvm.c, sqlite3.c and regsaves.c.

**Left for moves**: zero extensions of itself (`mov eax,eax`, 0.74; extensions, docs/causes.md); copies over the end of a loop; `mov R,A; shr R,k; and R,1; jne` and `mov; and 31; mov 1; shl; and` are bit tests (`test A,1<<k`, `bt`), nsieve-bits and 8b10b are full of them.

## Design, not built: floating-point values in this stage

**Checked again on 6067d1a, with `GPUCC_XCALL` and `GPUCC_FPCONST`: not worth building.** By hand, million cycles of two runs, lowest first (`handasm.py`; its new steps `frame` and `own`):

| | power | bh |
|---|---:|---:|
| as compiled | 2065 - 2135 | 1105 - 1141 |
| `frame`: every floating-point frame value kept inside its block | 1943 - 1945 (-6%) | 1100 - 1102 |
| `own`: the same, without slots whose address is taken | 2056 - 2061 (-0.4%) | 1098 - 1103 |
| `own`, and four loop-wide values of `optimize_node` in registers over all its calls (against the ABI, a bound only) | 2060 - 2063 | |
| `copy,fold` alone | 2044 - 2046 (-1%) | 1119 - 1121 |

What is left in power is in three arrays of two doubles in `optimize_node` (-0x30, -0x40, -0x50), whose addresses go to `make_orthogonal` inside the loop. They are really escaped: this stage counts them as read and written from there to
the end of their scope, so ignoring `IR_FL_NOREG` would not free them, and the open question below does not matter for power. The values the stage could own are mostly written once and read in a loop with calls, which lose every XMM register;
even without that loss they are worth nothing measurable. **The 6% belong to the remembered-memory stage:** a stored or loaded `double` stays known until the next call or store that may reach it, and a load of it becomes `movaps`. It
left these out then; it takes them now (`GPUCC_XMEM`, docs/facts.md): power -5%. Across blocks nothing was measured beyond the bound above; lavaMD was not repeated.

The design as it was, should a program turn up that needs it:

**Worth, by hand** (finished machine code rewritten by `scripts/gccstudy/handasm.py`, steps keep, copy, fold): power -12% cycles, bh -6%, lavaMD -2%; particlefilter, leukocyte and kmeans 0 to 3%. Those numbers are from before
`GPUCC_XCALL` and `GPUCC_FPCONST`, which have taken part of it. SQLite, zstd, Lua, zlib: nothing to expect.

**A second run of the whole stage with another view, not a second bank in every table.** The stage colours webs of abstract variables; what a variable is, is decided in few places. With a flag `s.fp`, variables 0..15 are XMM0..15 (give out
0..13 only: 14 and 15 share a bit in the register sets) and slots are the places of `movsd` / `movss`. `vr_do` calls `vr_run` once more behind the run for general registers, on all `len` ops. What changes with the flag:

- `vr_decode`: fields from the `O2D_UX1` ... bits of `O2_DSC`; calls, returns, x87 and vector ops (`vec_du`) as registers they use or write without naming them, which pins them. `vr_prov` follows addresses and must go on decoding
  general registers.
- `vr_slot_of`, `vr_acc`, `vr_slots`: `movsd` is 8 bytes wide, `movss` 4. The accesses of general registers are the odd ones here, as floating-point accesses are in the other view.
- `VR_GP` and `O2_CALLER_SAVED | s.saved` (about ten places): all registers are caller-saved; `vr_choose` has no entry cost and its own order.
- `vr_is_copy`: `IR_MOVAPS_XX`. `vr_home`: `movsd` / `movss`. `vr_write`: an access that got a register becomes `IR_MOVAPS_XX`; do not touch `used_callee_mask`, do let the frame grow by `nhome`.
- Off in this view: `VR_LAZY`, `VR_SPLIT`, `VR_SHARE`, `VR_SINK`, `VR_LATE`, `VR_FAINT`, `VR_NEAR`.

**`IR_FL_NOREG`** marks every floating-point slot whose address was ever taken. Since 2027-01-01 `GPUCC_XADDR=1` (off; `o2x_unmark`; test `xaddr.c`) takes the mark away behind the XMM slot stage, which then runs once more for these slots, in functions without the marker of a volatile
local (`IR_FRAME_KILL` with r1 = 2) and from accesses known to name nothing volatile (`irf_nonvol`): `f(&a, &b)` in line leaves `a` and `b` in registers (pi 1871 -> 1671 M instructions, but whetstone +10.6%, see [hunt.md](hunt.md)). A free mode bit for the switch: 0x20000.

**Tests.** `tests/hip/vreg_host.cu` has to run the second view as well (its `Exec` already carries 16 XMM registers, roughly modelled); then `fuzz_xcall.py`, `fuzz_fp.py`, `fuzz_frame.py`, `xslot.c`, `lazysave.c`. Look at bh while at it:
with `GPUCC_FPCONST` alone it was 3% slower, taken for placement and not proven. Once this stands, `o2_xslot_stage` can go.
