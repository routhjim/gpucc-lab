# Code placement: why Lua runs at 1.06 or at 1.4 of gcc's cycles

Question: two gpucc builds of Lua 5.4.7 execute the same number of instructions and differ by 13 to 20% in cycles. Measured 2026-12-31 on a Ryzen 9 8945HX
(Zen 4), one pinned core, other jobs running on the machine. Nothing is built into the compiler yet.

## Answer

Every Lua instruction passes through two short pieces of code: the **fetch** (`lea 4(%r13),%r13` ... `jmp dispatch`) and the **dispatch** (`cmp; ja; lea; movslq; add; jmp *%rcx`, 29 bytes).
**If either of them lies across a 64-byte line, the build is slow.** The last byte of the jump that ends the piece must be in the same line as its first byte.

- Lua's `luaV_execute` has one dispatch for all handlers, because the program is compiled as a `switch` (`ljumptab.h` is for `__GNUC__` only). So 29 bytes decide about the whole interpreter.
- r14 for r15, alignment options, frame offsets and so on matter only because they change the length of code in front, which moves these two pieces within their lines.
- It is not misprediction (equal), not the decoder (all ops come from the op cache) and not the second-level BTB (event 0x8B is 0).

- Placement is not the whole gap. The compiler as it is today (next14, no `GPUCC_VREGS`) happens to have both pieces in one line, an empty queue of 9 million cycles, and still takes 577 million cycles, 1.38 of gcc's:
  it executes 2432 million instructions (gcc 1654, `GPUCC_VREGS=1` 2179). Register ranges on top of it put the dispatch across a line.

### "Every alignment" against "moves with alignment"

The earlier test shifted the whole program by 16 bytes in an object of its own. gpucc's `.text` sections are aligned to 64, so the linker rounded every shift to a multiple of 64:
with shifts 0, 16, 32, 48 `luaV_execute` has the same address. The same holds for the link orders. Neither test ever moved the code within its line, so neither
says anything about it. Where the earlier spread of 1.21 to 1.40 under 16-byte shifts came from was not found.

## Evidence

**Bisection.** All of the difference between a good and a bad build is in `lvm.o` (objects exchanged one by one). `reasm.py` turns `luaV_execute` into assembly that is byte for byte the same and
pads it where told. Padding in front of the dispatch is never executed. `fib(32)`, million cycles, lowest of 3:

| dispatch starts at byte (ends 29 later) | 54 | 58 | 63 | 6 | 16 | 22 | 32 | 38 |
|---|---|---|---|---|---|---|---|---|
| bad build, padded by 0, 4, 9, 16, 26, 32, 42, 48 | 519 | 549 | 525 | 455 | 453 | 452 | 451 | 522 |

| | 22 | 30 | 38 | 46 | 54 | 62 | 6 |
|---|---|---|---|---|---|---|---|
| good build, padded by 0, 8, 16, 24, 32, 40, 48 | 453 | 452 | 540 | 542 | 541 | 538 | 452 |

gcc -O3: 417. Cycles with an empty op queue: about 10 in the good builds, 46 to 94 in the bad ones.

**Made-up interpreter** (`hub.py`: 8 handlers, one shared dispatch). Starts 0 to 15 (the jump's last byte at most at 63): 3.0 cycles per dispatch. From start 16 on (last byte at 64): 13.4. With a copy of
the dispatch in every handler (`hub2.py`): 2.2 and 22.7. These numbers are larger than Lua's because the slow case also mispredicts there (0.3 and 0.8 per dispatch). In Lua it does not; the cost there is about 2.4 cycles per dispatch.

**Predictions.** The rule was applied to the machine code before the cycles were measured.

- First form, dispatch only, 10 new builds: 9 right. The miss (`GPUCC_LOOP_ALIGN=16`), and one of the older builds (`GPUCC_VREGS=3`), had the *fetch* across a line. That gave the rule its second half.
- Full form, 12 further builds (`GPUCC_VREGS` 13, 19, 21, 37, 69, 81, 97, 133, 137, 193, 517, 641): 12 right in cycles: the 3 predicted good ones 458 to 464, the 9 bad ones 519 to 597. Going by the empty queue
  alone two of the bad ones (37, 97) would look nearly good (21 to 25).
- Full form, 7 builds repaired or broken on purpose: all moved as predicted; two repaired ones (475, 483) stayed a little behind the best (452).

**A second Lua program** (tables, sieve, method calls): bad 434 and 445, good 376 to 394, gcc 316.

**SQLite: no effect.** `sqlite3VdbeExec` has the same kind of dispatch, across a line in four of five builds. Repairing it: 2229 -> 2252 (nothing); breaking the good one: 2257 -> 2277 (1%, within the noise).
An opcode there takes about 60 cycles, so the front end has time. SQLite's time with an empty queue (540 of 2230; gcc 330 of 1556) has another cause, not looked into here.

## Why (partly inference)

AMD's optimisation guide, section 2.8.1.2: one BTB entry can hold "a direct branch (excluding CALLs) followed by a branch ending within the 64 byte aligned cacheline containing the target of the first branch", and pairs allow two
fetches to be predicted in one cycle. The boundary found above is exactly this condition. 2.8.1.1: a new fetch block per cycle; 2.8.1.4: indirect targets come at L2 BTB latency (three bubbles).
One `fib` call is 37 taken branches over 48 to 54 lines and 5.5 indirect jumps in about 65 cycles, so the predictor is close to being the limit, and a lost pair plus an extra line per dispatch shows in full.
Event 0x8E (indirect predictions) often goes along (33.5 million in most good builds with `GPUCC_VREGS`, about 40.6 in the bad ones), but not always: good builds without that stage have 42.3. That the pair is the mechanism, and not something else tied to
the same boundary, is not proven; the copied dispatch has the same boundary although an indirect jump leads to it.

Candidates ruled out as the cause in Lua: op cache misses and decoder switches, BTB override, mispredictions, link order. Store forwarding was not measured by itself; padding that is never executed flips the result, which leaves it no room.

## What a stage could do

By hand in the bad build, `fib(32)` / second program, million cycles:

| | cycles | over gcc | code |
|---|---|---|---|
| as compiled | 512 / 434 | 1.23 / 1.37 | |
| dispatch in one line | 452 / 376 | 1.08 / 1.19 | + < 64 bytes |
| dispatch moved into the fetch instead of `jmp dispatch`, the joined piece in one line | 433 / 389 | 1.04 / 1.23 | the same |
| fetch and dispatch copied into every handler, not aligned | 433 / 374 | 1.04 / 1.18 | + 5.5 KB (1.9%) |

Proposal, in this order:

1. At layout, where `GPUCC_LOOP_ALIGN` already pads (`src/gpu_ir.cuh`): for each `IR_JTAB`, take the block that ends in it, and the chain of blocks up to the join where several jumps arrive. If such a piece fits in
   64 bytes and would lie across a line, pad in front of it. Padding goes where control does not fall in, or only from a cold path. At most 63 bytes per piece; 35 jump tables in Lua, 60 in SQLite.
2. Move a block that is reached by one `jmp` only to the place of that `jmp`. This takes one taken branch off every dispatch and costs no bytes.
3. Copying the dispatch is not worth 1.9% on these numbers.

Open: whether 1 is enough for loops without a `switch`; the rule was tested on dispatches only.

## Tools

`scripts/placement/`: `pmc.c` (up to 5 raw counters of one command), `cnt.py` (table of them), `step.c` and `runs.py` (fetch runs and their lines; `-rule` gives the verdict), `reasm.py` and `mkv.sh` (one function padded or
rearranged, linked back into the program), `hub.py`, `hub2.py` (made-up interpreter). The machine code is the thing to look at: the verdict needs no timing.

## Sources

- AMD, Software Optimization Guide for the AMD Zen4 Microarchitecture, 57647 rev. 1.00, sections 2.8 and 2.9, read from the copy at
  https://numberworld.org/blogs/2024_8_7_zen5_avx512_teardown/57647_zen4_sog.pdf
- Event numbers: https://github.com/torvalds/linux/tree/master/tools/perf/pmu-events/arch/x86/amdzen4 (branch.json, other.json, pipeline.json). AMD's PPR itself was not read.
