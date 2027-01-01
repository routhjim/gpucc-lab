# Code placement: why Lua runs at 1.06 or at 1.4 of gcc's cycles

Question: two gpucc builds of Lua 5.4.7 execute the same number of instructions and differ by 13 to 20% in cycles. Measured 2026-12-31 on a Ryzen 9 8945HX
(Zen 4), one pinned core, other jobs running on the machine. The stage that came out of it is `GPUCC_JTAB_LINE` (off by default), see "The stage".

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

**SQLite.** `sqlite3VdbeExec` has the same kind of dispatch, across a line in four of five builds. Moving that one piece alone did nothing measurable (2229 -> 2252 repaired, 2257 -> 2277 broken): an opcode there takes
about 60 cycles, so the front end has time. With *every* such piece of the program in one line (the stage below) SQLite does gain, 1 to 5%.

## Why (partly inference)

AMD's optimisation guide, section 2.8.1.2: one BTB entry can hold "a direct branch (excluding CALLs) followed by a branch ending within the 64 byte aligned cacheline containing the target of the first branch", and pairs allow two
fetches to be predicted in one cycle. The boundary found above is exactly this condition. 2.8.1.1: a new fetch block per cycle; 2.8.1.4: indirect targets come at L2 BTB latency (three bubbles).
One `fib` call is 37 taken branches over 48 to 54 lines and 5.5 indirect jumps in about 65 cycles, so the predictor is close to being the limit, and a lost pair plus an extra line per dispatch shows in full.
Event 0x8E (indirect predictions) often goes along (33.5 million in most good builds with `GPUCC_VREGS`, about 40.6 in the bad ones), but not always: good builds without that stage have 42.3. That the pair is the mechanism, and not something else tied to
the same boundary, is not proven; the copied dispatch has the same boundary although an indirect jump leads to it.

Candidates ruled out as the cause in Lua: op cache misses and decoder switches, BTB override, mispredictions, link order. Store forwarding was not measured by itself; padding that is never executed flips the result, which leaves it no room.

## The stage

`GPUCC_JTAB_LINE=1` (target field `jtab_line`, default 0), in the lowering (`jt_marks`, `jt_place` in `src/gpu_ir.cuh`), where sizes are final: target selection has run, all jumps
have 32-bit displacements, and nothing behind it changes a length.

- A *piece* is straight code from a jump target to the jump that leaves it, without a call. Looked at are the piece that ends in a jump table, the one that alone jumps to it, and so on (at most four) up to the join where
  several jumps arrive. Pieces longer than 64 bytes are left alone.
- NOPs go to a place nothing falls into, in front of a loop head, or behind a call. The first such place in front of the piece that solves it is taken, which is the one outside the most loops. (The first version took the nearest:
  in Lua that was the head of the dispatch loop, and its NOPs ran with every call and return.)
- Loop heads keep their alignment rule (`loop_align`); both are decided together. Functions with jump tables are placed by all 32 lanes, so this costs 2 to 7 ms for sqlite3.c.
- `scripts/placement/check_lines.py` disassembles a finished object and lists the pieces that lie across a line. Lua and SQLite: 49 of 141 before, **0** after, also with `GPUCC_VREGS=1`, `GPUCC_RANGES=2` and both. The gate checks the same on its
  switch tests. Random programs keep a few (see below): straight code that is run into and has no such place near.
- Not covered: functions that go through the text emitter (inline asm; they get no loop alignment either), targets with `func_align` below 64, kernel builds (16-byte functions, no jump tables). With `-fprofile-use`, loop heads of a function with jump tables
  follow `loop_align` instead of the profile.

`GPUCC_JTAB_LINE=2` also moves a dispatch block to the place of the only jump that leads to it, if the joined piece fits in one line. Nothing falls into the block or runs on behind it, so no other path gets longer. Not in functions with regions marked unlikely.

Lowest of 3 or 4 runs, over gcc -O3 (417, 317 and 1567 million cycles). "Second": tables, sieve, method calls; its work varies by 2% between runs of one binary, as string hashes start from addresses. The compiler is next14 (19549fe)
with the register stage of branch vregs merged in for this test.

| `GPUCC_JTAB_LINE` | Lua `fib` 0 / 1 / 2 | Lua second 0 / 1 / 2 | SQLite 0 / 1 / 2 |
|---|---|---|---|
| as by default | 1.38 / 1.37 / 1.38 | 1.38 / 1.38 / 1.39 | 1.59 / 1.51 / 1.52 |
| `GPUCC_RANGES=2` | 1.41 / 1.21 / 1.18 | 1.51 / 1.30 / 1.29 | 1.58 / 1.51 / 1.50 |
| `GPUCC_VREGS=1` | 1.23 / 1.08 / 1.05 | 1.28 / 1.18 / 1.16 | 1.44 / 1.42 / 1.43 |
| both | 1.24 / 1.07 / 1.04 | 1.39 / 1.19 / 1.16 | 1.46 / 1.42 / 1.42 |

- So the fair comparison of the register stages on Lua is 1.37, 1.21, 1.08, 1.07 and not 1.38, 1.41, 1.23, 1.24: without the stage ranges look harmful, and with them on top of the values nothing is lost.
- SQLite's gain by default (5%) goes with fewer mispredictions (1.9 -> 0.7 million). That is more than Lua's bubbles explain; the made-up interpreter mispredicts across a line too.
- Other programs, 0 / 1 / 2, million cycles: zstd 706 / 715 / 705, zlib 1660 / 1665 / 1663. zstd is 1% slower with 1 and not with 2.
- Code size: 0.02% (SQLite) to 0.35% (zstd) more. sqlite3.c compiles 2 to 7 ms slower (GPU 411 to 421 ms without, 414 to 424 with either).
- Pieces across a line in the linked programs, 0 / 1 / 2: zstd 79 / 1 / 4 of about 180, mbedTLS 29 / 0 / 0, zlib 1 / 0 / 0. What is left is run into from above, with no loop head, jump or call near, or several long pieces in one stretch
  want different shifts.


Checks (2026-12-31): the gate with `GPUCC_JTAB_LINE=1` in the environment: everything passes but the two lines "off by default" and "-O0: off" of `ptr32_select.sh`, which fail in next14 without this stage as well; PolyBench 30 of 30 with 2;
six random generators with 200 programs each, with 1 and with 2, and `whole_programs.py` with 2: no wrong output. With the stage off, `.text` of Lua and SQLite is byte for byte that of next14. Not run: SingleSource, torture, `-fprofile-use` beyond the gate.

Copying the dispatch into every handler was tried by hand only: no better than moving it, for 1.9% more code.

**Ordinary loops: no sign of it.** `loop.py`: loops of one piece (28 and 44 bytes) and of two pieces (28 bytes each, a taken conditional jump between them) take the same cycles wherever they lie, 2.00, 3.00 and 4.00 per iteration. Their
work already takes as long as fetching two lines, and no indirect jump is involved. Only made-up loops were tried, no real program; loops that fit in a line are kept in one by `loop_align` anyway.

## Tools

`scripts/placement/`: `pmc.c` (up to 5 raw counters of one command), `cnt.py` (table of them), `step.c` and `runs.py` (fetch runs and their lines; `-rule` gives the verdict), `reasm.py` and `mkv.sh` (one function padded or
rearranged, linked back into the program), `check_lines.py` (the same verdict without running anything), `hub.py`, `hub2.py` (made-up interpreter), `loop.py` (made-up loops). The machine code is the thing to look at: the verdict needs no timing.

## Sources

- AMD, Software Optimization Guide for the AMD Zen4 Microarchitecture, 57647 rev. 1.00, sections 2.8 and 2.9, read from the copy at
  https://numberworld.org/blogs/2024_8_7_zen5_avx512_teardown/57647_zen4_sog.pdf
- Event numbers: https://github.com/torvalds/linux/tree/master/tools/perf/pmu-events/arch/x86/amdzen4 (branch.json, other.json, pipeline.json). AMD's PPR itself was not read.
