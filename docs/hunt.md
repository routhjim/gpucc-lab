# The hunt: where gcc -O3 still wins, and the scout that runs by itself

State of 2027-01-01. Programs: 166 of LLVM's MultiSource, 70 of SingleSource (`scripts/llmrw/hunt/suite.py`).

## The scout

`scripts/llmrw/hunt/run.sh start | status | stop` runs three units and needs nobody: `prepare.py` measures every program against gcc -O3 (`sweep.py`), takes the functions that cost
at least 5% of the program more, and writes prompts, one question each (a step gcc does not do; what each pass waits for; one branch), with both hot loops; `sender.py` sends them one at
a time; `check.py` applies, compares and times the answers. Accepted ones are one line each in `NEMO-ACCEPTED.md`, everything is in `.t/q/*.jsonl`. An accepted rewrite is a hint, not a trick: look at it with
`gcc -O3` on the same source, and ask what the compiler could do by itself and prove safe.

## Loops the vectoriser refuses

The reason given for each loop in about 160 programs; outer loops count as "statement". Vectorised: 1069 (712 before stepped pointers, members, `char`, the counter as a value).

| reason | loops | programs |
|---|---:|---:|
| statement | 3653 | 150 |
| array shape or element type | 1450 | 78 |
| assignment to a variable that is not a local temporary of 4 or 8 bytes | 580 | 67 |
| call | 571 | 85 |
| indirect subscript | 445 | 42 |
| name is not an arithmetic scalar | 325 | 26 |
| unary operator | 238 | 42 |
| temporary in a subscript (since then: done for linear ones) | 193 | 29 |
| unknown or volatile name | 144 | 7 |
| declaration in the body | 133 | 24 |
| a variable assigned in the loop is read before the assignment (its val | 131 | 37 |
| cast | 114 | 28 |
| bound is not an invariant integer expression | 111 | 14 |
| accumulator read elsewhere in the loop | 98 | 18 |
| remainder | 84 | 44 |
| floating-point reduction (needs -fvectorize-fp-reassoc) | 74 | 25 |
| member read only under a condition | 72 | 13 |
| parenthesis | 67 | 14 |
| member access or increment | 64 | 13 |
| stores elements that are not consecutive | 62 | 20 |
| expression | 58 | 13 |
| constant trip count of at most 3 | 54 | 16 |
| assignment target | 38 | 15 |
| the counter runs downwards (since then: done) | 37 | 15 |
| conditional store | 33 | 14 |
| subscript is not linear in the counter | 29 | 7 |
| element stored only under a condition | 26 | 12 |
| a short loop over an array whose elements are used one by one | 22 | 4 |
| an iteration reads or writes an element another iteration stores (cons | 18 | 14 |
| 64-bit multiply | 17 | 5 |
| accumulator is not an arithmetic variable | 17 | 3 |

### Which of them cost time (2027-01-01)

A count says little. The list was ranked by time instead: every program built with gcc -O3 without its vectoriser, profiled by source line, the samples laid over the loops gpucc refuses,
and marked where gcc vectorises the same loop. Of 236 programs fewer than ten have a refused innermost loop that gcc vectorises and that takes more than 5% of the time. Cycles in millions:

| loop | reason | before | now | gcc -O3 |
|---|---|---:|---:|---:|
| IRSmk `rmatmult3` (all of its time) | temporary in a subscript | 25627 | 9507 | 18111 |
| miniGMG `smooth`, `residual`, grid operations (65%) | temporary in a subscript | 1562 | 1058 | 852 |
| Shootout ary3 (95%) | the counter runs downwards | 3868 | 526 | 413 |

Both are done: [vectorize.md](vectorize.md), "Index temporaries" and "Counting down". "temporary in a subscript" is first in 193 loops of 29 programs, but besides these only one of jpeg's colour
conversions (11%, table lookups) and two FFT loops (5%, steps of 2 and a table in the subscript) were hot, and they stay as they are.

Looked at and left:

- **FreeBench neural** (`runcont`, 87% of the samples; `thesum += Tmatrix[row][neuron] * source[neuron]` with a `float **`): open, and worth far more than thought. Taking the row pointer out
  gives 5.5%, because the additions wait for each other. By hand (2027-01-01, `ref.in`): eight rows at a time, 8 x 8 elements transposed in registers, one lane per row, every sum in its own
  order, output identical: 30.2G -> 7.2G cycles, 91G -> 14.8G instructions; gcc -O3 27.7G and 40.6G. What it takes: (1) in `outer_sum()` elements that are consecutive in the *inner* counter and have the
  lane's number in the row (`a[i][k]` of every matrix times vector, not only `float **`): load, transpose, add in order; (2) the loop split: the sums of eight rows first, then the rest of the body row
  by row, here `tempvecA[row] = (1.0 - myexp(-thesum)) / ..`. That needs a rest that writes nothing the sums read: the stored ranges tested at run time as now, and calls only to functions of the file
  that store to no memory (`myexp` calls `exp`, which writes `errno`). The second nest of `runcont` cannot take it: a row reads what the row before stored.
- **Shootout matrix, Stanford FloatMM** (were 3.6x and 2.6x behind): done, see [vectorize.md](vectorize.md), "A sum inside". Instructions in millions, before, now, gcc -O3: matrix 30858, 15669 (13644 with an overlapping last vector), 7893; FloatMM 3742, 733, 1013.
- **spectral-norm** ("call", 1.56x for gcc): done, see the end of this page.
- **oourafft, pifft** (steps of 2 or 4, "header"): complex groups of elements; gcc gets 1.18x and 1.05x from its vectoriser.
- **Crystal_Cholesky, ludcmp** (floating-point sums over columns): 5% of the time, at most 1.1x for gcc.
- **Counts that mean nothing for speed**: "statement" (mostly outer loops), "indirect subscript", "unary operator", "name is not an arithmetic scalar": hot only in loops that gcc does not vectorise either
  (flops, adpcm, crc32, susan, hash walks, searches).
- A proposal that fails costs another scan of the whole file (SQLite: +0.07 s for ten downward loops), so both are only tried where `loop()` refused for that very reason.

## TSVC, loop by loop (2027-01-01)

36 programs, 151 loops in `float` and `double`; 1.60 times gcc -O3 when the 174 programs were measured. Every loop was timed alone: `scripts/tsvc_loops.py` builds the one source file with `-DUSE_CLOCK` and a `clock()` that reads the
counters, and prints a table with the vectoriser's reason. Of the excess (millions of cycles, whole set 108700):

| cause | loops | excess | elsewhere |
|---|---|---:|---|
| a `float` / `double` sum stayed in memory because its place in the frame had been used for a saved argument: done, below | s312, s317, s319, s311x, s4115, s4116, s352 .. | 33000 | any local not set on every path, unions |
| an element stored and read again in the same step went through memory: done, below | s323, s319, part of s243, s244 | 10000 | everywhere (`a[i] = x; .. a[i] ..`) |
| `T (*const aa)[N] = table;` at file scope is read from memory as a pointer: rows are not seen as an array, every pair of pointers needs an overlap test | s231, s233, s2233, s235, s2111, s115, s132, s126, s232, s118 | 31000 | a search for constant pointers at file scope in Linux, SQLite, Lua, mbedTLS, zstd and LLVM's suites found strings, callbacks and single structures, no array of numbers. Not built for that reason, although it is the largest item left |
| reads run ahead of the store in the same array, distance known only at run time (`a[i] = a[i + m] + b[i]`): the guard sends it to the scalar loop | s131, s151, s121, s42x | 7000 | buffers moved down in place |
| a step that is a variable (gcc asks whether it is 1) | s171, s172, s175, s122 | 3500 | BLAS-like code |
| two statements that must change places, or a loop that must be split | s241, s243, s244, s1244, s2244, s116 | 9000 | rare |
| steps of two, a second counter, a stored running position | s127, s128, s1111, s123, s124, s341 | 8600 | |

**Places shared with other values** (`src/gpu_ir_xslot.cuh`, `O2X_ESC`; part of `GPUCC_XCALL`). Values whose scopes do not overlap share bytes of the frame. `float s; for (..) { s = 0; for (..) s += a[i]; } use(s);`: if the outer loop
may run zero times, `s` is read without having been set, so its live range reaches back to whatever wrote those bytes before, here the 8 bytes of a saved argument, and one such access kept the whole range in memory: 12 cycles an addition instead of 3.
Now the value is in memory in front of that access alone, as at a call, and a store that covers the slot ends the value before it. Mean of the 36 programs (loops alone) 1.65 -> 1.51. Test: `tests/hip/slotshare.c`.

**An element just stored** (`src/gpu_ir_stfwd.cuh`, bit 15 of `GPUCC_OPT2C`, [latefold.md](latefold.md)). `a[i] = b[i - 1] + c[i] * d[i]; b[i] = a[i] + c[i] * e[i];` loaded `a[i]` again from where the op before had put it: the value pass
looks at no operand with an index. In a recurrence that is 5 cycles more in every step; integers had the same (`a[i] = v; if (a[i] > s) ..`). 1.51 -> 1.46; s323 and s319 2.5 -> 1.0.

Left, most useful elsewhere first (none started):
- **Arrays at file scope in a scalar loop**: `float a[N], b[N], c[N], d[N], e[N]; for (..) { a[i] = c[i] + d[i]; s += a[i]; b[i] = c[i] + e[i]; s += b[i]; }` keeps every `lea a(%rip),r` in the loop (8 of 24 instructions; the function
  is a leaf with registers to spare), and the addresses then differ in form, so that `stfwd` does not see `a[i]` either. Two arrays are enough, one that is stored and one that is read (3 `lea` in 14 instructions). Seen by reading, not timed. TSVC does not show it (its arrays are pointers).
- `stfwd` compares operands as they are: a store to `[rax]` behind `lea rax,[rdi+rcx*4]` and a read of `[rdi+rcx*4]` are not recognised as the same; nor are vector loads (`IR_VEX`) behind a vector store.
- The overlap test of the vectoriser refuses any overlap; a read at or above the store (`a[i] = a[i + m] + b[i]`, m >= 0) is safe as well, since every vector is loaded before it is stored (s131 6.5, s151, s121, s42x).
- Loops unrolled by hand (s351, 3.5; BLAS) and steps that are a variable, usually 1 (s171, s172, s175, s122; 6 to 7).

## Gaps found and not worked on

Ratio to gcc -O3, one run each, before the last changes; cause as far as the machine code shows it.

| program | ratio | function | what is different |
|---|---:|---|---|
| Trimaran enc-pc1 | 2.5 | `code` | (3.3 before `GPUCC_GLOBMEM`) `lea g(%rip),r` in front of every access, 40% of the instructions: gcc has the address in the operand; a store that both arms of an `if` overwrite; 32-byte loop as two vectors |
| BenchmarkGame recursive | 2.8, now 1.8 | `ack`, `tak`, `fibFP` | recursion inlined, the last call as a jump |
| CoyoteBench huffbench | 2.5, now 1.15 | `compdecomp` | (before `GPUCC_BITSEL`) 1.3 times the instructions, the rest is wrong guesses: `if (code & mask) i = 2 * i + 2; else i = 2 * i + 1;` is a branch on random bits, gcc has a `cmov` |
| BitBench drop3 | 2.5 | `drop_0xx` | 1.5 times the instructions: `unsigned short` values extended after every step, `(x >> 13) >= 4` not seen as the sign of 16 bits |
| McCat 18-imp | 2.4 | `dfilter` | conditions on the counter, one element in memory per pass |
| Ptrdist yacr2 | 2.3 | `SegmentFree` | search over a global step |
| MiBench adpcm | 2.2 | `adpcm_decoder` | not looked at |
| FreeBench mason | 2.0 | `md`, `m2d` | structures by value |
| VersaBench 8b10b, FreeBench fourinarow | 1.7, 1.6 | `calc`, `value` | `value`: `i * 6 + k` computed anew for each of the 24 masks, although `i * 6` is the same |

### Left from the worst programs (2027-01-01)

- **huffbench**: done (2027-01-01), 65.9e9 to 30.1e9 cycles, gcc 26.2e9; wrong guesses 1.68e9 to 0.36e9, as gcc. A choice by one bit of data is a `cmov` now: `GPUCC_BITSEL`,
  [combiner.md](combiner.md), "Choices by a bit". Left: 1.3 times gcc's instructions (`bout`, a `char`, is extended after every step; `k = k * 2 + 1` in two instructions).
- **spectral-norm**: done, one lane per `i` ([vectorize.md](vectorize.md), "A sum inside"): 2718M -> 634M instructions, gcc 1461M.
- **recursive**: a last call of itself is a jump now ([inlining.md](inlining.md), "The last call is the function itself"), and `int` arguments are not extended any more: 1733 -> 1191 million cycles,
  4742 -> 4337 million instructions; gcc 646 and 2555. SQLite -0.3%, Lua 0. ackermann -4% instructions (cycles the same), treesort -7% instructions, -6% cycles, towers -4% instructions (cycles the same).
- **What calls cost** (`scripts/gccstudy/calls.py`; millions of executed instructions, sampled, gcc -O3 / gpucc before this change). Entry: saving and restoring callee-saved registers, making the frame. Across: loads and
  stores of frame values that live over a call.

  | | all | entry | across | call, ret |
  |---|---|---|---|---|
  | SQLite | 4146 / 5597 | 321 / 683 | 362 / 506 | 107 / 252 |
  | Lua | 1652 / 2101 | 32 / 58 | 0 / 19 | 12 / 12 |
  | recursive | 2553 / 4740 | 434 / 505 | 445 / 1287 | 142 / 374 |
  | ackermann | 1063 / 2324 | 264 / 627 | 98 / 273 | 42 / 283 |
  | McGill queens | 3563 / 8050 | 55 / 62 | 201 / 1390 | 68 / 11 |
  | perimeter | 1735 / 3708 | 131 / 435 | 184 / 145 | 94 / 133 |
  | richards | 3945 / 5808 | 17 / 346 | 0 / 0 | 114 / 278 |

  In SQLite the three columns are 650 of the 1450 million instructions of the gap, and entry with call and return is 510 of them: functions gcc inlines (`sqlite3Parser` and the `yy_` functions, `sqlite3VdbeAddOp3`,
  `sqlite3DbMallocRawNN`). Saved registers that live across calls are the smaller part there (144). (Exact counts later gave 372 instead of 510, and inlining does not get it back: gaps.md.) In Lua none of it matters.
- **Next, not started**: (1) queens, `find`: 1390 across calls and 1711 other frame accesses, by far the worst case of values not in callee-saved registers; look there first. (2) `tak` after this change: it saves five registers at
  the entry, on the short way too (entry 505 -> 892), and still stores and loads `-0x48(%rbp)` and `-0x58(%rbp)` around each call in the inner loop. (3) `ack` pushes five registers in front of `x == 0`: saving on the
  paths that need it does not reach this. (4) `movslq` of a value that only the next turn of the loop reads (`ack`, `add $1,%esi; movslq`). (5) fibFP keeps its values in the frame since every XMM register is
  lost in a call; gcc has the same.
- **Wrong code, open, older than this work**: `__asm__ volatile("addl $5, %0" : "+m"(*pi) : : "memory")` with a global `int *pi` uses `pi(%rip)`, the pointer itself, as the operand
  (not with `-fPIC`; a parameter `p` is right).
- **Measuring**: `sweep.py` keeps the objects of an earlier run and does not see `GPUCC_*`: remove `<scratch>/b_*` before comparing two settings. MiBench typeset belongs into every round: it
  found the miscompile of the first version of `GPUCC_GLOBMEM` that 50 random programs did not.

## What the accepted rewrites show (2027-01-01)

The first 20 rewrites that the scout accepted, built again with c13bc9a (several causes were fixed after they were found). Million instructions, original -> rewrite; "gcc" is gcc -O3 on both.
All give the same output; "general" says whether the rewrite is right for every input.

| program, function | gpucc | gcc -O3 | cause | gcc does it itself | general |
|---|---:|---:|---|---|---|
| uudecode `decode` | 1028 -> 927 | 609 -> 611 | an `int` index extended at every use | yes | yes. **Done: `GPUCC_SXDEF`, 934** |
| yacr2 `SegmentFree` | 9788 -> 7272 | 4550 -> 5121 | `i <= max(a, b)`: the choice stays a branch, is made anew in every pass and keeps the test at the top of the loop | yes | yes. With only the bound taken out: 6907 |
| mason `m2d` | 1272 -> 1228 | 947 -> 922 | `int m[] = {...}` that nobody writes is built in the frame by every call, `rep stosb` first | no | yes. All four functions: 1272 -> 1138, gcc 947 -> 810 |
| mason `md` | 1272 -> 1020 | 947 -> 956 | the same, and structures returned by value copied member by member | partly | yes |
| enc-pc1 `code` | 8072 -> 5832 | 3172 -> 2167 | globals: a store in one arm of an `if` keeps the earlier store and the load behind it alive | yes | yes |
| enc-pc1 `main` | 8072 -> 7727 | 3172 -> 3172 | a global loop counter is stored in every pass | yes | yes |
| flops-2 `main` | 4063 -> 3281 | 2344 -> 2344 | a sum in a global is stored in every pass (the load is gone); copies around the addition | yes | yes |
| flops-1 `main` | 8438 -> 7188 | 5938 -> 5938 | copies of `xmm` registers that come up after the last pass that removes them; a constant spilled | yes | yes |
| pi `main` | 1871 -> 1671 | 1200 -> 1200 | `f(&a, &b)` inlined, but `a` and `b` stay in the frame | yes | yes |
| McCat imp `dfilter` | 797 -> 717 | 351 -> 351 | `*d = x + *d` in the inner loop, `d` from `calloc`: nothing else can point there | yes | yes |
| spectral-norm `eval_A_times_u` | 3841 -> 3681 | 1461 -> 1471 | `Au[i] += ...` (another job has it) | yes | yes, it tests for overlap |
| salsa20 | 63105 -> 52649 | 42328 -> 44681 | an array with constant subscripts is not a set of variables while two loops of 16 passes use it | yes | yes |
| recursive `ack` | 4742 -> 3997 | 2555 -> 2216 | recursion as a loop (another job has it) | partly | for arguments >= 0; others never return |
| bisort `skiprand` | 1713 -> 1622 | 1288 -> 1188 | signed division of values that cannot be negative | no | yes, guarded by `seed >= 0` |
| 8b10b `calc` | 23774 -> 31200 | 18550 -> 24800 | branches on random data (cycles 20335 -> 6807) | no | yes, but it knows that the branches are random |
| nbench `ShiftMantLeft1` | 10575 -> 10969 | 7846 -> 7877 | the same, and a value kept over a store | no | no: wrong if `carry` points into `mantissa` |
| huffbench | 88982 -> 89470 | 67103 -> 66559 | fixed since (`GPUCC_BITSEL`) | | yes |
| Shootout ary3 | 845 -> 2 | 1143 -> 8 | the same sum added n times becomes a multiplication | no | yes, but only a benchmark does that: worthless |
| dijkstra `enqueue` | 226 -> 199 | 180 -> 144 | remembers the end of the list | no | no: knows how the rest of the program uses the queue: worthless |
| perimeter `gtequal_adj_neighbor` | 1016 -> 902 | 693 -> 562 | `switch` that only returns constants | yes, as a table | no: relies on `ct` in 0..3 and on the order of the members; the original has no value for others |

How often, counted by script in the sources (237 programs, 26111 loops) and by samples in the innermost loops of 98 programs (share of the loops' instructions, gpucc / gcc -O3):

| cause | found | share |
|---|---|---|
| extensions of registers | `movslq` 29 programs over 1% | 3.6% / 0.9%, the largest: done |
| copies of registers | 117 programs over 1% | 5.5% / 4.4%; `xmm` 2.5% / 2.2% |
| the test at the top of the loop | 83 conditions with `?:` in 9 programs, 168 with `\|\|` in 43 | 0.4% / 0.3%; only yacr2 and AMGmk above 3% |
| a load whose only reader could take it as its operand | | 0.2% / 0.0%: CoMD 7%, power 4%, flops-3 4%, salsa20 10% |
| `cmp $0` behind an op that set the flags | | 0.4% / 0.0%: ks 12%, netbench-url 8%, adpcm 3% |
| stores to one place in every pass | | 0.1% / 0.4% |
| local arrays with constant initialisers that nobody writes | 70 arrays in 13 programs | hot in mason only (RSBench would be, with `_Complex`) |
| `switch` with nothing but constants | 20 in 9 programs | hot in perimeter only |

Next, in this order: an addition marked as signed by the front end (`out[o++]`, see [latefold.md](latefold.md)); bounds that are a choice between two values that do not change
(a conditional move, in front of the loop); local arrays nobody writes as `static const` (token level: every use is a full subscript that is read, one of them not constant).

### Values that stay in memory (2027-01-01, branch `memreg`)

Million instructions / cycles, one run each, before -> after; gcc -O3 behind it.

| program | what it does | before | after | gcc -O3 | rule |
|---|---|---|---|---|---|
| enc-pc1 | a cipher of 1991 that keeps every variable in a global | 8072 / 3915 | 6627 / 2258 | 3172 / 1935 | [facts.md](facts.md) |
| salsa20 | stream cipher, 16 words mixed in 20 rounds | 60079 / 16964 | 56582 / 14039 | 42327 / 13814 | loops of up to 16 passes written out, [inlining.md](inlining.md) |
| pi | pi from random points | 1871 / 2035 | the same; 1671 / 1912 with `GPUCC_XADDR=1` | 1200 / 1367 | [vregs.md](vregs.md) |
| McCat imp | edge filter for images | 796 / 204 | the same | 350 / 86 | |
| flops-1, flops-2 | floating-point loops | 8437, 4062 | the same | 5937, 2343 | |
| BitBench drop3 | drops some of the 3-bit groups of a file | 3156 / 706 | the same | 2074 / 355 | |

**`GPUCC_GLOBSLOT` is on** since the evening of 2027-01-01 (`=0` switches it off). Measured together with the 16-pass loops against dev of 15:00, on the 49 of 174 programs with the clearest changes: cycles -2.8%,
instructions -2.0%, every output the same. Switching it on brought out two wrong-code faults in the stage (1 in 100 random programs of `fuzz_front.py`; see [facts.md](facts.md)).
Losses looked at, switch off against on, cycles / instructions:

- fourinarow was +3% / +0.4% in every run, now 0 / 0. `value` reads more than ten globals in nine loops; all were loaded in front of the outermost loop, had no registers there and went to the stack. A loop that wants more
  than five places (`OGS_AHEAD`) now leaves them to the loops inside it.
- dijkstra -8% / +9.9%, CrossingThresholds (float) +1.8% / +7.9%, Fhourstones 3.1 +1% / +0.4%, Olden mst -10% / +0.5% (125 M cycles, single runs on a busy machine: only the instructions are worth something). In dijkstra a
  global counter `g++` is one operation in memory and two with a slot. The others were not looked at in the code. Tried before and taken out: a slot only where the loads it saves outweigh the writes it adds, by loop depth, with `g++`
  counted against it: dijkstra stays as it is and enc-pc1 goes back to 4586 M cycles.

What is left, in this order:

0. **`GPUCC_XADDR=1`** (built, off): of the 174 programs it was seen to change pi (-10.7% instructions) and whetstone (+10.6%, cycles +8%). The text of whetstone's `main` has fewer accesses to memory with it; where the 540 M instructions come from is not known.
   Find that (samples per loop), then switch it on.

1. **The store in every pass of a loop** (enc-pc1 `main`: 14 instructions per pass of a loop of 32, about 2200 of the 3450 M it is behind gcc; flops-2; imp). `o2p_loop` already has the place in a register H and the copy of H at every store. The stores in the loop can go if the
   loop has one exit, the code right behind it, and on every way from the top to it the place is stored (or was stored before the loop with no call, unknown op or class-0 access since: then the store behind the loop writes nothing another thread may not
   see); nothing in the loop may read the place. `ogs_forward` with stores only gives the "was stored" part. A place the loop only stores (`ogs_stage` has taken its loads) needs H too. The loop in enc-pc1 stays uninverted: its test needs a load of the global
   first, one op more than loop inversion copies; behind `ogs_stage` it would fit.
2. **A loop counted by a global** (`for (g = 0; g < 32; g++) a[g] ^= c;`) is refused by the vectoriser; gcc makes 32 bytes at a time of it. On the tokens: a local counter, and the global written behind the loop.
3. **imp `dfilter`**: needs that what `calloc` returned is a new object (only followed through copies and steps, never stored), then 1 applies.
4. **flops-1, pi**: copies of XMM registers, and a divisor spilled to the frame although XMM registers 12 and 14 are free: made behind the XMM slot stage, which runs once. Running that stage a second time changed nothing in pi.
5. **viterbi** (was 1.5x gcc's cycles): done but for 20% of the instructions, see "Constant bounds" in [vectorize.md](vectorize.md). What is left: an overlap test for each row (`param->Nways` may lie in the rows, they
   are `unsigned char`) and the choice between two rows, which gcc guesses wrong just as often.
6. `GPUCC_O2_CHECK=1` stops on `fuzz_globmem.py 96114` of 2027-01-01 ("the memory stage changed a value"), with the slots on or off; the program itself is right. Check or stage, not looked at.
8. **Loops, left by branch `loopgaps`** (2027-01-01): steps that are a variable, usually 1 (`a[i * inc]`; a copy of the loop for 1; TSVC s171, s172, s175, s122) and second counters (s125, s127, s128) are what is left of TSVC
   InductionVariable and Symbolics. A single `lea g(%rip)` out of loops when four registers are free: built and dropped, -0.7% instructions on ReedSolomon, nothing elsewhere. `i * j` as a running sum: not built (ReedSolomon only).
   drop3: two causes, `movzwl` after every step of 16-bit values, and eight groups that could be taken from three bytes at once. whetstone: nothing general found.
   bisort `skiprand`: the quotient is reused now, instructions -4.3%, but cycles +5% in two rounds (cause not found; `GPUCC_BLOCKCSE=0` has them back). The -27% of the rewrite needs a copy of the loop for `seed >= 0`, not built.
7. **drop3**: not looked at. 16-bit globals: `x1a2 + i` is extended after every step (also in enc-pc1 `code`, 41 instructions against gcc's 29).
