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

- **FreeBench neural** (83%, `Tmatrix[row][i] * v[i]` with a `float **`: "array shape"): with the row pointer taken out by hand 850M -> 441M instructions but only 248M -> 234M cycles (-5.5%):
  the sum stays in the source's order and waits for each addition. gcc: 206M. The next candidate for a small job.
- **Shootout matrix, Stanford FloatMM** (were 3.6x and 2.6x behind): done, see [vectorize.md](vectorize.md), "A sum inside". Instructions in millions, before, now, gcc -O3: matrix 30858, 15669 (13644 with an overlapping last vector), 7893; FloatMM 3742, 733, 1013.
- **spectral-norm** ("call", 1.56x for gcc): belongs to the table below.
- **oourafft, pifft** (steps of 2 or 4, "header"): complex groups of elements; gcc gets 1.18x and 1.05x from its vectoriser.
- **Crystal_Cholesky, ludcmp** (floating-point sums over columns): 5% of the time, at most 1.1x for gcc.
- **Counts that mean nothing for speed**: "statement" (mostly outer loops), "indirect subscript", "unary operator", "name is not an arithmetic scalar": hot only in loops that gcc does not vectorise either
  (flops, adpcm, crc32, susan, hash walks, searches).
- A proposal that fails costs another scan of the whole file (SQLite: +0.07 s for ten downward loops), so both are only tried where `loop()` refused for that very reason.

## Gaps found and not worked on

Ratio to gcc -O3, one run each, before the last changes; cause as far as the machine code shows it.

| program | ratio | function | what is different |
|---|---:|---|---|
| BenchmarkGame spectral-norm | 4.0 | `eval_A_times_u` | inlined now; `Au[i] += ...` is loaded and stored in every pass (`Au` and `u` may overlap), gcc computes the terms, division included, two at a time and adds them in order |
| Trimaran enc-pc1 | 2.5 | `code` | (3.3 before `GPUCC_GLOBMEM`) `lea g(%rip),r` in front of every access, 40% of the instructions: gcc has the address in the operand; a store that both arms of an `if` overwrite; 32-byte loop as two vectors |
| BenchmarkGame recursive | 2.8 | `ack`, `tak`, `fibFP` | recursion inlined, the last call as a jump |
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
- **spectral-norm**: vectorise the terms of an in-order floating-point sum (`int` arithmetic, conversion, division), add them one by one. 74 refused loops have a
  floating-point reduction.
- **recursive**: 1.9 times the instructions: values saved around every call in the frame, `movslq` of `int` arguments, the last call not a jump. Looked at again on 2027-01-01, nothing built: 2.5e9
  cycles to gcc's 1.0e9, 12.7e6 wrong guesses to 0.1e6. First step: in `ack` and `tak` the last call is the function itself, so it can be a jump to the start with the new arguments. That
  has to come before the inliner, which otherwise copies the body into that call three times over. Then a callee-saved register for a value that lives across two or more calls: `ack` stores and loads
  `x - 1` at `-0x98(%rbp)` around each of four calls and saves no callee-saved register.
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
