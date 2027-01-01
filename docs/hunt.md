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
| temporary in a subscript | 193 | 29 |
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
| the counter runs downwards | 37 | 15 |
| conditional store | 33 | 14 |
| subscript is not linear in the counter | 29 | 7 |
| element stored only under a condition | 26 | 12 |
| a short loop over an array whose elements are used one by one | 22 | 4 |
| an iteration reads or writes an element another iteration stores (cons | 18 | 14 |
| 64-bit multiply | 17 | 5 |
| accumulator is not an arithmetic variable | 17 | 3 |

## Gaps found and not worked on

Ratio to gcc -O3, one run each, before the last changes; cause as far as the machine code shows it.

| program | ratio | function | what is different |
|---|---:|---|---|
| BenchmarkGame spectral-norm | 4.0 | `eval_A_times_u` | inlined now; `Au[i] += ...` is loaded and stored in every pass (`Au` and `u` may overlap), gcc computes the terms, division included, two at a time and adds them in order |
| Trimaran enc-pc1 | 2.5 | `code` | (3.3 before `GPUCC_GLOBMEM`) `lea g(%rip),r` in front of every access, 40% of the instructions: gcc has the address in the operand; a store that both arms of an `if` overwrite; 32-byte loop as two vectors |
| BenchmarkGame recursive | 2.8 | `ack`, `tak`, `fibFP` | recursion inlined, the last call as a jump |
| CoyoteBench huffbench | 2.5 | `compdecomp` | 1.3 times the instructions, the rest is wrong guesses: `if (code & mask) i = 2 * i + 2; else i = 2 * i + 1;` is a branch on random bits, gcc has a `cmov` |
| BitBench drop3 | 2.5 | `drop_0xx` | 1.5 times the instructions: `unsigned short` values extended after every step, `(x >> 13) >= 4` not seen as the sign of 16 bits |
| McCat 18-imp | 2.4 | `dfilter` | conditions on the counter, one element in memory per pass |
| Ptrdist yacr2 | 2.3 | `SegmentFree` | search over a global step |
| MiBench adpcm | 2.2 | `adpcm_decoder` | not looked at |
| FreeBench mason | 2.0 | `md`, `m2d` | structures by value |
| VersaBench 8b10b, FreeBench fourinarow | 1.7, 1.6 | `calc`, `value` | `value`: `i * 6 + k` computed anew for each of the 24 masks, although `i * 6` is the same |

### Left from the worst programs (2027-01-01)

- **huffbench**: 4.6 times gcc's wrong guesses (1.70e9 to 0.37e9). By hand first: both arms of `if (code & mask) i = 2 * i + 2; else i = 2 * i + 1;` computed, then `cmov`. Every search down a tree by bits has this form.
- **spectral-norm**: vectorise the terms of an in-order floating-point sum (`int` arithmetic, conversion, division), add them one by one. 74 refused loops have a
  floating-point reduction.
- **recursive**: 1.9 times the instructions: values saved around every call in the frame, `movslq` of `int` arguments, the last call not a jump.
- **Wrong code, open, older than this work**: `__asm__ volatile("addl $5, %0" : "+m"(*pi) : : "memory")` with a global `int *pi` uses `pi(%rip)`, the pointer itself, as the operand
  (not with `-fPIC`; a parameter `p` is right).
- **Measuring**: `sweep.py` keeps the objects of an earlier run and does not see `GPUCC_*`: remove `<scratch>/b_*` before comparing two settings. MiBench typeset belongs into every round: it
  found the miscompile of the first version of `GPUCC_GLOBMEM` that 50 random programs did not.
