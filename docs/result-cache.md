# A result cache in front of expensive functions: would it pay?

The idea: a function that does much work and depends only on its arguments, and on memory the compiler can name, keeps its last few results; called again with the same inputs it returns the stored one.
Before building it we counted how often real programs repeat such work. Measured 2027-01-01 with `scripts/result_cache.py`; no compiler change.

**Recommendation: do not build it.** Without the recursive toys, functions that need only their arguments save 0.00% on average with 16 results, and change counters for globals bring this to 0.01%. No program of the 174 gains 1% from arguments alone. Repeats do exist in functions that read through pointers, but checking that their memory is unchanged costs about as much as the function, and the cheap check (nothing was stored in between) almost never holds.

## What was measured

176 programs: the 174 that the A/B tool uses (zlib, zstd, SQLite and a Lua among them), plus Lua 5.4 and mbedTLS (SHA-256 of 16 MB) as `scripts/bench_runtime_hip.py` builds them. Every program runs its benchmark input.

- **Candidates:** functions that return a value and have no I/O, no allocation, no volatile, no calls through pointers, and no writes except to their own locals (also when a callee does the writing). Paths that end in `exit` or `abort` are ignored. Tiny functions (no loop, no call, under 40 operations) are left out.
- **Three classes.** A: needs only its arguments. G: also reads named globals, so a change counter per global is needed. P: also reads through pointers.
- **Repeat:** the same arguments *and the same values loaded from memory* as one of the last 1, 4, 16 or 256 distinct inputs of that function. For G and P this is an ideal that no cheap check reaches.
- **By counters:** what a compiler could check. For G, one counter per global, raised at every store to it. For P, one counter raised at every store to memory outside the storing function's private locals.
- **Time saved at best:** the cycles of the repeated calls, less 15 cycles for every call, as a share of the program's time. Storing the result, comparing long keys and raising counters are taken as free. Only functions with 100 cycles or more per call, or recursive ones, count; only those that gain are switched on. In the totals, a call inside an already saved call is not saved twice.

## Totals

Mean over the programs of the time saved at best:

| programs | arguments only (A) | A + globals with counters (G) | A + G + pointers, checked by counters | A + G + pointers, ideal: out of reach | 256 results, best function only: A / A+G / all | programs that save over 1%: A / all, ideal |
|---|---:|---:|---:|---:|---|---|
| all (176) | 2.58% | 2.59% | 3.46% | 4.66% | not meaningful with fib | 1 / 9 |
| without recursive toys (174) | 0.00% | 0.01% | 0.91% | 2.16% | 0.02% / 0.24% / 2.49% | 0 / 8 |
| and without programs that repeat themselves on purpose (165) | 0.00% | 0.01% | 0.01% | 0.13% | 0.00% / 0.24% / 0.35% | 0 / 5 |

Column A of the first line is `fib` alone (counted as fully saved, since its calls are too short to time). The second still contains 9 programs whose repeats are their own timing loop: the same call again on purpose (`fp-convert`, `puzzle`, Dhrystone, `lists`) or the whole test again (nbench, zlib's harness, Linpack, `five11`).

Where the time is (mean share of a program's time spent inside candidates, 174 programs): A 1.4%, G 1.9%, P 13.1%. So even a cache that always hit could not touch most of the time.

Of 176 programs, 57 have no candidate at all and 38 have some that are never called. 2036 functions are candidates, 854 of them are called, and only 187 take 100 cycles or more per call (or are recursive). Of the functions called, 684 are of class P, 142 of A and 28 of G. What rules out the others most often: they return nothing (6423 functions), the library call they make (1581), a write to a global (1585) or through a pointer (1479), a call through a pointer (1138).

## The functions

All functions of 100 cycles or more where some table size would save 0.3% of the program's time. "Own loop": the repeat is made by the benchmark's timing loop.

| program | what it does | function | class | calls | cycles per call | repeats % 1/4/16/256 | time saved % 1/4/16/256 | saved % by counters, 16 | repeats are |
|---|---|---|---|---:|---:|---|---|---:|---|
| fp_convert | fp-convert: dot product of 2048 floats | `loop` | P | 500000 | 5988 | 80 / 100 / 100 / 100 | 67.5 / 84.4 / 84.4 / 84.4 | 0.0 | own loop |
| puzzle | puzzle: finds the number that occurs twice in an array | `findDuplicate` | P | 1000 | 167117 | 100 / 100 / 100 / 100 | 77.6 / 77.6 / 77.6 / 77.6 | 77.6 | own loop |
| fourinarow | four in a row: game tree search | `value` | G | 500142 | 7177 | 0 / 0 / 2 / 34 | 0.0 / 0.0 / 1.4 / 32.3 | 1.4 | real: the same board reached by another order of moves |
| lists | linked list exercise | `list_equal` | P | 147783 | 362 | 0 / 100 / 100 / 100 | 0.0 / 20.1 / 20.1 / 20.1 | 0.0 | own loop |
| zlib | compresses and decompresses the same data at several levels | `adler32_z` | P | 2621 | 61951 | 1 / 1 / 1 / 95 | 0.0 / 0.0 / 0.0 / 10.7 | 0.0 | own loop |
| PathFinder | searches for label sequences in graphs | `SystemCallMap_findLabeledNodes` | P | 137641 | 1819 | 100 / 100 / 100 / 100 | 8.5 / 8.5 / 8.5 / 8.5 | 0.0 | real: linear search for the same label again |
| zlib | compresses and decompresses the same data at several levels | `adler32` | P | 2621 | 48588 | 1 / 1 / 1 / 95 | 0.0 / 0.0 / 0.0 / 8.3 | 0.0 | own loop |
| patricia | routing table as a Patricia trie | `pat_search` | P | 62721 | 135 | 17 / 73 / 85 / 94 | 0.1 / 3.0 / 3.7 / 4.5 | 0.0 | real: the same addresses again |
| linpack_pc | Linpack: linear equations | `idamax` | P | 1059399 | 118 | 0 / 0 / 0 / 100 | 0.0 / 0.0 / 0.0 / 4.4 | 0.0 | own loop |
| five11 | packs 5 and 11 bit fields | `calc_sum2` | P | 10000 | 13064 | 0 / 0 / 0 / 99 | 0.0 / 0.0 / 0.0 / 4.0 | 0.0 | own loop |
| nbench | BYTEmark, ten kernels | `TrapezoidIntegrate` | A | 10348 | 9297 | 0 / 0 / 0 / 98 | 0.0 / 0.0 / 0.0 / 3.6 | 0.0 | own loop |
| sqlite | SQL database | `sqlite3FindTable` | P | 300012 | 149 | 0 / 0 / 100 / 100 | 0.0 / 0.0 / 2.1 / 2.1 | 0.0 | real: the same table name for each statement |
| ft | minimum spanning tree | `PickVertex` | P | 208173 | 3393 | 0 / 0 / 0 / 4 | 0.0 / 0.0 / 0.0 / 1.2 | 0.0 | real |
| SPASS | theorem prover | `clause_GetLiteralAtom` | P | 40095 | 102 | 17 / 23 / 23 / 97 | 0.0 / 0.0 / 0.0 / 0.9 | 0.0 | real |
| SPASS | theorem prover | `clause_HasTermSortConstraintLits` | P | 13715 | 249 | 3 / 4 / 14 / 98 | 0.0 / 0.0 / 0.0 / 0.8 | 0.0 | real |
| x264 | video encoder | `x264_pixel_hadamard_ac_16x16` | P | 155343 | 546 | 3 / 27 / 27 / 27 | 0.0 / 0.7 / 0.7 / 0.7 | 0.0 | real |
| x264 | video encoder | `pixel_hadamard_ac` | P | 621372 | 131 | 0 / 5 / 30 / 30 | 0.0 / 0.0 / 0.5 / 0.5 | 0.0 | real |
| SPASS | theorem prover | `symbol_Lookup` | P | 1375 | 1112 | 1 / 16 / 66 / 80 | 0.0 / 0.1 / 0.3 / 0.3 | 0.0 | real |

## Toys, shown apart

| program | function | class | calls | cycles | repeats % 1/4/16/256 | time saved |
|---|---|---|---:|---:|---|---|
| fib2 (Fibonacci) | `fib` | A | 30 M | too short to time | 0 / 55 / 100 / 100 | nearly all |
| recursive (Ackermann, fib, tak) | `ack` | A | 30 M | | 0 / 0 / 0 / 0 | none net: 0.2% repeat within 256; only the first 7% of the program was covered, which is still inside Ackermann |

## What follows

- **Arguments only:** nothing outside the toys. The one function with work worth keeping is nbench's numerical integration, which repeats only because the whole test runs again, and needs a table of 256.
- **Named globals:** one real case, `value` in fourinarow: 34% of its calls repeat and a table of 256 would save about a third of that program's time; 16 results save 1.4%. Its globals are set once at the start, so the counters would hold. One program in 174 is 0.24% in the mean: not enough for a table per function, a run-time switch and the risk of wrong results.
- **Pointers:** most of the possible gain (Pathfinder, patricia, SQLite, SPASS, x264) and not reachable: between two equal calls the program has almost always stored something somewhere. One counter for all stores keeps `puzzle` only. Finer counters would have to be raised at every store through a pointer, in the programs' hottest loops.
- **Below 100 cycles:** yacr2 (`SegmentFree`) and analyzer (`def_list_lookup`) repeat 90% or more of their calls within 16 inputs, but a call takes about 20 cycles against 15 for the look-up; inlining is the better tool there.
- **Cheaper relative of the idea:** in `puzzle` the same call stands in a loop, with nothing stored in between. Moving a call without side effects out of such a loop needs the same per-function effects but no table and no run-time check. Here it would help that one program, so it is at most a by-product of the link step, not a project.
- Look again if a program that matters turns up with an expensive function of arguments or constant tables that repeats. The script answers that in a minute per program.

## Limits of these numbers

- Calls are recorded up to 30 million or 20 seconds per program. 20 programs reach that limit; their shares refer to the part covered (from 2% of the calls in fib2 and 3% in SPASS to 97%), assuming that calls are spread evenly.
- Cycles include the cost of measuring, which is subtracted as an average per call: good for functions of 100 cycles and more, poor below about 50.
- A candidate is not inlined while it is measured. Inputs are the benchmark ones; a program fed with more repetitive data would repeat more.
- Stores to a global through a pointer do not raise its counter here, and the harness of zlib, zstd is not instrumented; both flatter the cache.
- Functions that return nothing or write through an argument are not candidates, although a larger cache could store such results too.
- The script was checked on a small program with planted repeats (every 1, 2, 3 and 100 calls; a volatile and a writing function as look-alikes): all rates as planted.

To repeat: set `CLANG_DIR`, `RC_CXX`, `RC_PROGRAMS`, `LLMRW_TMP` and `TMPDIR` (see the head of the script), run `scripts/result_cache.py -j 5 -o out.json` (about 10 minutes), then `scripts/result_cache.py --report out.json`.
