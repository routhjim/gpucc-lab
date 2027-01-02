# Questions about a loop's counter, asked only where the answer changes (`GPUCC_RANGECUT`, on)

`src/gpu_range_cut.hpp`: host code, preprocessed text in and out, behind the copies for constant arguments and in front of the vectoriser. Bits: 1 edges, 2 groups, 0 off. Report: `-fvectorize-report`, lines `rangecut:`.

    for (i = 0; i < n; i++) { s = 0; for (k = -r; k <= r; k++) { j = i + k; if (j < 0) j = 0; if (j >= n) j = n - 1; s += a[j] * w[k + r]; } b[i] = s; }      edges
    while (n > 0) { if (n >= 1) ..  if (n >= 2) ..  if (n >= 3) ..  n -= 3; }                                                                                    groups

A comparison that is linear in what moves by a fixed amount per pass is true in one stretch of the passes and false in the rest. The loop becomes the original up to the long stretch, a copy
without the questions, the original again. gcc -O3 does neither for the filter above.

## How

- **Values are followed through the body** (`walk`, `eval`): locals whose address is never taken, as linear forms of their values at the start of the pass, of names that do not change in the loop (also `m / 2`,
  `i * w` as a whole) and of the counters of inner loops with a known range. Assignments, `?:`, `&&`, clamps in any spelling, second counters that move along (`w++`), and `(left -= 3) < 0` are understood.
- **One answer is assumed** for each comparison, and written as a guard `g >= 0` over the values at the start of the pass; over an inner counter the guard is its smallest value in the range. Which answer: the crossing is measured
  from the first pass and from the last (constant distance, else a comparison with a number belongs to the lower end, one with a name to the upper end); a comparison that leaves the loop is taken to be false. A wrong choice costs time, never correctness.
- **Edges**: a counted `for` with a fixed step upwards. All guards become one range `[S, E)`, computed in 64 bits in front of the loop. Two copies of the body in all, not three: the original runs up to S, and again behind E.
  At least 8 passes in the middle (4 with an inner loop), tested at run time.
- **Groups**: any other loop; the guards are tested in every pass in place of the questions (`n >= 3`), and the original runs the rest. Only guards that fail near the end, each with one moving name.
- **In the copy** `int j = i + k;` that nobody changes any more is replaced by its sum, inner loops of up to 5 passes are written out, the counter is a fresh `int` (also for `short`): this is what the vectoriser needs to see.

## Why it is right

The copy is the original body with comparisons replaced by what they give whenever the guards hold at the start of the pass, and it runs only then: same statements, same order, same accesses. Names in a guard do not change in the loop, or
move by a fixed step, so that a guard that has become true stays true up to E. Overflow: forms are exact because signed overflow is undefined, and where C computes modulo 2^32 or 2^64 or cuts to `short`, "the value fits" becomes a guard too
(`(unsigned)(i - 1) < n`). 64-bit names must be below 2^60, tested at run time. Types and "never in memory" are tested again by the compiler (`VI_ISREG`).

Refused: names reachable through a pointer, globals and members as bounds, labels, `static` locals, `asm`, loops of more than 1000 tokens, calls in the middle part except small functions of the file without calls of their own and a few of the library,
comparisons with side effects other than the form above, short constant trip counts, a loop with one question and a `break` or `continue` (SIBsim4 `greedy`: +5% cycles), a group loop with fewer than two questions of size (`==` does not count; uudecode's `decode` has one: -3.7% instructions, but +8% cycles).

## Measurements

By script over the sources of 1787 files (the 174 programs and others of LLVM's suite, SQLite, zstd, Lua, zlib, mbedTLS): edges 71 loops in 27 programs, groups 6 loops in 6 programs. None in zlib.

Of the 174 programs about 15 change. Off against on, those with a difference in instructions:

| program | instructions | cycles |
|---|---:|---:|
| McCat 18-imp (`dfilter`) | -49.2% | -25% |
| BitBench drop3 | -9.8% | -2.5% |
| TSVC ControlFlow, `float` / `double` | -6.2% / -5.9% | -8% / -9% |
| oggenc | -0.2% | 0 |

Own samples, million cycles of 200 rounds, off / on / gcc -O3: 3 x 3 filter with clamped border 2144 / 93 / 456 (the copy has no inner loop left, 8 pixels at a time).

Tests: `tests/hip/vector/cut.c` (17 loops that are cut, 7 look-alikes; limits of `int` and `unsigned`, overlapping arrays, empty and short ranges) and `fuzz_cut.py <seed>`; `cut_filter.cpp` runs the pass alone, so that gcc can check its text without a GPU.

## Choices that do not change (bit 4 of `GPUCC_RANGECUT`, on)

`for (y = lo; y <= (a > b ? a : b); y++)`: a `?:` between locals the loop does not write is made once, in front of the loop (`unchanging()`). The loop stage moves what has no jumps; a choice has some, was made in every pass, and kept the
loop from being a counted one. Only locals that are never in memory and operations that cannot trap; arithmetic on signed numbers only where the loop asks in any case. Ptrdist yacr2: 8765 -> 6409 million instructions, -30% cycles.
Testing several cells by one compare (`SegmentFree` again, with a test that all lie in one page) was written by hand as well: 6315 -> 5671 million instructions, the same cycles; not built.

## A place in new memory (same bit, `src/gpu_loop_store.hpp`)

`d = calloc(..); for (..) *d = x[l] * y[l] + *d;`: every pass waits for the store of the one before, since `x` may lie where `d` points. Not when `d` points into memory that `malloc` or `calloc` gave this call and the address has gone nowhere
yet. Then the place is a local while the loop runs: loaded in front of it, stored behind it, both only when the loop is entered. One-dimensional arrays of the function count as new memory too, until their address is passed on (`s[i] ^= t[..]` in ReedSolomon). The head of the file says what "new" means and which loops are taken. A last run over the text, behind the cuts
at the edges. McCat imp, `dfilter`: 155 -> 75 million cycles with both (gcc -O3 85 to 121, depending on what else runs).

## Left

- Bounds in globals and members (`img->w`) with a test at run time that no store reaches them.
- Edges for loops that count down (they are treated as groups: only questions near the end).
- The edges themselves: two or three outer rows still ask everything.
