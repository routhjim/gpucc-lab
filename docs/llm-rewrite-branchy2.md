# LLM rewrites of hot functions: second round (NemoChonk, scored by cycles)

2026-12-31, compiler at 1e201ed, model NemoChonk Nano 95B at low effort. The first round is
[llm-rewrite-branchy.md](llm-rewrite-branchy.md). The rewrites are a means: what counts is the list of tricks below,
which the compiler has to find and apply by itself.

## What changed in the tool

- The score is **cycles**, not instructions. `scripts/llmrw/ev.c` counts and samples cycles and wrong branch guesses.
- The prompt was rewritten (`catalogue-branchy.md`, `system-branchy.txt`): what costs time on Zen 4, what gpucc does by
  itself now, and marks at the lines that hold the time and the wrong guesses. The marks come from a gcc -O1 build
  that keeps every branch, so the lines are those of the source; the machine code shown is gpucc's.
- `scripts/llmrw/patcount.py` counts machine-code patterns in gpucc's output, with the time spent in them.

## How far the numbers can be trusted

- **Two copies of one program differ by up to 3%, once 7%** (three links, two runs each, taking turns, busy machine); xz by
  10%. A rewrite is accepted from 3% on, by the median of paired runs, and xz's cycles decide nothing.
- The first x264 results were thrown away: the original had been compiled in one run of many files, the rewritten file alone,
  and gpucc does not vectorise in the first case (below). The "gain" of 32% was that.
- The share of wrong guesses that `patcount.py` gives a pattern is an upper bound. It put 10% of xz's on `c ? x : 0`;
  removing those branches removed 0.7%.

## Compiler faults met on the way

1. **Macro left unexpanded, silently wrong table size: fixed.** The preprocessor looks for macro names in long stretches of
   text in parallel slices of 256 bytes and read a name only to the edge of its slice. When the name that crossed an edge
   was the only macro of a stretch over 4096 bytes, the text was copied as it was. `lzma_fastpos[1 << FASTPOS_BITS]` of xz
   got 1 byte instead of 8192, and xz crashed. Where the edges lie depends on the files compiled in the same run. Test:
   `tests/hip/ppslice.sh`.
2. **16 or more files in one run: no loop is vectorised (open).** The shared-header path (`enable_pch` in `src/main.cu`).
   x264's `common/quant.c`: 159 instructions with ymm registers among 13 files, 0 among 21, 159 again with `GPUCC_NO_PCH=1`.
   x264 takes 23.4 instead of 15.9 billion cycles that way. No message is printed.
3. `1e300` is one unit in the last place off gcc's value (open).

## Results

24 functions, 45 checked answers (88 s each on average). **8 functions got faster**, in 5 of 6 programs; 2 answers were "none".

| program | tried | accepted | which (cycles of the whole program; gcc -O3 on the same source) |
|---|---:|---:|---|
| zlib | 4 | 3 | `slide_hash` -10.5% (gcc -7.2%), `deflate_slow` -7.3% (-1.0%), `longest_match` -5.6% (-1.7%) |
| zstd | 4 | 1 | `ZSTD_encodeSequences_body` -16.7% (+1.5%); all accepted together, measured again: -6.7% |
| Lua | 2 | 1 | `luaD_precall` -3.5% (-4.7%) |
| SQLite | 5 | 1 | `quickscan` -4.2% (-0.5%) |
| x264 | 5 | 2 | `x264_pixel_satd_8x4` -6.1% (+1.2%), `quant_4x4x4` -4.6% (-0.6%) |
| xz | 4 | 0 | `get_dist_len_price` passed the first line of 1%, and was +3.1% when measured again |

All accepted ones together: zlib 1898 -> 1549 million cycles (1.43x -> 1.17x of gcc -O3), zstd 805 -> 751 (2.16x -> 2.01x).
Lua, SQLite and x264 were not measured with all rewrites together. The two zstd figures for one rewrite, -16.7% and -6.7%, show
how rough single measurements are; its executed instructions fall by 5.1%.

`deflate_slow` is correct only by C's type rules (a store of `unsigned short` does not change an `unsigned` field); the
model did not say so and no check noticed. No accepted function except `slide_hash` was run alone on random arguments.

**The model.** Good at the task when the function is short and the marks point at one cause: it found loading the next chain
link early in `longest_match`, which the first round with a larger model did not. Weak at form: 12 of 45 answers could not be
applied (patches that do not match, helpers from headers, no `verdict:` line), 2 were wrong and caught by the output
comparison, 3 used language extensions or did not compile. Nothing for functions over 500 lines.

**Fewer wrong guesses are not always less time.** In `bt_find_func` of xz a select in place of the hot branch removed 8.8 of 78.8
million wrong guesses, and the program took 12% more cycles, with gcc 14%: the guessed path starts loading the next node
from memory early. A select that feeds the address of the next load must not replace a branch.

## Tricks for the compiler, ranked

Places are counted in gpucc's machine code of the six programs by `patcount.py`; "running" means with samples in it.
"gcc does it" follows from gcc -O3 gaining nothing from the rewritten source.

| # | trick | pattern and how to recognise it | safe when | places (running) | measured | gcc does it | effort |
|---:|---|---|---|---|---|---|---|
| 1 | Unroll short loops with a constant count completely, then keep the elements of a small local array in registers | `for (i = 0; i < 4; i++)` with a literal bound of at most 8 and a small body, over `T tmp[4][4]` | always for the unrolling; the array's address goes nowhere and all subscripts are constant afterwards | not counted | x264 -6.1% cycles, -6.3% instructions (`satd_8x4`; `satd_4x4`, `hadamard_ac`, `sub4x4_dct` have the same form) | yes | medium; the second half needs the work on structs in registers |
| 2 | Keep a field in a register during a loop, write it back at the exits | innermost loop without calls that loads and stores `[r+k]`, r unchanged | no other store of the loop may alias it (type classes of docs/facts.md, or same base and other offset); the write-back goes on every exit | 466 (10); 6.5% of zlib's time, 1.5% of xz's | zlib -7.3% | partly (gcc -1.0%) | medium: the facts exist, sinking the store to the exits does not |
| 3 | Common work of both arms moved in front, one select, one store | `if (c) *p = f(x); else *p = g(x);` with pure arms: equal first ops, a store to the same address last | loads are done on both paths; the selected value is not the address of the next load | 260 (15); 54% of x264's wrong guesses | x264 -4.6%, 31.6 million wrong guesses fewer | yes (as vector code) | medium. The if / else work in the vectoriser may cover x264's case; count again after it |
| 4 | A call that returns the same pointer every time is made once per loop | `isspace()` and relatives: `__ctype_b_loc()` in a loop | the function is declared `const`, or is on a list of such names; the table pointer behind it is loaded again after any other call | not counted | SQLite -4.2% cycles, -1.0% instructions | no (gcc -0.5%) | small |
| 5 | Load the next link before the work of this step | `while ((x = tab[x & m]) > lim)`, `p = p->next` at the end of the body | **the load must happen on every way through the step**, or be proven inside the object; no store in between may alias it | not counted | zlib -5.6% | no (gcc -1.7%) | large: the safety proof rarely succeeds. zlib's loop has a `break` in between |
| 6 | The likely case of a chain of tests first | `switch` / `if` chain on one value where a profile says which case runs | the tests have no side effects and exclude each other | 466 chains of 3 or more (12) | Lua -3.5% cycles, -5.0% instructions | no (gcc -4.7%) | small with `-fprofile-use`; without a profile there is nothing to go by |
| 7 | *(mine)* `int` index arithmetic done in 64 bits | `lea (x,x),%eax; add $2,%eax; movslq; mov (b,%rax)` -> `2(b,x,2)` | signed arithmetic may not overflow: the front end marks the op as signed; not under `-fwrapv` | 1615 (48); 1.9% of x264's time. Another 442 before a right shift, 3.1% | `mc_chroma` written without it: -2.0% cycles, -2.7% instructions | yes | medium: one fact bit per arithmetic op |
| 8 | *(mine)* `c ? x : 0` and `x > 0 ? x : -x` as selects | two arms of at most 3 pure ops, one result | as 3 | 761 (12) | **nothing**: -1.5 to +0.2%, instructions unchanged | yes | built, see below |
| 9 | *(mine)* 32-bit shift by a constant that arrives in CL | `mov $16,%ecx; shl %cl,%eax` | the count modulo 32 is not 0 | 211 (39) | x264 -1.73%, xz -0.54% instructions; cycles not visible | yes | **done** |

The zstd rewrite (a local struct in registers) and `slide_hash` (a branch-free minimum in a loop that a vector loop should do)
belong to work in progress elsewhere and are not ranked.

Recommended order: 1, 2, 7. Number 4 is the cheapest.

## What was built

- **Shifts by a constant in CL** (`src/gpu_ir_shiftimm.cuh`, test `tests/hip/shiftimm.c`), number 9.
- **The macro fix** above.
- Selects, number 8: works (`tests/hip/select.c` equals gcc in six configurations) and gains nothing, so it is on the local
  branch `branchy-select`, not here. It also misses `slide_hash`, where an arm overwrites a register that the compare reads.
  A first version of it crashed or hung every compile of its test: the AMD build read wrong addresses through a reference to a
  stack object chosen at run time (`const T& x = c ? a : b`). Avoid that form in device code.
