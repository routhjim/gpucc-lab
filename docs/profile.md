# Profiles and hints: `-fprofile`, `-fprofile-use=<file>`

gpucc compiles a program in a fraction of a second, so "compile, run, see what was hot, compile again
with better choices" costs almost nothing. This is the optional layer that does it. Without either
option the compiler's output is unchanged, byte for byte.

    gpucc -fprofile prog.c -o prog             # counters at functions, loops and conditions
    ./prog typical-input                       # adds its counts to gpucc.prof beside prog when it ends
    gpucc -fprofile-use prog.c -o prog         # compiled again with them

With a build system the same way: `make CFLAGS="-O2 -fprofile" LDFLAGS=-fprofile`, run, remove the objects (not `gpucc.prof`), `make CFLAGS="-O2 -fprofile-use"`.

**Where the file is.** An instrumented object knows the directory it was written to (with compile and link in one step, that of the program), and the
program writes one `gpucc.prof` into each such directory, whatever its own working directory is. `-fprofile-use` without a name looks in the
directory of its output. `GPUCC_PROFILE_FILE=<path>` sends all counts of a run to one file; `-fprofile-use=<file or directory>` names it. Where the
directory cannot be written, the program says so and writes `./gpucc.prof`; where no file is found, the compiler says so and compiles without.

**When the source changes.** The profile need not be thrown away. A function whose text is no longer the one that was counted is compiled without the
profile, with one line of notice (ten at most, then their number); all others keep theirs. The next instrumented run replaces its counts.
The same happens to a function that the compiler itself writes anew before it compiles it, which it does not do with `-fprofile`: one with a loop nest
that goes to the GPU ([gpu-offload.md](gpu-offload.md)), or any function of a program with small pointers (`-fptr32`).

The same file format carries **predictions**: counts that somebody (a person, a language model reading
the source, see `scripts/hints/`) expects, written before any run. Measured and predicted lines can
stand in one file; where both exist for a site the measured line is used.

## The file

Plain text, one record per line, fields separated by blanks. First line `gpucc-profile 1`. `#` starts
a comment line.

    gpucc-profile 1
    fn   deflate.c longest_match entries=1831004 src=measured
    loop deflate.c longest_match +56.0 entries=1831004 iters=4403172 src=measured
    if   deflate.c longest_match +71.0 reached=4403172 taken=3961200 src=measured
    fn   deflate.c deflate_stored entries=0 src=predicted conf=0.8
    loop trees.c   build_tree +12 entries=3000 iters=800000 src=predicted conf=0.6
    [unverified]
    noalias deflate.c fill_window +30 a=s->window b=s->strm->next_in conf=0.7 src=predicted

| Record | Key | Counts |
|---|---|---|
| `fn <file> <function>` | | `entries`: times the function was entered, inlined copies included |
| `loop <file> <function> +<line>[.<seq>]` | the `for` / `while` / `do` keyword | `entries`: times the loop statement was reached; `iters`: times its body ran. Average trip count = iters / entries |
| `if <file> <function> +<line>[.<seq>]` | the `if` keyword | `reached`, `taken` (condition true); not taken = reached - taken |
| `br <file> <function> +<token>.<place>` | one conditional jump: an operand of `&&` or `||`, the condition of `?:`, `if` or a loop; or a `case` | `seen`: times it was evaluated, `true`: times it was true. Of a `case` or `default` only `seen`: times control came to it |

A `br` line is keyed by the number of tokens from the function's opening brace to the token behind the condition, and by its place in the
syntax (`ProfTag` in `src/gpu_prof.cuh`), as one token can stand behind several. Only lines with a count are written. Since such a key means nothing in a
changed function, the `fn` line carries `sum=<checksum>` of the function's text: names, operators and the kind of all other tokens (numbers may
change, as `__LINE__` does with every edit above). A function with another checksum is compiled without the profile, and a run drops what the
file holds of the old one. A line without `sum` (a prediction) is believed.

A loop's exit branch needs no record of its own: it is taken `entries` times (less the exits through
`break`, `return` and `goto`) and not taken `iters` times.

**Key.** Nothing in the key depends on how the code was compiled:

* `<file>`: base name of the translation unit's source file as given to gpucc. A function that comes from
  a header is filed under each `.c` file that includes it. `*` in a hints file matches every file.
* `<function>`: the function whose source text contains the site. For a body that was inlined that is the
  callee, so all inlined copies of a helper and its out-of-line copy add into one record.
* `+<line>`: the line of the keyword, counted in **lines that have code on them** from the line of the
  function's opening brace (`+0`), in the preprocessed text. So `+3` is the third non-empty line below
  the brace once comments, directives and inactive `#if` blocks are gone. Why not the file's line number:
  the code generator does not get one (the token stream holds byte offsets into the preprocessed text
  only, which carries no line markers), and the preprocessor adds an empty line of its own about every
  512 bytes of input, so counting all lines would make keys depend on unrelated edits. A position relative
  to the function also survives edits elsewhere in the file. A macro that expands to several loops or
  `if`s puts them all on the line of its use. `scripts/hints/hints.py sites` lists the sites of a program
  with the text of their lines.
* `.<seq>`: how many keywords of the same kind (`if`; or `for`, `while`, `do`, including the `while` that
  closes a `do`) stand before this one on the same line of preprocessed text. Usually 0, and `+12`
  means `+12.0`.

**Source of a record.** `src=measured` (the default) or `src=predicted`; a prediction can carry
`conf=<0..1>`. Counts in predictions are estimates for one typical run; what matters is their order of
magnitude and their ratios (trip count, branch bias, which functions dominate).

**Merging.** Lines with the same key and the same `src` add up: running the instrumented program again
adds to the file, and `cat a.prof b.prof` is a valid profile. The run-time writer rewrites only measured
`fn` / `loop` / `if` lines; every other line is kept as it is.

**The `[unverified]` section.** Everything from a line `[unverified]` to the end of the file (or to
another `[section]` line) is a claim that nobody has checked and that would make a program wrong if it
were believed: "these two pointers do not overlap", "this value is never zero", "this loop runs at
least once". The compiler must never use such a line as a fact. It may use one only to decide where a
fast path guarded by a run-time check is worth generating. **Today the compiler skips the section
entirely** (`prof_load` in `src/prof.hpp`); the format is fixed now so that hint writers can already
record such claims. Lines there start with the claim's name (`noalias`, `nonzero`, `min-trip`), then the
same `<file> <function> +<line>` key, then free `name=value` fields.

## `-fprofile`: how the counters get in

* A counter is one new IR op, `IR_PROF_INC`, encoded as `add qword [rip + counter], 1` (8 bytes). It
  reads and writes no register and no frame slot and overwrites EFLAGS. The code generator plants it
  only at the start of a statement or of a branch arm, where no flags are live, and the dataflow
  optimizer knows it as "defines EFLAGS, not removable" (`o2_du`).
* Where: function entry after the prologue (also at the start of every inlined body, for the callee);
  before a loop (`entries`) and at the start of its body (`iters`); before an `if` condition
  (`reached`) and at the start of the true arm (`taken`). An `if` whose condition is a compile-time
  constant has no counter.
* Each site owns a 48-byte record in the object's `.data` (`ProfSiteRec` in `src/gpu_prof.cuh`): two
  magic words, a key of the function, line, kind, sequence number, and the two counters. Each function
  compiled on its own adds one `ProfFnRec` with the file and function name. Code-generator threads
  allocate records with the existing atomic `.data` allocator, so no counter numbering has to be agreed
  between the threads that compile a file in parallel, and the object needs no new section, symbol,
  relocation type or constructor.
* The run-time support is one C file, `src/rt/gpucc_prof_rt.c`, compiled by the system compiler. `gpucc
  -fprofile ... -o prog` adds it to the link; a build that links by itself adds `$(gpucc
  --print-prof-rt)`. When the program ends it scans `__data_start .. _edata` for the magic words, adds
  the counts to the file and rewrites it under a file lock.
* An instrumented object is not reproducible byte for byte (the order of the records depends on thread
  timing) and is never folded with an identical function of another file.

Limits: counters are not atomic (threads may lose counts); a forked child starts with its parent's
counts; only the main executable is scanned; a program that ends through `_exit`, `abort` or a signal
writes nothing; the opt-in lean parser (`GPUCC_ENABLE_LEAN`) plants no counters; with `-mcmodel=kernel`
there is no run-time support.

## `-fprofile-use=<file>`: what reads the profile

The driver reads the file once (`src/prof.hpp`), ranks the records and gives every translation unit a
table of 16-byte entries sorted by a hash of (function name, kind, line, seq), holding only the lines of
its own file. The code generator finds a site's entry by binary search (`prof_find`).

Ranking ("heat"): functions by everything counted inside them (entries + loop iterations + ifs reached),
loops by iterations, ifs by times reached. Within each kind the largest records that together make up
90 % of the total are **hot**, up to 99 % **warm**, the rest **cold**; a count of zero is **never**. A
site without a line in the file is unknown and compiled as without a profile.

A prediction is used only when it is confident enough: "hot or warm" from `conf` 0.3 on (being wrong
costs code size), "cold or never" from 0.9 on (`GPUCC_PGO_COLD_CONF`; being wrong costs speed).

### Consumers

Each has its own bit in the mask `GPUCC_PGO` (default 31; `GPUCC_PGO=0` reads the file and changes
nothing). The thresholds are fields of the target table ([target.md](target.md)), named in the last
column; the variables in the third column override them.

| Bit | Consumer | Knobs and defaults | Target-table field |
|---|---|---|---|
| 1 | **Inlining by heat** | `GPUCC_PGO_INLINE_TOKS=384`, `GPUCC_PGO_INLINE_BUDGET=8192`, `GPUCC_PGO_INLINE_WORK=64`, `GPUCC_PGO_HEAVY=0`, `GPUCC_PGO_COLD_TOKS=0` | `inline_hot_max_toks`, `inline_hot_budget`, `inline_short_call`, `inline_heavy_call`, `inline_cold_max_toks` |
| 2 | **Alignment of hot loop heads** (acts in functions that get no loop alignment from the target: all of them for `generic`, those over `loop_align_max_ops` for `znver4`) | `GPUCC_PGO_LOOP_ALIGN=16`, `GPUCC_PGO_ALIGN_MIN_TRIP=4` | `hot_loop_align`, `loop_align_min_trip` |
| 4 | **Biased `if`s stay branches** | `GPUCC_PGO_BIAS=95` (percent) | `cmov_max_ops` decides what may become a conditional move; `branch_bias_keep` |
| 8 | **The order of the blocks** by measured odds | `GPUCC_BLOCKORDER` | |
| 16 | **Registers** by measured frequencies | | |
| 32 | the same, with the three other rules of [vregs.md](vregs.md), section 13 (off) | | |

**Inlining by heat** (classification in `k_classify_trivial`, call sites in `try_gen_call_inline`; see
[inlining.md](inlining.md) for the rules without a profile):

* a function that ranks hot or warm, and whose calls are short (at most `GPUCC_PGO_INLINE_WORK` counted
  events per call), may be inlined up to `GPUCC_PGO_INLINE_TOKS` tokens, loops included, into callers that
  are hot or warm; such callers get the budget `min(GPUCC_PGO_INLINE_BUDGET, 256 + 7 x own tokens)` and are
  not held to the "only inside a loop" limit;
* nothing that a plain compile inlines is refused because of the profile. In particular a function with one call place in its file
  goes into its caller whether the profile calls it hot, cold or never run.

Two rules that inline less were the default until 2027-01-01 and are now off, since a later run on other data paid for them (the
train/test table below was made with them): `GPUCC_PGO_COLD_TOKS=24` lets a cold or never-run function be inlined, and inline others,
only up to that many tokens, which makes the code smaller (SQLite -10%, Lua -10%); `GPUCC_PGO_HEAVY=1024` never inlines a
function whose calls each do that many counted events.

**Alignment**: the code generator puts a two-bit alignment code on the IR op of a hot loop's back edge
(`IrOp.flags` bits 6-7); `lower_x86_warp` pads the target of such a jump with multi-byte NOPs. The padding
is counted from the function start, which is 16-byte aligned, so only 16 is a true alignment today; 32
and 64 need function starts aligned that far (`GPUCC_FUNC_ALIGN` of branch `autotune`). Merging with that
branch: both change the same three places of `lower_x86_warp` and both use "`ir_pos[i] != 0` marks a loop
head". Keep one mark pass that stores the alignment in `ir_pos[target]` (theirs for every backward jump
when `GPUCC_LOOP_ALIGN` is set, this one for flagged jumps), one condition `n < 128 || la || pgo_al`, and
one padding computation that also applies their `GPUCC_FUNC_PAD` bias.

**Biased ifs**: the `if`'s conditional jump gets flag bit 6 when the profile says the `if` is warm or hot
and goes one way in at least `GPUCC_PGO_BIAS` percent of its runs; `o2_ifconv_chunk` then leaves it a
branch. The same goes for the operands of `&&` and `||` and for `?:`.

**The order of the blocks** (`src/gpu_ir_blockorder.cuh`, [gaps.md](gaps.md)). Every conditional jump the code generator makes from a condition gets
its measured odds in the `r2` field of its IR op, 128 + 10 ln(p / (1 - p)) in one byte; the entries of a jump table get the weight of their case. The
field is free in a jump, so the optimizer carries it along without knowing of it; the three places that turn a jump round turn it round as
well, and a jump that an optimization makes up has none. The stage for the order of the blocks then uses the measured odds where it has them
and its guess elsewhere. With measured odds it also
* works out how often each loop goes round instead of assuming 8 times;
* puts blocks that run in less than 2% of the calls behind the function and never into one line with those that run;
* lets the conditional jump go the likely way where neither way out follows at once;
* takes functions with named objects in operands (`IR_RIPMEM`), which the stage leaves alone in a plain compile.

**Registers** (`VR_MEAS` in `src/gpu_ir_vreg.cuh`, [vregs.md](vregs.md)). What a value is worth a register for is counted with the frequencies of the blocks. Those from guessed
odds are off in a plain compile, as they made some programs slower; in a function whose jumps carry measured odds they are on, without the limit of 8 rounds for a loop.
Instructions against bit 8 alone: SQLite -1.8%, zstd -1.1%, Lua -0.5%; of 16 other programs 11 gain (SPASS from -5.5 to -14.2% against a plain compile, Pathfinder -5.3 to -8.4%,
yacr2 +0.7 to -1.3%) and none loses more than 0.1%. Bit 32 adds nothing on top (0.0% in the mean).
Left: entries of a jump table count alike here; and a loop with a rare arm full of values of its own still gives those values registers that the loop could use
(tried with eight accumulators in the loop and four in an arm that never ran: the loop's stayed in memory, whatever the frequencies said).

## Predictions from a language model: `scripts/hints/`

`hints.py` is the front end; it only writes and reads files, so the "model" can be a person, an agent
reading the prompt files, or (with `ask --endpoint`) any OpenAI-compatible chat server.

1. `hints.py sites PROG` takes the text gpucc itself compiles (its preprocessed-text dump), finds every
   function, loop and `if`, their nesting and the calls between functions. Keys therefore agree with the
   compiler by construction: of the 534 predicted loops and ifs for the five programs, every one that
   lies in a function the build compiled has its counter in the measured profile (the others sit in
   copies of header functions in files that never call them).
2. `hints.py prompts PROG --workload "..." --entry f,g` writes an overview prompt (the 150 functions a
   static ranking puts first: loop nests, and heat flowing down the call graph from the workload's entry
   functions) and, once the overview is answered, one prompt per function: first the ones the model asked
   to see (`show ...`), then by expected work.
3. The model answers with local quantities: calls per function, trip count per loop, probability per
   `if`, `cold` lists; `hints.py merge` checks every line against the site list, drops what does not
   match, and multiplies the quantities along the nesting into the counts of the file format.

`scripts/hints/work/*/` holds the prompts and replies for the five benchmark programs; the replies were
written by Claude from the prompts alone before any instrumented run (commit 10d543d precedes the first
measured profile), and `scripts/hints/predicted/*.hints` are the merged files.

`score.py HINTS MEASURED` grades them (`--list` prints the measured top-N next to the prediction):

| Program | Hint lines | Measured weight in functions / loops the hints rank hot or warm | Recall of measured top 20 functions / loops | Precision of predicted hot or warm functions / loops | Predicted never-run that ran (share of weight) | Trip count: median ratio, within 2x | Calls: median ratio, within 10x | If bias: same class |
|---|---|---|---|---|---|---|---|---|
| zlib | 372 | 0.99 / 0.99 | 0.25 / 0.35 | 1.00 / 1.00 | 1 (0.00 %) | 1.14x, 83 % of 52 | 1.00x, 100 % of 51 | 83 % of 60 |
| Lua | 133 | 0.96 / 1.00 | 0.10 / 0.05 | 1.00 / 0.25 | 6 (0.00 %) | 1.33x, 75 % of 12 | 1.38x, 98 % of 58 | 85 % of 13 |
| zstd | 5909 | 0.32 / 0.55 | 0.20 / 0.20 | 0.08 / 0.06 | 205 (38 %) | 1.16x, 59 % of 17 | 1.00x, 77 % of 78 | 72 % of 36 |
| mbedTLS | 2996 | 0.98 / 0.96 | 0.25 (of 8) / 1.00 | 1.00 / 1.00 | 0 | 1.00x, 100 % of 22 | 1.00x, 88 % of 8 | 100 % of 2 |
| SQLite | 273 | 0.63 / 0.64 | 0.75 / 0.65 | 0.85 / 0.86 | 5 (0.65 %) | 1.20x, 79 % of 24 | 1.00x, 90 % of 112 | 90 % of 72 |

How to read it: where one or two functions hold nearly all the work (zlib, Lua, mbedTLS) the hints find
them, so the weight covered is high while the recall of a top-20 list is low: places 5 to 20 of those
lists hold a fraction of a percent and the hints rank them cold. zstd is the miss: the model assumed the
test data repeats with a long period, so that each 128 KB block would be one long match, when in fact it
is 2,000 short ones; every per-sequence function and loop was predicted three orders of magnitude too
cold, and 38 % of the measured work sits in functions the hints called never-run. Since "cold" claims
below 0.9 confidence are not used, that error cost nothing in the build.

## Results of 2027-01-02: the order of the blocks

Cycles and instructions against a plain compile, lowest of three to five runs, the first four programs at two link positions (mean); two builds of the same code
differ by 1 to 3% on this machine, single runs by far more. "Other": the profile comes from another input than the one
measured. "Same": there is no second input, or it was used on purpose.

| | profile | cycles | instructions | taken jumps |
|---|---|---:|---:|---:|
| SQLite, bulk inserts | other (indexes, joins, updates) | -11.2% | -5.0% | -25% |
| SQLite, bulk inserts | same | -11.9% | -5.2% | -27% |
| Lua, sorting, strings, metatables | other (`fib`) | -2.6% | +0.3% | -2% |
| Lua, sorting, strings, metatables | same | -24.9% | -16.8% | -45% |
| zstd, other data and levels | other | -4.7% | -0.2% | -6% |
| zstd, other data and levels | same | -7.5% | -2.7% | -40% |
| mbedTLS | other | 0.0% | 0.0% | +2% |
| kmeans, x264, particlefilter, lud | other | -7.0, -5.2, -0.1, (+5.7)% | -0.2, -1.1, +1.9, 0.0% | -15, -32, +9, 0% |
| siod, obsequi, typeset, espresso, bc, SPASS | same | -14.7, -2.8, -0.3, +0.2, (+3.6), (+5.9)% | -0.8, -7.9, -1.0, -0.6, -3.1, -5.7% | -20, -27, -23, -9, -24, -44% |

Figures in brackets were taken beside other jobs and not repeated alone; lud's code runs the same instructions and the same jumps. In SQLite the order of the
blocks alone is worth about 9 of the 12 points (misses of the instruction cache -31%); the rest is inlining by heat, as is most of Lua.

With registers by frequency as well, on dev of 2027-01-02 00:33 (five runs, nothing else measured meanwhile, two link positions; the same binary read up to 25% too slow for a
minute at a time, so a single odd figure means nothing): SQLite instructions -7.2% and cycles -12% with the profile of the other workload, -7.4% and -12% with its own; Lua +0.2%
and -4%, -17.2% and -26%; zstd -0.3% and -3%, +1.6% and -3% (at the second position the plain build was slow).

The counters of the conditions made the instrumented program slower: cycles 2.2 times a plain build for SQLite, 1.9 for Lua, 3.0 for zstd (it was 1.04 to 1.37 without them).
Most of it could go: the count in front of a condition can be derived from others, and a counter in an inner loop kept in a register.

## Results of 2026-12 (before the order of the blocks)

RX 7900 XTX, Ryzen 9 8945HX, runs pinned to one core under the machine-wide timing lock, minimum of
five runs, variants interleaved (`scripts/profile/pgo_bench.py`). Other jobs were running on the
machine; two builds of identical code differed by up to 5 % in these runs, so nothing below 10 % is a
finding. Output was identical to the default build in every cell.

**Instrumented build (`-fprofile`)**: run time and `.text` against the default build.

| | zlib | Lua | zstd | mbedTLS | SQLite | loop kernels |
|---|---|---|---|---|---|---|
| run time | 1.11x | 1.04x | 1.37x | 1.04x | 1.28x | 1.26x |
| `.text` | +25 % | +17 % | +35 % | +21 % | +26 % | +10 % |

Compiling `sqlite3.c` (cold process, wall): 0.42 s plain, 0.55 s with `-fprofile`, 0.57 s with
`-fprofile-use`.

**`-fprofile-use`, same workload as the profile** (run time / `.text`, both relative to default):

| | zlib | Lua | zstd | mbedTLS | SQLite | loop kernels |
|---|---|---|---|---|---|---|
| inlining alone (bit 1) | 1.01 / -3 % | 0.98 / -16 % | 1.01 / -10 % | 0.97 / -2 % | 0.94 / -12 % | 0.64 / -30 % |
| inlining, cold rule off | 1.00 / 0 % | 1.00 / 0 % | 1.02 / +1 % | 0.99 / 0 % | 0.99 / +23 % | 0.61 / +1 % |
| alignment alone (bit 2) | 0.97 / 0 % | 0.96 / 0 % | 0.99 / 0 % | 1.01 / 0 % | 1.00 / 0 % | 0.97 / 0 % |
| biased ifs alone (bit 4) | 0.98 / 0 % | 0.95 / 0 % | 1.00 / 0 % | 1.01 / 0 % | 1.01 / 0 % | 0.98 / 0 % |
| all three (the default) | 0.99 / -3 % | 0.98 / -16 % | 1.00 / -10 % | 0.98 / -2 % | 0.95 / -12 % | 0.63 / -30 % |
| predicted hints only | 1.00 / 0 % | 0.99 / 0 % | 1.01 / 0 % | 1.00 / -2 % | 0.98 / +7 % | (none written) |

The alignment and biased-if rows were measured on the build before the short-call and heavy-callee
rules; those rules do not touch the two consumers. In the Lua column both rows show 4 to 5 % although
`.text` has the size of the default build's (Lua's one hot loop averages under four iterations per
entry, so nothing is aligned): that is the noise.

What holds up: the loop kernels (`tests/hip/loops.c`) run 36 to 40 % faster, because the profile shows
that each call of a kernel is a whole loop, and the heavy-callee rule then keeps the twelve kernels out
of `main`, where the default inliner puts them. Per kernel that ranges from 3.9x faster (`dot_f64`) to
2.0x slower (`nbody_f64`): the same loop gets a different register assignment inside a large function.
SQLite came out 5 to 6 % faster in three separate runs, with 12 % less code; that is at the edge of the
noise. Nothing else moved.

**Train/test**: the profile comes from the training workload, the time from a different one (zlib and
zstd: other data and other levels; Lua: sorting, strings, metatables, coroutines instead of `fib`;
mbedTLS: SHA-512, chunked SHA-256 and AES-CBC instead of one SHA-256; SQLite: indexes, joins, updates
instead of bulk inserts). "Own profile" is the same compiler given the test workload's profile.

| run time on the test workload | zlib | Lua | zstd | mbedTLS | SQLite |
|---|---|---|---|---|---|
| training profile | 1.00 | 1.02 | **1.10** | 0.92 | 0.88 |
| training profile, cold rule off | 0.99 | 1.00 | 0.96 | 0.97 | 0.91 |
| predicted hints | 0.99 | 0.99 | 0.98 | 0.91 | 0.97 |
| own profile | 0.97 | **0.83** | 0.93 | 0.89 | 0.92 |
| own profile, cold rule off | 0.99 | **0.82** | 0.98 | 0.88 | 0.96 |

Beyond the noise: Lua with a profile of the workload it then runs is 17 to 18 % faster (which of the
inlining rules does it was not taken apart); the `fib` profile tells the compiler nothing about that
workload and gains nothing. zstd with the training profile is 10 % slower on the other input: the match
finders that input uses never ran in training, and the cold rule took their helper inlining away. At
the threshold, 8 to 12 %: SQLite and mbedTLS, with either profile. With the cold rule off no cell is
slower than the default by more than the noise.

**After merging the rest of `hip-port`** (commit aec705f: tidy, correctness, autotune, gpu-offload). The
tables above were measured on the base this branch started from (569a70f). Since then the default
compiler stopped inlining helpers that contain loops, which is what the heavy-callee rule did for the
loop kernels, so that gain is now in the default and the profile adds nothing there. One run of five
repetitions on the merged compiler, fresh profiles, default knobs (run time / `.text` against default):

| | zlib | Lua | zstd | mbedTLS | SQLite | loop kernels |
|---|---|---|---|---|---|---|
| `-fprofile` (instrumented) | 1.11 / +26 % | 1.13 / +17 % | 1.30 / +36 % | 1.07 / +22 % | 1.31 / +26 % | 1.84 / +10 % |
| `-fprofile-use`, measured profile | 0.95 / -2 % | 0.92 / -12 % | 0.94 / -9 % | 0.95 / -1 % | 0.97 / -7 % | 1.01 / -32 % |
| the same, cold rule off | 1.00 / 0 % | 0.98 / 0 % | 0.95 / +1 % | 0.95 / 0 % | 0.95 / +24 % | 0.97 / 0 % |
| predicted hints only | 1.01 / 0 % | 0.98 / 0 % | 1.00 / 0 % | 0.96 / -1 % | 0.96 / +7 % | (none written) |

Every program is 3 to 8 % faster with its measured profile and none is slower, but no single figure
clears the 10 % that the noise demands. The train/test table was not measured again on the merged
compiler.

## Should a plain compile use a profile by itself?

It does not: without one of the two options nothing is written, read or looked for. Whether `gpucc x.c` should pick up a `gpucc.prof` that lies
beside its output is for the user of this project to decide. What it would take:

* **Reading.** One line in the driver: set `prof_use_auto` when the file exists, and stay silent when it does not. A cost of one `stat` per output directory.
* **Writing** without a second compile would need counters in every plain program. They cost a factor of 2 to 3, so that part is out; sampling the running program
  (`perf`, with the branch records of Zen 4) has no cost worth mentioning but needs rights that not every machine gives and a map from addresses back to conditions.
  So somebody has to ask for the instrumented build once in any case.

What could go wrong:

* **Builds stop being reproducible.** The same source, compiler and options give other code depending on a file that is in no command line and in no dependency
  list. Two machines build different binaries; a distribution cannot verify its packages; `ccache` and `make` do not see the file and hand out stale objects.
* **Errors that come and go.** A program with undefined behaviour, or a fault in the compiler, shows itself with one profile and not with another, and a report "fails
  with gpucc x.c" can no longer be repeated by somebody else without the file.
* **A profile of the wrong run.** A test run with errors injected, or of one rare mode, stays in the directory and shapes every later build. Counts add up over runs, so it does not fade.
* **Trust.** Whoever can write to the output directory shapes the code. Counts cannot make the code wrong, only slow: every order of the blocks and every choice of inlining is correct.

A middle way would be an environment variable, `GPUCC_PROFILE=auto`, that a user sets once for himself: nothing changes for others, and a build that must be reproducible clears
it. If a plain compile did pick the file up, it should say so in one line each time, and `-fno-profile-use` and `SOURCE_DATE_EPOCH` in the environment should both turn it off.

## Limits and open ends

* Keys are positions in preprocessed text, not file lines (see above).
* A function that is inlined has one set of counts for all its copies.
* A loop inlined by heat can cost: zstd with its own profile runs 1.6% more instructions than a plain build, from bit 1 alone.
* The stage that moves the saving of registers behind early exits (`gpu_ir_shrink.cuh`) still goes by its guess of what is rare; it runs in front of the order of the blocks and could
  read the same odds.
* On the base this branch started from, `gpucc` only warned when the IR arena overflowed and exited 0
  with an incomplete object; the profile's larger inlining budget ran into that before it was capped
  at the growth the arena is sized for. `hip-port` has since made a function that does not fit an error.
* Thresholds are read with `getenv` in the compiling process: a resident daemon uses its own environment,
  not the client's.
* Not consumed yet: loop trip counts (unrolling, choosing between a counted loop and a pointer loop),
  call counts per call site (only per callee), the `[unverified]` section.
* Not measured: programs with threads or `fork`, `-mcmodel=kernel` builds, the lean parser, a profile
  merged from several workloads, predictions from a model other than Claude.
