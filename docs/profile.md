# Profiles and hints: `-fprofile`, `-fprofile-use=<file>`

gpucc compiles a program in a fraction of a second, so "compile, run, see what was hot, compile again
with better choices" costs almost nothing. This is the optional layer that does it. Without either
option the compiler's output is unchanged, byte for byte.

    gpucc -fprofile prog.c -o prog.inst        # counters at functions, loops and ifs
    ./prog.inst typical-input                  # writes ./gpucc.prof when it ends (GPUCC_PROFILE_FILE=<path>)
    gpucc -fprofile-use=gpucc.prof prog.c -o prog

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

Consumers, each with its own switch in the mask `GPUCC_PGO` (default: all that are listed as on):

| Bit | Consumer | Knobs (environment for now) | Target-table field it should become |
|---|---|---|---|
| 1 | Inlining limits by heat | `GPUCC_PGO_INLINE_TOKS`, `GPUCC_PGO_INLINE_BUDGET` | `inline_hot_max_toks`, `inline_hot_budget` (new) |
| 2 | Alignment of hot loop heads | `GPUCC_PGO_LOOP_ALIGN`, `GPUCC_PGO_ALIGN_MIN_TRIP` | `loop_align`, `loop_align_min_trip` (new) |
| 4 | Branch layout / conditional move by bias | | `cmov_max_ops`, `branch_bias_cmov` (new) |

See the sections below for what each does and what it measured.
