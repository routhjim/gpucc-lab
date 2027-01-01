# scripts/llmrw: an LLM pre-compile step for the loop recognisers

gpucc has two cheap recognisers that turn certain loop shapes into fast code: the loop vectoriser
(`-fvectorize`, docs/vectorize.md) and the matrix-multiply offload (`-fgpu-offload`,
docs/gpu-offload.md). Both match the text of a loop and reject anything slightly off-pattern.
This tool asks a language model to rewrite rejected loops into accepted forms, **offline**, and
keeps only what it can verify. The model proposes; the recognisers, two compilers, the sanitizers
and a fuzz harness decide. docs/llm-rewrite.md has the experiment and its results.

    llmrw.py inventory UNITS.json [unit ...]     every loop: accepted by a recogniser, or why not
    llmrw.py prompts   UNITS.json [unit ...]     one prompt per function with a rejected innermost loop
    llmrw.py ask       UNITS.json --endpoint http://host:port/v1 --model NAME     (optional)
    llmrw.py check     UNITS.json [unit ...]     verify the replies, write <source>.gpucc-hints
    llmrw.py apply     SRC --hints FILE [--reassoc] [-o OUT]     the rewritten source
    llmrw.py cc        [--hints-dir DIR] -- <gpucc arguments>    compile with rewrites applied
    bench.py           UNITS.json [unit ...] --out bench.json    speed with and without the rewrites
    selfcheck.py       UNITS.json [unit ...] --out self.json     the same checks on the ORIGINAL sources, vectoriser on
    report.py          UNITS.json --bench bench.json             the tables of docs/llm-rewrite.md

Nothing here touches the network except `ask`, which posts each prompt to the OpenAI-compatible
endpoint you name. Without `ask`, whoever answers (a person, an agent reading the files) writes the
reply files by hand.

`llmgk.py` is the sibling for loop nests that need a GPU kernel of their own: the model writes
the kernel, `llmgk.py check` verifies it against the original nest, and `gpucc -fgpu-kernels=`
uses what passed (docs/llm-gpu-kernels.md; `gk/`, `gkbench.py`, `gkreport.py`, `examples-gpu/`).

## Files

| file | what |
|---|---|
| `recog.cpp` | both recognisers as one host program (no GPU): preprocessed C in, one line per loop out. Built on first use with `$HOSTCXX` |
| `ctext.py` | functions and loops of a C file found without a parser; the function hash |
| `catalogue.md`, `system.txt` | the prompt: goal, numbered procedure, table from rejection reason to fix, accepted forms, reply template, six worked examples; and the system message |
| `worked/` | the small functions of the worked examples (not from any benchmark), verified with `check` like any other unit |
| `llmrw.py` | the commands above |
| `bench.py`, `report.py` | measurements and tables |
| `selfcheck.py` | what the vectoriser does with every innermost loop of the units as written (vector, vector with the reassociation switch, scalar with promoted elements, rejected and why), and the experiment's checks applied to gpucc's own code for them: program output on every input against gcc, and the function-level fuzz with overlapping pointers, bit-exact, gpucc's arrays lying against inaccessible pages |
| `examples/units.json` | the units of the experiment, written by `examples/make_units.py` |
| `examples/<unit>/` | `inventory.json`, `prompts/`, `replies/` (with a `.verdict` next to each reply), `check.json`, the sidecar |
| `examples/controls/` | deliberately wrong replies that `check` must reject |

## A unit

One C file to look at, plus what is needed to build and run the program it belongs to:

| field | meaning |
|---|---|
| `name` | also the directory of its files |
| `root`, `src`, `others` | directory under the benchmarks root (`@repo`: this repository), the file, the program's other sources |
| `flags`, `std`, `libs`, `stubs` | preprocessor flags, language flags for gcc, link arguments, helper C files of scripts/suites |
| `focus`, `skip` | functions to prompt for (default: every function with a rejected innermost loop), functions to leave out |
| `inputs` | list of `{name, flags, args, sanitize, timeout, fuzz}`: every input is a build (its `flags`) and a run (its `args`); `sanitize: false` skips the sanitizer run (large inputs); `fuzz: true` marks the build whose macros the fuzz harness sees |
| `rundir`, `links`, `copy`, `args` | how to lay out the run directory |
| `ignore`, `strip` | output lines to drop (timing lines), a pattern to delete from the output (a timing column) |

## The reply

    function: kernel_atax
    verdict: rewrite                  # or: none
    kinds: local-accumulator
    guard: DISJOINT(tmp, m, A, m) && DISJOINT(tmp, m, x, n)
    fact: noalias tmp A, tmp x: ... | needed: yes | covered: guard
    fuzz: m = rnd(0, M); n = rnd(0, N); A = arr(double, M * N); x = arr(double, N); ...
    note: ...
    code:
    <the complete rewritten function>

`catalogue.md` explains each key to the model. What the tool does with them:

- **guard**: the function is emitted three times: the original under the name `f__llmrw_orig`, the
  rewrite as `f__llmrw_fast`, and `f` itself as `if (guards) return f__llmrw_fast(args); return
  f__llmrw_orig(args);`. `DISJOINT(p, n, q, k)` expands to an address-range test.
- **fact**: a fact marked `needed: yes` must be `covered: guard` (and a guard must exist) or
  `covered: recogniser-guard` (the vectoriser's own run-time overlap test); otherwise the reply is
  rejected before anything is compiled. Facts go to the `[unverified]` section of the sidecar.
- **fp-reassoc** is not a key: the tool works it out. If the loops gained are accepted only with
  `-fvectorize-fp-reassoc`, the entry is marked `fp-reassoc=yes` and `apply` uses it only when that
  switch is on.

## The checks, in order

1. **parse**: the keys, the code ends with a definition of the same function.
2. **unguarded-fact**: see above.
3. **compile**: gcc accepts the patched file (implicit declarations and pointer-type mismatches
   are errors unless the original file already has them).
4. **recogniser**: more innermost loops are accepted than before. The reasons for the loops still
   rejected go into the retry prompt.
5. **diff-gcc, diff-gpucc**: for every input of the unit, the original and the patched program are
   built with gcc -O1 and with gpucc -fvectorize and must produce identical output (stdout, stderr,
   files written). For an fp-reassoc entry a third build with `-fvectorize-fp-reassoc` must agree
   to a relative 1e-9 plus one unit of the last digit the program prints.
6. **sanitizer**: both under `-fsanitize=address,undefined` on every input not marked
   `sanitize: false`. An input on which the *original* fails (crash, sanitizer report, gcc and
   gpucc disagreeing) is dropped and named in the verdict.
7. **fuzz** (when the reply has a `fuzz:` line): the function alone, original against rewrite, on
   1000 random argument sets, plain and under the sanitizers. Pointer arguments point into one
   arena; in roughly four trials of ten two of them share a start or overlap partly, on purpose.
   Return value and the whole arena must be bit-identical. If the sanitizer stops in the original
   function, the verdict says the fuzz arguments are outside what the original defines
   (`fuzz-spec`), not that the rewrite is wrong.
   The program's other files are linked with their `main` renamed, and an old `-std` (gnu89) is raised
   for the harness text only (`-fgnu89-inline` keeps the source's inline rules).

A rejected reply gets `prompts/<fn>.retryN.txt` (the prompt plus the rejection); up to three
attempts are read. The number of the accepted attempt is stored.

## The sidecar

`<source>.gpucc-hints`, in the profile format of docs/profile.md (branch `profiler`) with one new
section:

    gpucc-profile 1
    [rewrites]
    rewrite atax.c kernel_atax key=7ccfc3fcecfd59507ead kinds=local-accumulator fp-reassoc=yes attempts=1 guards=1 lines=51 src=predicted checks=recog,diff-gcc,diff-gpucc,asan-ubsan,fuzz
    guard atax.c kernel_atax DISJOINT(tmp, m, A, m) && DISJOINT(tmp, m, x, n)
    | static
    | void kernel_atax__llmrw_orig(int m, int n,
    | ...
    [unverified]
    noalias atax.c kernel_atax +0 needed=yes covered=guard src=predicted # ...

`key` is a hash of the original function's text (comments removed, white space collapsed) as it
stands in the source file. `apply` replaces a function only when its current text has that hash;
otherwise the entry is stale and skipped with a message. The `guard` line is a record of what the
replacement text already contains. `prof_load` of the profiler branch ignores record words it does
not know, so a file with a `[rewrites]` section still loads as a profile.

## Environment

`GPUCC` (default `build-hip/gpucc`), `GCC` (`gcc`), `SAN_CC` (a gcc that has the sanitizer
libraries; default `GCC`), `HOSTCXX` (C++17 compiler for `recog.cpp`; default `c++`),
`GPUCC_BENCH` (benchmarks root; default `<repo>/benchmarks`), `LLMRW_TMP` (scratch directory),
`LLMRW_BASELINE_CACHE` (directory keeping the original programs' outputs between `check` runs), `GPUCC_GPU_LOCK` (lock file held around every gpucc process), and for `bench.py`: `BENCH_MARCH` (also gcc -O3 -march=<this>), `BENCH_ONLY_BASE=1` (gcc and the original source only), `BENCH_NO_PROF=1`, `CNT`,
`BENCH_CPU`, `ROUNDS`, `LARGE_LIMIT`, `GPUCC_TIMING_LOCK`.

## Limits

- A function that a macro generates (x264's `PIXEL_SAD_C`) has no text in the file to replace:
  inventoried, never prompted.
- One function per prompt. A rewrite that needs a change in a caller or in a data layout
  (array of structs to struct of arrays) is out of reach.
- Guards are function-level and over parameters only. A fact about a local pointer needs an `if`
  written by the model inside the function (legal, and checked like everything else).
- The fuzz harness covers scalars and pointers to arithmetic types; functions taking structs or
  reading globals are checked by the program runs only.
- `apply` works on the source as written, so one sidecar serves every `-D` configuration; the
  price is that the hash does not see a macro whose definition changed in a header.

# Branchy code: rewrites of hot functions, accepted by instruction count

A second mode for code the recognisers never see (compressors, interpreters, parsers). There is no
recogniser to satisfy; the model applies at source level what an optimising compiler does with
alias analysis and inlining, and a reply is accepted when it is correct everywhere **and** the
program executes at least 0.5% fewer instructions. docs/llm-rewrite-branchy.md has the experiment.

    llmrw.py bhot     PROGRAMS.json [program ...]   profile the gpucc build on its benchmark input
    llmrw.py bprompts PROGRAMS.json [program ...]   one prompt per target function
    llmrw.py bask     PROGRAMS.json --endpoint URL --model NAME            (optional)
    llmrw.py bcheck   PROGRAMS.json [program ...] [--only FN,FN] [--force]
    llmrw.py bbench   PROGRAMS.json [program ...]   all accepted rewrites together, gpucc and gcc -O3
    llmrw.py breport  PROGRAMS.json                 the tables of the document

| file | what |
|---|---|
| `branchy.py` | the commands above |
| `catalogue-branchy.md` | the fixed part of every prompt: rules, what gpucc does and does not do, the six kinds, the reply format |
| `examples-branchy/programs.json` | the programs, written by `make_programs.py` from `targets.json` |
| `examples-branchy/harness/`, `inputs/`, `inputs_gen.py` | round-trip harnesses with generated data (zlib, zstd, SHA-256), Lua and SQL scripts, generators for the large inputs |
| `examples-branchy/setup_db.py` | configures xz and x264 in the scratch directory and records their compile commands |
| `examples-branchy/<program>/` | `profile.json`, `prompts/`, `replies/` with a `.verdict` each, `check.json`, one sidecar per source file |
| `examples-branchy/controls/` | deliberately wrong replies that `bcheck` must reject |
| `examples-branchy/drivers/` | fuzz drivers (one so far: zlib's `slide_hash`) |

## A program

| field | meaning |
|---|---|
| `name`, `root` | name (also the directory of its files); source directory under the benchmarks root |
| `files`, `exclude`, `exclude_dirs` | globs of the C files, relative to `root`; or `db`: a compile database in the scratch directory (`[{src, cwd, flags}]`) |
| `flags`, `gcc_flags`, `gpucc_flags`, `libs`, `force_gcc` | preprocessor flags (`@root`), extra flags per compiler, link arguments, files gpucc cannot compile |
| `harness` | a C file with `main()`, compiled by gcc -O2 in every build |
| `inputs` | `[{name, args | steps, stdin, bench, sanitize, timeout, count}]`: a step is `{args, stdin, stdout}`; `@in` = generated inputs, `@inputs` = stored ones, `@run` = the run directory, `@repo`; `bench: true` marks the benchmark input; `sanitize: false` skips the sanitizer run |
| `gen` | function of `inputs_gen.py` that writes the generated inputs |
| `targets` | `[{file, fn, symptom, driver}]`: the functions to prompt for; `driver`: a hand-written fuzz driver for a function that needs set-up |
| `local` | keep prompts, replies and sidecars in the scratch directory (sources that may not be quoted here) |

## The reply (additions to the format above)

    kinds: scalar-cache, specialise, outline-cold, branch-free, idiom, hoist      (one or more of these six)
    also: f2, f3                 other functions of the same file that the code redefines
    fact: ... | needed: yes | covered: guard | inline-check | none
    fuzz: n = rnd(0, 9); buf = arr(unsigned char, n); st = raw(struct state, 1)
    code:  new static helpers and tables, then every function changed; the target last
    patch: (instead of code:)
    @@ new
    <<<<
    ====
    text placed before the first function touched
    >>>>
    @@ function
    <<<<
    lines exactly as written (must occur once)
    ====
    replacement
    >>>>

A rewrite that touches several functions becomes one sidecar record per function with a common
`group=`; `apply` takes all of a group or none.

## The checks, in order

parse and kinds; **unguarded-fact**; **alias-lint** (a scalar-cache / hoist reply without guard or
inline check that stores through a pointer it has itself copied out of the object whose other fields
it holds in locals); compile; **diff-gcc, diff-gpucc** on every input (exit status, output, hashes of
files written); **sanitizer**; **fuzz** when the reply has a `fuzz:` line (the function alone,
linked against the rest of the program, 1000 random argument sets with overlapping pointers) or the
target has a `driver` (a C file defining `static void LLMRW_DRIVER(void)`, which builds a state from
`llmrw_alloc()`, an arena of random bytes, and calls `FN(...)` once; it is compiled twice, for the
original and the rewrite, and the arena must be identical after 1000 runs of each);
**diff-gcc3** (the benchmark input once more with gcc -O3); **gain**: user-mode instructions of the
gpucc build (tests/hip/icount.c) on every counted input. Results: `accepted`, `no-gain` (correct;
below 0.5% on the benchmark input, or more than 0.5% slower on some input), `rejected` (by which
check). `no-gain` and `rejected` both produce a retry prompt; three attempts are read.

Environment in addition to the above: `JOBS` (parallel gcc compiles, default 8), `LLMRW_BATCH=0`
(one gpucc process per file for the baseline instead of one per flag group: needed for xz, see
`examples-branchy/found/`), `LLMRW_ALIAS_LINT=0` (to see what the dynamic checks alone accept),
`BENCH_CPU`, `ROUNDS`.

Third round (docs/llm-rewrite-3.md): `examples-3/` has the programs (the eight of that round, four of them Rodinia's), and three helpers work on them:
`byfunction.py [program ..]` (gcc -O3 cycles per source function, inlined code resolved), `recomputed.py [program ..]` (values a block computes twice),
`switchcmp.py ENV=VALUE program ..` (cycles with and without a switch of gpucc).
