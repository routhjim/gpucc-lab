# autotune: tune by measuring

gpucc compiles a file in a fraction of a second, so instead of deciding by rule what will run fast on
a CPU we can build many variants of the hot code, time each on the machine at hand and keep the
fastest. This directory holds a first experiment of that kind; the results are in `docs/autotune.md`.

## Files

| | |
|---|---|
| `autotune.py` | the harness for kernels: experiments `noise`, `placement`, `rules`, `opt2`, `final` |
| `kernels/` | the model project: the twelve loops of `tests/hip/loops.c`, one per file, and `driver.c` |
| `zstd_tune.py` | the same idea on a whole program: inlining limits, placement rules and optimizer passes on zstd |
| `zstd_bench.c` | the zstd round trip that `zstd_tune.py` times |

## What a project looks like

A directory with `driver.c` and one C file per hot function ("kernel"). The driver prepares the data,
calls every kernel and prints one line per kernel: the kernel's file stem, a checksum, milliseconds,
millions of user-mode CPU cycles (see `kernels/driver.c`). Its arguments select the input; the two
inputs the harness uses are in `INPUTS` at the top of `autotune.py`. The driver is always built with
gcc; only the kernels are under test.

A *variant* is one kernel compiled under one setting of gpucc's environment knobs. A *program* is the
driver plus one variant of each kernel, so the kernels can be tuned independently and the winners
linked into one program.

## Running

    . ~/.config/gpucc/env.sh          # or whatever provides the gpucc toolchain environment
    W=$(mktemp -d)
    scripts/autotune/autotune.py noise     --work $W --out $W/res   # run-to-run noise of an unchanged binary
    scripts/autotune/autotune.py placement --work $W --out $W/res   # 64 start offsets, 3 loop alignments
    scripts/autotune/autotune.py rules     --work $W --out $W/res   # one rule for all loops vs the searched offsets
    scripts/autotune/autotune.py opt2      --work $W --out $W/res   # greedy drop-one over optimizer passes
    scripts/autotune/autotune.py final     --work $W --out $W/res   # winners vs default vs gcc, two inputs
    scripts/autotune/zstd_tune.py --work $W/zstd --out $W/res/zstd.json --passes

Each experiment prints Markdown tables and a breakdown of where its time went, and writes
`<out>/<experiment>.json`. `rules` and `final` read `placement.json`; `final` also reads `opt2.json`
if it is there. On a machine other jobs are timing on, most of the wall time is spent waiting for the
timing lock; the breakdown lists that separately.

## Measurement rules the harness follows

- Timing runs are pinned to one core (`--core`, default 15). Each measurement (all its rounds) holds the lock file
  `~/.cache/gpucc-timing.lock` (`--lock`), the same `flock` lock other benchmark scripts of this
  project take, so two timing runs never overlap.
- A search step runs every program once per round, in a new random order each round, and keeps the
  minimum over the rounds (`--rounds`, default 5; `--final-rounds`, default 10). Repetitions of one
  variant are never run back to back.
- The default metric is user-mode CPU cycles (`--metric mcycles`), counted by the driver with
  `perf_event_open`: it does not move with the clock frequency or with time spent descheduled, which on
  a busy machine is most of the run-to-run noise. `--metric ms` uses wall time instead.
- A variant whose checksum differs from the reference (`gcc -O1 -ffp-contract=off`) in any run is
  rejected.
- A gain counts only if it is larger than twice the noise (`--noise`, default 0.01: the relative
  spread between minima of an unchanged binary; measure it with the `noise` experiment).
  `zstd_tune.py` measures the noise in every step instead, by running the current setting under three
  labels: a whole program's cycle count moves more from run to run than a kernel's.
- `final` measures the winners again from scratch against the default, on the tuning input and on a
  second input (other sizes, other data).

## The knobs

| Knob | Where | Searched by |
|---|---|---|
| `GPUCC_FUNC_ALIGN=16\|32\|64` | function start and `.text` alignment (ELF layout) | `placement`, `zstd_tune.py` |
| `GPUCC_FUNC_PAD=<n>` | every function starts n bytes after an aligned address | `placement` (0..63) |
| `GPUCC_LOOP_ALIGN=16\|32\|64` | NOP padding so that loop heads (targets of backward jumps) are aligned; use with a `GPUCC_FUNC_ALIGN` at least as large | `placement`, `rules`, `zstd_tune.py` |
| `GPUCC_LOOP_ALIGN=1` | "fit": only a loop of at most 64 bytes that would lie across a 64-byte line is moved to the line start; use with `GPUCC_FUNC_ALIGN=64` | `rules`, `zstd_tune.py` |
| `GPUCC_OPT2=<mask>` | optimizer passes, one bit each (table in `docs/daemon.md`; the search drops bits 0-11 and leaves the others on) | `opt2`, `zstd_tune.py --passes` |
| `GPUCC_INLINE_*` | inlining limits (`docs/inlining.md`) | `zstd_tune.py` |

All knobs are per gpucc process. The harness starts one gpucc process per distinct setting and gives
it every file that needs that setting in one batch. The placement knobs are not applied to functions
in a file that contains inline assembly (those go through the host assembler) or to functions in
custom sections.

`opt2` scores a pass mask at the best of six start offsets (`--opt2-pads`), and compares it with
the default mask scored the same way: dropping a pass changes the code size and so moves the loop, and
without this a pass would be credited or blamed for the move.
