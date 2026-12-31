# The experiment's files (docs/llm-rewrite-branchy.md)

`programs.json` (written by `make_programs.py` from `targets.json`) lists the programs. Each
program's directory holds what `llmrw.py` wrote and read: `profile.json`, `prompts/`, `replies/`
with a `.verdict` per reply, `check.json`, `not-prompted.json`, and one sidecar
`<source>.gpucc-hints` per file with an accepted rewrite. `bench.json` has the final measurement.
`controls/` holds deliberately wrong replies (its own `programs.json`), `drivers/` the hand-written
fuzz drivers, `harness/`, `inputs/` and `inputs_gen.py` the workloads, `found/` two compiler faults
met on the way.

To run it again: fetch the benchmarks (`scripts/fetch_benchmarks.sh`; xz and x264 through
`scripts/suites/speclike.py`), then

    export LLMRW_TMP=<scratch dir in the work tree>  SAN_CC=<a gcc with sanitizer libraries>
    python3 scripts/llmrw/examples-branchy/setup_db.py xz x264
    python3 scripts/llmrw/llmrw.py bhot    scripts/llmrw/examples-branchy/programs.json
    python3 scripts/llmrw/llmrw.py bcheck  scripts/llmrw/examples-branchy/programs.json --force
    python3 scripts/llmrw/llmrw.py bcheck  scripts/llmrw/examples-branchy/controls/programs.json --force
    python3 scripts/llmrw/llmrw.py bbench  scripts/llmrw/examples-branchy/programs.json
    python3 scripts/llmrw/llmrw.py breport scripts/llmrw/examples-branchy/programs.json

Prompts, replies and sidecars quote single functions, with the helpers and types they use, of:
zlib 1.3.1 (zlib licence), zstd 1.5.6 (BSD-3-Clause), Mbed TLS 2.28.9 (Apache-2.0), Lua 5.4.7 (MIT),
SQLite 3.47.2 (public domain), xz 5.8.5 (0BSD). No whole upstream file is stored. Three prompts that
quote most of a very large function are left out (`.gitignore`); `bprompts` writes them again.

x264 is GPL-2.0-or-later: its prompts, replies and sidecar are **not** in this repository (the
program is marked `local`, so the tool keeps them in the scratch directory). `x264/` holds only the
profile and the verdicts' numbers.
