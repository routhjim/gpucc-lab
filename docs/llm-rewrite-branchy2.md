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

## Two compiler faults met on the way (not fixed here)

1. **16 or more files in one run: no loop is vectorised.** The shared-header path (`enable_pch` in `src/main.cu`) is taken from
   16 inputs on. `common/quant.c` of x264: 159 instructions with ymm registers among 13 files, 0 among 21; 159 again with
   `GPUCC_NO_PCH=1`. x264 built that way takes 23.4 instead of 15.9 billion cycles. No message is printed.
2. **A table of the wrong size, silently.** `lzma_fastpos[1 << FASTPOS_BITS]` of xz (`lzma/fastpos_table.c`) gets 1 byte
   instead of 8192 when compiled after some 30 other files of liblzma in one run; xz then crashes. The same every time, also with
   `GPUCC_NO_PCH=1`; right when compiled alone.
