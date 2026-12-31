# Which model can write gpucc's source rewrites?

The rewrite step (docs/llm-rewrite.md, docs/llm-flags.md) works with any model behind an
OpenAI-compatible server, because every answer is verified before it is used. This page records how
the model in use, NemoChonk-Nano-95B-A7B (a 4.5-bit build on a local server), does the job, next to
Claude Fable 5.2, which wrote the first set. Same 43 functions, same checks, same compiler build.

## Settings and prompt

- Reasoning effort **low**, temperature 1.0, top_p 1.0, min_p 0.005 (the maker's values).
- `max_tokens` 48000. The server ends the thinking at about three quarters of `max_tokens` and then
  forces an answer, so a small budget gives answers from unfinished reasoning.
- The prompt is `scripts/llmrw/system.txt` plus `catalogue.md`: the goal, numbered steps, a table
  from each rejection reason to the usual fix, what the tool does with the reply, a template and six
  worked examples. The examples are functions written for the purpose (`scripts/llmrw/worked/`), none
  of the 43; they do show the same kinds of loop as several of them.

An earlier trial with a terser prompt and other settings mostly failed; it is not reported here.

## Rewrites

| kind of function (from the first experiment) | functions | Claude accepted | NemoChonk accepted |
|---|---:|---:|---:|
| mechanical change | 8 | 8 | 8 |
| loop interchange plus a guard | 6 | 6 | 6 |
| needs real reasoning | 10 | 10 | 7 |
| Claude found no rewrite | 19 | 0 | 1 |
| **total** | **43** | **24** | **22** |

- 21 of NemoChonk's 22 were accepted on the first attempt, one on the second; 20 answers were "no
  rewrite" and one function was given up after three attempts.
- No answer changed a program's results: the four rejected replies were two compile errors, one
  unusable test description and one rewrite that did not get a loop accepted.
- It missed `lu` and both hotspot3D functions. At high effort, asked once more, it solved `lu`.
- Six functions asked twice more gave the same verdict each time.
- Cost: 46 requests, median 17 s (longest 71 s), median 2,700 tokens out; 16 minutes in all.
  Verification takes longer than the model.

## Accepted does not mean faster

"Accepted" means correct and one more loop vectorised. Speed-up of the program over the same
compiler without the rewrite (geometric mean, the 21 programs both models rewrote): **Claude 5.6x,
NemoChonk 3.4x**.

| program | NemoChonk | Claude |
|---|---:|---:|
| correlation | 1.0x | 18.5x |
| covariance | 1.0x | 20.0x |
| floyd-warshall | 0.9x | 15.1x |
| ludcmp | **0.5x** | 5.1x |
| atax, bicg, gesummv | 7.3x, 6.1x, 8.1x | 4.7x, 3.8x, 5.9x |
| cholesky, doitgen, gramschmidt, syr2k, syrk, trmm | as Claude | 8.5x to 31.5x |

In the first four the model got some loop vectorised without the change that matters (moving the
column walk out of the inner loop). Answers vary: asked again for covariance with the first
attempt's error message, it found the fast version (2.57 s to 0.13 s). So the update step should
time each accepted rewrite, drop those that do not help, and tell the model the measured result
when it asks again. It does not do that yet.

### After changing the goal (2026-12-31, compiler 2e9335b)

The prompt used to ask for "at least one more innermost loop"; the model's reasoning on covariance
says it therefore took the easiest one. It now asks for a faster function and marks the deepest
loops. Kernel seconds, both wordings on the same compiler, one answer each:

| program | no rewrite | old wording | new wording | Claude |
|---|---:|---:|---:|---:|
| covariance | 2.56 | 0.123 | 0.130 | 0.125 |
| ludcmp | 1.84 | 0.347 | 0.379 | 0.339 |
| gramschmidt | 2.45 | 0.178 | 0.180 | 0.182 |
| lu | 3.54 | none | 0.360 | 0.391 |
| correlation | 0.134 | 0.124 | 0.127 | 0.129 |
| floyd-warshall | 0.115 | 0.088 | 0.085 | 0.008 |

So most of the gain over the table above comes from the compiler, not the wording: it now vectorises
the easy loops itself, which leaves the model only the loop that matters. The wording does help on
`lu`: asked four times each, the old one gave a rewrite once, the new one every time (one of them
verified). It costs time: 26 to 99 s per answer. Both miss the split at `j == k` that makes
floyd-warshall fast.

## Hot-spot predictions

Share of the measured work that lies in what the model called hot or warm (functions / loops):

| program | Claude | NemoChonk |
|---|---|---|
| zlib | 0.99 / 0.99 | 0.99 / 0.91 |
| mbedTLS | 0.98 / 0.96 | 0.98 / 0.98 |
| SQLite | 0.63 / 0.64 | 0.55 / 0.61 |
| zstd | 0.32 / 0.55 | 0.23 / 0.55 |
| Lua | 0.96 / 1.00 | 0.14 / 0.00 |

Close except on Lua, where it did not see that the workload lives in the interpreter loop. A
measured profile is better than either whenever the program can be run.

## Use it for

- Rewrites of dense numeric loops: yes, as the routine model, once accepted rewrites are timed.
- Functions needing several dependent changes: ask again at high effort; a person or a stronger model
  may still do better.
- Hot-spot predictions: only where no profile can be measured.
- GPU kernels (`docs/llm-gpu-kernels.md`) and rewrites of branchy code
  (`docs/llm-rewrite-branchy.md`): not tried with this model.
