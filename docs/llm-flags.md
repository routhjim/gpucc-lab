# Using a language model with gpucc: opt-in flags

An ordinary compile never uses a language model, reads no model output and makes no network
connection. Everything below happens only when its flag is on the command line.

| flag | what it does | contacts a model |
|---|---|---|
| `-fllm-update=<units.json> [unit ...]` | ask the configured model to rewrite functions the vectoriser rejects, verify every answer, save the ones that pass | **yes, the only one** |
| `-fllm-rewrite[=<dir>]` | compile with the saved rewrites (`<source>.gpucc-hints`, next to the source or in `<dir>`) | no |
| `-fprofile-use=<file>` | use a hot-spot file; it may come from a run (`-fprofile`) or from a model (`scripts/hints`) | no |
| `-fgpu-kernels=<file>` | use saved, verified GPU kernels for loop nests (`docs/llm-gpu-kernels.md`) | no |

So there are two separate moments: *update*, occasional and slow (seconds per function for the
model, about a minute per function to verify), and *rewrite*, part of a normal compile and free.

## Configuration

`~/.config/gpucc/llm.conf` (outside any repository), `key = value` lines:

    endpoint = http://host:port/v1        # any OpenAI-compatible server
    model    = name-the-server-expects
    # optional, with their defaults
    effort = low
    temperature = 1.0
    top_p = 1.0
    min_p = 0.005
    max_tokens = 48000

Without it `-fllm-update` stops with an error; there is no default server. An API key goes in its own
file (`~/.config/gpucc/llm_key`, mode 600; see `scripts/llmq/llm_client.py`). `GPUCC_LLM_ENDPOINT`,
`GPUCC_LLM_MODEL` and so on override single lines. Requests go one at a time.

`-fllm-update` sends the text of the functions it asks about (and nothing else of the program) to
that server: mind where it points before using it on private code.

## Why an answer can be trusted

The model proposes; it never decides. An answer is saved only if the rewritten loop is accepted by
the vectoriser, the program's output is unchanged on every listed input under two compilers, the
sanitizers are quiet, and, where the function can be called alone, 1000 random calls agree, with
overlapping pointers among them. Conditions the source does not guarantee become a run-time guard
with the original function as fallback. An entry is keyed by a hash of the function's text: edit the
function and the entry is skipped, with a message, until the next update.

Tests cannot prove equivalence for every input: the examples under `scripts/llmrw/` say for each
rewrite which checks it had.

## Limits

- `-fllm-update` needs a unit file saying how to build and run the program (`scripts/llmrw/README.md`).
  There is no way to verify, and so none to accept, a rewrite of a program that cannot be run.
- The rewritten source is compiled from a temporary copy, so `__FILE__` names that copy and
  `__LINE__` shifts after a rewritten function.
- Sources given through `@filelist` are compiled as they are. The flags need `python3`.
- Most loop rewrites pay off together with `-fvectorize`.
