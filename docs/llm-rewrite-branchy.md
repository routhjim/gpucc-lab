# LLM pre-compile rewrites for branchy code

(First round, scored by executed instructions. The second one, by cycles and with the ranked list of tricks:
[llm-rewrite-branchy2.md](llm-rewrite-branchy2.md). The commands below now score by cycles.)

An experiment, run in the night of 2026-12-30/31. docs/llm-rewrite.md showed that a language model
rewriting loops into forms the vectoriser accepts gives large gains on numeric kernels and nothing
on zstd, zlib, Lua, SQLite, mbedTLS, xz and x264's non-loop code, which is where gpucc is furthest
behind gcc -O3. Question here: gpucc lacks the optimisations that need alias analysis, inlining
heuristics or reasoning across blocks. Can a model apply the equivalent transformation to the
**source** of the few hot functions, with every proposal checked by machine, and does it help?

Same principle as before: **the model proposes, the compiler and tests verify.** The original code
is always the fallback; a claim the code does not guarantee needs a run-time guard or the reply is
rejected. The model was Claude (claude-fable-5-2) answering the prompt files the tool writes, at
most three times per function with only the tool's verdict as feedback; no network, no model
server. The tool is `scripts/llmrw/` (commands `bhot`, `bprompts`, `bcheck`, `bbench`, `breport`;
its README has the mechanics).

Machine: Ryzen 9 8945HX (Zen 4), gcc 16.2.1, gpucc at hip-port 36a772a with default flags, nine
agents sharing the machine. The score is **user-mode executed instructions** (`tests/hip/icount.c`;
exact, independent of load). Times are the minimum of 5 pinned runs, all four variants alternating
under the timing lock, on a loaded machine: good to 5 to 10%.

## Conclusion first

**Does it help? Yes where the hot code is a loop over state in memory, by 15 to 22% of the whole
program; hardly at all where the time is spread over many small, already tight functions.**

| program | gpucc / gcc -O3 before | after | gpucc instructions | gcc -O3 on the same rewritten source |
|---|---:|---:|---:|---:|
| mbedTLS SHA-256 | 1.64x | 1.28x | -22.0% | 0.0% |
| zlib | 1.97x | 1.65x | -16.4% | -12.1% |
| zstd | 2.82x | 2.40x | -15.2% | +0.7% |
| xz | 2.08x | 1.96x | -6.1% | -0.2% |
| x264 | 4.70x | 4.44x | -5.6% | +11.7% |
| Lua | 1.72x | 1.66x | -3.5% | -2.6% |
| SQLite | 1.73x | 1.72x | -0.9% | 0.0% |

- 40 functions were prompted (the top of each profile). The model proposed a rewrite for 21 and
  said "nothing to gain here" for 19. **14 were accepted** (13 on the first attempt, slide_hash on
  the third; none of the other retries got through), 7 ended as "correct, no gain".
- **No proposal was wrong.** All 25 rewrite replies passed every correctness check; the 11 that
  were not accepted failed only the instruction count. Six of those were real gains under the
  threshold (-0.2 to -0.5%), two made no difference, and three made the program *slower* (by 6 to
  11%).
- **The checks do carry weight.** Of 11 planted wrong rewrites, 6 pass the benchmark input and fall
  only on the other inputs; one passes every program run and fell only to a function-level fuzz
  with states the program never produces; one (an unstated aliasing assumption) passes everything
  dynamic and is caught only by a static rule. Both of the last two checks were added *because*
  the control got through (section 6).
- **For 9 of the 14 accepted rewrites gcc -O3 gains nothing from the rewritten source** (within
  0.25%): the rewrite did a compiler's job by hand, and each is a concrete to-do for gpucc
  (section 7). Two help gcc as well (zlib's insert loop: gcc -13%, more than gpucc's -4.9%; Lua's
  call set-up: -2.6%), so they are source improvements. Three hurt gcc (x264's `pixel_avg`
  +11.7%, zlib's `slide_hash` +0.8%, zstd's hash specialisation +0.7%): hand-written word tricks
  where gcc already had vector code.
- The largest single lever, by far, is **scalar replacement of local structs** (SHA-256 state,
  zstd's bit stream and FSE states): -18% and -11% of a whole program from one function each. It
  needs no model. It needs the compiler to see, after inlining, that a local struct's address goes
  nowhere.

**Is it worth building in?** As a diagnostic that produces a ranked to-do list for the compiler:
clearly yes, and that is how this run should be used. As a permanent step in a build: only for
rewrites that an optimising compiler cannot do either (the guarded insert loop of zlib), and only
behind the harness; everything else here is better done once in the compiler than once per
function in every program. And the step has no answer for SQLite or the Lua interpreter loop,
where the model, correctly, found nothing to rewrite.

## 1. What was built

    program ──► llmrw.py bhot     ──► instruction-weighted profile of the gpucc build, per function
            ──► llmrw.py bprompts ──► one prompt per hot function: rules + what gpucc does not do +
                                      the function, its macros, types and helpers (hot callees in full) +
                                      how hot it is, calls left in it, the hottest disassembly
                 model (offline)  ──► replies/<function>.N.txt: kinds, facts, optional fuzz line,
                                      whole definitions or a search/replace patch
            ──► llmrw.py bcheck   ──► facts covered? · alias lint · gcc accepts · same output with
                                      gcc -O1 and gpucc on every input · sanitizers · function-level
                                      fuzz · gcc -O3 · executed instructions on every input
                                  ──► <source>.gpucc-hints, keyed by a hash of each original function
            ──► llmrw.py bbench   ──► all accepted rewrites together, gpucc and gcc -O3

Additions to the tool of docs/llm-rewrite.md, all in `scripts/llmrw/`:

- **Whole programs** (`branchy.py`, `examples-branchy/programs.json`): a list of C files with their
  flags or a recorded compile database (xz, x264), a harness, inputs made of steps, and target
  functions. Objects of the original are cached per build kind (gcc -O1, sanitizers, gpucc,
  gcc -O3); a check compiles one file and links.
- **A second catalogue** (`catalogue-branchy.md`): the rules (what may be assumed about stores,
  calls, write-backs, constant arguments), a measured list of what gpucc does and does not do, six
  named kinds, the reply format.
- **Reply format**: `kinds:` from a fixed list, `also:` for other functions of the file,
  `covered: inline-check` for a test written inside the function, `raw(type, n)` in fuzz lines for
  pointers to structs, and `patch:` (search/replace hunks) so that a 300-line function is not
  transcribed to change six lines. A rewrite over several functions is one sidecar group, applied
  whole or not at all.
- **Acceptance without a recogniser**: all correctness checks, then at least 0.5% fewer executed
  instructions on the benchmark input and no counted input more than 0.5% slower. Correct but below
  that is `no gain`, with the measured change as the retry message.
- **A function finder that survives real code**: definitions inside `#if` / `#else` (zlib's
  `inflate_fast`), attributes inside conditionals in front of a definition (`slide_hash`), and
  conditionals whose two branches open the same brace (sqlite3.c, where the first scanner lost
  every function after the first such place).

The seven programs, builds and benchmark inputs are those of `scripts/bench_runtime_hip.py` (zlib
level 6 on 4 MB twenty times, zstd level 3 sixty times, mbedTLS SHA-256 of 64 MB, Lua `fib(35)`,
SQLite 300,000 inserts and two queries) and `scripts/suites/speclike.py` (xz -6 and back on 8 MB,
x264 medium on 90 frames; x264 configured for 8 bit only here). Each has two or three more inputs,
one of them adversarial: lengths 0 to 24, sizes on block boundaries, incompressible data, all
zeros, damaged and truncated zstd frames, other levels, strategies and window sizes, streaming in
1-byte chunks, Lua error paths and stack overflow, SQL constraint violations and syntax errors,
empty and 1-byte files for xz, noise and a 32x32 picture for x264.

## 2. Which functions

`bhot` samples the instruction pointer about 20,000 times per run, one sample per fixed number of
executed instructions (`scripts/gccstudy/isamp.c`). Functions were taken from the top until about
70% was covered or nothing above 1% was left. Executed instructions on the benchmark input:

| program | gpucc | gcc -O3 | ratio | the profile (share of gpucc's samples, %) |
|---|---:|---:|---:|---|
| zlib | 9.97e9 | 5.07e9 | 1.97x | deflate_slow 40.5, slide_hash 25.0, longest_match 17.7, inflate_fast 7.6, adler32_z 7.6 |
| zstd | 4.80e9 | 1.70e9 | 2.82x | ZSTD_decodeSequence 29.7, ZSTD_encodeSequences_body 25.8, ZSTD_compressBlock_doubleFast_noDict_generic 13.2, ZSTD_decompressSequences_body 9.2, *ZSTD_storeSeq 5.2*, *ZSTD_count 3.1*, ZSTD_seqToCodes 3.0, HIST_count_parallel_wksp 2.5, *ZSTD_wildcopy 2.2*, ZSTD_buildFSETable_body 1.8 |
| mbedTLS | 6.73e9 | 4.12e9 | 1.64x | mbedtls_internal_sha256_process 95.6, mbedtls_sha256_update_ret 0.3 |
| Lua | 12.0e9 | 7.00e9 | 1.72x | luaV_execute 56.8, luaD_precall 43.1 |
| SQLite | 7.86e9 | 4.53e9 | 1.73x | **sqlite3VdbeExec 12.0**, sqlite3RunParser 11.4, quickscan 4.9, yy_find_shift_action 4.4, **yy_reduce 4.3**, vdbeSorterCompareInt 4.1, sqlite3Insert 4.0, sqlite3_complete 3.8, sqlite3Parser 2.8, sqlite3BtreeTableMoveto 2.3, sqlite3VdbeAddOp3 1.7, sqlite3GetVarint 1.1 |
| xz | 21.8e9 | 10.4e9 | 2.08x | helper2 23.0, bt_find_func 14.3, lzma_mf_bt4_find 12.1, *rc_encode 9.4*, get_dist_len_price 5.4, *get_dist_slot_2 5.1*, bt_skip_func 5.0, get_literal_price 4.8, *lzma_memcmplen 5.2* |
| x264 | 136.5e9 | 29.0e9 | 4.70x | x264_pixel_satd_8x4 20.8, ***x264_pixel_sad_16x16 16.9***, pixel_avg 11.5, ***x264_pixel_sad_8x8 8.9***, mc_chroma 6.0, pixel_hadamard_ac 4.3, sub4x4_dct 3.5, quant_4x4x4 1.9, x264_pixel_satd_4x4 1.6, hpel_filter 1.5 |

Out of reach of the tool, and not prompted: *italic* = defined in a header (there is no text in a
`.c` file to replace; a caller can still write the body out, which is what the xz rewrites do);
**bold** = more than 900 lines (sqlite3VdbeExec is 8,405, yy_reduce 1,604); ***bold italic*** =
generated by a macro (x264's SAD functions: a quarter of its run time). 40 functions remain: zlib 5,
zstd 7, mbedTLS 2, Lua 2, SQLite 10, xz 6, x264 8.

Two cautions about the profile. The samples come from a counter overflow interrupt, which lands
some instructions late: inside a function they pile up behind slow instructions, so the "hottest
code" excerpts in the prompts show a region, not a line. And in call-heavy code the shares
themselves are off: Lua's `luaD_precall` is reported at 43%, but its path is about 75 of the
roughly 400 instructions of one Lua call (19%). The choice of functions is not affected; the
shares quoted in the prompts are. No exact profiler (valgrind, perf with precise events) is
available on this machine.

## 3. Results

### Per program (benchmark input; instructions executed, time in seconds)

| program | gcc -O3 | gpucc | of gcc | gpucc + rewrites | of gcc | change | gcc -O3 + rewrites | change | gpucc s | + rewrites s | gcc s | + rewrites s | functions | accepted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| zlib | 5.066e9 | 9.969e9 | 1.97x | 8.335e9 | 1.65x | -16.39% | 4.451e9 | -12.14% | 0.880 | 0.718 | 0.592 | 0.502 | 5 | 4 |
| zstd | 1.700e9 | 4.800e9 | 2.82x | 4.073e9 | 2.40x | -15.15% | 1.712e9 | +0.69% | 0.234 | 0.197 | 0.082 | 0.082 | 7 | 3 |
| mbedTLS | 4.118e9 | 6.734e9 | 1.64x | 5.256e9 | 1.28x | -21.96% | 4.118e9 | 0.00% | 0.265 | 0.204 | 0.179 | 0.174 | 2 | 1 |
| Lua | 7.003e9 | 12.02e9 | 1.72x | 11.60e9 | 1.66x | -3.48% | 6.824e9 | -2.56% | 0.519 | 0.481 | 0.349 | 0.344 | 2 | 1 |
| SQLite | 4.529e9 | 7.856e9 | 1.73x | 7.784e9 | 1.72x | -0.92% | 4.529e9 | -0.01% | 0.595 | 0.585 | 0.355 | 0.351 | 10 | 1 |
| xz | 10.45e9 | 21.76e9 | 2.08x | 20.44e9 | 1.96x | -6.09% | 10.43e9 | -0.18% | 2.326 | 2.215 | 1.510 | 1.613 | 6 | 3 |
| x264 | 29.03e9 | 136.5e9 | 4.70x | 128.8e9 | 4.44x | -5.62% | 32.41e9 | +11.67% | 5.995 | 5.590 | 1.838 | 1.941 | 8 | 1 |

"of gcc" is against gcc -O3 on the *original* source in both columns. Geometric mean of the seven
ratios: 2.22x before, 2.00x after. The time columns agree with the counts for gpucc (zlib -18%,
zstd -16%, mbedTLS -23%, Lua -7%, xz -5%, x264 -7%); gcc's time for xz moves by 7% with an
unchanged instruction count, which is the noise of this loaded machine (Lua and mbedTLS were timed
in a second session, after two of their inputs were corrected).

On the other inputs (gpucc, all accepted rewrites together): zlib -1.7% (mixed), -8.5%
(adversarial); zstd -8.1%, -6.5%; mbedTLS -20.1%, -21.8%; Lua -0.2%, -0.1%, -1.1% (those scripts spend
their time elsewhere); SQLite -0.8%, -0.8%, -0.1%; xz -11.6% (levels), -0.2%; x264 -4.2%, -2.4%, -3.4%.
No input got slower.

### Per function

| program | function | attempt | kinds | result | gpucc change | gcc -O3 change |
|---|---|---:|---|---|---:|---:|
| zlib | `deflate_slow` | 1 | scalar-cache, hoist | **accepted** | -4.88% | -12.96% |
| zlib | `slide_hash` | 1 | idiom, branch-free | no gain | +6.69% | +1.64% |
| zlib | `slide_hash` | 2 | idiom, branch-free | no gain | +5.85% | -1.64% |
| zlib | `slide_hash` | 3 | branch-free, idiom | **accepted** | -5.21% | +0.82% |
| zlib | `longest_match` | 1 | idiom, hoist | **accepted** | -2.65% | +0.01% |
| zlib | `inflate_fast` | 1 | idiom | **accepted** | -3.65% | -0.01% |
| zlib | `adler32_z` | 1 | idiom | no gain | -0.10% | -0.02% |
| zlib | `adler32_z` | 2 | | none | | |
| zstd | `ZSTD_decodeSequence` | 1 | scalar-cache | **accepted** | -2.20% | -0.23% |
| zstd | `ZSTD_encodeSequences_body` | 1 | scalar-cache | **accepted** | -11.30% | +0.23% |
| zstd | `ZSTD_compressBlock_doubleFast_noDict_generic` | 1 | specialise, hoist | **accepted** | -1.64% | +0.69% |
| zstd | `ZSTD_decompressSequences_body` | 1 | specialise, scalar-cache | no gain | +11.21% | 0.00% |
| zstd | `ZSTD_decompressSequences_body` | 2 | | none | | |
| zstd | `ZSTD_seqToCodes` | 1 | specialise, idiom | no gain | -0.49% | 0.00% |
| zstd | `ZSTD_seqToCodes` | 2 | specialise, idiom | no gain | -0.49% | 0.00% |
| zstd | `ZSTD_buildFSETable_body` | 1 | scalar-cache, hoist | no gain | -0.21% | 0.00% |
| zstd | `ZSTD_buildFSETable_body` | 2 | scalar-cache, hoist | no gain | -0.42% | -0.06% |
| zstd | `HIST_count_parallel_wksp` | 1 | | none | | |
| mbedTLS | `mbedtls_internal_sha256_process` | 1 | scalar-cache, idiom, hoist | **accepted** | -21.96% | 0.00% |
| mbedTLS | `mbedtls_sha256_update_ret` | 1 | | none | | |
| Lua | `luaD_precall` | 1 | outline-cold, hoist | **accepted** | -3.48% | -2.56% |
| Lua | `luaV_execute` | 1 | | none | | |
| SQLite | `quickscan` (shell.c) | 1 | hoist | **accepted** | -0.92% | -0.01% |
| SQLite | `sqlite3_complete` | 1 | scalar-cache | no gain | +0.05% | 0.00% |
| SQLite | `sqlite3RunParser`, `yy_find_shift_action`, `vdbeSorterCompareInt`, `sqlite3Insert`, `sqlite3Parser`, `sqlite3BtreeTableMoveto`, `sqlite3VdbeAddOp3`, `sqlite3GetVarint` | 1 | | none (8) | | |
| xz | `get_dist_len_price` | 1 | specialise | **accepted** | -3.86% | -0.18% |
| xz | `bt_find_func` | 1 | specialise | **accepted** | -1.50% | 0.00% |
| xz | `bt_skip_func` | 1 | specialise | **accepted** | -0.73% | 0.00% |
| xz | `get_literal_price` | 1 | specialise | no gain | -0.34% | +0.01% |
| xz | `helper2` | 1 | hoist | no gain | -0.26% | 0.00% |
| xz | `lzma_mf_bt4_find` | 1 | | none | | |
| x264 | `pixel_avg` | 1 | idiom, branch-free | **accepted** | -5.62% | +11.67% |
| x264 | `x264_pixel_satd_8x4`, `x264_pixel_satd_4x4`, `pixel_hadamard_ac`, `mc_chroma`, `hpel_filter`, `sub4x4_dct`, `quant_4x4x4` | 1 | | none (7) | | |

Each change is that one rewrite alone against the original program, on the benchmark input.
46 reply files: 14 accepted, 11 correct without gain, 0 rejected, 21 without a proposal (19
functions from the start, 2 as a second attempt). `ZSTD_seqToCodes`, `ZSTD_buildFSETable_body`,
`get_literal_price`, `helper2` and `sqlite3_complete` were left at "no gain" without using all
three attempts (section 9).

### Per kind

A reply may name several kinds; it is counted under each.

| kind | proposals | correct | helpful (accepted) | mean gpucc change when accepted | mean gcc -O3 change of the same |
|---|---:|---:|---:|---:|---:|
| scalar-cache (a) | 8 | 8 | 4 | -10.1% | -3.2% |
| specialise (b) | 8 | 8 | 4 | -1.9% | +0.1% |
| outline-cold (c) | 1 | 1 | 1 | -3.5% | -2.6% |
| branch-free (d) | 4 | 4 | 2 | -5.4% | +6.2% |
| idiom (e) | 10 | 10 | 5 | -7.8% | +2.5% |
| hoist (f) | 9 | 9 | 6 | -5.9% | -2.5% |

The means mix kinds (SHA-256 counts under three), so the per-function table and section 7 are the
better guide. Kind (c) was proposed once, and only as "test the common case first": gpucc ignores
`__attribute__((noinline))` on small statics and `__builtin_expect` altogether (section 8), so
there is nothing for outlining to gain, and the catalogue says so.

## 4. What the accepted rewrites did

| function | what changed | legal because | gcc -O3 on it |
|---|---|---|---|
| zlib `deflate_slow` | the loop that inserts the strings of a match kept `strstart`, `ins_h`, `prev_length`, the three table pointers and three masks in the struct: per string about a dozen loads and three stores of fields. Now in locals, written back after the loop | an **inline check** before the loop that `head[0..hash_mask]` and `prev[0..w_mask]`, the only memory the loop stores to, do not overlap `*s`; otherwise the original loop runs | **-13.0%**: gcc cannot prove it either (the stores are `unsigned short`, the fields `unsigned`, but the table pointers are loaded from the struct). The one rewrite here that goes past gcc |
| zlib `slide_hash` | four 16-bit entries per 64-bit word: lane-wise subtract and "less than" by the borrow trick, then mask (third attempt; see section 5) | elements are independent; inline check that an entry is 2 bytes and `w_size` fits 16 bits; `memcpy` loads | +0.8% (gcc vectorises the original) |
| zlib `longest_match` | `*++scan == *++match` eight times became `scan[k] != match[k]` with one pointer update per eight bytes; `s->window` read once | same bytes in the same order; the only store in the loop is another field of `*s` | 0.0% |
| zlib `inflate_fast` | `*out++ = *from++` three times became three indexed stores and one update | same byte order (source and destination may overlap) | 0.0% |
| zstd `ZSTD_encodeSequences_body` | the bit stream and the three FSE states are local structs passed by address to inlined helpers (296 stack operands). In the loop their fields are scalar locals and the helper bodies are written out | the structs are locals; their addresses go only to helpers whose bodies are visible | +0.2% |
| zstd `ZSTD_decodeSequence` | `DStream.bitContainer` and `bitsConsumed` in locals between reloads; written back before each `BIT_reloadDStream`, loaded again after | every store in between is to another member of `*seqState` or to a local | -0.2% |
| zstd `..doubleFast_noDict_generic` | not inlined into its four callers, so `mls` is a run-time value: the multiplier, pre-shift and final shifts of the hashes are computed once; `(a > 0) & (x == y)` became `&&` | values only; for `mls` outside 5..8 the original `ZSTD_hashPtr` is called | +0.7% (gcc had specialised it by inlining) |
| mbedTLS `sha256_process` | the eight working variables and two temporaries lived in a local struct because its address goes to `mbedtls_platform_zeroize` at the end (289 stack operands). Now scalars; the struct keeps `W[]` and is wiped as before. Big-endian loads by `memcpy` + `__builtin_bswap32` | state read first, written last; nothing stored in between except into the local struct; byte order tested at run time | 0.0% |
| Lua `luaD_precall` | the switch tested "Lua function" third; now first, with an `if`. `L->ci->next` read once | no store between the two reads | -2.6% |
| SQLite shell `quickscan` | `isspace()` is `(*__ctype_b_loc())[c] & _ISspace` in glibc: a PLT call per character. The table pointer is fetched once and again after every statement that calls something | the locale can only change through a call | 0.0% (gcc keeps the call too) |
| xz `get_dist_len_price` | `get_dist_slot_2` (three range tests and a table load, from a header) written in place | no store | -0.2% |
| xz `bt_find_func`, `bt_skip_func` | `lzma_memcmplen` (an 8-bytes-at-a-time compare loop) written in place in the match finder's inner loop | same loads, same order | 0.0% |
| x264 `pixel_avg` | eight pixels per 64-bit word: `(a \| b) - (((a ^ b) >> 1) & 0x7F..7F)` is the rounded average of each byte | per-row inline check that `dst` is either exactly a source row or disjoint from it | **+11.7%** (gcc vectorised the byte loop 16 or 32 at a time) |

The SHA-256 rewrite was measured in parts (`.scratch` builds, same harness): scalars alone -18.2%,
the byte-swap loads alone -4.9%, both -22.0%.

## 5. What did not work, and what the model declined

**Correct but slower.** Three proposals made the program slower, and each says something about the
compiler rather than about the idea:

- `slide_hash`, attempts 1 and 2 (+6.7%, +5.9%): an index instead of `*--p`, and the saturating
  subtraction as a mask, then as a conditional move. gpucc's original loop is 14 instructions per
  entry (with a push and pop of the pointer around the conditional); the "cleaner" forms came out
  at 16 to 19, because every operation costs an extra register copy and the compare-and-mask
  sequence is long. Only doing four entries per word (attempt 3) beat it.
- `ZSTD_decompressSequences_body` (+11.2%): the decode written into the caller's loop, the way gcc
  inlines it. Correct, and a disaster: the loop then has about 25 live values in a function that
  also makes calls, gpucc keeps about a dozen in registers, and the decode ran out of the stack
  frame. **Inlining by hand hurts when the allocator is the bottleneck.** The same decode, left as
  a function and given scalar caching, gained 2.2%.

**Correct, no gain.** `adler32_z` as word arithmetic (-0.10%): two masks and three 64-bit
multiplies cost gpucc as much as eight byte steps. `sqlite3_complete` with the current byte in a
local (+0.05%). `ZSTD_seqToCodes` with its two table helpers written in (-0.49%, twice), and
`ZSTD_buildFSETable_body` (-0.21%, -0.42%), `get_literal_price` (-0.34%), `helper2` (-0.26%): real
but under the 0.5% line. Together these near misses are worth about 0.9% of zstd and 0.6% of xz
if the line were lower; they were not applied.

**"None" answers (19 functions).** They fall in four groups:

- *Already minimal at source level* (x264's SATD and Hadamard functions, the DCT, `hpel_filter`,
  `mc_chroma`; zstd's histogram; SQLite's varint reader, parser tables and sorter compare): every
  value is in a local, nothing is loaded twice, there is no call. What gpucc loses there (register
  copies after each operation, no vector code) is not expressible in C.
- *Call glue* (`sqlite3RunParser`, `sqlite3Parser`, `lzma_mf_bt4_find`, `sqlite3VdbeAddOp3`,
  `mbedtls_sha256_update_ret`): the function is a few compares between calls; every load follows
  a call that may have changed it.
- *Too large to reason about or to test* (`luaV_execute`, `sqlite3Insert`): the state is in locals
  already; what is slow is which locals the allocator leaves in the frame.
- *A rewrite exists but cannot reach 0.5%* (`sqlite3BtreeTableMoveto`, `quant_4x4x4`): said so,
  with the arithmetic.

This is the plain limit of the approach: **where gpucc's excess is in how it compiles ordinary
expressions (register copies, spills, compare-and-branch sequences), source rewriting has no
handle.** That is SQLite (1.73x, moved by 0.9%) and the Lua interpreter (56.8% of Lua, untouched).

**Faults of the tool found on the way** (none counted as an attempt): a function whose definition
follows `__attribute__` lines inside `#if` lost its `#endif`s when replaced; the function scanner
lost its place in sqlite3.c; a baseline built for profiling was cached as the full one; the
comparison of the gcc -O3 run was off by one newline whenever the program writes to stderr (x264's
rewrite was reported as wrong for that reason); outputs that name a file depended on the run
directory (xz); an archive of the program's other objects was reused for a different file; two
inputs of mine were not deterministic or hit a compiler fault (a table address printed by Lua;
mbedTLS's self test, which gpucc miscompiles: `examples-branchy/found/`).

## 6. Verification, and the planted wrong rewrites

Every accepted rewrite passed, in this order: facts covered; the alias lint; gcc accepts it;
identical exit status, output and hashes of written files with gcc -O1 and with gpucc on every
input (3 or 4 per program); both under `-fsanitize=address,undefined` on every input except the
long benchmark runs; the gcc -O3 build on the benchmark input; then the instruction counts.
Function-level fuzz (1000 random argument sets, pointers overlapping in about four of ten, bit-exact
memory comparison, also under the sanitizers) ran for the four functions that can be driven:
`adler32_z`, `mbedtls_internal_sha256_process` (random context, data overlapping it), `pixel_avg`
(three pixel planes that overlap at arbitrary offsets: this is what tests its per-row check) and,
through a hand-written driver, `slide_hash`.

What the others rest on: program runs and sanitizers, plus the argument in the reply. That is
weaker, and it is 10 of the 14: the three zstd functions, `deflate_slow`, `longest_match`,
`inflate_fast`, `luaD_precall`, `quickscan`, and the three xz functions. x264 as a whole runs
without sanitizers on two of its inputs because x264 itself has undefined shifts there (the tool
then compares outputs only).

`examples-branchy/controls/` holds twelve replies with a mistake put in on purpose: eleven wrong,
one that only looks wrong.

| control | kind | the mistake | benchmark input | rejected by |
|---|---|---|---|---|
| zstd-missing-writeback-last | scalar-cache | cached bit count not written back on the path that skips the state update (the last sequence of a block) | fails | program output (bench) |
| zstd-missing-writeback | scalar-cache | not written back before the rare mid-sequence `BIT_reloadDStream` | **passes** | program output, input `mixed` ("Data corruption detected" on a 3 MB run-length file) |
| zstd-stale-after-call | scalar-cache | bit container used after a reload call that replaces it | **passes** | program output, `mixed` |
| zstd-specialised-on-variable | specialise | short hash specialised for `mls == 5`, the benchmark level's value, although `mls` is a parameter | **passes** (and `mixed` too) | program output, `adversarial` (small inputs select `mls` 4) |
| zstd-table-slip | specialise | one wrong entry (index 56) in a copied code table | **passes** | program output, `mixed` |
| zlib-memcpy-overlap | idiom | match copy as `memcpy` although the ranges overlap | **passes** | program output, `mixed` |
| lua-wrong-fast-test | outline-cold | the fast test also takes C closures for Lua functions | **passes** | crash, input `mix` |
| lua-stale-pointer | hoist | function pointer kept across the stack check, which may move the stack | fails | abort (bench) |
| zlib-fact-uncovered | scalar-cache | fields cached across stores to `head[]` / `prev[]`; the no-overlap fact is stated, nothing tests it | not run | unguarded-fact, before anything is compiled |
| zlib-alias-assumed | scalar-cache | the same, and the reply says nothing about overlap | **passes, as does everything else** | **alias lint** (added for it) |
| zlib-lane-compare | branch-free | lane-wise "less than" taken from the sign of the difference alone | **passes, as does everything else** | **driver fuzz** (added for it), trial 0 |
| mbedtls-round-slip | (negative control) | two arguments of the majority function swapped: equivalent | passes | not rejected, as it should be |

What this shows:

1. **The benchmark input alone would have let 8 of the 10 wrong rewrites that reached it through.**
   The extra inputs caught six of them; this is why every program has three or four, and why the adversarial one
   must reach the rare paths (small inputs for zstd's parameter tables, long offsets with long
   lengths for the mid-sequence reload).
2. **Two controls passed every program run and the sanitizers**, because they are wrong only
   outside what the program ever does: `head[]` never overlaps the state in zlib, and table entries
   are below `2 * w_size`. That is exactly the class of rewrite the rules forbid ("assume nothing
   the code does not guarantee"), and a harness built on program runs cannot see it. The harness
   was strengthened before any result was trusted:
   - **Driver fuzz** (`targets[].driver`, `examples-branchy/drivers/`): for a function that needs a
     set-up, a hand-written driver (not the model's) builds its arguments from an arena of random
     bytes, including states the program never produces; original and rewrite must leave the whole
     arena identical. Written for `slide_hash`; the accepted third attempt passes it, the control
     fails at the first trial.
   - **Alias lint**: a scalar-cache or hoist reply without guard or inline check is rejected when
     it copies fields of `*p` into new locals and stores through one of those copies (a table
     pointer loaded from the struct). It is a narrow textual rule, built for this control: it does
     not see stores inside helpers or whether a copy is still live.
3. For the 10 accepted rewrites without function-level fuzz, the remaining exposure is this second
   class. Their replies were read against it (each either stores only to members of the same
   object or to locals, or moves no store at all, or carries an inline check), but that is
   reading, not testing. A production version needs drivers for the hot functions, or must refuse
   scalar-cache rewrites for functions it cannot drive.

No reply of the model was rejected by a correctness check, so "wrong proposals caught" in the real
run is zero; the controls are the evidence that the checks would have caught them.

## 7. To-do list for the compiler, in order of measured worth

Each line is something a rewrite did by hand that the compiler could do for every program. The
figures are executed instructions of the whole program on its benchmark input.

| # | missing in gpucc | measured | seen in |
|---:|---|---|---|
| 1 | **Scalar replacement of a local struct or array element group whose address is taken only to be passed to inlined helpers, or only escapes at the end** (keep the fields in registers until the escaping call, then store them) | mbedTLS **-18.2%**, zstd **-11.3%** | SHA-256 working variables (escape: `zeroize` after the last use); zstd `BIT_CStream_t` and `FSE_CState_t` (escape: none after inlining). gcc gains nothing from the rewrites: it does this |
| 2 | **Remembering loads**: a second `p->f` with no store or call in between reuses the first; a store to `p->g` (other offset, same base) or to a non-escaping local does not kill it; a store of `x` to `p->f` followed by a load of `p->f` is `x` | zstd -2.2%; parts of Lua -3.5%, zstd -0.4% | bit-stream fields in `ZSTD_decodeSequence`; `L->ci->next` twice in `prepCallInfo`; `tableDecode[u].nbBits` stored then read. Needs only base + constant offset, no type-based rules |
| 3 | **Inlining small helpers that contain a loop or a table when the call site is inside a loop** (today a helper with a loop is never inlined; the header helpers of xz and zstd are exactly that) | xz **-6.1%** (three functions), zstd -0.5% | `lzma_memcmplen`, `get_dist_slot_2`, `rc_bittree_price`, `ZSTD_LLcode` / `ZSTD_MLcode`. But see the warning below |
| 4 | **Byte and 16-bit loops as word or vector operations** (the vectoriser exists but is off by default and does not take down-counting loops, `*--p`, or `(a + b + 1) >> 1` on bytes) | x264 -5.6%, zlib -5.2% with 64-bit words by hand; real vector code would give more (gcc: +11.7% slower when handed the word form) | `pixel_avg`, `slide_hash`; x264's SAD functions (25.8% of x264) are the same shape and were out of reach as macro-generated |
| 5 | **Pointer increments in expressions**: `*d++ = *s++` and `*++p == *++q` cost a copy, an `lea` and a copy back per pointer; `d[k] = s[k]` with one update per group does not | zlib **-6.3%** (two functions) | `inflate_fast` match copy (7 instructions per byte), `longest_match` compare (6 per byte). A code-generator fix, no analysis needed |
| 6 | **Run-time alias versioning of a loop**: copy the fields a loop uses into registers under a test that the stored ranges do not overlap the object | zlib -4.9% (gcc -13% from the same source) | `deflate_slow`. Beyond gcc; the guard is two range compares. The natural extension of item 2 once it exists |
| 7 | **Byte-swap and big-endian load idioms** (`(p[0] << 24) | (p[1] << 16) | ...` as `mov` + `bswap`; also the long-hand 32-bit swap) | mbedTLS -4.9% | 16 loads per SHA-256 block, 12 instructions each |
| 8 | **Folding `static const` scalars and hoisting what depends only on parameters** out of loops (`64 - hBits`, a `switch` on a parameter that selects a constant) | zstd -1.6% | `ZSTD_hashPtr(p, hBits, mls)` in a function that is not inlined into its callers |
| 9 | **Likely case first** in a compare chain: honour `__builtin_expect` (`l_likely` is in the Lua source), or order a sparse switch by a profile | Lua, part of -3.5% | `luaD_precall` tested "Lua function" third |
| 10 | **Calls known to be pure** (`__ctype_b_loc`, and in general `const`/`pure` attributes) hoisted out of a loop without other calls | SQLite -0.9% | the shell's line scanner; gcc does not do it either |

Warning for item 3, from the one experiment that went the other way: writing `ZSTD_decodeSequence`
into its caller cost **+11.2%**. With about a dozen registers for locals and no splitting of live
ranges, a larger loop body spills, and the spills cost more than the call saved. Wider inlining
should land together with, or after, an allocator that can keep a hot inner region in registers
(the "V" step of docs/gcc-gap-plan.md). The same effect is why `luaV_execute` keeps `L` and `trap`
in the frame.

Not in the table because no rewrite could express it, but visible in every prompt's disassembly:
each simple operation is followed by a register copy (`movzbl; add; mov; add` for `a += *p; b += a`),
and comparisons go through `setcc; movzbl; test`. That is the "regmove" class of
docs/gcc-gap-plan.md, and it is why two branch-free forms of `slide_hash` lost to a branch.

## 8. What was checked about gpucc itself

Small probes (`objdump` of gpucc's output against gcc -O3), which went into the catalogue so that
the model would not propose what cannot work:

| question | finding |
|---|---|
| Is `__attribute__((noinline))` honoured? | **No** for a small static: it is inlined like any other. A large static stays out of line because of its size. So "outline the cold path" only pays when the outlined function is too big to be inlined back |
| Is `__builtin_expect` used? | Accepted, **no effect**: identical code with and without; blocks are laid out in source order |
| `x / 8`, `x % 8`, `x / 10` (signed and unsigned) | a real `idiv` / `div` in every case, also for unsigned powers of two. Costs time, not instructions (the count barely moves), so no rewrite was accepted for it; none of the 40 functions divides in a hot loop |
| rotate | by a constant: one `rol`/`ror`. By a variable: two shifts and an `or` (13 instructions against gcc's 5) |
| byte swap, endian loads | long-hand swap 15 instructions, byte-wise load 12; `__builtin_bswap32` and a 4-byte `memcpy` are 2 to 3 |
| min / max / select | `a < b ? a : b` and a one-armed `if` with simple operands: `cmov`. `v < 0 ? -v : v`, nested `?:`, `if/else`: branches. `abs()`: branch-free |
| loop-invariant loads | `for (i = 0; i < q->n; i++) s += q->d[i]` loads `q->n` and `q->d` every iteration although the loop stores nothing |
| globals | the address of a global or static table is formed at every use; a global scalar read in a loop is read every iteration |
| byte loops | `while (n--) *d++ = *s++`: 12 instructions per byte; `d[i] = s[i]`: 8; never a `memcpy` |
| repeated `strlen(s)` | two calls |

## 9. Not done, and limits

- **One model, which also wrote the tool and the catalogue.** The prompts were generated before
  the replies and attempts used only the verdict text, but an independent run through `bask`
  (another model) is what would make the attempt counts a measurement. `bask` is written and was
  not run: no network was allowed here.
- **Retries not used up**: `ZSTD_seqToCodes` and `ZSTD_buildFSETable_body` stopped after two
  attempts, `get_literal_price`, `helper2` and `sqlite3_complete` after one. A third try at
  `helper2` (more address computations shared) might cross 0.5%; time went to the controls instead.
- **A quarter of x264, 12% of SQLite and all header-defined helpers were never prompted** (macro
  generated, too large, or no text in a `.c` file). For x264 the SAD functions are the obvious next
  target once the tool can replace a macro's expansion.
- **The profile is approximate** (section 2), and the prompts for Lua quote a share that is twice
  the truth.
- **Function-level fuzz covers 4 of 14 accepted rewrites**; a driver was written for one function
  only. The alias lint is a pattern, not an analysis.
- **x264 is GPL**: its prompts, replies and sidecar were kept outside the repository (the tool's
  `local` switch); only its numbers are here. The x264 build is the 8-bit-only configuration, not
  the two-depth build of `speclike.py`, so its absolute counts differ from docs/suites-amd.md.
- **No in-compiler hook**: `bbench` applies the sidecars with `llmrw.py apply` to a copy of each
  source. The keys cover the function's own text; a rewrite that wrote out a header helper
  (`get_dist_len_price`, the two xz match finders, `ZSTD_seqToCodes`) goes stale silently if the
  header changes. A production version has to key on preprocessed text, as docs/llm-rewrite.md
  section 8 says.
- **Time** was measured on a loaded machine, once (minimum of 5); the instruction counts are the
  result, the seconds are an illustration.
- gpucc was hip-port 36a772a throughout. Branches that are not merged yet (`int-stack2`, `core1`
  follow-ups) change the baseline; items 1, 2 and 5 of the to-do list should be re-measured after
  them, by rerunning `bbench`.
- Two compiler faults met on the way are in `examples-branchy/found/README.md`: brace-enclosed
  string initialisers come out as zeros, and one gpucc process compiling liblzma's 75 files loses
  an 8 KB initialised table without a message.

## Licences of the excerpts

`scripts/llmrw/examples-branchy/` holds prompts, replies and sidecars that quote single functions
(and the helpers and types they use) of: zlib 1.3.1 (zlib licence), zstd 1.5.6 (BSD), Mbed TLS
2.28.9 (Apache-2.0), Lua 5.4.7 (MIT), SQLite 3.47.2 (public domain), xz 5.8.5 (0BSD). No whole
upstream file is stored; the three prompts that quote most of a very large function (`luaV_execute`,
`sqlite3Insert`, `sqlite3RunParser`) are left out and can be regenerated with `bprompts`. Nothing of
x264 is in the repository. Harnesses, inputs, drivers and generators are this repository's own code.
