# Tuning by measurement: a first experiment

gpucc compiles a file in a fraction of a second. So instead of deciding by rule what runs fast on a
CPU, we can build many variants of the hot code, time each on the machine at hand, and keep the
fastest. This is the first experiment of that kind: does it pay, how much, and which knobs matter.
Measured 2026-12-30 on a Ryzen 9 8945HX (Zen 4), gcc 16.2.1 as the reference, gpucc on branch
`autotune` (hip-port at 49cfa59 plus the placement knobs). The harness is `scripts/autotune/`
(see its README for how to run it).

## Result in short

- **Where the code lands matters more than anything else that was searched, and gpucc did not
  control it.** Shifting a function by 0 to 63 bytes changes the run time of the same instructions
  by up to 1.87x (`sum_u32`), 1.27x (`count_if`), 1.13x (`xorshift_mix`), 1.09x (`byte_scale`),
  1.05x (`stencil_f32`), 1.03x (`dot_i32`); the other six kernels move by 1% or less. That spread
  is the error bar on every run-time number measured on this project so far: an unrelated change
  that makes a function a few bytes longer can move a loop from a good position to a bad one.
- **One rule recovers what the per-kernel search finds.** Aligning functions to 64 bytes and loop
  heads to 32 gives a geometric-mean speedup of 1.075 over the twelve kernels, the searched offset
  per kernel 1.076. The search was needed to find the rule, not to apply it.
- **Searching optimizer passes found two real cases where a pass costs time**, each on one
  kernel: `dot_i32` runs 1.20x faster without the "XMM copy cleanup" pass, `sum_u32` another 1.07x
  faster without loop inversion (2.00x over the default together with placement). Every other
  pass on every other kernel is neutral or needed.
- **Three of twelve kernels gain, confirmed on a second input:** `sum_u32` 2.00x, `count_if`
  1.27x (1.20x on the second input), `dot_i32` 1.20x. Nine kernels: nothing above the noise.
- **zstd, inlining limits:** raising `GPUCC_INLINE_MAX_TOKS` from 96 to 384 gains 3% to 3.5% on two
  of three inputs and nothing on the third, for 9% more code. No placement rule and no pass switch
  moves zstd by more than 1%.
- The remaining distance to gcc is not a tuning matter: after tuning the kernels are still 1.0x to
  11.9x of `gcc -O3` and up to 31x of `gcc -O3 -march=native` (vectorization).

## Method

Twelve loop kernels (those of `tests/hip/loops.c`), each in its own file so that each can be
compiled under its own settings, and a driver that times each one and prints a checksum
(`scripts/autotune/kernels/`). A variant is rejected if its checksum differs from that of
`gcc -O1 -ffp-contract=off`. Runs are pinned to one core, hold the project's timing lock, and every
round runs each program once in a new random order; the minimum over the rounds counts (5 rounds
while searching, 10 for confirmation). Winners are measured again from scratch against the default,
on the search input A (arrays of 2^20 elements, 1 to 8 MB each) and on input B (an eighth of the
size, other data, matrix 128 instead of 256, grid 384 instead of 1024).

The driver reports wall time and user-mode CPU cycles (`perf_event_open`). All numbers below are
millions of cycles ("Mcycles"); at this machine's clock 210 Mcycles is about 41 ms.

### Noise

The same binary, copied four times and treated as four variants, 8 groups of 5 runs. The machine
was in use by other jobs throughout (load 4 to 8 of 32 threads).

| what is compared | cycles | wall time |
|---|---:|---:|
| largest difference between group minima, worst kernel | 0.6% | 1.6% in a quiet minute, 6.4% in a busy one |
| worst single run over best run, worst kernel | 1.05 | 1.58 |

So the cycle count is the metric, the noise of a minimum of 5 is taken as 1%, and a gain below 2%
is not a result. Two exceptions were seen later and are the reason the confirmation runs exist:
`sum_u32` in its fast placements (about 1.1 cycles per element) came out between 109 and 116
Mcycles in different measurements of nominally equal variants, and a whole program (zstd) varies
by 0.3% to 1.2% between minima, 3% at compression level 9.

## 1. Placement

(Since then the knobs of this section have become fields of the target table, and the znver4 target
aligns functions to 64 and loop heads to 32 by default: [target.md](target.md). The variables still
work as overrides and mean what they mean here; the measurements below were taken with the old
default, functions at 16 and loops unaligned.)

New opt-in knobs (default behaviour and object code unchanged): `GPUCC_FUNC_ALIGN=16|32|64`
aligns function starts and `.text`; `GPUCC_FUNC_PAD=n` starts every function n bytes after an
aligned address; `GPUCC_LOOP_ALIGN=16|32|64` pads loop heads (targets of backward jumps) with NOPs;
`GPUCC_LOOP_ALIGN=1` ("fit") moves only a loop of at most 64 bytes that would lie across a 64-byte
line. With one kernel per file, `GPUCC_FUNC_ALIGN=64 GPUCC_FUNC_PAD=k` for k = 0..63 puts the
kernel at every position within a 64-byte line, independent of what else is linked.

Minimum of 5 runs per variant; "head" is the address of the innermost loop modulo 64, then its
length in bytes.

| kernel | default (head+len) | best offset | worst offset | worst / best |
|---|---:|---:|---:|---:|
| byte_scale | 232.8 (27+75) | 232.0 (2+75) | 252.7 (55+75) | 1.09 |
| count_if | 479.8 (59+51) | 376.8 (8+51) | 480.1 (59+51) | 1.27 |
| dot_f64 | 189.5 (6+48) | 189.4 (3+48) | 189.9 (56+48) | 1.00 |
| dot_i32 | 251.2 (6+33) | 244.6 (53+33) | 251.4 (6+33) | 1.03 |
| histogram | 128.0 (47+35) | 127.1 (39+35) | 128.2 (63+35) | 1.01 |
| matmul_f64 | 270.3 (26+88) | 269.6 (61+88) | 270.9 (39+88) | 1.00 |
| nbody_f64 | 173.8 (38+182) | 173.8 (58+182) | 174.1 (39+182) | 1.00 |
| prefix_sum | 126.0 (43+42) | 125.9 (4+42) | 126.0 (55+42) | 1.00 |
| saxpy_f32 | 210.2 (35+48) | 210.0 (14+48) | 210.3 (34+48) | 1.00 |
| stencil_f32 | 440.5 (3+202) | 440.4 (3+202) | 461.3 (62+202) | 1.05 |
| sum_u32 | 209.9 (47+23) | 112.0 (24+23) | 209.9 (62+23) | 1.87 |
| xorshift_mix | 172.9 (23+73) | 167.9 (60+73) | 189.2 (63+73) | 1.13 |

The default build happened to put two kernels (`count_if`, `sum_u32`) at their worst position.
That is chance: when the driver was still compiled by gpucc instead of gcc, a change that touches
no kernel, `sum_u32` took 23 ms; with the gcc-built driver in front of it, 41 ms.

What the sweeps look like, time relative to the best position against the loop head's address
modulo 64:

- `sum_u32` (loop of 23 bytes, six instructions): 1.00 to 1.06 for heads 0 to 41, 1.87 for every
  head from 42 to 63. 42 is the first position at which the loop no longer fits in the line
  (42 + 23 > 64). Inside one line it runs at about 1.1 cycles per element, across two lines at 2.0.
- `byte_scale` (75 bytes) and `stencil_f32` (202 bytes): flat, except heads 54 to 63 (1.09) and
  58 to 63 (1.05).
- `xorshift_mix` (73 bytes): 1.03 almost everywhere, 1.00 at heads 58 to 61, 1.08 at 56 and 57,
  1.13 at 62 and 63.
- `count_if` (51 bytes, a conditional branch inside): no simple shape. It changes in steps of two
  bytes between 1.00 and 1.27; the good positions are heads 0, 1, 4, 5, 8, 9, 12, 13.

### One rule against the search

Is a single rule for all loops as good as searching each kernel's offset? Speedup over the default,
minimum of 10 runs, input A (input B in brackets where it differs by more than 0.02):

| kernel | functions at 64 | + loops at 16 | + loops at 32 | + loops at 64 | + "fit" | searched offset |
|---|---:|---:|---:|---:|---:|---:|
| byte_scale | 0.92 | 1.00 | 1.00 | 1.00 | 0.92 | 1.00 |
| count_if | 1.00 | 1.28 (1.18) | 1.28 (1.18) | 1.28 (1.18) | 1.28 (1.18) | 1.28 (1.18) |
| sum_u32 | 1.00 | 1.00 | 1.87 (1.47) | 1.81 (1.47) | 1.84 (1.62) | 1.81 (1.48) |
| xorshift_mix | 0.99 | 0.99 | 0.99 | 1.00 | 0.99 | 1.03 |
| dot_i32 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.02 |
| the other seven | 1.00 | 1.00 | 0.99 to 1.00 | 1.00 to 1.01 | 1.00 | 0.99 to 1.00 |
| geometric mean, A | 0.992 | 1.020 | 1.075 | 1.072 | 1.066 | 1.076 |
| geometric mean, B | 0.994 | 1.015 | 1.048 | 1.049 | 1.049 | 1.051 |

- Aligning loop heads to 16, the traditional rule, does not help `sum_u32`: a 23-byte loop at
  address 48 still crosses the line.
- Aligning to 32 or 64 gets all of it. "Fit" was written after the sweep to pad only where the
  sweep says it matters; it misses `byte_scale`, whose loop is longer than a line and is slow when
  its head sits in the last ten bytes of one. Loop alignment 32 is the better rule.
- Aligning only the functions to 64 makes `byte_scale` 8% slower: it moves that loop's head to 59.
  Function alignment without loop alignment is a lottery like any other placement.
- Cost on zstd: `.text` +4% (668 to 697 KB) for functions and loops at 32, +10% for 64 and 64.
- `sum_u32` on input B gains 1.47 instead of 1.87 from placement alone. Not understood; with loop
  inversion also off (section 2) it is 2.00 on both inputs.

## 2. Optimizer passes

`GPUCC_OPT2` was a mask of twelve passes when this was measured (it has 32 bits now and a second mask,
`GPUCC_OPT2B`: see [daemon.md](daemon.md); the 16-bit masks quoted below also switch off every pass
added since, so today the same experiment is `0xFFFFFF7F` for `65407`, and the harness searches with
the high bits set). Search: drop each pass in turn, keep the best drop if it
gains more than 2%, repeat from there. A different mask gives different code of different length,
which moves the loop; to keep placement out of the comparison every mask is scored at the best of
six start offsets (0, 11, 22, 33, 44, 55 with functions at 64), and so is the full mask it is
compared with.

Time with one pass dropped, relative to all passes on (minimum of 5 runs at each of the six
offsets; the search was run twice and the two tables agree within 0.03, except the `sum_u32` row,
whose baseline came out 6% apart between the runs and where loop inversion read 0.96 the first time):

| kernel | push/pop | copy prop. | dead code | jump-to-next | narrowing | loop inversion | indexed addr. | XMM cleanup | branch threading | if-conversion | return regs | rotates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| byte_scale | 1.00 | 1.13 | 1.35 | 1.00 | 2.05 | 1.05 | 1.07 | 1.09 | 2.67 | 2.67 | 1.09 | 1.00 |
| count_if | 1.00 | 1.66 | 1.73 | 1.00 | 2.13 | 1.04 | 1.22 | 1.08 | 1.66 | 1.42 | 1.00 | 1.00 |
| dot_f64 | 3.98 | 1.00 | 1.22 | 1.00 | 1.67 | 1.00 | 1.00 | 1.38 | 1.00 | 1.00 | 1.00 | 1.00 |
| dot_i32 | 1.47 | 1.26 | 1.68 | 1.00 | 2.73 | **0.92** | 1.49 | **0.84** | 1.00 | 1.00 | 1.00 | 1.00 |
| histogram | 1.99 | 1.31 | 1.98 | 1.00 | 2.68 | 1.00 | 1.33 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| matmul_f64 | 1.78 | 1.37 | 1.66 | 1.00 | 2.72 | 1.04 | 1.12 | 1.20 | 1.00 | 1.00 | 1.00 | 1.00 |
| nbody_f64 | 2.77 | 1.00 | 1.11 | 1.00 | 1.77 | 1.00 | 1.07 | 1.61 | 1.00 | 1.00 | 1.00 | 1.00 |
| prefix_sum | 1.51 | 1.61 | 1.92 | 1.00 | 3.00 | 1.00 | 1.64 | 1.00 | 1.00 | 1.00 | 1.08 | 1.00 |
| saxpy_f32 | 3.40 | 1.83 | 2.25 | 1.00 | 3.21 | 1.00 | 1.50 | 1.33 | 1.00 | 1.00 | 1.00 | 1.00 |
| stencil_f32 | 2.06 | 1.33 | 1.55 | 1.00 | 2.14 | 1.00 | 1.19 | 1.16 | 1.00 | 1.00 | 1.00 | 1.00 |
| sum_u32 | 1.37 | 1.82 | 2.57 | 0.97 | 5.12 | **0.91** | 1.89 | 0.98 | 0.99 | 0.98 | 0.97 | 0.98 |
| xorshift_mix | 1.02 | 1.42 | 1.50 | 1.00 | 1.90 | 0.97 | 1.21 | **0.97** | 1.00 | 1.00 | 0.99 | 0.99 |

No variant was rejected for a wrong checksum. Accepted by the search:

- `dot_i32` without XMM copy cleanup: 250 to 210 Mcycles. The pass (which also forwards integer
  copies) folds `movslq (%r14,%rax,4),%rax; mov %rax,%r11; movslq %ebx,%rax` into one load
  straight into `%r11`. The loop gets two instructions shorter and 16% slower. Nothing in the
  instruction listing says why; this is exactly the kind of case no rule would predict. With that
  pass off, dropping loop inversion as well makes it 1.34x slower, so the two do not add.
- `sum_u32` without loop inversion: the loop keeps its test at the top and an unconditional jump
  at the bottom, one branch more per iteration, and runs at 1.05 cycles per element on both inputs.
- `xorshift_mix` without XMM copy cleanup: 2.8% in the search, 2.5% and 1.8% in the confirmation,
  which is below the bar on the second input. Not accepted.

## 3. Confirmation

The winners (best placement, or placement plus pass mask where the mask gained more than 2%),
measured again from scratch, minimum of 10 interleaved runs. "Confirmed" means faster than the
default by more than 2% on both inputs.

| kernel | A default | A tuned | A speedup | B default | B tuned | B speedup | confirmed | winning settings |
|---|---:|---:|---:|---:|---:|---:|---|---|
| byte_scale | 232.9 | 232.4 | 1.00 | 232.4 | 231.6 | 1.00 | no | keep the default |
| count_if | 480.5 | 377.1 | 1.27 | 399.4 | 333.1 | 1.20 | yes | function at 64, offset 13 (any loop alignment does the same) |
| dot_f64 | 190.4 | 190.0 | 1.00 | 189.0 | 189.0 | 1.00 | no | keep the default |
| dot_i32 | 251.1 | 210.0 | 1.20 | 251.8 | 210.1 | 1.20 | yes | `GPUCC_OPT2=65407` (no XMM copy cleanup), offset 24 |
| histogram | 127.2 | 127.6 | 1.00 | 126.7 | 126.3 | 1.00 | no | keep the default |
| matmul_f64 | 270.3 | 270.3 | 1.00 | 270.6 | 269.7 | 1.00 | no | keep the default |
| nbody_f64 | 173.8 | 173.8 | 1.00 | 173.8 | 173.8 | 1.00 | no | keep the default |
| prefix_sum | 125.9 | 125.9 | 1.00 | 125.9 | 125.9 | 1.00 | no | keep the default |
| saxpy_f32 | 210.1 | 210.0 | 1.00 | 209.9 | 209.9 | 1.00 | no | keep the default |
| stencil_f32 | 440.6 | 440.5 | 1.00 | 435.5 | 435.5 | 1.00 | no | keep the default |
| sum_u32 | 209.9 | 105.1 | 2.00 | 209.8 | 105.0 | 2.00 | yes | `GPUCC_OPT2=65503` (no loop inversion), offset 60 |
| xorshift_mix | 172.1 | 167.9 | 1.02 | 170.8 | 167.8 | 1.02 | no | keep the default (offset 5 gains 2.5% and 1.8%) |

Geometric mean over the twelve, counting only the three confirmed gains: 1.097 on input A, 1.092
on B.

Against gcc, input A. gcc compiled the same files one at a time (no inlining into the driver), with
`-ffp-contract=off` so that the checksums are comparable.

| kernel | gcc -O3 | gcc -O3 -march=native | default / -O3 | tuned / -O3 | default / native | tuned / native |
|---|---:|---:|---:|---:|---:|---:|
| byte_scale | 79.6 | 16.9 | 2.93 | 2.92 | 13.77 | 13.74 |
| count_if | 31.7 | 12.3 | 15.15 | 11.89 | 38.97 | 30.58 |
| dot_f64 | 189.8 | 189.8 | 1.00 | 1.00 | 1.00 | 1.00 |
| dot_i32 | 187.7 | 34.1 | 1.34 | 1.12 | 7.37 | 6.16 |
| histogram | 67.2 | 68.2 | 1.89 | 1.90 | 1.87 | 1.87 |
| matmul_f64 | 40.2 | 31.7 | 6.72 | 6.72 | 8.52 | 8.52 |
| nbody_f64 | 45.8 | 38.0 | 3.79 | 3.80 | 4.57 | 4.57 |
| prefix_sum | 70.9 | 70.4 | 1.78 | 1.78 | 1.79 | 1.79 |
| saxpy_f32 | 38.8 | 39.1 | 5.42 | 5.42 | 5.37 | 5.37 |
| stencil_f32 | 38.5 | 28.8 | 11.46 | 11.45 | 15.32 | 15.32 |
| sum_u32 | 35.5 | 21.2 | 5.91 | 2.96 | 9.91 | 4.96 |
| xorshift_mix | 167.8 | 167.8 | 1.03 | 1.00 | 1.03 | 1.00 |

## 4. zstd: inlining limits on a whole program

`scripts/autotune/zstd_tune.py`: zstd 1.5.6 built as in `scripts/bench_runtime_hip.py`, one gpucc
process per setting for all 32 files, a round trip timed in cycles (compress plus decompress).
Search input: the first 8 MB of the SQLite amalgamation (C source text) at level 3. One knob changed
at a time from the current setting; the current setting runs under three labels in every step and
the spread of those three minima is the noise for that step. Minimum of 10 interleaved runs.

Step 1, from the default (noise 1.2%), total relative to the default:

| setting | compress | decompress | total | `.text` KB |
|---|---:|---:|---:|---:|
| `GPUCC_INLINE_MAX_TOKS=384` | 1414 | 802 | 0.958 | 726 |
| `GPUCC_INLINE_MAX_TOKS=512` | 1414 | 807 | 0.960 | 736 |
| `GPUCC_INLINE_MAX_TOKS=256` | 1467 | 806 | 0.982 | 707 |
| default (96) | 1510 | 804 | 1.000 | 668 |
| `GPUCC_INLINE_MAX_TOKS=1024` | 1439 | 976 | 1.043 | 762 |
| `GPUCC_INLINE_MAX_TOKS=64` | 1946 | 806 | 1.189 | 608 |
| `GPUCC_INLINE_MAX_TOKS=32` | 2217 | 1018 | 1.398 | 576 |
| `GPUCC_INLINE_BUDGET=1024` / `256` | 1723 / 2113 | 805 / 967 | 1.092 / 1.331 | 656 / 630 |
| `GPUCC_INLINE_GROWTH=1` / `2` | 1698 / 1568 | 804 / 805 | 1.081 / 1.025 | 656 / 666 |
| `GPUCC_INLINE_COLD_TOKS=32` | 1581 | 1015 | 1.122 | 646 |
| `GPUCC_INLINE_SMALL=0` (no inlining) | 4185 | 2155 | 2.740 | 601 |
| `GPUCC_INLINE_LOOPS=1`, budget 8192 or 16384, growth 3, 5, 6, 7, cold 64, 192, 512 | | | 0.995 to 1.009 | |
| functions at 32 or 64, loops at 16, 32, 64, "fit" | | | 0.990 to 1.000 | 674 to 735 |
| one optimizer pass dropped (best: return-value registers 0.985; worst: push/pop 1.196) | | | 0.985 to 1.196 | |

Step 2, from `GPUCC_INLINE_MAX_TOKS=384` (noise 0.3%): the best further change is
`GPUCC_INLINE_COLD_TOKS=192` at 0.991; nothing reaches 2%, so the search stops. With the limit at
384 no placement rule and no pass drop gains more than 0.5% either.

Confirmation, default against `GPUCC_INLINE_MAX_TOKS=384`, minimum of 10 interleaved runs:

| input | gcc -O3 | gpucc default | same binary again | tuned | speedup | default / gcc | tuned / gcc |
|---|---:|---:|---:|---:|---:|---:|---:|
| A: 4 MB synthetic (the data of `bench_runtime_hip.py`), level 3 | 241 | 1248 | 1249 | 1213 | 1.029 | 5.17 | 5.03 |
| B: 8 MB C source, level 3 (the search input) | 693 | 2244 | 2254 | 2169 | 1.035 | 3.24 | 3.13 |
| C: 8 MB C source, level 9 | 491 | 2155 | 2088 | 2095 | 0.997 | 4.25 | 4.27 |

A gain of 3% on two inputs, none on the third (where the same binary differs from itself by 3%),
for 8.7% more code. The limits in `docs/inlining.md` were set by hand to within a few percent of
what the search finds; the hand-set limits are the cliff edges (64 tokens, budget 1024, growth 1
are each 8% to 19% worse), and beyond them the surface is flat. The gain is all in compression;
the 1024 limit makes decompression 21% slower.

## 5. Where the time of a search goes

| experiment | variants | gpucc processes (files) | compile | link | timing runs | waiting for the timing lock |
|---|---:|---:|---:|---:|---:|---:|
| placement sweep, GPU not contended | 68 programs | 69 (816) | 14.8 s | 1.2 s | 197.9 s (341 runs) | 17.6 s |
| pass search, first run | 150 programs | 145 (1013) | 80.2 s | 2.6 s | 589.0 s (751 runs) | 356.3 s |
| pass search, second run, GPU busy | 156 programs | 214 (1146) | 428.6 s | 2.8 s | 744.8 s (781 runs) | 41.6 s |
| zstd, one step plus confirmation | 45 builds | 45 (1440) | 140.6 s | 2.2 s | 281.1 s (593 runs) | 51.4 s |

- Undisturbed, a gpucc process for the twelve kernel files takes 0.21 s and one for zstd's 32
  files 0.31 s. A variant then costs about 0.2 s to compile, 0.02 s to link and 2.9 s to time
  (five runs of 0.58 s): **the search is bound by running the code, 13 to 1**, not by compiling.
  Per-file knob overrides (so that different settings share one gpucc process) would save at most
  the 6% that is compile time, so they were not built.
- When other jobs use the GPU, each gpucc process waits for the GPU lock and the same compiles
  take 2 to 3.5 s each. That is contention on this machine today, not a property of the method,
  but it is where batching by setting would pay.
- The driver runs all twelve kernels in one process, so one run times twelve variants. A search
  over one function at a time would cost twelve times the runs.

## What did not work, and what went wrong on the way

- Wall time as the metric: on this shared machine minima of 5 runs differed by up to 6% for an
  unchanged binary. Cycle counts brought that to 0.6%.
- Taking the timing lock run by run: other jobs hold it for whole benchmark scripts, and the first
  sweep finished three of five rounds in half an hour. The harness now holds the lock for a whole
  measurement (2 to 10 minutes).
- The first zstd search measured its noise in separate lock holds, got 75% (another job's load
  during one of them) and accepted nothing; the first step also showed the default 4% slower than
  two dozen neutral variants. Noise is now measured inside each step with three copies of the
  current setting.
- The first pass search used a 6% threshold (a default left over from the wall-time runs). It was
  repeated with 2%; the repeat is what sections 2 and 3 report.
- "Fit" (pad only loops that would cross a line) looked like the minimal rule and is not: it
  leaves `byte_scale` at a slow position.
- `/tmp` filled up once during the runs (other jobs): one gpucc process left three empty object
  files and one result file was copied empty. The harness now treats an empty object as a failed
  compile and retries.

## What was not measured

- The number of locals kept in registers: it is a constant in the code generator, not a knob, and
  another branch is replacing that allocator.
- Larger subsets of passes than greedy drop-one reaches, and add-one from an empty mask.
- Inlining knobs on anything but zstd; placement and passes on Lua, SQLite, zlib, mbedTLS.
- Other CPUs. The line-crossing penalty is a property of this core's front end; the positions and
  factors will differ elsewhere, which is the argument for measuring.
- Interaction of two tuned functions in one program beyond the twelve kernels linked together
  (the confirmation run is that program, so for these twelve it is covered).
- Why `dot_i32` is faster with two more instructions, and why `count_if` depends on its position
  in steps of two bytes.
- Wall-time confirmation of the winners; the cycle counts were not cross-checked against time
  beyond the noise experiment.

## Conclusion

Measurement-driven tuning buys, on this CPU and these programs: 2.0x, 1.27x and 1.20x on three of
twelve small loops, nothing on the other nine, and 3% on zstd. In geometric mean over the kernels,
10%. Of that, about 7.5 points come from placement, and a fixed rule gets them without any search.

Which knobs matter:

1. **Code placement**, by a wide margin, and mostly as a source of error: a 1.9x swing that
   nothing controlled. The cheap consequence is a default, not a search: functions at 64 and loop
   heads at 32, for about 4% more code. That should be decided on the larger programs first (on
   zstd it neither helps nor hurts), and until it is in, run-time comparisons between compiler
   versions on small loops need either that setting or a sweep over offsets.
2. **Pass switches**: two findings in 144 kernel-pass pairs. They are better read as bug reports
   against two passes (XMM copy cleanup's copy forwarding on `dot_i32`, loop inversion on a
   23-byte loop) than as a reason to tune masks per function.
3. **Inlining limits**: already near the optimum for zstd; 3% left.

Is it worth building into the compiler? As a routine "compile fast, profile, re-tune the hot few
percent" mode, not yet: the per-function winnings are concentrated in very small loops, and the
largest effect is fixed better by a rule. As a tool for the people working on the compiler, yes,
now: it found the placement rule, measured the error bar everyone has been working inside, and
pointed at two passes that cost time, in an afternoon. The cases where it would earn its place as
a user-facing mode are the ones no rule predicts, like `dot_i32`; this experiment found one in
twelve kernels, and the kernels will change as the register allocator and the loop optimizer land.

What a routine mode would need:

- Knobs per function instead of per process (an attribute or a side file read by the compiler),
  so that tuned and untuned functions can share a file. Here each kernel had to be its own file.
- A profile to pick the hot few functions, and a way to time a function in place: this experiment
  relied on a driver that times each kernel and checks its result. For a real program that means a
  sampling profile plus a replayable workload, and the checksum becomes the program's own tests.
- A quiet core. Cycle counting made a shared machine usable, but the search still spends 13 times
  longer running variants than compiling them; the compiler's speed is not the limit, the
  workload's run time is.
- Stored results keyed by function and CPU model, so that a rebuild reuses them and only changed
  hot functions are searched again.
