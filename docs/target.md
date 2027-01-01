# The target table

gpucc describes the processor it compiles for as data: one table of numbers
(`src/target_desc.hpp`), with presets and per-field overrides. A decision in the compiler that
depends on the processor reads a field of the table instead of a constant.

## Choosing a target

| | |
|---|---|
| `--target=<preset>[,field=value,...]` | a preset, a list of fields, or both: `--target=znver4,loop_align=0`, `--target=l2_kb=512` |
| `-march=<cpu>` | gcc's spelling: `znver4`, `native`, `x86-64` or `generic`; other names are ignored |
| `-mtune=<cpu>` | the same, but the instruction sets stay as they were |
| `GPUCC_TARGET=<same syntax as --target>` | default from the environment; options on the command line win |
| `--print-target` | print the resulting table and exit; `*` marks values that differ from `generic` |

Presets:

* `znver4`: AMD Zen 4. **The default of this build.** Its output needs a CPU with BMI1, BMI2,
  LZCNT, POPCNT and MOVBE (any x86-64-v3 processor has them).
* `generic`: baseline x86-64. The output runs on every x86-64 processor.
* `native`: the instruction sets and cache sizes this machine reports, on top of the preset whose
  tuning fits its vendor.

An unknown preset or field name is an error. Single fields can also be set through the older
environment variables listed under "Environment overrides"; they are applied last.

With `-mcmodel=kernel` no instruction-set extension is used and nothing is padded beyond the
16-byte function alignment, whatever the table says: kernel builds state their own placement
(`-falign-loops=1`) and must not depend on the build machine's CPU. `-mno-sse` keeps the
vectoriser off, as before. Both rules are part of the one list of what kernel mode switches off
(`cf_target_ext`, `cf_vectorize` in `src/common.cuh`; table in [linux-kernel.md](linux-kernel.md)).

## How a field reaches a decision

```
--target / -march / GPUCC_TARGET  ->  TargetDesc (host, all fields)        gpucc_target()
                                       |  target_cfg(): the fields GPU stages read, clamped
                                       v
                                      TargetCfg (20 bytes, src/common.cuh)
                                       |-- copied into every TuEnv (TuEnv::tgt): front end, code generator,
                                       |   switch lowering, ELF layout
                                       '-- passed by value to the lowering kernel (k_arch_d_lower_x86)
```

* Host stages (driver, profile reader, vectoriser switch) read `gpucc_target()`.
* GPU stages read `TargetCfg`. Nothing on the device reads the environment.
* The inliner's four limits travel as before in the bit fields of `compile_flags`, filled from the
  table; the if-conversion field becomes a bit of the optimizer's pass mask.
* The daemon: options travel in the request's argument list; the client also sends `GPUCC_TARGET`
  and every override variable with each request, and the server clears them before applying the
  request's values, so one request never sees another's. The target is part of the key under which
  precompiled headers are cached.

To add a consumer: read the field from `gpucc_target()` on the host; for device code add a member
to `TargetCfg`, fill it in `target_cfg()`, and read `env.tgt.<member>` (or the kernel argument).
To add a field: one line in `GPUCC_TARGET_FIELDS` (name, generic value, znver4 value, description).

## Fields that are consumed

| field | generic | znver4 | read by |
|---|---:|---:|---|
| `bmi2` | 0 | 1 | instruction selection: `shlx/shrx/sarx`, `rorx` |
| `bmi1` | 0 | 1 | instruction selection: `andn`, `tzcnt` |
| `lzcnt` | 0 | 1 | instruction selection: `lzcnt` |
| `movbe` | 0 | 1 | instruction selection: `movbe` |
| `popcnt` | 0 | 1 | code generator: `popcnt` for `__builtin_popcount*`, else an in-line bit count |
| `avx2`, `vector_bits` | 0, 128 | 1, 256 | the loop vectoriser runs only with `avx2` and at least 256 bits |
| `fma` | 0 | 1 | `fma()` as one instruction, and the contraction of `a*b+c` where it is allowed ([below](#fused-multiply-add)) |
| `mem_renaming` | 0 | 1 | instruction selection and the combiner: a load from a frame slot is not folded into `rorx` / `movbe` or an arithmetic op (see below) |
| `func_align` | 16 | 64 | ELF layout: alignment of function starts and of `.text` |
| `func_pad` | 0 | 0 | ELF layout and lowering: start functions this far after an aligned address (measurement only) |
| `loop_align` | 0 | 32 | lowering: NOP padding in front of loop heads |
| `loop_align_max_pad` | 255 | 15 | lowering: skip a head that needs more padding, unless a short loop would cross a line |
| `loop_align_max_ops` | 0 | 16384 | lowering: no loop alignment in larger functions (0: no limit) |
| `jtab_line` | 0 | 0 | lowering: 1: NOPs keep the code in front of a jump table inside one 64-byte line; 2: also move a dispatch block to the only jump that leads to it ([placement.md](placement.md)); needs `func_align` 64 |
| `memcpy_inline_max` | 64 | 64 | code generator: largest constant-size `memcpy` / `memset` expanded in line |
| `jtab_min_cases`, `jtab_density`, `jtab_max_entries` | 5, 4, 1024 | same | switch lowering (both sites): when a jump table is used |
| `cmov_max_ops` | 4 | 4 | optimizer: 0 switches if-conversion off, 1 allows one-op arms, 2 to 4 also the combiner's longer arms and `&&` chains ([combiner.md](combiner.md)) |
| `inline_max_toks`, `inline_cold_toks`, `inline_budget`, `inline_growth` | 96, 96, 4096, 4 | same | inliner ([inlining.md](inlining.md)) |
| `inline_hot_max_toks`, `inline_hot_budget`, `inline_short_call`, `inline_heavy_call`, `inline_cold_max_toks`, `hot_loop_align`, `loop_align_min_trip`, `branch_bias_keep` | 384, 8192, 64, 1024, 24, 16, 4, 95 | same | `-fprofile-use` ([profile.md](profile.md)) |

Every other field (register counts, cache sizes, widths, latencies, window sizes, `adx`, `avx512`,
`sha`, `vaes`, `gfni`, `mul_to_shift_add`, `prefetch_dist`, `fuse_cmp_jcc`, ...) is described and
printed but has no reader yet. The pipeline numbers of `znver4` come from public descriptions of
the core and were not measured here.

### Environment overrides

Applied after the preset and the options, so that tuning scripts and old command lines keep
working. Each sets one field.

| variable | field |
|---|---|
| `GPUCC_FUNC_ALIGN`, `GPUCC_FUNC_PAD` | `func_align`, `func_pad` |
| `GPUCC_LOOP_ALIGN` | `loop_align`; as before it means every loop head: it also lifts `loop_align_max_pad` and `loop_align_max_ops` unless their variables are set |
| `GPUCC_LOOP_ALIGN_MAX_PAD`, `GPUCC_LOOP_ALIGN_MAX_OPS` | `loop_align_max_pad`, `loop_align_max_ops` |
| `GPUCC_JTAB_LINE` | `jtab_line` |
| `GPUCC_MEMCPY_INLINE_MAX` | `memcpy_inline_max` |
| `GPUCC_INLINE_MAX_TOKS`, `GPUCC_INLINE_COLD_TOKS`, `GPUCC_INLINE_BUDGET`, `GPUCC_INLINE_GROWTH` | the four inliner limits |
| `GPUCC_PGO_INLINE_TOKS`, `GPUCC_PGO_INLINE_BUDGET`, `GPUCC_PGO_INLINE_WORK`, `GPUCC_PGO_HEAVY`, `GPUCC_PGO_COLD_TOKS`, `GPUCC_PGO_LOOP_ALIGN`, `GPUCC_PGO_ALIGN_MIN_TRIP`, `GPUCC_PGO_BIAS` | the eight profile thresholds, in the order of the table above |
| `GPUCC_VECTOR_ISA` | `avx2` (1 for `avx2`, 0 for anything else) |

Switches that are not properties of a processor stay what they were: `GPUCC_OPT2`,
`GPUCC_INLINE_SMALL`, `GPUCC_INLINE_LOOPS`, `GPUCC_VECTORIZE`, `GPUCC_VECTOR_UNROLL`, `GPUCC_PGO`.

## Fused multiply-add

With `fma` in the table, two things happen.

**`fma()` is one instruction, always.** `fma`, `fmaf`, `__builtin_fma` and `__builtin_fmaf` become `vfmadd`; a negated operand
goes into the instruction (`vfmsub`, `vfnmadd`, `vfnmsub`), and so do a load and a constant. In a vectorised loop it is the packed
form. The result is that of the C library to the last bit. The library's `fma` sets no `errno`, so there is no condition (gcc 16
does the same, also without `-fno-math-errno`). The call stays when the target has no FMA (`--target=generic`, `-mno-fma`), when the
program defines or hides the name, and through a function pointer. `-fma(a, b, c)` keeps its negation: folding it, as gcc does,
gives the other zero when the sum is exactly zero.

**`a * b + c` is contracted when the options allow it**: the product is then not rounded, and the last digits differ from separate
operations. The rules are gcc's:

| options | contracted |
|---|---|
| none of the following (the default) | no: the results are those of plain x86-64, which is what they are compared with |
| `-ffp-contract=fast`, `-ffast-math` | yes, also with `-std=c11` |
| `-march=znver4`, `-march=native`, `-mfma` | yes, unless the last `-std=` is an ISO one (`-std=c11`, `-ansi`; `-std=gnu11` is not) |
| `-ffp-contract=off` | never, whatever else is given, in whatever order |
| `-ffp-contract=on` | no (gcc 16 fuses within one expression; not fusing is always allowed) |
| `-O0`, or no FMA in the target | no |

Differences: gcc contracts under `-ffast-math` only if `-mfma` or an `-march` came with it, because its default target has no FMA; the
default target here has. `-fvectorize-fp-reassoc` and `-fassociative-math` alone fuse only inside the sums they reorder.

Where: in vectorised loops when the expression is translated (`fused()` in `src/gpu_vec_rewrite.hpp`), everywhere else on the finished
IR (`src/gpu_ir_fma.cuh`), which also folds the operands. A product that is used a second time is not fused. Of `a*b + c*d` one
product is, which one is not specified.

Zen 4, measured with loops of a few instructions (cycles of latency): add 3, fused 4, multiply and then add 6. Both ways do two
a cycle. So fusing saves an instruction, makes a chain through the *product* a third faster (`s = s * x + c`), and makes a chain through
the *sum* a third slower (`s += a * b`). Hence a scalar sum that comes round from the iteration before stays apart when its loop has fewer than 20 other
instructions for each such addition, or 60 when it goes through memory (`x[i] += a * b` in a loop over j) (`o2y_chain`). Vectorised sums have several partial sums and are fused.

Tests: `tests/hip/fma.c` (against the C library: NaN, infinities, signed zeros, denormals, overflow, every operand shape),
`tests/hip/fma_own.c`, `tests/hip/fuzz_fma.py` (random programs on small whole numbers, where fusing must change nothing).

Gain of contraction under `-ffast-math`, against `-ffast-math -ffp-contract=off`, no GPU offload, PolyBench LARGE, one run each. Instructions
fall by 5 to 25% where products are added; cycles mostly do not, because Zen 4 is limited there by latency or memory, and single
cycle numbers scatter by 5% or more:

| | instructions | cycles |
|---|---:|---:|
| fdtd-2d | 0.75 | 1.01 |
| heat-3d | 0.80 | 1.00 |
| deriche | 0.87 | 0.93 |
| syr2k, adi | 0.87, 0.88 | 1.00, 1.01 |
| symm | 0.91 | 0.93 to 0.96 |
| gramschmidt | 0.90 | 0.99 |
| n-body | 0.94 | 0.99 |
| oourafft | 0.94 | 0.96 |
| FloatMM, spectral-norm, gemm, 2mm | 1.00 | 1.00 (gemm 0.98) |
| syrk (as before: its sums were fused already) | 0.77 | 1.07 |

## Instruction selection

`ir_target_select()` in `src/gpu_ir.cuh` runs in the lowering kernel on the final IR of each
function, after every optimizer pass, 32 lanes at a time. It looks at pairs of adjacent
instructions and replaces a pair by one instruction of an extension:

| pair | becomes | needs | condition |
|---|---|---|---|
| `mov rcx, X` ; `shl/shr/sar T, cl` | `shlx/shrx/sarx T, T, X` | BMI2 | RCX is not read afterwards |
| `mov D, S` ; `rol D, k` | `rorx D, S, width-k` | BMI2 | |
| `mov D, [mem]` ; `rol D, k` | `rorx D, [mem], width-k` | BMI2 | not a frame slot when `mem_renaming` is set |
| `not T` ; `and T, S` | `andn T, T, S` | BMI1 | |
| `bsr D, S` ; `xor D, 31` (from `__builtin_clz`) | `lzcnt D, S` | LZCNT | EFLAGS are not read afterwards |
| `bsf D, S` (from `__builtin_ctz`) | `tzcnt D, S` | BMI1 | EFLAGS are not read afterwards |
| `mov D, [mem]` ; `bswap D` | `movbe D, [mem]` | MOVBE | not a frame slot when `mem_renaming` is set |

The first instruction becomes a NOP and the second the new one, so positions in the IR, which are
branch targets, stay valid. A pair is never formed across a branch target. "Not read afterwards" is
decided by walking forward through straight-line code until the register is overwritten; anything
else (a use, a jump, a join, inline assembly, 32 instructions) counts as a read. A `bsf` / `bsr`
written in inline assembly is never replaced: it may rely on the destination staying unchanged for
a zero operand, which `tzcnt` / `lzcnt` do not do.

What the pass meets from the optimizer, and why it is safe there (checked when the branches were
merged; tests `tests/hip/target_isa.c`, `tests/hip/cgoto.c` and `tests/hip/tidy.c` under several
field combinations in the gate):

* Jump tables (`IR_JTAB`, used by dense switches and by computed goto) keep their entries as IR ops
  in `.text`. An entry is a branch op: it is never the first op of a pair, and its target is a
  branch target, so no pair is formed across it and no entry is rewritten or moved.
* Functions without a frame address their slots through RSP; the two pairs with a memory operand
  treat RSP like RBP (`mem_renaming`), and the encoders take any base register.
* A shift by CL may or may not write EFLAGS (count 0). The optimizer models that as "neither a use
  nor a definition", so the forward walk does not take such a shift as the end of the flags' life:
  it goes on to the next certain writer. `shlx` never writes the flags, which only removes a
  possible writer; no pass relies on a CL shift writing them.
* Loop alignment pads in front of a loop head, which is a branch target and therefore never inside
  a table or between the two halves of a pair; the padding is NOPs, which leave EFLAGS alone.
* Vector instructions (`IR_VEX`), profile counters and the in-line `sqrtsd` are not pair members.

`GPUCC_OPT2B` bit 5 switches the pass off for a compile whatever the table says
([daemon.md](daemon.md)); the code generator's `popcnt` and the placement fields are not affected.

Because the pass runs after the optimizer, no optimizer pass has to know the new instructions; they
have rows in the optimizer's operand tables (`o2_du`, `o2l_roles`) all the same. The three
encoders know them: the device encoder and the host's in-process encoder through one shared
template (`ir_emit_target_op`), the text emitter in AT&T syntax. Functions that the host encodes
(those with inline assembly) go through the selection first, on the GPU.

**Frame slots and `mem_renaming`.** Zen 4 forwards a store to a following plain
`mov reg, [rbp+disp]` load of the same slot in the renamer, so such a load costs about nothing; a
load folded into `rorx` does not get that. Measured on SHA-256, whose working state lives in frame
slots: with every load folded the program executes 9% fewer instructions and takes 1.7% **more**
cycles. With the field set (znver4) frame-slot loads stay plain moves; set `mem_renaming=0` to fold
them all.

## Placement defaults for znver4

Functions start on 64-byte boundaries; loop heads (targets of backward jumps) are padded to 32
bytes when that takes at most 15 bytes of NOPs; a loop of at most 64 bytes that would otherwise lie
across a cache-line boundary is moved even if it takes more; functions of more than 16,384 IR ops
get no loop alignment.

Why: on this core a short loop that straddles a line runs up to 1.9 times slower than the same loop
inside one line ([autotune.md](autotune.md)), and where a loop lands is otherwise an accident of
everything in front of it.

Measured on 2026-12-30 (cycles: user mode, minimum of 5 pinned runs; other jobs were running on the
machine).

Twelve loop kernels (`scripts/autotune/kernels`), millions of cycles:

| kernel | func 16, loops unaligned (before) | znver4 default | change |
|---|---:|---:|---:|
| byte_scale | 205.3 | 205.8 | |
| count_if | 384.6 | 392.0 | +2% |
| dot_f64 | 189.6 | 189.7 | |
| dot_i32 | 210.8 | 199.9 | -5% |
| histogram | 126.7 | 109.1 | -14% |
| matmul_f64 | 193.4 | 193.7 | |
| nbody_f64 | 153.7 | 153.7 | |
| prefix_sum | 125.9 | 113.7 | -10% |
| saxpy_f32 | 210.4 | 157.8 | -25% |
| stencil_f32 | 273.7 | 273.9 | |
| sum_u32 | 209.9 | 117.7 | -44% |
| xorshift_mix | 172.1 | 168.3 | -2% |
| geometric mean | 1.000 | 0.907 | -9.3% |

Variants tried on the kernels (geometric mean of cycles against the old placement): functions at
64 with loop heads at 32 and no padding limit 0.931 (one kernel landed badly), at 32 with at most
15 bytes 0.906, "fit" only 0.909, at 16 0.907, at 64 0.903. On the five programs (zlib, Lua, zstd,
SHA-256, SQLite workloads of the regression gate): functions at 64 alone 0.990, with loop heads at
32 / 15 bytes 0.989, without the limit 0.992.

Cost:

| | before | znver4 default | loop heads at 32, no limits |
|---|---:|---:|---:|
| SQLite `.text` (sqlite3.o + shell.o), bytes | 1,614,089 | 1,684,108 (+4.3%) | 1,721,223 (+6.6%) |
| executed instructions, five programs | 1.000 | 1.002 | 1.006 |
| SQLite lowering stage, ms | 7.3 | 7.9 | 29.2 |
| SQLite GPU time, ms | about 300 | about 302 | about 320 |

x264 (`scripts/suites/speclike.py`, 90 frames) is the one program measured on which the padding
costs more than it gives: 137.87 G instructions and 28.67 G cycles with the defaults against 136.31 G
and 28.52 G with `func_align=16,loop_align=0` (+1.1% instructions, +0.5% cycles, minimum of 4 runs):
it enters short loops very often, and the NOPs in front of a loop head are executed on every entry.

3.3 of the 4.3% growth is the function alignment. The padding in front of a loop depends on the
byte position, so a function with aligned loops is lowered by one lane instead of 32; that is what
made the unlimited variant slow to compile, and almost all of it was a handful of very large
functions (`sqlite3VdbeExec` and the like), in which loop alignment measured nothing. Hence
`loop_align_max_ops`. With a profile (`-fprofile-use`), hot loops in such functions are still
aligned through the profile's own marks.

## What the instruction sets bought

Default target against `--target=generic` with the same placement switched off, same day, same
method (millions of instructions; millions of cycles):

| program | instructions generic | znver4 | | cycles generic | znver4 | |
|---|---:|---:|---:|---:|---:|---:|
| zlib | 9888.4 | 9802.9 | -0.9% | 2039.6 | 1971.8 | -3.3% |
| Lua | 113.6 | 113.5 | | 31.8 | 31.7 | |
| zstd | 4799.5 | 4726.7 | -1.5% | 1079.0 | 1049.6 | -2.7% |
| SHA-256 | 3358.8 | 3259.7 | -3.0% | 579.3 | 582.3 | +0.5% |
| SQLite | 621.4 | 621.3 | | 226.1 | 223.1 | -1.3% |

| xz (8 MB, -6, both directions) | 21,760 | 21,760 | | | | |
| x264 (90 frames) | 136,460 | 136,310 | -0.1% | 28,510 | 28,520 | |

(SHA-256 row: with the `mem_renaming` rule, from a later run; the others from the run without
placement changes; xz and x264 from `scripts/suites/speclike.py`, x264 cycles the minimum of 4 runs,
xz cycles not measured repeatably.) For reference, gcc on the same workloads, `-O3` and
`-O3 -march=znver4`, millions of instructions: zlib 5036 / 3935, Lua 62.2 / 61.8, zstd 1700 / 1761,
SHA-256 2051 / 1742, SQLite 346.6 / 352.4, xz 10,450 / 10,460, x264 28,980 / 23,560; the twelve loop
kernels take 0.37 / 0.23 of gpucc's cycles (geometric mean): gcc's own gain from the target is in
vector code, which gpucc's default output does not have. Extension instructions in the znver4 objects: zlib 120, Lua 18, zstd 497,
SQLite 135; in zstd and zlib they are mostly `shlx/shrx` in the bit readers and `tzcnt/lzcnt` in
match-length code. The loop kernels contain none.

## Checks

* `tests/hip/target_isa.c`: every consumer, with operands that stay live, flags read across
  shifts, zero operands, memory operands with and without index, and the same code in a function
  with an asm statement (host encoder). Same output for znver4, generic, native, and through the
  text emitter; in the gate.
* `tests/hip/target_check.sh`: for zlib, Lua, zstd, mbedTLS SHA-256 and SQLite, (1) no instruction
  of any extension and nothing VEX-encoded in `--target=generic` objects, (2) znver4 with its code
  fields set to generic's values gives byte-identical `.text`, so every difference between the two
  targets comes from a consumer, (3) znver4 does use its instruction sets. The gate runs it without
  zstd (one process per file is slow); run it stand-alone for all five.
* The gate also runs three existing tests under four field combinations (alignments with and
  without limits, a function pad, a larger `memcpy` limit, denser jump tables, if-conversion off).

## Not done

* Register counts, cache sizes, pipeline widths and latencies have no reader: the register
  allocator, a future prefetcher or blocking transformation, and cost decisions (multiply by
  shifts, `lea` forms) should take them from here.
* `mul_to_shift_add`, `cmov_max_ops` above 4: the passes have one fixed shape.
* Shifts by a variable count still load the count into RCX when RCX is read afterwards or the
  shift is not directly preceded by that load; the allocator could keep counts out of RCX
  altogether on a BMI2 target.
* `andn` with a memory operand, `bzhi`, `blsr`, `mulx`, `adcx/adox` (multi-precision arithmetic in
  mbedTLS bignum), `sha`, `vaes`, `gfni`: no consumer.
* The vectoriser's unroll factor and guard threshold are not fields yet; AVX-512 is not used.
* The other three back ends (`--arch=A|B|C`) fill no `TargetCfg`.
