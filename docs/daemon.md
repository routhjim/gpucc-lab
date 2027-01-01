# Resident Daemon Mode & `gpucc-client`

Cold-starting a CUDA process incurs ~150–300 ms of driver/context initialization and VRAM pool allocation. For fast edit-compile-test loops, `gpucc` includes a persistent daemon mode and a zero-CUDA pure-C thin client (`build/gpucc-client`, ~18 KB) with `< 0.5 ms` Unix-socket IPC overhead.

---

## Usage

### Automatic (via `gpucc-client`)

`build/gpucc-client` automatically spawns a background `gpucc --daemon` on first use and reuses it on subsequent calls:

```bash
# First call starts the daemon in the background; subsequent calls reuse hot VRAM pools
./build/gpucc-client hello.c -o hello
./build/gpucc-client --outdir /tmp/objs src/*.c

# Stop the background daemon when done
./build/gpucc-client --daemon-stop
```

### Explicit Daemon Control

```bash
# Start daemon manually on a custom socket
./build/gpucc --daemon --daemon-sock /tmp/my_gpucc.sock &

# Send jobs to it using either gpucc-client or GPUCC_DAEMON=1
GPUCC_DAEMON_SOCK=/tmp/my_gpucc.sock ./build/gpucc-client -c foo.c -o foo.o

# Or via gpucc directly
GPUCC_DAEMON=1 ./build/gpucc -c foo.c -o foo.o

# Stop daemon
./build/gpucc --daemon-stop --daemon-sock /tmp/my_gpucc.sock
```

---

## What Stays Cached in VRAM

The daemon maintains a sound `mtime` + `size` + `inode` + directory-validated snapshot of:
- **CUDA context & VRAM memory pools** (eliminates cold driver init and `cudaMalloc` overhead)
- **Host/GPU VFS & Pass-0 directive index**
- **Multi-PCH header snapshots** (unchanged header closures are served in ~0 ms; editing a `.c` file reuses cached headers automatically)

## Environment Variables

| Variable | Effect |
|---|---|
| `GPUCC_DAEMON=1` | Route `gpucc` invocations through the resident daemon |
| `GPUCC_DAEMON_SOCK=<path>` | Override default Unix socket (`/tmp/gpucc_daemon_<uid>.sock`) |
| `GPUCC_INCLUDE_DIR=<dir>` | Override built-in C99/C11 header directory |
| `GPUCC_NO_PCH=1` | Disable automatic Multi-PCH |
| `GPUCC_MAX_PCHS=<N>` | Cap the number of Multi-PCH anchors (`0–32`) |
| `GPUCC_NO_INPROC_ASM=1` | Force external GNU `as` instead of in-process Mini-GAS |
| `GPUCC_NO_PRELOAD=1` | Do not load the device code from the start-up threads (cold runs only; the load then happens inside the PP and Decl stages) |
| `GPUCC_TARGET=<preset>[,field=value,...]` | The processor to compile for (default `znver4`; `generic` for baseline x86-64) and single fields of its description: see [target.md](target.md). The client sends this and the single-field variables (`GPUCC_FUNC_ALIGN`, `GPUCC_LOOP_ALIGN`, `GPUCC_INLINE_*`, `GPUCC_PGO_*`, ...) with every request; `--target` / `-march` travel with the arguments |
| `GPUCC_INLINE_SMALL=0`, `GPUCC_INLINE_MAX_TOKS`, `GPUCC_INLINE_BUDGET`, ... | Inlining of plain static helpers: see [inlining.md](inlining.md) |
| `GPUCC_PGO=<mask>`, `GPUCC_PGO_*`, `GPUCC_PROFILE_FILE`, `GPUCC_PROF_RT` | `-fprofile` / `-fprofile-use`: see [profile.md](profile.md) |
| `GPUCC_OPT2=<mask>`, `GPUCC_OPT2B=<mask>` | Passes of the dataflow optimizer, one bit each (decimal or `0x…`; default all, `GPUCC_OPT2=0` turns the optimizer off): see the table below. For bisecting a miscompile |
| `GPUCC_OPT2C=<mask>` | Switches of the late folds (default `0x3BFF`; `-0x40` and `+0x400` as for `GPUCC_OPT2B`; `0` turns them off): see [latefold.md](latefold.md) |
| `GPUCC_OPT2_ROUNDS=<n>` | Stop the optimizer's driver after `n` rounds (1–15; default no limit), to look at the code in between |
| `GPUCC_OLD_PROM=<0..5>` | Callee-saved registers the older use-count promotion may pin to locals. Default `0` while the frame-slot stage is on, else `5` |
| `GPUCC_VREG_EARLY=1` | That stage in the place of the frame-slot and ranges stages (default 0, [vregs.md](vregs.md) section 11) |
| `GPUCC_VREGS=0`, `GPUCC_VREGS_STAT=1` | Registers for whole functions off (default 1, [vregs.md](vregs.md)); how each function left the stage, and its time |
| `GPUCC_O2_CHECK=1` | The optimiser checks what its stages promise each other about live registers and frame slots (docs/ranges.md); a broken promise is a compile error that names the function and the op |
| `GPUCC_DU_SELFCHECK=1` | Compare the optimizer's table of what each IR op reads and writes (`o2_du`) with the function it is derived from (`o2_du_ref` in `src/gpu_ir_opt2.cuh`), print the number of differences and exit. Run it after adding an IR op |
| `GPUCC_LOOPMEM=0` | Fields that a loop reads and updates stay in memory (`o2p_stage`, [facts.md](facts.md)) |
| `GPUCC_FACTS=0` | The code generator records no front-end facts per IR op (see [facts.md](facts.md)); the optimizer then has none to read |
| `GPUCC_OPT2_BIG=<n>` | Separate kernel for long functions in the dataflow optimizer: `0` never, `1` when it pays off (default), `n > 1` whenever the longest function has at least `n` IR ops. Does not change the output |

### Pass bits of the dataflow optimizer

`GPUCC_OPT2` (default `0xFFFFFFFF`); every bit is one pass of `src/gpu_ir_opt2.cuh`. All 32 are taken: new passes go into `GPUCC_OPT2B`.

| Bit | Value | Pass |
|---|---|---|
| 0 | `0x1` | PUSH..POP pairs become register moves |
| 1 | `0x2` | value pass: copy propagation, constant folding, frame store/load forwarding |
| 2 | `0x4` | dead code removal |
| 3 | `0x8` | jump to the next instruction |
| 4 | `0x10` | narrowing and in-place update |
| 5 | `0x20` | loop inversion |
| 6 | `0x40` | indexed addressing; a frame address that is only the base of the next memory operands goes into them; with `-fvectorize` also address arithmetic folded into the memory operand of a vector instruction |
| 7 | `0x80` | XMM copy cleanup |
| 8 | `0x100` | branch threading and unreachable code |
| 9 | `0x200` | if-conversion |
| 10 | `0x400` | return-value registers from the function type |
| 11 | `0x800` | rotates |
| 12 | `0x1000` | frame-slot stage (dead frame stores, registers for frame slots) |
| 13 | `0x2000` | … flow-sensitive address escapes in it |
| 14 | `0x4000` | … it may claim more callee-saved registers |
| 15 | `0x8000` | … it honours the code generator's frame-kill markers |
| 16 | `0x10000` | static stack alignment at call sites |
| 17 | `0x20000` | more folding in the value pass (NOT / NEG of a constant, a shift for a multiplication by a power of two and for a known count, address arithmetic through copies, a test of the result of an add / sub / and / or / xor / neg reads the flags that op left) and dead code removal in front of the frame-slot stage |
| 18 | `0x40000` | stack temporaries that the pair pass left become frame slots |
| 19 | `0x80000` | byte and word scalars are frame slots |
| 20 | `0x100000` | loop stage: loop-invariant code motion |
| 21 | `0x200000` | … a hoisted value may take a free register |
| 22 | `0x400000` | … or a new frame slot |
| 23 | `0x800000` | … loop counters used directly as index registers |
| 24 | `0x1000000` | second push/pop pass with shifted chunk boundaries |
| 25 | `0x2000000` | functions without a frame: prologue and epilogue go when nothing needs them, callee-saved registers are pushed and popped |
| 26 | `0x4000000` | not a pass: the code is hosted, so the frame removal may keep a leaf function's locals in the red zone and drop the frame of functions that make calls (cleared by the compiler for `-mcmodel=kernel`) |
| 27 | `0x8000000` | tidy: jump cleanup (a conditional jump over a jump is inverted, a jump to a jump goes to the final target) |
| 28 | `0x10000000` | tidy: copy coalescing (a value computed in one register and copied to another is computed there) |
| 29 | `0x20000000` | tidy: value ranges (extensions and masks of values that are already small) |
| 30 | `0x40000000` | tidy: a branch, setcc or cmov on a materialised boolean reads the original flags (the same code serves bit 17's tests of arithmetic results) |
| 31 | `0x80000000` | tidy: a constant on the left of a commutative operation, compares of a copy |

`GPUCC_OPT2B` (default `0x05DFFFFF`: all of them but bits 21, 25 and 27; `-0x40` = the default without bit 6, `+0x40` = the default with it):

| Bit | Value | Pass |
|---|---|---|
| 0 | `0x1` | loop-weighted slot priorities in the frame-slot stage |
| 1 | `0x2` | if-conversion of arms that load from the frame |
| 2 | `0x4` | one more value pass after the frame-slot stage when if-conversion or narrowing changed something |
| 3 | `0x8` | loads of a slot that only ever holds one frame address become that address |
| 4 | `0x10` | no save / restore for a callee-saved register that ended up unused |
| 5 | `0x20` | not a pass of the optimizer: the target's instruction selection on the final IR in the lowering kernel (BMI1 / BMI2 / LZCNT / MOVBE pairs, [target.md](target.md)); off = baseline encodings whatever the target table says |
| 6 | `0x40` | loop inversion makes room: when the dead slots a loop's test would go into at the bottom are not the last ones before the back jump, the ops in between move down over them (without it a loop whose last op was folded into the slot in front of the jump kept its test at the top; every vector loop did) |
| 7 | `0x80` | combiner: bit 10 does not fold loads of frame slots into arithmetic when the target field `mem_renaming` is set (compares do take them) |
| 8 | `0x100` | combiner: a value that is computed in one scratch register and then copied is computed where the copy wanted it (chains of ops are renamed; a commutative op is turned round) |
| 9 | `0x200` | combiner: a value saved in a second register around a recomputation stays where it was (the recomputation is renamed, the save and the restore go) |
| 10 | `0x400` | combiner: a load whose only reader is the next arithmetic or compare op becomes that op's memory operand (`add r,[m]`, `cmp r,[m]`, `imul r,[m]`, `addsd x,[m]`, `cmp [m],imm`, `test [m],imm`) |
| 11 | `0x800` | combiner: a constant that is only stored is stored as an immediate (`mov [m],imm`) |
| 12 | `0x1000` | combiner: address arithmetic that only one memory operand (or `lea`) reads goes into that operand (`add`, `lea`, `shl` of the index, copies) |
| 13 | `0x2000` | combiner: branch-free conditions beyond the one-op arms of pass 9: `if (c) r = <up to three pure ops>` computes on a scratch register and ends in one cmov; the second half of `if (a && b) r = x` runs unconditionally (arms of at most `cmov_max_ops` ops, a field of the target table, four by default) |
| 14 | `0x4000` | combiner: extensions: one whose result is only stored narrower goes; a sign extension of a value that is sign-extended already goes; an extension of a freshly loaded byte / word / dword becomes the load; an extension of an extension reads the original |
| 15 | `0x8000` | the frame-slot stage splits live ranges: a field of a local struct or an element of a small array sits in a register except where memory is needed (an element read by a variable index, an access through a pointer, a call that gets the address); slots that hold a frame address are resolved along the flow; unreachable code goes. Needs bit 16; functions of 6000 IR ops or more are left out |
| 16 | `0x10000` | the passes read the front-end facts (see [facts.md](facts.md)); off = as if no fact were known |
| 17 | `0x20000` | remembered memory: a second load of a location through a pointer, or a load after a store, takes the value from a register |
| 18 | `0x40000` | … a value no register holds any more is parked in a free one |
| 19 | `0x80000` | … a store through a pointer that is overwritten before anything can read it is removed |
| 20 | `0x100000` | … remembered locations live across the join of an `if` / `else` |
| 21 | `0x200000` | … alias rule R3: members of different struct types do not overlap. **Off by default** |
| 22 | `0x400000` | … frame slots whose address is not taken are remembered the same way |
| 23 | `0x800000` | … a second pass with the chunk boundaries shifted by half a chunk |
| 24 | `0x1000000` | several steps of one pointer in a straight run become one (`cgf_bump_chunk`, [cgfix.md](cgfix.md)); last in the optimizer |
| 25 | `0x2000000` | frame-slot priorities: loop depth from the facts (the source's loops) instead of from backward jumps. **Off by default** |
| 26 | `0x4000000` | frame-slot priorities: an access on a path the source marks cold counts nothing |
| 27 | `0x8000000` | remembered memory only for code inside loops (by the facts). **Off by default**: the stage looks at all code |

Bits 7-14 are the combiner stage (`src/gpu_ir_opt2k.cuh`, [combiner.md](combiner.md)), which runs once behind the loop stage. A script that switches one pass off should say `GPUCC_OPT2B=-<bit>`: it stays right when passes are added. Bits 16 to 23 and 25 to 27 belong to [facts.md](facts.md). Bit 15 belongs to the frame-slot stage; the top four bits carry `GPUCC_OPT2_ROUNDS`. The target field `cmov_max_ops=0` clears bit 9 of `GPUCC_OPT2` for the compile (no if-conversion, which also leaves `GPUCC_OPT2B` bit 1 without effect); kernel builds (`-mcmodel=kernel`) clear bit 26.
