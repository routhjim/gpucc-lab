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
| `GPUCC_INLINE_SMALL=0`, `GPUCC_INLINE_MAX_TOKS`, `GPUCC_INLINE_BUDGET`, ... | Inlining of plain static helpers: see [inlining.md](inlining.md) |
| `GPUCC_OPT2=<mask>` | Passes of the dataflow optimizer, one bit each (decimal or `0x…`; default all, `0` turns it off). Bits 0–11 are the passes listed at `opt2_run` in `src/gpu_ir_opt2.cuh`; bit 12 the frame-slot stage (dead frame stores, registers for frame slots), 13 flow-sensitive address escapes in it, 14 it may claim more callee-saved registers, 15 it honours the code generator's frame-kill markers, 16 static stack alignment at call sites, 17 more folding in the value pass (NOT / NEG of constants, constants on the left of commutative operators, shifts for 2^k multiplies and known counts, address arithmetic through copies, branches on flags that are still in place) and dead code removal in front of the frame-slot stage, 18 stack temporaries that the pair pass left become frame slots, 19 byte and word scalars are frame slots, 20 loads of a slot that only ever holds one frame address become that address, 21 loop-weighted slot priorities, 22 no save / restore for a callee-saved register that ended up unused, 23 if-conversion of arms that load from the frame, 24 one more value pass after the frame-slot stage when if-conversion or narrowing changed something. Bits 28–30, inverted, stop the driver after that many rounds (`0xEFFFFFFF` one round, `0xDFFFFFFF` two, …) to look at the code in between. For bisecting a miscompile |
| `GPUCC_OLD_PROM=<0..5>` | Callee-saved registers the older use-count promotion may pin to locals. Default `0` while the frame-slot stage is on, else `5` |
| `GPUCC_OPT2_BIG=<n>` | Separate kernel for long functions in the dataflow optimizer: `0` never, `1` when it pays off (default), `n > 1` whenever the longest function has at least `n` IR ops. Does not change the output |
