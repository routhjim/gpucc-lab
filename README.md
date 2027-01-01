<p align="center">
  <img src="assets/banner.png" alt="gpucc — compiling C at shader speed" width="100%">
</p>

<p align="center">
  <strong>An experimental C compiler that runs on the GPU, ported to AMD and taught to optimise.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT License"></a>
</p>

<p align="center">
  <a href="#build">Build</a> &middot;
  <a href="#use">Use</a> &middot;
  <a href="#how-fast-is-the-generated-code">Speed</a> &middot;
  <a href="#what-is-tested">Tests</a> &middot;
  <a href="#limits-and-known-faults">Limits</a> &middot;
  <a href="docs/architecture.md">Architecture</a>
</p>

---

**gpucc-lab** is a fork of [kklemon/gpucc](https://github.com/kklemon/gpucc), the C compiler whose preprocessor, lexer, declaration pass, parser, optimiser, register allocator, x86-64 code generator and ELF writer are GPU kernels. The original targets NVIDIA cards and compiles for speed of compilation. This fork adds:

- **AMD support.** The CUDA sources build with ROCm/HIP. Developed on a Radeon RX 7900 XTX (`gfx1100`).
- **An optimiser.** The goal is code as fast as `gcc -O3`. All optimisations are automatic: nothing has to be marked in the source.
- **Work for the GPU at run time.** Programs with a matrix multiply or a time-stepped stencil can hand it to an AMD GPU, with the same result bit for bit.
- **Correctness work.** Wrong-code fixes, error messages for invalid source, random-program tests, and real makefile support (`-MMD`, `-fPIC`, `-shared`, `-E` and others).

The optimisations are our own work. No code is taken from GCC or LLVM.

**Where the work happens:** on the [`dev`](https://github.com/routhjim/gpucc-lab/tree/dev) branch, several times a day. What is being worked on and why is in its notes: [progress](https://github.com/routhjim/gpucc-lab/blob/dev/docs/progress-amd.md), [gaps to gcc](https://github.com/routhjim/gpucc-lab/blob/dev/docs/gaps.md), [what the slow programs show](https://github.com/routhjim/gpucc-lab/blob/dev/docs/hunt.md). `hip-port`, the page you see first, is the last release.

> [!WARNING]
> **Experimental.** Random testing still finds programs that compile to wrong code; see [Limits and known faults](#limits-and-known-faults). Do not use it for anything that matters.

| branch | |
|---|---|
| `hip-port` | releases: the full test round has run, and every difference is explained |
| `dev` | newest work, short tests only |
| `master` | the original project, unchanged |

## Build

**Needs:** x86-64 Linux, an AMD GPU, a ROCm SDK with HIP (developed with ROCm 7.10), and `gcc` for headers and linking. Only `gfx1100` is tested.

```bash
git clone -b hip-port https://github.com/routhjim/gpucc-lab.git && cd gpucc-lab

export ROCM=/opt/rocm        # the SDK root: contains lib/llvm/bin/clang++ and include/hip
./build-hip.sh               # builds build-hip/gpucc and the run-time library
                             # GPU_ARCH=gfx1100 by default

./build-hip/gpucc hello.c -o hello && ./hello
```

Some versions of ROCm's clang miscompile large kernels. The build checks its own device code for the known fault and stops if it finds it; see [docs/amd-toolchain.md](docs/amd-toolchain.md). The original CUDA build (`make`) is still in the tree, but this fork does not test it.

## Use

```bash
gpucc *.c -o prog                 # the whole program in one command: the compiler sees the most
gpucc -c a.c -o a.o               # ordinary objects, link with gcc or ld
make CC=/path/to/gpucc            # makefiles and configure scripts
```

Output is for AMD Zen 4 by default. Use `-march=x86-64` for code that runs on any x86-64 processor ([docs/target.md](docs/target.md)).

| on by default | switch off | |
|---|---|---|
| AVX2 versions of array loops | `-fno-vectorize` | [docs/vectorize.md](docs/vectorize.md) |
| Small pointers: 4 bytes instead of 8 inside linked structures, when one command sees the whole program | `-fno-ptr32` | [docs/ptr32.md](docs/ptr32.md) |
| GPU offload of matrix multiplies and time-stepped loops | `-fno-gpu-offload` | [docs/gpu-offload.md](docs/gpu-offload.md) |

| only when asked for | |
|---|---|
| `-ffast-math` | sums of floating-point values in vector code, fused multiply-add; results differ in rounding |
| `-fidle-cores` | independent calls run on idle cores ([docs/idle-cores.md](docs/idle-cores.md)) |
| `-fllm-rewrite` | applies saved source rewrites that were checked; contacts no model ([docs/llm-flags.md](docs/llm-flags.md)) |

`-fvectorize-report`, `-fptr32-report`, `-fgpu-offload-report` and `-fidle-cores-report` say what was done, and why not.

## How fast is the generated code

Cycles against `gcc -O3` (gcc 16.2, its default x86-64 target; gpucc's default is Zen 4) on one core of a Ryzen 9 8945HX. 1.00 is level, lower is better. Measured on 2027-01-01 on the `dev` branch.

| program | original gpucc (2026-12-30, run time) | now |
|---|---:|---:|
| zlib | 3.3 | **0.98** |
| SHA-256 (mbedTLS) | – | **1.00** |
| Lua | 4.9 | **1.04** |
| zstd | 16.5 | **1.34** |
| SQLite | 3.6 | **1.35** |
| PolyBench/C, 30 numerical kernels, without the GPU | – | **0.44** |

On a wider set of 174 programs (LLVM test-suite, Rodinia, PolyBench and others) the average was **1.32** in the morning of 2027-01-01, so most programs are still slower than with gcc. What is missing is listed in [docs/gaps.md](docs/gaps.md) and [docs/hunt.md](docs/hunt.md); the history is in [docs/progress-amd.md](docs/progress-amd.md).

**Compile time.** SQLite with its shell takes about 0.65 s, or 1.2 s when the whole program is given in one command, because small pointers need a look at all of it. The first AMD port, before the optimiser, compiled the 2,806 C files of a Linux 6.12.6 `defconfig` in 2.7 s. The original project's figures for an RTX 3090 are in [docs/benchmarks.md](docs/benchmarks.md).

## What is tested

The release of 2027-01-01, each against the same source built with gcc:

| | result |
|---|---|
| Linux 6.12.6 | 1,977 of 1,980 C files of a reduced `defconfig` are built by gpucc; boots in QEMU with the same log as the gcc kernel (full check 2026-12-30, shorter boot check every release) |
| PolyBench/C | 30 of 30 |
| GCC C torture programs (execute) | 1,479 of 1,589 the same; 99 do not compile, 10 crash, 1 has another exit code |
| LLVM test-suite, single file | 205 of 228 the same; 22 do not compile, 1 prints measured times |
| LLVM test-suite, several files | 157 of 166 the same; 7 do not compile with gpucc, 2 not with gcc |
| zlib, Lua, zstd, mbedTLS, SQLite | same output |
| random programs | 26 generators (`tests/hip/fuzz_*.py`), new programs every release |

```bash
scripts/fetch_benchmarks.sh       # once
tests/hip/regress.sh              # the whole round, about 30 minutes
```

## Limits and known faults

**Wrong code in the release of 2027-01-01 (`hip-port`), fixed on `dev`:**

- `long r = 1; if (c) r = w;` with a negative `int w` loses the sign.
- `long n = 0; for (..) n += (long)(a[i] == t);`: a comparison behind a cast, a sign or a shift counts as -1 in a vector loop. Without the cast it is right.

**Not there yet:**

- SSE and AVX intrinsics (`<emmintrin.h>` and the others) are in work. gpucc does not define `__SSE2__`, so programs use their plain C code.
- `-flto` has no effect. Optimisation across files needs all sources in one command.
- `_Complex` is refused, and so is `long double` in x87 inline assembly.
- No debug information (`-g`).
- In kernel mode, stack protector and retpoline options are accepted but have no effect.
- C only. AMD GPUs other than `gfx1100` are untested.

## How it works

```mermaid
flowchart LR
    VFS["Host VFS<br/>(1x H2D copy)"] --> PP["GPU Preprocessor<br/>+ Multi-PCH"]
    PP --> LEX["9-State DFA<br/>Monoid Lexer"]
    LEX --> IDX["Radix-Sort<br/>Brace Indexer"]
    IDX --> DECL["GPU Decl Pass<br/>+ Dead-Code BFS"]
    DECL --> CG["GPU Parse → IR<br/>→ RegAlloc → x86-64"]
    CG --> ELF["Parallel GPU<br/>ELF64 Emitter"]
```

- **9-State DFA Monoid Lexing**: C lexical states are packed into a 64-bit finite transformation monoid and resolved across raw source bytes via parallel prefix scan, followed by shared-memory coalesced tokenization.
- **Parallel Structural Indexing**: Brace nesting depth is computed via prefix sum and matched with a radix sort, giving every thread $O(1)$ `{` ↔ `}` jumps to skip function bodies during declaration analysis.
- **Automatic Multi-PCH in VRAM**: Common header closures (like Linux kernel headers) are preprocessed and declaration-parsed once and cloned across translation units on GPU.
- **Function- & Intra-Function Parallelism**: Live functions are work-stolen across SMs, and giant functions (such as SQLite's `sqlite3VdbeExec`) split `switch` arms across parallel GPU workers.

The optimiser stages, all on the GPU unless noted:

- **Before parsing (host):** the loop vectoriser, GPU offload and specialised copies of functions are rewrites of the source text, each with the plain loop kept as the way out.
- **On the intermediate code:** value numbering, loop-invariant code, induction variables, if-conversion, late folding, known ranges, and values of the stack frame kept in registers.
- **Last:** register allocation by live range, block layout and alignment for Zen 4.

The pipeline and the four GPU architectures of the original (`--arch=A|B|C|D`; this fork works on `D`) are in [docs/architecture.md](docs/architecture.md).

## Documentation

| | |
|---|---|
| Compiler | [architecture](docs/architecture.md) &middot; [facts about values](docs/facts.md) &middot; [inlining](docs/inlining.md) &middot; [late folding](docs/latefold.md) &middot; [live ranges](docs/ranges.md) &middot; [placement](docs/placement.md) &middot; [target table](docs/target.md) |
| Features | [vectoriser](docs/vectorize.md) &middot; [small pointers](docs/ptr32.md) &middot; [GPU offload](docs/gpu-offload.md) &middot; [idle cores](docs/idle-cores.md) &middot; [shared libraries](docs/shared-libraries.md) &middot; [error messages](docs/diagnostics.md) &middot; [makefiles](docs/real-projects.md) &middot; [daemon](docs/daemon.md) |
| Results | [progress on AMD](docs/progress-amd.md) &middot; [suites](docs/suites-amd.md) &middot; [gaps to gcc](docs/gaps.md) &middot; [Linux kernel](docs/linux-kernel.md) &middot; [original benchmarks](docs/benchmarks.md) |
| Working on it | [tests](docs/testing-amd.md) &middot; [ROCm clang defects](docs/amd-toolchain.md) |

## Credits and license

gpucc was created by [kklemon](https://github.com/kklemon/gpucc); the GPU pipeline is that project's design. [MIT](LICENSE).
