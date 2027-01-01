# A code-generation defect in ROCm clang, and the guard against it

This note records a miscompile of gpucc's own device code by the ROCm 7.10 clang (LLVM 22, target
`gfx1100`), how it was proved, and what the build now does about it. It matters to anyone who edits
a kernel: the defect comes and goes with changes that have nothing to do with the code it breaks.

## What was seen

With the loop vectoriser's branch merged (commit a9a8640 on top of hip-port 244c1b5) and the
vectoriser switched off, `gpucc -c sqlite3.c` produced a different `sqlite3FindInIndex`: stray
instructions at branch targets and one store through the wrong register. The only source difference
was the body of `case IR_VEX:` in `o2_values_chunk`, which never runs in that compile (no such op
exists). An empty case, or a one-line case, gave the correct code.

In the optimizer's output for that function every branch-target mark was missing (76 of 76), and the
ops at the targets in the first chunk had extra bits set. The marks are written by `o2l_marks` at the
end of the loop stage with `atomicOr(word, 1 << 24)`. The value that was ORed in was not `1 << 24`.

## Cause

The kernel `k_arch_d_opt_regalloc` keeps the constant `1 << 24` in a vector register. In the failing
build the compiler re-creates it at the top of the block that follows the loop stage's round loop:

```
.LBB13_10916:                       ; exit of the loop, reached by s_cbranch_execz only
    v_mov_b32_e32 v32, 0x1000000    ; <- written while no lane is active
    s_mov_b32 s3, s28
    s_or_b32 exec_lo, exec_lo, s36  ; the lanes that left the loop become active again
    ...
    global_atomic_or_b32 v[0:1], v32, off     ; o2l_marks: ORs whatever v32 held before
```

A vector-register write only reaches the lanes that are active. This block is entered when every lane
has left the loop, so EXEC is zero until the `s_or`, and the `v_mov` in front of it writes nothing.
All 32 lanes go on with the old content of `v32` (left there by `o2l_region` / `o2l_counter`), and the
marks are lost. In the builds that work the same two instructions are in the other order:

```
.LBB13_10918:
    s_or_b32 exec_lo, exec_lo, s37
    v_mov_b32_e32 v32, 0x1000000
```

The `v_mov` is not in the program: the register allocator inserted it (a rematerialised constant at
the start of a split live range). The instruction between it and the `s_or` is a scalar copy that the
allocator for scalar registers put at the top of the same block. All three failing builds that were
examined have this sequence (constant, scalar copy, `s_or`) at that block; the working build it was
compared with has the `s_or` first and no scalar copy in front of it. The place in the source is
`SIInstrInfo::isBasicBlockPrologue`: when the vector allocator looks for an insertion point at the top of
a block (`SkipPHIsLabelsAndDebug`, called by `SplitEditor::leaveIntvAtTop`) it skips EXEC instructions and
scalar spill code, but not a scalar `COPY`, so anything it inserts lands in front of that copy and of the
`s_or` behind it. LLVM fixed this in January 2026 ("The fix in the compiler" below).

## Proof

1. The LLVM IR of `k_arch_d_opt_regalloc` is byte-identical in the failing and the working build
   (only `o2_values_chunk`, a separate function, differs). The machine code of the kernel still
   differs, because the compiler allocates a caller's registers knowing which registers each callee
   leaves alone (`-enable-ipra`); with `-mllvm -enable-ipra=0` the two builds give the same output.
   The failure also occurs with the value pass switched off at run time (`GPUCC_OPT2` without bit 1),
   when `o2_values_chunk` is never called. So the kernel's code is wrong, not the edited function.
2. The failing build's assembly (`clang -S`), assembled unchanged and linked into gpucc, reproduces
   the wrong output. With the one `v_mov_b32_e32 v32, 0x1000000` moved behind the `s_or_b32`, and
   nothing else changed, the output is correct.
3. `scripts/check_exec_join.py` (below) was run on eleven builds of that tree with different flags
   and small edits: it reports the three whose output is wrong and none of the eight whose output is
   right.

Ruled out on the way: the per-thread stack (the kernel's frame is a fixed 976 bytes with no
dynamically sized part, and `GPUCC_STACK_KB` of 96 or 192 changes nothing), partial waves at the sync
builtins (HIP's own check, which traps when a lane is missing, never fired), and uninitialised locals
in the source (`-ftrivial-auto-var-init=zero` and `=pattern` do change the outcome, but the kernel's
IR has no phi with an undefined input: they change the register allocation, and with it whether the
constant lands in front of the `s_or`).

## A second defect with the same effect (2026-12-31)

With the splitting code inside `o2_slot_stage`, the -O3 build laid out the ops of `ZSTD_encodeSequences_body` with room for four
stores and left the stores out; the program crashed. The guard below was on and the checker silent. The tree of commit 3c8852c
with `o2s_lay_moves` inlined again gives a wrong `ZSTD_encodeSequences_body` too (one of zstd's 755 functions; a variable shift
encoded differently). It is not the defect above, but one in control-flow lowering
(`SILowerControlFlow::optimizeEndCf`):

- Where two `if`s end one after the other, the pass drops the EXEC restore of the inner one, because the outer one follows. It
  allows instructions that ignore EXEC in between, and fences and barriers are such instructions. Our sync builtins put a
  fence, a wave barrier and a fence there.
- The block that holds them stays, and now runs with the lanes of the inner `if` only. The register allocator is not told. A
  reload, copy or constant that it puts there misses the lanes that skipped the inner `if`.
- In that tree, `k_opt2_big` reloads `v32` in such a block (between the two joins there is only `S_BARRIER` with its fences). 20
  instructions behind it read a wrong value, among them comparisons and an address computation. The file is compiled through that kernel.
  With both slot stages inlined into `opt2_run` (13086b7) the constants 4 and `0x9000000` land in such a block, and 8 instructions read wrong values.
  `tools/rocm-clang/lanecheck.py` found all of them, and none is left when the restore stays. That these
  reads are what spoiled the zstd function is a conclusion from the kernel they are in; the original tree with the four lost stores was not rebuilt.

Whether it does harm depends on the allocation. If a value is saved right before the inner `if` and restored in that block, the
lanes that skipped it still have it. Others reported it as LLVM issue 238129, open on 2026-12-31.

Splitting a stage into a function of its own (`__noinline__`: `o2s_lay_moves`, both slot stages) only changes the allocation.
Comparing the machine code of the same source at -O2 and -O3 (`OPT=-O2 BUILD=build-o2 ./build-hip.sh`, compile the same
files) stays a cheap check after a change to a large kernel. Compare the functions, not the files: the order of data in an
object varies from run to run.

## A third defect: a copy inside an all-lanes region (2027-01-01)

Seen as a page fault on an instruction fetch at a wild address in `k_arch_d_parse_to_ir`, or a hang, in some builds and not in
others with almost the same source. Scalars that do not fit in scalar registers, return addresses among them, are kept in lanes
of vector registers. Those registers are copied between `s_or_saveexec_b32 sN, -1` and `s_mov_b32 exec_lo, sN`, with all
lanes on. Where such a pair stands at the top of a block, the vector allocator of clang 22 can put a copy of an ordinary register between
the two instructions, and the copy then writes all 32 lanes. In `gen_stmt` of one build:

    s_or_saveexec_b32 s105, -1
    v_dual_mov_b32 v73, v60 :: v_dual_mov_b32 v72, v59      <- split copy, belongs behind the next-but-one line
    v_mov_b32_e32 v107, v106
    s_mov_b32 exec_lo, s105

v72 and v73 are callee-saved, but the prologue of `gen_stmt` saves only their active lanes, as it does for every ordinary
register. `gen_primary_stmt_expr` keeps its return address in lanes 8 and 9 of v73 while it calls `gen_stmt`: a statement
expression `({ ... })` whose statements took that path returned to an arbitrary address. A target that is not callee-saved, or a copy in a
kernel, does no harm: nobody keeps anything in those lanes.

All four builds that are known to fault or hang this way have such copies into callee-saved registers, and the build just before
the one above, which passed the same files, has none: 2 in the one above, 6 or 7 in `gen_local_decl` of `<false, false>` in the other three. What
the allocator does depends on the whole function, so any edit can bring it in or take it away.

## What the build does

- `build-hip.sh` compiles device code with `-mllvm -sgpr-regalloc=basic`. The basic allocator spills
  scalar registers instead of splitting their live ranges, so it puts no scalar copy at the top of a
  block. Each of the three failing configurations builds correctly with it. Cost: about 3% of gpucc's
  GPU time (SQLite 269 -> 278 ms, Lua 118 -> 122 ms, minimum of five). `SGPR_RA=greedy` restores
  clang's default.
- With the stock clang it also passes `-mllvm -amdgpu-remove-redundant-endcf=false`, which keeps every EXEC restore and so
  prevents the second defect. No measurable cost (SQLite, GPU time, median of five: 411 and 410 ms). `KEEP_ENDCF=` turns it off.
- After each device piece is compiled, `scripts/check_exec_join.py` reads its disassembly and the
  build fails if a block that is only entered through `s_cbranch_execz` starts with allocator-inserted
  vector writes in front of its `s_or_b32 exec_lo, exec_lo, ...`. `EXEC_JOIN_CHECK=0` skips it.
  Until 2026-12-31 the checker took the distance of a backward branch for a forward one (`llvm-objdump` prints it as an
  unsigned 16-bit number), and so missed blocks entered from below and could report correct ones.
- The same script reports writes with all lanes on to callee-saved registers that the function did not save with all lanes
  on (the third defect). A piece with either finding is compiled again with `-mllvm -vgpr-regalloc=basic`, which splits no live ranges and
  so makes no such copies, and checked again; only if that fails too does the build fail. The build prints both findings and the
  second attempt.
- `tests/hip/execjoin/run.sh` (in the gate) tests the checker on small listings and runs it over the
  device objects of the build under test.

## Limits

- The checker finds the case where no lane is active. The same misplacement in a block that is also
  entered with some lanes active reaches those lanes and misses the others; that code looks the same
  as a branch merged with a copy of its join block, which is correct, and is not reported.
- The two flags remove the two triggers that are known. Whether there is a third is not known.
- A kernel that changes behaviour after an unrelated edit, or between `-O` levels, with identical IR:
  compare `clang -S` output of the two builds around the first `s_or_b32 exec_lo` of each block.

## The fix in the compiler

`tools/rocm-clang/` builds the same clang again (ROCm/llvm-project 8e85e3138dd4, ROCm 7.10.0a20251120) with three patches:

| Patch | What | Where from |
|---|---|---|
| 0001 | scalar copies of the allocator count as part of the block's prologue | LLVM a095db2f0bdd and e486a26b9c67 (pull requests 117543, 117544), 2026-01-09; first release LLVM 22.1.0 |
| 0002 | the same for scalar instructions that the allocator computes again | LLVM pull request 223508, closed in favour of 225433, which is still open |
| 0003 | an inner EXEC restore is dropped only if nothing is left between it and the outer one | written for gpucc; LLVM issue 238129 is open |

ROCm: by their sources, 7.12 and later contain 0001; 7.10 and 7.11 do not. None up to 10.2 contains 0002, nor a fix like 0003. The patches change files of
the LLVM Project and are under its licence (Apache 2.0 with LLVM exceptions; noted at the top of each).

```
tools/rocm-clang/build.sh                # sources and build in ~/src/rocm-llvm (3.5 GB); 13 minutes with 8 jobs
DEVICE_CLANG=~/src/rocm-llvm/build/bin/clang++ SGPR_RA=greedy ./build-hip.sh
```

It needs git, cmake, ninja and python3 (in `PATH` or `$TOOLCHAIN/bin`). Only the device code is compiled with it; linker, headers, device
libraries and run-time stay those of the SDK. AMD's own build applies six more patches (driver search paths, hipcc,
compiler-rt); none concerns code generation, and they are left out.

What was checked, on commit f46b7e8:

- The first reproducer (the IR of `arch_d.OPT` from the tree below): `v_mov_b32 v32, 0x1000000` is in front of the `s_or` with
  the stock clang and not with the repaired one. `lanecheck.py` finds one read that is wrong only in the stock build, the atomic OR of that constant.
- With the guards' allocator and patches 0001 and 0002 the repaired clang gives the same machine code as the stock one for two of
  three IR files; the third has the same number of lines and differs in the text (not looked into). With 0003 the three device pieces without such a block stay identical; the other nine keep 171 more restores.
- gpucc built with it and clang's default scalar allocator: checker silent on all 12 pieces, `tests/hip/regress.sh` ALL PASSED. For zlib, Lua, zstd,
  mbedTLS and SQLite all 5,481 functions equal those of the guarded build, with gpucc itself built at -O2 and at -O3.
- GPU time on sqlite3.c, five runs each: guarded 406 to 437 ms, median 411; repaired 393 to 409 ms, median 399 (3% less).

`tools/rocm-clang/lanecheck.py` compares the code before and after the allocation of vector registers for one lane of a wave, from the
compiler's own dumps, and runs nothing. It is a tool for comparing two builds, not a gate: about 100 reads in
`o2_values_chunk` are reported in every build, stock or repaired. They look like lanes that carry a value nobody needs, but that
was traced for one register only. Some kernels it cannot follow, and says so.

Never run a gpucc that may be miscompiled to see what it does: one such variant made a wild access and the card
reset (2026-12-31). Compare its machine code.

## Reproducing it

The tree it was found on is the merge f8fc44c (hip-port 244c1b5 with the vectoriser branch) with the
body of `case IR_VEX:` in `o2_values_chunk` restored from a9a8640
(`git show a9a8640:src/gpu_ir_opt2.cuh`). With this file's version of `build-hip.sh`:

```
SGPR_RA=greedy KEEP_ENDCF= EXEC_JOIN_CHECK=0 ./build-hip.sh    # clang's default allocator, no check
$ROCM/lib/llvm/bin/llvm-objdump -d --no-show-raw-insn build-hip/arch_d.OPT.dev.o | python3 scripts/check_exec_join.py
```

Do not run that gpucc; the listing shows the misplaced write. Without `EXEC_JOIN_CHECK=0`
the first build stops at `arch_d.OPT` and prints where the write is.

# A start-up race in the HSA runtime, and the guard against it

This one is in the runtime library, not in the compiler: `libhsa-runtime64.so.1.18.0` of ROCm 7.10.

## What was seen

- About one compile in a few hundred never finished. It did not matter which file or which build of
  gpucc. The process showed two busy threads and an idle GPU; `GPUCC_TRACE=1` ended at `PP start`.
- About as often a compile died with SIGSEGV and left no object. The kernel log names the place:
  `segfault at 0 ... in libhsa-runtime64.so.1[ee8d1,...]`, the same address every time.

Both were taken for load-related flakiness of the test gate for a while, because a hung compile also
holds the GPU lock and every other compile then runs into its timeout.

## Cause

The runtime keeps two "async events" control blocks, one for signals and one for GPU exceptions,
each served by its own thread (`rocr::core::Runtime::AsyncEventsLoop`). The constructor of a block
(`AsyncEventsInfo::AsyncEventsInfo(bool)`) first constructs its control member, which creates the
wake-up signal and **starts the thread**, and only then constructs the list of signals the thread
waits on and appends the wake-up signal to it. The thread and its creator race for that list:

- The signal thread tests whether the list is empty, finds it empty, and enters its polling wait
  with a signal count of zero. The count is kept in a register and the loop has no other exit, so it
  spins for ever. Kernels still run without this thread until one needs something from it: each
  hung compile examined stopped in the preprocessor, waiting in `hipFree` for the kernels launched
  after the first read-back (`k_vfs_dir_emit` and its neighbours). The likely reason, not verified,
  is that these are the first kernels with a stack and the handler that gives a queue its scratch
  memory runs on this thread.
- The exception thread takes the other path, reads the first element of a list whose data pointer
  is still null, and the process dies.

## Proof

- Core dump of a hung compile: main thread in `pp_ensure_vfs_pass0` -> `hipFree` -> `sched_yield`;
  one thread at `AsyncEventsLoop+1016` in the four instructions
  `cmp 0xb8(%rsp),%rcx; ja; test %r12b,%r12b; je` with `rcx` = 0 and `r12b` = 0, while the list in
  memory has length one by then.
- The disassembly of `AsyncEventsInfo::AsyncEventsInfo(bool)` calls the control block's constructor
  (`hsa_signal_create`, `os::CreateThread(AsyncEventsLoop, this)`) before `AsyncEvents::PushBack`.
- Making the creator of a thread sleep right after `pthread_create` (`tests/hip/rtstart/slow_creator.c`)
  turns "rarely" into "always": delayed after the first runtime thread, every compile hangs as
  described; after the second, every compile dies at `libhsa-runtime64.so.1 + 0xee8d1`.

## What gpucc does

`hip-compat/rt_start_guard.hpp`: gpucc defines `pthread_create` (the link step exports it, so the
runtime's calls reach it). A thread created by a thread that is inside the first HIP call of the
process (`GpuccRtStart` around it in `src/main.cu`) begins by waiting for that call to return. All
constructors have finished by then. Start-up time does not change, because the initialisation does
not wait for these threads. `tests/hip/rtstart/run.sh` (in the gate) runs compiles with every
creator delayed.

## Limits

- Any other program that uses this runtime has the same race: programs built with `-fgpu-offload`
  (the run-time library initialises HIP inside the user's process), rocBLAS tools, and so on.
- A new "first HIP call" added to gpucc outside a `GpuccRtStart` scope is unguarded; the gate test
  fails in that case.
- The guard holds every thread the initialisation creates. If a later runtime waits for one of them
  during initialisation, start-up takes the two seconds after which a held thread runs anyway.

## The second guard: start again, once

The same defect was found independently from the core files of a day's test runs; that account
follows. It adds the third outcome (an uncaught `hsa_exception`, SIGABRT) and a second guard that
does not depend on the cause: if the run-time crashes or hangs while it starts in spite of the
thread guard above, gpucc starts itself again. Both guards are in the build.

### The run-time can fail while it starts

About once in several hundred gpucc processes (more often on a loaded machine) a process failed in
its first few tenths of a second, in one of three ways, with no object written:

1. it died with SIGSEGV and nothing on stderr;
2. it died with SIGABRT after `terminate called after throwing an instance of
   'rocr::AMD::hsa_exception'`;
3. it hung: no output, two threads busy, until something killed it.

These were the "sporadic abort", the "compile that produced no object" and the "compile hang" seen
all through the port; test scripts recorded them as failed checks or as "passed after a retry".

None of the three is in gpucc. The core files (`coredumpctl info <pid>`; systemd keeps them, and
the test scripts now make a hung process dump core) put all three in the same thread of the
run-time, `rocr::core::Runtime::AsyncEventsLoop` in `libhsa-runtime64.so.1` (ROCm 7.10), which
delivers completions of GPU work, at the time when the thread that called into HIP first is still
inside `hsa_init` -> `Runtime::Load` and registers the first event handlers
(`BindErrorHandlers` -> `SetAsyncSignalHandler`):

- SIGSEGV (27 core files in one day, 24 of them with the first caller still in `hsa_init`): the
  loop reads an element of a `std::vector` through a pointer to its storage that it loaded
  earlier, while the bound is read from the vector again on every pass; the other thread has
  reallocated the vector in between.
- SIGABRT: the same loop throws `hsa_exception` while the other thread is in
  `AsyncEventsPool::alloc`; nothing catches it.
- Hang: the event thread sits in a two-instruction loop (`cmp; ja; test; je` back to the `cmp`, at
  `AsyncEventsLoop+0x3f0`) that compares the vector's size with an index, both loaded before the
  loop. It can only leave when the size was already larger on entry; entered while the vector is
  still empty it never ends. The thread that waits for the first GPU operation
  (`pp_ensure_vfs_pass0`, a `memset` on the device) then waits for ever.

So it is one data race between the start of the event thread and the registration of the first
handlers, independent of what the program does afterwards, of GPU memory and of the GPU stack size.

What gpucc does about it (`gpucc_rt_start_guard` in `src/main.cu`): the process starts itself
again, once (`execve` of its own executable with the same arguments), with a line on stderr, when

- a SIGSEGV or SIGABRT arrives while the run-time starts (until the first calls into it and a
  canary, one 256-byte `memset` on the device and a synchronise, have returned), or
- the start and the first front-end pass over the input, which is the first GPU work that has to
  complete, take longer than `GPUCC_RT_START_MAX_S` (default 20 s; a small file needs 0.15 s, and the
  Linux build compiles 2,806 files in batches of 600 in under 3 s altogether).

      gpucc: the GPU run-time crashed while it was starting (ROCm defect, see docs/amd-toolchain.md); starting again, once
      gpucc: the GPU run-time did not come up in time (ROCm defect, see docs/amd-toolchain.md); starting again, once

Nothing has been written at that point. After it, and in the second start, crashes and hangs are
left alone. The guard has no measurable cost (0.194 s against 0.192 s per compile of a small file,
mean of 12). `GPUCC_RT_RESTART=0` turns it off. `GPUCC_TEST_RT_CRASH=<ms>` (SIGSEGV in another
thread that many milliseconds into the start) and `GPUCC_TEST_RT_HANG=1` (the start never finishes)
provoke the two paths; the gate uses both. The test scripts count such runs separately (status
`restarted`, `docs/testing-amd.md`).

Not covered: the daemon (it starts the run-time once and stays up, so a failure there is visible
at once). Not explained: with the signal guard and the canary in place, one batched compile of 75
files (xz's liblzma, `scripts/suites/speclike.py`) still hung, for the 300 s that the local lock
library allows; it could not be reproduced in 135 further runs of the same command and left no
core file. That is why the time limit runs through the first front-end pass and not only to the
canary: the event thread that hangs appears to be started by the first operation that needs it,
which can be later than the canary.

# A full temporary directory kills gpucc inside the run-time

HIP's code-object manager (`libamd_comgr`, which contains LLVM) creates a directory
`comgr-<pid>-...` under `/tmp` in every process. When `/tmp` is full it cannot write there, LLVM
reports a fatal error from the destructor of the output stream and calls `exit()` inside the
library, and the process then dies with SIGSEGV in another thread that is still inside HIP
(`gpu_backend_arch_d_preload`). On a machine where `/tmp` is a RAM disk shared by many jobs this
comes in bursts: 108 core files in four bursts on one day, each at a time when `/tmp` had reached
its quota, and each burst left its empty `/tmp/comgr-*` directories behind. The remedy is space in
`/tmp`; gpucc's own temporary files should not go there either (it does not honour `TMPDIR` for its
link directory `gpucc_link_<pid>_<n>` yet).
