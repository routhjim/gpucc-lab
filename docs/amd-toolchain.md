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
compared with has the `s_or` first and no scalar copy in front of it. The likely mechanism, inferred from that and not
checked against ROCm's sources: when the vector allocator looks for an insertion point at the top of
a block it skips the EXEC instruction and scalar spill code, but stops at a plain scalar copy, so
anything it inserts lands in front of that copy and of the `s_or` behind it.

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

## What the build does

- `build-hip.sh` compiles device code with `-mllvm -sgpr-regalloc=basic`. The basic allocator spills
  scalar registers instead of splitting their live ranges, so it puts no scalar copy at the top of a
  block. Each of the three failing configurations builds correctly with it. Cost: about 3% of gpucc's
  GPU time (SQLite 269 -> 278 ms, Lua 118 -> 122 ms, minimum of five). `SGPR_RA=greedy` restores
  clang's default.
- After each device piece is compiled, `scripts/check_exec_join.py` reads its disassembly and the
  build fails if a block that is only entered through `s_cbranch_execz` starts with allocator-inserted
  vector writes in front of its `s_or_b32 exec_lo, exec_lo, ...`. `EXEC_JOIN_CHECK=0` skips it.
- `tests/hip/execjoin/run.sh` (in the gate) tests the checker on three listings and runs it over the
  device objects of the build under test.

## Limits

- The checker finds the case where no lane is active. The same misplacement in a block that is also
  entered with some lanes active reaches those lanes and misses the others; that code looks the same
  as a branch merged with a copy of its join block, which is correct, and is not reported.
- The allocator flag removes the trigger that was observed. Whether another path in the compiler can
  put a vector write in front of a lane re-enable is not known.
- A kernel that changes behaviour after an unrelated edit, or between `-O` levels, with identical IR:
  compare `clang -S` output of the two builds around the first `s_or_b32 exec_lo` of each block.

## Reproducing it

The tree it was found on is the merge f8fc44c (hip-port 244c1b5 with the vectoriser branch) with the
body of `case IR_VEX:` in `o2_values_chunk` restored from a9a8640
(`git show a9a8640:src/gpu_ir_opt2.cuh`). With this file's version of `build-hip.sh`:

```
SGPR_RA=greedy EXEC_JOIN_CHECK=0 ./build-hip.sh    # clang's default allocator, no check
build-hip/gpucc -c <SQLite flags of tests/hip/regress.sh> sqlite3.c -o bad.o
```

and compare `.text` with the same tree built by plain `./build-hip.sh`. Without `EXEC_JOIN_CHECK=0`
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
