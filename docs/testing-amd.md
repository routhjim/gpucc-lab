# Test and benchmark scripts: what they record and when they fail

The gate (`tests/hip/regress.sh`) and the suite scripts (`scripts/suites/*.py`) start hundreds of
gpucc processes. A compiler that aborts once in a few hundred runs, a compile that waits a minute for
the GPU, and a benchmark in which gcc quietly compiled the hot file all used to look the same from
outside: a `FAIL` line, a "passed after a retry", or a number that was not gpucc's. This page says
what is recorded now and how to read it.

## One GPU user at a time

Every process that uses the GPU runs through one of two wrappers, which do the same thing:

- shell: `tests/hip/grun.sh <seconds> <command...>`
- Python: `gpu_run()` in `scripts/suites/common.py` (`gpucc_compile()` and `gpucc_build()` use it)

The process runs under an exclusive `flock` on the file named by `GPUCC_GPU_LOCK` (default
`~/.cache/gpucc-gpu.lock`; `none` = no lock). This covers gpucc and also the programs that use the
GPU directly: the `-fgpu-offload` test programs (`tests/hip/offload/run.sh`, `bench.sh`,
`polybench.sh`), which used to run beside a gpucc process and make one of the two fail with a GPU
out-of-memory error.

A local set-up may preload a library that makes every process named `gpucc` take that lock by itself
(with a watchdog and other protections). The wrappers detect this (`LD_PRELOAD` names a `gpulock`
library and `GPUCC_GPU_LOCK` is set) and then run gpucc unchanged, library included: they never
remove it. Programs that are not gpucc get the lock from the wrapper.

The time limit applies to the process, not to its wait for the lock. Where the wrapper holds the
lock that is simple; where gpucc takes it itself the wrapper watches `/proc/locks` and stops its
clock while the process is queued. A status of `timeout` therefore always means "gpucc itself ran
that long"; before, a compile that queued behind other jobs for longer than its limit was reported
as a failed check.

At the time limit the process gets SIGABRT, and SIGKILL ten seconds later. On a system that collects
core dumps (systemd: `coredumpctl list gpucc`, `coredumpctl info <pid>`) the stacks of every thread
of a hung or crashed gpucc can then be read after the fact; this is how the start-up crash of the
ROCm run-time was found.

## The record

`tests/hip/regress.sh` writes `invocations.tsv` in `$GPUCC_RUN_LOG` (default: a new directory under
`results/regress-logs/`, removed again when everything passed), one line per GPU process:

    time  status  exit  signal  lock-wait-s  run-s  directory  command

and, for every process that did not exit cleanly, a block in `failures.log` with the last lines of
its stderr and the other processes that had the GPU open at that moment. Status is one of

| status | meaning |
|---|---|
| `ok` | exit status 0 |
| `restarted` | exit status 0 after gpucc started itself again because the GPU run-time crashed or hung while starting (`docs/amd-toolchain.md`); counted separately, not a failure (the suite scripts mark it `"restarted": true`) |
| `fail` | non-zero exit: gpucc refused the input or reported an error |
| `crash` | died on a signal, or printed a GPU run-time error (`HSA_STATUS`, `[CUDA ERROR]`) |
| `timeout` | ran into the time limit (exit 124), or was stopped by the lock library's watchdog |
| `lock-timeout` | the lock was not free within `GPUCC_LOCK_WAIT_MAX` (3600 s): a set-up problem |

The suite scripts write the same information as JSON lines: `invocations.jsonl` and `events.jsonl`
(retries and gcc fallbacks) in `$SUITES_LOG` (default: a new directory under `results/suites/logs/`).

## What the gate prints

A failing check is followed by the reason:

    FAIL  structcopy
          1 gpucc run(s) of this check did not exit cleanly:
          ---- 21:03:11  crash  exit 134 (SIGABRT)  lock wait 0.4 s  run 0.31 s (limit 60 s)
               build-hip/gpucc tests/hip/structcopy.c -lm -o ...
               | <last lines of stderr>

or, when gpucc exited cleanly every time, a line saying so (then the built program's output is what
differs). The last lines of the run summarise all gpucc processes (how many ok / non-zero / crashed
/ timed out, total and longest lock wait). A crash or timeout makes the run fail (`SOME FAILED`,
exit 1) even when no check noticed it, for example because a loop simply compiled the file again;
`--allow-retry` accepts such a run. The work directory is kept when something failed.

## What the suite scripts print

- `!!! gpucc CRASH: ...` / `!!! gpucc TIMEOUT: ...` with signal, exit status, time in gpucc, lock
  wait and the end of stderr, the moment it happens.
- `!!! RETRY <what>: attempt N was <why>`: the reason is the compiler's (`compile-crash`,
  `compile-timeout`) or the program's (`wrong`, `run-crash`, `run-timeout`). `polybench.py` lists the
  failed attempts of every kernel that "passed after a retry" in its report.
- `!!! GCC FALLBACK <file>: gpucc <why>; this file's code is gcc's` when `speclike.py` (or its
  compiler wrapper under `make`) lets gcc compile a file gpucc could not.
- `!!! NOT COMPARABLE <program>: ...` and `NOT COMPARABLE` in the result column when code compiled
  by gcc is hot: functions from gcc-compiled files take 1% of the profile samples or more, or (with
  `--no-time`, no profile) gcc compiled any code at all. Files that hold only tables do not count.
- A last line counting processes, crashes, timeouts, retries, fallbacks and lock waits.

Exit status of a suite script: 3 when a gpucc process crashed or timed out, even if a retry then
produced a result, unless `--allow-retry` is given; otherwise the script's own verdict.

## Hunting failures that happen once in hundreds of runs

- `scripts/suites/compile_loop.py [--runs N] [kernel ...]` compiles every PolyBench kernel N times
  (default 20) and reports every compile that was not clean and every kernel whose `.text` differed
  between runs.
- Run the gate repeatedly with a log directory per run:
  `GPUCC_RUN_LOG=<dir>/run$i tests/hip/regress.sh > <dir>/gate$i.log`.
- `GPUCC_TEST_FILL=<byte>` fills every GPU and pinned host allocation with that byte, which turns a read of memory
  that nothing wrote from chance into certainty. `tests/hip/batch/run.sh` (in the gate) compiles one batch with 0xFF, with 0xA5
  and without; the functions must be the same.
- `GPUCC_TEST_RT_CRASH=<ms>`, `GPUCC_TEST_RT_HANG=1` and `GPUCC_TEST_FAIL_ALLOC=<k>` provoke the
  failures that cannot be had on demand otherwise (run-time start-up crash and hang, device
  allocation failure).

## gpucc's out-of-memory message

A failed device allocation used to print only `[CUDA ERROR] file:line: out of memory`. It is now
followed by what was asked for, what this process had already been given, what the device has free,
and which other processes have the GPU open (`/dev/kfd`), for example

    gpucc: GPU out of memory: the failed request was for 268435456 bytes (256.0 MB); this process had been given 5120.3 MB before it; the device now has 180.0 MB free of 24560.0 MB
    gpucc: another process has the GPU open: pid 12345 (bench_matmul)

This path is tested with a switch that makes one allocation report failure:
`GPUCC_TEST_FAIL_ALLOC=<k>[:<n>]` fails n device allocations of the process from the k-th on (without `:<n>` all of them),
`GPUCC_TEST_FAIL_LAUNCH=<k>[:<n>]` does it with kernel launches. `tests/hip/gpufail.sh` (in the gate) uses both.

What happens then: gpucc waits and makes the call again, six times within 7.7 seconds, for allocations, copies, waits and
kernel launches alike (`CUDA_CHECK`). A request of 16 MB or
more that would leave less than `GPUCC_GPU_RESERVE_MB` (default 256) free counts as refused. After that it prints the message above, removes the objects of the command (those of
earlier compiles too) and ends with exit status 1. Kernel launches need help for it: `kernel<<<...>>>(...)` drops the error
that `hipLaunchKernel` returns, so until 2027-01-01 a kernel that could not start was passed over in silence and the next
stage read old data. gpucc is now linked with `--wrap=hipLaunchKernel`, and every launch is looked at (src/main.cu).
Do not test it by filling the GPU's memory: on the AMD driver an over-committed GPU does not refuse
the allocation, it moves GPU buffers into system memory, and the machine runs out of that instead.
