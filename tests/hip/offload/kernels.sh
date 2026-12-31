#!/bin/bash
# Tests for gpucc -fgpu-kernels=<sidecar> (docs/llm-gpu-kernels.md): loop nests that run a GPU kernel
# from a verified sidecar entry. Called by tests/hip/offload/run.sh with the same arguments.
# Usage: tests/hip/offload/kernels.sh [path-to-gpucc]
# The CPU-path checks run anywhere. The GPU-path checks need ROCM (the SDK root, as for
# build-hip.sh; TOOLCHAIN as there) to compile the two kernel libraries, and a GPU.
cd "$(dirname "$0")/../../.."
G=${1:-$PWD/build-hip/gpucc}
L=$(dirname "$G")
T=tests/hip/offload/kernels
W=${TMPDIR:-/tmp}/gpucc-gk-$$; mkdir -p $W/heat $W/scale; trap 'rm -rf $W' EXIT
fail=0
ok()  { echo "ok    $1"; }
bad() { echo "FAIL  $1"; fail=1; }
# gpu [VAR=value ...] program arguments: a program that may use the GPU, under the machine's GPU lock
# (tests/hip/grun.sh: one GPU user at a time, a time limit that does not count the wait for the GPU, a log line per run)
R=$PWD/tests/hip/grun.sh
gpu() { $R 120 env "$@"; }
cc_gpucc() { $R 120 $G "$@" 2>&1 | grep -v "is dangerous\|not implemented and will"; }
sums() { local out=$1 c=$2 i; shift 2; : > $out; for i in 1 2 3 4; do $R 120 $c -c "$@" -o $W/sums.o >/dev/null 2>&1 && md5sum < $W/sums.o >> $out; done; }
common() { [ -n "$(comm -12 <(sort -u $1) <(sort -u $2))" ]; }
ON="GPUCC_OFFLOAD_KMIN=1 GPUCC_OFFLOAD_MIN_FIRST=1 GPUCC_OFFLOAD_VERBOSE=1"

# The sidecars as scripts/llmrw/llmgk.py wrote them, in a scratch directory together with the
# kernel libraries: "@GKDIR@" in an entry is the directory of its sidecar.
cp $T/heat/gk_prog.c.gpucc-hints $W/heat/; cp $T/scale/gk_prog.c.gpucc-hints $W/scale/
KF="-fgpu-kernels=$W/heat/gk_prog.c.gpucc-hints -fgpu-kernels=$W/scale/gk_prog.c.gpucc-hints"
havelib=0
if [ -n "$ROCM" ] && [ -x "$ROCM/lib/llvm/bin/clang++" ]; then
  C="--rocm-path=$ROCM --rocm-device-lib-path=$ROCM/lib/llvm/amdgcn/bitcode"
  if [ -n "$TOOLCHAIN" ]; then C="$C --gcc-install-dir=$(ls -d $TOOLCHAIN/lib/gcc/x86_64-conda-linux-gnu/* | tail -1) --sysroot=$TOOLCHAIN/x86_64-conda-linux-gnu/sysroot"; fi
  havelib=1
  for k in heat scale; do
    for s in $T/$k/kernels/*.hip.cpp; do
      so=$W/$k/gk_$(basename $s .hip.cpp).so
      $ROCM/lib/llvm/bin/clang++ -x hip --offload-arch=${GPU_ARCH:-gfx1100} $C -std=c++17 -O2 -ffp-contract=off -fPIC -Iscripts/llmrw/gk -isystem $ROCM/include -Wno-everything -c $s -o $W/k.o 2>$W/k.err \
        && $ROCM/lib/llvm/bin/clang++ $C --hip-link -shared $W/k.o -o $so -L$ROCM/lib -lamdhip64 2>>$W/k.err || havelib=0
    done
  done
  [ $havelib = 1 ] && ok "kernel libraries built" || bad "kernel libraries: $(tail -2 $W/k.err)"
fi

gcc -O1 -ffp-contract=off -w $T/gk_prog.c -o $W/prog.gcc && $W/prog.gcc 40 3 > $W/ref40 && $W/prog.gcc 300 20 > $W/ref300
cc_gpucc -fgpu-offload-report $KF $T/gk_prog.c -o $W/prog > $W/rep
[ "$(grep -c 'gpu-kernels: input 0: kernel ' $W/rep)" = 2 ] && ok "both nests rewritten" || bad "rewrite: $(cat $W/rep)"

# 1. the CPU path, four ways: under each kernel's own minimum, switched off, no device, kernel libraries missing
GPUCC_OFFLOAD_VERBOSE=1 $W/prog 40 3 > $W/out 2> $W/log
cmp -s $W/out $W/ref40 && ! grep -q "ran on the GPU" $W/log && ok "under the kernels' minimum work: CPU, same output as gcc" || bad "under the minimum"
env $ON GPUCC_OFFLOAD=0 $W/prog 40 3 2> $W/log | cmp -s - $W/ref40 && ! grep -q "ran on the GPU" $W/log && ok "GPUCC_OFFLOAD=0: same output as gcc" || bad "GPUCC_OFFLOAD=0"
gpu $ON HIP_VISIBLE_DEVICES=63 $W/prog 40 3 2> $W/log | cmp -s - $W/ref40 && ! grep -q "ran on the GPU" $W/log && ok "no GPU device: same output as gcc" || bad "no GPU device"
gpu $ON GPUCC_OFFLOAD_KERNEL_DIR=/nonexistent $W/prog 40 3 2> $W/log | cmp -s - $W/ref40 && ! grep -q "ran on the GPU" $W/log && ok "kernel libraries missing: same output as gcc" || bad "kernel libraries missing"

gpu $ON GPUCC_OFFLOAD_MIN_CPUS=100000 $W/prog 40 3 2> $W/log | cmp -s - $W/ref40 && ! grep -q "ran on the GPU" $W/log && grep -q "fewer than" $W/log && ok "fewer CPUs than GPUCC_OFFLOAD_MIN_CPUS: GPU not started, same output as gcc" || bad "GPUCC_OFFLOAD_MIN_CPUS"

# 2. the GPU path
if [ $havelib = 1 ] && gpu $ON $W/prog 40 3 > $W/out 2> $W/log && grep -q "ran on the GPU" $W/log; then
  # heat: 2 calls run, the overlapping one is refused, n = 2 and 0 steps never reach the library;
  # scale: 2 calls run (the small one too: the threshold is off), 2 are refused for overlap
  cmp -s $W/out $W/ref40 && [ "$(grep -c 'ran on the GPU' $W/log)" = 4 ] && [ "$(grep -c 'arrays overlap' $W/log)" = 3 ] \
    && ok "GPU path: 4 nests on the GPU, 3 refused for overlap, output bit-identical to gcc" || bad "GPU path: $(grep -c 'ran on the GPU' $W/log) ran, $(grep -c 'arrays overlap' $W/log) overlap"
  gpu $ON $W/prog 300 20 2> $W/log | cmp -s - $W/ref300 && ok "GPU path, 300 x 300, 20 steps: bit-identical to gcc" || bad "GPU path 300"
  # Pinned to one CPU: without the guard in the run-time library the HSA runtime hung at start-up
  # every time (docs/amd-toolchain.md, "A start-up race in the HSA runtime").
  if command -v taskset >/dev/null; then
    pin=0; for i in 1 2 3 4; do gpu $ON taskset -c 0 $W/prog 40 3 2> $W/log | cmp -s - $W/ref40 && [ "$(grep -c 'ran on the GPU' $W/log)" = 4 ] && pin=$((pin + 1)); done
    [ $pin = 4 ] && ok "pinned to one CPU: 4 of 4 runs on the GPU, same output" || bad "pinned to one CPU: $pin of 4 runs"
  fi
  # the same program three times: identical
  gpu $ON $W/prog 300 20 > $W/o2 2>/dev/null; gpu $ON $W/prog 300 20 > $W/o3 2>/dev/null
  cmp -s $W/o2 $W/o3 && cmp -s $W/o2 $W/ref300 && ok "three GPU runs give the same output" || bad "GPU runs differ"
  # The kernels' own thresholds and the deferred start. At 800 x 800 and 20 steps the first heat call
  # is 25.5e6 element updates (over its minimum of 4e6) and the first scale call 0.64e6 (over its
  # 5e4). With the start-up threshold at 26e6 the heat call is counted and runs on the CPU, and the
  # scale call starts the GPU.
  $W/prog.gcc 800 20 > $W/ref800
  gpu GPUCC_OFFLOAD_MIN_FIRST=26000000 GPUCC_OFFLOAD_VERBOSE=1 $W/prog 800 20 > $W/out 2> $W/log
  cmp -s $W/out $W/ref800 && [ "$(grep -c 'ran on the GPU' $W/log)" = 1 ] && [ "$(grep -c 'kernel .*not started yet' $W/log)" = 1 ] && ok "thresholds: deferred start, then the GPU; same output" || bad "thresholds"
  # Only the bytes the kernel changed are stored: with the rows the nest never writes on read-only
  # pages the GPU path must still work (and copying the arrays back whole must fault, which shows
  # that the test can fail).
  $W/prog.gcc 100 4 ro > $W/refro
  gpu $ON $W/prog 100 4 ro > $W/out 2> $W/log; rc1=$?
  # (this run is meant to die on the read-only pages: it is kept out of the gate's log of GPU processes,
  #  where a crash fails the whole run)
  GPUCC_RUN_LOG= gpu $ON GPUCC_OFFLOAD_WHOLE_COPYBACK=1 $W/prog 100 4 ro > /dev/null 2>&1; rc2=$?
  [ $rc1 = 0 ] && cmp -s $W/out $W/refro && grep -q "ran on the GPU" $W/log && [ $rc2 != 0 ] && ok "elements the nest does not write are not stored (read-only pages)" || bad "read-only rows: status $rc1, whole copy-back status $rc2"
  # device memory: a call whose buffers would not leave the reserve free is refused (the reserve set absurdly high)
  gpu $ON GPUCC_OFFLOAD_RESERVE_MB=100000000 $W/prog 40 3 2> $W/log | cmp -s - $W/ref40 && grep -q "over memory budget" $W/log && ! grep -q "ran on the GPU" $W/log \
    && ok "device-memory reserve: refused, CPU, same output" || bad "device-memory reserve"
else
  echo "skip  GPU path (no ROCM compiler or no GPU)"
fi

# 3. a sidecar that no longer matches the source does nothing: same object as without it
sed 's/0\.25 \*/0.26 */' $T/gk_prog.c > $W/gk_prog.c
cc_gpucc -c -fgpu-offload-report $KF $W/gk_prog.c -o $W/stale.o > $W/rep
sums $W/stale.on $G $KF $W/gk_prog.c; sums $W/stale.off $G $W/gk_prog.c
grep -q "stale entry" $W/rep && [ "$(grep -c 'gpu-kernels: input 0: kernel ' $W/rep)" = 1 ] && ok "changed function: its entry is reported stale, the other one still applies" || bad "stale entry: $(cat $W/rep)"
sed 's/ppkey=[0-9a-f]*/ppkey=0000000000000001/g' $W/heat/gk_prog.c.gpucc-hints > $W/none.hints
sums $W/none.on $G -fgpu-kernels=$W/none.hints $T/gk_prog.c; sums $W/none.off $G $T/gk_prog.c
common $W/none.on $W/none.off && ok "no matching entry: object same as without the option" || bad "no matching entry: object differs"

# 4. the rewrite as a stand-alone filter, its output compiled by gcc with warnings as errors
if [ -n "$HOSTCXX" ]; then
  $HOSTCXX -O1 -std=c++17 scripts/llmrw/gk/gkfilter.cpp -o $W/gkf 2>/dev/null && cat $W/heat/gk_prog.c.gpucc-hints $W/scale/gk_prog.c.gpucc-hints | sed "s|@GKDIR@|$W/heat|" > $W/all.hints \
    && gcc -E -P $T/gk_prog.c | $W/gkf apply $W/all.hints --any-key > $W/rw.c 2> $W/rw.log && grep -q "2 nest" $W/rw.log \
    && gcc -O1 -ffp-contract=off -Wall -Werror -Wno-maybe-uninitialized $W/rw.c -o $W/rw -L$L -lgpucc_offload -Wl,-rpath,$L 2> $W/rw.err \
    && env $ON GPUCC_OFFLOAD=0 $W/rw 40 3 2>/dev/null | cmp -s - $W/ref40 && ok "rewrite filter + gcc -Wall -Werror: compiles, CPU path same output" || bad "rewrite filter + gcc: $(head -3 $W/rw.err)"
fi
[ $fail = 0 ] && echo "KERNELS ALL PASSED" || echo "KERNELS SOME FAILED"
exit $fail
