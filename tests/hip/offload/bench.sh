#!/bin/bash
# Timings behind docs/gpu-offload.md: the matrix-multiply nest of bench_matmul.c built by gcc -O3,
# by gpucc, and by gpucc -fgpu-offload, at a list of sizes.
# Usage: tests/hip/offload/bench.sh [path-to-gpucc] [size ...]     a size is n or nxmxk
# Environment: GPUCC_GPU_LOCK (flock file, default ~/.cache/gpucc-gpu.lock), GPUCC_TIMING_LOCK (flock file; optional), CPU_MAX (largest n*m*k the
# two CPU builds are run at; default: all).
# Output: one row per size. CPU columns are the best call; "first" is the first GPU call of the
# process (includes loading HIP and rocBLAS and starting the device), "steady" the best later call,
# and the last three columns split a steady call into copy in, multiply, copy out.
cd "$(dirname "$0")/../../.."
G=${1:-$PWD/build-hip/gpucc}; shift
SIZES=${*:-64 128 256 512 1024 2048 4096 1000x3000x500}
T=tests/hip/offload
W=${TMPDIR:-/tmp}/gpucc-offload-bench-$$; mkdir -p $W; trap 'rm -rf $W' EXIT
GL=${GPUCC_GPU_LOCK:-${XDG_CACHE_HOME:-$HOME/.cache}/gpucc-gpu.lock}   # the lock gpucc runs take too (`none`: no lock)
lk() { local c=("$@"); [ "$GL" != none ] && c=(flock "$GL" "${c[@]}"); [ -n "$GPUCC_TIMING_LOCK" ] && c=(flock "$GPUCC_TIMING_LOCK" "${c[@]}"); "${c[@]}"; }
tl() { if [ -n "$GPUCC_TIMING_LOCK" ]; then flock "$GPUCC_TIMING_LOCK" "$@"; else "$@"; fi; }
gcc -O3 $T/bench_matmul.c -o $W/b.gcc
tests/hip/grun.sh 120 $G $T/bench_matmul.c -o $W/b.gpucc >/dev/null 2>&1
tests/hip/grun.sh 120 $G -fgpu-offload $T/bench_matmul.c -o $W/b.off >/dev/null 2>&1
best() { awk '/^call/ { if (min == "" || $3 < min) min = $3 } END { print min }' $1; }
echo "| size | gcc -O3 ms | gpucc ms | offload first ms | offload steady ms | copy in ms | multiply ms | copy out ms | checksum agrees |"
echo "|---|---:|---:|---:|---:|---:|---:|---:|---|"
for sz in $SIZES; do
  IFS=x read n m k <<< "$sz"; m=${m:-$n}; k=${k:-$n}
  work=$((n * m * k)); reps=3; [ $work -gt 600000000 ] && reps=2; [ $work -gt 5000000000 ] && reps=1
  if [ -z "$CPU_MAX" ] || [ $work -le $CPU_MAX ]; then
    tl $W/b.gcc $n $m $k $reps > $W/gcc.out; tl $W/b.gpucc $n $m $k $reps > $W/gpucc.out
    tg=$(best $W/gcc.out); tc=$(best $W/gpucc.out)
  else tg=-; tc=-; : > $W/gcc.out; fi
  GPUCC_OFFLOAD_MIN=1 GPUCC_OFFLOAD_MIN_FIRST=1 GPUCC_OFFLOAD_VERBOSE=2 lk $W/b.off $n $m $k $((reps > 1 ? 5 : 3)) > $W/off.out 2> $W/off.err
  first=$(awk '/^call 0/ {print $3}' $W/off.out); steady=$(grep -v '^call 0' $W/off.out | best /dev/stdin)
  # the breakdown of the call with the smallest total among the later ones
  read cin mul cout <<< $(grep 'to GPU' $W/off.err | tail -n +2 | sed 's/.*to GPU \([0-9.]*\) ms, multiply \([0-9.]*\) ms, back \([0-9.]*\) ms/\1 \2 \3/' | awk '{ t = $1 + $2 + $3; if (min == "" || t < min) { min = t; l = $0 } } END { print l }')
  agree=-
  if [ -s $W/gcc.out ]; then
    # the CPU builds accumulate over their own number of calls; rerun gcc's count on the GPU build for the comparison
    GPUCC_OFFLOAD_MIN=1 GPUCC_OFFLOAD_MIN_FIRST=1 lk $W/b.off $n $m $k $reps 2>/dev/null | grep checksum > $W/a.txt; grep checksum $W/gcc.out > $W/b.txt
    $T/cmp_tol.py $W/a.txt $W/b.txt 1e-9 >/dev/null && agree=yes || agree=NO
  fi
  echo "| $sz | $tg | $tc | $first | $steady | $cin | $mul | $cout | $agree |"
done
