#!/bin/bash
# The guard against the HSA runtime's start-up race (hip-compat/rt_start_guard.hpp, docs/amd-toolchain.md).
# Every thread creator is made to lose the race with the thread it creates (slow_creator.c). A gpucc
# without the guard then hangs in the preprocessor or dies with SIGSEGV in libhsa-runtime64, every
# time; with the guard the compiles succeed. A compile here may hold the GPU for 20 s at most
# (GPUCC_LOCK_MAX_S, where the GPU-lock library is loaded); waiting for the GPU does not count.
# Usage: tests/hip/rtstart/run.sh [path-to-gpucc] [runs]
cd "$(dirname "$0")/../../.."
G=${1:-$PWD/build-hip/gpucc}; N=${2:-3}; D=tests/hip/rtstart; fail=0
W=${TMPDIR:-/tmp}/gpucc-rtstart-$$; mkdir -p $W; trap 'rm -rf $W' EXIT
ok()  { echo "ok    $1"; }
bad() { echo "FAIL  $1"; fail=1; }
gcc -O1 -shared -fPIC $D/slow_creator.c -o $W/slow_creator.so -ldl || { echo "FAIL  build slow_creator.so"; exit 1; }
for i in $(seq $N); do
  rm -f $W/t.o
  LD_PRELOAD=${LD_PRELOAD:+$LD_PRELOAD:}$W/slow_creator.so GPUCC_LOCK_MAX_S=20 timeout 900 $G -c tests/hip/switch.c -o $W/t.o >$W/t.log 2>&1
  rc=$?; why=
  [ $rc = 124 ] && { grep -q 'GPU-lock watchdog' $W/t.log && why=", hung: stopped after 20 s on the GPU" || why=", no result in 900 s"; }
  [ $rc = 0 ] && [ -s $W/t.o ] && ok "compile $i with every thread ahead of its creator" || bad "compile $i with every thread ahead of its creator (exit status $rc$why)"
done
exit $fail
