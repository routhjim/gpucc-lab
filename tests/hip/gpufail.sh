#!/bin/bash
# Usage: gpufail.sh <gpucc> [step]   A GPU call that fails must never stay without a message. Every step-th kernel launch and device
# allocation of a compile reports "out of memory" once (the compile waits, tries again and writes the same object), and some
# report it for good (exit status not 0, a message, and no object, not even one from before). Nothing uses up the GPU's memory.
G=$1; S=${2:-25}; W=$(mktemp -d); trap 'rm -rf $W' EXIT; bad=0; n=0
T=$(dirname "$0"); python3 $T/vector/fuzz_block.py --write 4 $W/v.c
unset GPUCC_TEST_FAIL_LAUNCH GPUCC_TEST_FAIL_ALLOC
timeout 60 $G -w -c $W/v.c -o $W/ref.o || { echo "no reference"; exit 1; }
for what in LAUNCH ALLOC; do
  for ((k = 1; k < 400; k += S)); do
    rm -f $W/a.o; t0=$(date +%s%N)
    env GPUCC_TEST_FAIL_$what=$k:1 timeout 60 $G -w -c $W/v.c -o $W/a.o 2> $W/err && cmp -s $W/a.o $W/ref.o || { echo "$what $k, once: no object or another one: $(head -1 $W/err)"; bad=1; }
    n=$((n + 1))
  done
  for k in 1 2 $((S + 7)); do
    echo old > $W/b.o
    env GPUCC_TEST_FAIL_$what=$k timeout 60 $G -w -c $W/v.c -o $W/b.o 2> $W/err; rc=$?
    [ $rc = 1 ] && [ ! -e $W/b.o ] && grep -q "GPU out of memory" $W/err || { echo "$what $k, for good: exit status $rc, $(ls $W/b.o 2>/dev/null), $(head -1 $W/err)"; bad=1; }
    n=$((n + 1))
  done
done
echo "$n failures of GPU calls, $([ $bad = 0 ] && echo "none without a message" || echo "FAULTS")"; exit $bad
