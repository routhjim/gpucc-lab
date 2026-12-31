#!/bin/bash
# Determinism check: compiles a.c and b.c in ONE gpucc invocation N times and prints the distinct b.o
# hashes. One hash is expected. Before the stale-read fix (see l1_stale.cu) this gave two variants, one
# of them wrong: print_array read its double array parameter as bytes, because the thread compiling
# it saw a stale copy of the pointer-to-double type record that the thread compiling kernel_lu had
# just created. Usage: tests/hip/nondet/run.sh [gpucc] [runs]; exit status 1 if the hashes differ.
cd "$(dirname "$0")"; G=${1:-../../../build-hip/gpucc}; N=${2:-30}
T=$(mktemp -d); trap 'rm -rf $T' EXIT
for i in $(seq 1 $N); do rm -rf $T/o; mkdir $T/o; ../grun.sh 300 $G --outdir $T/o a.c b.c >/dev/null 2>&1; md5sum < $T/o/b.o | cut -c1-8; done | sort | uniq -c > $T/res
cat $T/res; [ "$(wc -l < $T/res)" = 1 ]
