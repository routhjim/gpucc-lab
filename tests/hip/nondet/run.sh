#!/bin/bash
# Open bug: compiling a.c and b.c in ONE gpucc invocation gives one of two different b.o files
# from run to run (one is wrong: the double array parameter of print_array is read as bytes).
# Each file alone is stable. Usage: tests/hip/nondet/run.sh [gpucc] [runs]
cd "$(dirname "$0")"; G=${1:-../../../build-hip/gpucc}; N=${2:-30}
T=$(mktemp -d); trap 'rm -rf $T' EXIT
for i in $(seq 1 $N); do rm -rf $T/o; mkdir $T/o; timeout 300 $G --outdir $T/o a.c b.c >/dev/null 2>&1; md5sum < $T/o/b.o | cut -c1-8; done | sort | uniq -c
