#!/bin/bash
# PolyBench gemm, 2mm, 3mm: gcc -O3 against gpucc against gpucc -fgpu-offload (docs/gpu-offload.md).
# Usage: tests/hip/offload/polybench.sh [path-to-gpucc] [dataset ...]     default: LARGE EXTRALARGE
# Seconds are the kernel time each program prints (-DPOLYBENCH_TIME). The arrays are dumped after
# the timed region with 17 significant digits (PolyBench's own format keeps two decimals) and
# compared with the gcc -O3 build's dump: "largest difference" is the largest |a-b| / (|b|+1),
# which must stay under TOL (default 1e-10).
# Environment: GPUCC_GPU_LOCK (flock file, default ~/.cache/gpucc-gpu.lock), GPUCC_TIMING_LOCK (flock file; optional).
cd "$(dirname "$0")/../../.."
G=${1:-$PWD/build-hip/gpucc}; shift
SETS=${*:-LARGE EXTRALARGE}
TOL=${TOL:-1e-10}
T=tests/hip/offload; P=benchmarks/PolyBenchC-4.2.1
W=${TMPDIR:-/tmp}/gpucc-offload-pb-$$; mkdir -p $W; trap 'rm -rf $W' EXIT
GL=${GPUCC_GPU_LOCK:-${XDG_CACHE_HOME:-$HOME/.cache}/gpucc-gpu.lock}   # the lock gpucc runs take too (`none`: no lock)
lk() { local c=("$@"); [ "$GL" != none ] && c=(flock "$GL" "${c[@]}"); [ -n "$GPUCC_TIMING_LOCK" ] && c=(flock "$GPUCC_TIMING_LOCK" "${c[@]}"); "${c[@]}"; }
tl() { if [ -n "$GPUCC_TIMING_LOCK" ]; then flock "$GPUCC_TIMING_LOCK" "$@"; else "$@"; fi; }
echo "| kernel | dataset | gcc -O3 s | gpucc s | gpucc -fgpu-offload s | same, GPU started at program start s | nests on the GPU | gpucc vs gcc -O3 | offload vs gcc -O3: largest difference |"
echo "|---|---|---:|---:|---:|---:|---:|---|---|"
for ds in $SETS; do
  for k in blas/gemm kernels/2mm kernels/3mm; do
    n=$(basename $k); d=$P/linear-algebra/$k
    mkdir -p $W/$n; cp $d/$n.c $W/$n/; sed 's/%0.2lf/%.17g/' $d/$n.h > $W/$n/$n.h
    F="-I$P/utilities -D${ds}_DATASET -DPOLYBENCH_TIME -DPOLYBENCH_DUMP_ARRAYS $W/$n/$n.c $P/utilities/polybench.c -lm"
    gcc -O3 -w $F -o $W/$n.gcc
    tests/hip/grun.sh 120 $G $F -o $W/$n.gpucc >/dev/null 2>&1
    tests/hip/grun.sh 120 $G -fgpu-offload $F -o $W/$n.off >/dev/null 2>&1
    tg=$(tl $W/$n.gcc 2> $W/ref.dump)
    tc=$(tl $W/$n.gpucc 2> $W/cpu.dump)
    to=$(GPUCC_OFFLOAD_VERBOSE=1 lk $W/$n.off 2> $W/off.err)
    tw=$(GPUCC_OFFLOAD_WARM=1 lk $W/$n.off 2>/dev/null)
    ng=$(grep -c 'ran on the GPU' $W/off.err); grep -v '^gpucc-offload:' $W/off.err > $W/off.dump
    cmp -s $W/cpu.dump $W/ref.dump && same="bit-identical" || same="DIFFERENT"
    r=$($T/cmp_tol.py $W/off.dump $W/ref.dump $TOL | sed 's/.*largest relative difference //')
    echo "| $n | $ds | $tg | $tc | $to | $tw | $ng | $same | $r |"
  done
done
