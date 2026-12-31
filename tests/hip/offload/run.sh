#!/bin/bash
# Tests for gpucc -fgpu-offload (docs/gpu-offload.md).
# Usage: tests/hip/offload/run.sh [path-to-gpucc]
# Optional environment:
#   BASE_GPUCC=<gpucc built without the offload change>  also checks that objects compiled without
#                                                        the flag are the same as that compiler's
#   HOSTCXX=<C++17 compiler>   also runs the rewrite as a stand-alone filter and compiles its output
#                              with gcc (an independent check of the generated test)
#   GPUCC_GPU_LOCK=<file>      gpucc and the test programs that use the GPU take this lock (flock) while
#                              they run (tests/hip/grun.sh; default ~/.cache/gpucc-gpu.lock, `none`: no lock)
# Needs a working GPU for the "runs on the GPU" checks; the CPU-path checks run anywhere.
cd "$(dirname "$0")/../../.."
G=${1:-$PWD/build-hip/gpucc}
L=$(dirname "$G")
T=tests/hip/offload
W=${TMPDIR:-/tmp}/gpucc-offload-$$; mkdir -p $W; trap 'rm -rf $W' EXIT
fail=0
ok()  { echo "ok    $1"; }
bad() { echo "FAIL  $1"; fail=1; }
R=$PWD/tests/hip/grun.sh        # one GPU user at a time, time limit, optional log: see that script
gpu() { $R 120 "$@"; }
cc_gpucc() { $R 120 $G "$@" 2>&1 | grep -v "is dangerous\|not implemented and will"; }
# gpucc's object bytes are not fully reproducible (for some files the data section comes out in one
# of a few orders from run to run), so "same object" is tested as: of four compiles each way, some
# object is common to both.
sums() { # <file for the checksums> <compiler> <arguments...>: four compiles of one file
  local out=$1 c=$2 i; shift 2; : > $out
  for i in 1 2 3 4; do $R 120 $c -c "$@" -o $W/sums.o >/dev/null 2>&1 && md5sum < $W/sums.o >> $out; done
}
common() { [ -n "$(comm -12 <(sort -u $1) <(sort -u $2))" ]; }
# compare the columns that must agree on the GPU path (name, counters, gaps), and bound the error column
forms_check() { # <output> <reference> <tolerance for double> <tolerance for float>
  [ "$(awk '{print $1,$3,$4,$5,$6,$7,$8}' $1)" = "$(awk '{print $1,$3,$4,$5,$6,$7,$8}' $2)" ] || return 1
  awk -v td=$3 -v tf=$4 '/counters/ { t = ($1 ~ /^float/) ? tf : td; if (!($10 <= t)) bad = 1 } END { exit bad }' $1
}

[ -f $L/libgpucc_offload.so ] && [ $L/libgpucc_offload.so -nt runtime/gpucc_offload.c ] || runtime/build.sh $L >/dev/null || bad "runtime library build"
LINK="-L$L -lgpucc_offload -Wl,-rpath,$L"

# 1. the run-time library on its own
gcc -O2 -Iruntime $T/rt_direct.c -o $W/rt_direct $LINK -lm && GPUCC_OFFLOAD_MIN=1 GPUCC_OFFLOAD_MIN_FIRST=1 gpu $W/rt_direct > $W/rt_direct.out 2>&1 \
  && ! grep -q FAIL $W/rt_direct.out && ok "runtime: $(grep -c '^ok' $W/rt_direct.out) direct calls" || bad "runtime direct calls"

# 2. recognised forms
gcc -O1 -ffp-contract=off -w $T/forms.c -o $W/forms.gcc -lm && $W/forms.gcc > $W/forms.ref
NF=$(grep -c counters $W/forms.ref)
cc_gpucc -fgpu-offload-report $T/forms.c -lm -o $W/forms.off > $W/forms.rep
[ "$(grep -c 'gpu-offload: .*matrix multiply' $W/forms.rep)" = "$NF" ] && ok "forms: $NF nests recognised" || bad "forms: recognised $(grep -c 'matrix multiply' $W/forms.rep) of $NF"
GPUCC_OFFLOAD_MIN=1 GPUCC_OFFLOAD_MIN_FIRST=1 GPUCC_OFFLOAD_VERBOSE=1 gpu $W/forms.off > $W/forms.gpu 2> $W/forms.log
# (one more GPU run than forms: the parent's multiply before the fork test; the forked child must report "no GPU")
[ "$(grep -c 'ran on the GPU' $W/forms.log)" = "$((NF + 1))" ] && [ "$(grep -c ': no GPU' $W/forms.log)" = 1 ] && forms_check $W/forms.gpu $W/forms.ref 1e-12 1e-5 \
  && ok "forms on the GPU: all $NF, largest error $(awk '{ if ($10 > m) m = $10 } END { print m }' $W/forms.gpu)" || bad "forms on the GPU"
# the CPU path, four ways: under the threshold, switched off, GPU libraries missing, no such device
$W/forms.off 2>&1 | cmp -s - $W/forms.ref && ok "forms under the default threshold: bit-identical to gcc" || bad "forms under the default threshold"
GPUCC_OFFLOAD_MIN=1 GPUCC_OFFLOAD_MIN_FIRST=1 GPUCC_OFFLOAD=0 $W/forms.off 2>&1 | cmp -s - $W/forms.ref && ok "forms with GPUCC_OFFLOAD=0: bit-identical to gcc" || bad "forms with GPUCC_OFFLOAD=0"
GPUCC_OFFLOAD_MIN=1 GPUCC_OFFLOAD_MIN_FIRST=1 GPUCC_OFFLOAD_ROCM_LIB=/nonexistent $W/forms.off 2>&1 | cmp -s - $W/forms.ref && ok "forms without GPU libraries: bit-identical to gcc" || bad "forms without GPU libraries"
GPUCC_OFFLOAD_MIN=1 GPUCC_OFFLOAD_MIN_FIRST=1 HIP_VISIBLE_DEVICES=63 gpu $W/forms.off 2>/dev/null | cmp -s - $W/forms.ref && ok "forms without a GPU device: bit-identical to gcc" || bad "forms without a GPU device"

# 3. objects compiled with -c and linked by gcc, shared and static library
cc_gpucc -c -fgpu-offload $T/forms.c -o $W/forms.o >/dev/null
gcc $W/forms.o -o $W/forms.dyn $LINK -lm 2>/dev/null && GPUCC_OFFLOAD_MIN=1 GPUCC_OFFLOAD_MIN_FIRST=1 gpu $W/forms.dyn > $W/forms.dyn.out 2>/dev/null && forms_check $W/forms.dyn.out $W/forms.ref 1e-12 1e-5 \
  && ok "gpucc -c, linked by gcc with the shared library" || bad "gpucc -c + gcc link (shared)"
gcc $W/forms.o $L/libgpucc_offload.a -o $W/forms.sta -lm -ldl -lpthread 2>/dev/null && GPUCC_OFFLOAD_MIN=1 GPUCC_OFFLOAD_MIN_FIRST=1 gpu $W/forms.sta > $W/forms.sta.out 2>/dev/null && forms_check $W/forms.sta.out $W/forms.ref 1e-12 1e-5 \
  && ok "gpucc -c, linked by gcc with the static library" || bad "gpucc -c + gcc link (static)"

# 4. near misses: nothing recognised, same object as without the flag, same output as gcc
gcc -O1 -ffp-contract=off -w $T/nearmiss.c -o $W/nearmiss.gcc && $W/nearmiss.gcc > $W/nearmiss.ref
cc_gpucc -c -fgpu-offload-report $T/nearmiss.c -o $W/nearmiss.on.o > $W/nearmiss.rep
sums $W/nearmiss.on $G -fgpu-offload $T/nearmiss.c; sums $W/nearmiss.off $G $T/nearmiss.c
[ ! -s $W/nearmiss.rep ] && common $W/nearmiss.on $W/nearmiss.off && ok "near misses: none recognised, object same as without the flag" || bad "near misses: $(grep -c . $W/nearmiss.rep) recognised or object differs"
gcc $W/nearmiss.on.o -o $W/nearmiss.exe 2>/dev/null && timeout 60 $W/nearmiss.exe | cmp -s - $W/nearmiss.ref && ok "near misses: bit-identical to gcc" || bad "near misses: output"

# 5. recognised shapes that the test must send to the CPU
gcc -O1 -ffp-contract=off -w $T/guarded.c -o $W/guarded.gcc && $W/guarded.gcc > $W/guarded.ref
cc_gpucc -fgpu-offload-report $T/guarded.c -o $W/guarded.off > $W/guarded.rep
GPUCC_OFFLOAD_MIN_FIRST=1 GPUCC_OFFLOAD_VERBOSE=1 gpu $W/guarded.off > $W/guarded.out 2> $W/guarded.log
[ "$(grep -c 'matrix multiply' $W/guarded.rep)" = 13 ] && ! grep -q "ran on the GPU" $W/guarded.log && [ "$(grep -c 'arrays overlap' $W/guarded.log)" = 2 ] && cmp -s $W/guarded.out $W/guarded.ref \
  && ok "guarded: wrong types, overlap, bad stride, tiny all stay on the CPU, bit-identical to gcc" || bad "guarded"

# 5a. several files in one invocation: the text of the files after a rewritten one moves
mkdir -p $W/multi && cc_gpucc -fgpu-offload --outdir $W/multi $T/nearmiss.c $T/forms.c tests/hip/memops.c $T/guarded.c $T/nearmiss.c >/dev/null
gcc $W/multi/forms.o -o $W/multi/forms $LINK -lm 2>/dev/null && gcc $W/multi/guarded.o -o $W/multi/guarded $LINK 2>/dev/null \
  && GPUCC_OFFLOAD_MIN=1 GPUCC_OFFLOAD_MIN_FIRST=1 gpu $W/multi/forms > $W/multi/forms.out 2>/dev/null && forms_check $W/multi/forms.out $W/forms.ref 1e-12 1e-5 \
  && gpu $W/multi/guarded 2>/dev/null | cmp -s - $W/guarded.ref && md5sum < $W/multi/0004_nearmiss.o > $W/multi/n4 && md5sum < $W/multi/0000_nearmiss.o > $W/multi/n0 && common $W/multi/n4 $W/nearmiss.off && common $W/multi/n0 $W/nearmiss.off \
  && ok "five files in one invocation" || bad "five files in one invocation"

gcc -O1 -w tests/hip/loops.c -o $W/loops.gcc -lm && cc_gpucc -fgpu-offload-report tests/hip/loops.c -lm -o $W/loops.off > $W/loops.rep
# 5b. the GPU is started only once enough work has gone by, or up front on request
GPUCC_OFFLOAD_VERBOSE=1 gpu $W/loops.off > /dev/null 2> $W/loops.def.log
GPUCC_OFFLOAD_WARM=1 GPUCC_OFFLOAD_VERBOSE=1 gpu $W/loops.off > /dev/null 2> $W/loops.warm.log
[ "$(grep -c 'ran on the GPU' $W/loops.def.log)" = 3 ] && [ "$(grep -c 'not started yet' $W/loops.def.log)" = 5 ] && [ "$(grep -c 'ran on the GPU' $W/loops.warm.log)" = 8 ] \
  && ok "deferred start: 5 of 8 multiplies on the CPU, then the GPU; GPUCC_OFFLOAD_WARM=1: all 8 on the GPU" || bad "deferred start"

# 6. the benchmark sources named in the task
P=benchmarks/PolyBenchC-4.2.1
if [ -d $P ]; then
  for k in blas/gemm:1 kernels/2mm:2 kernels/3mm:3; do
    n=$(basename ${k%:*}); want=${k#*:}; d=$P/linear-algebra/${k%:*}
    # full-precision dump instead of PolyBench's two decimals, so that the comparison means something
    mkdir -p $W/$n; cp $d/$n.c $W/$n/; sed 's/%0.2lf/%.17g/' $d/$n.h > $W/$n/$n.h
    F="-I$P/utilities -DMEDIUM_DATASET -DPOLYBENCH_DUMP_ARRAYS $W/$n/$n.c $P/utilities/polybench.c -lm"
    gcc -O1 -ffp-contract=off -w $F -o $W/$n.gcc && $W/$n.gcc 2> $W/$n.ref
    cc_gpucc -fgpu-offload-report $F -o $W/$n.off > $W/$n.rep
    GPUCC_OFFLOAD_MIN=1 GPUCC_OFFLOAD_MIN_FIRST=1 GPUCC_OFFLOAD_VERBOSE=1 gpu $W/$n.off 2> $W/$n.err
    grep -v '^gpucc-offload:' $W/$n.err > $W/$n.dump
    [ "$(grep -c 'matrix multiply' $W/$n.rep)" = $want ] && [ "$(grep -c 'ran on the GPU' $W/$n.err)" = $want ] && r=$($T/cmp_tol.py $W/$n.dump $W/$n.ref 1e-10) \
      && ok "PolyBench $n (MEDIUM): $want nest(s) on the GPU, $r" || bad "PolyBench $n: $r"
    GPUCC_OFFLOAD=0 $W/$n.off 2>&1 | cmp -s - $W/$n.ref && ok "PolyBench $n on the CPU path: bit-identical to gcc" || bad "PolyBench $n CPU path"
  done
fi
GPUCC_OFFLOAD_MIN_FIRST=1 GPUCC_OFFLOAD_VERBOSE=1 gpu $W/loops.off > $W/loops.out 2> $W/loops.log
# k_matmul is 256x256x256 (over the threshold): its checksum line is an integer cast of a sum, compare loosely
[ "$(grep -c 'matrix multiply' $W/loops.rep)" = 1 ] && [ "$(grep -c 'ran on the GPU' $W/loops.log)" = 8 ] \
  && [ "$($W/loops.gcc | grep -v matmul_f64 | awk '{print $1, $2}')" = "$(grep -v matmul_f64 $W/loops.out | awk '{print $1, $2}')" ] \
  && awk '/matmul_f64/ {print $2}' $W/loops.out > $W/a.txt && $W/loops.gcc | awk '/matmul_f64/ {print $2}' > $W/b.txt && $T/cmp_tol.py $W/a.txt $W/b.txt 1e-9 >/dev/null \
  && ok "tests/hip/loops.c: k_matmul on the GPU (8 calls), every checksum agrees" || bad "tests/hip/loops.c"
M=benchmarks/llvm-test-suite/SingleSource/Benchmarks/Misc/matmul_f64_4x4.c
if [ -f $M ]; then
  cc_gpucc -c -fgpu-offload-report -DSMALL_PROBLEM_SIZE $M -o $W/m44.on.o > $W/m44.rep
  sums $W/m44.on $G -fgpu-offload -DSMALL_PROBLEM_SIZE $M; sums $W/m44.off $G -DSMALL_PROBLEM_SIZE $M
  [ ! -s $W/m44.rep ] && common $W/m44.on $W/m44.off && ok "matmul_f64_4x4.c: untouched (no loop nest in it)" || bad "matmul_f64_4x4.c"
fi

# 7. without the flag nothing changes
if [ -n "$BASE_GPUCC" ]; then
  same=1
  for f in $T/forms.c $T/guarded.c tests/hip/loops.c tests/hip/memops.c; do
    sums $W/base.sums $BASE_GPUCC $f; sums $W/new.sums $G $f
    common $W/base.sums $W/new.sums || { same=0; echo "      differs: $f"; }
  done
  [ $same = 1 ] && ok "without the flag: objects identical to the baseline compiler's" || bad "without the flag: objects differ from the baseline"
fi

# 8. the rewrite as a filter, its output compiled by gcc
if [ -n "$HOSTCXX" ]; then
  $HOSTCXX -O1 $T/rewrite_filter.cpp -o $W/rwf 2>/dev/null && gcc -E -P $T/forms.c | $W/rwf > $W/forms.rw.c 2>/dev/null \
    && gcc -O1 -ffp-contract=off -Wall -Werror $W/forms.rw.c -o $W/forms.rw $LINK -lm 2> $W/forms.rw.err && GPUCC_OFFLOAD_MIN=1 GPUCC_OFFLOAD_MIN_FIRST=1 GPUCC_OFFLOAD_VERBOSE=1 gpu $W/forms.rw > $W/forms.rw.out 2> $W/forms.rw.log \
    && [ "$(grep -c 'ran on the GPU' $W/forms.rw.log)" = "$((NF + 1))" ] && forms_check $W/forms.rw.out $W/forms.ref 1e-12 1e-5 \
    && gcc -E -P $T/guarded.c | $W/rwf 2>/dev/null > $W/guarded.rw.c && gcc -O1 -ffp-contract=off -w $W/guarded.rw.c -o $W/guarded.rw $LINK && GPUCC_OFFLOAD_MIN_FIRST=1 GPUCC_OFFLOAD_VERBOSE=1 gpu $W/guarded.rw 2> $W/guarded.rw.log | cmp -s - $W/guarded.ref \
    && ! grep -q "ran on the GPU" $W/guarded.rw.log \
    && ok "rewrite filter + gcc: forms on the GPU, guarded on the CPU" || bad "rewrite filter + gcc"
fi
# 9. loop nests with a GPU kernel from a sidecar file (-fgpu-kernels, docs/llm-gpu-kernels.md)
$T/kernels.sh $G > $W/kernels.log 2>&1 || fail=1
grep '^ok\|^FAIL\|^skip' $W/kernels.log
[ $fail = 0 ] && echo "OFFLOAD ALL PASSED" || echo "OFFLOAD SOME FAILED"
exit $fail
