#!/bin/bash
# Tests for GPU offload (docs/gpu-offload.md). Unless a check says otherwise, results on the GPU must be
# byte for byte those of the program's own loops.
# Usage: tests/hip/offload/run.sh [path-to-gpucc]
# Optional environment:
#   BASE_GPUCC=<gpucc built without the offload change>  also checks that objects compiled with
#                                                        -fno-gpu-offload are the same as that compiler's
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

[ -f $L/libgpucc_offload.o ] && [ -z "$(find runtime -newer $L/libgpucc_offload.o -type f)" ] || runtime/build.sh $L >/dev/null || bad "runtime library build"
LINK="-L$L -lgpucc_offload -Wl,-rpath,$L"
ON="env GPUCC_OFFLOAD_MIN=1 GPUCC_OFFLOAD_MIN_FIRST=1 GPUCC_OFFLOAD_VERBOSE=1"   # everything that may goes to the GPU, on record
ran() { grep -c "ran on the GPU" $1; }
mms() { grep -c "gemm.*$2" $1; }

# 1. the run-time library on its own
gcc -O2 -Iruntime $T/rt_direct.c -o $W/rt_direct $LINK -lm && GPUCC_OFFLOAD_MIN=1 GPUCC_OFFLOAD_MIN_FIRST=1 gpu $W/rt_direct > $W/rt_direct.out 2>&1 \
  && ! grep -q FAIL $W/rt_direct.out && ok "runtime: $(grep -c '^ok' $W/rt_direct.out) direct calls" || bad "runtime direct calls"

gcc -O1 -ffp-contract=off -Iruntime $T/rt_exact.c $L/libgpucc_offload.o -o $W/rt_exact -lm -ldl -lpthread
gpu $ON $W/rt_exact > $W/rt_exact.out 2>/dev/null && ok "runtime: $(sed -n 's/^ok *exact: //p' $W/rt_exact.out)" || bad "runtime exact: $(grep FAIL $W/rt_exact.out | head -3)"
GPUCC_OFFLOAD_CHUNK=1 gpu $ON $W/rt_exact > $W/rt_exact.out 2>/dev/null && ok "runtime: the same in many short launches" || bad "runtime exact, short launches"
gpu $ON $W/rt_exact nan > $W/rt_nan.out 2> $W/rt_nan.log && [ "$(grep -c 'result has a NaN' $W/rt_nan.log)" -ge 2 ] && ok "runtime: NaN results are left to the loop" || bad "runtime NaN"

# 2. recognised forms
gcc -O1 -ffp-contract=off -w $T/forms.c -o $W/forms.gcc -lm && $W/forms.gcc > $W/forms.ref
NF=$(grep -c counters $W/forms.ref)
cc_gpucc -fgpu-offload-report $T/forms.c -lm -o $W/forms.off > $W/forms.rep
[ "$(grep -c 'gpu-offload: .*matrix multiply' $W/forms.rep)" = "$NF" ] && ok "forms: $NF nests recognised" || bad "forms: recognised $(grep -c 'matrix multiply' $W/forms.rep) of $NF"
GPUCC_OFFLOAD_MIN=1 GPUCC_OFFLOAD_MIN_FIRST=1 GPUCC_OFFLOAD_VERBOSE=1 gpu $W/forms.off > $W/forms.gpu 2> $W/forms.log
# (one more GPU run than forms: the parent's multiply before the fork test; the forked child must report "no GPU")
[ "$(grep -c 'ran on the GPU' $W/forms.log)" = "$((NF + 1))" ] && [ "$(grep -c ': no GPU' $W/forms.log)" = 1 ] && cmp -s $W/forms.gpu $W/forms.ref \
  && ok "forms on the GPU: all $NF, bit-identical to gcc" || bad "forms on the GPU"
# the CPU path, four ways: under the threshold, switched off, GPU libraries missing, no such device
$W/forms.off 2>&1 | cmp -s - $W/forms.ref && ok "forms under the default threshold: bit-identical to gcc" || bad "forms under the default threshold"
GPUCC_OFFLOAD_MIN=1 GPUCC_OFFLOAD_MIN_FIRST=1 GPUCC_OFFLOAD=0 $W/forms.off 2>&1 | cmp -s - $W/forms.ref && ok "forms with GPUCC_OFFLOAD=0: bit-identical to gcc" || bad "forms with GPUCC_OFFLOAD=0"
GPUCC_OFFLOAD_MIN=1 GPUCC_OFFLOAD_MIN_FIRST=1 GPUCC_OFFLOAD_ROCM_LIB=/nonexistent $W/forms.off 2>&1 | cmp -s - $W/forms.ref && ok "forms without GPU libraries: bit-identical to gcc" || bad "forms without GPU libraries"
GPUCC_OFFLOAD_MIN=1 GPUCC_OFFLOAD_MIN_FIRST=1 HIP_VISIBLE_DEVICES=63 gpu $W/forms.off 2>/dev/null | cmp -s - $W/forms.ref && ok "forms without a GPU device: bit-identical to gcc" || bad "forms without a GPU device"

# (-ffast-math: a GPU BLAS may do it, equal to rounding)
cc_gpucc -ffast-math $T/forms.c -lm -o $W/forms.fast > /dev/null; gpu $ON GPUCC_OFFLOAD_VERBOSE=2 $W/forms.fast > $W/forms.fast.out 2> $W/forms.fast.log
[ "$(ran $W/forms.fast.log)" = "$((NF + 1))" ] && grep -q "by rocBLAS" $W/forms.fast.log && forms_check $W/forms.fast.out $W/forms.ref 1e-12 1e-5 && ok "forms with -ffast-math: rocBLAS, equal to rounding" || bad "forms with -ffast-math"

# 2a. groupings, integers, denormals; NaNs and infinities (against gpucc's own loop: which NaN a loop
# gives depends on the compiler)
gcc -O1 -ffp-contract=off -w $T/exact.c -o $W/exact.gcc -lm && $W/exact.gcc > $W/exact.ref
cc_gpucc $T/exact.c -lm -o $W/exact.on; cc_gpucc -fno-gpu-offload $T/exact.c -lm -o $W/exact.off
gpu $ON $W/exact.on > $W/exact.out 2> $W/exact.log; cmp -s $W/exact.out $W/exact.ref && [ "$(ran $W/exact.log)" = 72 ] \
  && ok "exact: 24 groupings and types, three kinds of data, on the GPU and bit-identical to gcc" || bad "exact ($(ran $W/exact.log) on the GPU)"
$W/exact.off nan > $W/exact.nref; gpu $ON $W/exact.on nan > $W/exact.nout 2> $W/exact.log; cmp -s $W/exact.nout $W/exact.nref && grep -q "has a NaN" $W/exact.log && ok "exact: NaNs and infinities as in the program's own loop" || bad "exact, NaN"

# 2b. what the process can see: errno, signals, files, environment, threads, fork; also on one CPU
gcc -O1 -ffp-contract=off -w $T/process.c -o $W/process.gcc -lpthread && $W/process.gcc > $W/process.ref
cc_gpucc $T/process.c -lpthread -o $W/process.on
gpu $ON $W/process.on > $W/process.out 2> $W/process.log; cmp -s $W/process.out $W/process.ref && [ "$(ran $W/process.log)" -ge 60 ] && ok "process: nothing but the speed changes" || bad "process: $(diff $W/process.out $W/process.ref | head -2)"
gpu $ON taskset -c 3 $W/process.on 2> $W/process.log | cmp -s - $W/process.ref && [ "$(ran $W/process.log)" -ge 60 ] && ok "process: the same on one CPU" || bad "process on one CPU"

gcc -O1 -ffp-contract=off -w $T/nest.c -o $W/nest.gcc -lm && $W/nest.gcc > $W/nest.ref
cc_gpucc -fgpu-offload-report $T/nest.c -lm -o $W/nest.on > $W/nest.rep; cc_gpucc -fno-gpu-offload $T/nest.c -lm -o $W/nest.off
# 2b2. the GPU fails: the helper process dies, or never answers, at different moments. The program must not notice.
# (Simulated in the helper; what a real fault does to a process is an abort() too, docs/gpu-offload.md.)
fine=1
for xt in process:abort:2 process:abort:40 process:stop:5 nest:abort:1 nest:abort:3 nest:abort:5 nest:abort:9 nest:abort:60 nest:stop:1 nest:stop:7; do
    x=${xt%%:*}; t=${xt#*:}
    gpu env GPUCC_OFFLOAD_TEST=$t GPUCC_OFFLOAD_PATIENCE_MS=200 $ON $W/$x.on > $W/die.out 2> $W/die.log; rc=$?
    cmp -s $W/die.out $W/$x.ref && [ $rc = 0 ] && grep -q "helper has ended\|does not answer" $W/die.log || { fine=0; echo "      $x, $t: rc $rc, $(diff $W/die.out $W/$x.ref | head -1)"; }
done
[ $fine = 1 ] && ok "the GPU dies or hangs: 10 runs end with the right output" || bad "the GPU dies or hangs"
# the helper goes away with the program, and is no child of it (process.c would reap it)
gpu $ON $W/process.on > /dev/null 2>&1; sleep 0.4; n=0; for p in $(pgrep gpucc-offload); do grep -qs "$W" /proc/$p/environ && n=$((n + 1)); done; [ $n = 0 ] && ok "no helper is left behind" || bad "$n helper(s) left behind"

# 2c. when the GPU must not be used
refuse() { # <name> <text expected in the log> <command...>
  local n=$1 t=$2; shift 2
  gpu "$@" > $W/ref.out 2> $W/ref.log; cmp -s $W/ref.out $W/forms.ref && grep -q "$t" $W/ref.log && ! grep -q "ran on the GPU" $W/ref.log && ok "refused: $n" || bad "refused: $n"
}
refuse "too little free GPU memory" "not enough free memory" env GPUCC_OFFLOAD_RESERVE_MB=9999999 $ON $W/forms.off
refuse "over the size budget" "over memory budget" env GPUCC_OFFLOAD_MAX_MB=0.001 $ON $W/forms.off
refuse "limited address space" "address space is limited" $ON bash -c "ulimit -v 4000000; exec $W/forms.off"

# 3. objects compiled with -c and linked by gcc: with the library (shared or as an object), without it
cc_gpucc -c $T/forms.c -o $W/forms.o >/dev/null
gcc $W/forms.o -o $W/forms.dyn $LINK -lm 2>/dev/null && gpu $ON $W/forms.dyn > $W/forms.dyn.out 2> $W/forms.dyn.log && cmp -s $W/forms.dyn.out $W/forms.ref && [ "$(ran $W/forms.dyn.log)" = "$((NF + 1))" ] \
  && ok "gpucc -c, linked by gcc with the shared library" || bad "gpucc -c + gcc link (shared)"
gcc $W/forms.o $L/libgpucc_offload.o -o $W/forms.sta -lm -ldl -lpthread 2>/dev/null && gpu $ON $W/forms.sta > $W/forms.sta.out 2> $W/forms.sta.log && cmp -s $W/forms.sta.out $W/forms.ref && [ "$(ran $W/forms.sta.log)" = "$((NF + 1))" ] \
  && ok "gpucc -c, linked by gcc with the library's object" || bad "gpucc -c + gcc link (object)"
for f in "" "-pie" "-no-pie"; do
  gcc $f $W/forms.o -o $W/forms.nolib -lm 2>/dev/null && $ON $W/forms.nolib 2> $W/nolib.log | cmp -s - $W/forms.ref && [ ! -s $W/nolib.log ] && ok "gpucc -c, linked by gcc $f without the library: runs its own loops" || bad "gpucc -c + gcc link $f without the library"
done
# gpucc linking an object made earlier finds the nest in it
printf 'int unused_unit;\n' > $W/empty.c; cc_gpucc $W/empty.c $W/forms.o -lm -o $W/forms.relink; gpu $ON $W/forms.relink 2> $W/relink.log | cmp -s - $W/forms.ref && [ "$(ran $W/relink.log)" = "$((NF + 1))" ] && ok "gpucc links the library for a nest in an object file" || bad "gpucc link of an object file"

# 3a. on by default, and off where it must be
has() { nm "$1" 2>/dev/null | grep -q gpucc_rt; }
off=1
cc_gpucc tests/hip/memops.c -o $W/plain; has $W/plain && { off=0; echo "      a program without a candidate has the library"; }
for f in -fno-gpu-offload -O0 -ffreestanding -mcmodel=kernel -mno-sse; do cc_gpucc -c $f $T/forms.c -o $W/f.o > /dev/null; [ -s $W/f.o ] && has $W/f.o && { off=0; echo "      $f does not turn it off"; }; done
GPUCC_GPU_OFFLOAD=0 cc_gpucc -c $T/forms.c -o $W/f.o > /dev/null; has $W/f.o && { off=0; echo "      GPUCC_GPU_OFFLOAD=0 does not turn it off"; }
has $W/forms.o && [ $off = 1 ] && ok "on by default; off without a candidate, with -fno-gpu-offload, -O0, freestanding, kernel mode, GPUCC_GPU_OFFLOAD=0" || bad "default switches"

# 3b. together with -fidle-cores: both rewrites of one file survive, and so does the vectoriser's
cat > $W/both.c <<'E'
#include <stdio.h>
#include <stdlib.h>
typedef struct node { struct node *l, *r; int v; } node;
static double A[90][90], B[90][90], C[90][90];
int sum(node *t) { if (!t) return 0; int a = sum(t->l); int b = sum(t->r); return a + b + t->v; }
static node *mk(int d) { if (!d) return 0; node *t = malloc(sizeof *t); t->v = d; t->l = mk(d - 1); t->r = mk(d - 1); return t; }
int main(void) {
    for (int i = 0; i < 90; i++) for (int j = 0; j < 90; j++) { A[i][j] = i + 0.1 * j; B[i][j] = j - 0.3 * i; }
    for (int i = 0; i < 90; i++) for (int j = 0; j < 90; j++) for (int k = 0; k < 90; k++) C[i][j] += A[i][k] * B[k][j];
    printf("%d %.17g\n", sum(mk(12)), C[17][71]);
    return 0;
}
E
gcc -O1 -ffp-contract=off $W/both.c -o $W/both.gcc && cc_gpucc -fidle-cores -fgpu-offload-report $W/both.c -o $W/both.on > $W/both.rep
gpu $ON $W/both.on > $W/both.out 2> $W/both.log; [ "$(cat $W/both.out)" = "$($W/both.gcc)" ] && [ "$(ran $W/both.log)" = 1 ] && nm $W/both.on | grep -q __ic_p_sum \
  && ok "together with -fidle-cores: both rewrites in one file" || bad "together with -fidle-cores"

# 3b. small pointers (docs/ptr32.md) in the same program: the arrays hang on nodes whose pointers have 4 bytes
gcc -O1 -ffp-contract=off -w $T/small.c -o $W/small.gcc && $W/small.gcc > $W/small.ref
for o in "" -fptr32 -fno-ptr32 "-fptr32 -fgpu-offload"; do
  cc_gpucc $o $T/small.c -o $W/small.on -lm > $W/small.rep; p=$(nm $W/small.on | grep -c gpucc_ptr32); [ "$o" = -fno-ptr32 ] && w=0 || w=2
  gpu $ON $W/small.on 2> $W/small.log | cmp -s - $W/small.ref && [ $p = $w ] && [ "$(ran $W/small.log)" = 32 ] && grep -q "arrays overlap" $W/small.log && ok "arrays on nodes, ${o:-no option}: $(ran $W/small.log) loops on the GPU, bit-identical to gcc" || bad "arrays on nodes, ${o:-no option}: $p ptr32 symbols, $(ran $W/small.log) loops on the GPU"
done
for e in GPUCC_PTR32_LOW_MB=0 GPUCC_OFFLOAD_TEST=abort:3 "GPUCC_PTR32_LOW_MB=0 GPUCC_OFFLOAD_TEST=abort:40"; do gpu $ON $e $W/small.on 2> $W/small.log | cmp -s - $W/small.ref && { [ "$e" != GPUCC_PTR32_LOW_MB=0 ] || [ "$(ran $W/small.log)" = 32 ]; } && ok "arrays on nodes, $e" || bad "arrays on nodes, $e"; done

# 3b2. arrays and bounds that are members, written out in the loop; stores that hit the structure itself; pointers that must not be followed
gcc -O1 -ffp-contract=off -w $T/members.c -o $W/members.gcc && $W/members.gcc > $W/members.ref
for o in "" -fno-ptr32 -fno-strict-aliasing; do
  cc_gpucc $o -fgpu-offload-report $T/members.c -o $W/members.on -lm > $W/members.rep; gpu $ON $W/members.on 2> $W/members.log > $W/members.out
  want=$(grep -oE '^static [a-z]+ (g|c)_[a-z]+' $T/members.c | awk '{print $3}' | sort | tr '\n' ' '); got=$(sed -n 's/.*in `\([a-z_]*\)`, .*parallel over.*/\1/p' $W/members.rep | sort -u | tr '\n' ' ')
  cmp -s $W/members.out $W/members.ref && [ "$want" = "$got" ] && [ "$(ran $W/members.log)" = 9 ] && ok "members of structures${o:+, $o}: $(ran $W/members.log) loops on the GPU, bit-identical to gcc" || bad "members of structures${o:+, $o}: $(ran $W/members.log) on the GPU; taken: $got"
done
GPUCC_OFFLOAD=0 $W/members.on | cmp -s - $W/members.ref && ok "members of structures: own loops" || bad "members of structures: own loops"

# 3c. every store comes back: under conditions, next to inner loops that run for some, all or no elements
gcc -O1 -ffp-contract=off -w $T/stores.c -o $W/stores.gcc && $W/stores.gcc > $W/stores.ref
cc_gpucc $T/stores.c -o $W/stores.on > /dev/null; gpu $ON $W/stores.on 2> $W/stores.log > $W/stores.out
cmp -s $W/stores.out $W/stores.ref && [ "$(ran $W/stores.log)" = 10 ] && ok "conditional stores next to inner loops that may be empty: $(ran $W/stores.log) loops on the GPU, bit-identical to gcc" || bad "conditional stores: $(diff $W/stores.out $W/stores.ref | grep -c '^<') lines differ, $(ran $W/stores.log) loops on the GPU"

# 3d. the program's own loop keeps its floating-point values in registers behind the test
cat > $W/regs.c <<'E'
static double A[2000][2000];
__attribute__((noinline)) void sweep(int T, int n) { int t, i, j; for (t = 0; t < T; t++) for (i = 1; i <= n - 2; i++) for (j = 1; j <= n - 2; j++)
  A[i][j] = (A[i-1][j-1] + A[i-1][j] + A[i-1][j+1] + A[i][j-1] + A[i][j] + A[i][j+1] + A[i+1][j-1] + A[i+1][j] + A[i+1][j+1]) / 9.0; }
int main(void) { sweep(1, 2000); return 0; }
E
cc_gpucc $W/regs.c -o $W/regs > /dev/null; n=$(objdump -d --no-show-raw-insn $W/regs | awk '/<sweep>:/{p=1} /^$/{p=0} p' | grep -c 'movsd.*(%rbp)')
has $W/regs && [ "$n" = 0 ] && ok "the own loop behind the test: no floating-point value goes through the stack" || bad "the own loop behind the test: $n moves of floating-point values to or from the stack"

# 4. near misses: nothing recognised, same object as without the flag, same output as gcc
gcc -O1 -ffp-contract=off -w $T/nearmiss.c -o $W/nearmiss.gcc && $W/nearmiss.gcc > $W/nearmiss.ref
cc_gpucc -c -fgpu-offload-report $T/nearmiss.c -o $W/nearmiss.on.o > $W/nearmiss.rep
sums $W/nearmiss.on $G -fgpu-offload $T/nearmiss.c; sums $W/nearmiss.off $G -fno-gpu-offload $T/nearmiss.c
! grep -q "matrix multiply, loops" $W/nearmiss.rep && ok "near misses: none taken for a matrix multiply" || bad "near misses: $(grep -c 'matrix multiply, loops' $W/nearmiss.rep) taken for a multiply"
cc_gpucc $T/nearmiss.c -o $W/nearmiss.gpu > /dev/null; gpu $ON $W/nearmiss.gpu 2> $W/nearmiss.glog | cmp -s - $W/nearmiss.ref && ok "near misses: with the $(ran $W/nearmiss.glog) that the other pass puts on the GPU, bit-identical to gcc" || bad "near misses on the GPU"
gcc $W/nearmiss.on.o -o $W/nearmiss.exe 2>/dev/null && timeout 60 $W/nearmiss.exe | cmp -s - $W/nearmiss.ref && ok "near misses: bit-identical to gcc" || bad "near misses: output"

# 5. recognised shapes that the test must send to the CPU
gcc -O1 -ffp-contract=off -w $T/guarded.c -o $W/guarded.gcc && $W/guarded.gcc > $W/guarded.ref
cc_gpucc -fgpu-offload-report $T/guarded.c -o $W/guarded.off > $W/guarded.rep
GPUCC_OFFLOAD_MIN=262144 GPUCC_OFFLOAD_MIN_FIRST=1 GPUCC_OFFLOAD_VERBOSE=1 gpu $W/guarded.off > $W/guarded.out 2> $W/guarded.log
[ "$(grep -c 'matrix multiply' $W/guarded.rep)" = 13 ] && [ "$(ran $W/guarded.log)" = 2 ] && [ "$(grep -c 'arrays overlap' $W/guarded.log)" = 2 ] && cmp -s $W/guarded.out $W/guarded.ref \
  && ok "guarded: wrong types, overlap, bad stride, tiny all stay on the CPU (only the two integer nests do not), bit-identical to gcc" || bad "guarded"

# 5a. several files in one invocation: the text of the files after a rewritten one moves
mkdir -p $W/multi && cc_gpucc -fgpu-offload --outdir $W/multi $T/nearmiss.c $T/forms.c tests/hip/memops.c $T/guarded.c $T/nearmiss.c >/dev/null
gcc $W/multi/forms.o -o $W/multi/forms $LINK -lm 2>/dev/null && gcc $W/multi/guarded.o -o $W/multi/guarded $LINK 2>/dev/null \
  && gpu $ON $W/multi/forms > $W/multi/forms.out 2>/dev/null && cmp -s $W/multi/forms.out $W/forms.ref \
  && gpu $W/multi/guarded 2>/dev/null | cmp -s - $W/guarded.ref && md5sum < $W/multi/0004_nearmiss.o > $W/multi/n4 && md5sum < $W/multi/0000_nearmiss.o > $W/multi/n0 && common $W/multi/n4 $W/nearmiss.on && common $W/multi/n0 $W/nearmiss.on \
  && ok "five files in one invocation" || bad "five files in one invocation"

gcc -O1 -w tests/hip/loops.c -o $W/loops.gcc -lm && cc_gpucc -fgpu-offload-report tests/hip/loops.c -lm -o $W/loops.off > $W/loops.rep
# 5b. the GPU is started only once the work justifies it
GPUCC_OFFLOAD_VERBOSE=1 gpu $W/loops.off > /dev/null 2> $W/loops.def.log
GPUCC_OFFLOAD_MIN=262144 GPUCC_OFFLOAD_MIN_FIRST=5e7 GPUCC_OFFLOAD_VERBOSE=1 gpu $W/loops.off > /dev/null 2> $W/loops.min.log
[ "$(ran $W/loops.def.log)" = 0 ] && [ "$(mms $W/loops.def.log 'not started yet')" = 8 ] && [ "$(mms $W/loops.min.log 'ran on the GPU')" -ge 6 ] \
  && ok "deferred start: loops.c does not start the GPU by default; with a limit it does" || bad "deferred start"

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
    [ "$(grep -c 'matrix multiply' $W/$n.rep)" = $want ] && [ "$(grep -c 'ran on the GPU' $W/$n.err)" = $want ] && cmp -s $W/$n.dump $W/$n.ref \
      && ok "PolyBench $n (MEDIUM): $want nest(s) on the GPU, bit-identical to gcc" || bad "PolyBench $n"
    GPUCC_OFFLOAD=0 $W/$n.off 2>&1 | cmp -s - $W/$n.ref && ok "PolyBench $n on the CPU path: bit-identical to gcc" || bad "PolyBench $n CPU path"
  done
fi
GPUCC_OFFLOAD_MIN=262144 GPUCC_OFFLOAD_MIN_FIRST=1 GPUCC_OFFLOAD_VERBOSE=1 gpu $W/loops.off > $W/loops.out 2> $W/loops.log
[ "$(grep -c 'matrix multiply, loops' $W/loops.rep)" = 1 ] && [ "$(mms $W/loops.log 'ran on the GPU')" = 8 ] && [ "$(ran $W/loops.log)" = 9 ] && [ "$($W/loops.gcc | awk '{print $1, $2}')" = "$(awk '{print $1, $2}' $W/loops.out)" ] \
  && ok "tests/hip/loops.c: k_matmul (8 calls), and the stencil, whose time loop is in the caller, on the GPU, every checksum the same as gcc's" || bad "tests/hip/loops.c"
M=benchmarks/llvm-test-suite/SingleSource/Benchmarks/Misc/matmul_f64_4x4.c
if [ -f $M ]; then
  cc_gpucc -c -fgpu-offload-report -DSMALL_PROBLEM_SIZE $M -o $W/m44.on.o > $W/m44.rep
  sums $W/m44.on $G -DSMALL_PROBLEM_SIZE $M; sums $W/m44.off $G -fno-gpu-offload -DSMALL_PROBLEM_SIZE $M
  [ ! -s $W/m44.rep ] && common $W/m44.on $W/m44.off && ok "matmul_f64_4x4.c: untouched (no loop nest in it)" || bad "matmul_f64_4x4.c"
fi

# 7. switched off, nothing changes
if [ -n "$BASE_GPUCC" ]; then
  same=1
  for f in $T/forms.c $T/guarded.c tests/hip/loops.c tests/hip/memops.c; do
    sums $W/base.sums $BASE_GPUCC $f; sums $W/new.sums $G -fno-gpu-offload $f
    common $W/base.sums $W/new.sums || { same=0; echo "      differs: $f"; }
  done
  [ $same = 1 ] && ok "-fno-gpu-offload: objects identical to the baseline compiler's" || bad "-fno-gpu-offload: objects differ from the baseline"
fi

# 8. the rewrite as a filter, its output compiled by gcc
if [ -n "$HOSTCXX" ]; then
  $HOSTCXX -O1 -std=c++17 -w $T/ends.cpp -o $W/ends.p && $W/ends.p > $W/ends.h && $HOSTCXX -O1 -std=c++17 -w "-DCHECKS=\"$W/ends.h\"" $T/ends.cpp -o $W/ends && $W/ends > $W/ends.out && ok "bounds checks of the kernels, on the CPU: $(tail -1 $W/ends.out)" || bad "bounds checks of the kernels: $(head -3 $W/ends.out)"
  $HOSTCXX -O1 $T/rewrite_filter.cpp -o $W/rwf 2>/dev/null && gcc -E -P $T/forms.c | $W/rwf > $W/forms.rw.c 2>/dev/null \
    && gcc -O1 -ffp-contract=off -Wall -Werror $W/forms.rw.c -o $W/forms.rw $LINK -lm 2> $W/forms.rw.err && GPUCC_OFFLOAD_MIN=1 GPUCC_OFFLOAD_MIN_FIRST=1 GPUCC_OFFLOAD_VERBOSE=1 gpu $W/forms.rw > $W/forms.rw.out 2> $W/forms.rw.log \
    && [ "$(grep -c 'ran on the GPU' $W/forms.rw.log)" = "$((NF + 1))" ] && cmp -s $W/forms.rw.out $W/forms.ref \
    && gcc -E -P $T/guarded.c | $W/rwf 2>/dev/null > $W/guarded.rw.c && gcc -O1 -ffp-contract=off -w $W/guarded.rw.c -o $W/guarded.rw $LINK && GPUCC_OFFLOAD_MIN=262144 GPUCC_OFFLOAD_MIN_FIRST=1 GPUCC_OFFLOAD_VERBOSE=1 gpu $W/guarded.rw 2> $W/guarded.rw.log | cmp -s - $W/guarded.ref \
    && [ "$(ran $W/guarded.rw.log)" = 2 ] \
    && ok "rewrite filter + gcc: forms on the GPU, guarded on the CPU" || bad "rewrite filter + gcc"
fi
# 8a. time loops over generated kernels (src/gpu_nest_rewrite.hpp)
# every function called g_... or c_... has a loop that must be taken (g_calls... in their callers; main has one more), no n_... has
want=$({ grep -oE '^static [a-z]+ (g|c)_[a-z0-9]+' $T/nest.c | awk '{print $3}'; echo main; } | sort -u | tr '\n' ' '); NL=$(grep -c 'parallel over' $W/nest.rep)
got=$(sed -n 's/.*in `\([a-z0-9_]*\)`, \(time loop\|loop nest\).*parallel over.*/\1/p' $W/nest.rep | sort -u | tr '\n' ' ')
[ "$got" = "$want" ] && ok "time loops: $NL recognised, the look-alikes not" || bad "time loops recognised: $(comm -3 <(echo $want | tr ' ' '\n') <(echo $got | tr ' ' '\n') | tr '\n' ' ')"
gpu $ON $W/nest.on > $W/nest.out 2> $W/nest.log; cmp -s $W/nest.out $W/nest.ref && [ "$(ran $W/nest.log)" = 50 ] && grep -q "an access outside" $W/nest.log && [ "$(grep -c 'arrays overlap' $W/nest.log)" = 1 ] \
  && ok "time loops on the GPU: bit-identical to gcc; every kind of division operand; elements not stored lie on read-only pages" || bad "time loops on the GPU ($(ran $W/nest.log) ran): $(diff $W/nest.out $W/nest.ref | grep '<' | head -3)"
$W/nest.off nan > $W/nest.nref; gpu $ON $W/nest.on nan > $W/nest.nout 2> $W/nest.nlog; cmp -s $W/nest.nout $W/nest.nref && [ "$(grep -c 'has a NaN' $W/nest.nlog)" -ge 2 ] && ok "time loops with NaNs or numbers that do not fit: left to the program's own loop" || bad "time loops, NaN"
nfall() { local n=$1 t=$2; shift 2; gpu "$@" $W/nest.on > $W/nf.out 2> $W/nf.log; cmp -s $W/nf.out $W/nest.ref && ! grep -q "ran on the GPU" $W/nf.log && { [ -z "$t" ] || grep -q "$t" $W/nf.log; } && ok "time loops: $n" || bad "time loops: $n"; }
nfall "default thresholds, too small" "" env GPUCC_OFFLOAD_VERBOSE=1
nfall "GPUCC_OFFLOAD=0" "" $ON env GPUCC_OFFLOAD=0
nfall "no GPU device" "no GPU" $ON env HIP_VISIBLE_DEVICES=63
nfall "no GPU libraries" "no GPU" $ON env GPUCC_OFFLOAD_ROCM_LIB=/nonexistent
nfall "too little free GPU memory" "not enough free memory" $ON env GPUCC_OFFLOAD_RESERVE_MB=9999999
gpu $ON taskset -c 3 $W/nest.on 2> $W/nf.log | cmp -s - $W/nest.ref && [ "$(ran $W/nf.log)" = 50 ] && ok "time loops: the same on one CPU" || bad "time loops on one CPU"
cc_gpucc -c $T/nest.c -o $W/nest.o > /dev/null; gcc $W/nest.o -o $W/nest.nolib -lm 2>/dev/null && $W/nest.nolib | cmp -s - $W/nest.ref && ok "time loops: linked by gcc without the library" || bad "time loops without the library"
cc_gpucc $W/nest.o -o $W/nest.sep -lm > /dev/null; gpu $ON $W/nest.sep 2> $W/nf.log | cmp -s - $W/nest.ref && [ "$(ran $W/nf.log)" = 50 ] && ok "time loops: compiled with -c, linked by gpucc from objects alone" || bad "time loops: objects linked by gpucc"
# no ROCm compiler: the loops stay, the report says why, and nothing of the feature is in the object
GPUCC_OFFLOAD_CLANG=/nonexistent cc_gpucc -c -fgpu-offload-report $T/nest.c -o $W/nest.nocc.o > $W/nest.norep; grep -q "$NL time loop(s) stay on the CPU: no ROCm compiler" $W/nest.norep && ! has $W/nest.nocc.o && ok "time loops: without a ROCm compiler they stay on the CPU, and the report says so" || bad "no ROCm compiler"
GPUCC_OFFLOAD_ARCH=gfx1030 cc_gpucc $T/nest.c -lm -o $W/nest.arch; gpu $ON $W/nest.arch 2> $W/nf.log | cmp -s - $W/nest.ref && ! grep -q "ran on the GPU" $W/nf.log && ok "time loops: kernels for another GPU: own loops" || bad "kernels for another GPU"
# one pass over the data never pays: no library, no kernels
cat > $W/single.c <<'E'
static double A[4000][4000], B[4000][4000], x[4000], y[4000];
void scale(int n) { for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) B[i][j] = A[i][j] * 2.0 + 1.0; }
void sweep(int n) { for (int i = 1; i < n - 1; i++) for (int j = 1; j < n - 1; j++) B[i][j] = A[i-1][j] + A[i+1][j]; }
void matvec(int n) { for (int i = 0; i < n; i++) { y[i] = 0; for (int j = 0; j < n; j++) y[i] = y[i] + A[i][j] * x[j]; } }
void atax(int n) { for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) y[j] = y[j] + A[i][j] * x[i]; }
void saxpy(int n, double a) { for (int i = 0; i < n; i++) y[i] += a * x[i]; }
int main(void) { scale(4000); sweep(4000); matvec(4000); atax(4000); saxpy(4000, 2.0); return (int)y[5]; }
E
cc_gpucc -fgpu-offload-report $W/single.c -o $W/single > $W/single.rep; [ -x $W/single ] && ! has $W/single && ok "single passes over the data: not candidates, no library linked" || bad "single passes: $(cat $W/single.rep)"
$T/fuzz_nest.py $G ${SEEDS:-1 6} > $W/fuzz.log 2>&1 && ok "random time loops: $(tail -1 $W/fuzz.log)" || bad "random time loops: $(tail -3 $W/fuzz.log)"

# 9. loop nests with a GPU kernel from a sidecar file (-fgpu-kernels, docs/llm-gpu-kernels.md)
$T/kernels.sh $G > $W/kernels.log 2>&1 || fail=1
grep '^ok\|^FAIL\|^skip' $W/kernels.log
[ $fail = 0 ] && echo "OFFLOAD ALL PASSED" || echo "OFFLOAD SOME FAILED"
exit $fail
