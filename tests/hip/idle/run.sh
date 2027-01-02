#!/bin/bash
# -fidle-cores (docs/idle-cores.md). usage: tests/hip/idle/run.sh [gpucc] [work directory]
#   HOSTCXX=<C++17 compiler>  also runs the rewriter as a filter over random programs compiled by gcc (SEEDS="1 60"), where
#                             helpers are made to take every call they can get
#   TSAN_LIB=<directory>      and the forms under ThreadSanitizer (directory of libtsan; "-" = the default one)
cd "$(dirname "$0")/../../.."; G=${1:-build-hip/gpucc}; W=${2:-$(mktemp -d)}; T=tests/hip/idle; mkdir -p $W; fail=0; R="timeout"
ok() { echo "ok   idle: $1"; }; bad() { echo "FAIL idle: $1"; fail=1; }
export GPUCC_IDLE_LIBDIR=$W; HOSTCC=${HOSTCC:-gcc}; $HOSTCC -O2 -Wall -c runtime/gpucc_idle.c -o $W/gidle.o && ar rcs $W/libgpucc_idle.a $W/gidle.o || bad "the run-time library builds"
HARD="GPUCC_IDLE_ANYCORE=1 GPUCC_IDLE_MIN_US=0 GPUCC_IDLE_VERBOSE=1"                     # helpers without looking for idle cores, no size test
taken() { sed -n 's/^gpucc-idle: .* offered, \([0-9]*\) taken.*/\1/p' $1 | awk '{ n += $1 } END { print n + 0 }'; }

# every form that is taken: all reported, the results of a plain build, with and without helpers
$HOSTCC -O1 -w -ffp-contract=off $T/forms.c -lm -o $W/forms.gcc && $W/forms.gcc > $W/forms.want
$R 120 $G -fidle-cores-report $T/forms.c -lm -o $W/forms 2> $W/forms.rep; $R 120 $G $T/forms.c -lm -o $W/forms.plain 2>/dev/null
[ "$(grep -c 'at the same time' $W/forms.rep)" = 14 ] && ok "forms reported" || bad "forms reported ($(grep -c 'at the same time' $W/forms.rep) of 14)"
$W/forms.plain 2>/dev/null | cmp -s - $W/forms.want && ok "forms, without the flag" || bad "forms, without the flag"
$W/forms | cmp -s - $W/forms.want && ok "forms" || bad "forms"
GPUCC_IDLE=0 $W/forms | cmp -s - $W/forms.want && ok "forms, switched off" || bad "forms, switched off"
n=0; for i in 1 2 3 4 5 6 7 8 9 10; do env $HARD GPUCC_IDLE_HELPERS=$((i % 4 + 1)) $W/forms 2> $W/forms.err | cmp -s - $W/forms.want || bad "forms, helpers taking everything (run $i)"; n=$((n + $(taken $W/forms.err))); done
[ $n -gt 0 ] && ok "forms, helpers taking everything ($n calls)" || bad "forms: no helper took anything"

# look-alikes: the reason given, nothing taken, the object of a compile without the flag
$R 120 $G -fidle-cores-report -c $T/refuse.c -o $W/refuse.o 2> $W/refuse.rep
grep -q "at the same time" $W/refuse.rep && bad "look-alikes: something was taken" || ok "look-alikes: nothing taken"
miss=0; while read -r w; do grep -qF -- "$w" $W/refuse.rep || { echo "      no reason: $w"; miss=1; }; done < <(grep -o 'WANT .*\*/' $T/refuse.c | sed 's/^WANT //; s/ *\*\/$//')
[ $miss = 0 ] && ok "look-alikes: reasons" || bad "look-alikes: reasons"
same=0; for i in 1 2 3 4; do $R 60 $G -c $T/refuse.c -o $W/r0.$i.o 2>/dev/null; $R 60 $G -fidle-cores -c $T/refuse.c -o $W/r1.$i.o 2>/dev/null; done
for i in 1 2 3 4; do for j in 1 2 3 4; do cmp -s $W/r0.$i.o $W/r1.$j.o && same=1; done; done
[ $same = 1 ] && ok "look-alikes: same object as without the flag" || bad "look-alikes: same object as without the flag"

# loops over a list: which are taken, why the others are not, and the results; two of them are refused by the test compiled into the program
$HOSTCC -O1 -w -ffp-contract=off $T/loops.c -lm -o $W/loops.gcc && $W/loops.gcc > $W/loops.want; $R 120 $G -fidle-cores-report $T/loops.c -lm -o $W/loops 2> $W/loops.rep
[ "$(grep -c 'iterations at the same time' $W/loops.rep)" = "$(grep -c TAKEN, $T/loops.c | awk '{ print $1 + 3 }')" ] && ok "loops reported" || bad "loops reported"
miss=0; while read -r w; do grep -qF -- "$w" $W/loops.rep || { echo "      no reason: $w"; miss=1; }; done < <(grep -o 'WANT .*\*/' $T/loops.c | sed 's/^WANT //; s/ *\*\/$//'); [ $miss = 0 ] && ok "loops: reasons" || bad "loops: reasons"
$W/loops | cmp -s - $W/loops.want && ok "loops" || bad "loops"
n=0; for i in 1 2 3 4 5 6; do env $HARD $W/loops 2> $W/loops.err | cmp -s - $W/loops.want || bad "loops, helpers taking everything (run $i)"; n=$((n + $(taken $W/loops.err))); done; [ $n -gt 0 ] && ok "loops, helpers taking everything ($n calls)" || bad "loops: no helper took anything"
$R 60 $G -fidle-cores-report -fno-strict-aliasing $T/loops.c -lm -o $W/loops.ns 2>&1 | grep -q "iterations at" && bad "loops: -fno-strict-aliasing" || ok "loops: none with -fno-strict-aliasing"
# a proof that needs a function of another file: only when one command compiles and links both
sed 's/^static acc_t walk(const tree \*t, acc_t a) {.*/acc_t walk(const tree *t, acc_t a);/' $T/loops.c > $W/two_a.c; (sed -n '/^typedef/p' $T/loops.c; echo '#include <math.h>'; sed -n 's/^static \(acc_t walk(.*\)/\1/p' $T/loops.c) > $W/two_b.c
$R 60 $G -fidle-cores-report $W/two_a.c $W/two_b.c -lm -o $W/two 2>&1 | grep -q "iterations at the same time: \`pull" && $W/two | cmp -s - $W/loops.want && ok "loops: two files, linked" || bad "loops: two files, linked"
$R 60 $G -fidle-cores-report -c $W/two_a.c -o $W/two_a.o 2>&1 | grep -q "iterations at the same time: \`pull" && bad "loops: the other file is not known" || ok "loops: the other file is not known"

# situations at run time, against the build without the flag
$R 120 $G -fidle-cores $T/runtime.c -lpthread -o $W/rt 2>/dev/null; $R 120 $G $T/runtime.c -lpthread -o $W/rt0 2>/dev/null
for m in plain small ignored fork threads deep exit crash mainexit handler; do
  a=$(timeout 60 $W/rt0 $m 2>/dev/null; echo "status $?")
  b=$(env $HARD timeout 60 $W/rt $m 2>$W/rt.err; echo "status $?"); c=$(GPUCC_IDLE_VERBOSE=1 timeout 60 $W/rt $m 2>/dev/null; echo "status $?"); n=$(taken $W/rt.err)
  [ "$a" = "$b" ] && [ "$a" = "$c" ] && ok "run time: $m ($n taken)" || bad "run time: $m"
  case $m in handler) [ $n = 0 ] || bad "run time: a handler is installed, still $n taken";; plain|ignored|threads|deep|exit) [ $n -gt 0 ] || bad "run time: $m: nothing taken";; esac
done
a=$(timeout 60 $W/rt0 jump); b=$(env $HARD timeout 60 $W/rt jump 2>/dev/null); [ -n "$b" ] && [ "$a" = "$b" ] && ok "run time: jumping out of a signal handler" || bad "run time: jumping out of a signal handler ($a / $b)"
want=$($W/rt0 plain); plain_() { local what=$1 re=$2; shift 2; local o; o=$("$@" $W/rt plain 2>$W/rt.err); [ "$o" = "$want" ] && [ "$(taken $W/rt.err)" = 0 ] && grep -q "$re" $W/rt.err && ok "plain execution: $what" || bad "plain execution: $what"; }
V="env GPUCC_IDLE_VERBOSE=1"
plain_ "one CPU allowed" "regions" taskset -c 2 $V
plain_ "GPUCC_IDLE=0" "switched off" $V GPUCC_IDLE=0
plain_ "GPUCC_IDLE_HELPERS=0" "switched off" $V GPUCC_IDLE_HELPERS=0
[ "$(ulimit -Hs)" != unlimited ] && ok "plain execution: no stack limit (not tried: this shell has a hard one)" || plain_ "no stack limit" "no stack limit" bash -c 'ulimit -s unlimited 2>/dev/null; exec env GPUCC_IDLE_VERBOSE=1 "$@"' x
o=$(ulimit -v 20000; GPUCC_IDLE_VERBOSE=1 $W/rt plain 2>$W/rt.err); [ "$o" = "$want" ] && grep -q "could not be started" $W/rt.err && ok "a thread cannot be started" || bad "a thread cannot be started"
# not together with -fprofile, not in kernel mode
$R 60 $G -fidle-cores -fprofile -c $T/forms.c -o $W/p.o 2>&1 | grep -q "off for this compile: -fprofile" && ! nm $W/p.o | grep -q gpucc_ic && ok "off with -fprofile" || bad "off with -fprofile"
$R 60 $G -fidle-cores -mcmodel=kernel -mno-sse -c $T/runtime.c -o $W/k.o 2>&1 | grep -q "off for this compile" && ok "off in kernel mode" || bad "off in kernel mode"

# random programs through gpucc, one process for all
for s in $(seq 101 124); do python3 $T/fuzz_idle.py $s > $W/fz$s.c; done; rm -rf $W/fo $W/fq; mkdir -p $W/fo $W/fq; n=0; k=0   # (the reference is gpucc without the flag: conversions out of range occur)
$R 200 $G -fidle-cores --outdir $W/fo $W/fz1??.c >/dev/null 2>&1; $R 200 $G --outdir $W/fq $W/fz1??.c >/dev/null 2>&1
for s in $(seq 101 124); do
  $HOSTCC $W/fq/fz$s.o -o $W/fg 2>/dev/null || { echo "      seed $s does not build"; continue; }
  $HOSTCC $W/fo/fz$s.o $W/gidle.o -lpthread -o $W/fi 2>/dev/null && env $HARD timeout 60 $W/fi 2>$W/fz.err | cmp -s - <($W/fg) && n=$((n + 1)) || echo "      seed $s differs"; k=$((k + $(taken $W/fz.err))); rm -f $W/fi
done; [ $n = 24 ] && ok "random programs ($k calls taken)" || bad "random programs"

if [ -n "$HOSTCXX" ]; then
  $HOSTCXX -std=c++17 -O1 -Wall -Wextra -static-libstdc++ $T/rewrite_filter.cpp -o $W/icf && ok "the rewriter alone builds" || bad "the rewriter alone builds"
  export W T HARD HOSTCC
  one() { f=$W/x$1; python3 $T/fuzz_idle.py $1 > $f.c; $HOSTCC -O1 -w -fwrapv $f.c -o $f.p 2>/dev/null || { rm -f $f.*; return; }   # the generator produced something that is not C
    gcc -E $f.c | $W/icf > $f.i.c 2>/dev/null; $HOSTCC -O1 -w -fwrapv $f.i.c $W/gidle.o -lpthread -o $f.i 2>/dev/null || { echo "      seed $1 does not compile"; return; }
    $f.p > $f.o; for i in 1 2 3; do env $HARD timeout 60 $f.i 2>/dev/null | cmp -s - $f.o || { echo "      seed $1 differs"; return; }; done; rm -f $f.*; }; export -f one
  o=$(seq ${SEEDS:-1 60} | xargs -P 6 -I{} bash -c "one {}"); [ -z "$o" ] && ok "random programs through the filter (${SEEDS:-1 60})" || { echo "$o" | head; bad "random programs through the filter"; }
  if [ -n "$TSAN_LIB" ]; then
    L=; [ "$TSAN_LIB" != - ] && L="-L$TSAN_LIB -Wl,-rpath,$TSAN_LIB"
    gcc -E $T/forms.c | $W/icf > $W/forms.i.c 2>/dev/null; $HOSTCC -O1 -g -w -fsanitize=thread $W/forms.i.c runtime/gpucc_idle.c $L -lm -lpthread -o $W/forms.ts
    n=0; for i in 1 2 3; do env $HARD $W/forms.ts 2>$W/ts.err | cmp -s - $W/forms.want || n=100; n=$((n + $(grep -c "WARNING: ThreadSanitizer" $W/ts.err))); [ "$(taken $W/ts.err)" -gt 0 ] || n=200; done
    [ $n = 0 ] && ok "ThreadSanitizer: no report" || bad "ThreadSanitizer ($n)"
  fi
fi
[ $fail = 0 ] && echo "idle: ALL PASSED"; exit $fail
