#!/bin/bash
# One batch, one code: Lua's files in one gpucc process (several waves, a precompiled
# header) must give the same functions whatever the GPU memory held before (GPUCC_TEST_FILL fills every
# allocation with a byte). A read of memory that nothing wrote shows up here as a difference, a crash or a hang.
# (Not checked: other files in the same wave can change the code, names of volatile objects are shared; docs/facts.md.)
# Usage: tests/hip/batch/run.sh [path-to-gpucc]      (benchmarks/ must exist)
cd "$(dirname "$0")/../../.."
G=${1:-$PWD/build-hip/gpucc}; L=benchmarks/lua-5.4.7/src
[ -f $L/lvm.c ] || { echo "skip  batch (Lua is not in benchmarks/)"; exit 0; }
W=${TMPDIR:-/tmp}/gpucc-batch-$$; mkdir -p $W; trap 'rm -rf $W' EXIT
files="$(ls $L/*.c | grep -v /luac.c)"
n=$(echo $files | wc -w); fail=0
one() { # directory name, environment
  local d=$W/$1; shift; mkdir -p $d
  env "$@" tests/hip/grun.sh 30 $G --batch-size 12 --outdir $d -I$L -DLUA_USE_POSIX $files > $d.log 2>&1
  local rc=$?
  [ $rc = 0 ] && [ "$(find $d -name '*.o' -size +0 | wc -l)" = $n ] || { echo "FAIL  $(basename $d): exit status $rc: $(grep -v '^$' $d.log | tail -1 | cut -c1-200)"; fail=1; rm -rf $d; }
}
one plain GPUCC_TEST_FILL=
one fill-ff GPUCC_TEST_FILL=0xFF
one fill-a5 GPUCC_TEST_FILL=0xA5
[ -d $W/plain ] && m=$(python3 tests/hip/batch/samecode.py $W/plain $(ls -d $W/fill-ff $W/fill-a5 2>/dev/null)) || fail=1
[ $fail = 0 ] && echo "ok    $m" || { [ -n "$m" ] && echo "FAIL  $m"; }
exit $fail
