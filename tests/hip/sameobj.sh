#!/bin/bash
# The same source gives the same object file, byte for byte, and no byte nobody wrote reaches it (docs/same-object.md).
#   tests/hip/sameobj.sh [gpucc] [more files, e.g. sqlite3.c]
# Every file five times, default and -O0; compiles 2 to 5 start from buffers filled with different bytes (GPUCC_FILL).
T=$(cd "$(dirname "$0")" && pwd); G=${1:-$T/../../build-hip/gpucc}; shift
R="$T/grun.sh"; W=${TMPDIR:-/tmp}/gpucc-sameobj-$$; mkdir -p $W; trap 'rm -rf $W' EXIT; fail=0
Q=$T/../../benchmarks/sqlite-amalgamation-3470200/sqlite3.c
F="$T/sameobj.c $T/clone.c $T/pairs.c $T/rows.c $T/rodatazero.c $T/minmax.c $T/sameobjasm.c $T/sameobjsec.c $T/ctor.c $T/globmem.c $T/gotoclean.c"; [ -e $Q ] && F="$F $Q" || echo "skip  sqlite3.c is not there"
for f in $F "$@"; do for o in "" -O0; do
  rm -f $W/*.o; n=0
  for v in "" 0xA5 0x5A 0xFF 0x01; do n=$((n+1)); env ${v:+GPUCC_FILL=$v} $R 60 $G -w $o -c $f -o $W/$n.o > $W/err 2>&1 || { echo "FAIL  $(basename $f) $o: no object"; tail -2 $W/err; fail=1; break; }; done
  k=$(md5sum $W/*.o 2>/dev/null | cut -c1-32 | sort -u | wc -l)
  [ $n = 5 ] && [ $k = 1 ] && echo "ok    $(basename $f) $o" || { echo "FAIL  $(basename $f) $o: $k different objects"; fail=1; }
done; done
# several files in one run, in both orders: the objects are those of the single runs
S="$T/sameobj.c $T/clone.c $T/sameobjasm.c $T/pairs.c $T/rows.c"; for k in 1 2 3; do mkdir -p $W/m$k; [ $k = 3 ] && S=$(echo $S | tr ' ' '\n' | tac); $R 60 $G -w --outdir $W/m$k $S > /dev/null 2>&1; done
for f in sameobj clone sameobjasm pairs rows; do k=$(md5sum $W/m?/$f.o | cut -c1-32 | sort -u | wc -l); [ $k = 1 ] && [ -e $W/m3/$f.o ] && echo "ok    $f in a run of five files" || { echo "FAIL  $f in a run of five files: $k different objects"; fail=1; }; done
[ $fail = 0 ] && echo "SAMEOBJ ALL PASSED" || echo "SAMEOBJ SOME FAILED"; exit $fail
