#!/bin/bash
# Same input, same code: a few large files compiled N times each (default 5) must give one .text.
# (Data sections are left out: the order of string literals in .rodata is not fixed yet.)
# Usage: tests/hip/determinism.sh [path-to-gpucc] [runs]      (benchmarks/ must exist)
cd "$(dirname "$0")/../.."
G=${1:-$PWD/build-hip/gpucc}; N=${2:-5}; B=$PWD/benchmarks
W=${TMPDIR:-/tmp}/gpucc-determinism-$$; mkdir -p $W; trap 'rm -rf $W' EXIT
fail=0; any=0
one() { # name, flags..., source
  local n=$1 i; shift
  [ -f "${!#}" ] || { echo "skip  $n (not in benchmarks/)"; return; }
  any=1
  for i in $(seq $N); do
    rm -f $W/o.o $W/o.text
    $PWD/tests/hip/grun.sh 120 $G -c "$@" -o $W/o.o >$W/$n.$i.log 2>&1; rc=$?
    [ $rc = 0 ] && objcopy -O binary --only-section=.text $W/o.o $W/o.text 2>/dev/null
    # (a compile that gave nothing says why: its exit status - 124 is the time limit, which does not
    #  include waiting for the GPU - and the last line it printed)
    if [ -s $W/o.text ]; then md5sum < $W/o.text; else echo "no-object-run-$i (exit status $rc: $(tail -1 $W/$n.$i.log | cut -c1-120))"; fi
  done | sort | uniq -c > $W/$n.sums
  if [ "$(wc -l < $W/$n.sums)" = 1 ] && ! grep -q no-object $W/$n.sums; then echo "ok    $n: one .text in $N compiles"
  else echo "FAIL  $n: $(wc -l < $W/$n.sums) results in $N compiles"; sed 's/^/        /' $W/$n.sums; fail=1; fi
}
Q=$B/sqlite-amalgamation-3470200; ZS=$B/zstd-1.5.6/lib; L=$B/lua-5.4.7/src
one sqlite3 -I$Q -D_GNU_SOURCE -DSQLITE_THREADSAFE=1 -DSQLITE_OMIT_LOAD_EXTENSION $Q/sqlite3.c
one zstd_compress -I$ZS -I$ZS/common -DZSTD_DISABLE_ASM -DXXH_NAMESPACE=ZSTD_ -D__GNUC__=4 -D__GNUC_MINOR__=8 \
    "-D__float128=long double" "-D_Float128=long double" $ZS/compress/zstd_compress.c
one lvm -I$L -DLUA_USE_POSIX $L/lvm.c
[ $any = 1 ] || { echo "FAIL  no input found under benchmarks/"; fail=1; }
exit $fail
