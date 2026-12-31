#!/bin/bash
# Without -fgpu-offload / -fgpu-kernels the compiler's output must not change: the .text of every
# object of the five benchmark programs, compiled by two gpucc binaries, compared by checksum.
# Usage: text_identity.sh <gpucc A> <gpucc B> [scratch directory]      (benchmarks/ must exist)
# gpucc's .text is reproducible (tests/hip/determinism.sh); the data sections are not compared.
cd "$(dirname "$0")/../../.."
A=$1; Bc=$2; W=${3:-${TMPDIR:-/tmp}/gpucc-textid-$$}; B=$PWD/benchmarks
mkdir -p $W; fail=0
prog() { # name, flags..., -- files
  local n=$1; shift; local fl=(); while [ "$1" != "--" ]; do fl+=("$1"); shift; done; shift
  for c in a b; do
    rm -rf $W/$n.$c; mkdir -p $W/$n.$c
    g=$A; [ $c = b ] && g=$Bc
    timeout 280 $g --outdir $W/$n.$c "${fl[@]}" "$@" > $W/$n.$c.log 2>&1
    for o in $W/$n.$c/*.o; do objcopy -O binary --only-section=.text $o $o.text 2>/dev/null; echo "$(basename $o) $(md5sum < $o.text | cut -c1-32)"; done | sort > $W/$n.$c.sums
  done
  local na=$(wc -l < $W/$n.a.sums) d=$(diff $W/$n.a.sums $W/$n.b.sums | grep -c '^<')
  if [ $na -gt 0 ] && [ $d = 0 ] && [ $na = $(wc -l < $W/$n.b.sums) ]; then echo "ok    $n: $na objects, .text identical"
  else echo "FAIL  $n: $d of $na objects differ"; diff $W/$n.a.sums $W/$n.b.sums | head -5; fail=1; fi
}
Q=$B/sqlite-amalgamation-3470200; ZS=$B/zstd-1.5.6/lib; L=$B/lua-5.4.7/src; M=$B/mbedtls-2.28.9
prog zlib -I$B/zlib-1.3.1 -DHAVE_UNISTD_H -D_LARGEFILE64_SOURCE=1 -- $(ls $B/zlib-1.3.1/*.c | grep -v "example.c\|minigzip.c")
prog lua -I$L -DLUA_USE_POSIX -- $(ls $L/*.c | grep -v "luac.c")
prog zstd -I$ZS -I$ZS/common -DZSTD_DISABLE_ASM -DXXH_NAMESPACE=ZSTD_ -D__GNUC__=4 -D__GNUC_MINOR__=8 "-D__float128=long double" "-D_Float128=long double" -- $ZS/common/*.c $ZS/compress/*.c $ZS/decompress/*.c
prog mbedtls -I$M/include -I$M/library -D_POSIX_C_SOURCE=200112L -- $M/library/*.c
prog sqlite -I$Q -D_GNU_SOURCE -DSQLITE_THREADSAFE=1 -DSQLITE_OMIT_LOAD_EXTENSION -- $Q/sqlite3.c
exit $fail
