#!/bin/bash
# #if with conditions that grow when their macros are replaced: right, or an error, never cut off: bigif.sh <gpucc> <work directory>
G=$1; W=$2; bad=0
gen() { python3 - $1 $2 <<'PY'
import sys
n, last = int(sys.argv[1]), sys.argv[2]                 # n terms of 24 characters, the last one decides
print("#define T(x) ((x) * 1 - (x) * 1 + 0)")
print("#define E8(x) T(x) + T(x) + T(x) + T(x) + T(x) + T(x) + T(x) + T(x)")
print("#if " + " + ".join("E8(%d)" % i for i in range(n // 8)) + " + " + last)
print("int yes;\n#else\nint no;\n#endif")
PY
}
for n in 8 80 200 400; do for v in 1 0; do
  gen $n $v > $W/bif.c; want=$([ $v = 1 ] && echo yes || echo no); rm -f $W/bif.o
  $G -c $W/bif.c -o $W/bif.o 2>$W/bif.err; nm $W/bif.o 2>/dev/null | grep -q " $want$" || { echo "$n terms, $v: $(head -1 $W/bif.err; nm $W/bif.o 2>/dev/null)"; bad=1; }
done; done
for n in 4000 20000; do for v in 1 0; do       # right or refused
  gen $n $v > $W/bif.c; want=$([ $v = 1 ] && echo yes || echo no); rm -f $W/bif.o
  if $G -c $W/bif.c -o $W/bif.o 2>$W/bif.err; then nm $W/bif.o | grep -q " $want$" || { echo "$n terms, $v: the wrong branch"; bad=1; }
  else grep -q "bif.c:3: .*limit of gpucc" $W/bif.err || { echo "$n terms, $v: $(head -2 $W/bif.err)"; bad=1; }; fi
done; done
exit $bad
