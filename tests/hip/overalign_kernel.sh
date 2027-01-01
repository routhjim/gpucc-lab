#!/bin/bash
# overalign_kernel.sh "<gpucc command>" <work dir>: the same results as gcc with a kernel's flags, no object less aligned than asked
set -e
D=$(dirname "$0"); G=$1; W=$2; F="-O2 -w -mno-sse -mno-mmx -mno-80387 -mno-red-zone -mcmodel=kernel -fno-pic -fno-strict-aliasing -fno-omit-frame-pointer -mpreferred-stack-boundary=3"
gcc -O2 -w -c "$D/overalign_kernel_main.c" -o "$W/oak_m.o"; gcc $F -c "$D/overalign_kernel.c" -o "$W/oak_g.o"; $G $F -c "$D/overalign_kernel.c" -o "$W/oak_p.o"
for c in g p; do gcc -no-pie "$W/oak_m.o" "$W/oak_$c.o" -o "$W/oak_$c"; "$W/oak_$c" > "$W/oak_$c.out" || { echo "$c: ended with an error"; exit 1; }; done
diff "$W/oak_g.out" "$W/oak_p.out"
