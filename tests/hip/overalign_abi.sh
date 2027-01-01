#!/bin/bash
# overalign_abi.sh "<gpucc command>" <work dir>: the four ways to combine objects of gcc and gpucc print the same
set -e
D=$(dirname "$0"); G=$1; W=$2
for s in 0 1; do gcc -O2 -w -DSIDE=$s -c "$D/overalign_abi.c" -o "$W/oab_g$s.o"; $G -w -DSIDE=$s -c "$D/overalign_abi.c" -o "$W/oab_p$s.o"; done
gcc "$W/oab_g0.o" "$W/oab_g1.o" -o "$W/oab"; "$W/oab" > "$W/oab.want"
for c in "g0 p1" "p0 g1" "p0 p1"; do set -- $c; gcc "$W/oab_$1.o" "$W/oab_$2.o" -o "$W/oab"; "$W/oab" > "$W/oab.got" || { echo "$c: ended with an error"; exit 1; }; cmp "$W/oab.want" "$W/oab.got" || { echo "$c differs"; diff "$W/oab.want" "$W/oab.got"; exit 1; }; done
