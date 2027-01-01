#!/bin/bash
# mkv.sh <out> <dir-of-objects> <object> <function> [edits]: links the program of <dir> with <function> of <dir>/<object>.o changed by reasm.py
H=$(dirname "$(realpath "$0")"); out=$1; d=$2; ob=$3; f=$4; shift 4; S=$(mktemp -d); trap 'rm -rf $S' EXIT
python3 $H/reasm.py $d/$ob.o $f $S/f.s "$@" || exit 1
# names that start with .L would be dropped by the assembler and the linker: they get another name on both sides
readelf -sW $d/$ob.o | awk '($4=="FUNC"||$4=="OBJECT"||$4=="NOTYPE") && $5=="LOCAL" && $8!="" {print $8}' | sort -u > $S/l
grep '^\.L' $S/l | awk '{print $1, "gL" substr($1,3)}' > $S/ren; sed 's/^\.L/gL/' $S/l > $S/g
objcopy --redefine-syms=$S/ren $d/$ob.o $S/in.o; sed -i 's/\(R_X86[A-Z0-9_]*, \)\.L/\1gL/' $S/f.s; gcc -c $S/f.s -o $S/f.o || exit 1
objcopy --globalize-symbols=$S/g --add-symbol ro_base=.rodata:0,global --add-symbol da_base=.data:0,global --add-symbol bs_base=.bss:0,global --weaken-symbol=$f $S/in.o $S/rest.o
gcc $S/f.o $S/rest.o $(ls $d/*.o | grep -v "/$ob.o") -lm -o $out
