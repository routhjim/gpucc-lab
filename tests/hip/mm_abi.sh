#!/bin/sh
# Vector parameters, results, members and globals between gpucc and gcc, both ways. mm_abi.sh <gpucc> <work directory> [options]
d=$(dirname "$0"); cc=$1; w=$2; shift 2; mkdir -p "$w"
A="-DSIDE=a -DOTHER=b -DMAIN"; B="-DSIDE=b -DOTHER=a"; r=0
gcc -O1 -w $A -c "$d/mm_abi.c" -o "$w/ga.o" && gcc -O1 -w $B -c "$d/mm_abi.c" -o "$w/gb.o" || exit 2
"$cc" "$@" $A -c "$d/mm_abi.c" -o "$w/ca.o" && "$cc" "$@" $B -c "$d/mm_abi.c" -o "$w/cb.o" || exit 1
for p in "ga gb" "ga cb" "ca gb" "ca cb"; do
    set -- $p; gcc -no-pie "$w/$1.o" "$w/$2.o" -o "$w/abi" && "$w/abi" > "$w/$1$2.txt" || { echo "$p fails"; r=1; }
    cmp "$w/gagb.txt" "$w/$1$2.txt" || { diff "$w/gagb.txt" "$w/$1$2.txt" | head -4; r=1; }
done
[ $r = 0 ] && echo "mm_abi: same ($(wc -l < "$w/gagb.txt") lines)"; exit $r
