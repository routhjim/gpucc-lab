#!/bin/sh
# Vector parameters, results, members and globals between gpucc and gcc, both ways. mm_abi.sh <gpucc> <work directory> [options]
# (mm_abi32.c, the vectors of 32 bytes: not with --target=generic, where gcc passes them in memory.)
d=$(dirname "$0"); cc=$1; w=$2; shift 2; mkdir -p "$w"
A="-DSIDE=a -DOTHER=b -DMAIN"; B="-DSIDE=b -DOTHER=a"; r=0
files="mm_abi mm_abi32"; case " $* " in *generic*) files=mm_abi;; esac
for f in $files; do
    m=; [ $f = mm_abi32 ] && m="-mavx2 -mfma"
    gcc -O1 -w $m $A -c "$d/$f.c" -o "$w/ga.o" && gcc -O1 -w $m $B -c "$d/$f.c" -o "$w/gb.o" || exit 2
    "$cc" "$@" $A -c "$d/$f.c" -o "$w/ca.o" && "$cc" "$@" $B -c "$d/$f.c" -o "$w/cb.o" || exit 1
    for p in "ga gb" "ga cb" "ca gb" "ca cb"; do
        set -- $p "$@"; x=$1; y=$2; shift 2
        gcc -no-pie "$w/$x.o" "$w/$y.o" -o "$w/abi" && "$w/abi" > "$w/$x$y.txt" || { echo "$f: $p fails"; r=1; }
        cmp "$w/gagb.txt" "$w/$x$y.txt" || { diff "$w/gagb.txt" "$w/$x$y.txt" | head -4; r=1; }
    done
    [ $r = 0 ] && echo "$f: same ($(wc -l < "$w/gagb.txt") lines)"
done
exit $r
