#!/bin/bash
# ppslice.sh <gpucc command> <work directory>
# A macro name in a long stretch of text without directives, at every position relative to the 256-byte slices in
# which the preprocessor looks for macro names (k_vfs_giant_tile_scan). A name that crossed the edge of a slice was not
# recognised; when it was the only macro of the stretch it stayed unexpanded, and `tab[1 << BITS]` got one element.
# The slices are cut from the text of all files of a run together: 34 files,
# in each of which the name lies 8 bytes further on in its slice.
G=$1; W=$2/ppslice; mkdir -p $W/out; R=$(dirname "$0")/grun.sh
python3 - $W <<'PY'
import sys
W = sys.argv[1]
nums = "\n".join(" " + ", ".join(str((i * 7 + k) % 251) for k in range(16)) + "," for i in range(130))   # over 4096 bytes
size = 0
for n in range(34):
    # every file is as long as the next multiple of 256, plus 8: the same place moves by 8 bytes from file to file
    head = "#define TABLE_INDEX_BITS 13\n"
    text = head + "const unsigned char tab%02d[1 << TABLE_INDEX_BITS] = {\n%s\n};\n" % (n, nums)
    pad = (8 - len(text)) % 256
    open("%s/m%02d.c" % (W, n), "w").write(text[:-1] + " " * pad + "\n")
PY
bad=0
rm -f $W/out/*; $R 60 $G --outdir $W/out $W/m??.c > $W/log 2>&1
for f in $W/m??.c; do
  n=$(basename $f .c); s=$(nm -S $W/out/$n.o 2>/dev/null | awk '$4 ~ /^tab/ {print $2}')
  [ $((16#${s:-0})) = 8192 ] || { bad=$((bad + 1)); echo "$n: size $((16#${s:-0})), not 8192"; }
done
echo "$bad of 34 tables have the wrong size"; [ $bad = 0 ]
