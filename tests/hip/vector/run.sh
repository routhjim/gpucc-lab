#!/bin/bash
# Loop vectoriser tests (docs/vectorize.md). Usage: tests/hip/vector/run.sh [path-to-gpucc]
# Every program is built three ways - gcc (the reference), gpucc, gpucc -fvectorize - and must print
# the same thing; the vectoriser's report says which loops got a vector version.
#   HOSTCXX=<C++17 compiler>   also checks every encoding of the instruction table against objdump
cd "$(dirname "$0")/../../.."
G=${1:-$PWD/build-hip/gpucc}; T=tests/hip/vector
W=${TMPDIR:-/tmp}/gpucc-vector-$$; mkdir -p $W; trap 'rm -rf $W' EXIT
fail=0
ok()  { echo "ok    $1"; }
bad() { echo "FAIL  $1"; fail=1; }
R=$PWD/tests/hip/grun.sh
python3 $T/fuzz_block.py $G 1 6 > $W/fblk.log 2>&1 && ok "straight-line code: $(tail -1 $W/fblk.log)" || { bad "fuzz_block"; tail -5 $W/fblk.log; }
python3 $T/fuzz_words.py $G 1 6 > $W/fwd.log 2>&1 && ok "lanes of 16 bits: $(tail -1 $W/fwd.log)" || { bad "fuzz_words"; tail -5 $W/fwd.log; }
cc() { $R 120 $G "$@" 2>$W/cc.err; }   # gpucc; its stderr (the report) is kept in cc.err

# 1. the instruction table: every row, several operand combinations, against objdump
if [ -n "$HOSTCXX" ]; then
  $HOSTCXX -O1 -std=c++17 $T/enc_check.cpp -o $W/enc_check 2>/dev/null && python3 $T/enc_check.py $W/enc_check $W > $W/enc.log 2>&1 \
    && ok "encodings: $(tail -1 $W/enc.log)" || bad "encodings"
fi

# 2. the builtin used directly (self-checking)
$R 60 $G --print-vec-insns > $W/vi.h && cc -include $W/vi.h $T/builtin.c -o $W/builtin && [ "$(timeout 20 $W/builtin | tail -1)" = "builtin OK" ] && ok builtin || bad builtin

# 3. every recognised form x element type x trip count x alignment x overlap
gcc -O1 -ffp-contract=off -w $T/forms.c -o $W/forms.gcc -lm && $W/forms.gcc > $W/forms.ref
GPUCC_VECTORIZE=0 cc $T/forms.c -lm -o $W/forms.off && timeout 60 $W/forms.off | cmp -s - $W/forms.ref && ok "forms, vectoriser off" || bad "forms, vectoriser off"
cc -fvectorize-report $T/forms.c -lm -o $W/forms.vec; cp $W/cc.err $W/forms.rep
NV=$(grep -c "elements per vector" $W/forms.rep); NS=$(grep -c ": scalar loop (" $W/forms.rep)   # (scalar loops with an element kept in a register)
[ -x $W/forms.vec ] && timeout 60 $W/forms.vec | cmp -s - $W/forms.ref && [ "$NV" -ge 176 ] && [ "$(grep -c "exchanged with the loop" $W/forms.rep)" = 7 ] && ! grep -q ": ix_syrk_f: .*exchanged" $W/forms.rep && [ "$NS" -ge 2 ] && ok "forms, vectoriser on: $NV vector loops + $NS scalar with promoted elements, $(wc -l < $W/forms.ref) results equal to gcc" || bad "forms, vectoriser on ($NV + $NS loops)"
for u in 1 2 4; do
  GPUCC_VECTOR_UNROLL=$u cc -fvectorize $T/forms.c -lm -o $W/forms.v$u && timeout 60 $W/forms.v$u | cmp -s - $W/forms.ref && ok "forms, $u vector(s) per pass" || bad "forms, $u vector(s) per pass"
done
# (acc_f32* and acc_f64* are sums over floating point kept in an array element: split across lanes with the switch; fpred.c checks those)
GPUCC_VECTORIZE=1 GPUCC_VECTOR_FP_REASSOC=1 cc $T/forms.c -lm -o $W/forms.vr && timeout 60 $W/forms.vr | grep -v "^acc_f" | cmp -s - <(grep -v "^acc_f" $W/forms.ref) && ok "forms, with -fvectorize-fp-reassoc (apart from the two floating-point sums of the file)" || bad "forms, reassoc"

# 3a. the same file through the two host assembler back ends (a translation unit with inline asm is
#     not encoded on the GPU): top-level asm goes through the text emitter and `as`, an asm statement
#     with operands through the in-process encoder
(echo '__asm__(".globl gpucc_asm_marker\n.set gpucc_asm_marker, 1");'; cat $T/forms.c) > $W/forms_as.c
(cat $T/forms.c; echo 'int asm_fn(int x) { __asm__ volatile("movl %0, %%eax" : : "r"(x) : "eax"); return x + 1; }') > $W/forms_enc.c
for t in forms_as forms_enc; do
  cc -fvectorize $W/$t.c -lm -o $W/$t && timeout 60 $W/$t | cmp -s - $W/forms.ref && objdump -d $W/$t | grep -q "vfmadd\|vmulps" \
    && ok "forms through the host back end ($t)" || bad "forms through the host back end ($t)"
done

# 4. near misses must not be vectorised; guarded loops must take the scalar path
# (nm_not, nm_cmp_value and no_cmpval of ifelse.c, a comparison as a number, are vector loops since the mask is made 0 or 1: masknum.c)
gcc -O1 -w $T/nearmiss.c -o $W/nm.gcc && $W/nm.gcc > $W/nm.ref
cc -fvectorize-report -fvectorize-fp-reassoc $T/nearmiss.c -o $W/nm.vec; cp $W/cc.err $W/nm.rep
# (with the reassociation switch the two floating-point sums and the floating-point maximum of this file are legitimately vectorised)
[ -x $W/nm.vec ] && [ "$(grep "elements per vector" $W/nm.rep | grep -c ": nm_" )" = 10 ] && ok "near misses + reassoc: only the three floating-point reductions, the integer sum over a nest, the 64-bit maximum, the downward loop, the one that reads ahead, the sum along rows through pointers and two comparisons as numbers change" || bad "near misses + reassoc"
cc -fvectorize-report $T/nearmiss.c -o $W/nm.vec; cp $W/cc.err $W/nm.rep
[ -x $W/nm.vec ] && timeout 60 $W/nm.vec | cmp -s - $W/nm.ref && ! grep "elements per vector\|exchanged" $W/nm.rep | grep -v "in the order of the source\|: nm_fmax: \|: nm_max64: \|: nm_down: \|: nm_forward: \|: nm_acc_rows: \|: nm_ix_scalar: \|: nm_not: \|: nm_cmp_value: " | grep -q ": nm_" && ! grep ": scalar loop (" $W/nm.rep | grep ": nm_" | grep -qv ": nm_ix_\|carried to the next step" \
  && [ "$(grep "elements per vector" $W/nm.rep | grep -c ": g_")" = 21 ] && ok "near misses: none vectorised, promoted or exchanged, 21 guarded loops correct" || bad "near misses"

# 4a. subscripts linear in the counter (columns, flat matrices, reversed), private scalars as rows
gcc -O1 -ffp-contract=off -w $T/columns.c -o $W/col.gcc && $W/col.gcc > $W/col.ref
cc -fvectorize-report $T/columns.c -o $W/col.vec; cp $W/cc.err $W/col.rep
want() { for f in $(grep -o "^NI [A-Za-z]* $1[a-z0-9]*(" $T/columns.c | sed 's/.* //; s/(//'); do grep ": $f: " $W/col.rep | grep -q "$2" || { echo "  $f: no '$2'"; return 1; }; done; }
[ -x $W/col.vec ] && timeout 60 $W/col.vec | cmp -s - $W/col.ref && ok "columns: $(wc -l < $W/col.ref) results equal to gcc" || bad "columns: results"
want col_ "elements per vector" && want row_ "scalar(s) as rows" && want al_ "elements per vector" && want mm_ "elements per vector" && ! grep ": no_" $W/col.rep | grep -v "in the order of the source\|: no_mmlong: \|: no_mmflt: \|: no_stcol: loop over i: on its own for w == 1" | grep -q "elements per vector\|exchanged" && ok "columns: the right loops changed" || bad "columns: which loops changed"
for v in GPUCC_VECTORIZE=0 GPUCC_VECTOR_UNROLL=1 GPUCC_VECTOR_UNROLL=4; do
  rm -f $W/col.v; env $v $R 120 $G $T/columns.c -o $W/col.v 2>/dev/null; [ -x $W/col.v ] && timeout 60 $W/col.v | cmp -s - $W/col.ref && ok "columns [$v]" || bad "columns [$v]"
done

# 4b. elements that one step stores and the next one reads
gcc -O1 -ffp-contract=off -w $T/carry.c -o $W/ca.gcc && $W/ca.gcc > $W/ca.ref
cc -fvectorize-report $T/carry.c -o $W/ca.vec; cp $W/cc.err $W/ca.rep
[ -x $W/ca.vec ] && timeout 60 $W/ca.vec | cmp -s - $W/ca.ref && ok "carried elements: $(wc -l < $W/ca.ref) results equal to gcc" || bad "carried elements: results"
miss=; for f in $(grep -o "^NI [A-Za-z]* \(ca\|al\)_[a-z0-9_]*(" $T/carry.c | sed 's/.* //; s/(//'); do grep ": $f: " $W/ca.rep | grep -q "carried to the next step" || miss="$miss $f"; done
[ -z "$miss" ] && ! grep ": no_" $W/ca.rep | grep -q "carried" && ok "carried elements: the right loops changed" || bad "carried elements: which loops changed$miss"

# 4c. `if` / `else` computed with a mask, elements read under a condition but on every path
gcc -O1 -ffp-contract=off -w $T/ifelse.c -o $W/ie.gcc && $W/ie.gcc > $W/ie.ref
cc -fvectorize-report $T/ifelse.c -o $W/ie.vec; cp $W/cc.err $W/ie.rep
[ -x $W/ie.vec ] && timeout 60 $W/ie.vec | cmp -s - $W/ie.ref && ok "if / else: $(wc -l < $W/ie.ref) results equal to gcc" || bad "if / else: results"
miss=; for f in $(grep -o "^\(static I gs; \)\?NI [A-Za-z]* if_[a-z0-9_]*(" $T/ifelse.c | sed 's/.* //; s/(//'); do grep ": $f: " $W/ie.rep | grep -q "elements per vector" || miss="$miss $f"; done
[ -z "$miss" ] && ! grep ": no_" $W/ie.rep | grep -v ": no_cmpval: " | grep -q "elements per vector" && grep ": no_cmpval: " $W/ie.rep | grep -q "elements per vector" && ok "if / else: the right loops changed" || bad "if / else: which loops changed$miss"
for v in GPUCC_VECTORIZE=0 GPUCC_VECTOR_UNROLL=1 GPUCC_VECTOR_UNROLL=4 GPUCC_VECTOR_FP_REASSOC=1; do
  rm -f $W/ie.v; env $v $R 120 $G $T/ifelse.c -o $W/ie.v 2>/dev/null; [ -x $W/ie.v ] && timeout 60 $W/ie.v | cmp -s - $W/ie.ref && ok "if / else [$v]" || bad "if / else [$v]"
done

# 4d. 250 random loop bodies with if / else
python3 $T/fuzz_ifelse.py 1 > $W/fz.c; gcc -O1 -fwrapv -ffp-contract=off -w $W/fz.c -o $W/fz.gcc && $W/fz.gcc > $W/fz.ref
cc -fvectorize-report $W/fz.c -o $W/fz.vec; NZ=$(grep -c "elements per vector" $W/cc.err)
[ -x $W/fz.vec ] && timeout 60 $W/fz.vec | cmp -s - $W/fz.ref && [ "$NZ" -ge 100 ] && ok "random if / else bodies: $NZ of 250 vectorised, equal to gcc" || bad "random if / else bodies ($NZ vectorised)"

# 5. floating-point reductions: only with the switch, and equal to rounding
gcc -O1 -ffp-contract=off -w $T/fpred.c -o $W/fp.gcc && $W/fp.gcc > $W/fp.ref
cc -fvectorize-report $T/fpred.c -o $W/fp.off; ! grep "elements per vector" $W/cc.err | grep -qv "in the order of the source" && timeout 20 $W/fp.off | cmp -s - $W/fp.ref && ok "fp reductions without the switch: only sums in the order of the source" || bad "fp reductions without the switch"
cc -fvectorize-report -fvectorize-fp-reassoc $T/fpred.c -o $W/fp.vec; NF=$(grep -c "elements per vector" $W/cc.err)
timeout 20 $W/fp.vec > $W/fp.out
paste -d' ' $W/fp.ref $W/fp.out | awk '{ t = ($1 ~ /f32/ && $1 !~ /dsum/) ? 1e-4 : 1e-11; d = $2 - $4; if (d < 0) d = -d; m = $2 < 0 ? -$2 : $2; if ($1 != $3 || d > t * (m > 1 ? m : 1)) { print "differs:", $0; e = 1 } } END { exit e + 0 }' > $W/fp.diff \
  && [ "$NF" = 12 ] && [ -s $W/fp.out ] && ok "fp reductions with the switch: 12 loops, within 1e-4 (float) / 1e-11 (double) of gcc" || { bad "fp reductions with the switch ($NF loops)"; head -3 $W/fp.diff; }

# 5a. constant-size copies as 16-byte moves (GPUCC_VECTOR_COPY=1; off by default)
gcc -O1 -w $T/copy.c -o $W/copy.gcc && $W/copy.gcc > $W/copy.ref
GPUCC_VECTOR_COPY=1 cc -fvectorize-report $T/copy.c -o $W/copy.vec; cp $W/cc.err $W/copy.rep
[ -x $W/copy.vec ] && timeout 20 $W/copy.vec | cmp -s - $W/copy.ref && grep -q "1[0-9] constant-size memcpy/memmove" $W/copy.rep && objdump -d $W/copy.vec | grep -q "vmovdqu" \
  && ok "wide copies: $(grep -o '[0-9]* constant-size' $W/copy.rep | head -1) calls, output equal to gcc" || bad "wide copies"
GPUCC_VECTOR_COUNTER=0 cc -fvectorize $T/copy.c -o $W/copy.nc && timeout 20 $W/copy.nc | cmp -s - $W/copy.ref && ! objdump -d $W/copy.nc | grep -q "vmovdqu" && ok "wide copies: not without GPUCC_VECTOR_COPY=1" || bad "wide copies off by default"

# 5b. loops split at one step, nests with the first pass on its own or with several inner loops
gcc -O1 -ffp-contract=off -w $T/tricks.c -o $W/tr.gcc && $W/tr.gcc > $W/tr.ref
cc -fvectorize-report $T/tricks.c -o $W/tr.vec; cp $W/cc.err $W/tr.rep; NP=$(grep -c "split at" $W/tr.rep); NX=$(grep -cE "first pass on its own|2 inner loops" $W/tr.rep)
[ -x $W/tr.vec ] && timeout 60 $W/tr.vec | cmp -s - $W/tr.ref && [ "$NP" = 5 ] && [ "$NX" = 4 ] && ! grep -qE ": (n_[a-z]+|m_diffhdr): .*(split at|exchanged)" $W/tr.rep \
  && ok "tricks: $NP split loops, $NX nests, equal to gcc" || bad "tricks ($NP split, $NX nests)"
GPUCC_VECTORIZE=0 cc $T/tricks.c -o $W/tr.off && timeout 60 $W/tr.off | cmp -s - $W/tr.ref && ok "tricks, vectoriser off" || bad "tricks, vectoriser off"

# 7b. constant trip counts inside another loop, loops that count down to zero; look-alikes stay as they are
gcc -O1 -w $T/tight.c -o $W/ti.gcc && $W/ti.gcc > $W/ti.ref
cc -fvectorize-report $T/tight.c -o $W/ti.vec; cp $W/cc.err $W/ti.rep
[ -x $W/ti.vec ] && timeout 60 $W/ti.vec | cmp -s - $W/ti.ref && [ "$(grep -c "kept over the enclosing loop" $W/ti.rep)" = 11 ] && [ "$(grep -c "counted instead.*elements per vector" $W/ti.rep)" = 5 ] \
  && ! grep -qE ": (moves|reads_sum|reads_row|overlap|sad24|sad_h|best_f|best_d): .*kept over|: d_sum: .*counted" $W/ti.rep && grep -q ": given: .*1 overlap test" $W/ti.rep && grep -q ": st: .*1 overlap test" $W/ti.rep && ok "constant trip counts, countdowns" || bad "constant trip counts, countdowns"
GPUCC_VECTOR_TIGHT=0 cc -fvectorize-report $T/tight.c -o $W/ti.off; [ -x $W/ti.off ] && timeout 60 $W/ti.off | cmp -s - $W/ti.ref && ! grep -qE "kept over|counted instead" $W/cc.err && ok "the same with GPUCC_VECTOR_TIGHT=0" || bad "the same with GPUCC_VECTOR_TIGHT=0"
for k in 1 2 3; do python3 $T/fuzz_tight.py $k 60 > $W/ft$k.c; gcc -O1 -fwrapv -ffp-contract=off -w $W/ft$k.c -o $W/ft.gcc && $W/ft.gcc > $W/ft.ref
  cc $W/ft$k.c -o $W/ft.vec && timeout 60 $W/ft.vec | cmp -s - $W/ft.ref && ok "60 random loops of these kinds, seed $k" || bad "60 random loops of these kinds, seed $k"; done
# 7b1. a sum inside: one lane per pass of the loop around it; the no_ functions stay as they are
gcc -O1 -fwrapv -fno-strict-aliasing -ffp-contract=off -w $T/outer.c -o $W/ou.gcc && $W/ou.gcc > $W/ou.ref; cc -fvectorize-report $T/outer.c -o $W/ou.vec; cp $W/cc.err $W/ou.rep
[ -x $W/ou.vec ] && timeout 60 $W/ou.vec | cmp -s - $W/ou.ref && [ "$(grep -c "one lane per" $W/ou.rep)" -ge 6 ] && ! grep ": no_" $W/ou.rep | grep -q "one lane per" && ok "sums inside, lanes over the loop around them" || bad "sums inside, lanes over the loop around them"
GPUCC_VECTOR_INTERCHANGE=0 cc -fvectorize-report $T/outer.c -o $W/ou.all; [ -x $W/ou.all ] && timeout 60 $W/ou.all | cmp -s - $W/ou.ref && [ "$(grep -c "one lane per" $W/cc.err)" -ge 20 ] && ok "sums inside, every form with lanes" || bad "sums inside, every form with lanes"
GPUCC_VECTOR_OUTER=0 cc -fvectorize-report $T/outer.c -o $W/ou.off; [ -x $W/ou.off ] && timeout 60 $W/ou.off | cmp -s - $W/ou.ref && ! grep -q "one lane per" $W/cc.err && ok "sums inside, off" || bad "sums inside, off"
gcc -O1 -fwrapv -fno-strict-aliasing -ffp-contract=off -w $T/order.c -o $W/or.gcc && timeout 60 $W/or.gcc > $W/or.ref; cc -fvectorize-report $T/order.c -o $W/or.vec; [ -x $W/or.vec ] && timeout 60 $W/or.vec | cmp -s - $W/or.ref && [ "$(grep -c 'test(s), ' $W/cc.err)" -ge 30 ] && ok "loop order at run time" || bad "loop order at run time"
GPUCC_VECTOR_ORDER=0 cc -fvectorize-report $T/order.c -o $W/or.off; [ -x $W/or.off ] && timeout 60 $W/or.off | cmp -s - $W/or.ref && ! grep -q 'test(s), ' $W/cc.err && ok "loop order at run time, off" || bad "loop order at run time, off"
gcc -O1 -fwrapv -fno-strict-aliasing -ffp-contract=off -w $T/outerlap.c -o $W/ol.gcc && $W/ol.gcc > $W/ol.ref; cc -fvectorize-report $T/outerlap.c -o $W/ol.vec; [ -x $W/ol.vec ] && timeout 60 $W/ol.vec | cmp -s - $W/ol.ref && [ "$(grep -c "one lane per" $W/cc.err)" -ge 25 ] && ok "sums inside, the last columns" || bad "sums inside, the last columns"
GPUCC_VECTOR_INTERCHANGE=0 cc -fvectorize-report $T/outerlap.c -o $W/ol.all; [ -x $W/ol.all ] && timeout 60 $W/ol.all | cmp -s - $W/ol.ref && [ "$(grep -c "one lane per" $W/cc.err)" -ge 65 ] && ok "sums inside, the last columns, every form with lanes" || bad "sums inside, the last columns, every form with lanes"
gcc -O1 -fwrapv -fno-strict-aliasing -ffp-contract=off -w $T/outercount.c -o $W/oc.gcc && $W/oc.gcc > $W/oc.ref; cc -fvectorize-report $T/outercount.c -o $W/oc.vec; [ -x $W/oc.vec ] && timeout 60 $W/oc.vec | cmp -s - $W/oc.ref && [ "$(grep -v ": no_" $W/cc.err | grep -c "one lane per")" -ge 14 ] && ! grep -E ": no_(intdiv|div3|behind|before|unsigned|long|lit_div|kept|effect|effect2|pointer|triangle|global|wide):.*one lane per" $W/cc.err && ok "sums inside, terms from the counters" || bad "sums inside, terms from the counters"
# 7b2. index temporaries, loops that count down; look-alikes stay as they are
gcc -O1 -fwrapv -fno-strict-aliasing -w $T/index.c -o $W/ix.gcc && $W/ix.gcc > $W/ix.ref; cc -fvectorize-report $T/index.c -o $W/ix.vec; cp $W/cc.err $W/ix.rep
[ -x $W/ix.vec ] && timeout 60 $W/ix.vec | cmp -s - $W/ix.ref && [ "$(grep -cE ": v_.*(index temporar|from the lowest element up).*elements per vector" $W/ix.rep)" = 16 ] && ! grep ": n_" $W/ix.rep | grep -q "elements per vector" && ok "index temporaries, counting down" || bad "index temporaries, counting down"
GPUCC_VECTOR_INDEX=0 GPUCC_VECTOR_DOWN=0 cc -fvectorize-report $T/index.c -o $W/ix.off; [ -x $W/ix.off ] && timeout 60 $W/ix.off | cmp -s - $W/ix.ref && ! grep -qE "index temporar|from the lowest" $W/cc.err && ok "the same with the switches off" || bad "index temporaries, off"
for k in 1 2 3; do python3 $T/fuzz_index.py $k 60 > $W/fi$k.c; gcc -O1 -fwrapv -fno-strict-aliasing -ffp-contract=off -w $W/fi$k.c -o $W/fi.gcc && $W/fi.gcc > $W/fi.ref
  rm -f $W/fi.vec; cc $W/fi$k.c -o $W/fi.vec && timeout 60 $W/fi.vec | cmp -s - $W/fi.ref && ok "60 random loops with index temporaries or counting down, seed $k" || bad "60 random loops with index temporaries, seed $k"; done
# 7b3. questions about the counter asked only where the answer changes: every y_ function is cut, no n_ function
gcc -O1 -fwrapv -fno-strict-aliasing -ffp-contract=off -w $T/cut.c -o $W/cut.gcc && $W/cut.gcc > $W/cut.ref; cc -fvectorize-report $T/cut.c -o $W/cut.vec; cp $W/cc.err $W/cut.rep
[ -x $W/cut.vec ] && timeout 60 $W/cut.vec | cmp -s - $W/cut.ref && [ "$(grep -o "rangecut: input 0: y_[a-z]*" $W/cut.rep | sort -u | wc -l)" = 17 ] && ! grep -q "rangecut: input 0: n_" $W/cut.rep && ok "range cutting: equal to gcc, the right loops" || bad "range cutting"
GPUCC_RANGECUT=0 cc -fvectorize-report $T/cut.c -o $W/cut.off; [ -x $W/cut.off ] && timeout 60 $W/cut.off | cmp -s - $W/cut.ref && ! grep -q "rangecut:" $W/cc.err && ok "range cutting, off" || bad "range cutting, off"
for k in 1 2 3; do python3 $T/fuzz_cut.py $k 30 > $W/fc$k.c; gcc -O1 -fwrapv -fno-strict-aliasing -ffp-contract=off -w $W/fc$k.c -o $W/fc.gcc && $W/fc.gcc > $W/fc.ref
  rm -f $W/fc.vec; cc $W/fc$k.c -o $W/fc.vec && timeout 60 $W/fc.vec | cmp -s - $W/fc.ref && ok "30 random functions with questions about counters, seed $k" || bad "30 random functions with questions about counters, seed $k"; done
# 7c. stepped pointers, structure members, plain char (signed and unsigned)
for t in walk member char counter lap constbound ahead near unit reroll localtable masknum bytes; do
  gcc -O1 -fwrapv -fno-strict-aliasing -ffp-contract=off -w $T/$t.c -o $W/wm.gcc -lm && $W/wm.gcc > $W/wm.ref; GPUCC_VECTOR_SCAN=1 cc -fvectorize-report $T/$t.c -lm -o $W/wm.vec; cp $W/cc.err $W/$t.rep
  [ -x $W/wm.vec ] && timeout 60 $W/wm.vec | cmp -s - $W/wm.ref && ok "$t: equal to gcc" || bad "$t"; rm -f $W/wm.vec
  GPUCC_VECTOR_WALK=0 GPUCC_VECTOR_MEMBERS=0 GPUCC_VECTOR_COUNTER=0 GPUCC_VECTOR_LAP=0 GPUCC_VECTOR_NEAR=0 cc $T/$t.c -lm -o $W/wm.vec; [ -x $W/wm.vec ] && timeout 60 $W/wm.vec | cmp -s - $W/wm.ref && ok "$t: the same with the switches off" || bad "$t, off"; rm -f $W/wm.vec
done
for s in 1 2 3; do python3 $T/fuzz_ahead.py $s > $W/fah.c; gcc -O1 -fwrapv -fno-strict-aliasing -ffp-contract=off -w $W/fah.c -o $W/fah.gcc && $W/fah.gcc > $W/fah.ref; rm -f $W/fah.vec; cc -fno-strict-aliasing $W/fah.c -o $W/fah.vec; [ -x $W/fah.vec ] && timeout 60 $W/fah.vec | cmp -s - $W/fah.ref && ok "fuzz_ahead $s" || bad "fuzz_ahead $s"; done
for s in 1 2 3; do python3 $T/fuzz_bytes.py $s 60 > $W/fby.c; gcc -O1 -fwrapv -w $W/fby.c -o $W/fby.gcc && $W/fby.gcc > $W/fby.ref; GPUCC_VECTOR_SCAN=1 cc $W/fby.c -o $W/fby.vec; [ -x $W/fby.vec ] && timeout 60 $W/fby.vec | cmp -s - $W/fby.ref && ok "fuzz_bytes $s" || bad "fuzz_bytes $s"; rm -f $W/fby.vec; done
[ "$(grep -c "elements per vector (in lanes of\|looks ahead" $W/bytes.rep)" -ge 8 ] && ! grep -E ": (either|two|stores|crossed|vol|sparse): " $W/bytes.rep | grep -q "per vector\|looks ahead" && ok "byte loops: the right loops" || bad "byte loops: which loops"
[ "$(grep -c "stepped pointer.*elements per vector" $W/walk.rep)" -ge 17 ] && ! grep -E ": n_(twice|cond|self|bound|cnt|down|str|brk): " $W/walk.rep | grep -q "elements per vector" && ok "stepped pointers: the right loops" || bad "stepped pointers: which loops"
[ "$(grep -E ": [mhk]_[a-z]*: .*elements per vector" $W/member.rep | wc -l)" -ge 11 ] && ! grep ": n_" $W/member.rep | grep -q "elements per vector" && [ "$(grep -c ": n_rounds.*a short loop over an array whose elements are used one by one" $W/member.rep)" = 4 ] && ok "members: the right loops" || bad "members: which loops"
[ "$(grep -v ": main:" $W/counter.rep | grep -c "elements per vector")" -ge 24 ] && ok "counter as a value: the right loops" || bad "counter as a value: which loops"
gcc -O1 -fwrapv -funsigned-char -w $T/char.c -o $W/wm.gcc && $W/wm.gcc > $W/wm.ref; cc -funsigned-char $T/char.c -o $W/wm.vec; [ -x $W/wm.vec ] && timeout 60 $W/wm.vec | cmp -s - $W/wm.ref && ok "char, -funsigned-char" || bad "char, -funsigned-char"
for k in 1 2 3; do python3 $T/fuzz_walk.py $k 40 > $W/fw$k.c; gcc -O1 -fwrapv -fno-strict-aliasing -ffp-contract=off -w $W/fw$k.c -o $W/fw.gcc && $W/fw.gcc > $W/fw.ref
  rm -f $W/fw.vec; cc -fno-strict-aliasing $W/fw$k.c -o $W/fw.vec && timeout 60 $W/fw.vec | cmp -s - $W/fw.ref && ok "40 random loops of these kinds, seed $k" || bad "40 random loops of these kinds, seed $k"; done

# 6. the twelve loop kernels: checksums equal to gcc's
gcc -O1 -w tests/hip/loops.c -o $W/loops.gcc -lm && cc -fvectorize tests/hip/loops.c -lm -o $W/loops.vec \
  && [ "$($W/loops.gcc | awk '{print $1, $2}')" = "$(timeout 120 $W/loops.vec | awk '{print $1, $2}')" ] && ok "loop kernels with -fvectorize" || bad "loop kernels with -fvectorize"

# 7. never with -mno-sse or -mcmodel=kernel, or with a target that is not AVX2 (the target table's avx2 and
#    vector_bits fields, docs/target.md: -fvectorize then compiles the plain loop, without a message)
printf 'void f(int* d, const int* a, int n) { for (int i = 0; i < n; i++) d[i] = a[i] * 3 + 1; }\n' > $W/k.c
for v in "-mno-sse" "-mcmodel=kernel" "GPUCC_VECTOR_ISA=sse2" "--target=generic" "--target=znver4,avx2=0" "--target=znver4,vector_bits=128"; do
  case $v in -*) cc -c -fvectorize-report $v $W/k.c -o $W/k.o ;; *) env $v $R 60 $G -c -fvectorize-report $W/k.c -o $W/k.o 2>$W/cc.err ;; esac
  [ -s $W/k.o ] && ! grep -q "elements per vector" $W/cc.err && ! objdump -d $W/k.o | grep -q "ymm\|vzeroupper" && ok "off with $v" || bad "off with $v"
done
cc -c -fvectorize $W/k.c -o $W/k.o && objdump -d $W/k.o | grep -q "vpmulld" && ok "on with -fvectorize" || bad "on with -fvectorize"
# 7a. the target's fma field: multiply-add contraction only where the target has it
printf 'float f(const float* a, const float* b, int n) { float s = 0; for (int i = 0; i < n; i++) s += a[i] * b[i]; return s; }\n' > $W/fm.c
cc -c -fvectorize -fvectorize-fp-reassoc $W/fm.c -o $W/fm1.o && cc -c -fvectorize -fvectorize-fp-reassoc --target=znver4,fma=0 $W/fm.c -o $W/fm0.o \
  && objdump -d $W/fm1.o | grep -q "vfmadd" && objdump -d $W/fm0.o | grep -q "vmulps" && ! objdump -d $W/fm0.o | grep -q "vfmadd" && ok "fma field: vfmadd only with fma=1" || bad "fma field"
# 7b. vector loops have their test at the bottom (GPUCC_OPT2B bit 6: loop inversion finds room for it): fewer
#     unconditional jumps than with the bit off
cc -c -fvectorize $W/k.c -o $W/k6.o && GPUCC_OPT2B=-0x40 $R 60 $G -c -fvectorize $W/k.c -o $W/k6off.o 2>/dev/null \
  && [ "$(objdump -d $W/k6.o | grep -c 'jmp ')" -lt "$(objdump -d $W/k6off.o | grep -c 'jmp ')" ] && ok "vector loops inverted" || bad "vector loops inverted"
cc -c -fvectorize -fno-vectorize $W/k.c -o $W/k1.o && GPUCC_VECTORIZE=0 $R 60 $G -c $W/k.c -o $W/k2.o 2>/dev/null && cmp -s $W/k1.o $W/k2.o \
  && ! objdump -d $W/k1.o | grep -q "ymm\|vzeroupper" && ok "-fno-vectorize: same object as with GPUCC_VECTORIZE=0, no vector code" || bad "-fno-vectorize"

# 8. many files in one run: the same vector loops as alone (types from headers have to be known)
mkdir -p $W/many; printf '#include <stdint.h>\ntypedef int16_t elem_t;\n' > $W/many/t.h
for i in $(seq 40); do printf '#include "t.h"\nvoid f%d(elem_t* d, const elem_t* a, int n) { for (int i = 0; i < n; i++) d[i] = a[i] + %d; }\n' $i $i > $W/many/m$i.c; done
rm -rf $W/many/o; mkdir -p $W/many/o; $R 60 $G --outdir $W/many/o $W/many/m*.c 2>/dev/null
[ "$(for f in $W/many/o/*.o; do objdump -d $f | grep -q ymm && echo x; done | wc -l)" = 40 ] && ok "40 files in one run: all vectorised" || bad "40 files in one run: not all vectorised"

[ $fail = 0 ] && echo "VECTOR ALL PASSED" || echo "VECTOR SOME FAILED"
exit $fail
