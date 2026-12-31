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
[ -x $W/forms.vec ] && timeout 60 $W/forms.vec | cmp -s - $W/forms.ref && [ "$NV" -ge 179 ] && [ "$(grep -c "exchanged with the loop" $W/forms.rep)" = 8 ] && [ "$NS" -ge 5 ] && ok "forms, vectoriser on: $NV vector loops + $NS scalar with promoted elements, $(wc -l < $W/forms.ref) results equal to gcc" || bad "forms, vectoriser on ($NV + $NS loops)"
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
gcc -O1 -w $T/nearmiss.c -o $W/nm.gcc && $W/nm.gcc > $W/nm.ref
cc -fvectorize-report -fvectorize-fp-reassoc $T/nearmiss.c -o $W/nm.vec; cp $W/cc.err $W/nm.rep
# (with the reassociation switch the two floating-point sums and the floating-point maximum of this file are legitimately vectorised)
[ -x $W/nm.vec ] && [ "$(grep "elements per vector" $W/nm.rep | grep -c ": nm_" )" = 3 ] && ok "near misses + reassoc: only the three floating-point reductions change" || bad "near misses + reassoc"
cc -fvectorize-report $T/nearmiss.c -o $W/nm.vec; cp $W/cc.err $W/nm.rep
[ -x $W/nm.vec ] && timeout 60 $W/nm.vec | cmp -s - $W/nm.ref && ! grep "elements per vector\|: scalar loop (\|exchanged" $W/nm.rep | grep -q ": nm_" \
  && [ "$(grep "elements per vector" $W/nm.rep | grep -c ": g_")" = 16 ] && ok "near misses: none vectorised, promoted or exchanged, 16 guarded loops correct" || bad "near misses"

# 5. floating-point reductions: only with the switch, and equal to rounding
gcc -O1 -ffp-contract=off -w $T/fpred.c -o $W/fp.gcc && $W/fp.gcc > $W/fp.ref
cc -fvectorize-report $T/fpred.c -o $W/fp.off; ! grep -q "elements per vector" $W/cc.err && timeout 20 $W/fp.off | cmp -s - $W/fp.ref && ok "fp reductions: untouched without the switch" || bad "fp reductions without the switch"
cc -fvectorize-report -fvectorize-fp-reassoc $T/fpred.c -o $W/fp.vec; NF=$(grep -c "elements per vector" $W/cc.err)
timeout 20 $W/fp.vec > $W/fp.out
paste -d' ' $W/fp.ref $W/fp.out | awk '{ t = ($1 ~ /f32/ && $1 !~ /dsum/) ? 1e-4 : 1e-11; d = $2 - $4; if (d < 0) d = -d; m = $2 < 0 ? -$2 : $2; if ($1 != $3 || d > t * (m > 1 ? m : 1)) { print "differs:", $0; e = 1 } } END { exit e + 0 }' > $W/fp.diff \
  && [ "$NF" = 12 ] && [ -s $W/fp.out ] && ok "fp reductions with the switch: 12 loops, within 1e-4 (float) / 1e-11 (double) of gcc" || { bad "fp reductions with the switch ($NF loops)"; head -3 $W/fp.diff; }

# 5a. constant-size copies as 16-byte moves (GPUCC_VECTOR_COPY=1; off by default)
gcc -O1 -w $T/copy.c -o $W/copy.gcc && $W/copy.gcc > $W/copy.ref
GPUCC_VECTOR_COPY=1 cc -fvectorize-report $T/copy.c -o $W/copy.vec; cp $W/cc.err $W/copy.rep
[ -x $W/copy.vec ] && timeout 20 $W/copy.vec | cmp -s - $W/copy.ref && grep -q "1[0-9] constant-size memcpy/memmove" $W/copy.rep && objdump -d $W/copy.vec | grep -q "vmovdqu" \
  && ok "wide copies: $(grep -o '[0-9]* constant-size' $W/copy.rep | head -1) calls, output equal to gcc" || bad "wide copies"
cc -fvectorize $T/copy.c -o $W/copy.nc && timeout 20 $W/copy.nc | cmp -s - $W/copy.ref && ! objdump -d $W/copy.nc | grep -q "vmovdqu" && ok "wide copies: not without GPUCC_VECTOR_COPY=1" || bad "wide copies off by default"

# 6. the twelve loop kernels: checksums equal to gcc's
gcc -O1 -w tests/hip/loops.c -o $W/loops.gcc -lm && cc -fvectorize tests/hip/loops.c -lm -o $W/loops.vec \
  && [ "$($W/loops.gcc | awk '{print $1, $2}')" = "$(timeout 120 $W/loops.vec | awk '{print $1, $2}')" ] && ok "loop kernels with -fvectorize" || bad "loop kernels with -fvectorize"

# 7. never with -mno-sse or -mcmodel=kernel, or with a target that is not AVX2
printf 'void f(int* d, const int* a, int n) { for (int i = 0; i < n; i++) d[i] = a[i] * 3 + 1; }\n' > $W/k.c
for v in "-mno-sse" "-mcmodel=kernel" "GPUCC_VECTOR_ISA=sse2"; do
  case $v in -*) cc -c -fvectorize-report $v $W/k.c -o $W/k.o ;; *) env $v $R 60 $G -c -fvectorize-report $W/k.c -o $W/k.o 2>$W/cc.err ;; esac
  [ -s $W/k.o ] && ! grep -q "elements per vector" $W/cc.err && ! objdump -d $W/k.o | grep -q "ymm\|vzeroupper" && ok "off with $v" || bad "off with $v"
done
cc -c -fvectorize $W/k.c -o $W/k.o && objdump -d $W/k.o | grep -q "vpmulld" && ok "on with -fvectorize" || bad "on with -fvectorize"
cc -c -fvectorize -fno-vectorize $W/k.c -o $W/k1.o && GPUCC_VECTORIZE=0 $R 60 $G -c $W/k.c -o $W/k2.o 2>/dev/null && cmp -s $W/k1.o $W/k2.o \
  && ! objdump -d $W/k1.o | grep -q "ymm\|vzeroupper" && ok "-fno-vectorize: same object as with GPUCC_VECTORIZE=0, no vector code" || bad "-fno-vectorize"

[ $fail = 0 ] && echo "VECTOR ALL PASSED" || echo "VECTOR SOME FAILED"
exit $fail
