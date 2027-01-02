#!/bin/bash
# Correctness regression for the HIP port and the opt2 / inlining work.
# Usage: tests/hip/regress.sh [--allow-retry] [path-to-gpucc]   (benchmarks/ must exist: scripts/fetch_benchmarks.sh)
# Every check compares gpucc-built output with gcc-built output, or runs a self-checking suite.
#
# Every gpucc process (and every test program that uses the GPU) runs through tests/hip/grun.sh: one at
# a time on the GPU, time limit on the process alone (not on the wait for the GPU lock), and one line
# per run in $GPUCC_RUN_LOG/invocations.tsv (default: a new directory under results/regress-logs/).
# A failing check prints the gpucc runs behind it that did not exit cleanly, with exit status, signal
# and the end of stderr; if all of them exited cleanly the check failed on what the program printed.
# A gpucc process that aborts or times out makes the whole run fail even when no check noticed, unless
# --allow-retry is given. The work directory is kept when something failed.
cd "$(dirname "$0")/../.."
allow_retry=0; [ "$1" = --allow-retry ] && { allow_retry=1; shift; }
G=${1:-$PWD/build-hip/gpucc}
W=${TMPDIR:-/tmp}/gpucc-regress-$$; mkdir -p $W; trap '[ "$fail" = 0 ] && rm -rf $W || echo "work directory kept: $W"' EXIT
export GPUCC_RUN_LOG=${GPUCC_RUN_LOG:-$PWD/results/regress-logs/$(date +%Y%m%d-%H%M%S)-$$}; mkdir -p $GPUCC_RUN_LOG
: >> $GPUCC_RUN_LOG/invocations.tsv; : >> $GPUCC_RUN_LOG/failures.log
R=$PWD/tests/hip/grun.sh
B=$PWD/benchmarks; fail=0
mark() { seen_inv=$(wc -l < $GPUCC_RUN_LOG/invocations.tsv); seen_fail=$(wc -l < $GPUCC_RUN_LOG/failures.log); }
mark
ok()  { echo "ok    $1"; mark; }
bad() { # name: the check failed. Say how the gpucc runs since the last check ended.
  echo "FAIL  $1"; fail=1
  local nb=$(tail -n +$((seen_inv + 1)) $GPUCC_RUN_LOG/invocations.tsv | awk -F'\t' '$2 != "ok"' | wc -l)
  if [ "$nb" -gt 0 ]; then
    echo "      $nb gpucc run(s) of this check did not exit cleanly:"
    tail -n +$((seen_fail + 1)) $GPUCC_RUN_LOG/failures.log | sed 's/^/      /'
  else
    local last=$(tail -n +$((seen_inv + 1)) $GPUCC_RUN_LOG/invocations.tsv | tail -1 | awk -F'\t' '{printf "exit %s, lock wait %s s, run %s s", $3, $5, $6}')
    echo "      every gpucc run of this check exited cleanly (last: ${last:-none ran}): the output of the built program, or a file it should have produced, is what differs"
  fi
  mark
}
suite() { # name, flags..., source
  n=$1; shift
  $R 120 $G "$@" -o $W/$n >/dev/null 2>&1 && timeout 60 $W/$n >$W/$n.out 2>&1 && ok "$n: $(tail -1 $W/$n.out)" || bad "$n"
}
# The table behind the optimizer's o2_du() against the function it is derived from (every opcode with
# every operand combination that matters).
GPUCC_DU_SELFCHECK=1 $R 120 $G tests/hip/leaf.c -c -o $W/du.o >$W/du.log 2>&1 && grep -q "selfcheck\] 0 differences in" $W/du.log && ok "o2_du table: $(tail -1 $W/du.log | sed 's/.*\] //')" || bad "o2_du table"
# Invalid programs are refused with their line, each one's valid twin is taken (docs/diagnostics.md).
GPUCC_RUN_LOG= python3 tests/check/run.py $G --work $W/check >$W/check.log 2>&1 && ok "check: $(tail -1 $W/check.log)" || { bad "check"; head -5 $W/check.log; }
suite c99 tests/c99_torture.c -lm
suite kernel_features -D__GNUC__=13 -funsigned-char tests/kernel_features_test.c
suite asm tests/asm_torture.c
# Every IR op's machine code with every general register in each field, against the disassembler (host only)
if [ -n "$ROCM" ]; then tests/hip/enc_check.sh $W > $W/enc.log 2>&1 && ok "encoder: $(tail -1 $W/enc.log)" || { bad "encoder: registers"; tail -12 $W/enc.log | cut -c1-300; }; fi
# A jump table whose scratch register is R13 (no base without a displacement): a random program that crashed
# A settled jump went over `xor esi, esi` although the value pass had just made the test behind it read RSI (gpu_ir_jumps.cuh, 01-01)
python3 tests/hip/fuzz_front.py 54007 > $W/jl.c && gcc -O1 -w $W/jl.c -o $W/jl.gcc -lm && $R 60 $G -w $W/jl.c -o $W/jl.x -lm >/dev/null 2>&1; [ -x $W/jl.x ] && [ "$($W/jl.x)" = "$($W/jl.gcc)" ] && ok "settled jumps on old liveness" || bad "settled jumps on old liveness"
python3 tests/hip/jtabreg.py > $W/jtabreg.c && gcc -O1 -w $W/jtabreg.c -o $W/jtabreg.gcc && $R 60 $G -w $W/jtabreg.c -o $W/jtabreg.x >/dev/null 2>&1; [ -x $W/jtabreg.x ] && [ "$($W/jtabreg.gcc)" = "$($W/jtabreg.x 2>/dev/null)" ] && ok "jump table with R13" || bad "jump table with R13"
for t in asmopt xcopy regsaves cmpjmp samechoice storeout readahead jumps latefold2 choose weakref switch dispatch shrink blockorder swcases rarepath globmem globslot globsync xaddr ripaddr absaddr gvn structcopy splitcopy memops loopopt loops localtags inline cmov_zero slots hoist tidy absinline mathinline mathloops subscript localagg leaf rotate fold2 temps narrow addrslot ptrfold sret asmpad mayflags stages cgoto bracestr ptrstep byteload expect attrs constglob countdown coldmix combine latefold splitslot vollocal fpliteral ranges shiftimm constswitch frontexpr inlsem widestr vregs sizeofexpr overflow constcall loopmem unroll wideidx litinit listsurgery condassign int128 condarg locallabel exitret linecomment floatreload alignvar selfmacro ppstring stmtexpr_type predef predef2 rangeinit prefix ctor constaddr gotoclean sizeof_lit literals builtin_lib gotoclean2 constlocal ucn fpagain fpsum byteavg sizeof_noparen minmax samestart alignedtype condtype deepstruct fpconst rows cleanconst overalign alignofvar chooseobj enumtype enumbits vregsplit clone pairs rodatazero asmglob inltable selfinl sameobj sameobjasm sameobjsec blockcse smallarr builtins2 float16 divexpr setjmp2 blockvec words stfwd widen bigstruct extparen; do
  gcc -O$([ $t = globmem ] && echo 0 || echo 1) -w tests/hip/$t.c -o $W/$t.gcc -lm && $R 60 $G tests/hip/$t.c -lm -o $W/$t.gpu >/dev/null 2>&1
  # the last column of loops.c is a time: compare name and checksum only
  f=cat; [ $t = loops ] && f="awk {print\$1,\$2}"
  [ -x $W/$t.gpu ] && [ "$($W/$t.gcc | $f)" = "$($W/$t.gpu | $f)" ] && ok "$t" || bad "$t"
done
bif=$(tests/hip/bigif.sh "$R 60 $G" $W 2>&1) && ok "long #if conditions" || bad "long #if conditions: $(echo "$bif" | head -3)"
# The preprocessor against gcc -E on random macros that name themselves and each other
python3 tests/hip/pp_tokens.py $G $W/ppt 200 >$W/ppt.log 2>&1 && ok "macros: $(tail -1 $W/ppt.log)" || { bad "macros"; head -6 $W/ppt.log; }
for o in "" "-O2" "-O2 -D_FORTIFY_SOURCE=2"; do rm -f $W/ghd; gcc -O1 -w tests/hip/gnuhdr.c -o $W/ghd.gcc && $R 60 $G $o -w tests/hip/gnuhdr.c -o $W/ghd >/dev/null 2>&1
  [ -x $W/ghd ] && [ "$($W/ghd)" = "$($W/ghd.gcc)" ] && ok "headers for gcc [$o]" || bad "headers for gcc [$o]"; done
for k in 1 2; do python3 tests/hip/labeltab.py $k > $W/lt$k.c; gcc -O1 -w $W/lt$k.c -o $W/lt$k.gcc && $R 60 $G -w $W/lt$k.c -o $W/lt$k.gpu >/dev/null 2>&1
  [ -x $W/lt$k.gpu ] && [ "$(timeout 60 $W/lt$k.gpu)" = "$($W/lt$k.gcc)" ] && ok "goto through a table $k" || bad "goto through a table $k"; done
# Division and remainder by constants (the test is generated: tests/hip/gen_divconst.py): every divisor
# 1..1000, 2^k, 2^k-1, 2^k+1, the extremes, negative and random ones, 32 and 64 bit, signed and unsigned,
# must give what gcc gives, with the optimizer and without it.
python3 tests/hip/gen_divconst.py > $W/divconst.c 2>/dev/null && gcc -O1 -w $W/divconst.c -o $W/divconst.gcc && $W/divconst.gcc > $W/divconst.ref
for v in "GPUCC_OPT2=0xFFFFFFFF" "GPUCC_OPT2=0"; do
  rm -f $W/divconst.gpu; env $v $R 120 $G $W/divconst.c -o $W/divconst.gpu >/dev/null 2>&1
  [ -s $W/divconst.ref ] && [ -x $W/divconst.gpu ] && timeout 60 $W/divconst.gpu | cmp -s - $W/divconst.ref && ok "divconst [$v]" || bad "divconst [$v]"
done
# The code in front of jump tables inside one 64-byte line (docs/placement.md): same output, and no such piece across a line in the finished object,
# also where it has moved to the jump that leads to it (2), and with other lengths in front of it (loop alignment off, no optimizer, other targets, small pointers off).
# Typedefs, tags and enumerators made in blocks: the cases by hand, and random nested blocks.
gcc -O1 -w tests/hip/localtypes.c -o $W/localtypes.gcc
for fl in "" -O0; do rm -f $W/localtypes.x; $R 60 $G $fl -w tests/hip/localtypes.c -o $W/localtypes.x >/dev/null 2>&1; $W/localtypes.x 2>/dev/null | cmp -s - <($W/localtypes.gcc) && ok "types made in blocks [$fl]" || bad "types made in blocks [$fl]"; done
rm -rf $W/sco; mkdir -p $W/sco/o; for i in $(seq 1 24); do python3 tests/hip/fuzz_scopes.py $i > $W/sco/s$i.c; done; n=0
ls $W/sco/s*.c | xargs -n 8 $R 120 $G -w --outdir $W/sco/o >/dev/null 2>&1
for i in $(seq 1 24); do gcc -w -O1 $W/sco/s$i.c -o $W/sco/r && gcc $W/sco/o/s$i.o -o $W/sco/g 2>/dev/null && $W/sco/r > $W/sco/r.out && timeout 60 $W/sco/g 2>/dev/null | cmp -s - $W/sco/r.out && n=$((n+1)) || echo "      seed $i differs"; rm -f $W/sco/g; done
[ $n = 24 ] && ok "random types in blocks" || bad "random types in blocks"
# goto and cleanup variables; arguments of inlined helpers behind assignments that may not have run.
for t in gotoclean inlassign modes generic; do gcc -O1 -w tests/hip/$t.c -o $W/$t.gcc
  for fl in "" -O0; do rm -f $W/$t.x; $R 60 $G $fl -w tests/hip/$t.c -o $W/$t.x >/dev/null 2>&1; $W/$t.x 2>/dev/null | cmp -s - <($W/$t.gcc) && ok "$t [$fl]" || bad "$t [$fl]"; done; done
# _Generic: random selections. Modes gpucc has no type for are refused; long double is announced, -w keeps quiet.
n=0; rm -rf $W/gen; mkdir -p $W/gen/o; for i in $(seq 1 20); do python3 tests/hip/fuzz_generic.py $i > $W/gen/s$i.c; done; ls $W/gen/s*.c | xargs -n 10 $R 120 $G -w --outdir $W/gen/o >/dev/null 2>&1
for i in $(seq 1 20); do gcc -w -O1 $W/gen/s$i.c -o $W/gen/r && gcc $W/gen/o/s$i.o -o $W/gen/g 2>/dev/null && $W/gen/r > $W/gen/r.out && timeout 60 $W/gen/g 2>/dev/null | cmp -s - $W/gen/r.out && n=$((n+1)) || echo "      seed $i differs"; rm -f $W/gen/g; done
[ $n = 20 ] && ok "random _Generic selections" || bad "random _Generic selections"
n=0; for m in "float a M(TF);" "float a M(XF);" "int a M(V4SI);" "int a M(SF);" "struct s { float a M(__HF__); } x;" "int f(void) { int a M(XX) = 1; return a; }"; do printf '#define M(x) __attribute__((mode(x)))\n%s\n' "$m" > $W/mode.c; $R 60 $G -c $W/mode.c -o $W/mode.o >/dev/null 2>&1 || n=$((n+1)); done
# ... where something needs the type; only naming it is no error (glibc's headers do that for a compiler that says it is gcc 4)
m0='#define V __attribute__((vector_size(64)))
typedef int v4 V; typedef _Complex float cf __attribute__((mode(TC))); extern v4 ev; v4 pf(v4); typedef v4 va[4]; static inline v4 un(v4 a) { return a; } int ptr(v4 *p) { return p != 0; }'
{ printf '#define _GNU_SOURCE\n'; for h in math stdlib complex stdio pthread sys/types netdb wchar fenv; do echo "#include <$h.h>"; done; echo 'int g(int a) { return a; }'; } > $W/hd.c; k=0
for d in "" "-D__GNUC__=4 -D__GNUC_MINOR__=8" "-D__GNUC__=5" "-D__GNUC__=6" "-D__GNUC__=7" "-D__GNUC__=13" "-D__clang__"; do $R 60 $G $d -c $W/hd.c -o $W/hd.o >/dev/null 2>&1 && k=$((k+1)); done
echo "$m0" > $W/vt.c; $R 60 $G -c $W/vt.c -o $W/vt.o >/dev/null 2>&1 && k=$((k+1))
for c in "v4 x;" "struct T { int a; v4 x; };" "int g(v4 x) { return 0; }" "int g(void) { v4 x; return 0; }"; do printf '%s\n%s\n' "$m0" "$c" > $W/vt.c; $R 60 $G -c $W/vt.c -o $W/vt.o 2>&1 | grep -q "unsupported ('x')" && k=$((k+1)); done
for c in "int g(void) { return sizeof(v4); }" "void g(v4 *p) { *p = *p; }" "void g(v4 *p) { pf(*p); }" "int g(void) { return ((int *)&ev)[0] + (int)ev; }"; do printf '%s\n%s\n' "$m0" "$c" > $W/vt.c; $R 60 $G -c $W/vt.c -o $W/vt.o 2>&1 | grep -q "unsupported" && k=$((k+1)); done
[ $k = 16 ] && ok "types gpucc does not have: an error only where they are used" || bad "types gpucc does not have: an error only where they are used ($k of 16)"
[ $n = 6 ] && ok "modes without a type here: refused" || bad "modes without a type here: refused ($n of 6)"
echo 'long double f(long double a) { return a * 1.5L; }' > $W/ld.c; printf '#include <math.h>\n#include <stdlib.h>\nint g(int a) { return a + 1; }\n' > $W/ld0.c
# -E, dependencies for make, __FILE__, assembler sources (docs/real-projects.md)
tests/hip/deps.sh $G > $W/deps.log 2>&1 && ok "-E, -MD, __FILE__, x.S: $(grep -c '^ok' $W/deps.log) checks" || { bad "-E, -MD, __FILE__, x.S"; grep -A4 FAIL $W/deps.log | head -20; }
# _Float128 is computed in double precision and says so; long double is exact (docs/longdouble.md) and says nothing
echo 'long double f(long double a) { return a * 1.5L; }' > $W/ld.c; echo '_Float128 f(_Float128 a) { return a * 1.5; }' > $W/fq.c; printf '#include <math.h>\n#include <stdlib.h>\nint g(int a) { return a + 1; }\n' > $W/ld0.c
dp() { $R 60 $G "$@" -o $W/ld.o 2>&1 | grep -c 'double precision'; }
[ "$(dp -c $W/fq.c)" = 1 ] && [ "$(dp -w -c $W/fq.c)" = 0 ] && [ "$(dp -c $W/ld.c)" = 0 ] && [ "$(dp -c $W/ld0.c)" = 0 ] && ok "_Float128: a warning, long double: none" || bad "_Float128: a warning, long double: none"
# Shared libraries (docs/shared-libraries.md)
GPUCC=$G tests/hip/pielink.sh $W > $W/pielink.log 2>&1 && ok "$(tail -1 $W/pielink.log)" || { bad "pielink"; head -6 $W/pielink.log; }
tests/hip/pic.sh $G > $W/pic.log 2>&1 && ok "shared libraries: $(grep -c '^ok' $W/pic.log) checks" || { bad "shared libraries"; grep -A4 FAIL $W/pic.log | head -20; }
# Declarations in code that is not reached, in scope behind the next label; in one of them a function that does not exist.
gcc -O1 -w tests/hip/deaddecl.c -o $W/deaddecl.gcc
for fl in "" -O0; do rm -f $W/deaddecl.x; $R 60 $G $fl -w tests/hip/deaddecl.c -o $W/deaddecl.x >/dev/null 2>&1; $W/deaddecl.x 2>/dev/null | cmp -s - <($W/deaddecl.gcc) && ok "declarations in unreachable code [$fl]" || bad "declarations in unreachable code [$fl]"; done
gcc -O1 -w tests/hip/jtabline.c -o $W/jtabline.gcc
for v in "jtabline:A=1" "jtabline:GPUCC_LOOP_ALIGN=0" "jtabline:GPUCC_LOOP_ALIGN=64" "jtabline:GPUCC_OPT2=0" "jtabline:GPUCC_RANGES=2" "jtabline:GPUCC_NO_COLD_LAYOUT=1" \
         "jtabline:GPUCC_TARGET=generic,func_align=64" "jtabline:GPUCC_FUNC_PAD=5" "jtabline:F=-fno-ptr32" "switch:A=1" "cgoto:A=1" "expect:A=1" "coldmix:A=1" "constswitch:A=1" "loopopt:A=1" "switch:GPUCC_OPT2=0" \
         "jtabline:GPUCC_JTAB_LINE=2" "jtabline:GPUCC_JTAB_LINE=2 GPUCC_LOOP_ALIGN=0" "jtabline:GPUCC_JTAB_LINE=2 GPUCC_RANGES=2" "jtabline:GPUCC_JTAB_LINE=2 GPUCC_FUNC_PAD=5" "switch:GPUCC_JTAB_LINE=2" "cgoto:GPUCC_JTAB_LINE=2" \
         "coldmix:GPUCC_JTAB_LINE=2" "loopopt:GPUCC_JTAB_LINE=2"; do
  t=${v%%:*}; e=${v#*:}; fl=; [ "${e%%=*}" = F ] && fl=${e#F=}
  rm -f $W/$t.jl; env GPUCC_JTAB_LINE=1 $e $R 60 $G $fl tests/hip/$t.c -lm -o $W/$t.jl >/dev/null 2>&1
  [ -x $W/$t.jl ] && [ "$($W/$t.gcc)" = "$($W/$t.jl)" ] && python3 scripts/placement/check_lines.py $W/$t.jl > $W/jl.log && ok "jump tables in one line: $t [$e], $(sed 's/.*tables, //' $W/jl.log)" || { bad "jump tables in one line: $t [$e]"; cat $W/jl.log; }
done
# Loads that do not change in a loop (tests/hip/invload.c: what moves, and the look-alikes that stay), with small pointers and without; and that they do
# move: fewer instructions than with the stage off.
gcc -O1 -w tests/hip/invload.c -o $W/invload.gcc -lm
for v in "-fno-ptr32" "-DSMALL" "-DSMALL -fptr32" "-fno-strict-aliasing" "GPUCC_INVLOAD=0 -fno-ptr32" "GPUCC_VREGS=1 -fno-ptr32" "GPUCC_VREGS=1 -DSMALL -fptr32" "GPUCC_OPT2B=-0x10000 -fno-ptr32"; do
  e=A=1; fl=$v; case $v in GPUCC*) e=${v%% *}; fl=${v#* };; esac
  rm -f $W/invload.x; env $e $R 60 $G $fl -w tests/hip/invload.c -lm -o $W/invload.x >/dev/null 2>&1
  [ -x $W/invload.x ] && [ "$($W/invload.gcc)" = "$($W/invload.x)" ] && ok "invload [$v]" || bad "invload [$v]"
done
# Floating-point arithmetic on constants (tests/hip/fpfold.c compares it with the same arithmetic on volatile objects), and in the object: a function of constants
# has no arithmetic left, a division by a power of two is a multiplication, and -frounding-math leaves both.
for v in "A=1" "GPUCC_FPFOLD=0" "GPUCC_VREGS=0" "GPUCC_TARGET=generic" "F=-frounding-math"; do
  fl=; [ "${v%%=*}" = F ] && fl=${v#F=}
  rm -f $W/fpfold.x; env $v $R 60 $G $fl -w tests/hip/fpfold.c -lm -o $W/fpfold.x >/dev/null 2>&1; m=$([ -x $W/fpfold.x ] && $W/fpfold.x | tail -1); [[ "$m" == *", 0 different" ]] && ok "fpfold [$v]: $m" || bad "fpfold [$v]: $m"
done
echo 'double f(void) { return (1.0 + 2.0) * 0.1 - 3.0 / 7.0; } double g(double x) { return x / 4.0; }' > $W/fpo.c; for v in "" -frounding-math; do rm -f $W/fpo$v.o; $R 60 $G $v -c $W/fpo.c -o $W/fpo$v.o >/dev/null 2>&1; done
n() { objdump -d --no-show-raw-insn $1 2>/dev/null | grep -cE "$2"; }
[ "$(n $W/fpo.o '(add|sub|div)sd ')" = 0 ] && [ "$(n $W/fpo.o 'mulsd ')" = 1 ] && [ "$(n $W/fpo-frounding-math.o 'divsd ')" = 2 ] && ok "fpfold: in the object" || bad "fpfold: in the object"
# Arguments passed in memory used where the caller put them (tests/hip/structarg.c, tests/hip/fuzz_args.py), also with one half of the program by gcc; and
# in the object: a function that reads three members of a 64-byte argument stores nothing into its frame.
gcc -O1 -w tests/hip/structarg.c -o $W/structarg.gcc; $W/structarg.gcc > $W/structarg.ref
for v in A=1 GPUCC_ARGHOME=0 GPUCC_VREGS=0 GPUCC_VREGS=1 GPUCC_OPT2=0 GPUCC_RANGES=0; do
  rm -f $W/structarg.x; env $v $R 60 $G -w tests/hip/structarg.c -o $W/structarg.x >/dev/null 2>&1; $W/structarg.x 2>/dev/null | cmp -s - $W/structarg.ref && ok "structarg [$v]" || bad "structarg [$v]"
done
for h in 1 2; do gcc -O2 -w -DHALF=$h -c tests/hip/structarg.c -o $W/sag$h.o; rm -f $W/sax$h.o; $R 60 $G -w -DHALF=$h -c tests/hip/structarg.c -o $W/sax$h.o >/dev/null 2>&1; done
gcc $W/sag1.o $W/sax2.o -o $W/sam1 2>/dev/null && gcc $W/sax1.o $W/sag2.o -o $W/sam2 2>/dev/null && $W/sam1 | cmp -s - $W/structarg.ref && $W/sam2 | cmp -s - $W/structarg.ref && ok "structarg, half by gcc" || bad "structarg, half by gcc"
echo 'typedef struct { long k; double p[3], a, v[3]; } H; double f(const double *q, H h) { double x = q[0] - h.p[0], y = q[1] - h.p[1], z = q[2] - h.p[2]; return x * x + y * y + z * z; }' > $W/sah.c
rm -f $W/sah.o; $R 60 $G -c $W/sah.c -o $W/sah.o >/dev/null 2>&1; [ -s $W/sah.o ] && ! objdump -d --no-show-raw-insn $W/sah.o | grep -qE ',-0x[0-9a-f]+\(%r[bs]p\)' && ok "structarg: no copy in the frame" || bad "structarg: no copy in the frame"
for s in 1 2; do python3 tests/hip/fuzz_args.py $s > $W/fargs$s.c; gcc -O1 -w -ffp-contract=off $W/fargs$s.c -o $W/fargs.g -lm; rm -f $W/fargs.x; $R 60 $G $W/fargs$s.c -lm -o $W/fargs.x >/dev/null 2>&1
  [ -x $W/fargs.x ] && [ "$($W/fargs.g)" = "$($W/fargs.x)" ] && ok "fuzz_args $s" || bad "fuzz_args $s"; done
# A copy of 8 bytes read in parts is made in halves (tests/hip/splitcopy.c; the program itself is in the list above): nothing of it is left in the frame
for v in "A=1:0" "GPUCC_SPLITCOPY=0:1"; do rm -f $W/splc.x; env ${v%:*} $R 60 $G -w tests/hip/splitcopy.c -o $W/splc.x >/dev/null 2>&1; k=$(objdump -d $W/splc.x 2>/dev/null | awk '/<half>:/,/^$/' | grep -c '(%rsp)\|(%rbp)')
  [ "$k" = 0 ] && k=0 || k=1; [ "$k" = "${v##*:}" ] && ok "splitcopy: in the object [${v%:*}]" || bad "splitcopy: in the object [${v%:*}] $k"; done
# Values computed again in the same run of code (tests/hip/blockcse.c; the program itself is in the list above): the shifts of `force` are gone
for v in "A=1:3" "GPUCC_BLOCKCSE=0:21"; do rm -f $W/bcse.x; env ${v%:*} $R 60 $G -w tests/hip/blockcse.c -o $W/bcse.x >/dev/null 2>&1; k=$(objdump -d $W/bcse.x 2>/dev/null | awk '/<force>:/,/^$/' | grep -c 'shl ')
  [ "$k" = "${v##*:}" ] && ok "blockcse: in the object [${v%:*}]" || bad "blockcse: in the object [${v%:*}] $k"; done
# Loaded values tested where they lie, extensions of extensions (tests/hip/memtest.c)
gcc -O1 -w tests/hip/memtest.c -o $W/memtest.gcc; for v in A=1 GPUCC_OPT2C=0 GPUCC_VREGS=0; do rm -f $W/memtest.x; env $v $R 60 $G -w tests/hip/memtest.c -o $W/memtest.x >/dev/null 2>&1
  [ -x $W/memtest.x ] && [ "$($W/memtest.gcc)" = "$($W/memtest.x)" ] && [ "$(objdump -d $W/memtest.x | grep -cE 'testb .*\(')" -ge 25 ] && ok "memtest [$v]" || bad "memtest [$v]"; done
# Loops that look for an element, 32 bytes at a time (tests/hip/search.c, tests/hip/fuzz_search.py): every element type and compare, no memory behind the
# element or the bound; and in the object vector code with the switch on, none without it, for a target without AVX2, or without the register redesign (no places for new code).
gcc -O1 -w tests/hip/search.c -o $W/search.gcc; $W/search.gcc > $W/search.ref
for v in "A=1:1" "GPUCC_SEARCH=0:0" "GPUCC_VREGS=0:0" "GPUCC_OPT2_BIG=300:1" "GPUCC_TARGET=generic:0"; do
  rm -f $W/search.x; env ${v%:*} $R 60 $G -w tests/hip/search.c -o $W/search.x >/dev/null 2>&1; k=$(objdump -d $W/search.x 2>/dev/null | grep -c vpmovmskb); [ "$k" -gt 0 ] && k=1
  $W/search.x 2>/dev/null | cmp -s - $W/search.ref && [ "$k" = "${v##*:}" ] && ok "search [${v%:*}]" || bad "search [${v%:*}]"
done
for s in 1 2; do python3 tests/hip/fuzz_search.py $s > $W/fsrch$s.c; gcc -O1 -w -ffp-contract=off $W/fsrch$s.c -o $W/fsrch.g; rm -f $W/fsrch.x; $R 60 $G -w $W/fsrch$s.c -o $W/fsrch.x >/dev/null 2>&1
  [ -x $W/fsrch.x ] && [ "$($W/fsrch.g)" = "$($W/fsrch.x)" ] && ok "fuzz_search $s" || bad "fuzz_search $s"; done
# Smallest / largest floating-point value with its place, without a branch (tests/hip/fmin.c): the source's answer for NaNs, both zeros and ties, and in
# the object the twelve searches that may lose their branch, and no other.
gcc -O1 -w tests/hip/fmin.c -o $W/fmin.gcc -lm
for v in "GPUCC_VECTORIZE=0:12" "GPUCC_FMIN=0:0" "GPUCC_TARGET=generic:12" "A=1:14" "GPUCC_XSLOT=0:14"; do
  rm -f $W/fmin.x; env ${v%:*} $R 60 $G -w tests/hip/fmin.c -lm -o $W/fmin.x >/dev/null 2>&1
  [ -x $W/fmin.x ] && [ "$($W/fmin.gcc)" = "$($W/fmin.x)" ] && [ "$(objdump -d $W/fmin.x | grep -cE '(min|max)s[sd] ')" = "${v##*:}" ] && ok "fmin [${v%:*}]" || bad "fmin [${v%:*}]"
done
# A choice by one bit of data (tests/hip/bitsel.c): the same answers with and without, and only the functions that should lose their branch lose it.
gcc -O1 -w tests/hip/bitsel.c -o $W/bitsel.gcc; $W/bitsel.gcc > $W/bitsel.ref
for v in "GPUCC_BITSEL=0:0 0 0 0" "A=1:1 2 0 0"; do
  rm -f $W/bitsel.x; env ${v%%:*} $R 60 $G -w tests/hip/bitsel.c -o $W/bitsel.x >/dev/null 2>&1; $W/bitsel.x 2>/dev/null | cmp -s - $W/bitsel.ref; r=$?
  k=""; for f in heap_walk sum_bit counter shared; do k="$k $(objdump -d $W/bitsel.x 2>/dev/null | awk "/<$f>:/,/^\$/" | grep -c cmov)"; done
  [ $r = 0 ] && [ "$k" = " ${v#*:}" ] && ok "bitsel [${v%%:*}]" || bad "bitsel [${v%%:*}]$k"
done
for s in 1 2 3; do python3 tests/hip/fuzz_bitsel.py $s > $W/fbs$s.c; gcc -O1 -w $W/fbs$s.c -o $W/fbs.g; rm -f $W/fbs.x; $R 60 $G -w $W/fbs$s.c -o $W/fbs.x >/dev/null 2>&1
  [ -x $W/fbs.x ] && [ "$($W/fbs.g)" = "$($W/fbs.x)" ] && ok "fuzz_bitsel $s" || bad "fuzz_bitsel $s"; done
# The sign extension of an `int` where it is made instead of at every use (tests/hip/sxdef.c): the same answers, and fewer of them in `decode` and `args`.
gcc -O1 -w tests/hip/sxdef.c -o $W/sxdef.gcc; $W/sxdef.gcc > $W/sxdef.ref
for v in 0 1; do rm -f $W/sxdef.$v; GPUCC_SXDEF=$v GPUCC_O2_CHECK=1 $R 60 $G -w tests/hip/sxdef.c -o $W/sxdef.$v >/dev/null 2>&1; $W/sxdef.$v 2>/dev/null | cmp -s - $W/sxdef.ref && ok "sxdef [$v]" || bad "sxdef [$v]"; done
k=""; for v in 0 1; do k="$k $(objdump -d $W/sxdef.$v 2>/dev/null | awk '/<(decode|args)>:/,/^$/' | grep -c 'movslq %')"; done; set -- $k
[ "${2:-99}" -lt "${1:-0}" ] && ok "sxdef:$k extensions" || bad "sxdef:$k extensions"
for s in 1 2 3; do python3 tests/hip/fuzz_widen.py $s 80 > $W/fwd$s.c; gcc -O1 -w -fwrapv $W/fwd$s.c -o $W/fwd.g; rm -f $W/fwd.x; $R 60 $G -w $W/fwd$s.c -o $W/fwd.x >/dev/null 2>&1
  [ -x $W/fwd.x ] && [ "$($W/fwd.g)" = "$($W/fwd.x)" ] && ok "fuzz_widen $s" || bad "fuzz_widen $s"; done
for s in 1 2 3; do python3 tests/hip/fuzz_sxdef.py $s > $W/fsx$s.c; gcc -O1 -w -fwrapv $W/fsx$s.c -o $W/fsx.g; rm -f $W/fsx.x; $R 60 $G -w $W/fsx$s.c -o $W/fsx.x >/dev/null 2>&1
  [ -x $W/fsx.x ] && [ "$($W/fsx.g)" = "$($W/fsx.x)" ] && ok "fuzz_sxdef $s" || bad "fuzz_sxdef $s"; done
gcc -O1 -w tests/hip/icount.c -o $W/icount; python3 -c 'print("#include <stdlib.h>\ntypedef struct { int a; double **me; } M;\n__attribute__((noinline)) double f(M *a, M *b, int n) { double s = 0; for (int j = 0; j < n; j++) { b->me[1][j] = a->me[0][j]; s += b->me[1][j]; } return s; }\nint main(void) { double x[999] = {0}, y[999], *r[2] = {x, y}; M m = {0, r}; double s = 0; for (int k = 0; k < 2000; k++) s += f(&m, &m, 999); return s != 0; }")' > $W/il2.c
for v in 0 1; do GPUCC_INVLOAD=$v $R 60 $G $W/il2.c -o $W/il2.$v >/dev/null 2>&1; done; a=$($W/icount $W/il2.0 2>&1 | tail -1); b=$($W/icount $W/il2.1 2>&1 | tail -1)
[ "${b:-0}" -gt 0 ] && [ $((b * 10)) -lt $((a * 8)) ] && ok "invload: $a -> $b instructions" || bad "invload: $a -> $b instructions"
for s in 1 2 3; do python3 tests/hip/fuzz_loops.py $s > $W/floops$s.c; gcc -O1 -w -ffp-contract=off $W/floops$s.c -o $W/floops.g -lm; rm -f $W/floops.x; $R 60 $G $W/floops$s.c -lm -o $W/floops.x >/dev/null 2>&1
  [ -x $W/floops.x ] && [ "$($W/floops.g)" = "$($W/floops.x)" ] && ok "fuzz_loops $s" || bad "fuzz_loops $s"; done
for s in 1 2 3 4; do python3 tests/hip/fuzz_shrink.py $s > $W/fsh$s.c; gcc -O1 -w $W/fsh$s.c -o $W/fsh.g; rm -f $W/fsh.x; $R 60 $G -w $W/fsh$s.c -o $W/fsh.x >/dev/null 2>&1
  [ -x $W/fsh.x ] && [ "$($W/fsh.g)" = "$($W/fsh.x)" ] && ok "fuzz_shrink $s" || bad "fuzz_shrink $s"; done
for s in 1 2 3; do python3 tests/hip/fuzz_globmem.py $s > $W/fgm$s.c; gcc -O1 -w -DNO_ALIAS $W/fgm$s.c -o $W/fgm.g; rm -f $W/fgm.x; GPUCC_GLOBSLOT=$((s & 1)) GPUCC_O2_CHECK=1 $R 60 $G -w $W/fgm$s.c -o $W/fgm.x >/dev/null 2>&1
  [ -x $W/fgm.x ] && [ "$($W/fgm.g)" = "$($W/fgm.x)" ] && ok "fuzz_globmem $s" || bad "fuzz_globmem $s"; done
# __builtin_expect and the inlining attributes, looked at in the object: in f1 of tests/hip/expect.c the
# unlikely arm (the call) lies behind the ret; `use` of tests/hip/attrs.c calls the noinline and cold
# functions and does not call the plain one.
$R 60 $G -c tests/hip/expect.c -o $W/expect.o >/dev/null 2>&1; $R 60 $G -c tests/hip/attrs.c -o $W/attrs.o >/dev/null 2>&1
objdump -d --no-show-raw-insn $W/expect.o 2>/dev/null | awk '/<f1>:$/ {on = 1; next} on && /^$/ {exit} on && /\tret/ && !r {r = NR} on && /\tcall/ {c = NR} END {exit !(r && c && c > r)}' && ok "expect: unlikely arm behind the ret" || bad "expect: unlikely arm behind the ret"
objdump -dr --no-show-raw-insn $W/attrs.o 2>/dev/null | awk '/<use>:$/ {on = 1; next} on && /^$/ {exit} on' > $W/attrs.use
grep -q small_ni $W/attrs.use && grep -q small_cold $W/attrs.use && grep -q small_ni2 $W/attrs.use && ! grep -q small_plain $W/attrs.use && ! grep -q cnt_ai $W/attrs.use && ok "attrs: noinline, cold, always_inline" || bad "attrs: noinline, cold, always_inline"
# File-scope const integers defined in a header and used in 18 files of one compile (from 16 files on the
# header is compiled once and its state copied: the values must come out of the copied data too), with
# the header snapshot and without it.
mkdir -p $W/cgh; printf 'static const unsigned KA = 1000003u; static const long KB = -99; static const unsigned char KC = 250;\nint fa(int), fb(int), ff(int, int);\n' > $W/cgh/k.h
printf '#include "k.h"\nstatic const int own = 11;\nint fa(int x) { return (int)(x * KA) + (int)KB + KC + own; }\n' > $W/cgh/a.c
printf '#include <stdio.h>\n#include "k.h"\nstatic const int own = 22;\nint fb(int x) { return (int)(x %% KA) - (int)KB * KC - own; }\nint main(void) { printf("%%d %%d %%d\\n", fa(12345), fb(987654321), ff(7, 16)); return 0; }\n' > $W/cgh/b.c
for i in 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do printf '#include "k.h"\nstatic const short own = %d;\nint f%d(int x) { return (int)(x * KA / KC) + (int)KB %% own + own; }\n' $((i * 37 + 3)) $i > $W/cgh/f$i.c; done
printf '#include "k.h"\n%s\nint ff(int x, int n) { int t = 0; %s return t; }\n' "$(for i in 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do printf 'int f%d(int); ' $i; done)" "$(for i in 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do printf 'if (n > %d) t += f%d(x + t); ' $i $i; done)" > $W/cgh/ff.c
gcc -O1 -w $W/cgh/*.c -o $W/cgh/ref
for v in "CGFIX_HDR=snapshot" "GPUCC_NO_PCH=1"; do
  rm -rf $W/cgh/o; mkdir -p $W/cgh/o; (cd $W/cgh && env $v $R 120 $G --outdir o *.c >/dev/null 2>&1); gcc $W/cgh/o/*.o -o $W/cgh/exe 2>/dev/null
  [ -x $W/cgh/exe ] && [ "$($W/cgh/ref)" = "$($W/cgh/exe)" ] && ok "constglob: 18 files, one header [$v]" || bad "constglob: 18 files, one header [$v]"; rm -f $W/cgh/exe
done
# The inlining edge cases again with every eligible body inlined (loops and large bodies too), and with inlining off.
for v in "GPUCC_INLINE_LOOPS=1 GPUCC_INLINE_MAX_TOKS=2048" "GPUCC_INLINE_SMALL=0"; do
  rm -f $W/inline.v; env $v $R 120 $G tests/hip/inline.c -o $W/inline.v >/dev/null 2>&1
  [ -x $W/inline.v ] && [ "$($W/inline.gcc)" = "$($W/inline.v)" ] && ok "inline [$v]" || bad "inline [$v]"
done
# A last call of the function itself (and its look-alikes), as jumps and as calls
gcc -w -O2 -fwrapv tests/hip/tailloop.c -o $W/tailloop.gcc
for v in "GPUCC_FE_OFF=0" "GPUCC_INLINE_LOOPS=1" "GPUCC_INLINE_SMALL=0"; do
  rm -f $W/tailloop.v; sed "$([ "$v" = GPUCC_INLINE_SMALL=0 ] && echo 's/down(100000000)/down(1000)/')" tests/hip/tailloop.c > $W/tailloop.c; env $v $R 120 $G $W/tailloop.c -o $W/tailloop.v >/dev/null 2>&1
  [ -x $W/tailloop.v ] && [ "$($W/tailloop.gcc)" = "$($W/tailloop.v)" ] && ok "tailloop [$v]" || bad "tailloop [$v]"
done
# The stages that lay out the frame (tests/hip/stages.c: temporaries, address slots, hoisted values), with
# each of them and then the frame-slot stage switched off, with the second mask cleared, with the
# driver stopped after two rounds, with every frame kept and with the callee-saved trim off (the frame
# removal counts the saved registers); the flag tests (tests/hip/mayflags.c) with either source of
# "flags still in place" switched off.
for v in "stages:GPUCC_OPT2=0xFFFBFFFF" "stages:GPUCC_OPT2B=-0x8" "stages:GPUCC_OPT2=0xFFEFFFFF" "stages:GPUCC_OPT2=0xFF9FFFFF" \
         "stages:GPUCC_OPT2=0xFFFFEFFF" "stages:GPUCC_OPT2B=0" "stages:GPUCC_OPT2_ROUNDS=2" \
         "stages:GPUCC_OPT2=0xFDFFFFFF" "stages:GPUCC_OPT2B=-0x10" "leaf:GPUCC_OPT2B=-0x10" "leaf:GPUCC_OPT2=0xFFFBFFFF" \
         "loopopt:GPUCC_OPT2B=-0x40" "hoist:GPUCC_OPT2B=-0x40" "cgoto:GPUCC_OPT2B=-0x40" \
         "coldmix:GPUCC_NO_COLD_LAYOUT=1" "coldmix:GPUCC_OPT2=0" "coldmix:GPUCC_TARGET=generic" "coldmix:GPUCC_VECTORIZE=1" \
         "coldmix:GPUCC_TARGET=znver4,loop_align=64,loop_align_max_pad=63" "expect:GPUCC_TARGET=generic" "byteload:GPUCC_TARGET=generic" "byteload:GPUCC_OPT2B=-0x20" \
         "ptrstep:GPUCC_OPT2B=-0x1000000" "ptrstep:GPUCC_OPT2B=-0x7F00" "ptrstep:GPUCC_OPT2=0" "byteload:GPUCC_OPT2=0" "byteload:GPUCC_INLINE_SMALL=0" \
         "expect:GPUCC_NO_COLD_LAYOUT=1" "expect:GPUCC_OPT2=0" "expect:GPUCC_LOOP_ALIGN=32" "expect:GPUCC_INLINE_SMALL=0" "attrs:GPUCC_OPT2=0" \
         "constglob:GPUCC_OPT2=0" "constglob:GPUCC_INLINE_SMALL=0" "countdown:GPUCC_OPT2=0" "countdown:GPUCC_INLINE_SMALL=0" "countdown:GPUCC_OPT2=0xFFFFFFDF" \
         "mayflags:GPUCC_OPT2=0xBFFFFFFF" "mayflags:GPUCC_OPT2=0xFFFDFFFF" \
         "combine:GPUCC_TARGET=generic" "combine:GPUCC_TARGET=znver4,cmov_max_ops=1" "combine:GPUCC_TARGET=znver4,cmov_max_ops=0" "combine:GPUCC_OPT2B=-0x80" "combine:GPUCC_OPT2B=-0x100" "combine:GPUCC_OPT2B=-0x200" "combine:GPUCC_OPT2B=-0x400" "combine:GPUCC_OPT2B=-0x800" \
         "combine:GPUCC_OPT2B=-0x1000" "combine:GPUCC_OPT2B=-0x2000" "combine:GPUCC_OPT2B=-0x4000" "combine:GPUCC_OPT2B=-0x7F00" "tidy:GPUCC_OPT2B=-0x7F00" "stages:GPUCC_OPT2B=-0x7F00" \
         "latefold2:GPUCC_LATE2=0" "latefold2:GPUCC_TARGET=generic" "latefold:GPUCC_OPT2C=0" "latefold:GPUCC_OPT2C=+0x400" "latefold:GPUCC_OPT2C=-0x1" "latefold:GPUCC_OPT2C=-0x2" "latefold:GPUCC_OPT2C=-0x4" "latefold:GPUCC_OPT2C=-0x8" \
         "globmem:GPUCC_GLOBMEM=0" "globslot:GPUCC_GLOBSLOT=0" "globmem:GPUCC_GLOBSLOT=0" "xaddr:GPUCC_XADDR=1" "shrink:GPUCC_SHRINK=0" "blockorder:GPUCC_BLOCKORDER=0" "swcases:GPUCC_BLOCKORDER=1" "swcases:GPUCC_OPT2_BIG=100" "blockorder:GPUCC_OPT2_BIG=100" "shrink:GPUCC_OPT2_BIG=100" "shrink:GPUCC_INLINE_SMALL=0" "globmem:GPUCC_RIPMEM=0" "latefold:GPUCC_OPT2C=-0x20" "latefold:GPUCC_OPT2C=-0x240" "latefold:GPUCC_OPT2C=-0x800" "latefold:GPUCC_OPT2C=-0x2000" "latefold:GPUCC_OPT2B=-0x7F00" \
         "latefold:GPUCC_TARGET=generic" "latefold:GPUCC_OPT2_BIG=100" "latefold:GPUCC_INLINE_SMALL=0" "combine:GPUCC_OPT2C=0" \
         "splitslot:GPUCC_OPT2B=-0x8000" "splitslot:GPUCC_OPT2B=-0x8" "splitslot:GPUCC_OPT2B=-0x10000" "splitslot:GPUCC_OPT2=0" "splitslot:GPUCC_INLINE_SMALL=0" "stages:GPUCC_OPT2B=-0x8000" "slots:GPUCC_OPT2B=-0x8000" \
         "ranges:GPUCC_RANGES=0" "ranges:GPUCC_RANGES=1" "ranges:GPUCC_OPT2_BIG=100" "ranges:GPUCC_OPT2B=-0x10000" "ranges:GPUCC_OPT2=0" "splitslot:GPUCC_RANGES=0" "slots:GPUCC_RANGES=0" "shiftimm:GPUCC_OPT2C=-0x20" "shiftimm:GPUCC_OPT2C=0" "shiftimm:GPUCC_TARGET=generic" "constswitch:GPUCC_OPT2=0" "constswitch:GPUCC_INLINE_SMALL=0" "frontexpr:GPUCC_OPT2=0" "frontexpr:GPUCC_INLINE_SMALL=0" "inlsem:GPUCC_OPT2=0" "inlsem:GPUCC_INLINE_SMALL=0" "inlsem:GPUCC_FE_OFF=1" "widestr:GPUCC_OPT2=0" "overflow:GPUCC_OPT2=0" "overflow:GPUCC_INLINE_SMALL=0" "sizeofexpr:GPUCC_OPT2=0" "inlsem:GPUCC_INLINE_MAX_TOKS=2048" "constcall:GPUCC_FE_OFF=8" "constcall:GPUCC_OPT2=0" "constcall:GPUCC_INLINE_SMALL=0" "loopmem:GPUCC_LOOPMEM=0" "loopmem:GPUCC_OPT2=0" "loopmem:GPUCC_OPT2B=-0x10000" "loopmem:GPUCC_OPT2_BIG=100" "loopmem:GPUCC_INLINE_SMALL=0" "loopmem:GPUCC_RANGES=2" "unroll:GPUCC_FE_OFF=4" "unroll:GPUCC_OPT2=0" "unroll:GPUCC_INLINE_SMALL=0" "wideidx:GPUCC_FE_OFF=16" "wideidx:GPUCC_OPT2=0" "wideidx:GPUCC_INLINE_SMALL=0" "litinit:GPUCC_OPT2=0" "int128:GPUCC_OPT2=0" "int128:GPUCC_INLINE_SMALL=0"; do
  t=${v%%:*}; rm -f $W/$t.v; env ${v#*:} $R 60 $G tests/hip/$t.c -lm -o $W/$t.v >/dev/null 2>&1
  [ -x $W/$t.v ] && [ "$($W/$t.gcc)" = "$($W/$t.v)" ] && ok "$t [${v#*:}]" || bad "$t [${v#*:}]"
done
# The late folds through the text emitter and `as` (a file with top-level asm).
(echo '__asm__(".globl gpucc_asm_marker\n.set gpucc_asm_marker, 1");'; cat tests/hip/latefold.c) > $W/latefold_as.c; $R 60 $G $W/latefold_as.c -o $W/latefold_as.v >/dev/null 2>&1
[ -x $W/latefold_as.v ] && [ "$($W/latefold.gcc)" = "$($W/latefold_as.v)" ] && ok "latefold, text emitter" || bad "latefold, text emitter"
# (the combiner test of tests/hip/combine.c with each of its parts switched off, then all of them)
# Front-end facts and remembered memory (docs/facts.md). tests/hip/memfacts.c as by default, with rule R3
# and the fact weights on as well, with every switch on (the stage then only looks at loops), with each
# part of the stage off (parking, dead stores, joins, frame slots, the shifted pass), with the cold
# weights off, with the stage off, with the facts not read, not recorded, and without type-based facts; type punning through pointers under
# -fno-strict-aliasing (memfacts_nsa.c, gcc built the same way); volatile accesses counted in the
# object code (memfacts_vol.c); and -mcmodel=kernel implies -fno-strict-aliasing (same code).
gcc -O1 -w tests/hip/memfacts.c -o $W/memfacts.gcc; gcc -O1 -w -fno-strict-aliasing tests/hip/memfacts_nsa.c -o $W/memfacts_nsa.gcc
for v in "A=1" "GPUCC_OPT2B=+0x2200000" "GPUCC_OPT2B=+0xA200000" "GPUCC_OPT2B=-0x40000" "GPUCC_OPT2B=-0x80000" "GPUCC_OPT2B=-0x100000" \
         "GPUCC_OPT2B=-0x400000" "GPUCC_OPT2B=-0x800000" "GPUCC_OPT2B=-0x4000000" "GPUCC_OPT2B=-0x20000" "GPUCC_OPT2B=-0x10000" \
         "GPUCC_OPT2B=-0x7F00" "GPUCC_FACTS=0" "F=-fno-strict-aliasing" "GPUCC_OPT2_ROUNDS=3" "GPUCC_INLINE_SMALL=0"; do
  fl=; [ "${v%%=*}" = F ] && fl=${v#F=}
  rm -f $W/memfacts.v; env $v $R 60 $G $fl tests/hip/memfacts.c -o $W/memfacts.v >/dev/null 2>&1
  [ -x $W/memfacts.v ] && [ "$($W/memfacts.gcc)" = "$($W/memfacts.v)" ] && ok "memfacts [$v]" || bad "memfacts [$v]"
done
$R 60 $G -fno-strict-aliasing tests/hip/memfacts_nsa.c -o $W/memfacts_nsa.gpu >/dev/null 2>&1
[ -x $W/memfacts_nsa.gpu ] && [ "$($W/memfacts_nsa.gcc)" = "$($W/memfacts_nsa.gpu)" ] && ok "memfacts_nsa" || bad "memfacts_nsa"
$R 60 $G -c tests/hip/memfacts_vol.c -o $W/memfacts_vol.o >/dev/null 2>&1
[ -s $W/memfacts_vol.o ] && python3 tests/hip/memfacts_vol.py $W/memfacts_vol.o > $W/memfacts_vol.log 2>&1 && ok "memfacts_vol" || { bad "memfacts_vol"; cat $W/memfacts_vol.log 2>/dev/null; }
$R 60 $G -c -mcmodel=kernel tests/hip/memfacts_nsa.c -o $W/mf_k1.o >/dev/null 2>&1; $R 60 $G -c -mcmodel=kernel -fno-strict-aliasing tests/hip/memfacts_nsa.c -o $W/mf_k2.o >/dev/null 2>&1
$R 60 $G -c -fno-strict-aliasing tests/hip/memfacts.c -o $W/mf_n.o >/dev/null 2>&1; $R 60 $G -c tests/hip/memfacts.c -o $W/mf_s.o >/dev/null 2>&1
for o in mf_k1 mf_k2 mf_n mf_s; do objcopy -O binary --only-section=.text $W/$o.o $W/$o.text 2>/dev/null; done
[ -s $W/mf_k1.text ] && cmp -s $W/mf_k1.text $W/mf_k2.text && [ -s $W/mf_n.text ] && ! cmp -s $W/mf_n.text $W/mf_s.text && ok "memfacts: kernel code has no type-based facts" || bad "memfacts: kernel code has no type-based facts"
# Volatile locals: the loads and stores of the loops of tests/hip/vollocal.c, counted in the object code, also with
# the optimizer not reading the facts.
for v in "A=1" "GPUCC_OPT2B=-0x10000"; do
  rm -f $W/vollocal.o; env $v $R 60 $G -c tests/hip/vollocal.c -o $W/vollocal.o >/dev/null 2>&1
  [ -s $W/vollocal.o ] && python3 tests/hip/vollocal.py $W/vollocal.o && ok "volatile locals [$v]" || bad "volatile locals [$v]"
done
# Four files in a run, not all of them: with too many the front-end facts are left out (FX_MAX_ARENA_OPS in arch_d.cu) and
# the stages that need them, remembered memory and ranges, do not run.
fz4() { local t=$1; shift; ls $W/fz/s*.c | xargs -n 4 env "$@" $R $t $G --outdir $W/fz/o >/dev/null 2>&1; }
# Random programs (tests/hip/fuzz_mem.py: aliasing pointers, struct members, steps, short arms, volatile
# objects) against gcc -O0, 24 seeds per setting, compiled in one process per setting.
mkdir -p $W/fz; for i in $(seq 1 24); do python3 tests/hip/fuzz_mem.py $i > $W/fz/s$i.c; done
seq 1 24 | xargs -P 8 -I{} sh -c "gcc -O0 -w $W/fz/s{}.c -o $W/fz/r{} && timeout 30 $W/fz/r{} > $W/fz/r{}.out"
for v in "A=1" "GPUCC_RANGES=2 GPUCC_O2_CHECK=1" "GPUCC_OPT2B=+0xA200000" "GPUCC_OPT2B=-0x7F80" "GPUCC_OPT2C=+0x400" "GPUCC_TARGET=generic" "GPUCC_VECTORIZE=0" "GPUCC_OPT2_BIG=100"; do
  rm -rf $W/fz/o; mkdir -p $W/fz/o; fz4 120 $v; n=0
  for i in $(seq 1 24); do gcc $W/fz/o/s$i.o -o $W/fz/g 2>/dev/null && timeout 30 $W/fz/g 2>/dev/null | cmp -s - $W/fz/r$i.out && n=$((n+1)) || echo "      seed $i differs"; rm -f $W/fz/g; done
  [ $n = 24 ] && ok "random programs [$v]" || bad "random programs [$v]"
done
# Random programs around local aggregates whose address is taken (tests/hip/fuzz_frame.py), the same way.
rm -rf $W/fz; mkdir -p $W/fz; for i in $(seq 1 24); do python3 tests/hip/fuzz_frame.py $i > $W/fz/s$i.c; done
seq 1 24 | xargs -P 8 -I{} sh -c "gcc -O0 -w $W/fz/s{}.c -o $W/fz/r{} && timeout 30 $W/fz/r{} > $W/fz/r{}.out"
for v in "A=1" "GPUCC_OPT2B=-0x8000"; do
  rm -rf $W/fz/o; mkdir -p $W/fz/o; fz4 120 $v; n=0
  for i in $(seq 1 24); do gcc $W/fz/o/s$i.o -o $W/fz/g 2>/dev/null && timeout 30 $W/fz/g 2>/dev/null | cmp -s - $W/fz/r$i.out && n=$((n+1)) || echo "      seed $i differs"; rm -f $W/fz/g; done
  [ $n = 24 ] && ok "random frame programs [$v]" || bad "random frame programs [$v]"
done
# Registers for whole functions (GPUCC_VREGS, docs/vregs.md; on by default): C tests and random programs with the stage on and off, no function
# that fails its check, and the same stage on the host (one thread) with the same result op by op.
: > $W/vreg.stat
for vr in 1 0 "1 GPUCC_VREG_EARLY=1"; do n=0; c=0      # (the third: the stage in the place of the frame-slot stage)
for t in vregs vregsplit blockcse switch structcopy memops loopopt localtags inline slots hoist subscript localagg leaf fold2 temps narrow addrslot sret stages cgoto coldmix combine latefold splitslot vollocal ranges shiftimm inlsem; do
  c=$((c+1)); rm -f $W/$t.vr; gcc -O1 -w tests/hip/$t.c -o $W/$t.gcc -lm && env GPUCC_VREGS=$vr GPUCC_VREGS_STAT=1 $R 60 $G tests/hip/$t.c -lm -o $W/$t.vr >/dev/null 2>>$W/vreg.stat
  [ -x $W/$t.vr ] && [ "$($W/$t.gcc)" = "$($W/$t.vr)" ] && n=$((n+1)) || echo "      $t differs"
done
[ $n = $c ] && ok "GPUCC_VREGS=$vr: $c C tests" || bad "GPUCC_VREGS=$vr: C tests"
for z in frame ranges mem front; do
  rm -rf $W/fz; mkdir -p $W/fz/o; for i in $(seq 1 24); do python3 tests/hip/fuzz_$z.py $i > $W/fz/s$i.c; done
  seq 1 24 | xargs -P 8 -I{} sh -c "gcc -O1 -w $W/fz/s{}.c -o $W/fz/r{} && timeout 30 $W/fz/r{} > $W/fz/r{}.out"
  env GPUCC_VREGS=$vr GPUCC_VREGS_STAT=1 $R 240 $G --outdir $W/fz/o $W/fz/s*.c >/dev/null 2>>$W/vreg.stat; n=0
  for i in $(seq 1 24); do gcc $W/fz/o/s$i.o -o $W/fz/g -lm 2>/dev/null && timeout 30 $W/fz/g 2>/dev/null | cmp -s - $W/fz/r$i.out && n=$((n+1)) || echo "      seed $i differs"; rm -f $W/fz/g; done
  [ $n = 24 ] && ok "GPUCC_VREGS=$vr: random programs ($z)" || bad "GPUCC_VREGS=$vr: random programs ($z)"
done
done
# (the store of a small pointer tests for the window in line only with two different registers; these programs have no run-time library to call)
GPUCC_VREGS=1 GPUCC_VREGS_STAT=1 python3 tests/hip/fuzz_ptr32.py --form 34g --seeds 5 $G > $W/vreg_p32.log 2>&1 && ok "GPUCC_VREGS: $(tail -1 $W/vreg_p32.log)" || { bad "GPUCC_VREGS: small pointers"; head -5 $W/vreg_p32.log; }
grep -q "done" $W/vreg.stat && ! grep -q "CHECK\|walk" $W/vreg.stat && ok "GPUCC_VREGS: every assignment passed its check" || bad "GPUCC_VREGS: an assignment failed its check"
if [ -n "$ROCM" ] && tests/hip/vreg_host.sh $W/vreg_host >/dev/null 2>&1; then
  rm -rf $W/vd; mkdir -p $W/vd; GPUCC_VREGS=1 GPUCC_DUMP_DIR=$W/vd GPUCC_DUMP_STAGES=4head,4vreg $R 120 $G -c -I$B/lua-5.4.7/src $B/lua-5.4.7/src/lvm.c -o $W/vd/o.o >/dev/null 2>&1
  vrb=$(grep -o 'VR_BASE_MODE 0x[0-9A-Fa-f]*' src/gpu_ir_vreg.cuh | grep -o '0x.*')
  $W/vreg_host $W/vd $vrb > $W/vreg_host.log && ok "GPUCC_VREGS: host and GPU agree: $(tail -1 $W/vreg_host.log)" || bad "GPUCC_VREGS: host and GPU agree"
  # (the same in the place of the frame-slot stage, on random programs: the result may not depend on the number of lanes or on who comes first)
  rm -rf $W/vd; mkdir -p $W/vd/o; for i in $(seq 1 12); do python3 tests/hip/fuzz_frame.py 9$i > $W/vd/f$i.c; python3 tests/hip/fuzz_front.py 9$i > $W/vd/g$i.c; done
  GPUCC_VREGS=1 GPUCC_VREG_EARLY=1 GPUCC_DUMP_DIR=$W/vd GPUCC_DUMP_STAGES=4head,4vreg $R 240 $G --outdir $W/vd/o $W/vd/*.c $B/lua-5.4.7/src/lvm.c -I$B/lua-5.4.7/src >/dev/null 2>&1
  $W/vreg_host $W/vd $(printf '0x%x' $(( $(grep -o 'VR_EARLY_MODE 0x[0-9A-Fa-f]*' src/gpu_ir_vreg.cuh | head -1 | grep -o '0x.*') | vrb ))) > $W/vreg_host.log && ok "GPUCC_VREG_EARLY: host and GPU agree: $(tail -1 $W/vreg_host.log)" || bad "GPUCC_VREG_EARLY: host and GPU agree"
fi
# Callee-saved registers hold the caller's values after every return (functions by gpucc, the harness by gcc)
gcc -O1 -w tests/hip/lazysave.c -o $W/lzs.ref && $W/lzs.ref > $W/lzs.out; gcc -O1 -w -DHALF=2 -c tests/hip/lazysave.c -o $W/lzs2.o
for v in A=1 GPUCC_VREGS=0x401 GPUCC_VREG_EARLY=1; do rm -f $W/lzs1.o $W/lzs; env $v $R 60 $G -w -DHALF=1 -c tests/hip/lazysave.c -o $W/lzs1.o >/dev/null 2>&1; gcc $W/lzs1.o $W/lzs2.o -o $W/lzs 2>/dev/null; [ -x $W/lzs ] && $W/lzs 2>/dev/null | cmp -s - $W/lzs.out && ok "callee-saved registers [$v]" || bad "callee-saved registers [$v]"; done
# Floating-point literals: the converter on the host against strtod, about 140,000 values (needs a C++ compiler)
FPC=${HOSTCXX:-$(ls ${TOOLCHAIN:-/nonexistent}/bin/*-g++ 2>/dev/null | head -1)}
if [ -n "$FPC" ]; then $FPC -O2 -std=c++17 -w tests/hip/fp_literal_check.cpp -o $W/fplit 2>/dev/null && timeout 60 $W/fplit 5 > $W/fplit.log && ok "fp literals: $(tail -1 $W/fplit.log)" || bad "fp literals"; fi
if [ -n "$FPC" ]; then $FPC -O2 -std=c++17 -w tests/hip/fp80_check.cpp -o $W/fp80 2>/dev/null && timeout 60 $W/fp80 1000000 > $W/fp80.log && ok "80-bit constants: $(tail -1 $W/fp80.log)" || bad "80-bit constants"; fi
# Random programs with more locals than registers (tests/hip/fuzz_ranges.py; seeds 21, 33, 34, 35, 40 failed when a store wrote
# a register in front of the move that saved it), the same way.
rm -rf $W/fz; mkdir -p $W/fz; for i in $(seq 21 44); do python3 tests/hip/fuzz_ranges.py $i 40 > $W/fz/s$i.c; done
seq 21 44 | xargs -P 8 -I{} sh -c "gcc -O1 -w $W/fz/s{}.c -o $W/fz/r{} && timeout 30 $W/fz/r{} > $W/fz/r{}.out"
for v in "A=1" "GPUCC_RANGES=1 GPUCC_O2_CHECK=1" "GPUCC_RANGES=2 GPUCC_O2_CHECK=1"; do
  rm -rf $W/fz/o; mkdir -p $W/fz/o; fz4 120 $v; n=0
  for i in $(seq 21 44); do gcc $W/fz/o/s$i.o -o $W/fz/g 2>/dev/null && timeout 30 $W/fz/g 2>/dev/null | cmp -s - $W/fz/r$i.out && n=$((n+1)) || echo "      seed $i differs"; rm -f $W/fz/g; done
  [ $n = 24 ] && ok "random programs, many locals [$v]" || bad "random programs, many locals [$v]"
done
# What the optimiser's stages promise each other (GPUCC_O2_CHECK=1: every register that is read was written, and the
# liveness array knows it), on code with large functions. tests/hip/park.c has the fault that made this necessary.
for f in tests/hip/park.c tests/hip/floatreload.c tests/hip/listsurgery.c tests/hip/ranges.c tests/hip/stages.c benchmarks/sqlite-amalgamation-3470200/sqlite3.c benchmarks/zlib-1.3.1/inflate.c; do
  [ -f $f ] || { echo "      $f is not here: left out"; continue; }
  for v in 0 2; do GPUCC_O2_CHECK=1 GPUCC_RANGES=$v $R 90 $G -c -O2 -w $f -o $W/o2c.o >/dev/null 2>$W/o2c.err && ok "optimiser check: $(basename $f) [ranges $v]" || { bad "optimiser check: $(basename $f) [ranges $v]"; head -3 $W/o2c.err; }; done
done
# Random programs for the front end and the code generator (tests/hip/fuzz_front.py), and functions that hold more cases,
# breaks, continues and returns than the code generator's tables (gen_limits.py; with too many labels: an error, never wrong code).
rm -rf $W/fz; mkdir -p $W/fz; for i in $(seq 1 36); do python3 tests/hip/fuzz_front.py $i 40 > $W/fz/s$i.c; done
python3 tests/hip/gen_limits.py > $W/fz/s37.c; python3 tests/hip/fuzz_front.py 1168 40 > $W/fz/s38.c; python3 tests/hip/fuzz_front.py 1356 40 > $W/fz/s39.c
seq 1 39 | xargs -P 6 -I{} sh -c "gcc -O1 -w $W/fz/s{}.c -o $W/fz/r{} && timeout 60 $W/fz/r{} > $W/fz/r{}.out"
for v in "A=1" "GPUCC_OPT2=0"; do
  rm -rf $W/fz/o; mkdir -p $W/fz/o; fz4 200 $v; n=0
  for i in $(seq 1 39); do gcc $W/fz/o/s$i.o -o $W/fz/g 2>/dev/null && timeout 60 $W/fz/g 2>/dev/null | cmp -s - $W/fz/r$i.out && n=$((n+1)) || echo "      seed $i differs"; rm -f $W/fz/g; done
  [ $n = 39 ] && ok "random front-end programs [$v]" || bad "random front-end programs [$v]"
done
python3 tests/hip/gen_limits.py labels > $W/lab.c; $R 60 $G $W/lab.c -o $W/lab >/dev/null 2>$W/lab.err; [ $? != 0 ] && grep -q "too large" $W/lab.err && ok "too many labels: refused" || bad "too many labels: refused"
# Library look-ups out of loops (gpu_cg_constcall.cuh), in the object: one call per loop where control enters at the top,
# and none moved where it does not (g_into, g_back: the call stands behind the loop's first jump).
$R 60 $G -c tests/hip/constcall.c -o $W/cc1.o >/dev/null 2>&1; GPUCC_FE_OFF=8 $R 60 $G -c tests/hip/constcall.c -o $W/cc8.o >/dev/null 2>&1
cc_n() { objdump -d --no-show-raw-insn $W/$1.o | awk "/<$2>:/,/^\$/" | grep -c 'call '; }
[ "$(for f in f_do f_for f_nest h_words g_sw e_loop; do echo $(cc_n cc1 $f):$(cc_n cc8 $f); done | xargs)" = "1:2 1:2 3:5 2:3 1:2 3:5" ] && ok "look-ups once per loop" || bad "look-ups once per loop"
# Memory of a loop in a register (gpu_ir_loopmem.cuh): memory operands left in the loop of each function, with type-based
# aliasing and without it (where a store through a `u16 *` may change a `u32`). Blocks in the order of the source: an arm moved
# behind the function jumps back, which these counts would take for a loop.
lm_n() { objdump -d --no-show-raw-insn $W/$1.o | awk "/<$2>:/,/^\$/" | awk '{ split($1, a, ":"); ad[NR] = a[1]; l[NR] = $0; if ($2 ~ /^j/ && length($3) <= length(a[1]) && ($3 "") < (a[1] "")) for (i = 1; i < NR; i++) if ((ad[i] "") == ($3 "")) for (k = i; k < NR; k++) if (l[k] ~ /\(%r[a-z0-9]*\)/ && l[k] !~ /lea|nop/) n++ } END { print n + 0 }'; }
GPUCC_BLOCKORDER=0 $R 60 $G -c tests/hip/loopmem.c -o $W/lm1.o >/dev/null 2>&1; GPUCC_BLOCKORDER=0 $R 60 $G -fno-strict-aliasing -c tests/hip/loopmem.c -o $W/lm2.o >/dev/null 2>&1; rm -f $W/lm3; $R 60 $G -fno-strict-aliasing tests/hip/loopmem.c -o $W/lm3 >/dev/null 2>&1
[ "$(for f in l_do l_sum a_other a_u32 v_vol; do lm_n lm1 $f; done | xargs) / $(for f in a_other a_u32; do lm_n lm2 $f; done | xargs)" = "2 1 3 4 4 / 4 4" ] && ok "loop memory in registers" || bad "loop memory in registers"
[ -x $W/lm3 ] && [ "$($W/lm3)" = "$($W/loopmem.gcc)" ] && ok "loopmem [-fno-strict-aliasing]" || bad "loopmem [-fno-strict-aliasing]"
ce_fn() { objdump -dr --no-show-raw-insn $1 | awk "/<$2>:/,/^\$/"; }
ce_back() { ce_fn $W/${2:-ce.o} $1 | awk '$2 ~ /^j/ { split($1, a, ":"); if (("0000000" $3) <= ("0000000" a[1]) && length($3) <= length(a[1])) n++ } END { print n + 0 }'; }
# The wider forms of short loops written out (tests/hip/unroll.c): backward jumps left per function (blocks in the order of the source, as above)
GPUCC_BLOCKORDER=0 $R 60 $G -c tests/hip/unroll.c -o $W/ce.o >/dev/null 2>&1
[ "$(for f in satd cont brk inner_brk calls; do ce_back $f; done | xargs)" = "0 0 0 0 0" ] && [ "$(for f in s_use s_loop s_bound s_move s_vol; do [ $(ce_back $f) -gt 0 ] && echo y; done | xargs)" = "y y y y y" ] && ok "short loops written out, wider forms" || bad "short loops written out, wider forms"
# `int` subscripts in 64 bits: -fwrapv and -fno-strict-overflow give what the switch gives, and that is other code
$R 60 $G -c tests/hip/wideidx.c -o $W/wi0.o >/dev/null 2>&1; GPUCC_FE_OFF=16 $R 60 $G -c tests/hip/wideidx.c -o $W/wi1.o >/dev/null 2>&1
$R 60 $G -fwrapv -c tests/hip/wideidx.c -o $W/wi2.o >/dev/null 2>&1; $R 60 $G -fno-strict-overflow -c tests/hip/wideidx.c -o $W/wi3.o >/dev/null 2>&1
for i in 0 1 2 3; do objcopy -O binary --only-section=.text $W/wi$i.o $W/wi$i.text 2>/dev/null; done
[ -s $W/wi0.text ] && ! cmp -s $W/wi0.text $W/wi1.text && cmp -s $W/wi1.text $W/wi2.text && cmp -s $W/wi1.text $W/wi3.text && ok "subscripts in 64 bits, not under -fwrapv" || bad "subscripts in 64 bits, not under -fwrapv"
# Random programs for the rewrites taken over from the language model's (tests/hip/fuzz_tricks.py), the same way.
rm -rf $W/fz; mkdir -p $W/fz; for i in $(seq 1 36); do python3 tests/hip/fuzz_tricks.py $i > $W/fz/s$i.c; done
seq 1 36 | xargs -P 6 -I{} sh -c "gcc -O1 -w $W/fz/s{}.c -o $W/fz/r{} && timeout 60 $W/fz/r{} > $W/fz/r{}.out"
for v in "A=1" "GPUCC_OPT2=0" "GPUCC_INLINE_SMALL=0" "GPUCC_RANGES=2"; do
  rm -rf $W/fz/o; mkdir -p $W/fz/o; env $v $R 200 $G --outdir $W/fz/o $W/fz/s*.c >/dev/null 2>&1; n=0
  for i in $(seq 1 36); do gcc $W/fz/o/s$i.o -o $W/fz/g 2>/dev/null && timeout 60 $W/fz/g 2>/dev/null | cmp -s - $W/fz/r$i.out && n=$((n+1)) || echo "      seed $i differs"; rm -f $W/fz/g; done
  [ $n = 36 ] && ok "random loops [$v]" || bad "random loops [$v]"
done
# Names and files that are not there are errors, and nothing else is
tests/hip/linkage.sh "$R 60 $G" $W > $W/lnk.log 2>&1 && ok "static on the first declaration only" || { bad "static on the first declaration only"; cut -c1-200 $W/lnk.log; }
python3 tests/hip/declimits.py $G $W > $W/dlim.log 2>&1 && ok "$(tail -1 $W/dlim.log)" || { bad "fixed limits"; cut -c1-200 $W/dlim.log; }
tests/hip/undeclared.sh "$R 60 $G" $W > $W/und.log 2>&1 && ok "undeclared names" || { bad "undeclared names"; cat $W/und.log; }
tests/hip/include.sh "$R 60 $G" $W > $W/inc.log 2>&1 && ok "include files" || { bad "include files"; cat $W/inc.log; }
tests/hip/msabi.sh "$R 60 $G" $W > $W/msabi.log 2>&1 && ok "ms_abi calls refused" || { bad "ms_abi calls refused"; cat $W/msabi.log; }
python3 tests/hip/fuzz_widebits.py --seeds 8 "$R 120 $G" > $W/fwb.log 2>&1 && ok "$(tail -1 $W/fwb.log)" || { bad fuzz_widebits; head -12 $W/fwb.log; }
python3 tests/hip/fuzz_enum.py --seeds 12 "$R 120 $G" > $W/fenum.log 2>&1 && ok "$(tail -1 $W/fenum.log)" || { bad fuzz_enum; head -12 $W/fenum.log; }
python3 tests/hip/fuzz_layout.py --seeds 16 "$R 120 $G" > $W/flay.log 2>&1 && ok "$(tail -1 $W/flay.log)" || { bad fuzz_layout; grep -v "note:" $W/flay.log | head -12; }
python3 tests/hip/fuzz_initptr.py --seeds 16 "$R 120 $G" > $W/fip.log 2>&1 && ok "$(tail -1 $W/fip.log)" || { bad fuzz_initptr; head -12 $W/fip.log; }
python3 tests/hip/fuzz_desig.py --seeds 16 "$R 120 $G" > $W/fdes.log 2>&1 && ok "$(tail -1 $W/fdes.log)" || { bad fuzz_desig; head -6 $W/fdes.log; }
tests/hip/staticbuiltin.sh "$R 120 $G" $W > $W/sbi.log 2>&1 && ok "builtins in static initialisers" || { bad "builtins in static initialisers"; head -20 $W/sbi.log; }
tests/hip/overalign_abi.sh "$R 60 $G" $W > $W/oab.log 2>&1 && ok "alignments over 16 between gcc and gpucc objects" || { bad "alignments over 16 between gcc and gpucc objects"; tail -5 $W/oab.log; }
tests/hip/overalign_kernel.sh "$R 60 $G" $W > $W/oak.log 2>&1 && ok "alignments of locals with a kernel's flags" || { bad "alignments of locals with a kernel's flags"; tail -5 $W/oak.log; }
tests/hip/refusefn.sh "$R 60 $G" $W > $W/rfn.log 2>&1 && ok "nested functions and members of variable length refused" || { bad "nested functions and members of variable length refused"; cat $W/rfn.log; }
tests/hip/refuseinit.sh "$R 60 $G" $W > $W/rin.log 2>&1 && ok "static initialisers that are no constants" || { bad "static initialisers that are no constants"; cat $W/rin.log; }
python3 tests/hip/mm_all.py "$G" $W/mm > $W/mm.log 2>&1 && ok "intrinsics" || { bad "intrinsics"; cut -c1-300 $W/mm.log | head -5; }
MM_WIDE=1 python3 tests/hip/fuzz_mm.py "$G" $W/mmf 1 12 > $W/mmf.log 2>&1 && ok "random programs of intrinsics" || { bad "random programs of intrinsics"; head -5 $W/mmf.log; }
gcc -O1 -w -mavx2 -mfma tests/hip/mm_regs32.c -o $W/mmr.g && $R 60 "$G" -O2 tests/hip/mm_regs32.c -o $W/mmr.e && $W/mmr.g > $W/mmr.1 && $R 60 $W/mmr.e > $W/mmr.2 && cmp $W/mmr.1 $W/mmr.2 && ok "vectors of 32 bytes in registers" || bad "vectors of 32 bytes in registers"
tests/hip/mm_abi.sh "$G" $W/mma > $W/mma.log 2>&1 && ok "vectors across files" || { bad "vectors across files"; head -5 $W/mma.log; }
tests/hip/mm_err.sh "$G" $W/mme > $W/mme.log 2>&1 && ok "vectors refused" || { bad "vectors refused"; head -5 $W/mme.log; }
tests/hip/c11headers.sh "$R 60 $G" $W > $W/c11h.log 2>&1 && ok "headers of C11" || { bad "headers of C11"; cat $W/c11h.log; }
timeout -k 5 120 tests/hip/daemon_headers.sh $G $W > $W/dhdr.log 2>&1 && ok "daemon: headers appear and disappear" || { bad "daemon: headers appear and disappear"; cat $W/dhdr.log; }
python3 tests/hip/gen_localgoto.py > $W/lgo.c; gcc -O1 -w $W/lgo.c -o $W/lgo.gcc && $R 60 $G $W/lgo.c -o $W/lgo.gpu >/dev/null 2>&1; [ -x $W/lgo.gpu ] && cmp -s <($W/lgo.gcc) <($W/lgo.gpu) && ok "gotos between the parts of a function" || bad "gotos between the parts of a function"
# Parentheses behind a division sign, where the preprocessor cuts long stretches of text
python3 tests/hip/gen_slashparen.py > $W/slp.c; gcc -O1 -w $W/slp.c -o $W/slp.gcc && $R 60 $G $W/slp.c -o $W/slp.gpu >/dev/null 2>&1; [ -x $W/slp.gpu ] && cmp -s <($W/slp.gcc) <($W/slp.gpu) && ok "division in front of a parenthesis" || bad "division in front of a parenthesis"
# __int128: random programs against gcc -fwrapv, what is not done is refused
rm -rf $W/fz; mkdir -p $W/fz; for i in $(seq 1 16); do python3 tests/hip/fuzz_int128.py $i 30 > $W/fz/s$i.c; done
seq 1 16 | xargs -P 6 -I{} sh -c "gcc -O1 -fwrapv -w $W/fz/s{}.c -o $W/fz/r{} && timeout 30 $W/fz/r{} > $W/fz/r{}.out"
for v in "GPUCC_O2_CHECK=1" "GPUCC_OPT2=0"; do
  rm -rf $W/fz/o; mkdir -p $W/fz/o; fz4 120 $v; n=0
  for i in $(seq 1 16); do gcc $W/fz/o/s$i.o -o $W/fz/g 2>/dev/null && timeout 30 $W/fz/g 2>/dev/null | cmp -s - $W/fz/r$i.out && n=$((n+1)) || echo "      seed $i differs"; rm -f $W/fz/g; done
  [ $n = 16 ] && ok "random __int128 programs [$v]" || bad "random __int128 programs [$v]"
done
# Atomic operations: values, threads, and the instructions themselves
for v in A=1 GPUCC_OPT2=0; do gcc -O1 -w -pthread tests/hip/atomics.c -o $W/at.g 2>/dev/null && env $v $R 60 $G -pthread tests/hip/atomics.c -o $W/at.n > $W/at.log 2>&1 && [ "$(timeout 60 $W/at.g)" = "$(timeout 60 $W/at.n)" ] && ok "atomics [$v]" || { bad "atomics [$v]"; head -3 $W/at.log; }; done
$R 60 $G -c tests/hip/atomiccode.c -o $W/ac.o > $W/at.log 2>&1; af() { objdump -d --no-show-raw-insn --disassemble=$1 $W/ac.o; }
af seq_xchg | grep -q 'xchg .*(' && ! af rel_plain | grep -qE 'xchg .*\(|lock|mfence' && af inc_xadd | grep -q 'lock xadd' && af or_cmpxchg | grep -q 'lock cmpxchg' && af fence_mfence | grep -q mfence && [ $(af loop_twoloads | grep -cE '(mov|add|movslq) .*\(%r') = 2 ] \
  && ok "atomics: the instructions" || bad "atomics: the instructions"
# _Float16 between objects of gcc and gpucc, and without F16C
gcc -O1 -w -std=gnu17 tests/hip/float16.c -o $W/h16.g && $W/h16.g > $W/h16.want
for h in 1 2; do gcc -O1 -w -std=gnu17 -DPART=$h -c tests/hip/float16.c -o $W/h1.o; $R 60 $G -DPART=$((3-h)) -c tests/hip/float16.c -o $W/h2.o > $W/h16.log 2>&1; gcc $W/h1.o $W/h2.o -o $W/h16.x && timeout 20 $W/h16.x | cmp -s - $W/h16.want && ok "_Float16, half $h by gcc" || bad "_Float16, half $h by gcc"; done
GPUCC_TARGET=generic $R 60 $G tests/hip/float16.c -o $W/h16.n > $W/h16.log 2>&1 && timeout 20 $W/h16.n | cmp -s - $W/h16.want && ok "_Float16, generic target" || bad "_Float16, generic target"
# -S: assembly text that assembles to the same program
for t in builtins2 switch dispatch int128; do $R 60 $G -S tests/hip/$t.c -o $W/$t.S.s > $W/S.log 2>&1 && gcc $W/$t.S.s -o $W/$t.S -lm && gcc -O1 -w tests/hip/$t.c -o $W/$t.Sg -lm && [ "$($W/$t.S)" = "$($W/$t.Sg)" ] && ok "-S $t" || { bad "-S $t"; head -3 $W/S.log; }; done
# long double: every result bit for bit as from gcc, also with the two halves of the program from different compilers; random programs
gcc -O1 -w tests/hip/longdouble.c -o $W/ld.g -lm 2>/dev/null && $W/ld.g > $W/ld.want
for v in "" "-O0"; do $R 60 $G $v tests/hip/longdouble.c -o $W/ld.n -lm > $W/ld.log 2>&1 && timeout 20 $W/ld.n | cmp -s - $W/ld.want && ok "long double $v" || { bad "long double $v"; head -3 $W/ld.log; }; done
for h in 1 2; do gcc -O1 -w -DPART=$h -c tests/hip/longdouble.c -o $W/ld1.o 2>/dev/null; $R 60 $G -DPART=$((3-h)) -c tests/hip/longdouble.c -o $W/ld2.o > $W/ld.log 2>&1; gcc $W/ld1.o $W/ld2.o -o $W/ld.x -lm && timeout 20 $W/ld.x | cmp -s - $W/ld.want && ok "long double, half $h by gcc" || bad "long double, half $h by gcc"; done
python3 tests/hip/fuzz_longdouble.py $G 8 1 > $W/fld.log 2>&1 && ok "long double: $(tail -1 $W/fld.log)" || { bad "fuzz_longdouble"; head -6 $W/fld.log | cut -c1-300; }
tests/hip/refuse128.sh "$R 60 $G" $W > $W/r128.log 2>&1 && ok "__int128: the rest is refused" || { bad "__int128: the rest is refused"; cat $W/r128.log; }
# Long parameter and argument lists: right, or refused with an error, never cut
python3 tests/hip/gen_params.py > $W/par.c; gcc -O1 -w -std=gnu17 $W/par.c -o $W/par.gcc && $W/par.gcc > $W/par.ref
for v in "A=1" "GPUCC_OPT2=0" "GPUCC_INLINE_SMALL=0"; do rm -f $W/par; env $v $R 60 $G $W/par.c -o $W/par >/dev/null 2>&1; [ -x $W/par ] && $W/par | cmp -s - $W/par.ref && ok "long parameter lists [$v]" || bad "long parameter lists [$v]"; done
python3 tests/hip/gen_params.py too-many > $W/par2.c; $R 60 $G -c $W/par2.c -o $W/par2.o >/dev/null 2>$W/par2.err; [ $? != 0 ] && grep -q "more parameters" $W/par2.err && ok "too many parameters: refused" || bad "too many parameters: refused"
# Read-modify-write on memory (combiner): results through the GPU encoder and both host back ends, and which forms change
# macro names at every position of the slices the preprocessor searches in parallel
ppo=$(tests/hip/ppslice.sh $G $W 2>&1) && ok "macro names across slices: $ppo" || bad "macro names across slices: $(echo "$ppo" | tail -1)"
gcc -O1 -w tests/hip/rmw.c -o $W/rmw.gcc
(echo '__asm__(".globl rmw_marker\n.set rmw_marker, 1");'; cat tests/hip/rmw.c) > $W/rmw_as.c
(cat tests/hip/rmw.c; echo 'int asm_fn(int x) { __asm__ volatile("movl %0, %%eax" : : "r"(x) : "eax"); return x + 1; }') > $W/rmw_enc.c
for t in tests/hip/rmw.c $W/rmw_as.c $W/rmw_enc.c; do
  rm -f $W/rmw.v; $R 60 $G $t -o $W/rmw.v >/dev/null 2>&1
  [ -x $W/rmw.v ] && [ "$($W/rmw.gcc)" = "$($W/rmw.v)" ] && [ "$(objdump -d --no-show-raw-insn $W/rmw.v | awk '/<(add|sub|and|or|xor|addi|subi|andi|ori|xori|inc|dec)_[wq]>:/,/ret/' | grep -cE '(add|sub|and|or|xor)[lq]? .*,[0-9a-fx]*\(')" = 24 ] \
    && ! objdump -d --no-show-raw-insn $W/rmw.v | awk '/<(vol|used|other|rsub)>:/,/ret/' | grep -qE '(add|sub|and|or|xor)[lq]? .*,[0-9a-fx]*\(' && ok "read-modify-write [$(basename $t)]" || bad "read-modify-write [$(basename $t)]"
done

# Functions with external linkage inlined, recursive functions copied into themselves, short loops written out, early exits
# (tests/hip/callexit.c): each switched off, no optimizer, and in the object: the early exits come first, the short loops
# have no backward jump and their look-alikes keep it, -fPIC and weak functions stay calls.
gcc -O1 -w -ffp-contract=off tests/hip/callexit.c -lm -o $W/callexit.gcc
for v in GPUCC_FE_OFF=0 GPUCC_FE_OFF=1 GPUCC_FE_OFF=2 GPUCC_FE_OFF=4 GPUCC_EARLY_EXIT=0 GPUCC_INLINE_SMALL=0 GPUCC_OPT2=0 GPUCC_XSLOT=0; do
  rm -f $W/callexit.v; env $v $R 60 $G tests/hip/callexit.c -lm -o $W/callexit.v >/dev/null 2>&1
  [ -x $W/callexit.v ] && [ "$($W/callexit.gcc)" = "$(timeout 20 $W/callexit.v)" ] && ok "callexit [$v]" || bad "callexit [$v]"
done
$R 60 $G -c tests/hip/callexit.c -o $W/ce.o >/dev/null 2>&1; $R 60 $G -fPIC -c tests/hip/callexit.c -o $W/cep.o >/dev/null 2>&1
python3 tests/hip/early_exit.py $W/ce.o ex_null ex_void ex_param ex_fp ex_mem ex_flags2 sum >/dev/null && ok "early exits in front of the prologue" || bad "early exits in front of the prologue"
GPUCC_BLOCKORDER=0 $R 60 $G -c tests/hip/callexit.c -o $W/ceo.o >/dev/null 2>&1   # blocks in the order of the source: an arm behind the function jumps back
[ "$(for f in norm with_break with_cont with_ret idx2 unit; do ce_back $f ceo.o; done | xargs)" = "0 0 0 0 0 0" ] && [ "$(for f in body_changes by_ptr is_vol nine; do [ $(ce_back $f ceo.o) -gt 0 ] && echo y; done | xargs)" = "y y y y" ] && ok "short loops written out" || bad "short loops written out"
[ "$(ce_fn $W/ce.o callee_loop | grep -c 'ext_add-')" = 0 ] && [ "$(ce_fn $W/cep.o callee_loop | grep -c 'ext_add-')" -gt 0 ] && ce_fn $W/ce.o main | grep -q 'weak_f-' && ok "external functions: inlined, not with -fPIC, not weak" || bad "external functions: inlined, not with -fPIC, not weak"
# A remembered value parked in a free register (o2m_park): with and without the ranges stage, with and without small pointers.
for v in "park GPUCC_RANGES=2 -fno-ptr32" "park GPUCC_RANGES=0 -fno-ptr32" "park_p32 GPUCC_RANGES=0 -fptr32" "park_p32 GPUCC_RANGES=2 -fptr32" "park_p32 GPUCC_RANGES=2 -fno-ptr32"; do
  set -- $v; gcc -O1 -w tests/hip/$1.c -o $W/$1.gcc; rm -f $W/$1.v; env $2 $R 60 $G $3 tests/hip/$1.c -o $W/$1.v >/dev/null 2>&1
  [ "$($W/$1.v 2>&1)" = "$($W/$1.gcc)" ] && ok "parked value: $v" || bad "parked value: $v"
done
# Floating-point locals in XMM registers (o2_xslot_stage): tests/hip/xslot.c with the stage on and off, on
# long functions' path and without vector code; stores to a volatile double / float all stay; and random
# programs (tests/hip/fuzz_fp.py) against gcc -O0.
gcc -O1 -w -ffp-contract=off tests/hip/slotshare.c -lm -o $W/slotshare.gcc; rm -f $W/slotshare.gpu; $R 60 $G tests/hip/slotshare.c -lm -o $W/slotshare.gpu >/dev/null 2>&1
[ -x $W/slotshare.gpu ] && cmp -s <($R 20 $W/slotshare.gcc) <($R 20 $W/slotshare.gpu) && ok "slots shared with other values (slotshare.c)" || no "slotshare.c"
gcc -O1 -w -ffp-contract=off tests/hip/fixedconst.c -lm -o $W/fixedconst.gcc; rm -f $W/fixedconst.gpu; $R 60 $G tests/hip/fixedconst.c -lm -o $W/fixedconst.gpu >/dev/null 2>&1
[ -x $W/fixedconst.gpu ] && cmp -s <($R 20 $W/fixedconst.gcc) <($R 20 $W/fixedconst.gpu) && ok "constants in locals and parameters (fixedconst.c)" || no "fixedconst.c"
gcc -O1 -w -ffp-contract=off tests/hip/xslot.c -lm -o $W/xslot.gcc
for v in "A=1" "GPUCC_XSLOT=0" "GPUCC_VECTORIZE=0" "GPUCC_OPT2=0" "GPUCC_OPT2_BIG=50" "GPUCC_INLINE_SMALL=0" "GPUCC_OPT2=0xFFFFEFFF"; do
  rm -f $W/xslot.v; env $v $R 60 $G tests/hip/xslot.c -lm -o $W/xslot.v >/dev/null 2>&1
  [ -x $W/xslot.v ] && [ "$($W/xslot.gcc)" = "$($W/xslot.v)" ] && ok "xslot [$v]" || bad "xslot [$v]"
done
$R 60 $G -c tests/hip/xslot.c -o $W/xslot.o >/dev/null 2>&1
for f in vol_d vol_f; do objdump -d --no-show-raw-insn $W/xslot.o 2>/dev/null | awk "/<$f>:/,/^\$/" | grep -c 'movs[sd] *%xmm[0-9]*,.*(%r[bs]p)'; done | xargs | grep -q '^5 5$' && ok "xslot: volatile stores" || bad "xslot: volatile stores"
mkdir -p $W/ff; for i in $(seq 1 24); do python3 tests/hip/fuzz_fp.py $i > $W/ff/s$i.c; done
seq 1 24 | xargs -P 8 -I{} sh -c "gcc -O0 -w -ffp-contract=off $W/ff/s{}.c -o $W/ff/r{} && timeout 30 $W/ff/r{} > $W/ff/r{}.out"
for v in "A=1" "GPUCC_VECTORIZE=0" "GPUCC_OPT2_BIG=100"; do
  rm -rf $W/ff/o; mkdir -p $W/ff/o; env $v $R 120 $G --outdir $W/ff/o $W/ff/s*.c >/dev/null 2>&1; n=0
  for i in $(seq 1 24); do gcc $W/ff/o/s$i.o -o $W/ff/g 2>/dev/null && timeout 30 $W/ff/g 2>/dev/null | cmp -s - $W/ff/r$i.out && n=$((n+1)) || echo "      seed $i differs"; rm -f $W/ff/g; done
  [ $n = 24 ] && ok "random floating-point programs [$v]" || bad "random floating-point programs [$v]"
done
# The same for values that live across calls (GPUCC_XCALL): tests/hip/fuzz_xcall.py.
mkdir -p $W/fx; for i in $(seq 1 24); do python3 tests/hip/fuzz_xcall.py $i > $W/fx/s$i.c; done
seq 1 24 | xargs -P 8 -I{} sh -c "gcc -O1 -w -ffp-contract=off $W/fx/s{}.c -lm -o $W/fx/r{} && timeout 30 $W/fx/r{} > $W/fx/r{}.out"
for v in "A=1" "GPUCC_XCALL=0" "GPUCC_OPT2_BIG=100"; do
  rm -rf $W/fx/o; mkdir -p $W/fx/o; env $v $R 120 $G --outdir $W/fx/o $W/fx/s*.c >/dev/null 2>&1; n=0
  for i in $(seq 1 24); do gcc $W/fx/o/s$i.o -lm -o $W/fx/g 2>/dev/null && timeout 30 $W/fx/g 2>/dev/null | cmp -s - $W/fx/r$i.out && n=$((n+1)) || echo "      seed $i differs"; rm -f $W/fx/g; done
  [ $n = 24 ] && ok "floating-point values across calls [$v]" || bad "floating-point values across calls [$v]"
done
# Fused multiply-add: fma() to the last bit, with and without the instruction; a*b+c fused where fusing changes nothing (docs/target.md).
gcc -O1 -w tests/hip/fma.c -lm -o $W/fma.g && $W/fma.g > $W/fma.ref; gcc -O1 -w -fno-builtin tests/hip/fma_own.c -o $W/fmao.g && $W/fmao.g > $W/fmao.ref
for v in "-w:1" "--target=generic:0" "-fno-vectorize:1" "-ffast-math -ffp-contract=off:1"; do
  rm -f $W/fma.x $W/fmao.x; $R 60 $G -w ${v%:*} tests/hip/fma.c -lm -o $W/fma.x >/dev/null 2>&1; $R 60 $G -w ${v%:*} tests/hip/fma_own.c -o $W/fmao.x >/dev/null 2>&1; k=$(objdump -d $W/fma.x 2>/dev/null | grep -c 'vf[n]*m[as]'); [ "$k" -gt 0 ] && k=1
  $W/fma.x 2>/dev/null | cmp -s - $W/fma.ref && $W/fmao.x 2>/dev/null | cmp -s - $W/fmao.ref && [ "$k" = ${v#*:} ] && ok "fma() [${v%:*}]" || bad "fma() [${v%:*}]"
done
printf 'double f(double a, double b, double c) { return a * b + c; }\n' > $W/fc.c
for v in "-w:0" "-ffp-contract=fast:1" "-ffast-math -std=c11:1" "-march=znver4:1" "-march=znver4 -std=c11:0" "-mfma -std=c11 -std=gnu11:1" "-ffp-contract=off -ffast-math -march=znver4:0" "-fassociative-math:0" "-mno-fma -ffast-math:0"; do
  rm -f $W/fc.o; $R 60 $G ${v%:*} -c $W/fc.c -o $W/fc.o >/dev/null 2>&1; [ -f $W/fc.o ] && [ "$(objdump -d $W/fc.o | grep -c vfmadd)" = ${v#*:} ] && ok "contraction [${v%:*}]" || bad "contraction [${v%:*}]"
done
mkdir -p $W/fu; for i in $(seq 1 24); do python3 tests/hip/fuzz_fma.py $i > $W/fu/s$i.c; done
seq 1 24 | xargs -P 8 -I{} sh -c "gcc -O1 -w -ffp-contract=off $W/fu/s{}.c -lm -o $W/fu/r{} && timeout 30 $W/fu/r{} > $W/fu/r{}.out"
for v in "-w" "-ffp-contract=fast" "-ffast-math" "-ffp-contract=fast -fno-vectorize"; do
  rm -rf $W/fu/o; mkdir -p $W/fu/o; $R 120 $G -w $v --outdir $W/fu/o $W/fu/s*.c >/dev/null 2>&1; n=0
  for i in $(seq 1 24); do gcc $W/fu/o/s$i.o -lm -o $W/fu/g 2>/dev/null && timeout 30 $W/fu/g 2>/dev/null | cmp -s - $W/fu/r$i.out && n=$((n+1)) || echo "      seed $i differs"; rm -f $W/fu/g; done
  [ $n = 24 ] && ok "random programs around a*b+c [$v]" || bad "random programs around a*b+c [$v]"
done
# Floating-point values in a part of the frame that pointers reach (GPUCC_XMEM): tests/hip/xmem.c and fuzz_xmem.py.
gcc -O1 -w -ffp-contract=off tests/hip/xmem.c -o $W/xmem.g && $W/xmem.g > $W/xmem.out
gcc -O1 -w tests/hip/symrpark.c -o $W/symrpark.g; $R 60 $G -w tests/hip/symrpark.c -o $W/symrpark.n >/dev/null 2>&1; cmp -s <($W/symrpark.g) <($W/symrpark.n 2>/dev/null) && ok "a value parked where the address of an object was" || bad "a value parked where the address of an object was"
mkdir -p $W/fm; for i in $(seq 1 24); do python3 tests/hip/fuzz_xmem.py $i > $W/fm/s$i.c; done
seq 1 24 | xargs -P 8 -I{} sh -c "gcc -O1 -w -ffp-contract=off $W/fm/s{}.c -lm -o $W/fm/r{} && timeout 30 $W/fm/r{} > $W/fm/r{}.out"
for v in "A=1" "GPUCC_XMEM=0" "GPUCC_OPT2_BIG=100"; do
  rm -f $W/xmem.n; env $v $R 60 $G -w tests/hip/xmem.c -o $W/xmem.n >/dev/null 2>&1; $W/xmem.n 2>/dev/null | cmp -s - $W/xmem.out && ok "remembered floating-point values [$v]" || bad "remembered floating-point values [$v]"
  rm -rf $W/fm/o; mkdir -p $W/fm/o; env $v $R 120 $G --outdir $W/fm/o $W/fm/s*.c >/dev/null 2>&1; n=0
  for i in $(seq 1 24); do gcc $W/fm/o/s$i.o -lm -o $W/fm/g 2>/dev/null && timeout 30 $W/fm/g 2>/dev/null | cmp -s - $W/fm/r$i.out && n=$((n+1)) || echo "      seed $i differs"; rm -f $W/fm/g; done
  [ $n = 24 ] && ok "random programs, remembered floating-point values [$v]" || bad "random programs, remembered floating-point values [$v]"
done
# -fprofile (docs/profile.md): instrumented programs print what plain ones print, twice, and the profile of
# tests/hip/prof.c after two runs is exactly twice tests/hip/prof.expect. The inline-asm variant sends the
# counters through the host encoder, the top-level-asm variant through the text emitter and `as`.
gcc -O1 -w tests/hip/prof.c -o $W/prof.gcc
(cat tests/hip/prof.c; echo 'int asm_fn(int x) { __asm__ volatile("movl %0, %%eax" : : "r"(x) : "eax"); return x + 1; }') > $W/prof_enc.c
(echo '__asm__(".globl gpucc_asm_marker\n.set gpucc_asm_marker, 1");'; cat tests/hip/prof.c) > $W/prof_as.c
for t in prof prof_enc prof_as loops loopopt mayflags cgoto mathloops coldmix; do
  src=tests/hip/$t.c; [ -f $W/$t.c ] && src=$W/$t.c
  ref=$W/${t%_*}.gcc; rm -f $W/$t.inst $W/$t.prof
  $R 60 $G -fprofile $src -lm -o $W/$t.inst >/dev/null 2>&1
  r=1
  if [ -x $W/$t.inst ]; then
    a=$(GPUCC_PROFILE_FILE=$W/$t.prof $W/$t.inst | awk '{print $1, $2}'); b=$(GPUCC_PROFILE_FILE=$W/$t.prof $W/$t.inst | awk '{print $1, $2}')
    [ "$a" = "$($ref | awk '{print $1, $2}')" ] && [ "$a" = "$b" ] && [ -s $W/$t.prof ] && r=0
  fi
  [ $r = 0 ] && ok "profile: $t instrumented" || bad "profile: $t instrumented"
done
awk 'NR == 1 { print; next } { for (i = 1; i <= NF; i++) if (split($i, kv, "=") == 2 && kv[1] != "sum" && kv[2] ~ /^[0-9]+$/) $i = kv[1] "=" kv[2] * 2; print }' \
  tests/hip/prof.expect > $W/prof.twice
grep -v ' asm_fn ' $W/prof_enc.prof | sed 's/prof_enc\.c/prof.c/' > $W/prof_enc.cmp
sed 's/prof_as\.c/prof.c/' $W/prof_as.prof > $W/prof_as.cmp
cmp -s $W/prof.twice $W/prof.prof && cmp -s $W/prof.twice $W/prof_enc.cmp && cmp -s $W/prof.twice $W/prof_as.cmp && ok "profile: counts" || bad "profile: counts"
# -fprofile-use: recompiled with the profile it just wrote (every consumer on, then the larger loop alignments,
# then a prediction file with an [unverified] section), each program still prints the same; and with the
# consumers switched off the code is the code of a plain compile.
(sed 's/src=measured/src=predicted conf=0.95/' $W/prof.prof; echo '[unverified]'; echo 'noalias prof.c kinds +2 a=x b=i conf=0.5') > $W/prof.hints
for t in prof loops loopopt; do
  for v in "GPUCC_PGO=7:$W/$t.prof" "GPUCC_PGO=63:$W/$t.prof" "GPUCC_PGO=31:$W/$t.prof" "GPUCC_PGO_LOOP_ALIGN=64:$W/$t.prof" "GPUCC_PGO_INLINE_TOKS=2048:$W/$t.prof" "GPUCC_PGO=7:$W/prof.hints"; do
    rm -f $W/$t.use; env ${v%%:*} $R 60 $G -fprofile-use=${v#*:} tests/hip/$t.c -lm -o $W/$t.use >/dev/null 2>&1
    [ -x $W/$t.use ] && [ "$($W/$t.use | awk '{print $1, $2}')" = "$($W/$t.gcc | awk '{print $1, $2}')" ] && ok "profile-use: $t [${v%%:*} ${v##*/}]" || bad "profile-use: $t [${v%%:*} ${v##*/}]"
  done
done
GPUCC_PGO=0 $R 60 $G -fprofile-use=$W/prof.prof -c tests/hip/prof.c -o $W/prof.use0.o >/dev/null 2>&1; $R 60 $G -c tests/hip/prof.c -o $W/prof.def.o >/dev/null 2>&1
objcopy -O binary --only-section=.text $W/prof.use0.o $W/prof.use0.text 2>/dev/null; objcopy -O binary --only-section=.text $W/prof.def.o $W/prof.def.text 2>/dev/null
[ -s $W/prof.def.text ] && cmp -s $W/prof.use0.text $W/prof.def.text && ok "profile-use: consumers off = plain compile" || bad "profile-use: consumers off = plain compile"
# and with them on, a compile with a profile inlines no less than a plain one (functions with one call place, cold and heavy callees)
rm -f $W/po.*; $R 60 $G -fprofile tests/hip/prof_once.c -o $W/po.inst >/dev/null 2>&1; GPUCC_PROFILE_FILE=$W/po.prof $W/po.inst > $W/po.a 2>&1
$R 60 $G -fprofile-use=$W/po.prof tests/hip/prof_once.c -o $W/po.use >/dev/null 2>&1; $W/po.use > $W/po.b 2>&1; $R 60 $G tests/hip/prof_once.c -o $W/po.def >/dev/null 2>&1
n=$(objdump -d $W/po.def 2>/dev/null | grep -c 'call.*<\(cold_once\|heavy_once\|never_once\|small\)>'); m=$(objdump -d $W/po.use 2>/dev/null | grep -c 'call.*<\(cold_once\|heavy_once\|never_once\|small\)>')
[ -s $W/po.prof ] && [ -s $W/po.a ] && cmp -s $W/po.a $W/po.b && [ "$m" -le "$n" ] && ok "profile-use: inlines what a plain compile does" || bad "profile-use: inlines what a plain compile does ($n, $m calls)"
# the order of the blocks: what never ran stands behind everything that did
rm -f $W/pr.*; gcc -O1 -w tests/hip/prof_order.c -o $W/pr.gcc; $R 60 $G -fprofile tests/hip/prof_order.c -o $W/pr.inst >/dev/null 2>&1; GPUCC_PROFILE_FILE=$W/pr.prof $W/pr.inst > $W/pr.a 2>&1
$R 60 $G -fprofile-use=$W/pr.prof tests/hip/prof_order.c -o $W/pr.use >/dev/null 2>&1
n=$(objdump -d $W/pr.use 2>/dev/null | awk '/<arms>:/{p=1} /^$/{p=0} p' | grep -o '0x\(5a5a\|3c3c\)000[1-7]' | awk '/5a5a/{c++} /3c3c/{if(c)bad=1; h++} END{print (h >= 5 && c >= 4 && !bad) ? "good" : "bad"}')
[ -s $W/pr.prof ] && [ "$($W/pr.gcc)" = "$(cat $W/pr.a)" ] && [ "$($W/pr.gcc)" = "$($W/pr.use)" ] && [ "$n" = good ] && ok "profile-use: what never ran stands behind the rest" || bad "profile-use: what never ran stands behind the rest ($n)"
# registers by measured frequencies: other code, same result
GPUCC_PGO=15 $R 60 $G -fprofile-use=$W/pr.prof tests/hip/prof_order.c -o $W/pr.15 >/dev/null 2>&1; GPUCC_PGO=31 $R 60 $G -fprofile-use=$W/pr.prof tests/hip/prof_order.c -o $W/pr.31 >/dev/null 2>&1
[ "$($W/pr.15)" = "$($W/pr.gcc)" ] && [ "$($W/pr.31)" = "$($W/pr.gcc)" ] && ! cmp -s <(objdump -d $W/pr.15 | tail -n +4) <(objdump -d $W/pr.31 | tail -n +4) && ok "profile-use: registers by measured frequencies" || bad "profile-use: registers by measured frequencies"
# random programs: instrumented, then compiled with what they counted
rm -rf $W/pf; mkdir -p $W/pf/i $W/pf/u; for i in $(seq 1 16); do python3 tests/hip/fuzz_front.py 7$i 40 > $W/pf/a$i.c; python3 tests/hip/fuzz_frame.py 7$i > $W/pf/b$i.c; done
seq 1 16 | xargs -P 4 -I{} sh -c "for k in a b; do gcc -O1 -w $W/pf/\${k}{}.c -lm -o $W/pf/\${k}{}.g && timeout 30 $W/pf/\${k}{}.g > $W/pf/\${k}{}.out 2>&1; done"
$R 200 $G -w -fprofile --outdir $W/pf/i $W/pf/*.c >/dev/null 2>&1; gcc -O1 -w -c src/rt/gpucc_prof_rt.c -o $W/pf/rt.o; n=0; m=0
for k in a b; do for i in $(seq 1 16); do gcc $W/pf/i/$k$i.o $W/pf/rt.o -lm -o $W/pf/x 2>/dev/null && GPUCC_PROFILE_FILE=$W/pf/all.prof timeout 60 $W/pf/x 2>&1 | cmp -s - $W/pf/$k$i.out && n=$((n+1)) || echo "      $k$i differs (instrumented)"; rm -f $W/pf/x; done; done
$R 200 $G -w -fprofile-use=$W/pf/all.prof --outdir $W/pf/u $W/pf/*.c > $W/pf/u.log 2>&1
for k in a b; do for i in $(seq 1 16); do gcc $W/pf/u/$k$i.o -lm -o $W/pf/x 2>/dev/null && timeout 60 $W/pf/x 2>&1 | cmp -s - $W/pf/$k$i.out && m=$((m+1)) || echo "      $k$i differs (profile used)"; rm -f $W/pf/x; done; done
[ $n = 32 ] && [ $m = 32 ] && ! grep -q "is not as it was" $W/pf/u.log && ok "profile: 32 random programs" || bad "profile: 32 random programs ($n, $m)"
# without names: the counts go to gpucc.prof beside the objects, -fprofile-use finds them there, a changed function is left out with one line,
# and a compile without the option takes no notice of the file
ap=$W/ap; rm -rf $ap; mkdir -p $ap/o $ap/run $ap/away; cp tests/hip/prof_order.c $ap/po.c; tx() { objcopy -O binary --only-section=.text $1 $1.text 2>/dev/null; cat $1.text; }
$R 60 $G -fprofile -c $ap/po.c -o $ap/o/po.o >/dev/null 2>&1; $R 60 $G -fprofile $ap/o/po.o -o $ap/prog >/dev/null 2>&1; (cd $ap/run && ../prog > ../a.txt 2>&1)
$R 60 $G -fprofile-use -c $ap/po.c -o $ap/o/u.o > $ap/u.log 2>&1; $R 60 $G -fprofile-use=$ap/o/gpucc.prof -c $ap/po.c -o $ap/away/u.o >/dev/null 2>&1
$R 60 $G -c $ap/po.c -o $ap/o/p.o > $ap/p.log 2>&1; $R 60 $G -c $ap/po.c -o $ap/away/p.o >/dev/null 2>&1; r=""
[ -s $ap/o/gpucc.prof ] && [ -z "$(ls $ap/run)" ] && [ "$(cat $ap/a.txt)" = "$($W/pr.gcc)" ] || r="$r place"
[ -s $ap/o/u.o ] && [ ! -s $ap/u.log ] && cmp -s <(tx $ap/o/u.o) <(tx $ap/away/u.o) && ! cmp -s <(tx $ap/o/u.o) <(tx $ap/o/p.o) || r="$r found"
[ -s $ap/o/p.o ] && [ ! -s $ap/p.log ] && cmp -s <(tx $ap/o/p.o) <(tx $ap/away/p.o) || r="$r plain"
sed -i 's/do { for (unsigned i = 0/do { h++; for (unsigned i = 0/' $ap/po.c; $R 60 $G -fprofile-use -c $ap/po.c -o $ap/o/c.o > $ap/c.log 2>&1
[ "$(wc -l < $ap/c.log)" = 1 ] && grep -q "'rounds' is not as it was" $ap/c.log || r="$r notice"
$R 60 $G -fprofile -c $ap/po.c -o $ap/o/po.o >/dev/null 2>&1; $R 60 $G -fprofile $ap/o/po.o -o $ap/prog >/dev/null 2>&1; (cd $ap/run && ../prog > /dev/null 2>&1)
grep -q "^fn po.c rounds entries=50 " $ap/o/gpucc.prof && grep -q "^fn po.c arms entries=2 " $ap/o/gpucc.prof || r="$r again"
$R 60 $G -fprofile-use -c $ap/po.c -o $ap/away/n.o > $ap/n.log 2>&1; [ -s $ap/away/n.o ] && [ "$(wc -l < $ap/n.log)" = 1 ] && cmp -s <(tx $ap/away/n.o) <($R 60 $G -c $ap/po.c -o $ap/away/m.o >/dev/null 2>&1; tx $ap/away/m.o) || r="$r missing"
[ -z "$r" ] && ok "profile: beside the objects, found without a name" || bad "profile: beside the objects, found without a name:$r"
# The local-aggregate and frame tests again without opt2 (what the code generator emits must be right on
# its own, and the older register promotion then sees it), and with the frame kept (GPUCC_OPT2 bit 25 off).
for v in "GPUCC_OPT2=0" "GPUCC_OPT2=0xFDFFFFFF"; do
  for t in subscript localagg leaf loopopt rotate; do
    rm -f $W/$t.v; env $v $R 120 $G tests/hip/$t.c -lm -o $W/$t.v >/dev/null 2>&1
    [ -x $W/$t.v ] && [ "$($W/$t.gcc)" = "$($W/$t.v)" ] && ok "$t [$v]" || bad "$t [$v]"
  done
done
# The same loop test through the two host assembler back ends (a TU with inline asm is not encoded on the GPU):
# top-level asm goes through the text emitter and `as`, an asm statement with operands through the in-process encoder.
(echo '__asm__(".globl gpucc_asm_marker\n.set gpucc_asm_marker, 1");'; cat tests/hip/loopopt.c) > $W/loopopt_as.c
(cat tests/hip/loopopt.c; echo 'int asm_fn(int x) { __asm__ volatile("movl %0, %%eax" : : "r"(x) : "eax"); return x + 1; }') > $W/loopopt_enc.c
for t in loopopt_as loopopt_enc; do
  $R 60 $G $W/$t.c -lm -o $W/$t.gpu >/dev/null 2>&1
  [ -x $W/$t.gpu ] && [ "$($W/loopopt.gcc)" = "$($W/$t.gpu)" ] && ok "$t" || bad "$t"
done
# The in-line math test (sqrtsd / sqrtss, a conditional library call) through the same two host back ends,
# and with the optimizer off.
(echo '__asm__(".globl gpucc_asm_marker3\n.set gpucc_asm_marker3, 1");'; cat tests/hip/mathinline.c) > $W/mathinline_as.c
(cat tests/hip/mathinline.c; echo 'int asm_fn(int x) { __asm__ volatile("movl %0, %%eax" : : "r"(x) : "eax"); return x + 1; }') > $W/mathinline_enc.c
for t in mathinline_as mathinline_enc; do
  $R 60 $G $W/$t.c -lm -o $W/$t.gpu >/dev/null 2>&1
  [ -x $W/$t.gpu ] && [ "$($W/mathinline.gcc)" = "$($W/$t.gpu)" ] && ok "$t" || bad "$t"
done
rm -f $W/mathinline.v; GPUCC_OPT2=0 $R 60 $G tests/hip/mathinline.c -lm -o $W/mathinline.v >/dev/null 2>&1
[ -x $W/mathinline.v ] && [ "$($W/mathinline.gcc)" = "$($W/mathinline.v)" ] && ok "mathinline [GPUCC_OPT2=0]" || bad "mathinline [GPUCC_OPT2=0]"
# The tidy test (jump tables among others) through the same two host back ends.
(echo '__asm__(".globl gpucc_asm_marker2\n.set gpucc_asm_marker2, 1");'; cat tests/hip/tidy.c) > $W/tidy_as.c
(cat tests/hip/tidy.c; echo 'int asm_fn(int x) { __asm__ volatile("movl %0, %%eax" : : "r"(x) : "eax"); return x + 1; }') > $W/tidy_enc.c
for t in tidy_as tidy_enc; do
  $R 60 $G $W/$t.c -lm -o $W/$t.gpu >/dev/null 2>&1
  [ -x $W/$t.gpu ] && [ "$($W/tidy.gcc)" = "$($W/$t.gpu)" ] && ok "$t" || bad "$t"
done
# Computed goto (tests/hip/cgoto.c: labels inside loops, `if` arms and blocks, a switch beside the dispatch)
# with the optimizer off, with the frame kept, without the loop stage, with the compare-chain dispatch of
# -mcmodel=kernel, with the vectoriser, and through the two host back ends.
(echo '__asm__(".globl gpucc_asm_marker3\n.set gpucc_asm_marker3, 1");'; cat tests/hip/cgoto.c) > $W/cgoto_as.c
(cat tests/hip/cgoto.c; echo 'int asm_fn(int x) { __asm__ volatile("movl %0, %%eax" : : "r"(x) : "eax"); return x + 1; }') > $W/cgoto_enc.c
for v in "GPUCC_OPT2=0:tests/hip/cgoto.c" "GPUCC_OPT2=0xFDFFFFFF:tests/hip/cgoto.c" "GPUCC_OPT2=0xFF0FFFFF:tests/hip/cgoto.c" \
         "X=1:-mcmodel=kernel tests/hip/cgoto.c" "X=1:-fvectorize tests/hip/cgoto.c" "X=1:$W/cgoto_as.c" "X=1:$W/cgoto_enc.c"; do
  rm -f $W/cgoto.v; env ${v%%:*} $R 60 $G ${v#*:} -o $W/cgoto.v >/dev/null 2>&1
  n="cgoto [$(echo "$v" | sed "s|X=1:||; s|$W/||; s|:tests/hip/cgoto.c||; s| tests/hip/cgoto.c||")]"
  [ -x $W/cgoto.v ] && [ "$($W/cgoto.gcc)" = "$($W/cgoto.v)" ] && ok "$n" || bad "$n"
done
# In-line math in loops (tests/hip/mathloops.c) with the vectoriser, which has its own sqrt / fabs forms.
rm -f $W/mathloops.v; $R 60 $G -fvectorize tests/hip/mathloops.c -lm -o $W/mathloops.v >/dev/null 2>&1
[ -x $W/mathloops.v ] && [ "$($W/mathloops.gcc)" = "$($W/mathloops.v)" ] && ok "mathloops [-fvectorize]" || bad "mathloops [-fvectorize]"
# ... and compiled the way kernel code is (compare chains, frames kept, no red zone).
rm -f $W/cgoto.k.o $W/cgoto.k; $R 60 $G -mcmodel=kernel -mno-sse -mno-mmx -mno-red-zone -fno-pie -c tests/hip/cgoto.c -o $W/cgoto.k.o >/dev/null 2>&1 && gcc -no-pie $W/cgoto.k.o -o $W/cgoto.k 2>/dev/null
[ -x $W/cgoto.k ] && [ "$($W/cgoto.gcc)" = "$($W/cgoto.k)" ] && ok "cgoto [kernel flags]" || bad "cgoto [kernel flags]"
# The combiner's memory-operand ops through the same two host back ends.
(echo '__asm__(".globl gpucc_asm_marker4\n.set gpucc_asm_marker4, 1");'; cat tests/hip/combine.c) > $W/combine_as.c
(cat tests/hip/combine.c; echo 'int asm_fn(int x) { __asm__ volatile("movl %0, %%eax" : : "r"(x) : "eax"); return x + 1; }') > $W/combine_enc.c
for t in combine_as combine_enc; do
  $R 60 $G $W/$t.c -lm -o $W/$t.gpu >/dev/null 2>&1
  [ -x $W/$t.gpu ] && [ "$($W/combine.gcc)" = "$($W/$t.gpu)" ] && ok "$t" || bad "$t"
done
if [ -d $B/zlib-1.3.1 ]; then
  mkdir -p $W/z; ZF=$(ls $B/zlib-1.3.1/*.c | grep -v "example.c\|minigzip.c")
  $R 120 $G --outdir $W/z -I$B/zlib-1.3.1 -DHAVE_UNISTD_H -D_LARGEFILE64_SOURCE=1 $ZF >/dev/null 2>&1
  gcc -O2 -I$B/zlib-1.3.1 tests/hip/zlib_roundtrip.c $W/z/*.o -o $W/z/exe 2>/dev/null && timeout 60 $W/z/exe >/dev/null 2>&1 && ok zlib || bad zlib
fi
if [ -d $B/zstd-1.5.6 ]; then
  # zstd in its GCC-compatible configuration (as scripts/bench_runtime_hip.py builds it): every file must compile.
  # (32 separate compiles: the check most exposed to a stall. A file that fails is named with the exit
  #  status: 124 = timed out, and the time limit includes the wait for the GPU lock; 139 = SIGSEGV, which
  #  is what the HIP runtime does when it cannot write its files under $TMPDIR; 134 = abort.)
  mkdir -p $W/zs; ZS=$B/zstd-1.5.6/lib; zs_ok=1; zs_why=
  for f in $(find $ZS -name "*.c" | grep -v /legacy/ | sort); do
    $R 120 $G -c -I$ZS -I$ZS/common -DZSTD_DISABLE_ASM -DXXH_NAMESPACE=ZSTD_ -D__GNUC__=4 -D__GNUC_MINOR__=8 $f -o $W/zs/$(basename $f .c).o >/dev/null 2>&1 || { zs_why="$zs_why $(basename $f): exit $?;"; zs_ok=0; }
  done
  [ $zs_ok = 1 ] && gcc -O2 -I$ZS tests/hip/zstd_roundtrip.c $W/zs/*.o -lpthread -o $W/zs/exe 2>/dev/null && timeout 60 $W/zs/exe >/dev/null 2>&1 && ok zstd || bad "zstd${zs_why:+ (compile:$zs_why)}"
fi
if [ -d $B/lua-5.4.7 ]; then
  mkdir -p $W/lg $W/lc; LF=$(ls $B/lua-5.4.7/src/*.c | grep -v luac.c)
  $R 120 $G --outdir $W/lg -I$B/lua-5.4.7/src -DLUA_USE_POSIX $LF >/dev/null 2>&1; gcc $W/lg/*.o -lm -o $W/lua_gpu 2>/dev/null
  (cd $W/lc && printf '%s\n' $LF | xargs -P 8 -n 4 gcc -O2 -w -c -I$B/lua-5.4.7/src -DLUA_USE_POSIX; gcc *.o -lm -o $W/lua_gcc)
  timeout 60 $W/lua_gcc tests/hip/lua_mix.lua >$W/lua.gcc.out 2>&1; timeout 60 $W/lua_gpu tests/hip/lua_mix.lua >$W/lua.gpu.out 2>&1
  cmp -s $W/lua.gcc.out $W/lua.gpu.out && ok lua || bad lua
fi
if [ -d $B/sqlite-amalgamation-3470200 ]; then
  Q=$B/sqlite-amalgamation-3470200; SF="-I$Q -D_GNU_SOURCE -DSQLITE_THREADSAFE=1 -DSQLITE_OMIT_LOAD_EXTENSION $Q/sqlite3.c $Q/shell.c"; mkdir -p $W/sg
  $R 120 $G --outdir $W/sg $SF >/dev/null 2>&1; gcc $W/sg/*.o -lm -lpthread -ldl -o $W/sql_gpu 2>/dev/null
  gcc -O1 -w $SF -lm -lpthread -ldl -o $W/sql_gcc
  timeout 120 $W/sql_gcc :memory: < tests/hip/sqlite_mix.sql >$W/sql.gcc.out 2>&1; timeout 120 $W/sql_gpu :memory: < tests/hip/sqlite_mix.sql >$W/sql.gpu.out 2>&1
  cmp -s $W/sql.gcc.out $W/sql.gpu.out && ok sqlite || bad sqlite
fi
if [ -d $B/mbedtls-2.28.9 ]; then
  # mbedTLS SHA-256 (sha256.c and platform_util.c from gpucc): digest must equal that of a gcc build.
  M=$B/mbedtls-2.28.9; MF="-I$M/include -I$M/library -D_POSIX_C_SOURCE=200112L"; mkdir -p $W/mb
  $R 120 $G --outdir $W/mb $MF $M/library/sha256.c $M/library/platform_util.c >/dev/null 2>&1
  gcc -O2 -I$M/include tests/hip/sha256_bench.c $W/mb/*.o -o $W/sha_gpu 2>/dev/null
  gcc -O1 -w $MF tests/hip/sha256_bench.c $M/library/sha256.c $M/library/platform_util.c -o $W/sha_gcc
  [ -x $W/sha_gpu ] && [ -n "$($W/sha_gcc)" ] && [ "$($W/sha_gcc)" = "$(timeout 60 $W/sha_gpu)" ] && ok sha256 || bad sha256
fi
# Reduced wrong-code cases that were fixed (tests/hip/correct/*.c): stdout and exit code must equal
# those of the gcc build.
for f in tests/hip/correct/*.c; do
  t=c_$(basename $f .c)
  gcc -O1 -w $f -o $W/$t.gcc -lm -pthread && $R 60 $G -c $f -o $W/$t.o >/dev/null 2>&1 && gcc $W/$t.o -o $W/$t.gpu -lm -pthread 2>/dev/null
  [ -x $W/$t.gpu ] && [ "$($W/$t.gcc 2>&1; echo "exit $?")" = "$(timeout 20 $W/$t.gpu 2>&1; echo "exit $?")" ] && ok "$t" || bad "$t"
done
# Symbol tables and -fcommon (prints its own ok/FAIL lines).
tests/hip/objchecks.sh $G $W || fail=1
# The same for code compiled the way the Linux kernel is (tests/hip/kernel/*.c): -mcmodel=kernel switches on
# front-end paths (known-constant locals across branches, no inlining) that hosted builds never take.
for f in tests/hip/kernel/*.c; do
  t=k_$(basename $f .c)
  gcc -O1 -w $f -o $W/$t.gcc && $R 60 $G -mcmodel=kernel -mno-sse -mno-mmx -mno-red-zone -fno-pie -c $f -o $W/$t.o >/dev/null 2>&1 && gcc -no-pie $W/$t.o -o $W/$t.gpu 2>/dev/null
  [ -x $W/$t.gpu ] && [ "$($W/$t.gcc 2>&1; echo "exit $?")" = "$(timeout 20 $W/$t.gpu 2>&1; echo "exit $?")" ] && ok "$t" || bad "$t"
done
# Kernel mode rules on the object of tests/hip/kernel/mode_rules.c (the cf_* list in src/common.cuh): no jump
# through a register (no jump table), no XMM / VEX, no instruction-set extension, nothing addressed below
# the stack pointer (no red zone), 16-byte function alignment and no NOP padding in front of loops, the
# static helper not inlined, memcpy left to the kernel's own. A hosted compile of the same file does use
# a jump table, so the checks have something to find.
kd() { objdump -d --no-show-raw-insn $1; }
if [ -s $W/k_mode_rules.o ] && $R 60 $G -c tests/hip/kernel/mode_rules.c -o $W/k_mode_rules.hosted.o >/dev/null 2>&1 &&
   kd $W/k_mode_rules.hosted.o | grep -q 'jmp  *\*%r' &&
   ! kd $W/k_mode_rules.o | grep -q -E 'jmp +\*%r|%[xy]mm|-0x[0-9a-f]+\(%rsp\)|nopw|nopl|data16' &&
   ! kd $W/k_mode_rules.o | awk -F'\t' 'NF >= 2 { split($2, a, " "); print a[1] }' | grep -q -E -x 'shlx|shrx|sarx|rorx|andn|lzcnt|tzcnt|popcnt|movbe|v[a-z][a-z0-9]*' &&
   [ "$(objdump -h $W/k_mode_rules.o | awk '$2 == ".text" { print $7 }')" = "2**4" ] &&
   nm $W/k_mode_rules.o | grep -q ' t helper_mix$' && objdump -dr $W/k_mode_rules.o | grep -q 'R_X86_64_P[LC][T3][32].*memcpy'; then
  ok "kernel mode: no jump tables, SSE, extensions, red zone, padding, inlining or in-line memcpy"
else bad "kernel mode: no jump tables, SSE, extensions, red zone, padding, inlining or in-line memcpy"; fi
# No relocation slot may be listed twice (a relocating loader would apply its offset twice).
readelf -rW $W/k_struct_init_relocs.o 2>/dev/null | awk '/^Relocation section/ { s = $3; n++ } /^[0-9a-f]+ +[0-9a-f]+ R_/ { if (seen[s $1]++) d++ } END { exit !(n > 0 && d == 0) }' \
  && ok "no duplicate relocations" || bad "no duplicate relocations"
# What gpucc cannot compile correctly it must refuse (tests/hip/correct/errors/*.c): non-zero exit, a
# message naming the file and the reason given on the test's first line, and no object left behind.
for f in tests/hip/correct/errors/*.c; do
  t=e_$(basename $f .c); want=$(head -1 $f | sed -n 's|^// ERROR: ||p')
  $R 60 $G -c $f -o $W/$t.o >$W/$t.log 2>&1; rc=$?
  [ $rc != 0 ] && [ $rc != 124 ] && [ ! -e $W/$t.o ] && grep -q "gpucc: error: $f: .*$want" $W/$t.log && ok "$t" || bad "$t"
done
# Speed guard: executed instructions of the programs built above must not rise more than 3% over
# tests/hip/perf_baseline.txt (instruction counts do not depend on machine load). Skipped when hardware
# counters are not available.
if gcc -O2 tests/hip/icount.c -o $W/icount 2>/dev/null && [ "$($W/icount true 2>&1 | tail -1)" -gt 0 ] 2>/dev/null; then
  perf_chk() { # name command...
    local name=$1; shift
    local base=$(awk -v n=$name '$1 == n {print $2}' tests/hip/perf_baseline.txt)
    local got=$($W/icount "$@" 2>&1 >/dev/null | tail -1)
    if [ -z "$base" ] || [ -z "$got" ] || [ "$got" -le 0 ] 2>/dev/null; then bad "perf $name (no count)"; return; fi
    if [ $((got * 100)) -gt $((base * 103)) ]; then bad "perf $name: $got instructions, baseline $base (+$(( (got - base) * 100 / base ))%)"
    elif [ $((got * 100)) -lt $((base * 97)) ]; then ok "perf $name: $got instructions, $(( (base - got) * 100 / base ))% below baseline $base: lower the baseline"
    else ok "perf $name: $got instructions (baseline $base)"; fi
  }
  [ -x $W/loops.gpu ] && perf_chk loops $W/loops.gpu
  [ -x $W/zs/exe ] && perf_chk zstd $W/zs/exe
  [ -x $W/lua_gpu ] && perf_chk lua $W/lua_gpu tests/hip/lua_mix.lua
  [ -x $W/sql_gpu ] && perf_chk sqlite sh -c "$W/sql_gpu :memory: < tests/hip/sqlite_mix.sql"
  [ -x $W/sha_gpu ] && perf_chk sha256 $W/sha_gpu
else
  echo "skip  perf (no hardware counters)"
fi
# The opt-in language-model flags, without a model (docs/llm-flags.md).
m=$(tests/hip/llmflags.sh $G $W/llm 2>&1) && ok "llm flags" || bad "llm flags: $m"
# Same input, same object: 20 two-file compiles must give one b.o (see tests/hip/nondet/run.sh).
tests/hip/nondet/run.sh $G 20 >/dev/null 2>&1 && ok "nondet: one object in 20 runs" || bad nondet
# Same input, same code on large inputs too: sqlite3.c, zstd_compress.c and lvm.c, five compiles each.
tests/hip/determinism.sh $G 5 > $W/determinism.log 2>&1 && ok "determinism: $(grep -c '^ok' $W/determinism.log) large files, one .text each in 5 compiles" || { bad determinism; grep -A6 FAIL $W/determinism.log; }
# One batch, one code, whatever the GPU memory held before.
tests/hip/batch/run.sh $G > $W/batch.log 2>&1 && ok "batch: $(sed 's/^ok *//' $W/batch.log)" || { bad batch; grep FAIL $W/batch.log; }
# The device code of this build has no vector write in front of a lane re-enable (docs/amd-toolchain.md).
tests/hip/execjoin/run.sh $G > $W/execjoin.log 2>&1 && ok "exec-join: $(grep -c '^ok' $W/execjoin.log) checks" || { bad exec-join; grep FAIL $W/execjoin.log; }
# The HSA runtime's event threads start after its initialisation, whatever the scheduler does (docs/amd-toolchain.md).
tests/hip/rtstart/run.sh $G > $W/rtstart.log 2>&1 && ok "runtime start: $(grep -c '^ok' $W/rtstart.log) compiles" || { bad "runtime start"; grep FAIL $W/rtstart.log; }
GPUCC=$G tests/hip/onecall.sh 10 > $W/onecall.log 2>&1 && ok "onecall: calls that only read, once per loop" || { bad onecall; grep FAIL $W/onecall.log; }
# -fidle-cores (its own report: tests/hip/idle/run.sh)
tests/hip/idle/run.sh $G $W/idle > $W/idle.log 2>&1 && ok "idle-cores: $(grep -c '^ok' $W/idle.log) checks" || { bad idle-cores; grep FAIL $W/idle.log; }
# -fgpu-offload (needs the run-time library: runtime/build.sh; its own report: tests/hip/offload/run.sh)
tests/hip/offload/run.sh $G > $W/offload.log 2>&1 && ok "gpu-offload: $(grep -c '^ok' $W/offload.log) checks" || { bad gpu-offload; grep FAIL $W/offload.log; }
# Small pointers compared in loops (gpu_ir_p32cmp.cuh): right with data low and in the window, with the stage and without; fewer decodings with it.
gcc -O1 -w tests/hip/p32cmp.c -o $W/p32cmp.gcc && $W/p32cmp.gcc > $W/p32cmp.ref; n=0
for v in 1 0; do rm -f $W/p32cmp$v; GPUCC_P32CMP=$v $R 60 $G -w tests/hip/p32cmp.c -o $W/p32cmp$v >/dev/null 2>&1; for m in - 0; do GPUCC_PTR32_LOW_MB=${m#-} $W/p32cmp$v 2>/dev/null | cmp -s - $W/p32cmp.ref && [ -s $W/p32cmp.ref ] && n=$((n+1)); done; done
js() { objdump -d --no-show-raw-insn $W/p32cmp$1 | awk "/<$2>:/,/^\$/" | grep -cw js; }
[ $n = 4 ] && [ "$(for f in in_array not_in last two nested member; do echo $(js 1 $f):$(js 0 $f); done | xargs)" = "1:2 1:2 0:1 0:2 0:1 3:3" ] && ok "small pointers compared as they are stored" || bad "small pointers compared as they are stored ($n of 4; $(for f in in_array not_in last two nested member; do echo $(js 1 $f):$(js 0 $f); done | xargs))"
# 32-bit pointers (docs/ptr32.md): every use, every refused use, the range test; random structures.
tests/hip/ptr32.sh $G > $W/ptr32.log 2>&1 && ok "ptr32: $(grep -c '^ok' $W/ptr32.log) checks" || { bad ptr32; grep FAIL $W/ptr32.log; }
tests/hip/ptr32_select.sh $G > $W/ptr32_select.log 2>&1 && ok "ptr32 selection: $(grep -c '^ok' $W/ptr32_select.log) programs" || { bad "ptr32 selection"; grep FAIL $W/ptr32_select.log; }
# the same with every file read in three shares that are then joined, as large files are
GPUCC_PTR32_SPLIT=3 tests/hip/ptr32_select.sh $G > $W/ptr32_split.log 2>&1 && ok "ptr32 selection, in shares: $(grep -c '^ok' $W/ptr32_split.log) programs" || { bad "ptr32 selection, in shares"; grep FAIL $W/ptr32_split.log; }
python3 tests/hip/fuzz_ptr32_select.py --seeds 30 $G > $W/fuzz_ptr32_select.log 2>&1 && ok "$(tail -1 $W/fuzz_ptr32_select.log)" || { bad fuzz_ptr32_select; head -5 $W/fuzz_ptr32_select.log; }
GPUCC_PTR32_SPLIT=3 python3 tests/hip/fuzz_ptr32_select.py --start 7000 --seeds 20 $G > $W/fuzz_ptr32_split.log 2>&1 && ok "in shares: $(tail -1 $W/fuzz_ptr32_split.log)" || { bad "fuzz_ptr32_select, in shares"; head -5 $W/fuzz_ptr32_split.log; }
GPUCC_PTR32_SPLIT=5 python3 tests/hip/fuzz_ptr32_select.py --trap 43 --start 91000 --seeds 10 $G > $W/fuzz_ptr32_43.log 2>&1 && ok "arrays through retyped memory, in shares: $(tail -1 $W/fuzz_ptr32_43.log)" || { bad "fuzz_ptr32_select --trap 43, in shares"; head -5 $W/fuzz_ptr32_43.log; }
tests/hip/link_step.sh $G > $W/link_step.log 2>&1 && ok "link step: $(grep -c '^ok' $W/link_step.log) checks" || { bad "link step"; grep FAIL $W/link_step.log; }
# compile time: fails when the analysis has become much slower, prints what whole programs cost
python3 tests/hip/compile_time.py $G > $W/compile_time.log 2>&1 || bad "compile time of small pointers"; cat $W/compile_time.log
for f in 34 10 4; do   # their allocator, with threads
  gcc -O2 -w tests/hip/ptr32_malloc.c $(dirname $G)/libgpucc_ptr32_${f}g.a -o $W/p32m$f -lpthread 2>/dev/null
  low=2; [ $f = 4 ] && low=   # (4g has one area: when that is full, malloc gives NULL, which this test does not expect)
  [ "$(timeout 60 $W/p32m$f)" = "malloc ok" ] && [ "$(GPUCC_PTR32_LOW_MB=$low timeout 60 $W/p32m$f)" = "malloc ok" ] && ok "ptr32 malloc [${f}g]" || bad "ptr32 malloc [${f}g]"
done
for f in 34g 10g 4g; do
  python3 tests/hip/fuzz_ptr32.py --form $f --seeds 5 $G > $W/fuzz_ptr32.log 2>&1 && ok "$(tail -1 $W/fuzz_ptr32.log) [$f]" || { bad "fuzz_ptr32 [$f]"; head -5 $W/fuzz_ptr32.log; }
done
# the same source, the same object (its own report: tests/hip/sameobj.sh)
tests/hip/sameobj.sh $G > $W/sameobj.log 2>&1 && ok "same object: $(grep -c '^ok' $W/sameobj.log) checks" || { bad sameobj; grep FAIL $W/sameobj.log; }

# Loop vectoriser (-fvectorize; its own report: tests/hip/vector/run.sh)
tests/hip/vector/run.sh $G > $W/vector.log 2>&1 && ok "vectorize: $(grep -c '^ok' $W/vector.log) checks" || { bad vectorize; grep FAIL $W/vector.log; }
# Target table (docs/target.md). The instruction-set consumers (tests/hip/target_isa.c) give gcc's output
# for the default target and for generic, and through the text emitter (top-level asm); the alignment rules
# keep the loop test right; generic output is baseline x86-64 and differs from the default target's only
# where a consumer acts (tests/hip/target_check.sh; zstd is left to a stand-alone run of that script).
gcc -O1 -w tests/hip/target_isa.c -o $W/target_isa.gcc
(echo '__asm__(".globl gpucc_asm_marker4\n.set gpucc_asm_marker4, 1");'; cat tests/hip/target_isa.c) > $W/target_isa_as.c
for v in "znver4:target_isa" "generic:target_isa" "znver4:target_isa_as" "native:target_isa"; do
  t=${v#*:}; src=tests/hip/$t.c; [ -f $W/$t.c ] && src=$W/$t.c
  rm -f $W/$t.gpu; $R 60 $G --target=${v%%:*} $src -o $W/$t.gpu >/dev/null 2>&1
  [ -x $W/$t.gpu ] && [ "$($W/target_isa.gcc)" = "$($W/$t.gpu)" ] && ok "target: $t [${v%%:*}]" || bad "target: $t [${v%%:*}]"
done
for v in "znver4,func_align=64,loop_align=32" "generic,func_align=64,loop_align=64,loop_align_max_pad=7" "znver4,func_align=32,func_pad=5,loop_align=16,loop_align_max_pad=3" \
         "znver4,memcpy_inline_max=256,jtab_min_cases=3,jtab_density=16,cmov_max_ops=0"; do
  for t in loopopt memops switch tidy cgoto; do
    rm -f $W/$t.tg; $R 60 $G --target=$v tests/hip/$t.c -lm -o $W/$t.tg >/dev/null 2>&1
    [ -x $W/$t.tg ] && [ "$($W/$t.gcc)" = "$($W/$t.tg)" ] && ok "target: $t [$v]" || bad "target: $t [$v]"
  done
done
# GPUCC_OPT2B bit 5 off: no instruction selection for the target's extensions on the final IR (the code
# generator's popcnt stays), same output.
rm -f $W/target_isa.b5 $W/target_isa.z5; GPUCC_OPT2B=-0x20 $R 60 $G --target=znver4 tests/hip/target_isa.c -o $W/target_isa.b5 >/dev/null 2>&1
$R 60 $G --target=znver4 tests/hip/target_isa.c -o $W/target_isa.z5 >/dev/null 2>&1
[ -x $W/target_isa.b5 ] && [ "$($W/target_isa.gcc)" = "$($W/target_isa.b5)" ] &&
  ! objdump -d --no-show-raw-insn $W/target_isa.b5 | awk -F'\t' 'NF >= 2 { split($2, a, " "); print a[1] }' | grep -q -E -x 'shlx|shrx|sarx|rorx|andn|lzcnt|tzcnt|movbe' &&
  objdump -d --no-show-raw-insn $W/target_isa.z5 | grep -q -E 'shlx|rorx|tzcnt' && ok "target: instruction selection off [GPUCC_OPT2B=-0x20]" || bad "target: instruction selection off [GPUCC_OPT2B=-0x20]"
# Kernel mode: no instruction-set extension and no placement beyond 16-byte functions, whatever the target.
rm -f $W/target_k.o; $R 60 $G -mcmodel=kernel -c tests/hip/target_isa.c -o $W/target_k.o >/dev/null 2>&1
[ -s $W/target_k.o ] && ! objdump -d --no-show-raw-insn $W/target_k.o | awk -F'\t' 'NF >= 2 { split($2, a, " "); print a[1] }' | grep -q -E -x 'shlx|shrx|sarx|rorx|andn|lzcnt|tzcnt|popcnt|movbe|v[a-z][a-z0-9]*' &&
  [ "$(objdump -h $W/target_k.o | awk '$2 == ".text" { print $7 }')" = "2**4" ] && ok "target: kernel mode is baseline x86-64, 16-byte alignment" || bad "target: kernel mode is baseline x86-64, 16-byte alignment"
TARGET_CHECK_PROGRAMS="zlib lua mbedtls sqlite" tests/hip/target_check.sh $G > $W/target.log 2>&1 && ok "target: $(grep -c '^ok' $W/target.log) checks of generic output" || { bad "target: generic output"; grep FAIL $W/target.log; }
# gpucc's out-of-memory report (what was asked for, what the device has free, who else is on the GPU),
# provoked by the test switch that fails one allocation; the GPU's memory is never used up for a test.
GPUCC_RUN_LOG= GPUCC_TEST_FAIL_ALLOC=7 $R 60 $G -c tests/hip/leaf.c -o $W/oom.o >$W/oom.log 2>&1; rc=$?
[ $rc != 0 ] && [ $rc != 124 ] && grep -q "GPU out of memory: the failed request was for [0-9]* bytes" $W/oom.log && grep -q "MB free of" $W/oom.log && ok "out-of-memory report" || bad "out-of-memory report"
gf=$(tests/hip/gpufail.sh "$G" 60 2>&1) && ok "GPU calls that fail: $(echo "$gf" | tail -1)" || { bad "GPU calls that fail"; echo "$gf" | head -5; }
# The start-up guard: a crash of the GPU run-time while it starts (provoked by the test switch, 20 ms
# into the start), or a start that never finishes, makes gpucc start again once, and the compile succeeds.
rm -f $W/rt.o; GPUCC_TEST_RT_CRASH=20 $R 60 $G -c tests/hip/leaf.c -o $W/rt.o >$W/rt.log 2>&1; rc=$?
[ $rc = 0 ] && [ -s $W/rt.o ] && grep -q "starting again, once" $W/rt.log && ok "run-time start-up crash: restarted" || bad "run-time start-up crash: restarted"
rm -f $W/rt.o; GPUCC_TEST_RT_HANG=1 GPUCC_RT_START_MAX_S=2 $R 60 $G -c tests/hip/leaf.c -o $W/rt.o >$W/rt.log 2>&1; rc=$?
[ $rc = 0 ] && [ -s $W/rt.o ] && grep -q "did not come up in time.*starting again, once" $W/rt.log && ok "run-time start-up hang: restarted" || bad "run-time start-up hang: restarted"
# What the gpucc processes of this run did, whatever the checks say.
summary=$(awk -F'\t' '{ n++; c[$2]++; if ($5 > mw) mw = $5; w += $5 } END { printf "%d runs: %d ok, %d ok after restarting on a run-time start-up crash, %d non-zero exit, %d crashed, %d timed out, %d gave up waiting for the GPU lock; lock wait %.0f s in total, longest %.1f s", n, c["ok"], c["restarted"], c["fail"], c["crash"], c["timeout"], c["lock-timeout"], w, mw }' $GPUCC_RUN_LOG/invocations.tsv)
echo "gpucc: $summary"
nhard=$(awk -F'\t' '$2 == "crash" || $2 == "timeout" || $2 == "lock-timeout"' $GPUCC_RUN_LOG/invocations.tsv | wc -l)
if [ "$nhard" -gt 0 ]; then
  echo "gpucc: $nhard run(s) aborted or timed out:"
  awk -F'\t' '$2 == "crash" || $2 == "timeout" || $2 == "lock-timeout" { printf "      %s %s exit %s signal %s, lock wait %s s, run %s s: %s\n", $1, $2, $3, $4, $5, $6, substr($8, 1, 200) }' $GPUCC_RUN_LOG/invocations.tsv
  if [ $allow_retry = 0 ]; then fail=1; else echo "gpucc: accepted (--allow-retry)"; fi
fi
[ $fail = 0 ] && { echo "ALL PASSED"; rmdir $GPUCC_RUN_LOG 2>/dev/null; rm -f $GPUCC_RUN_LOG/failures.log; } || { echo "SOME FAILED"; echo "log of every gpucc run: $GPUCC_RUN_LOG"; }
exit $fail
