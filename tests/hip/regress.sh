#!/bin/bash
# Correctness regression for the HIP port and the opt2 / inlining work.
# Usage: tests/hip/regress.sh [path-to-gpucc]   (benchmarks/ must exist: scripts/fetch_benchmarks.sh)
# Every check compares gpucc-built output with gcc-built output, or runs a self-checking suite.
cd "$(dirname "$0")/../.."
G=${1:-$PWD/build-hip/gpucc}
W=${TMPDIR:-/tmp}/gpucc-regress-$$; mkdir -p $W; trap 'rm -rf $W' EXIT
B=$PWD/benchmarks; fail=0
ok()  { echo "ok    $1"; }
bad() { echo "FAIL  $1"; fail=1; }
suite() { # name, flags..., source
  n=$1; shift
  timeout 120 $G "$@" -o $W/$n >/dev/null 2>&1 && timeout 60 $W/$n >$W/$n.out 2>&1 && ok "$n: $(tail -1 $W/$n.out)" || bad "$n"
}
suite c99 tests/c99_torture.c -lm
suite kernel_features -D__GNUC__=13 -funsigned-char tests/kernel_features_test.c
suite asm tests/asm_torture.c
for t in switch structcopy memops loopopt loops localtags inline cmov_zero slots hoist tidy absinline subscript localagg leaf rotate fold2 temps narrow addrslot ptrfold sret asmpad mayflags stages; do
  gcc -O1 -w tests/hip/$t.c -o $W/$t.gcc -lm && timeout 60 $G tests/hip/$t.c -lm -o $W/$t.gpu >/dev/null 2>&1
  # the last column of loops.c is a time: compare name and checksum only
  [ -x $W/$t.gpu ] && [ "$($W/$t.gcc | awk '{print $1, $2}')" = "$($W/$t.gpu | awk '{print $1, $2}')" ] && ok "$t" || bad "$t"
done
# The inlining edge cases again with every eligible body inlined (loops and large bodies too), and with inlining off.
for v in "GPUCC_INLINE_LOOPS=1 GPUCC_INLINE_MAX_TOKS=2048" "GPUCC_INLINE_SMALL=0"; do
  rm -f $W/inline.v; env $v timeout 120 $G tests/hip/inline.c -o $W/inline.v >/dev/null 2>&1
  [ -x $W/inline.v ] && [ "$($W/inline.gcc)" = "$($W/inline.v)" ] && ok "inline [$v]" || bad "inline [$v]"
done
# The stages that lay out the frame (tests/hip/stages.c: temporaries, address slots, hoisted values), with
# each of them and then the frame-slot stage switched off, with the second mask cleared, with the
# driver stopped after two rounds, with every frame kept and with the callee-saved trim off (the frame
# removal counts the saved registers); the flag tests (tests/hip/mayflags.c) with either source of
# "flags still in place" switched off.
for v in "stages:GPUCC_OPT2=0xFFFBFFFF" "stages:GPUCC_OPT2B=0x17" "stages:GPUCC_OPT2=0xFFEFFFFF" "stages:GPUCC_OPT2=0xFF9FFFFF" \
         "stages:GPUCC_OPT2=0xFFFFEFFF" "stages:GPUCC_OPT2B=0" "stages:GPUCC_OPT2_ROUNDS=2" \
         "stages:GPUCC_OPT2=0xFDFFFFFF" "stages:GPUCC_OPT2B=0x0F" "leaf:GPUCC_OPT2B=0x0F" "leaf:GPUCC_OPT2=0xFFFBFFFF" \
         "mayflags:GPUCC_OPT2=0xBFFFFFFF" "mayflags:GPUCC_OPT2=0xFFFDFFFF"; do
  t=${v%%:*}; rm -f $W/$t.v; env ${v#*:} timeout 60 $G tests/hip/$t.c -lm -o $W/$t.v >/dev/null 2>&1
  [ -x $W/$t.v ] && [ "$($W/$t.gcc)" = "$($W/$t.v)" ] && ok "$t [${v#*:}]" || bad "$t [${v#*:}]"
done
# Front-end facts and remembered memory (docs/facts.md). tests/hip/memfacts.c as by default, with rule R3
# and the fact weights on as well, with every switch on (the stage then only looks at loops), with each
# part of the stage off (parking, dead stores, joins, frame slots, the shifted pass), with the cold
# weights off, with the stage off, with the facts not read, not recorded, and without type-based facts; type punning through pointers under
# -fno-strict-aliasing (memfacts_nsa.c, gcc built the same way); volatile accesses counted in the
# object code (memfacts_vol.c); and -mcmodel=kernel implies -fno-strict-aliasing (same code).
gcc -O1 -w tests/hip/memfacts.c -o $W/memfacts.gcc; gcc -O1 -w -fno-strict-aliasing tests/hip/memfacts_nsa.c -o $W/memfacts_nsa.gcc
for v in "A=1" "GPUCC_OPT2B=0x0BFFFFFF" "GPUCC_OPT2B=0x0FFFFFFF" "GPUCC_OPT2B=0x0ADBFFFF" "GPUCC_OPT2B=0x0AD7FFFF" "GPUCC_OPT2B=0x0ACFFFFF" \
         "GPUCC_OPT2B=0x0A9FFFFF" "GPUCC_OPT2B=0x0A5FFFFF" "GPUCC_OPT2B=0x08DFFFFF" "GPUCC_OPT2B=0x0ADDFFFF" "GPUCC_OPT2B=0x0ADEFFFF" \
         "GPUCC_FACTS=0" "F=-fno-strict-aliasing" "GPUCC_OPT2_ROUNDS=3" "GPUCC_INLINE_SMALL=0"; do
  fl=; [ "${v%%=*}" = F ] && fl=${v#F=}
  rm -f $W/memfacts.v; env $v timeout 60 $G $fl tests/hip/memfacts.c -o $W/memfacts.v >/dev/null 2>&1
  [ -x $W/memfacts.v ] && [ "$($W/memfacts.gcc)" = "$($W/memfacts.v)" ] && ok "memfacts [$v]" || bad "memfacts [$v]"
done
timeout 60 $G -fno-strict-aliasing tests/hip/memfacts_nsa.c -o $W/memfacts_nsa.gpu >/dev/null 2>&1
[ -x $W/memfacts_nsa.gpu ] && [ "$($W/memfacts_nsa.gcc)" = "$($W/memfacts_nsa.gpu)" ] && ok "memfacts_nsa" || bad "memfacts_nsa"
timeout 60 $G -c tests/hip/memfacts_vol.c -o $W/memfacts_vol.o >/dev/null 2>&1
[ -s $W/memfacts_vol.o ] && python3 tests/hip/memfacts_vol.py $W/memfacts_vol.o > $W/memfacts_vol.log 2>&1 && ok "memfacts_vol" || { bad "memfacts_vol"; cat $W/memfacts_vol.log 2>/dev/null; }
timeout 60 $G -c -mcmodel=kernel tests/hip/memfacts_nsa.c -o $W/mf_k1.o >/dev/null 2>&1; timeout 60 $G -c -mcmodel=kernel -fno-strict-aliasing tests/hip/memfacts_nsa.c -o $W/mf_k2.o >/dev/null 2>&1
timeout 60 $G -c -fno-strict-aliasing tests/hip/memfacts.c -o $W/mf_n.o >/dev/null 2>&1; timeout 60 $G -c tests/hip/memfacts.c -o $W/mf_s.o >/dev/null 2>&1
for o in mf_k1 mf_k2 mf_n mf_s; do objcopy -O binary --only-section=.text $W/$o.o $W/$o.text 2>/dev/null; done
[ -s $W/mf_k1.text ] && cmp -s $W/mf_k1.text $W/mf_k2.text && [ -s $W/mf_n.text ] && ! cmp -s $W/mf_n.text $W/mf_s.text && ok "memfacts: kernel code has no type-based facts" || bad "memfacts: kernel code has no type-based facts"
# -fprofile (docs/profile.md): instrumented programs print what plain ones print, twice, and the profile of
# tests/hip/prof.c after two runs is exactly twice tests/hip/prof.expect. The inline-asm variant sends the
# counters through the host encoder, the top-level-asm variant through the text emitter and `as`.
gcc -O1 -w tests/hip/prof.c -o $W/prof.gcc
(cat tests/hip/prof.c; echo 'int asm_fn(int x) { __asm__ volatile("movl %0, %%eax" : : "r"(x) : "eax"); return x + 1; }') > $W/prof_enc.c
(echo '__asm__(".globl gpucc_asm_marker\n.set gpucc_asm_marker, 1");'; cat tests/hip/prof.c) > $W/prof_as.c
for t in prof prof_enc prof_as loops loopopt mayflags; do
  src=tests/hip/$t.c; [ -f $W/$t.c ] && src=$W/$t.c
  ref=$W/${t%_*}.gcc; rm -f $W/$t.inst $W/$t.prof
  timeout 60 $G -fprofile $src -lm -o $W/$t.inst >/dev/null 2>&1
  r=1
  if [ -x $W/$t.inst ]; then
    a=$(GPUCC_PROFILE_FILE=$W/$t.prof $W/$t.inst | awk '{print $1, $2}'); b=$(GPUCC_PROFILE_FILE=$W/$t.prof $W/$t.inst | awk '{print $1, $2}')
    [ "$a" = "$($ref | awk '{print $1, $2}')" ] && [ "$a" = "$b" ] && [ -s $W/$t.prof ] && r=0
  fi
  [ $r = 0 ] && ok "profile: $t instrumented" || bad "profile: $t instrumented"
done
awk 'NR == 1 { print; next } { for (i = 1; i <= NF; i++) if (split($i, kv, "=") == 2 && kv[2] ~ /^[0-9]+$/) $i = kv[1] "=" kv[2] * 2; print }' \
  tests/hip/prof.expect > $W/prof.twice
grep -v ' asm_fn ' $W/prof_enc.prof | sed 's/prof_enc\.c/prof.c/' > $W/prof_enc.cmp
sed 's/prof_as\.c/prof.c/' $W/prof_as.prof > $W/prof_as.cmp
cmp -s $W/prof.twice $W/prof.prof && cmp -s $W/prof.twice $W/prof_enc.cmp && cmp -s $W/prof.twice $W/prof_as.cmp && ok "profile: counts" || bad "profile: counts"
# -fprofile-use: recompiled with the profile it just wrote (every consumer on, then the larger loop alignments,
# then a prediction file with an [unverified] section), each program still prints the same; and with the
# consumers switched off the code is the code of a plain compile.
(sed 's/src=measured/src=predicted conf=0.95/' $W/prof.prof; echo '[unverified]'; echo 'noalias prof.c kinds +2 a=x b=i conf=0.5') > $W/prof.hints
for t in prof loops loopopt; do
  for v in "GPUCC_PGO=7:$W/$t.prof" "GPUCC_PGO_LOOP_ALIGN=64:$W/$t.prof" "GPUCC_PGO_INLINE_TOKS=2048:$W/$t.prof" "GPUCC_PGO=7:$W/prof.hints"; do
    rm -f $W/$t.use; env ${v%%:*} timeout 60 $G -fprofile-use=${v#*:} tests/hip/$t.c -lm -o $W/$t.use >/dev/null 2>&1
    [ -x $W/$t.use ] && [ "$($W/$t.use | awk '{print $1, $2}')" = "$($W/$t.gcc | awk '{print $1, $2}')" ] && ok "profile-use: $t [${v%%:*} ${v##*/}]" || bad "profile-use: $t [${v%%:*} ${v##*/}]"
  done
done
GPUCC_PGO=0 timeout 60 $G -fprofile-use=$W/prof.prof -c tests/hip/prof.c -o $W/prof.use0.o >/dev/null 2>&1; timeout 60 $G -c tests/hip/prof.c -o $W/prof.def.o >/dev/null 2>&1
objcopy -O binary --only-section=.text $W/prof.use0.o $W/prof.use0.text 2>/dev/null; objcopy -O binary --only-section=.text $W/prof.def.o $W/prof.def.text 2>/dev/null
[ -s $W/prof.def.text ] && cmp -s $W/prof.use0.text $W/prof.def.text && ok "profile-use: consumers off = plain compile" || bad "profile-use: consumers off = plain compile"
# The local-aggregate and frame tests again without opt2 (what the code generator emits must be right on
# its own, and the older register promotion then sees it), and with the frame kept (GPUCC_OPT2 bit 25 off).
for v in "GPUCC_OPT2=0" "GPUCC_OPT2=0xFDFFFFFF"; do
  for t in subscript localagg leaf loopopt rotate; do
    rm -f $W/$t.v; env $v timeout 120 $G tests/hip/$t.c -lm -o $W/$t.v >/dev/null 2>&1
    [ -x $W/$t.v ] && [ "$($W/$t.gcc)" = "$($W/$t.v)" ] && ok "$t [$v]" || bad "$t [$v]"
  done
done
# The same loop test through the two host assembler back ends (a TU with inline asm is not encoded on the GPU):
# top-level asm goes through the text emitter and `as`, an asm statement with operands through the in-process encoder.
(echo '__asm__(".globl gpucc_asm_marker\n.set gpucc_asm_marker, 1");'; cat tests/hip/loopopt.c) > $W/loopopt_as.c
(cat tests/hip/loopopt.c; echo 'int asm_fn(int x) { __asm__ volatile("movl %0, %%eax" : : "r"(x) : "eax"); return x + 1; }') > $W/loopopt_enc.c
for t in loopopt_as loopopt_enc; do
  timeout 60 $G $W/$t.c -lm -o $W/$t.gpu >/dev/null 2>&1
  [ -x $W/$t.gpu ] && [ "$($W/loopopt.gcc)" = "$($W/$t.gpu)" ] && ok "$t" || bad "$t"
done
# The tidy test (jump tables among others) through the same two host back ends.
(echo '__asm__(".globl gpucc_asm_marker2\n.set gpucc_asm_marker2, 1");'; cat tests/hip/tidy.c) > $W/tidy_as.c
(cat tests/hip/tidy.c; echo 'int asm_fn(int x) { __asm__ volatile("movl %0, %%eax" : : "r"(x) : "eax"); return x + 1; }') > $W/tidy_enc.c
for t in tidy_as tidy_enc; do
  timeout 60 $G $W/$t.c -lm -o $W/$t.gpu >/dev/null 2>&1
  [ -x $W/$t.gpu ] && [ "$($W/tidy.gcc)" = "$($W/$t.gpu)" ] && ok "$t" || bad "$t"
done
if [ -d $B/zlib-1.3.1 ]; then
  mkdir -p $W/z; ZF=$(ls $B/zlib-1.3.1/*.c | grep -v "example.c\|minigzip.c")
  timeout 120 $G --outdir $W/z -I$B/zlib-1.3.1 -DHAVE_UNISTD_H -D_LARGEFILE64_SOURCE=1 $ZF >/dev/null 2>&1
  gcc -O2 -I$B/zlib-1.3.1 tests/hip/zlib_roundtrip.c $W/z/*.o -o $W/z/exe 2>/dev/null && timeout 60 $W/z/exe >/dev/null 2>&1 && ok zlib || bad zlib
fi
if [ -d $B/zstd-1.5.6 ]; then
  # zstd in its GCC-compatible configuration (as scripts/bench_runtime_hip.py builds it): every file must compile.
  # (32 separate compiles: the check most exposed to a stall. A file that fails is named with the exit
  #  status: 124 = timed out, and the time limit includes the wait for the GPU lock; 139 = SIGSEGV, which
  #  is what the HIP runtime does when it cannot write its files under $TMPDIR; 134 = abort.)
  mkdir -p $W/zs; ZS=$B/zstd-1.5.6/lib; zs_ok=1; zs_why=
  for f in $(find $ZS -name "*.c" | grep -v /legacy/ | sort); do
    timeout 120 $G -c -I$ZS -I$ZS/common -DZSTD_DISABLE_ASM -DXXH_NAMESPACE=ZSTD_ -D__GNUC__=4 -D__GNUC_MINOR__=8 "-D__float128=long double" "-D_Float128=long double" $f -o $W/zs/$(basename $f .c).o >/dev/null 2>&1 || { zs_why="$zs_why $(basename $f): exit $?;"; zs_ok=0; }
  done
  [ $zs_ok = 1 ] && gcc -O2 -I$ZS tests/hip/zstd_roundtrip.c $W/zs/*.o -lpthread -o $W/zs/exe 2>/dev/null && timeout 60 $W/zs/exe >/dev/null 2>&1 && ok zstd || bad "zstd${zs_why:+ (compile:$zs_why)}"
fi
if [ -d $B/lua-5.4.7 ]; then
  mkdir -p $W/lg $W/lc; LF=$(ls $B/lua-5.4.7/src/*.c | grep -v luac.c)
  timeout 120 $G --outdir $W/lg -I$B/lua-5.4.7/src -DLUA_USE_POSIX $LF >/dev/null 2>&1; gcc $W/lg/*.o -lm -o $W/lua_gpu 2>/dev/null
  (cd $W/lc && for f in $LF; do gcc -O2 -w -c -I$B/lua-5.4.7/src -DLUA_USE_POSIX $f & done; wait; gcc *.o -lm -o $W/lua_gcc)
  timeout 60 $W/lua_gcc tests/hip/lua_mix.lua >$W/lua.gcc.out 2>&1; timeout 60 $W/lua_gpu tests/hip/lua_mix.lua >$W/lua.gpu.out 2>&1
  cmp -s $W/lua.gcc.out $W/lua.gpu.out && ok lua || bad lua
fi
if [ -d $B/sqlite-amalgamation-3470200 ]; then
  Q=$B/sqlite-amalgamation-3470200; SF="-I$Q -D_GNU_SOURCE -DSQLITE_THREADSAFE=1 -DSQLITE_OMIT_LOAD_EXTENSION $Q/sqlite3.c $Q/shell.c"; mkdir -p $W/sg
  timeout 120 $G --outdir $W/sg $SF >/dev/null 2>&1; gcc $W/sg/*.o -lm -lpthread -ldl -o $W/sql_gpu 2>/dev/null
  gcc -O1 -w $SF -lm -lpthread -ldl -o $W/sql_gcc
  timeout 120 $W/sql_gcc :memory: < tests/hip/sqlite_mix.sql >$W/sql.gcc.out 2>&1; timeout 120 $W/sql_gpu :memory: < tests/hip/sqlite_mix.sql >$W/sql.gpu.out 2>&1
  cmp -s $W/sql.gcc.out $W/sql.gpu.out && ok sqlite || bad sqlite
fi
if [ -d $B/mbedtls-2.28.9 ]; then
  # mbedTLS SHA-256 (sha256.c and platform_util.c from gpucc): digest must equal that of a gcc build.
  M=$B/mbedtls-2.28.9; MF="-I$M/include -I$M/library -D_POSIX_C_SOURCE=200112L"; mkdir -p $W/mb
  timeout 120 $G --outdir $W/mb $MF $M/library/sha256.c $M/library/platform_util.c >/dev/null 2>&1
  gcc -O2 -I$M/include tests/hip/sha256_bench.c $W/mb/*.o -o $W/sha_gpu 2>/dev/null
  gcc -O1 -w $MF tests/hip/sha256_bench.c $M/library/sha256.c $M/library/platform_util.c -o $W/sha_gcc
  [ -x $W/sha_gpu ] && [ -n "$($W/sha_gcc)" ] && [ "$($W/sha_gcc)" = "$(timeout 60 $W/sha_gpu)" ] && ok sha256 || bad sha256
fi
# Reduced wrong-code cases that were fixed (tests/hip/correct/*.c): stdout and exit code must equal
# those of the gcc build.
for f in tests/hip/correct/*.c; do
  t=c_$(basename $f .c)
  gcc -O1 -w $f -o $W/$t.gcc -lm -pthread && timeout 60 $G -c $f -o $W/$t.o >/dev/null 2>&1 && gcc $W/$t.o -o $W/$t.gpu -lm -pthread 2>/dev/null
  [ -x $W/$t.gpu ] && [ "$($W/$t.gcc 2>&1; echo "exit $?")" = "$(timeout 20 $W/$t.gpu 2>&1; echo "exit $?")" ] && ok "$t" || bad "$t"
done
# What gpucc cannot compile correctly it must refuse (tests/hip/correct/errors/*.c): non-zero exit, a
# message naming the file and the reason given on the test's first line, and no object left behind.
for f in tests/hip/correct/errors/*.c; do
  t=e_$(basename $f .c); want=$(head -1 $f | sed -n 's|^// ERROR: ||p')
  timeout 60 $G -c $f -o $W/$t.o >$W/$t.log 2>&1; rc=$?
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
    else ok "perf $name"; fi
  }
  [ -x $W/loops.gpu ] && perf_chk loops $W/loops.gpu
  [ -x $W/zs/exe ] && perf_chk zstd $W/zs/exe
  [ -x $W/lua_gpu ] && perf_chk lua $W/lua_gpu tests/hip/lua_mix.lua
  [ -x $W/sql_gpu ] && perf_chk sqlite sh -c "$W/sql_gpu :memory: < tests/hip/sqlite_mix.sql"
  [ -x $W/sha_gpu ] && perf_chk sha256 $W/sha_gpu
else
  echo "skip  perf (no hardware counters)"
fi
# Same input, same object: 20 two-file compiles must give one b.o (see tests/hip/nondet/run.sh).
tests/hip/nondet/run.sh $G 20 >/dev/null 2>&1 && ok "nondet: one object in 20 runs" || bad nondet
# Same input, same code on large inputs too: sqlite3.c, zstd_compress.c and lvm.c, five compiles each.
tests/hip/determinism.sh $G 5 > $W/determinism.log 2>&1 && ok "determinism: $(grep -c '^ok' $W/determinism.log) large files, one .text each in 5 compiles" || { bad determinism; grep -A6 FAIL $W/determinism.log; }
# The device code of this build has no vector write in front of a lane re-enable (docs/amd-toolchain.md).
tests/hip/execjoin/run.sh $G > $W/execjoin.log 2>&1 && ok "exec-join: $(grep -c '^ok' $W/execjoin.log) checks" || { bad exec-join; grep FAIL $W/execjoin.log; }
# The HSA runtime's event threads start after its initialisation, whatever the scheduler does (docs/amd-toolchain.md).
tests/hip/rtstart/run.sh $G > $W/rtstart.log 2>&1 && ok "runtime start: $(grep -c '^ok' $W/rtstart.log) compiles" || { bad "runtime start"; grep FAIL $W/rtstart.log; }
# -fgpu-offload (needs the run-time library: runtime/build.sh; its own report: tests/hip/offload/run.sh)
tests/hip/offload/run.sh $G > $W/offload.log 2>&1 && ok "gpu-offload: $(grep -c '^ok' $W/offload.log) checks" || { bad gpu-offload; grep FAIL $W/offload.log; }
# Loop vectoriser (-fvectorize; its own report: tests/hip/vector/run.sh)
tests/hip/vector/run.sh $G > $W/vector.log 2>&1 && ok "vectorize: $(grep -c '^ok' $W/vector.log) checks" || { bad vectorize; grep FAIL $W/vector.log; }
[ $fail = 0 ] && echo "ALL PASSED" || echo "SOME FAILED"
exit $fail
