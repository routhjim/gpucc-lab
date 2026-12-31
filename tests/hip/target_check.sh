#!/bin/bash
# Target table check (src/target_desc.hpp, docs/target.md).
#   1. --target=generic: the objects of the five benchmark programs contain no instruction outside
#      baseline x86-64 (none of the extension mnemonics a consumer can emit, nothing VEX-encoded).
#   2. The default target with its instruction sets and placement fields set to generic's values gives
#      byte-identical .text: fields nobody consumes change nothing, and every difference between the
#      default target and generic comes from a consumer.
#   3. The default target does use its instruction sets somewhere (the consumers are alive).
# Usage: tests/hip/target_check.sh [path-to-gpucc]; prints one "ok"/"FAIL" line per check, exit 1 on a failure.
cd "$(dirname "$0")/../.."
G=${1:-$PWD/build-hip/gpucc}
W=${TMPDIR:-/tmp}/gpucc-target-$$; mkdir -p $W; trap 'rm -rf $W' EXIT
B=$PWD/benchmarks; fail=0; R=$PWD/tests/hip/grun.sh
ok()  { echo "ok    $1"; }
bad() { echo "FAIL  $1"; fail=1; }
# Everything the znver4 preset switches on that changes code, switched back.
SAME="znver4,bmi1=0,bmi2=0,lzcnt=0,popcnt=0,movbe=0,avx2=0,fma=0,avx512=0"
for f in mem_renaming func_align func_pad loop_align loop_align_max_pad loop_align_max_ops memcpy_inline_max cmov_max_ops jtab_min_cases jtab_density \
         jtab_max_entries inline_max_toks inline_cold_toks inline_budget inline_growth; do
  SAME="$SAME,$f=$($G --target=generic --print-target | awk -v f=$f '$1 == f { print $2 }')"
done
EXT='shlx|shrx|sarx|rorx|andn|lzcnt|tzcnt|popcnt|movbe|mulx|pdep|pext|bzhi|blsr|blsi|blsmsk|adcx|adox|v[a-z][a-z0-9]*'
build() { # program, target, output directory
  local d=$3; mkdir -p $d
  case $1 in
    zlib)   $R 300 $G --target=$2 --outdir $d -I$B/zlib-1.3.1 -DHAVE_UNISTD_H -D_LARGEFILE64_SOURCE=1 $(ls $B/zlib-1.3.1/*.c | grep -v "example.c\|minigzip.c") ;;
    lua)    $R 300 $G --target=$2 --outdir $d -I$B/lua-5.4.7/src -DLUA_USE_POSIX $(ls $B/lua-5.4.7/src/*.c | grep -v luac.c) ;;
    zstd)   local ZS=$B/zstd-1.5.6/lib f
            for f in $(find $ZS -name "*.c" | grep -v /legacy/ | sort); do
              $R 120 $G --target=$2 -c -I$ZS -I$ZS/common -DZSTD_DISABLE_ASM -DXXH_NAMESPACE=ZSTD_ -D__GNUC__=4 -D__GNUC_MINOR__=8 "-D__float128=long double" "-D_Float128=long double" $f -o $d/$(basename $f .c).o || return 1
            done ;;
    mbedtls) local M=$B/mbedtls-2.28.9
            $R 300 $G --target=$2 --outdir $d -I$M/include -I$M/library -D_POSIX_C_SOURCE=200112L $M/library/sha256.c $M/library/platform_util.c ;;
    sqlite) local Q=$B/sqlite-amalgamation-3470200
            $R 300 $G --target=$2 --outdir $d -I$Q -D_GNU_SOURCE -DSQLITE_THREADSAFE=1 -DSQLITE_OMIT_LOAD_EXTENSION $Q/sqlite3.c $Q/shell.c ;;
  esac
}
src_dir() { case $1 in zlib) echo zlib-1.3.1;; lua) echo lua-5.4.7;; zstd) echo zstd-1.5.6;; mbedtls) echo mbedtls-2.28.9;; sqlite) echo sqlite-amalgamation-3470200;; esac; }
text_of() { for o in $1/*.o; do objcopy -O binary --only-section=.text $o /dev/stdout; done | sha256sum | cut -d' ' -f1; }
used=0
for p in ${TARGET_CHECK_PROGRAMS:-zlib lua zstd mbedtls sqlite}; do
  [ -d $B/$(src_dir $p) ] || continue
  build $p generic $W/$p.g >/dev/null 2>&1 && build $p "$SAME" $W/$p.s >/dev/null 2>&1 && build $p znver4 $W/$p.z >/dev/null 2>&1 || { bad "target: $p compiles for generic and znver4"; continue; }
  # (jump tables lie in .text: behind an undecodable byte the disassembly may be out of step for a few lines)
  hits=$(for o in $W/$p.g/*.o; do objdump -d --no-show-raw-insn $o; done | awk -F'\t' 'NF >= 2 { split($2, a, " "); if (a[1] == "(bad)") b = NR; if (!b || NR - b > 8) print a[1] }' | grep -E -x "$EXT" | sort | uniq -c | tr '\n' ' ')
  [ -z "$hits" ] && ok "target: $p for generic is baseline x86-64" || bad "target: $p for generic is baseline x86-64 (found: $hits)"
  [ "$(text_of $W/$p.g)" = "$(text_of $W/$p.s)" ] && ok "target: $p, znver4 with generic's code fields = generic" || bad "target: $p, znver4 with generic's code fields = generic"
  n=$(for o in $W/$p.z/*.o; do objdump -d --no-show-raw-insn $o; done | awk -F'\t' 'NF >= 2 { split($2, a, " "); print a[1] }' | grep -E -x -c "$EXT")
  used=$((used + n))
  [ -n "$TARGET_CHECK_VERBOSE" ] && echo "      $p: $n extension instructions for znver4"
done
[ $used -gt 0 ] && ok "target: znver4 uses its instruction sets ($used instructions)" || bad "target: znver4 uses its instruction sets"
exit $fail
