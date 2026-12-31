#!/bin/bash
# Checks on the objects gpucc writes that a run of the program cannot show: symbol tables and -fcommon.
# Usage: tests/hip/objchecks.sh <gpucc> <work-dir>; prints ok/FAIL lines like regress.sh, exit 1 on a failure.
cd "$(dirname "$0")/../.."
G=$1; W=$2; O=tests/hip/obj; fail=0
ok()  { echo "ok    $1"; }
bad() { echo "FAIL  $1"; fail=1; }
syms() { nm "$1" 2>/dev/null | awk '{print $(NF-1) " " $NF}' | LC_ALL=C sort | tr '\n' ' '; }

# Undefined symbols: exactly the ones that are used.
timeout 60 $G -c $O/unused_extern_decl.c -o $W/o_unused.o >/dev/null 2>&1
[ "$(syms $W/o_unused.o | sed 's/[dr] table/x table/')" = "T main U atoi U used_fn U used_var x table " ] \
  && ok "obj: unused declarations leave no symbol" || bad "obj: unused declarations leave no symbol [$(syms $W/o_unused.o)]"

# A typedef of _Float128 is not a variable.
timeout 60 $G -c tests/hip/correct/float128_typedef.c -o $W/o_f128.o >/dev/null 2>&1
[ "$(syms $W/o_f128.o)" = "T main U printf " ] && ok "obj: _Float128 typedef" || bad "obj: _Float128 typedef [$(syms $W/o_f128.o)]"

# -fcommon: common symbols as gcc -fcommon makes them, the two files link and run; without the flag
# the definitions are strong (.bss) and the link fails.
rm -f $W/o_fc_a.o $W/o_fc_b.o $W/o_fc
timeout 60 $G -fcommon -c $O/fcommon_a.c -o $W/o_fc_a.o >/dev/null 2>&1; timeout 60 $G -fcommon -c $O/fcommon_b.c -o $W/o_fc_b.o >/dev/null 2>&1
gcc -fcommon -c $O/fcommon_a.c -o $W/o_fc_a.gcc.o && gcc -fcommon $O/fcommon_a.c $O/fcommon_b.c -o $W/o_fc.gcc
gcc $W/o_fc_a.o $W/o_fc_b.o -o $W/o_fc 2>/dev/null
[ -x $W/o_fc ] && [ "$($W/o_fc)" = "$($W/o_fc.gcc)" ] && [ "$(syms $W/o_fc_a.o | tr ' ' '\n' | grep -c '^C$')" = 3 ] &&
  [ "$(nm $W/o_fc_a.o | grep -c ' [BD] strong_zero')" = 1 ] && ok "obj: -fcommon" || bad "obj: -fcommon [$(syms $W/o_fc_a.o)]"
timeout 60 $G -c $O/fcommon_a.c -o $W/o_nc_a.o >/dev/null 2>&1; timeout 60 $G -c $O/fcommon_b.c -o $W/o_nc_b.o >/dev/null 2>&1
[ -s $W/o_nc_a.o ] && ! gcc $W/o_nc_a.o $W/o_nc_b.o -o $W/o_nc 2>/dev/null && ok "obj: -fno-common is the default" || bad "obj: -fno-common is the default"
exit $fail
