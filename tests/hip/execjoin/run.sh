#!/bin/bash
# The exec-join check (scripts/check_exec_join.py, docs/amd-toolchain.md):
#   1. the checker itself on small listings: each defect, the same code as it should be, and shapes that
#      look similar and are fine;
#   2. every device object of the build that produced the given gpucc.
# Usage: tests/hip/execjoin/run.sh [path-to-gpucc]      (needs python3; part 2 needs ROCM's llvm-objdump)
cd "$(dirname "$0")/../../.."
G=${1:-$PWD/build-hip/gpucc}; D=tests/hip/execjoin; C=scripts/check_exec_join.py; fail=0
ok()  { echo "ok    $1"; }
bad() { echo "FAIL  $1"; fail=1; }
python3 $C $D/bad.dis >/dev/null 2>&1; [ $? = 1 ] && ok "checker reports the misplaced write" || bad "checker reports the misplaced write"
python3 $C $D/back_bad.dis >/dev/null 2>&1; [ $? = 1 ] && ok "checker follows a branch backwards" || bad "checker follows a branch backwards"
python3 $C $D/back_ok.dis >/dev/null 2>&1 && ok "checker sees an entry from below" || bad "checker sees an entry from below"
python3 $C $D/fixed.dis >/dev/null 2>&1 && ok "checker accepts the corrected code" || bad "checker accepts the corrected code"
python3 $C $D/benign.dis >/dev/null 2>&1 && ok "checker accepts merged branch code" || bad "checker accepts merged branch code"
python3 $C $D/lanes_bad.dis >/dev/null 2>&1; [ $? = 1 ] && ok "checker reports a write to the caller's lanes" || bad "checker reports a write to the caller's lanes"
python3 $C $D/lanes_ok.dis >/dev/null 2>&1 && ok "checker accepts the same copy with the lanes of the function" || bad "checker accepts the same copy with the lanes of the function"
python3 $C $D/lanes_kernel.dis >/dev/null 2>&1 && ok "checker accepts it in a kernel (no caller)" || bad "checker accepts it in a kernel (no caller)"
OD=${ROCM:+$ROCM/lib/llvm/bin/llvm-objdump}; B=$(dirname "$G"); n=0
if [ -x "$OD" ] && ls $B/*.dev.o >/dev/null 2>&1; then
  for o in $B/*.dev.o; do
    n=$((n + 1))
    $OD -d --no-show-raw-insn $o | python3 $C > $B/$(basename $o).xj 2>&1 || { bad "$(basename $o)"; grep -v ' check: ' $B/$(basename $o).xj; }
  done
  [ $fail = 0 ] && ok "$n device objects: neither defect"
else
  echo "skip  device objects (no llvm-objdump under ROCM, or no *.dev.o beside $G)"
fi
exit $fail
