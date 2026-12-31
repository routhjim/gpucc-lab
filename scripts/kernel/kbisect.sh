#!/bin/bash
# Find one kernel C file whose gpucc object breaks the boot: gcc objects everywhere except a shrinking
# subset of the gpucc objects.  Assumes the kernel boots with none of them and fails with all of them.
# usage: kbisect.sh <work> <candidate-list>      environment as for ktry.sh (KREF, KTREE, ...)
# Prints the culprit (or the last failing subset if more than one file is needed to fail).
set -u
here=$(cd "$(dirname "$0")" && pwd)
work=$(realpath "$1"); cand=$work/bisect.cand; cp "$2" "$cand"
try() { "$here/ktry.sh" "$work" "$1" > "$work/bisect.out" 2>&1; local rc=$?; echo "  $(wc -l < "$1") files: $(cat "$work/bisect.out")" >&2; return $rc; }
while [ "$(wc -l < "$cand")" -gt 1 ]; do
  n=$(wc -l < "$cand"); h=$((n / 2))
  head -n "$h" "$cand" > "$work/bisect.a"; tail -n +"$((h + 1))" "$cand" > "$work/bisect.b"
  if ! try "$work/bisect.a"; then cp "$work/bisect.a" "$cand"
  elif ! try "$work/bisect.b"; then cp "$work/bisect.b" "$cand"
  else echo "both halves boot: the failure needs files from both; remaining set in $cand"; exit 1; fi
done
echo "culprit: $(cat "$cand")"
