#!/bin/bash
# Calls that only read, once per loop: results against gcc, which functions are taken, two files, random programs (onecall.sh [programs]).
cd "$(dirname "$0")/../.."; G=${GPUCC:-build-hip/gpucc}; W=$(mktemp -d); trap 'rm -rf "$W"' EXIT; N=${1:-20}; T=tests/hip/onecall.c; fail=0
gcc -O1 -w -ffp-contract=off $T -o $W/g -lm && $W/g > $W/want || exit 1
for o in "" "-fno-onecall" "-fno-ptr32" "-fno-vectorize"; do
  $G -w $o -fonecall-report $T -o $W/p -lm 2> $W/rep && $W/p > $W/got && cmp -s $W/want $W/got || { echo "FAIL results ($o)"; fail=1; }
  [ -z "$o" ] && cp $W/rep $W/rep0
done
for f in $(grep -o '\by_[a-z]*(' $T | sort -u | tr -d '('); do grep -q "in $f: once" $W/rep0 || { echo "FAIL $f not taken"; fail=1; }; done
grep -q "in n_[a-z]*:" $W/rep0 && { echo "FAIL taken:"; grep "in n_" $W/rep0; fail=1; }
cat > $W/a.c <<'X'
#include <stdio.h>
struct n { int v; struct n *next; }; int len(struct n *); extern int C;
int main(void) { struct n a = {1, 0}, b = {2, &a}; int r = 0; for (int i = 0; i < 5; i++) r += len(&b); for (int i = 0; i < 5; i++) { C++; r += len(&b); } printf("%d\n", r); return 0; }
X
cat > $W/b.c <<'X'
struct n { int v; struct n *next; }; int C; int len(struct n *p) { int k = C; for (; p; p = p->next) k += p->v; return k; }
X
$G -w -fonecall-report $W/a.c $W/b.c -o $W/p 2> $W/rep && [ "$($W/p)" = 45 ] && [ "$(grep -c 'once per loop' $W/rep)" = 1 ] || { echo "FAIL two files"; cat $W/rep; fail=1; }
taken=0; for s in $(seq 1 $N); do
  python3 tests/hip/fuzz_onecall.py $s > $W/f.c; gcc -O1 -w $W/f.c -o $W/g 2>/dev/null || { echo "seed $s: gcc failed"; continue; }
  timeout 20 $W/g > $W/want; $G -w -fonecall-report $W/f.c -o $W/p 2> $W/rep; timeout 20 $W/p > $W/got; cmp -s $W/want $W/got || { echo "FAIL seed $s"; fail=1; }
  taken=$((taken + $(grep -c 'once per loop' $W/rep)))
done
echo "random programs: $N, calls taken: $taken"; [ $fail = 0 ] && echo PASSED; exit $fail
