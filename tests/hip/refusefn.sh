#!/bin/bash
# Refused, with a message that says what it is: refusefn.sh <gpucc> <work directory>
G=$1; W=$2/rfn; bad=0; mkdir -p $W/o
T=$(cat <<'E'
n1|nested function|int f(int x) { int g(int y) { return x + y; } return g(1); }
n2|nested function|extern void abort(void); int f(void) { __label__ l; void h(void) { goto l; } h(); abort(); l: return 1; }
n3|nested function|int f(int a) { auto int g(void); int g(void) { return a; } return g(); }
v1|'n' is a variable where|int f(int n) { struct S { int i[n]; int k; } s; s.k = 0; return s.k; }
v2|'n' is a variable where|int f(int n) { struct S { int i : n; } s; s.i = 0; return s.i; }
v5|'n' is a variable where|int f(int m) { int n = m; struct S { int k, i[2][n + 1]; }; return sizeof(struct S); }
v3|'nope' undeclared|int f(int n) { struct S { int a[nope]; } s; return sizeof s; }
v4|'nope' undeclared|struct S { int a[nope]; };
E
)
while IFS='|' read -r n t s; do printf '%s\n' "$s" > $W/$n.c; done <<< "$T"
$G --outdir $W/o $W/*.c > /dev/null 2> $W/log
while IFS='|' read -r n t s; do
  [ "$(grep -c "error.*/$n\.c" $W/log)" = 1 ] && grep "/$n\.c" $W/log | grep -q -- "$t" || { echo "$n: one error with \"$t\" expected:"; grep "/$n\.c" $W/log; bad=1; }
done <<< "$T"
exit $bad
