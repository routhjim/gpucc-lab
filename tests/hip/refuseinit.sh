#!/bin/bash
# Static initialisers that are no constants are errors: refuseinit.sh <gpucc> <work directory>
G=$1; W=$2; bad=0
e() { printf 'extern int v, w[]; int fn(int);\n%s\n' "$1" > $W/rin.c; timeout 60 $G -c $W/rin.c -o $W/rin.o >/dev/null 2>$W/rin.err; [ $? != 0 ] && grep -q "error" $W/rin.err || { echo "no error for: $1"; bad=1; }; }
o() { printf 'extern int v, w[]; int fn(int);\n%s\n' "$1" > $W/rin.c; timeout 60 $G -c $W/rin.c -o $W/rin.o >/dev/null 2>$W/rin.err || { echo "refused: $1: $(head -1 $W/rin.err)"; bad=1; }; }
e 'int a = v;'
e 'int a = v + 1;'
e 'int a = 2 * v;'
e 'int a[] = { 1, v };'
e 'int a = fn(3);'
e 'int f(void) { static int a = v; return a; }'
e 'int *a = &w[v];'
o 'int a = sizeof(v) + sizeof w[0];'
o 'int a = 0 ? v : 3;'
o 'int a = 1 || v;'
o 'int a = 0 && v;'
o 'int a = __builtin_constant_p(v) ? v : 4;'
o 'int a = __builtin_choose_expr(1, 2, v);'
o 'int *a = 3 + w;'
exit $bad
