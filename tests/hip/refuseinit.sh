#!/bin/bash
# Static initialisers that are no constants are errors: refuseinit.sh <gpucc> <work directory>
G=$1; W=$2/rin; bad=0; rm -rf $W; mkdir -p $W/o; n=0; declare -A T
# (all in one compile: every file with an `e` has its error, every one with an `o` its object)
e() { n=$((n + 1)); T[e$n]=$1; printf 'extern int v, w[]; int fn(int);\n%s\n' "$1" > $W/e$n.c; }
o() { n=$((n + 1)); T[o$n]=$1; printf 'extern int v, w[]; int fn(int);\n%s\n' "$1" > $W/o$n.c; }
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
$G --outdir $W/o $W/*.c > /dev/null 2> $W/log
$G --outdir $W/o $W/o*.c > /dev/null 2> $W/log2 || { cat $W/log2; bad=1; }
for k in "${!T[@]}"; do case $k in
  e*) grep -q "error.*/$k\.c" $W/log || { echo "no error for: ${T[$k]}"; bad=1; };;
  o*) [ -s $W/o/$k.o ] && ! grep -q "error.*/$k\.c" $W/log || { echo "refused: ${T[$k]}"; bad=1; };;
esac; done
exit $bad
