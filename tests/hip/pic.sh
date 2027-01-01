#!/bin/bash
# Shared libraries: visibility (attributes, #pragma GCC visibility, -fvisibility=), -fPIC, -shared.   tests/hip/pic.sh [gpucc]
cd "$(dirname "$0")/../.." || exit 1
G=${1:-$PWD/build-hip/gpucc}; R=$PWD/tests/hip/grun.sh; S=$PWD/tests/hip/pic; W=$(mktemp -d); trap 'rm -rf "${W:?}"' EXIT; fail=0
ok() { echo "ok    $1"; }; bad() { echo "FAIL  $1"; fail=1; }
syms() { readelf -sW "$1" | awk '$1 ~ /:$/ && ($5 == "GLOBAL" || $5 == "WEAK") && $8 != "_GLOBAL_OFFSET_TABLE_" {print $8, $6, ($7 == "UND" ? "U" : "D")}' | sort; }
for f in "" "-fPIC" "-fvisibility=hidden" "-fvisibility=hidden -fPIC" "-fvisibility=protected" "-O0 -fPIC" "-fvisibility=hidden -fvisibility=default"; do
  gcc -w -fno-builtin -c $f $S/vis.c -o $W/r.o; rm -f $W/g.o; $R 60 $G -w -c $f $S/vis.c -o $W/g.o > $W/log 2>&1
  syms $W/r.o > $W/r.s; syms $W/g.o 2>/dev/null > $W/g.s; [ -s $W/g.s ] && diff $W/r.s $W/g.s > $W/d && ok "symbols [$f]: $(wc -l < $W/r.s)" || { bad "symbols [$f]"; head -30 $W/d; head -3 $W/log; }
done
gcc -w -O1 $S/lib.c $S/main.c -o $W/ref && $W/ref > $W/ref.out; gcc -w -O1 -fPIC -shared $S/lib.c -o $W/libgo.so; gcc -w -O1 -DOVER $S/main.c $W/libgo.so -Wl,-rpath,$W -o $W/refo && $W/refo > $W/refo.out
for f in "-fPIC" "-fpic" "-O0 -fPIC" "-fPIC -fno-ptr32 -fno-vectorize"; do
  rm -f $W/lib.o $W/libt.so; $R 60 $G -w $f -c $S/lib.c -o $W/lib.o > $W/log 2>&1; cc -shared -Wl,-z,defs -Wl,-z,text -Wl,--fatal-warnings $W/lib.o -o $W/libt.so 2>> $W/log || { bad "cc -shared [$f]"; head -4 $W/log; continue; }
  for c in "gcc -w" "gcc -w -fno-pie -no-pie" "gcc -w -fPIE -pie" "$R 60 $G -w"; do for o in "" "-DOVER"; do
    rm -f $W/p; $c $o -c $S/main.c -o $W/m.o >> $W/log 2>&1; l=""; case "$c" in *-pie*) l=${c#gcc -w};; esac; cc $l $W/m.o $W/libt.so -Wl,-rpath,$W -o $W/p 2>> $W/log
    w=$W/ref.out; [ -n "$o" ] && w=$W/refo.out; $W/p 2>/dev/null | cmp -s - $w && ok "library [$f], program [${c##*/} $o]" || { bad "library [$f], program [${c##*/} $o]"; $W/p 2>&1 | diff - $w | head -4; }; done; done
done
# in one command, and -fvisibility=hidden with one name made visible
rm -f $W/libu.so; $R 60 $G -w -fPIC -shared $S/lib.c -o $W/libu.so > $W/log 2>&1; cc $W/m.o $W/libu.so -Wl,-rpath,$W -o $W/p 2>> $W/log; $W/p 2>/dev/null | cmp -s - $W/refo.out && ok "gpucc -shared" || { bad "gpucc -shared"; head -3 $W/log; }
echo 'int v = 3; int inside(int x) { return x * v; } __attribute__((visibility("default"))) int outside(int x) { v++; return inside(x); }' > $W/v.c; $R 60 $G -fPIC -fvisibility=hidden -c $W/v.c -o $W/v.o >/dev/null 2>&1; cc -shared $W/v.o -o $W/libv.so
[ "$(nm -D --defined-only $W/libv.so | awk '{print $3}' | xargs)" = "outside" ] && ! readelf -rW $W/v.o | grep -q "GOTPC.* v" && ok "-fvisibility=hidden: one name leaves the library, the others are reached directly" || { bad "-fvisibility=hidden"; nm -D --defined-only $W/libv.so; }
$R 60 $G -fvisibility=secret -c $W/v.c -o $W/v.o >/dev/null 2>&1 && bad "-fvisibility=secret taken" || ok "-fvisibility=secret refused"
# versions of symbols (.symver in file-scope asm), as gcc's object has them
echo 'V1 { global: f; g; }; V2 { global: f; var; local: *; } V1;' > $W/map; gcc -w -fPIC -c $S/symver.c -o $W/r.o; $R 60 $G -w -fPIC -c $S/symver.c -o $W/g.o > $W/log 2>&1
v() { cc -shared -Wl,--version-script=$W/map $1 -o $2 2>>$W/log && nm -D --defined-only $2 | awk '{print $2, $3}' | sort | xargs; }; a=$(v $W/r.o $W/libr.so); [ -n "$a" ] && [ "$a" = "$(v $W/g.o $W/libg.so)" ] && ok ".symver: $a" || { bad ".symver: $a"; cat $W/log | head -4; nm $W/g.o; }
echo '__asm__("/* only a remark */"); int f(int a) { return a + 1; }' > $W/e.c; $R 60 $G -c $W/e.c -o $W/e.o >/dev/null 2>&1 && nm $W/e.o | grep -q " T f" && ok "asm without a symbol" || bad "asm without a symbol"
# #pragma weak, with a target and without; ifunc
cat > $W/k.c <<'X'
#include <stdio.h>
#pragma weak wk
extern int wk(void); extern int there(void);
#pragma weak there
#pragma weak al = base
int base(void) { return 8; } extern int al(void);
#pragma weak var2 = var1
int var1 = 5; 
static int fast(int x) { return x * 21; } static void *res(void) { return (void *)fast; } int ifn(int) __attribute__((ifunc("res"))); int (*ptr)(int) = ifn;
#pragma weak own
int own(void) { return 1; }
extern int var2;
int main(void) { printf("%d %d %d %d %d %d %d\n", wk ? 1 : 0, there ? there() : -1, al(), ifn(2), ptr(3), own(), var2); return 0; }
X
echo 'int there(void) { return 77; } int own(void) { return 2; }' > $W/k2.c; for f in "" "-O0" "-fPIC"; do gcc -w -c $W/k2.c -o $W/k2.o; gcc -w -c $f $W/k.c -o $W/k.o && gcc $W/k.o $W/k2.o -o $W/kg && $W/kg > $W/kg.out; rm -f $W/k.o $W/kx; $R 60 $G -w $f -c $W/k.c -o $W/k.o > $W/log 2>&1; gcc $W/k.o $W/k2.o -o $W/kx 2>> $W/log; $W/kx 2>&1 | cmp -s - $W/kg.out && [ -s $W/kg.out ] && ok "#pragma weak, ifunc [$f]: $(cat $W/kg.out)" || { bad "#pragma weak, ifunc [$f]: $(cat $W/kg.out)"; $W/kx; head -4 $W/log; }; done
# what is no source goes to the linker; the questions of configure scripts
cp $W/libg.so $W/libg.so.1.2; cp $W/lib.o $W/lib.lo; $R 60 $G -w -fPIC -shared $W/lib.lo -o $W/libw.so.3 > $W/log 2>&1; $R 60 $G $W/m.o $W/libw.so.3 -Wl,-rpath,$W -o $W/p >> $W/log 2>&1; $W/p 2>/dev/null | cmp -s - $W/refo.out && ok ".lo and .so.3" || { bad ".lo and .so.3"; head -3 $W/log; }
$G -v 2>&1 | grep -q "gcc version 13" && [ "$($G -dumpversion)" = 13.3.0 ] && [ "$($G -dumpmachine)" = x86_64-pc-linux-gnu ] && ok "-v, -dumpversion, -dumpmachine" || bad "-v, -dumpversion, -dumpmachine"
exit $fail
