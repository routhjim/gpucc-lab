#!/bin/bash
# A name declared `static` keeps its internal linkage in later declarations without the word (C11 6.2.2p5): linkage.sh <gpucc> <work directory>
# The same source, compiled twice with another number in it, must link into one program, and no name may be visible outside.
G=$1; W=$2; bad=0
cat > $W/lnk.c <<'C'
typedef int fn(int);
struct s { int a; void *b; };
static int f1(int); int f1(int v) { return 2 * v + N; }
static inline int f2(int); int f2(int v) { return 3 * v + N; }
static int f3(int); inline int f3(int v) { return 4 * v + N; }
static int f4(int); extern int f4(int); int f4(int); extern int f4(int v) { return 5 * v + N; }
static fn f5; int f5(int v) { return 6 * v + N; }
static int f6(int); int f6(v) int v; { return 7 * v + N; }
static int (*f7(int))(int); int (*f7(int v))(int) { return v ? f1 : f2; }
static int f8(int) __attribute__((noinline)); int f8(int v) { return v < 2 ? N : f8(v - 1) + v; }
static int f9(int), f10(int); int f9(int v) { return v ? f10(v - 1) : N; } int f10(int v) { return v ? f9(v - 1) : 1; }
static int sect(int); __attribute__((section(".text.other"))) int sect(int v) { return v - N; }
static void nothing(void); void nothing(void) {}
static int unused(int); int unused(int v) { return v; }
static int x1; extern int x1;
static int x2 = N; extern int x2;
static int x3; extern int x3 = 30 + N;
static struct s x4[2]; extern struct s x4[2] = { { N, x4 }, { 2, &x1 } };
static char x5[6]; extern char x5[6] = "hello";
static double x6[3]; extern double x6[3] = { 1, 2, N };
static int x7[100]; extern int x7[100] = { [7] = N, 1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5, 6 };
static int blk(int); static int y;
int CAT(int v) {
    extern int blk(int); extern int y; int f1(int);
    int (*t[])(int) = { f1, f2, f3, f4, f5, (int (*)(int))f6, f7(v), f8, f9, sect, blk }; int s = 0;
    for (int i = 0; i < 11; i++) s = s * 3 + t[i](v);
    nothing(); y++; x1 += 2;
    return s + x1 + x2 + x3 + x4[0].a + (x4[0].b == x4) + x5[1] + (int)x6[2] + x7[7] + y;
}
int blk(int v) { return v * N; }
C
for i in $(seq 200); do echo "static int p$i(int); static int w$i; static int q$i[2];"; done >> $W/lnk.c       # enough of them for the parallel paths
for i in $(seq 200); do echo "int p$i(int a) { return a + $i + N; } extern int w$i; extern int q$i[2] = { $i, N };"; done >> $W/lnk.c
echo "int SUM(void) { int s = 0;" >> $W/lnk.c; for i in $(seq 200); do echo "s += p$i(w$i) + q$i[1];"; done >> $W/lnk.c; echo "return s; }" >> $W/lnk.c
echo '#include <stdio.h>
int a(int), b(int), sa(void), sb(void); int main(void) { printf("%d %d %d %d\n", a(3), b(3), sa(), sb()); return 0; }' > $W/lnkm.c
for o in "-O2" "-O2 -fPIC" "-O0"; do
  for c in gcc "$G"; do
    $c -w $o -c -DN=1 -DCAT=a -DSUM=sa $W/lnk.c -o $W/lnk1.o && $c -w $o -c -DN=2 -DCAT=b -DSUM=sb $W/lnk.c -o $W/lnk2.o || { echo "$c $o: not compiled"; bad=1; continue; }
    v=$(nm $W/lnk1.o | awk '$2 ~ /[A-Z]/ && $2 != "U" { print $3 }' | tr '\n' ' '); [ "$v" = "a sa " ] || { echo "$c $o: visible: $(echo $v | cut -c1-200)"; bad=1; }
    gcc -w $W/lnkm.c $W/lnk1.o $W/lnk2.o -o $W/lnk.x 2>$W/lnk.err || { echo "$c $o: does not link: $(head -2 $W/lnk.err)"; bad=1; continue; }
    [ "$c" = gcc ] && want=$($W/lnk.x) || { got=$($W/lnk.x); [ "$got" = "$want" ] || { echo "$o: $got, gcc $want"; bad=1; }; }
  done
done
# C99 6.7.4: a header with plain `inline` functions, in two files; one of them (or a third) has the external definition
cat > $W/inh.h <<'C'
inline int tw(int v) { return v * 2 + 1; }
inline int th(int v);
inline int th(int v) { return tw(v) * 3; }
inline __attribute__((always_inline)) int fo(int v) { return v + 4; }
C
echo '#include "inh.h"
int a(int v) { return tw(v) + th(v) + fo(v); } int (*pa)(int) = tw; int main(void); int b(int); extern int (*pb)(int);
#include <stdio.h>
int main(void) { printf("%d %d %d %d\n", a(3), b(4), pa(5), pa == pb); return 0; }' > $W/in1.c
echo '#include "inh.h"
extern inline int tw(int v); int th(int v); extern int fo(int);
int b(int v) { return tw(v) - th(v) + fo(v); } int (*pb)(int) = tw;' > $W/in2.c
for o in "-O2" "-O2 -fPIC" "-O0"; do for c in gcc "$G"; do
  rm -f $W/in.x; $c -w $o -c $W/in1.c -o $W/in1.o && $c -w $o -c $W/in2.c -o $W/in2.o && gcc $W/in1.o $W/in2.o -o $W/in.x 2> $W/lnk.err || { echo "$c $o inline: $(head -2 $W/lnk.err)"; bad=1; continue; }
  [ "$c" = gcc ] && want=$($W/in.x) || { got=$($W/in.x); [ "$got" = "$want" ] || { echo "$o inline: $got, gcc $want"; bad=1; }; }
done; [ "$(nm $W/in2.o | awk '$2 == "T"' | wc -l)" = 4 ] || { echo "$o inline: external definitions: $(nm $W/in2.o | tr '\n' ' ')"; bad=1; }; done
[ $bad = 0 ] && echo "linkage: all right"; exit $bad
