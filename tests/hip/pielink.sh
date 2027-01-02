#!/bin/bash
# pielink.sh <work dir>: -pie, -no-pie and -static-pie reach the linker, with one file, two files and a program with small pointers, and -fno-pie is no kernel option.
W=$1; G=${GPUCC:-build-hip/gpucc}; b=0
cat > $W/pl1.c <<'C'
#include <stdio.h>
#include <stdlib.h>
typedef struct N { struct N *l, *r; int v; } N; static int tab[5] = {3, 1, 4, 1, 5}; extern int other(int); int shared = 7; static N *mk(int d) { N *n = malloc(sizeof *n); n->v = d + tab[d % 5]; n->l = d ? mk(d - 1) : 0; n->r = d ? mk(d - 1) : 0; return n; }
static int sum(const N *n) { return n ? n->v + sum(n->l) + sum(n->r) : 0; }
int sw(int x) { switch (x) { case 0: return 11; case 1: return 5; case 2: return 9; case 3: return 2; case 4: return 8; case 5: return 77; case 6: return 1; default: return 0; } }
int main(void) { int i, s = 0; for (i = 0; i < 9; i++) s = s * 3 + sw(i) + tab[i % 5]; printf("%d %d %d %p\n", s, sum(mk(6)), other(4), (void *)0); return 0; }
C
echo 'extern int shared; static const int t[4] = {2, 7, 1, 8}; int other(int x) { return shared * x + t[x & 3]; }' > $W/pl2.c; cat $W/pl1.c $W/pl2.c > $W/pl.c
gcc -w $W/pl1.c $W/pl2.c -o $W/pl.g && $W/pl.g > $W/pl.ref
D=$(readelf -h $W/pl.g | awk '/Type:/{print $2}')     # what the system's gcc makes by itself
t() { rm -f $W/pl.x; "$G" -w "${@:2}" -o $W/pl.x > $W/pl.log 2>&1; local k=$(readelf -h $W/pl.x 2>/dev/null | awk '/Type:/{print $2}')
  $W/pl.x 2>/dev/null | cmp -s - $W/pl.ref && [ "$k" = "$1" ] || { b=$((b+1)); echo "wrong: ${*:2} -> ${k:-nothing}, expected $1: $(head -1 $W/pl.log)"; }; }
t $D $W/pl.c; t $D $W/pl1.c $W/pl2.c
for s in "$W/pl.c" "$W/pl1.c $W/pl2.c"; do t DYN -pie $s; t DYN -fPIE -pie $s; t EXEC -no-pie $s; t EXEC -fno-pie -no-pie $s; done
gcc -w -static-pie $W/pl.c -o $W/pl.s 2>/dev/null && t DYN -static-pie $W/pl.c
# an object goes where gcc's goes: made with -fPIE into both, made without an option into what gcc links by itself; -fno-pie is for programs: absolute
# addresses, and the switch keeps its table (kernel code has none)
for c in "-fPIE:-pie" "-fPIE:-no-pie" ":" "-fno-pie:-no-pie"; do "$G" -w ${c%%:*} -c $W/pl.c -o $W/pl.o >/dev/null 2>&1; rm -f $W/pl.x; gcc ${c#*:} $W/pl.o -o $W/pl.x 2>/dev/null && $W/pl.x | cmp -s - $W/pl.ref || { b=$((b+1)); echo "wrong: object $c"; }; done
A() { "$G" -w $1 -c $W/pl.c -o $W/pl.o >/dev/null 2>&1; n=$(objdump -dr $W/pl.o | grep -c 'R_X86_64_32S'); [ "$n" -gt 0 ] && n=1; [ "$n" = $2 ] || { b=$((b+1)); echo "wrong: absolute addresses with '$1': $n"; }; }
A -fno-pie 1; A -fPIE 0; A -fPIC 0; [ $D = EXEC ] && A "" 1 || A "" 0
for o in "-fno-pie:1" "-fno-PIE:1" "-mcmodel=kernel:0"; do "$G" -w ${o%:*} -c $W/pl.c -o $W/pl.o >/dev/null 2>&1; n=$(objdump -d $W/pl.o | awk '/<sw>:/,/^$/' | grep -cE 'jmp +\*'); [ "$n" -gt 0 ] && n=1; [ "$n" = ${o##*:} ] || { b=$((b+1)); echo "wrong: ${o%:*}: jump table $n"; }; done
[ $b = 0 ] && echo "pielink: all right" || echo "pielink: $b wrong"; exit $((b != 0))
