#!/bin/bash
# 32-bit pointers (docs/ptr32.md): uses that must work, uses that must be refused at compile time, the
# range test at run time, and programs without a marked pointer.   tests/hip/ptr32.sh [path-to-gpucc]
ulimit -c 0
cd "$(dirname "$0")/../.."
G=${1:-$PWD/build-hip/gpucc}; R=$PWD/tests/hip/grun.sh; L=$(dirname "$G")
W=$(mktemp -d); trap 'rm -rf $W' EXIT; fail=0
ok() { echo "ok    $1"; }; bad() { echo "FAIL  $1"; fail=1; }
[ -f $L/libgpucc_ptr32.a ] && [ $L/libgpucc_ptr32.a -nt runtime/gpucc_ptr32.c ] || runtime/build.sh $L >/dev/null || bad "runtime library build"

gcc -O1 -w -iquote include tests/hip/ptr32.c -o $W/ref && $W/ref >/dev/null && ok "every form, gcc (ordinary pointers)" || bad "every form, gcc"
(echo '__asm__(".globl p32_marker\n.set p32_marker, 1");'; cat tests/hip/ptr32.c) > $W/viaas.c
for v in "" "-O0" "-fno-ptr32-check" "-fno-strict-aliasing" "-fvectorize" "--target=generic"; do
  rm -f $W/t; $R 60 $G $v -fptr32 tests/hip/ptr32.c -o $W/t >$W/log 2>&1
  [ -x $W/t ] && [ "$($W/t)" = "ptr32 ok" ] && ok "every form [$v]" || bad "every form [$v]"
done
rm -f $W/t; $R 60 $G -fptr32 -Iinclude $W/viaas.c -o $W/t >$W/log 2>&1
[ -x $W/t ] && [ "$($W/t)" = "ptr32 ok" ] && ok "every form [through the text emitter]" || bad "every form [through the text emitter]"

P='#include "gpucc_ptr32.h"
#include <stdlib.h>
#include <stdarg.h>
struct node { struct node * GPUCC_PTR32 next; int key; };
typedef struct node * GPUCC_PTR32 ref; typedef struct node *np;
struct node *g, *gt[3]; struct node * GPUCC_PTR32 m, * GPUCC_PTR32 mt[3]; struct node n0;
void takes(struct node **p); void takesm(struct node * GPUCC_PTR32 *p); void takesv(void *p);
'
no() { # name, part of the message, code: must not compile, and must say why
  printf '%s%s\n' "$P" "$3" > $W/e.c; rm -f $W/e.o
  $R 60 $G -c $W/e.c -o $W/e.o >$W/log 2>&1 && { bad "refused: $1 (compiled)"; return; }
  grep -q -- "$2" $W/log && ok "refused: $1" || { bad "refused: $1 (message)"; head -3 $W/log; }
}
yes() { printf '%s%s\n' "$P" "$2" > $W/e.c; $R 60 $G -c $W/e.c -o $W/e.o >$W/log 2>&1 && ok "accepted: $1" || { bad "accepted: $1"; head -3 $W/log; }; }
PL="directly after the"; IN="static initializer"; PT="address of a 32-bit pointer"
no "mark on an int member" "$PL" 'struct s { int GPUCC_PTR32 a; };'
no "mark after the name" "$PL" 'struct s { struct node *a GPUCC_PTR32; };'
no "mark in front of the star" "$PL" 'struct s { struct node GPUCC_PTR32 *a; };'
no "mark on a pointer typedef" "$PL" 'struct s { np GPUCC_PTR32 a; };'
no "mark behind const" "$PL" 'struct s { struct node * const GPUCC_PTR32 a; };'
no "mark on a function" "$PL" 'GPUCC_PTR32 int f(void) { return 1; }'
no "mark on a struct" "$PL" 'struct s { int a; } GPUCC_PTR32;'
no "static pointer = address" "$IN" 'struct node * GPUCC_PTR32 x = &n0;'
no "static struct = address" "$IN" 'struct node x = {&n0, 1};'
no "static array = addresses" "$IN" 'struct node * GPUCC_PTR32 x[2] = {&n0, &n0};'
no "static array of structs = addresses" "$IN" 'struct node x[2] = {{&n0, 1}, {0, 2}};'
no "static designated = address" "$IN" 'struct node x[4] = {[2] = {.key = 1, .next = &n0}};'
no "static string" "$IN" 'struct s { char * GPUCC_PTR32 t; int k; }; struct s x = {"abc", 1};'
no "static array of strings" "$IN" 'char * GPUCC_PTR32 x[] = {"abc", "de"};'
no "static function table" "$IN" 'int f(int); int (* GPUCC_PTR32 x[2])(int) = {f, f};'
no "static in a function" "$IN" 'int f(void) { static struct node * GPUCC_PTR32 x = &n0; return x->key; }'
no "&member as T **" "$PT" 'void f(struct node *p) { takes(&p->next); }'
no "&member assigned to T **" "$PT" 'struct node **f(struct node *p) { struct node **q; q = &p->next; return q; }'
no "&member initializes T **" "$PT" 'int f(struct node *p) { struct node **q = &p->next; return *q == 0; }'
no "&member returned as T **" "$PT" 'struct node **f(struct node *p) { return &p->next; }'
no "&local as T *P32 *" "$PT" 'void f(struct node *p) { takesm(&p); }'
no "array of marked as T **" "$PT" 'void f(void) { takes(mt); }'
no "array of ordinary as T *P32 *" "$PT" 'void f(void) { takesm(gt); }'
no "explicit cast" "$PT" 'struct node *f(struct node *p) { return *(struct node **)&p->next; }'
no "static T ** = array of marked" "$PT" 'struct node **x = mt;'
no "static T *P32 * = array of ordinary" "$PT" 'struct node * GPUCC_PTR32 *x = gt;'
no "static T ** = &member" "$PT" 'struct node **x = &n0.next;'
yes "static null, marked and T *P32 * tables" 'struct node x[3] = {{0, 1}, {NULL, 2}}; struct node * GPUCC_PTR32 *y = mt; struct node **z = gt; struct node * GPUCC_PTR32 w[] = {0, 0};'
yes "through void *" 'void f(struct node *p) { takesv(&p->next); takesv(mt); }'
yes "other attributes on pointers" 'struct s { char * __attribute__((aligned(8))) a; char *b __attribute__((unused)); int gpucc_ptr32; };'

# run time: a pointer that does not fit stops the program with a message, wherever it is stored
trap_() { # name, statement; `hi` is a pointer above 4 GB
  printf '%s#include <stdio.h>\nstatic struct node *va(int k, ...) { va_list a; va_start(a, k); struct node *r = va_arg(a, ref); va_end(a); return r; }\nstatic ref id(ref p) { return p; }\nstruct two { struct node * GPUCC_PTR32 a, * GPUCC_PTR32 b; };\nint main(int argc, char **argv) { struct node *hi = (struct node *)(argv), *p = malloc(sizeof *p); p->next = 0; p->key = argc; struct two t = {0, 0};\n %s\n printf("went on %%d %%d\\n", p->next == hi, t.a == t.b); return 0; }\n' "$P" "$2" > $W/r.c
  rm -f $W/r; $R 60 $G -fptr32 $W/r.c -o $W/r >$W/log 2>&1; { $W/r >$W/out 2>$W/err; rc=$?; } 2>/dev/null
  [ $rc = 134 ] && grep -q "gpucc_ptr32: a pointer above 4 GB was stored" $W/err && [ ! -s $W/out ] && ok "stops: $1" || { bad "stops: $1 (exit $rc)"; head -3 $W/log $W/err; }
}
trap_ "assignment" 'p->next = hi;'
trap_ "chained assignment" 'struct node *q = p->next = hi; if (q == p) return 5;'
trap_ "initializer" 'struct two u = {p, hi}; t = u;'
trap_ "compound literal" 't = (struct two){.b = hi};'
trap_ "static object" 'm = hi;'
trap_ "array element" 'mt[argc] = hi;'
trap_ "conditional" 'p->next = argc ? hi : p->next;'
trap_ "comma" 'p->next = (argc++, hi);'
trap_ "cast to the marked type" 'p->next = (ref)hi;'
trap_ "through a marked typedef parameter and return value" 'p->next = id(hi);'
trap_ "va_arg of a marked typedef" 'p->next = va(1, hi);'
trap_ "arithmetic past 4 GB" 'p->next = p; p->next += 0x20000000L;'
trap_ "increment past 4 GB" 'char * GPUCC_PTR32 c[1]; c[0] = (char *)0xffffffffUL; c[0]++; if (c[0]) return 5;'
trap_ "decrement below 0" 'p->next = 0; p->next--;'

printf '%svoid f(struct node *p, struct node *q) { p->next = q; }' "$P" > $W/c.c
printf '%svoid f(struct node *p, struct node *q) { p->next = q->next; q->next = 0; }' "$P" > $W/s.c
$R 60 $G -c $W/c.c -o $W/c.o; $R 60 $G -c -fno-ptr32-check $W/c.c -o $W/cn.o; $R 60 $G -c $W/s.c -o $W/s.o
[ "$(objdump -d $W/c.o | grep -c ud2)" = 1 ] && ok "one test for one store" || bad "one test for one store"
[ "$(objdump -d $W/cn.o | grep -c ud2)" = 0 ] && ok "-fno-ptr32-check: no test" || bad "-fno-ptr32-check: no test"
[ "$(objdump -d $W/s.o | grep -c ud2)" = 0 ] && ok "no test for a marked pointer copied, or null" || bad "no test for a copy or null"
printf '%sint main(void) { struct node *p = malloc(8); p->next = p; return 0; }' "$P" > $W/l.c
rm -f $W/l; $R 60 $G $W/l.c -o $W/l >$W/log 2>&1; grep -q gpucc_ptr32_link_with_fptr32 $W/log && [ ! -x $W/l ] && ok "without -fptr32: link error" || bad "without -fptr32: link error"
printf 'int printf(const char *, ...); int main(void) { __builtin_trap(); }' > $W/i.c
$R 60 $G -fptr32 $W/i.c -o $W/i >/dev/null 2>&1; { $W/i 2>$W/err; rc=$?; } 2>/dev/null; [ $rc = 132 ] && [ ! -s $W/err ] && ok "another ud2 is still an illegal instruction" || bad "another ud2"
exit $fail
