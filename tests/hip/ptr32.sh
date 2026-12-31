#!/bin/bash
# 32-bit pointers (docs/ptr32.md): uses that must work, uses that must be refused at compile time, the
# range test at run time, and programs without a marked pointer.   tests/hip/ptr32.sh [path-to-gpucc]
ulimit -c 0
cd "$(dirname "$0")/../.."
G=${1:-$PWD/build-hip/gpucc}; R=$PWD/tests/hip/grun.sh; L=$(dirname "$G")
W=$(mktemp -d); trap 'rm -rf $W' EXIT; fail=0
ok() { echo "ok    $1"; }; bad() { echo "FAIL  $1"; fail=1; }
[ $L/libgpucc_ptr32_34g.a -nt runtime/gpucc_ptr32.c ] || runtime/build.sh $L >/dev/null || bad "runtime library build"

gcc -O1 -w -iquote include tests/hip/ptr32.c -o $W/ref && $W/ref >/dev/null && ok "every form, gcc (ordinary pointers)" || bad "every form, gcc"
(echo '__asm__(".globl p32_marker\n.set p32_marker, 1");'; cat tests/hip/ptr32.c) > $W/viaas.c
# Per form: everything in the low area, everything in the overflow area (0 MB low), and a mixture. 4g has no overflow area.
form_() { # source, low areas, options...
  local src=$1 low=$2; shift 2; rm -f $W/t; $R 60 $G "$@" -Iinclude $src -o $W/t >$W/log 2>&1
  for mb in $low; do [ -x $W/t ] && [ "$(GPUCC_PTR32_LOW_MB=${mb#-} $W/t)" = "ptr32 ok" ] && ok "every form [$* $(basename $src .c)] low area [$mb]" || bad "every form [$* $(basename $src .c)] low area [$mb]"; done
}
T=tests/hip/ptr32.c
for v in "" -O0 -fno-ptr32-check -fvectorize -fptr32=10g; do form_ $T "- 0 1" $v; done
for v in -fno-strict-aliasing --target=generic -fptr32 -fptr32=4g "-fptr32=4g -fno-ptr32-check" -fno-ptr32; do form_ $T - $v; done
form_ $W/viaas.c "- 1"; form_ $W/viaas.c 1 -fptr32=10g; form_ $W/viaas.c - -fptr32=4g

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

# run time: a pointer from outside. With 4g it stops the program with the cause; the other forms number it and go on.
why=stack; form=; low=; went=
trap_() { # name, statement; `hi` is a pointer into the stack. The message must contain $why.
  printf '%s#include <stdio.h>\n#include <sys/mman.h>\nstatic struct node *va(int k, ...) { va_list a; va_start(a, k); struct node *r = va_arg(a, ref); va_end(a); return r; }\nstatic ref id(ref p) { return p; }\nstruct two { struct node * GPUCC_PTR32 a, * GPUCC_PTR32 b; };\nint main(int argc, char **argv) { struct node *hi = (struct node *)(argv), *p = malloc(sizeof *p); p->next = 0; p->key = argc; struct two t = {0, 0};\n %s\n printf("went on %%d %%d\\n", p->next == hi, t.a == t.b); return 0; }\n' "$P" "$2" > $W/r.c
  rm -f $W/r; $R 60 $G $form $W/r.c -o $W/r >$W/log 2>&1; { GPUCC_PTR32_LOW_MB=$low $W/r >$W/out 2>$W/err; rc=$?; } 2>/dev/null
  if [ "$form" != -fptr32=4g ]; then
    [ $rc = 0 ] && grep -q "^went on $went" $W/out && [ ! -s $W/err ] && ok "goes on [$form]: $1" || { bad "goes on [$form]: $1 (exit $rc)"; head -3 $W/log $W/err $W/out; }
    return
  fi
  [ $rc = 134 ] && grep -q "gpucc_ptr32: 0x[0-9a-f]* does not fit in a 32-bit pointer .*$why" $W/err && [ ! -s $W/out ] && ok "stops [$form]: $1" || { bad "stops [$form]: $1 (exit $rc)"; head -3 $W/log $W/err; }
}
for form in "" -fptr32=10g -fptr32=4g; do
why=stack; went=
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
trap_ "local variable" 'struct node l; p->next = &l;'
why="did not come from malloc"
trap_ "mmap" 'p->next = mmap(0, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);'
why="shared library"
trap_ "static data of the C library" 'p->next = (void *)stdout;'
why="not the address of anything"
trap_ "arithmetic past the end" 'p->next = p; p->next += 0x20000000L;'
trap_ "decrement below 0" 'p->next = 0; p->next--;'
done
form=-fptr32=4g
trap_ "increment past 4 GB" 'char * GPUCC_PTR32 c[1]; c[0] = (char *)0xffffffffUL; c[0]++; if (c[0]) return 5;'
low=1; why="is full.*-fptr32 "; trap_ "area full" 'p->next = malloc(2000000);'
for form in "" -fptr32=10g; do low=; went="1 1"
trap_ "equal to itself, stack" 'p->next = hi; t.a = t.b = p->next;'
went="0 1"
trap_ "between the areas" 'p->next = (struct node *)0x80000000UL; if (p->next != (struct node *)0x80000000UL) return 5;'
trap_ "around the window" 'static const unsigned long a[] = {0x7ffffff0UL, 0x7fffffffUL, 0x80000000UL, 0x1fffffffcUL, 0x1ffffffffUL, 0x200000000UL, 0x3effffffcUL, 0x3f0000000UL, 0x7dffffff8UL, 0x7ffffffffUL, 0x800000000UL, 0x800000004UL, 0xfbffffff0UL, 0xfc0000000UL, 0xffffffff0UL, 0x1000000000UL, ~0UL}; int i; for (i = 0; i < 17; i++) { p->next = (struct node *)a[i]; if ((unsigned long)p->next != a[i]) return 5; t.a = p->next; if (t.a != p->next) return 6; } t.a = 0;'
low=0; trap_ "middle of an overflow block" 'char * GPUCC_PTR32 c[2]; int i; for (i = 0; i < 16; i++) { c[0] = (char *)p + i; c[1] = c[0]; if (c[1] != (char *)p + i) return 5; }'
done
form=; low=; went=

# compile-time warnings
w() { printf '%s%s\n' "$P" "$3" > $W/w.c; $R 60 $G -c $4 $W/w.c -o $W/w.o >$W/log 2>&1; rc=$?; n=$(grep -c "warning: .*$2" $W/log); [ $rc = 0 ] && [ $n = $5 ] && ok "warning ($5): $1" || { bad "warning ($5): $1"; head -3 $W/log; }; }
w "address of a local" "local variable" 'void f(struct node *p) { struct node l = {0, 1}; p->next = &l; }' -fptr32=4g 1
w "address of a static object" "static object" 'void f(struct node *p) { p->next = &n0; }' -fptr32=4g 1
w "string" "static object" 'struct s { const char * GPUCC_PTR32 t; }; void f(struct s *p) { p->t = "abc"; }' -fptr32=4g 1
w "none for a parameter, a call, null, a copy" "" 'void f(struct node *p, struct node *q) { p->next = q; p->next = malloc(8); p->next = 0; p->next = q->next; }' "" 0
w "none where every pointer can be stored" "" 'void f(struct node *p) { struct node l = {0, 1}; p->next = &l; m = &n0; }' "" 0
w "none with -fno-ptr32" "" 'void f(struct node *p) { struct node l = {0, 1}; p->next = &l; m = &n0; }' -fno-ptr32 0

printf '%svoid f(struct node *p, struct node *q) { p->next = q; }' "$P" > $W/c.c
printf '%svoid f(struct node *p, struct node *q) { p->next = q->next; q->next = 0; }' "$P" > $W/s.c
for f in "" -fptr32=4g -fptr32=10g; do
  $R 60 $G -c $f $W/c.c -o $W/c.o; $R 60 $G -c $f -fno-ptr32-check $W/c.c -o $W/cn.o; $R 60 $G -c $f $W/s.c -o $W/s.o
  [ "$(objdump -d $W/c.o | grep -c 'ud2\|call.*0x1fff0000\|ja  ')" = $([ "$f" = -fptr32=4g ] && echo 1 || echo 2) ] && ok "one test for one store [$f]" || bad "one test for one store [$f]"
  [ "$(objdump -d $W/cn.o | grep -c ud2)" = 0 ] && ok "-fno-ptr32-check: no test [$f]" || bad "-fno-ptr32-check: no test [$f]"
  [ "$(objdump -d $W/s.o | grep -c 'ud2\|call')" = 0 ] && ok "no test for a marked pointer copied, or null [$f]" || bad "no test for a copy or null [$f]"
done

# linking: the library comes by itself, forms do not mix, whoever links
printf '%sint other(void); int main(void) { struct node *p = malloc(8); p->next = p; return other(); }' "$P" > $W/x.c
printf '#include "gpucc_ptr32.h"\nstruct node { struct node * GPUCC_PTR32 next; int key; };\nint other(void) { return sizeof(struct node) == 0; }' > $W/y.c
printf 'int other(void) { return 0; }' > $W/z.c
for f in 34g 10g 4g; do $R 60 $G -c -fptr32=$f $W/x.c -o $W/x$f.o; $R 60 $G -c -fptr32=$f $W/y.c -o $W/y$f.o; done
$R 60 $G -c -fno-ptr32 $W/y.c -o $W/yno.o; $R 60 $G -c -fno-ptr32 $W/x.c -o $W/xno.o; gcc -c -w -iquote include $W/y.c -o $W/ygcc.o
lk() { rm -f $W/x; "$@" -o $W/x >$W/log 2>&1; [ -x $W/x ] && $W/x; }
lk $R 60 $G $W/x.c $W/y34g.o && nm $W/x | grep -q gpucc_ptr32_lib_34g && ok "links by itself, with an object file" || bad "links by itself, with an object file"
lk $R 60 $G $W/x.c $W/z.c && ok "links with a file that knows nothing of marks" || bad "links with an unmarked file"
lk gcc $W/x34g.o $W/y34g.o; [ ! -x $W/x ] && grep -q gpucc_ptr32_lib_34g $W/log && ok "another linker driver without the library: link error" || bad "another linker driver without the library"
lk gcc $W/x34g.o $W/y34g.o $L/libgpucc_ptr32_34g.a && ok "another linker driver with the library" || bad "another linker driver with the library"
for m in no gcc 4g 10g; do
  lk $R 60 $G $W/x.c $W/y$m.o; [ ! -x $W/x ] && grep -q "different forms of 32-bit pointers" $W/log && ok "mixed with $m: gpucc refuses" || bad "mixed with $m: gpucc"
  lk gcc $W/x34g.o $W/y$m.o $L/libgpucc_ptr32_34g.a; [ ! -x $W/x ] && ! grep -q "multiple definition" $W/log && grep -q "gpucc_ptr32_lib_\|gpucc_ptr32_and_fno_ptr32_files_mixed" $W/log && ok "mixed with $m: the linker refuses" || bad "mixed with $m: linker"
done
lk $R 60 $G -fno-ptr32 $W/x.c $W/ygcc.o && ! nm $W/x | grep -q "gpucc_ptr32_lib\|T malloc" && ok "-fno-ptr32: ordinary malloc, fits gcc's files" || bad "-fno-ptr32 with a gcc file"
# no marks: nothing changes
$R 60 $G tests/hip/leaf.c -o $W/l1 >/dev/null 2>&1; $R 60 $G -fno-ptr32 tests/hip/leaf.c -o $W/l2 >/dev/null 2>&1
cmp -s $W/l1 $W/l2 && ! nm $W/l1 | grep -q "gpucc_ptr32\| T malloc" && ok "a program without marks: same file, ordinary malloc" || bad "a program without marks"
$R 60 $G $W/x.c $W/z.c -o $W/x >/dev/null 2>&1; [ -z "$($W/x 2>&1)" ] && GPUCC_PTR32_STATS=1 $W/x 2>&1 | grep -q "^gpucc_ptr32: peak in the low area 1 MB of 1536 MB, in the overflow area 0 MB of 31744 MB, past it 0 MB, elsewhere 0 MB; numbered pointers 0x0$" && ok "statistics on request" || bad "statistics"
printf '%sint main(void) { __builtin_trap(); }' "$P" > $W/i.c
$R 60 $G $W/i.c -o $W/i >/dev/null 2>&1; { $W/i 2>$W/err; rc=$?; } 2>/dev/null; [ $rc = 132 ] && [ ! -s $W/err ] && ok "another ud2 is still an illegal instruction" || bad "another ud2"
exit $fail
