#!/bin/bash
# The link step (docs/link-step.md, GPUCC_LINK_STEP=1): a makefile build gets small pointers, and whatever does not fit leaves the
# plain program.   tests/hip/link_step.sh [path-to-gpucc]
ulimit -c 0
cd "$(dirname "$0")/../.."
G=$(readlink -f "${1:-build-hip/gpucc}"); R=$PWD/tests/hip/grun.sh
W=$(mktemp -d) && [ -d "$W" ] || { echo 'FAIL  no work directory'; exit 1; }
trap 'rm -rf "${W:?}"' EXIT; fail=0
ok() { echo "ok    $1"; }; bad() { echo "FAIL  $1"; fail=1; }
cd "$W" || exit 1; export GPUCC_LINK_STEP=1 GPUCC_LINK_STEP_REPORT=1; unset SOURCE_DATE_EPOCH
cat > n.h <<'END'
struct node { struct node *next, *other; int key; };
struct node *cons(int k, struct node *n); long sum(struct node *p);
END
cat > m.c <<'END'
#include <stdio.h>
#include "n.h"
int main(void) { struct node *l = 0; int i; for (i = 0; i < 10; i++) l = cons(i, l); printf("%ld\n", sum(l)); return 0; }
END
cat > c.c <<'END'
#include <stdlib.h>
#include "n.h"
struct node *cons(int k, struct node *n) { struct node *p = malloc(sizeof *p); p->next = n; p->other = n; p->key = k; return p; }
END
cat > s.c <<'END'
#include "n.h"
long sum(struct node *p) { long s = 0; for (; p; p = p->next) s = s * 3 + p->key + (p->other ? p->other->key : 0); return s; }
END
printf 'p: m.o c.o s.o\n\t$(CC) -o $@ m.o c.o s.o\n%%.o: %%.c n.h\n\t$(CC) $(CFLAGS) -MMD -MF $*.d -c $< -o $@\n' > Makefile
g() { "$R" 100 "$G" "$@" >> log 2>&1; }
# is NAME PROGRAM small|plain: the kind of program, and that it prints the right sum
is() {
  local k=plain; [ -x "$2" ] || { bad "$1 (no program)"; tail -3 log; return; }
  nm "$2" | grep -q gpucc_p32 && k=small
  if [ "$k" = "$3" ] && [ "$("./$2")" = 472395 ]; then ok "$1: $3"; else bad "$1: $k (expected: $3), or a wrong result"; tail -3 log; fi
}
make -s -j2 CC="$G" CFLAGS=-O2 > log 2>&1; is "make -j2, makefile untouched" p small
gcc m.o c.o s.o -o p2; is "gcc links" p2 plain
[ "$(readelf -SW p2 | grep -c gpucc)" = 0 ] && ok "nothing of it in the program" || bad "section in the program"
ar rcs l.a c.o s.o; g m.o l.a -o p3; is "static library" p3 small
mkdir sub; cp n.h s.c sub; (cd sub && "$R" 100 "$G" -O2 -c s.c -o ../sd.o >> ../log 2>&1); g m.o c.o sd.o -o p4; is "file from another directory" p4 plain
gcc -O2 -c s.c -o sg.o; g m.o c.o sg.o -o p5; is "one object by gcc" p5 plain
cp m.o ms.o; strip --strip-debug ms.o; g ms.o c.o s.o -o p6; is "stripped object" p6 small
ld -r c.o s.o -o cs.o; g m.o cs.o -o p7; is "objects joined by ld -r" p7 plain
g -O1 -c s.c -o s1.o; g m.o c.o s1.o -o p8; is "one file with other options" p8 plain
GPUCC_LINK_STEP= "$R" 100 "$G" -O2 -c s.c -o s0.o >> log 2>&1; g m.o c.o s0.o -o p9; is "object without a recipe" p9 plain
GPUCC_LINK_STEP= "$R" 100 "$G" m.o c.o s.o -o p10 >> log 2>&1; is "link without the step" p10 plain
cp n.h n.keep; echo '/* */' >> n.h; g m.o c.o s.o -o p11; is "header changed since" p11 plain
rm n.h; g m.o c.o s.o -o p12; is "header gone" p12 plain; cp n.keep n.h
if g m.o c.o -o p13 || [ -e p13 ]; then bad "link error: no status, or a program in spite of it"; else ok "link error: status and no program"; fi
echo 'int main(void) { return 0; }' > e.c; g -c e.c -o e.o; g e.o -o pe; ./pe && ok "nothing to gain: plain program" || bad "nothing to gain"
if ls | grep -q '\.step'; then bad "left-over files"; else ok "no files left over"; fi
# The same input gives the same object, also from a copy of the compiler with another date; a build that asks for reproducible files gets no recipe.
n=0; for i in 1 2 3 4; do g -O2 -c m.c -o r$i.o; cmp -s r1.o r$i.o && n=$((n + 1)); done; [ $n = 4 ] && ok "the same object four times" || bad "objects differ from run to run"
GPUCC_LINK_STEP= "$R" 100 "$G" -O2 -c m.c -o rp.o >> log 2>&1
SOURCE_DATE_EPOCH=1 "$R" 100 "$G" -O2 -c m.c -o re.o >> log 2>&1; cmp -s rp.o re.o && ok "SOURCE_DATE_EPOCH: the plain object" || bad "SOURCE_DATE_EPOCH"
g -O2 -ffile-prefix-map="$W"=. -c m.c -o rf.o; cmp -s rp.o rf.o && ok "-ffile-prefix-map: the plain object" || bad "-ffile-prefix-map"
objcopy -R .gpucc.recipe r1.o ra.o; objcopy rp.o rb.o; cmp -s ra.o rb.o && ok "but for the section the plain object" || bad "the recipe changes the object"
# Many links at once, each with its child, while others compile: nobody may wait for somebody who waits for him.
printf 'all: %s\nq%%: m.o c.o s.o\n\t$(CC) -o $@ m.o c.o s.o\nx%%.o: s.c\n\t$(CC) -O2 -c s.c -o $@\n' "$(echo q{1..8} x{1..8}.o)" > M2
if timeout 300 make -s -j16 -f M2 CC="$G" all >> log 2>&1; then
  n=0; for i in 1 2 3 4 5 6 7 8; do [ "$(./q$i)" = 472395 ] && nm q$i | grep -q gpucc_p32 && n=$((n + 1)); done
  [ $n = 8 ] && ok "make -j16: 8 links and 8 compiles at once" || bad "make -j16: $n of 8 programs right"
else bad "make -j16 stopped or failed"; fi
exit $fail
