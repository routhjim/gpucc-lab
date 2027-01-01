#!/bin/bash
# -E, and the files of dependencies for make (-MD and its like), against gcc's.   tests/hip/deps.sh [gpucc]
cd "$(dirname "$0")/../.." || exit 1
G=${1:-$PWD/build-hip/gpucc}; R=$PWD/tests/hip/grun.sh; W=$(mktemp -d); trap 'rm -rf "${W:?}"' EXIT; fail=0; cd $W || exit 1
ok() { echo "ok    $1"; }; bad() { echo "FAIL  $1"; fail=1; }
g() { "$R" 60 "$G" "$@"; }
mkdir -p inc sys sub out; printf '#include "a b.h"\n#include <stdio.h>\n#include "inc/x.h"\n#include <s.h>\n#ifdef NOT\n#include "never.h"\n#endif\nint main(void) { return X; }\n' > m.c
printf '#pragma once\n' > "a b.h"; printf '#include "y.h"\n#define X Y\n' > inc/x.h; echo '#define Y 0' > inc/y.h; echo '#include "s2.h"' > sys/s.h; echo '#define S 1' > sys/s2.h; printf '#define H "inc/y.h"\n#include H\nint sub(void) { return Y; }\n' > sub.c
# rules as sets: target lines and dependencies, joined, in any order
rules() { sed -e ':a;/\\$/{N;s/\\\n//;ba}' "$1" | sed 's/\\ /@/g' | awk -F: 'NF>1{n=split($2,d," "); t=split($1,x," "); for(i=1;i<=t;i++) print "T " x[i]; for(i=1;i<=n;i++) print "D " d[i]}' | sort -u; }
same() { # name, file, arguments
  local n=$1 f=$2; shift 2; rm -f "$f"; gcc -w "$@" > r.out 2>&1; rm -f ref.d; [ -f "$f" ] && mv "$f" ref.d || cp r.out ref.d; rm -f "$f"; g "$@" > g.out 2> g.err; [ -f "$f" ] && cp "$f" got.d || cp g.out got.d
  rules ref.d | grep -v "stdc-predef\|/usr/lib/gcc" > a; rules got.d > b; [ -s a ] && [ -z "$(comm -23 a b)" ] && ok "$n$([ -n "$(comm -13 a b)" ] && echo " (and $(comm -13 a b | wc -l) more)")" || { bad "$n"; diff a b | head -6; head -3 g.err; }; }
same "-MMD -c" m.d -MMD -c m.c -isystem sys; same "-MMD -c -o" out/o.d -MMD -c m.c -isystem sys -o out/o.o; same "-MMD -MP -MQ -MT" o.d -MMD -MP -MQ 'a$b' -MT 'c$d' -c m.c -isystem sys -o o.o
same "-MD -MF, as automake does" .deps.Tpo -MT m.o -MD -MP -MF .deps.Tpo -c -o m.o m.c -isystem sys; same "-Wp,-MMD" .m.o.d -Wp,-MMD,.m.o.d -c -o m.o m.c -isystem sys; same "-MM" none -MM m.c -isystem sys; same "-M" none -M m.c -isystem sys
same "-MM -MF -MT" q.d -MM m.c -isystem sys -MF q.d -MT z; same "-MM, two files, a name from a macro" none -MM m.c sub.c -isystem sys; rm -f prog; same "-MMD and a link" prog.d -MMD m.c -isystem sys -o prog
[ -x prog ] && ./prog && ok "the program of -MMD is there" || bad "the program of -MMD is there"
# a makefile as they are: one header changes, one object is made again
printf 'O=m.o sub.o\np: $(O)\n\t$(CC) -o $@ $(O)\n%%.o: %%.c\n\t$(CC) -MMD -MP -isystem sys -c $< -o $@\n-include $(O:.o=.d)\n' > Makefile; echo 'int main2(void);' >> inc/x.h
m() { make CC="$R 60 $G" 2>&1 | grep -c -- "-c "; }; rm -f *.o *.d; a=$(m); b=$(m); sleep 1.1; echo '/* */' >> inc/x.h; c=$(m); sleep 1.1; echo '/* */' >> inc/y.h; d=$(m); sleep 1.1; rm inc/x.h; printf '#include "y.h"\n#define X Y\n' > inc/x2.h; sed -i 's#inc/x.h#inc/x2.h#' m.c; e=$(m)
[ "$a $b $c $d $e" = "2 0 1 2 1" ] && ok "make builds what a header changes, and a header may go" || bad "make: $a $b $c $d $e, not 2 0 1 2 1"
# -E
printf '#define F(x) ((x) * K)\n#define K 3\n#include "inc/y.h"\n#if K > 2\nint a = F(4);\n#else\nint b;\n#endif\nconst char *s = __FILE__; int l = __LINE__;\n' > e.c
t() { grep -v '^#' | tr -s ' \n\t' ' ' | sed 's/ \([;)*,]\)/\1/g; s/^ //; s/ $//'; }
w="$(gcc -E e.c | t)"; [ "$(g -E e.c 2>/dev/null | t)" = "$w" ] && ok "-E" || { bad "-E"; g -E e.c | t; }; g -E -P e.c -o e.i 2>/dev/null; [ -s e.i ] && ! grep -q '^#' e.i && [ "$(t < e.i)" = "$w" ] && ok "-E -P -o" || bad "-E -P -o"
g -E e.c 2>/dev/null | grep -q '^# [0-9]* "e.c"' && ok "-E: where it comes from" || { bad "-E: where it comes from"; g -E e.c | head; }
echo '#define Q 9' > e2.h; [ "$(printf '#include "e2.h"\nint z = Q;\n' | g -E - 2>/dev/null | t)" = "int z = 9;" ] && ok "-E -" || bad "-E -"
printf 'A = __linux__\nB = K\n' > v.lds; [ "$(g -E -P -DK=5 v.lds 2>/dev/null | t)" = "A = 1 B = 5" ] && ok "-E of another kind of text" || bad "-E of another kind of text"
printf '#include "not_there.h"\nint a;\n' > n.c; g -E n.c > n.i 2>/dev/null && bad "-E with a missing header" || ok "-E with a missing header fails"; printf '#error no\n' > n.c; g -E n.c >/dev/null 2>&1 && bad "-E with #error" || ok "-E with #error fails"; g -M missing.c >/dev/null 2>&1 && bad "-M of no file" || ok "-M of no file fails"
g -E e.c > e2.c 2>/dev/null; [ -s e2.c ] && g -w -c e2.c -o e2.o >/dev/null 2>&1 && ok "what -E wrote compiles" || bad "what -E wrote compiles"
# __FILE__: names as they were given
mkdir -p d/i; echo 'static const char *h1(void) { return __FILE__; }' > d/h1.h; echo 'static const char *h2(void) { return __FILE__; }' > d/i/h2.h; echo 'static const char *h3(void) { return __FILE__; }' > inc/h3.h
printf '#include <stdio.h>\n#include <assert.h>\n#include "h1.h"\n#include "i/h2.h"\n#include <h3.h>\nint main(int c, char **v) { puts(__FILE__); puts(h1()); puts(h2()); puts(h3()); fflush(stdout); assert(c > 1); return 0; }\n' > d/f.c
f() { gcc -w "$@" -o rf 2>/dev/null; ./rf > a 2>&1; rm -f gf; g -w "$@" -o gf >/dev/null 2>&1; ./gf > b 2>&1; sed -i 's/^[rg]f: //; s/Aborted.*//' a b; [ -s a ] && cmp -s a b && ok "__FILE__ [$*]" || { bad "__FILE__ [$*]"; diff a b; }; }
ulimit -c 0; f d/f.c -Iinc; f ./d/f.c -I./inc; f "$W/d/f.c" -I"$W/inc/"; f -ffile-prefix-map=d/=X/ d/f.c -Iinc; f "$W/d/f.c" -Iinc "-fmacro-prefix-map=$W=."; cd d; f f.c -I../inc; cd ..; cd sub; f ../d/f.c -I ../inc; cd ..
# -U, in order with -D
printf 'int a = A, b = B, c =\n#ifdef __linux__\n1\n#else\n2\n#endif\n, d = AB;\n' > u.c; for o in "-DA=1 -DB=2 -UA -DAB=4" "-UB -DB=3 -D A=5 -U __linux__ -DAB" "-DA -DA=7 -UAB"; do [ "$(g -E -P $o u.c 2>/dev/null | t)" = "$(gcc -w -E -P $o u.c | t)" ] && ok "$o" || { bad "$o"; g -E -P $o u.c | t; }; done
# assembler sources
printf '#include "v.inc"\n.text\n.globl f\nf: mov $V, %%eax\n#ifdef __ASSEMBLER__\n ret\n#endif\n.section .note.GNU-stack,"",@progbits\n' > as1.S; echo '#define V 42' > v.inc; printf '.text\n.globl h\nh: mov $7, %%eax\n ret\n.section .note.GNU-stack,"",@progbits\n' > as2.s
printf 'int f(void); int h(void); int main(void) { return f() + h() - 49; }\n' > asm.c; rm -f pa as1.o as1.d; g asm.c as1.S as2.s -o pa >/dev/null 2>&1; [ -x pa ] && ./pa && ok "x.c x.S x.s in one command" || bad "x.c x.S x.s in one command"
g -MMD -MP -c as1.S -o as1.o >/dev/null 2>&1; g -c as2.s >/dev/null 2>&1; g -c asm.c >/dev/null 2>&1; rm -f pa; g asm.o as1.o as2.o -o pa >/dev/null 2>&1; [ -x pa ] && ./pa && grep -q "^as1.o: as1.S v.inc" as1.d && ok "-c x.S, with -MMD" || { bad "-c x.S, with -MMD"; cat as1.d; }
echo ' nonsense %zz' > as3.s; g -c as3.s >/dev/null 2>&1 && bad "wrong assembler text taken" || ok "wrong assembler text refused"; [ -z "$(ls /tmp/gpucc_as_* 2>/dev/null)" ] && ok "nothing is left in /tmp" || bad "left in /tmp: $(ls /tmp/gpucc_as_* | head -3 | xargs)"
exit $fail
