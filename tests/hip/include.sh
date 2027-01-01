#!/bin/bash
# Include files: absolute paths work, a file that is not there is an error with its place, as is #error: include.sh <gpucc> <work directory>
G=$1; W=$(cd $2 && pwd)/inc; bad=0; rm -rf $W; mkdir -p $W/sub; cd $W
say() { echo "$*"; bad=1; }
ok() { $G -c $2 a.c -o a.o >/dev/null 2>e.txt && { [ -z "$3" ] || nm a.o | grep -q " $3$"; } || say "fails: $1: $(head -2 e.txt)"; }
no() { $G -c $3 a.c -o a.o >/dev/null 2>e.txt && say "no error: $1"; grep -q "$2" e.txt || say "no message: $1: $(head -2 e.txt)"; }
echo 'int in_quoted;' > q.h; echo 'int in_angle;' > sub/g.h; echo 'int deep; /* */' > sub/d.h
echo "#include \"$W/q.h\"" > a.c; ok "absolute, quoted" "" in_quoted
echo "#include <$W/sub/g.h>" > a.c; ok "absolute, angle" "" in_angle
echo "#include \"$W/sub/../q.h\"" > a.c; ok "absolute, with .." "" in_quoted
printf '#define F "%s/q.h"\n#include F\n' $W > a.c; ok "absolute, by macro" "" in_quoted
printf '#define F "q.h"\n#include F\n' > a.c; ok "by macro" "" in_quoted
printf '#include F\n' > a.c; ok "by a macro of the command line" '-DF="sub/g.h"' in_angle; ok "the same, angle" '-I. -DF=<sub/d.h>' deep
printf 'int x;\n\n#include "nothere.h"\n' > a.c; no "quoted" 'a\.c:3:.*nothere\.h'
printf '#include <nothere.h>\n' > a.c; no "angle" 'a\.c:1:.*nothere\.h'
printf '#include "/nowhere/nothere.h"\n' > a.c; no "absolute" 'a\.c:1:.*nothere\.h'
printf '#define F <nothere.h>\n#include F\n' > a.c; no "by macro" 'a\.c:2:'
printf '#pragma once\nint w;\n#include "nothere.h"\nint z;\n' > w.h; printf '#include "w.h"\n' > a.c; no "in a header" 'w\.h:3:.*nothere\.h'
printf '#include "w.h"\n' > b.c; $G -c --outdir $W a.c b.c > /dev/null 2>e.txt && say "no error: two files"; [ $(grep -c 'w\.h:3' e.txt) = 2 ] || say "a header of two files: $(cat e.txt)"
printf '#if 0\n#include "nothere.h"\n#error no\n#endif\n#ifdef NOPE\n#include <nope.h>\n#endif\n#if __has_include("nothere.h") || __has_include(<nothere.h>)\n#error bad\n#endif\n#if 1\nint z;\n#else\n#include "nothere.h"\n#endif\n/* #include "nothere.h" */\nconst char *s = "\\\n#include <nothere.h>\\\n";\n' > a.c; ok "in skipped parts" "" z
printf 'int x;\n#error this cannot be\nint y;\n' > a.c; no "#error" 'a\.c:2:.*this cannot be'
printf '#if defined(X) && X > 2\n#  error "too big"\n#endif\nint y;\n' > a.c; ok "#error not reached" "-DX=1" y; no "#error reached by -D" 'a\.c:2:.*too big' -DX=3
printf '#include "a.c"\n' > a.c; no "a file that includes itself for ever" 'nested more than'
printf '#ifndef N\n#define N 1\n#endif\n#if N == 1\n#undef N\n#define N 2\nint n1;\n#include "x.h"\n#elif N == 2\n#undef N\n#define N 3\nint n2;\n#include "x.h"\n#elif N == 3\n#undef N\n#define N 4\nint n3;\n#include "x.h"\n#elif N == 4\nint n4;\n#endif\n' > x.h; echo '#include "x.h"' > a.c; ok "a header that includes itself three times" "" n4
for i in $(seq 1 28); do echo "#include \"n$((i+1)).h\"" > n$i.h; done; echo 'int bottom;' > n29.h; echo '#include "n1.h"' > a.c; ok "29 deep" "" bottom
echo '#include "late.h"' > a.c; no "a header not there yet" 'late\.h'; echo 'int late;' > late.h; ok "the same header a moment later" "" late
echo 'int v;' > a.c; no "-include of a file that is not there" 'nothere\.h' "-include nothere.h"; ok "-include" "-include q.h" in_quoted
printf 'int a;\n#if 1\nint b;\n#ifdef X\n#endif\n' > a.c; no "#if without #endif" 'a\.c:2:.*#endif'
printf '#if 0\nint b;\n#else\nint c;\n' > a.c; no "#if 0 without #endif" 'a\.c:1:.*#endif'
printf '#ifndef H\n#define H\nint b;\n' > noend.h; printf 'int z;\n#include "noend.h"\n' > a.c; no "a header without #endif" 'noend\.h:1:.*#endif'; printf '#if 0\n#include "noend.h"\n#endif\nint z;\n' > a.c; ok "such a header that is not read" "" z
printf '#define TWO(a, b) a + b\n#define ONE(a) a\n#define NONE() 1\n#define VAR(a, ...) a\nint x = TWO(1, 2) + ONE(1) + NONE() + VAR(1) + VAR(1, 2, 3) + VAR(1,) ONE() TWO(,) + NONE( );\n' > a.c; ok "the right number of macro arguments" "" x
for c in 'TWO(1)' 'TWO(1, 2, 3)' 'ONE(1, 2)' 'TWO()'; do printf '#define TWO(a, b) a + b\n#define ONE(a) a\n\nint x = %s;\n' "$c" > a.c; no "macro arguments: $c" 'a\.c:4:.*arguments'; done
exit $bad
