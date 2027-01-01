#!/bin/bash
# Names that are not declared are errors, as in gcc: undeclared.sh <gpucc> <work directory>
G=$1; W=$2; bad=0
e() { printf '%s\n' "$3" > $W/und.c; $G -c $4 $W/und.c -o $W/und.o >/dev/null 2>$W/und.err; local rc=$?
      if [ $rc = 0 ] || ! grep -q "und.c.*'$2'" $W/und.err; then echo "no error for: $1 (exit code $rc)"; bad=1; fi; }
o() { printf '%s\n' "$2" > $W/und.c; $G -c $3 $W/und.c -o $W/und.o >/dev/null 2>$W/und.err || { echo "refused: $1: $(head -2 $W/und.err)"; bad=1; }; }
e "a call" nope 'int f(int x) { return nope(x) + 1; }'
e "a call, C17" nope 'int f(int x) { return nope(x) + 1; }' -std=gnu17
e "a call of a library function" strlen 'int f(const char *s) { return strlen(s); }'
e "a variable" nope 'int f(int x) { return x + nope; }'
e "an assignment" nope 'void f(int x) { nope = x; }'
e "an argument" nope 'int g(int); int f(void) { return g(nope); }'
e "a condition" nope 'int f(int x) { if (nope) x++; while (x < 3) x++; return x; }'
e "a local out of scope" t 'int f(int x) { { int t = x; x += t; } return t; }'
e "a parameter of another function" y 'int g(int y) { return y; } int f(int x) { return y; }'
e "an array" nope 'int f(int i) { return nope[i]; }'
e "a structure" nope 'int f(void) { return nope.x; }'
e "a pointer" nope 'int f(void) { return nope->x; }'
e "an address" nope 'int *f(void) { return &nope; }'
e "++" nope 'void f(void) { nope++; }'
e "an operand of sizeof" nope 'int f(void) { return sizeof nope; }'
e "an operand of sizeof in parentheses" nope 'int f(void) { return sizeof(nope); }'
e "a static initialiser" nope 'int a = nope;'
e "the address in a static initialiser" nope 'int *a = &nope;'
e "a static table" nope 'int a[] = { 1, nope, 3 };'
e "an array length" nope 'int a[nope];'
e "an enumerator" nope 'enum { A = nope };'
e "a case label" nope 'int f(int x) { switch (x) { case nope: return 1; } return 0; }'
e "a length in a parameter" nope 'int f(int n, int a[nope]) { return a[0]; }'
e "a length in a structure" nope 'struct S { int n; int a[nope]; };'
e "a length in sizeof" nope 'int a = sizeof(int[nope]);'
o "a parameter as a length" 'int f(int n, int a[n], int b[static n], int c[restrict n * 2]) { return a[0] + b[0] + c[0]; } int g(int n, int m, double x[n][m]);'
big=$(for i in $(seq 400); do echo "if (x > $i) { s += x * $i; for (int k = 0; k < x; k++) { s ^= k + $i; } }"; done)   # compiled in parts
e "a call in a large function" nope "int f(int x) { int s = 0; if (nope(x) == 3) { s++; } $big return s; }"
e "a call at the end of a large function" nope "int f(int x) { int s = 0; $big if (nope(x) == 3) { s++; } return s; }"
e "a variable in a large function" nope "int f(int x) { int s = 0; $big if (nope == 3) { s++; } $big return s; }"
o "a large function" "int g(int); int f(int x) { int s = 0; $big if (g(x) == 3) { s++; } $big return s; }"
o "a call in C89" 'int f(int x) { return nope(x) + 1; }' -std=gnu89
o "a call, -ansi" 'int f(int x) { return nope(x) + 1; }' -ansi
o "a call, -fpermissive" 'int f(int x) { return nope(x) + 1; }' -fpermissive
o "names that are there" 'int puts(const char *); typedef int T; enum { E = 3 }; struct S { int x, y; }; extern int ex; static int later(int);
int kr(a, b) int a; T b; { return a + b; }
int f(int x) { extern int inner(int); struct S s = { .y = E, .x = x }; T t = sizeof(T) + sizeof s.x + _Alignof(T); puts(__func__); puts(__FUNCTION__); puts(__PRETTY_FUNCTION__);
  enum { L = E + 1 }; typedef struct S Q; Q q = s; { int u = t; t += u; } void *l = &&out; if (x) goto *l; int a[E], b[L]; a[0] = b[0] = 1; __auto_type z = q; t += ({ int w = 4; w + z.x; });
  for (int i = 0, j = 1; i < 3; i++) t += i * j; t += __builtin_offsetof(struct S, y) + __builtin_constant_p(x) + __builtin_abs(x); __asm__("nop" : : [nm] "r"(t));
out: return later(t) + inner(ex) + kr(1, 2) + a[0] + _Generic(x, int: E, default: 0) + __COUNTER__ + __LINE__; }
static int later(int x) { register int r = x; static int st = E; return r + st++ + f(0); }'
e "a label" nope 'void f(void) { goto nope; }'
e "a label of another block" in 'int f(int x) { { __label__ in; in: x++; } if (x < 3) goto in; return x; }'
# the line of the first use, also in a header and through a macro
printf 'int a;\n#define USE(x) x\nint f(int x)\n{\n  x++;\n  return USE(nope) + nope;\n}\n' > $W/und.c; $G -c $W/und.c -o $W/und.o 2>$W/und.err; grep -q "und\.c:6: 'nope' undeclared" $W/und.err || { echo "the line of a name: $(head -2 $W/und.err)"; bad=1; }
printf '\nint g(int x) { return nope(x); }\n' > $W/und.h; printf '#include "und.h"\n' > $W/und.c; $G -c $W/und.c -o $W/und.o 2>$W/und.err; grep -q "und\.h:2: .*'nope'" $W/und.err || { echo "the line in a header: $(head -2 $W/und.err)"; bad=1; }
# _Generic: a name in the arm that is taken is reported, with its line
e "the arm of _Generic that is taken" nope 'int f(int x) { return _Generic(x, int: nope, default: 1); }'
o "the other arm" 'int f(int x) { return _Generic(x, int: 1, default: nope); }'
printf 'int f(int x)\n{\n  return _Generic(x, int: 1, default: nope)\n    + _Generic(x, long: 2,\n      int: nope2);\n}\n' > $W/und.c; $G -c $W/und.c -o $W/und.o 2>$W/und.err; { grep -q "und\.c:5: 'nope2' undeclared" $W/und.err && ! grep -q "'nope'" $W/und.err; } || { echo "the arms of _Generic: $(head -2 $W/und.err)"; bad=1; }
exit $bad
