#!/bin/bash
# Static initialisers with builtins and library functions: what gcc computes has the same value, what gpucc does not compute is an
# error, and the next declarator of the line is not touched: staticbuiltin.sh <gpucc> <work directory>
G=$1; W=$2/sbi; bad=0; rm -rf $W; mkdir -p $W/o
# name | first initialiser | type
L='builtin_inf|__builtin_inf()|double
inff|-__builtin_inff()|float
huge|__builtin_huge_val()|double
hugef|__builtin_huge_valf()|float
nan|__builtin_nan("")|double
nanf|__builtin_nanf("")|float
NAN|NAN|double
NANneg|-NAN|double
INFINITY|INFINITY|double
HUGE_VAL|HUGE_VAL|double
zerozero|0.0 / 0.0|double
infinf|__builtin_inf() - __builtin_inf()|double
fabs|__builtin_fabs(-2.0)|double
libfabs|fabs(-2.5)|double
copysign|__builtin_copysign(2.0, -0.0)|double
sqrt|sqrt(2.0)|double
floor|__builtin_floor(-2.5)|double
fmax|__builtin_fmax(1.0, 2.0)|double
isnan|__builtin_isnan(0.0 / 0.0) + 2 * !!__builtin_isinf(-HUGE_VAL)|int
abs|__builtin_abs(-4)|long
liblabs|labs(-4L)|long
strlen|__builtin_strlen("abc")|long
libstrlen|strlen("ab" "c\0d")|long
bswap|__builtin_bswap32(1) + (long)__builtin_bswap16(2)|long
bswap64|__builtin_bswap64(5)|long
popcount|__builtin_popcount(255) + __builtin_popcountll(-1LL)|int
clz|__builtin_clz(1) * 100 + __builtin_ctz(8) + __builtin_clzll(1)|int
ffs|__builtin_ffs(8) + __builtin_ffsll(1LL << 40)|int
parity|__builtin_parity(7)|int
constant_p|__builtin_constant_p(3)|int
choose|__builtin_choose_expr(1, 5, 2.5)|int
compat|__builtin_types_compatible_p(int, const int)|int
offsetof|offsetof(struct s, b)|long
expect|__builtin_expect(3, 1)|long
sizeof|sizeof(struct s)|long
cast|(int)3.7|long
cond|1 ? 4 : 5|long
paren|((7))|long'
fs=; i=0
while IFS='|' read -r n e t; do
  for w in file local member; do f=$W/$n.$w.c
    { echo '#include <stdio.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
struct s { int a; double b; };'
      case $w in file) echo "$t x = $e, y = 3.5; int main(void) {";; local) echo "int main(void) { static $t x = $e, y = 3.5;";; member) echo "static struct { int k; $t v; } u[2] = { { 1, $e }, { 2, 3.5 } }; int main(void) { $t x = u[0].v, y = u[1].v; if (u[0].k != 1 || u[1].k != 2) return 1;";; esac
      echo 'printf("%g %g %d\n", (double)x, (double)y, (int)sizeof y); return 0; }'; } > $f
    gcc -std=gnu17 -w $f -o ${f%.c}.g -lm || { echo "gcc refuses $n.$w"; bad=1; }; fs="$fs $f"
  done
done <<< "$L"
$G --outdir $W/o $fs > $W/log 2>&1 || { grep error $W/log | head; bad=1; }
for f in $fs; do b=$(basename $f .c)
  gcc $W/o/$b.o -o $W/$b.p -lm 2>/dev/null && [ "$($W/$b.p)" = "$($W/$b.g)" ] || { echo "$b: $([ -x $W/$b.p ] && $W/$b.p) instead of $($W/$b.g)"; bad=1; }
done
# not computed, or no constant: an error, whatever follows
n=0; rm -f $W/e*.c; mkdir -p $W/bad
for e in '__builtin_nans("")' 'atoi("3")' 'getpid()' '__builtin_strlen(buf)' 'strlen("abc" + 1)' 'abs(v)' 'v' '__builtin_strcmp("a", "b")'; do
  for d in "double x = $e, y = 3.5;" "int f(void) { static long x = $e, y = 2; return x + y; }"; do n=$((n + 1))
    printf '#include <string.h>\n#include <stdlib.h>\nextern int v; extern char buf[]; int getpid(void);\n%s\n' "$d" > $W/bad/b$n.c
  done
done
$G --outdir $W/o $W/bad/*.c > /dev/null 2> $W/e.log && { echo "no error at all"; bad=1; }
for i in $(seq $n); do grep -q "error.*/b$i\.c" $W/e.log || { echo "no error for: $(tail -1 $W/bad/b$i.c)"; bad=1; }; done
grep -q undeclared $W/e.log && { echo "a declarator behind a refused initialiser is lost:"; grep undeclared $W/e.log; bad=1; }
# ordinary code: NAN is the positive one there too
printf '#include <math.h>\n#include <stdio.h>\nint main(void) { double d = NAN; float f = NAN; printf("%%g %%g %%g %%d\\n", d, f, -NAN, signbit(d) != 0); return 0; }\n' > $W/n.c
gcc -w $W/n.c -o $W/n.g -lm; $G $W/n.c -o $W/n.p -lm > /dev/null 2>&1; [ "$($W/n.p)" = "$($W/n.g)" ] || { echo "NAN in code: $($W/n.p) instead of $($W/n.g)"; bad=1; }
# a NaN with a payload, by its bits
cat > $W/pay.c <<'EOF'
#include <stdio.h>
#include <string.h>
double x = __builtin_nan("0x12"), y = 3.5; float f = __builtin_nanf("0x34"), g = -__builtin_nanf("7"); struct { int k; double v; } u = { 1, __builtin_nan("0xABCDEF0123") };
int main(void) { static double z = __builtin_nan("18"); unsigned long a, b, c; unsigned d, e; memcpy(&a, &x, 8); memcpy(&b, &u.v, 8); memcpy(&c, &z, 8); memcpy(&d, &f, 4); memcpy(&e, &g, 4); printf("%lx %lx %lx %x %x %g\n", a, b, c, d, e, y); return 0; }
EOF
gcc -w $W/pay.c -o $W/pay.g; $G $W/pay.c -o $W/pay.p > /dev/null 2>&1; [ "$($W/pay.p)" = "$($W/pay.g)" ] || { echo "NaN with a payload: $($W/pay.p) instead of $($W/pay.g)"; bad=1; }
exit $bad
