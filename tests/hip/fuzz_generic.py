#!/usr/bin/env python3
"""Random _Generic selections: types of expressions, with qualifiers, long long beside long, char beside signed char, enums, nested selections,
macros in the manner of <tgmath.h>. fuzz_generic.py SEED prints a program."""
import random, sys
r = random.Random(int(sys.argv[1]))
I = ["_Bool", "char", "signed char", "unsigned char", "short", "unsigned short", "int", "unsigned", "long", "unsigned long", "long long", "unsigned long long"]; F = ["float", "double"]
Q = ["", "", "const ", "volatile ", "const volatile "]
print("#include <stdio.h>\n#include <string.h>\nenum e { A, B }; enum n { N = -1, M }; struct s { int a; }; typedef long long LL; typedef const char CC; typedef int *IP; typedef int A3[3];")
V = []; decl = []
for k in range(14): t = r.choice(I + F); q = r.choice(Q); V.append((f"v{k}", t, "a")); decl.append(f"static {q}{t} v{k} = {r.randint(0, 9)};")
for k in range(10): t = r.choice(I + F + ["void", "struct s", "CC", "LL", "enum e", "enum n"]); q = r.choice(Q); q2 = r.choice(["", "", "const "]); V.append((f"p{k}", t, "v" if t == "void" else "s" if t == "struct s" else "p")); decl.append(f"static {q}{t} *{q2}p{k};")
for k in range(3): t = r.choice(I); decl.append(f"static {r.choice(Q)}{t} a{k}[{k + 2}];"); V.append((f"a{k}", t, "p"))
decl += ["static enum e en; static enum n nn; static struct s st; static const struct s cst; struct m { char c; const long long cl; unsigned char *u; const char *cp; short h[3]; enum e x; struct s in; }; static struct m mm; static const struct m cm; static struct m *const mp = &mm; static const struct m *cmp_ = &cm;",
         "static long long fll(int x) { return x; } static const char *fs(void) { return \"q\"; } static float ff(float x) { return x / 2; } static double fd(double x) { return x / 2; } static long fl(long x) { return x / 2; } static int fi(int x) { return x / 2; }"]
AR = [v for v, t, k in V if k == "a"] + ["en", "nn", "mm.c", "cm.cl", "mp->cl", "cmp_->c", "cm.x", "'a'", "1L", "1LL", "2u", "3ull", "1.0f", "2.0", "fll(1)", "A", "N", "mm.h[1]"]
IN = [v for v, t, k in V if k == "a" and t not in F] + ["en", "nn", "mm.c", "cm.cl", "1LL", "2u", "'b'", "5"]
PT = [v for v, t, k in V if k == "p"] + ["mm.u", "cm.cp", "cmp_->u", "fs()", "\"s\"", "mm.h", "cm.h"]
def ar(d=0):
    k = r.random()
    if d > 2 or k < .35: return r.choice(AR)
    if k < .55: return f"({ar(d + 1)} {r.choice(['+', '-', '*', '/', '<', '==', '&&'])} {ar(d + 1)})"
    if k < .65: return f"({r.choice(IN)} {r.choice(['&', '|', '^', '%', '<<', '>>'])} {r.choice(IN)})"
    if k < .72: return r.choice(["+", "-", "!"]) + f"({ar(d + 1)})"
    if k < .8: return f"(({r.choice(Q)}{r.choice(I + F)}){ar(d + 1)})"
    if k < .87: return f"({ar(d + 1)} ? {ar(d + 1)} : {ar(d + 1)})"
    if k < .92: return f"(0, {ar(d + 1)})"
    if k < .96: return f"sizeof({ar(d + 1)})"
    return f"*({pt(d + 1)})"
def pt(d=0):
    k = r.random()
    if d > 2 or k < .4: return r.choice(PT)
    if k < .55: return f"({pt(d + 1)} + 1)"
    if k < .75: return f"&{r.choice([v for v, t, q in V if q == 'a'] + ['mm.c', 'cm.c', 'cm.cl', 'mp->x', 'cmp_->h[1]', 'cst.a', 'st.a', 'en'])}"
    if k < .9: return f"(({r.choice(Q)}{r.choice(I + F)} *)0)"
    return f"&*({pt(d + 1)})"
G = ", ".join(f"{t}: {k + 1}" for k, t in enumerate(I + F)); BP = I + F
PL = ", ".join(f"{q}{t} *: {100 + 10 * k + j}" for k, t in enumerate(BP) for j, q in enumerate(["", "const ", "volatile ", "const volatile "]))
print("\n".join(decl)); print(f"#define G(x) _Generic((x), {G}, default: 0)\n#define P(x) _Generic((x), {PL}, void *: 1, const void *: 2, struct s *: 3, const struct s *: 4, struct m *: 5, int (*)[3]: 6, default: 0)")
print("#define HALF(x) _Generic((x), float: ff, double: fd, long: fl, default: fi)(x)\n#define NAME(x) _Generic((x), char *: \"str\", const char *: \"cstr\", default: _Generic((x), long long: \"ll\", long: \"l\", int: \"i\", default: \"?\"))")
print("int main(void) {\n  typedef long L; typedef const int *CIP; { typedef unsigned char L; L q = 1; printf(\"%d %d\\n\", G(q), P(&q)); } L z = 2; CIP y = 0; struct loc { L a; const LL b; } lo = {1, 2}; printf(\"%d %d %d %d\\n\", G(z), P(y), G(lo.a), P(&lo.b));")
for _ in range(40):
    k = r.random()
    if k < .45: print(f'  printf("%d ", G({ar()}));')
    elif k < .85: print(f'  printf("%d ", P({pt()}));')
    elif k < .92: print(f'  printf("%g ", (double)HALF({r.choice(["3", "3L", "3.0", "3.0f", "z", "en"])}));')
    else: print(f'  puts(NAME({r.choice([ar(), pt()])}));')
print("  puts(\"\"); return 0;\n}")
