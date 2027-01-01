#!/usr/bin/env python3
"""fuzz_int128.py <seed> [functions]: print a random C program that computes with __int128 and unsigned __int128 next to every other
arithmetic type: operators, compound assignment, ++ and --, conversions, conditions, loops, calls (registers and stack, variadic),
structures, arrays, constants in static initialisers. Compare with gcc -fwrapv."""
import random, sys
R = random.Random(int(sys.argv[1])); NF = int(sys.argv[2]) if len(sys.argv) > 2 else 20
P = print
P("""#include <stdio.h>
#include <stdarg.h>
typedef __int128 S; typedef unsigned __int128 U; typedef unsigned long u64;
#define NI __attribute__((noinline))
static u64 g = 7; struct W { char c; S s; int i; U u[2]; };
static U big(u64 a, u64 b) { return (U)a << 64 | b; }
NI static U mixu(U a, S b) { g = g * 31 + (u64)(a >> 64) + (u64)b; return a * 3 + b; }
NI static S six(int a, S b, long c, U d, unsigned e, S f, U h, char i) { return a + b * 3 - c + (S)(d >> 3) + e * f - h + i; }
NI static S va(int n, ...) { va_list p; va_start(p, n); S r = 1; while (n-- > 0) { r = r * 7 + va_arg(p, S); r ^= va_arg(p, int); } va_end(p); return r; }
NI static struct W mk(S a, U b) { struct W w = { 1, a, 2, { b, a + b } }; return w; }
static inline S il(U a, int n) { if (a >> 127) return -(S)(a >> 1); return a + n; }
static double lim(double d) { return d > 1e18 || d < -1e18 || d != d ? 3.5 : d; }""")
T = ["S", "U", "S", "U", "S", "U", "long", "u64", "int", "unsigned", "short", "unsigned char", "_Bool"]
def lit():
    k = R.randrange(7)
    return [str(R.randrange(10)), f"{R.getrandbits(31)}", f"0x{R.getrandbits(64):x}ul", f"((U)0x{R.getrandbits(R.choice([8, 40, 64])):x} << {R.randrange(128)})", "(-(S)%d)" % R.getrandbits(62), "~(U)0", "((S)1 << 127)"][k]
def cst(d=0):   # a constant expression
    k = R.randrange(9)
    if d > 3 or k < 3: return lit()
    if k == 3: return f"({cst(d+1)} << {R.randrange(31)})"
    if k == 4: return f"({cst(d+1)} >> {R.randrange(31)})"
    if k == 5: return f"({cst(d+1)} {R.choice(['/', '%'])} {R.randrange(1, 1 << 30)})"
    if k == 6: return f"(({cst(d+1)} {R.choice(['<', '>', '<=', '>=', '==', '!='])} {cst(d+1)}) ? {cst(d+1)} : {cst(d+1)})"
    if k == 7: return f"(({R.choice(T)}){R.choice(['', '-', '~'])}{cst(d+1)})"
    return f"({cst(d+1)} {R.choice('+-*&|^')} {cst(d+1)})"
def ex(V, d=0):
    k = R.randrange(20)
    if d > 3 or k < 6: return R.choice(V)[0] if R.random() < .8 else lit()
    a = lambda: ex(V, d + 1)
    if k == 6: return f"({a()} << ((int)({a()}) & {R.choice([31, 31, 15])}))"
    if k == 7: return f"((S)({a()}) >> ((int)({a()}) & 127))"
    if k == 8: return f"((U)({a()}) >> ((int)({a()}) & 127))"
    if k == 9: return f"({a()} / (((U)({a()}) >> {R.randrange(2, 126)}) | 1))"
    if k == 10: return f"((S)({a()}) % ((S)((U)({a()}) >> {R.randrange(2, 126)}) | 1))"
    if k == 11: return f"(({a()}) {R.choice(['<', '>', '<=', '>=', '==', '!='])} ({a()}))"
    if k == 12: return f"(({a()}) ? ({a()}) : ({a()}))"
    if k == 13: return f"({R.choice(['-', '~', '!', '+'])}({a()}))"
    if k == 14: return f"(({R.choice(T)})({a()}))"
    if k == 15: return f"((S)lim((double)({a()})))"
    if k == 16: return f"(({a()}) {R.choice(['&&', '||'])} ({a()}))"
    if k == 17: return f"il({a()}, (int)({a()}))"
    return f"({a()} {R.choice(['+', '-', '*', '&', '|', '^'])} {a()})"
def st(V, W, t, d):
    k = R.randrange(18); n, ty = R.choice(W)
    if k < 5: P(f"{t}{n} = {ex(V)};")
    elif k < 8: P(f"{t}{n} {R.choice(['+=', '-=', '*=', '&=', '|=', '^='])} {ex(V)};")
    elif k == 8: P(f"{t}{n} {R.choice(['<<=', '>>='])} (int)({ex(V, 2)}) & {7 if ty in ('short', 'unsigned char', '_Bool') else 31};")
    elif k == 9 and ty != "_Bool": P(f"{t}{n} {R.choice(['/=', '%='])} ((U)({ex(V, 2)}) >> 2) | 1;")
    elif k == 10 and ty != "_Bool": P(f"{t}{R.choice(V)[0] if 0 else n}{R.choice(['++', '--'])}; h += {R.choice(['++', '--'])}{n}; h ^= {n}{R.choice(['++', '--'])};")
    elif k == 11: P(f"{t}h = h * 3 + mixu({ex(V, 1)}, {ex(V, 1)});")
    elif k == 12: P(f"{t}h += six((int)({ex(V, 2)}), {ex(V, 2)}, (long)({ex(V, 2)}), {ex(V, 2)}, {ex(V, 3)}, {ex(V, 2)}, {ex(V, 3)}, (char)({ex(V, 3)}));")
    elif k == 13: m = R.randrange(1, 5); P(f"{t}h ^= va({m}" + "".join(f", (S)({ex(V, 2)}), (int)({ex(V, 3)})" for _ in range(m)) + ");")
    elif k == 14: P(f"{t}w = mk({ex(V, 1)}, {ex(V, 1)}); h += w.s * 5 + w.u[({ex(V, 2)}) & 1]; w.u[1] -= {n}; w.s ^= h; h += w.u[1]++;")
    elif k in (15, 16) and d < 3:
        P(f"{t}if ({ex(V, 1)}) {{"); [st(V, W, t + "    ", d + 1) for _ in range(R.randrange(1, 3))]
        if R.random() < .5: P(f"{t}}} else {{"); [st(V, W, t + "    ", d + 1) for _ in range(R.randrange(1, 3))]
        P(f"{t}}}")
    elif d < 2:
        i = f"i{d}"; P(f"{t}for ({R.choice(['S', 'U', 'int'])} {i} = {R.randrange(3)}; {i} < {R.randrange(3, 8)}; {i}++) {{"); [st(V + [(i, 'int')], W, t + "    ", d + 1) for _ in range(R.randrange(1, 4))]; P(f"{t}}}")
    else: P(f"{t}h += {ex(V)};")
for f in range(NF):
    P(f"static {R.choice(['S', 'U', 'S', 'U', 'long', 'int', 'double', 'u64'])} k{f}[] = {{ " + ", ".join(cst() for _ in range(3)) + " };")
    pr = [(f"p{i}", R.choice(T)) for i in range(R.choice([2, 4, 7, 9]))]
    P(f"NI static {R.choice(['S', 'U', 'u64', 'S'])} f{f}({', '.join(t + ' ' + n for n, t in pr)}) {{\n    U h = 1; struct W w = {{ 0 }};")
    lo = [(f"v{i}", R.choice(T)) for i in range(R.randrange(2, 7))]; V = list(pr)
    for n, t in lo: P(f"    {t} {n} = {ex(V)};"); V.append((n, t))
    V += [("h", "U"), ("w.s", "S"), ("w.u[0]", "U")]; V += [(f"(S)lim(k{f}[{i}])", "S") for i in range(3)]
    for _ in range(R.choice([4, 10, 20])): st(V, lo + pr, "    ", 0)
    P("    return h" + "".join(f" + {n} * {2 * i + 3}" for i, (n, t) in enumerate(pr + lo)) + ";\n}")
    P(f"NI static void t{f}(void) {{ U h = 0; for (u64 i = 0; i < 20; i++) {{ h = h * 31 + f{f}(" + ", ".join(f"({t})(big(i * 0x9E3779B97F4A7C15ul >> (i & 31) * 2, h + {i}) >> (i * {2 * i + 5} & 127))" for i, (n, t) in enumerate(pr)) + f"); }}\n    printf(\"f{f} %016lx%016lx %016lx\\n\", (u64)(h >> 64), (u64)h, g); }}")
P("int main(void) {"); [P(f"    for (int i = 0; i < 3; i++) printf(\"k{f} %d %016lx %g\\n\", i, (u64)k{f}[i], (double)k{f}[i]); t{f}();") for f in range(NF)]; P("    return 0;\n}")
