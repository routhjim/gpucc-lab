#!/usr/bin/env python3
"""Random programs over long double, compared with gcc bit for bit: arithmetic, conversions from and to every type, comparisons (NaN and
infinities among the values), ++, compound assignment, ?:, arrays, structures, calls in both directions between the objects of the two
compilers, `...`, static initialisers.   fuzz_longdouble.py GPUCC [programs [seed [gpucc options...]]]"""
import os, random, subprocess, sys, tempfile
GPUCC = os.path.abspath(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 20; SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 1
OPTS = sys.argv[4:]; GRUN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "grun.sh")
INTS = ["signed char", "unsigned char", "short", "unsigned short", "int", "unsigned", "long", "unsigned long", "_Bool"]
WIDE = ["__int128", "unsigned __int128"]; FP = ["float", "double", "long double"]
LDS = ["0.0L", "-0.0L", "1.0L", "0.1L", "-3.75L", "1e4932L", "-1e4930L", "3e-4940L", "0x1.fffffffffffffffep0L", "0x1p63L", "0x1p64L", "123456789012345678901.0L", "1e-30L", "INF", "-INF", "NAN", "0x1.000002p0L", "0x1.0000000000000801p0L",
       "2.5L", "-0.5L", "9223372036854775807.0L", "7.0L", "1e19L", "1.0L / 3", "0x1p-1074L", "3.4028235677973366e38L", "1.7976931348623158e308L"]
def program(r):
    v = []           # (name, type)
    o = ["#include <stdio.h>", "#include <string.h>", "#include <stdarg.h>", "typedef long double ld;", "#define INF __builtin_infl()", "#define NAN __builtin_nanl(\"\")",
         "struct S { ld a; int i; double d; ld b[2]; }; struct O { ld v; };",
         "extern void out(int n, ld x); extern void outi(int n, long x);"]
    glob = []
    for i in range(6): glob.append(f"ld g{i} = {r.choice(LDS)};"); v.append((f"g{i}", "ld"))
    for i, t in enumerate(FP[:2] * 2): glob.append(f"{t} f{i} = {r.choice(['0.1', '-2.5', '1e10', '3', '1.0 / 3', '0.0', '1e-40', '16777217.0', '-0.7f'])};"); v.append((f"f{i}", t))
    for i, t in enumerate(INTS): glob.append(f"{t} i{i} = {r.choice(['1', '0', '77', '-1', '100', '(1ul << 63)', '-5'])};"); v.append((f"i{i}", t))
    for i, t in enumerate(WIDE): glob.append(f"{t} w{i} = {r.choice(['1', '-1', '(__int128)1 << 100', '-((__int128)12345678901234567 << 40)'])};"); v.append((f"w{i}", t))
    glob.append("struct S s0 = { 1.5L, 2, 0.1, { 0.3L, -4 } }, s1;")
    isint = lambda t: t in INTS or t in WIDE
    def lit(): return r.choice(LDS[:13] + LDS[15:])
    def ce(d):         # a constant expression
        if d == 0 or r.random() < .2: return r.choice([lit(), lit(), "3", "0.1", "0.1f", "-7", "5u", "18446744073709551615ul"])
        return r.choice([f"({ce(d-1)} {r.choice('+-*/')} {ce(d-1)})", f"(- {ce(d-1)})", f"((ld){ce(d-1)})", f"((double){ce(d-1)})", f"({ce(d-1)} {r.choice(['<','>','<=','>=','==','!='])} {ce(d-1)} ? {ce(d-1)} : {ce(d-1)})"])
    def sm(d):         # a number below 100: for conversions to integers that have to be defined
        return f"small({ex(d)})"
    def ex(d, want=None):
        k = r.random()
        if d == 0 or k < .12:
            if r.random() < .2: return lit()
            n, t = r.choice(v) if r.random() < .5 else r.choice([x for x in v if x[1] == "ld"]); return f"(ld){n}" if t in INTS + WIDE and r.random() < .5 else n
        if k < .55: return f"({ex(d-1)} {r.choice('+-*/')} (ld)({ex(d-1)}))"
        if k < .60: return f"(- ({ex(d-1)}))"
        if k < .66: return f"({cond(d-1)} ? {ex(d-1)} : {ex(d-1)})"
        if k < .72: return f"(({r.choice(['double', 'float', 'ld', 'double'])})({ex(d-1)}))"
        if k < .78: return f"(({r.choice(INTS + WIDE)}){sm(d-1)})"
        if k < .84: return r.choice([f"two({ex(d-1)}, {ex(d-1)})", f"mix({r.randrange(9)}, {ex(d-1)}, {ex(d-1)}, {ex(d-1)})", f"viaS(s0, {ex(d-1)}).b[1]", f"viaO((struct O){{ {ex(d-1)} }}, 3).v", f"var(2, (ld)({ex(d-1)}), 7, 0.5, (ld)({ex(d-1)}), 8, 1.5)"])
        if k < .88: return r.choice(["s0.a", "s0.b[1]", "s1.a", "s0.d", "arr[i4 & 3]", "*ptr"])
        if k < .92: return f"__builtin_fabsl({ex(d-1)})"
        if k < .95: return f"__builtin_sqrtl({ex(d-1)})"
        return f"({{ ld t = {ex(d-1)}; t = t * 2; t; }})"
    def cond(d):
        k = r.random()
        if k < .7: return f"((ld)({ex(d)}) {r.choice(['<','>','<=','>=','==','!='])} {ex(d)})"
        if k < .8: return f"(!(ld)({ex(d)}))"
        if k < .9: return f"__builtin_{r.choice(['isnan', 'isinf', 'isfinite'])}((ld)({ex(d)}))" 
        return f"({cond(d-1)} {r.choice(['&&', '||'])} (ld)({ex(d)}))" if d else "i4"
    lib = ["ld small(ld x) { return x != x ? 0 : x > 90 ? 90.75L : x < 0 ? 0.25L : x; }", "ld two(ld a, ld b) { return a * 2 - b; }", "ld mix(int i, ld a, double d, ld b) { return i + a * d - b; }",
           "struct S viaS(struct S s, ld x) { s.b[1] = s.b[0] + x; s.a = s.d; s.i++; return s; }", "struct O viaO(struct O o, int n) { while (n--) o.v = o.v / 3 + n; return o; }",
           "ld var(int n, ...) { va_list ap; va_start(ap, n); ld s = 0; while (n--) { s += va_arg(ap, ld); s += va_arg(ap, int); s *= va_arg(ap, double); } va_end(ap); return s; }"]
    protos = [x[:x.index("{")].rstrip() + ";" for x in lib]
    body = []; n = 0
    for _ in range(14):
        n += 1; k = r.random(); ldv = r.choice([x[0] for x in v if x[1] == "ld"])
        if k < .35: body.append(f"out({n}, {ex(4)});")
        elif k < .45: body.append(f"outi({n}, {cond(3)});")
        elif k < .55: body.append(f"{ldv} {r.choice(['+=', '-=', '*=', '/='])} {ex(3)}; out({n}, {ldv});")
        elif k < .62: body.append(f"out({n}, {r.choice([ldv + '++', '--' + ldv, '++' + ldv, ldv + '--'])}); out({n}, {ldv});")
        elif k < .70: t = r.choice(INTS); body.append(f"{{ {t} q = {sm(3)}; outi({n}, q); q += 1.5L; outi({n}, q); }}")
        elif k < .78: t = r.choice(FP); body.append(f"{{ {t} q = {ex(3)}; q *= 1.1L; out({n}, q); }}")
        elif k < .86: body.append(f"if ({cond(3)}) {{ out({n}, {ex(2)}); s1.a = {ex(2)}; }} else arr[{r.randrange(4)}] = {ex(3)};")
        elif k < .93: body.append(f"{{ ld t = {ex(2)}; for (int i = 0; i < 5; i++) {{ t = t * {ex(1)} + arr[i & 3]; arr[i & 3] = t; }} out({n}, t); }}")
        else: body.append(f"{{ static ld st = {ce(3)}; st += 1; out({n}, st); s1 = viaS(s0, st); out({n}, s1.b[1]); }}")
    for i in range(4): glob.append(f"ld c{i} = {ce(3)};"); body.append(f"out({100+i}, c{i});")
    glob.append("ld arr[4] = { 1, 2.5, 0.1L, -3 }; ld *ptr = &arr[2];")
    main = ["static void dumpb(int n, ld x) { unsigned char b[16] = { 0 }; if (x != x) { printf(\"%d nan\\n\", n); return; } memcpy(b, &x, 10); printf(\"%d \", n); for (int i = 9; i >= 0; i--) printf(\"%02x\", b[i]); printf(\"\\n\"); }",
            "void out(int n, ld x) { dumpb(n, x); }", "void outi(int n, long x) { printf(\"%d %ld\\n\", n, x); }"]
    a = "\n".join(o + protos + glob + ["int main(void) {"] + ["    " + b for b in body] + ["    return 0; }"]) + "\n"
    b = "\n".join(o + lib + main) + "\n"
    return a, b
def run(c, **k): return subprocess.run(c, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **k)
bad = 0
with tempfile.TemporaryDirectory() as d:
    for s in range(SEED, SEED + N):
        r = random.Random(s); a, b = program(r); p = lambda x: os.path.join(d, x)
        open(p("a.c"), "w").write(a); open(p("b.c"), "w").write(b)
        for x in "ab":
            g = run(["gcc", "-w", "-O1", "-ffp-contract=off", "-c", p(x + ".c"), "-o", p(x + "g.o")]); assert g.returncode == 0, g.stdout + a
        c = run([GRUN, "60", GPUCC, *OPTS, "-c", p("a.c"), "-o", p("an.o")]); c2 = run([GRUN, "60", GPUCC, *OPTS, "-c", p("b.c"), "-o", p("bn.o")])
        why = "" if c.returncode == 0 and c2.returncode == 0 else "not compiled: " + (c.stdout + c2.stdout)[:300]
        res = {}
        for x in ("g", "n"):
            for y in ("g", "n"):
                if why: break
                l = run(["gcc", p(f"a{x}.o"), p(f"b{y}.o"), "-o", p("e"), "-lm"]); res[x + y] = l.stdout if l.returncode else run([p("e")], timeout=20).stdout
        if not why:
            for k in res:
                if res[k] != res["gg"]:
                    f, g = res[k].splitlines(), res["gg"].splitlines(); i = next((i for i in range(min(len(f), len(g))) if f[i] != g[i]), min(len(f), len(g)))
                    why = f"main by {'gcc' if k[0] == 'g' else 'gpucc'}, functions by {'gcc' if k[1] == 'g' else 'gpucc'}: {f[i:i+1]} not {g[i:i+1]}"; break
        if why:
            bad += 1; print(f"seed {s}: {why}"); t = os.environ.get("KEEP")
            if t: open(f"{t}/ld{s}a.c", "w").write(a); open(f"{t}/ld{s}b.c", "w").write(b)
print(f"{N} programs, {bad} differ"); sys.exit(bad != 0)
