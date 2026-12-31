#!/usr/bin/env python3
"""fuzz_front.py <seed> [functions]: print a random C program for the front end and the code generator: every integer
type mixed in expressions under the usual conversions, structs (nested, bit-fields, arrays inside) copied, passed and
returned by value, unions, two-dimensional arrays, `switch` on constants and variables of any type with ranges, negative
values, fall-through and conditional breaks, nested in one another and in loops, do / while / for, goto, inlined helpers with constant arguments,
conditional and comma operators, ++ / -- and compound assignment. Every operation is defined C (signed + - * only where
the values are small), so any two compilers must print the same."""
import random, sys
R = random.Random(int(sys.argv[1])); NF = int(sys.argv[2]) if len(sys.argv) > 2 else 30
def P(l):   # odd seeds: nothing is kept out of line
    print(l.replace("#define NI __attribute__((noinline))", "#define NI") if int(sys.argv[1]) & 1 else l)
P("""#include <stdio.h>
#include <string.h>
typedef signed char s8; typedef unsigned char u8; typedef short s16; typedef unsigned short u16; typedef int s32; typedef unsigned u32; typedef long s64; typedef unsigned long u64;
#define NI __attribute__((noinline))
enum E { E0, E1, E2 = 7, E3, EM = -2 };
struct I { u8 a; s16 b; u32 c; };
struct S { s8 a; u16 b; s32 c; u64 d; struct I i; u8 v[5]; };
struct B { u32 a : 3; s32 b : 7; u32 c : 13; u8 d; u64 e : 37; s64 f : 20; };
struct Q { u32 x, y; };
union U { u64 q; u32 d[2]; u16 w[4]; u8 b[8]; s32 i[2]; };
static u64 g = 1; static s32 gi = -5; static u8 gb = 200; static u64 mem[16]; static s16 tab[4][3]; static struct S gs; static const s32 K[6] = {3, -1, 7, 0, 100, -128};
NI static u64 c1(u64 a) { g = g * 5 + a; gi ^= (s32)a; return g >> 7; }
NI static s32 c2(s8 a, u16 b, s32 c) { g ^= (u64)(a + b); gb++; return a * 3 + b - (c & 0xFFFF); }
NI static struct S sf(struct S s, u32 k) { s.c ^= (s32)k; s.d += s.b; s.v[k % 5] = (u8)k; s.i.b = (s16)(k >> 3); return s; }
NI static struct Q qf(struct Q q, u64 k) { q.x += (u32)k; q.y ^= q.x; return q; }
NI static u64 sh(const struct S *s) { u64 h = 7; h = h * 31 + (u64)s->a; h = h * 31 + s->b; h = h * 31 + (u64)s->c; h = h * 31 + s->d; h = h * 31 + s->i.a; h = h * 31 + (u64)s->i.b; h = h * 31 + s->i.c; for (int i = 0; i < 5; i++) h = h * 31 + s->v[i]; return h; }
static inline s32 iw(int w, u32 x) { switch (w) { case 1: return (s8)x; case 2: if (x & 1) break; return (s16)x; case 4: x ^= 0x55; case 8: x += 3; break; default: return -1; } return (s32)(x >> 1); }
static inline u64 im(u64 a, s32 b) { if (b < 0) a = ~a; return a + (u64)(s64)b; }""")
T = {"s8": (8, 1), "u8": (8, 0), "s16": (16, 1), "u16": (16, 0), "s32": (32, 1), "u32": (32, 0), "s64": (64, 1), "u64": (64, 0)}
TS = ["s8", "u8", "s16", "u16", "s32", "s32", "u32", "u32", "s64", "u64", "u64"]
class S: pass
def nm(p="v"): S.n += 1; return f"{p}{S.n}"
def prom(t): return t if T[t][0] >= 32 else "s32"
def uac(a, b):
    a, b = prom(a), prom(b)
    if T[a][0] != T[b][0]: return a if T[a][0] > T[b][0] else b
    return a if not T[a][1] else b
SF = [("a", "s8"), ("b", "u16"), ("c", "s32"), ("d", "u64"), ("i.a", "u8"), ("i.b", "s16"), ("i.c", "u32")]
# (fields wider than int are read through a cast: gcc computes in the width of the field, clang in the declared type)
BF = [("a", "u32", 3), ("b", "s32", 7), ("c", "u32", 13), ("d", "u8", 8), ("e", "u64", 37), ("f", "s64", 20)]
def lval():
    k = R.randrange(20)
    if k < 11 or not S.st: return R.choice(S.sc if R.random() < .6 else S.sc[-5:])
    if k < 14: s = R.choice(S.st); f = R.choice(SF); return s + f[0], f[1]
    if k == 14: return f"{R.choice(S.st)}v[{R.randrange(5)}]", "u8"
    if k == 15: return "gi", "s32"
    if k == 16: return "gb", "u8"
    if k == 17: return f"tab[{R.randrange(4)}][{R.randrange(3)}]", "s16"
    if k == 18: return f"mem[{R.randrange(16)}]", "u64"
    return R.choice([(f"un.w[{R.randrange(4)}]", "u16"), (f"un.i[{R.randrange(2)}]", "s32"), (f"un.b[{R.randrange(8)}]", "u8"), ("un.q", "u64")])
def const():
    t = R.choice(["s32", "s32", "u32", "s64", "u64"]); b = R.choice([2, 4, 8, 9, 16, 17, 31])
    v = R.choice([R.randrange(1 << b), (1 << b) - 1, 1 << (b - 1), 0, 1])
    s = {"s32": "", "u32": "u", "s64": "L", "u64": "UL"}[t]
    if T[t][1] and R.random() < .3: return f"(-{v}{s})", t
    if R.random() < .1: return R.choice([("'a'", "s32"), ("'\\377'", "s32"), ("E2", "u32x"), ("sizeof(struct S)", "u64"), ("(s8)200", "s8"), ("(u8)-3", "u8"), ("0x80000000", "u32"), ("017", "s32"), ("4294967295", "s64")])[:2] if False else R.choice([("'a'", "s32"), ("'\\377'", "s32"), ("sizeof(struct S)", "u64"), ("((s8)200)", "s8"), ("((u8)-3)", "u8"), ("0x80000000", "u32"), ("017", "s32"), ("4294967295", "s64"), ("(1 ? -1 : 0u)", "u32")])
    return f"{v}{s}", t
def ex(d=0):
    """(text, type)"""
    k = R.randrange(24)
    if d > 3 or k < 6: return lval() if R.random() < .8 else const()
    if k == 6:
        t = R.choice(TS); e, _ = ex(d + 1); return f"(({t})({e}))", t
    if k == 7: e, t = ex(d + 1); t = prom(t); return f"(~({e}))", t
    if k == 8: e, _ = ex(d + 1); return f"(!({e}))", "s32"
    if k == 9:
        c, _ = ex(d + 1); a, ta = ex(d + 1); b, tb = ex(d + 1); return f"(({c}) ? ({a}) : ({b}))", uac(ta, tb)
    if k == 10:
        a, t = ex(d + 1); t = prom(t); n = R.randrange(T[t][0]); return (f"(({a}) >> {n})", t) if T[t][1] or R.random() < .5 else (f"(({a}) << {n})", t)
    if k == 11: a, _ = ex(d + 1); b, _ = ex(d + 1); return f"(({a}) {R.choice(['&&', '||'])} ({b}))", "s32"
    if k in (12, 13, 14): a, _ = ex(d + 1); b, _ = ex(d + 1); return f"(({a}) {R.choice(['<', '>', '<=', '>=', '==', '!='])} ({b}))", "s32"
    if k == 15:
        a, ta = ex(d + 1); b, tb = ex(d + 1); t = uac(ta, tb)
        if T[t][1]: return f"(({a}) {R.choice('/%')} {R.choice([1, 2, 3, 7, 8, 10, 100])})", prom(ta)
        return f"(({a}) {R.choice('/%')} ((({b}) & 63) + 1))", uac(ta, uac(tb, "s32"))
    if k == 16: a, _ = ex(d + 1); return f"mem[({a}) & 15]", "u64"
    if k == 17: a, _ = ex(d + 1); return R.choice([(f"K[(({a}) & 3) + 2]", "s32"), (f"iw({R.choice([1, 2, 4, 8, 3])}, (u32)({a}))", "s32"), (f"im((u64)({a}), {R.choice([-3, 0, 9])})", "u64")])
    if k == 18: a, _ = ex(d + 1); b, tb = ex(d + 1); return f"(({a}), ({b}))", tb
    if k == 19: a, t = ex(d + 1); t = prom(t); return (f"(-({a}))", t) if not T[t][1] else (f"(-(({a}) & 0xFFFF))", t)
    a, ta = ex(d + 1); b, tb = ex(d + 1); t = uac(ta, tb)
    if not T[t][1]: return f"(({a}) {R.choice('+-*+-&|^')} ({b}))", t
    if T[ta][0] <= 16 and T[tb][0] <= 16: return f"(({a}) {R.choice('+-+-&|^')} ({b}))", t
    return f"(({a}) {R.choice('&|^')} ({b}))", t
def sm(t):   # an expression to store into a variable of type t
    return f"({t})({ex(1)[0]})" if R.random() < .5 else ex(1)[0]
def assign(I):
    n, t = lval(); k = R.randrange(10)
    if n in S.ro: return P(f"{I}g += (u64)({ex()[0]});")
    if k < 5: P(f"{I}{n} = {sm(t)};")
    elif k < 7: P(f"{I}{n} {R.choice(['&=', '|=', '^='])} {ex(1)[0]};")
    elif k == 7 and (not T[t][1] and T[t][0] != 16): P(f"{I}{n} {R.choice(['+=', '-=', '*='])} {'(u32)' if T[t][0] < 32 else ''}({ex(1)[0]});")
    elif k == 8 and T[t][0] < 32 or (k == 8 and not T[t][1]): P(f"{I}{R.choice([n + '++', n + '--', '++' + n, '--' + n])};")
    elif k == 9 and not T[t][1] and T[t][0] >= 32: P(f"{I}{n} {R.choice(['<<=', '>>='])} {R.randrange(1, 20)};")
    else: P(f"{I}{n} = {ex(1)[0]};")
def other(I):
    k = R.randrange(12)
    if k == 0: a, b = R.choice(S.sv), R.choice(S.sv); P(f"{I}{a} = {b};")
    elif k == 1: a, b = R.choice(S.sv), R.choice(S.sv); P(f"{I}{a} = sf({b}, (u32)({ex(1)[0]}));")
    elif k == 2: P(f"{I}{R.choice(S.sv)}.i = {R.choice(S.sv)}.i;")
    elif k == 3: P(f"{I}qq = qf(qq, (u64)({ex(1)[0]}));")
    elif k == 4: f = R.choice(BF); P(f"{I}bb.{f[0]} = {ex(1)[0]};")
    elif k == 5: f = R.choice(BF); n, t = R.choice([v for v in S.sc if v[0] not in S.ro]); rb = lambda q: f"(u64)bb.{q[0]}" if q[2] > 32 else f"bb.{q[0]}"; P(f"{I}{n} = ({t})({rb(f)} {R.choice(['^', '|', '&', '<', '==', '-'] if f[2] < 32 else ['^', '|', '&'])} {rb(R.choice(BF))});")
    elif k == 6: t = nm("t"); P(f"{I}{{ u64 {t} = c1({ex(1)[0]}); mem[{R.randrange(16)}] ^= {t}; }}")
    elif k == 7: t = nm("t"); P(f"{I}{{ s32 {t} = c2({ex(2)[0]}, {ex(2)[0]}, {ex(2)[0]}); gi ^= {t}; }}")
    elif k == 8: P(f"{I}un.{R.choice(['q', 'd[1]', 'w[1]', 'b[5]', 'i[0]'])} = {ex(1)[0]};")
    elif k == 9: P(f"{I}bb2 = bb; bb2.{R.choice(BF)[0]} ^= {R.randrange(1, 9)}; g += bb2.c + (u64)bb2.f;")
    elif k == 10: P(f"{I}{R.choice(S.sv)} = (struct S){{ .c = (s32)({ex(2)[0]}), .i = {{ 3, .c = (u32)({ex(2)[0]}) }}, .v = {{ [2] = (u8)({ex(2)[0]}) }} }};")
    else: P(f"{I}{{ struct S *p = &{R.choice(S.sv)}; p->{R.choice(['b', 'd', 'i.c', 'v[3]'])} += (u8)({ex(2)[0]}); g ^= p->d; }}")
def decls(I, k):
    for _ in range(k):
        t = R.choice(TS); n = nm(); c = R.random() < .15
        if R.random() < .3: P(f"{I}{'const ' if c else ''}{t} {n} = {const()[0]};")
        else: P(f"{I}{'const ' if c else ''}{t} {n} = {ex(1)[0]};")
        S.sc.append((n, t))
        if c: S.ro.add(n)
def block(ind, k):
    keep = len(S.sc); decls("    " * ind, R.choice([0, 0, 1, 2, 3]))
    for _ in range(k): st(ind)
    del S.sc[keep:]
def leave(T_, cond=True):
    o = [f"return {ex(1)[0]};"] + (["break;"] * 3 if S.brk else []) + (["continue;"] * 2 if S.loop else []) + (["goto out;"] if S.out else [])
    P(f"{T_}" + (f"if ({ex(1)[0]}) " if cond else "") + R.choice(o))
def switch(ind):
    I = "    " * ind; m = R.randrange(10); bk, S.brk = S.brk, True
    if m < 3: v = R.randrange(6); e = R.choice([f"{v}", f"{v} * 1", f"(u8){v + 256}", f"{v}ul", f"sizeof(s16) + {v}"]); vals = list(range(9))
    elif m < 6: e, t = ex(1); e = f"({e}) & 7"; vals = list(range(9))
    elif m < 8: e, t = ex(1); e = f"(s32)(({e}) & 7) - 4"; vals = list(range(-6, 5))
    elif m == 8: e, t = ex(1); e = f"(u32)((({e}) & 7) - 4)"; vals = list(range(-6, 5))
    else: e, t = ex(1); e = f"(({e}) & 15) * 1000003"; vals = [i * 1000003 for i in range(18)]
    R.shuffle(vals); n = R.randrange(1, 9); de = R.randrange(n + 3)
    P(f"{I}switch ({e}) {{")
    for c in range(n):
        if not vals: break
        lab = f"case {vals.pop()}:"
        if R.random() < .15 and m != 9:
            r = sorted(vals)[:3]
            if len(r) == 3 and r[2] - r[0] == 2: lab += f" case {r[0]} ... {r[2]}:"; [vals.remove(x) for x in r]
        if c == de: lab += " default:"
        br = R.random() < .6
        P(f"{I}{lab}" + (" {" if br else "")); 
        if br: block(ind + 1, R.randrange(0, 4))
        else: [st(ind + 1) for _ in range(R.randrange(0, 3))]
        if R.random() < .3: leave(I + "    ")
        if br: P(f"{I}}}")
        elif R.random() < .3: P(f"{I}    ;")
        else: P(f"{I}    g++;")
        if R.random() < .55: P(f"{I}    " + R.choice(["break;"] * 6 + (["continue;"] if S.loop else []) + [f"return {ex(2)[0]};"]))
    P(f"{I}}}"); S.brk = bk
def st(ind):
    I = "    " * ind; k = R.randrange(44); S.left -= 1
    if S.left < 0 or ind > 7: k = R.randrange(20)
    if k < 14: return assign(I)
    if k < 20: return other(I)
    if k < 27:
        P(f"{I}if ({R.choice([lambda: ex(1)[0], lambda: ex(1)[0], lambda: R.choice(['0', '1', 'sizeof(s32) == 4', 'E1 > 3'])])()}) {{"); block(ind + 1, R.randrange(1, 4))
        if R.random() < .2: leave(I + "    ", False)
        while R.random() < .3: P(f"{I}}} else if ({ex(1)[0]}) {{"); block(ind + 1, R.randrange(1, 3))
        if R.random() < .5: P(f"{I}}} else {{"); block(ind + 1, R.randrange(1, 3))
        P(f"{I}}}"); return
    if k < 33 and S.depth < 3:
        i = nm("i"); S.depth += 1; sv = S.loop, S.brk; S.loop = S.brk = True; n = R.choice([1, 2, 3, 5, 8]); t = R.choice(["s32", "u8", "s64", "u32", "s16"]); f = R.randrange(5)
        P([f"{I}for ({t} {i} = 0; {i} < {n}; {i}++) {{", f"{I}{{ {t} {i} = {n}; while ({i}--) {{", f"{I}{{ {t} {i} = 0; do {{ {i}++;", f"{I}for (s32 {i} = {n}; {i} >= 0; {i} -= 2) {{", f"{I}{{ u32 {i} = 0; for (;;) {{ if ({i}++ >= {n}) break;"][f])
        S.sc.append((i, "s32" if f in (3,) else "u32" if f == 4 else t)); S.ro.add(i); block(ind + 1, R.randrange(1, 5))
        if R.random() < .3: leave(I + "    ")
        S.sc.pop(); P([f"{I}}}", f"{I}}} }}", f"{I}}} while ({i} < {n}); }}", f"{I}}}", f"{I}}} }}"][f]); S.loop, S.brk = sv; S.depth -= 1; return
    if k < 41: return switch(ind)
    if k == 41: P(f"{I}{{"); block(ind + 1, R.randrange(1, 4)); P(f"{I}}}"); return
    if k == 42: l = nm("L"); P(f"{I}if ({ex(1)[0]}) goto {l};"); assign(I); other(I); P(f"{I}{l}:;"); return
    if k == 43 and ind == 1 and S.back < 2: S.back += 1; P(f"{I}if (again-- > 0) goto top;"); return
    assign(I)
for f in range(NF):
    S.n = 0; S.left = R.choice([15, 30, 60, 100]); S.depth = 0; S.loop = S.brk = False; S.out = True; S.back = 0; S.ro = set()
    a = [R.choice(TS) for _ in range(3)]; S.sc = [("a", a[0]), ("b", a[1]), ("c", a[2])]; S.st = ["s.", "r.", "gs."]; S.sv = ["s", "r", "gs"]
    P(f"NI static u64 f{f}({a[0]} a, {a[1]} b, {a[2]} c, struct S s) {{\n    s32 again = 1; struct S r = {{ 0 }}; struct B bb = {{ 1, -2, 3, 4, 5, -6 }}, bb2; struct Q qq = {{ 1, 2 }}; union U un = {{ .q = 0x0123456789ABCDEFul }};")
    decls("    ", R.choice([2, 5, 9])); P("top:;")
    while S.left > 0: st(1)
    P("out: return " + " + ".join(f"(u64){n} * {2 * i + 1}ul" for i, (n, t) in enumerate(S.sc[:3])) + " + sh(&s) + sh(&r) * 3 + bb.a + (u64)bb.b + bb.c * 5ul + bb.e + (u64)bb.f + qq.x + qq.y * 7ul + un.q;\n}")
P("int main(void) {\n    for (int i = 0; i < 16; i++) mem[i] = i * 0x9E3779B97F4A7C15ul; for (int i = 0; i < 12; i++) tab[i / 3][i % 3] = (s16)(i * 5000 - 20000);\n    u64 h = 0; struct S s = { -1, 65535, -77, 9, { 250, -3, 4000000000u }, { 1, 2, 3, 4, 5 } };")
for f in range(NF): P(f"    h = 0; for (int i = 0; i < 9; i++) {{ h = h * 31 + f{f}((h >> 3) + i, h ^ i, i * 40 - 100, s); s.c ^= (s32)h; s.b++; }} printf(\"f{f} %016lx %016lx\\n\", h, g ^ (u64)gi ^ gb ^ sh(&gs));")
P("    return 0;\n}")
