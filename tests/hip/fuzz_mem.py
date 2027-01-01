#!/usr/bin/env python3
"""fuzz_mem.py <seed> [functions]: print a random C program full of what the late optimizer stages rewrite:
loads and stores through pointers that may alias, struct members of several widths, constants stored and
compared through stepped pointers, `&&` chains with short arms, shifts, copies, frame slots, small loops,
calls between the accesses, volatile objects; and functions on linked lists (list_gen.py). Every operation is defined C (unsigned arithmetic, masked
indices and shift counts), so any two compilers must print the same. tests/hip/regress.sh compares a few
fixed seeds with gcc; run it with more seeds after changing a pass."""
import random, sys
import list_gen
R = random.Random(int(sys.argv[1])); NF = int(sys.argv[2]) if len(sys.argv) > 2 else 24
P = print
TY = {"u8": "unsigned char", "s8": "signed char", "u16": "unsigned short", "s16": "short", "u32": "unsigned", "s32": "int", "u64": "unsigned long", "s64": "long"}
P("#include <stdio.h>\n#include <string.h>")
for k, v in TY.items(): P(f"typedef {v} {k};")
P("struct S { u8 a; s16 b; u32 c; s32 d; u64 e; s8 f; u16 g; s64 h; struct S *n; u8 arr[8]; union { u32 w; u16 hw[2]; } un; volatile u32 v; double x; float y; };")
P("static struct S gs[4]; static u32 g32[16]; static u64 g64[16]; static u8 g8[32]; static u16 g16[16]; static u32 gc; static volatile u32 gv; static double gd[8];")
P("__attribute__((noinline)) static u32 ext(u32 x) { gc += x; gs[x & 3].c ^= x; return x * 2654435761u; }")
P("__attribute__((noinline)) static u32 pure_ext(u32 x) { return (x ^ 0x55u) + 7u; }")
P("static u32 clampu(u32 x, u32 lo, u32 hi) { return x < lo ? lo : x > hi ? hi : x; }")
FLD = [("a", "u8"), ("b", "s16"), ("c", "u32"), ("d", "s32"), ("e", "u64"), ("f", "s8"), ("g", "u16"), ("h", "s64"), ("un.w", "u32"), ("un.hw[1]", "u16"), ("v", "u32"), ("arr[3]", "u8")]
def const(t=None): return R.choice(["0u", "1u", "2u", "7u", "0xffu", "0x80u", "127u", "255u", "0x8000u", "65535u", "0x7fffffffu", "0x80000000u", "100000u", str(R.randrange(1 << 16)) + "u"])
class F:
    def __init__(s): s.vars = ["x", "y", "z"]; s.n = 0; s.inl = 0; s.loops = 0
    def lv(s):
        k = R.randrange(12)
        if k < 3: return f"{R.choice(['p', 'q'])}->{R.choice(FLD)[0]}"
        if k < 5: return f"{R.choice(['a', 'b'])}[{R.choice(['0', '1', '2', '3', 'x & 7', 'y & 7', 'i & 7'])}]"
        if k == 5: return f"l[{R.choice(['0', '1', 'x & 3', 'i & 3'])}]"
        if k == 6: return f"c8[{R.choice(['0', '1', '5', 'y & 15'])}]"
        if k == 7: return f"h16[{R.choice(['0', '1', 'z & 7'])}]"
        if k == 8: return R.choice(["gc", "gv", "g64[x & 15]", "gs[1].c", "gs[i & 3].e", "p->n->c", "p->n->d"])
        if k == 9: return R.choice(["loc.c", "loc.b", "loc.e", "la[1]", "la[x & 3]"])
        return R.choice(s.vars)
    def ex(s, d=0):
        k = R.randrange(14)
        if d > 2 or k < 2: return R.choice(s.vars) if R.random() < .6 else const()
        if k < 6: return f"(u32){s.lv()}" if R.random() < .5 else s.lv()
        if k == 6: return f"((u32)({s.ex(d+1)}) << ({s.ex(d+1)} & {R.choice([7, 15, 31])}))"
        if k == 7: return f"((u32)({s.ex(d+1)}) >> ({s.ex(d+1)} & {R.choice([3, 15, 31])}))"
        if k == 8: return f"({s.cond(d+1)} ? (u32)({s.ex(d+1)}) : (u32)({s.ex(d+1)}))"
        if k == 9: return R.choice([f"pure_ext((u32)({s.ex(d+1)}))", f"clampu((u32)({s.ex(d+1)}), 3u, {const()})", f"(u32)(u8)({s.ex(d+1)})", f"(u32)(s32)(s16)({s.ex(d+1)})", f"(u32)(s8)({s.ex(d+1)})"])
        return f"((u32)({s.ex(d+1)}) {R.choice(['+', '-', '*', '&', '|', '^', '+', '^'])} (u32)({s.ex(d+1)}))"
    def cond(s, d=0):
        c = lambda: R.choice([lambda: f"({s.ex(2)} {R.choice(['<', '>', '==', '!=', '<=', '>='])} {const()})", lambda: f"((u32)({s.ex(2)}) < (u32)({s.ex(2)}))",
                              lambda: f"({s.ex(2)} & {const()})", lambda: f"((s32)({s.ex(2)}) {R.choice(['<', '>=', '>'])} {R.randrange(-300, 300)})", lambda: f"({s.lv()} != 0)"])()
        k = R.randrange(5)
        return c() if k < 3 else f"({c()} && {c()})" if k == 3 else f"({c()} || {c()})"
    def st(s, ind):
        k = R.randrange(24); T = "    " * ind
        if k < 5: P(f"{T}{s.lv()} = {R.choice(['', '(u8)', '(u16)'])}({s.ex()});")
        elif k < 7: P(f"{T}{s.lv()} = {R.choice(['0', '1', '-1', '200', '70000'])};")
        elif k < 9: P(f"{T}{R.choice(s.vars)} {R.choice(['+=', '^=', '-=', '|=', '&='])} {s.ex()};")
        elif k == 9: P(f"{T}{s.lv()} {R.choice(['+=', '^=', '-=', '|='])} {s.ex(1)};")
        elif k == 10:
            v = f"t{s.n}"; s.n += 1; P(f"{T}u32 {v} = {s.ex()};")
            if ind == 1: s.vars.append(v)
        elif k < 14:
            P(f"{T}if ({s.cond()}) {{"); sv = list(s.vars)
            for _ in range(R.randrange(1, 3)): s.st(ind + 1)
            s.vars = sv
            if R.random() < .4:
                P(f"{T}}} else {{"); s.st(ind + 1); s.vars = sv
            P(f"{T}}}")
        elif k == 14: P(f"{T}if ({s.cond()}) {R.choice(s.vars)} = {R.choice(s.vars)} {R.choice(['+', '^', '-'])} {const()};")
        elif k == 15: P(f"{T}{{ u8 *w = c8 + (x & 3); *w++ = {R.randrange(256)}; *w++ = (u8)y; *w++ = {R.randrange(256)}; if (*w++ == {R.randrange(4)}) z += w[-2]; *w++ = 0; }}")
        elif k == 16: P(f"{T}{{ u32 *w = {R.choice(['a', 'b'])}; w++; x += *w; *w++ = {const()}; y ^= *w; w[-1] += 3; *w++ = 0; z += w[-2] == x; }}")
        elif k == 17: P(f"{T}{R.choice(s.vars)} += ext({s.ex(1)});")
        elif k == 18: P(f"{T}fd = fd * 0.5 + p->x; fd += dd[i & 3] * dd[1]; dd[(i + 1) & 3] = fd - p->x; if (fd > 1e6) fd = 1.0; p->y += (float)(x & 255);")
        elif k == 19:   # a pointer walked to a condition that reads memory: the loop test is a load
            V, W = R.choice(s.vars), R.choice(s.vars)
            P(f"{T}{{ const {R.choice(['u8', 's8'])} *w = (const void *)c8; while (w < (const void *)(c8 + {R.randrange(4, 16)}) && *w{R.choice(['', ' > 3', ' != 200', ' & 0xfd'])}) {{ {V} = {V} * {R.choice(['33u', '31u', '5u'])} + (u8)*w++;{R.choice(['', f' if (*w == 7) {W}++;', f' {W} ^= {V} >> 3;'])} }} }}")
        elif k == 20:
            V = R.choice(s.vars)
            P(f"{T}{{ u8 *w = c8; w[{R.randrange(6, 15)}] = 0; while (*w) {{ {V} = {V} * 33u + *w++; }} {R.choice(s.vars)} += (u32)(w - c8); }}")
        elif k == 21: P(f"{T}{{ int n = {R.randrange(1, 7)}; do {{ {R.choice(s.vars)} += a[n & 7] ^ b[n - 1]; {R.choice(['', 'b[n] = 5;', 'a[n & 3]++;'])} }} while (--n > 0); }}")
        elif k == 22 and ind < 3:
            P(f"{T}switch ({s.ex(1)} & 7) {{"); sv = list(s.vars)
            for c in R.sample(range(8), R.randrange(2, 7)):
                P(f"{T}case {c}:"); s.st(ind + 1); s.vars = list(sv)
                if R.random() < .7: P(f"{T}    break;")
            P(f"{T}default: {R.choice(s.vars)}++; }}")
        elif s.loops < 2 and s.inl < 2:
            s.loops += 1; w = "j" if s.inl else "i"; s.inl += 1; P(f"{T}for ({w} = 0; {w} < {R.randrange(2, 9)}; {w}++) {{"); sv = list(s.vars)
            for _ in range(R.randrange(1, 5)): s.st(ind + 1)
            s.vars = sv; s.inl -= 1; P(f"{T}}}")
        else: P(f"{T}memcpy(&loc, q, sizeof loc);")
for f in range(NF):
    g = F()
    P(f"__attribute__((noinline)) static u32 f{f}(struct S *p, struct S *q, u32 *a, u32 *b, u64 *l, u8 *c8, u16 *h16, double *dd, u32 x, u32 y) {{\n    u32 z = x ^ y, i = 0, j = 0, la[4] = {{1, 2, 3, 4}}; double fd = 1.5; struct S loc = *p;")
    for _ in range(R.randrange(5, 14)): g.st(1)
    P(f"    return z + x * 3u + y * 5u + la[0] + la[1] + loc.c + (u32)loc.e + (u32)(s32)(fd > -1e6 && fd < 1e6 ? fd : 0.0){''.join(' + ' + v for v in g.vars[3:])};\n}}")
P("static void reset(void) { u32 h = 12345u; unsigned i; memset(gs, 0, sizeof gs);")
P("    for (i = 0; i < 4; i++) { struct S *s = &gs[i]; h = h * 1103515245u + 12345u; s->a = (u8)(h >> 8); s->b = (s16)(h >> 9); s->c = h; s->d = (s32)(h ^ 0x5a5a5a5au); s->e = (u64)h << 20; s->f = (s8)(h >> 5); s->g = (u16)(h >> 3); s->h = -(s64)(h & 0xffff); s->n = &gs[(i + 1) & 3]; s->un.w = h >> 2; s->v = h & 7; s->x = 0.25 * (h & 15); s->y = 0; s->arr[3] = (u8)i; }")
P("    for (i = 0; i < 16; i++) { h = h * 1103515245u + 12345u; g32[i] = h >> 7; g64[i] = (u64)h * h; g16[i] = (u16)(h >> 11); g8[i] = (u8)(h >> 13); g8[i + 16] = (u8)(h >> 21); } for (i = 0; i < 8; i++) gd[i] = i * 0.75; gc = 1; gv = 2; }")
P("static u32 sum(void) { u32 r = gc * 3u + gv; unsigned i; for (i = 0; i < 4; i++) { struct S *s = &gs[i]; r = r * 31u + s->a + (u32)s->b + s->c + (u32)s->d + (u32)(s->e ^ (s->e >> 32)) + (u32)s->f + s->g + (u32)s->h + s->un.w + s->v + s->arr[3] + (u32)(s32)(s->y); }")
P("    for (i = 0; i < 16; i++) r = r * 33u + g32[i] + (u32)(g64[i] >> 16) + (u32)g64[i] + g16[i] + g8[i] + g8[i + 16]; for (i = 0; i < 8; i++) r = r * 7u + (u32)(s32)(gd[i] > -1e6 && gd[i] < 1e6 ? gd[i] * 16 : 1); return r; }")
P(list_gen.HEAD)
NL = max(1, NF // 4)
for f in range(NL): P(list_gen.func(R, f"ls{f}"))
P("int main(void) { u32 k, r;")
for f in range(NF):
    P(f"    for (k = 0; k < 6; k++) {{ reset(); r = f{f}(&gs[k & 1], &gs[k >> 1 & 1], g32 + (k & 1), g32 + (k >> 2) * 2 + (k & 1), g64, k & 1 ? g8 : (u8 *)gs[2].arr, g16, gd, k * 77u + (k << 13), k * k * 1000003u); printf(\"f{f} %u %08x %08x\\n\", k, r, sum()); }}")
for f in range(NL): P(list_gen.call(f"ls{f}"))
P("    return 0; }")
