#!/usr/bin/env python3
"""fuzz_ranges.py <seed> [functions]: print a random C program of functions with more scalar locals than registers:
nested scopes that reuse each other's frame slots with other types, loops, switches in loops (dense and sparse),
calls in unlikely arms and in likely ones, early exits, gotos back and forth, a few locals whose address is taken.
Every operation is defined C, so any two compilers must print the same. (src/gpu_ir_ranges.cuh, GPUCC_RANGES.)"""
import random, sys
R = random.Random(int(sys.argv[1])); NF = int(sys.argv[2]) if len(sys.argv) > 2 else 30
P = print
P("""#include <stdio.h>
#include <string.h>
typedef unsigned u32; typedef unsigned long u64; typedef unsigned char u8; typedef unsigned short u16;
static u64 g = 1; static u64 *kp; static u64 mem[64];
#define NI __attribute__((noinline))
NI static u64 c1(u64 a) { g = g * 5 + a; if (kp) *kp += 3; return g >> 7; }
NI static u64 c2(u64 a, u32 b, u64 c) { g ^= a + b; mem[b & 63] += c; return g * 3 + c; }
NI static u64 c6(u64 a, u64 b, u32 c, u64 d, u8 e, u64 f) { g += a ^ b; return a + 2 * b + 3 * c + 5 * d + 7 * e + 11 * f; }
static inline u64 il(u64 a, u32 b) { u64 t = a * 9 + b; if (t & 256) t ^= b; return t; }""")
TY = [("u64", 6), ("u32", 5), ("int", 2), ("long", 2), ("u16", 2), ("u8", 2), ("short", 1), ("double", 1)]
TS = [t for t, w in TY for _ in range(w)]
class S: pass
def name():
    S.n += 1; return f"v{S.n}"
def var(ro=False):
    v = R.choice(S.sc if R.random() < .7 else S.sc[-6:])
    return v
def rd():
    n, t = var(); return f"((u64)(long){n})" if t == "double" else f"(u64){n}"
def ex(d=0):
    k = R.randrange(12)
    if d > 2 or k < 5: return rd() if R.random() < .85 else f"{R.randrange(1 << R.choice([3, 8, 31]))}ul"
    if k == 5: return f"mem[({ex(d+1)}) & 63]"
    if k == 6: return f"(({ex(d+1)}) >> {R.randrange(1, 40)})"
    if k == 7: return f"(({ex(d+1)}) < ({ex(d+1)}) ? ({ex(d+1)}) : ({ex(3)}))"
    if k == 8: return f"il({ex(d+1)}, (u32)({ex(d+1)}))"
    return f"(({ex(d+1)}) {R.choice(['+', '-', '*', '^', '&', '|', '+', '^'])} ({ex(d+1)}))"
def call():
    return R.choice([lambda: f"c1({ex(2)})", lambda: f"c2({ex(2)}, (u32){ex(3)}, {ex(2)})", lambda: f"c6({ex(3)}, {ex(3)}, (u32){ex(3)}, {ex(3)}, (u8){ex(3)}, {ex(3)})"])()
def put(T, e):
    n, t = var()
    if t == "double": P(f"{T}{n} = (double)(({e}) & 0xFFFFF);")
    elif t in ("int", "long", "short"): P(f"{T}{n} = ({t})({e});")
    else: P(f"{T}{n} {R.choice(['=', '=', '^=', '+='])} ({t})({e});")
def pcall(T):   # (through a temporary: the call may change the variable through kp)
    n = name(); P(f"{T}{{ u64 {n} = {call()};"); put(T, n); P(f"{T}}}")
def decl(T, k):
    for _ in range(k):
        t = R.choice(TS); e = ex(1); n = name()
        P(f"{T}{t} {n} = " + (f"(double)(({e}) & 0xFFFF);" if t == "double" else f"({t})({e});"))
        S.sc.append((n, t))
def cond(rare):
    if rare: return f"(({ex(2)}) & {R.choice([63, 127, 255])}) == {R.randrange(8)}"
    return R.choice([f"({ex(2)}) & {1 << R.randrange(8)}", f"({ex(2)}) < ({ex(2)})", f"(int)({ex(2)}) > {R.randrange(100)}"])
def block(ind, k, decls=True):
    keep = len(S.sc)
    if decls: decl("    " * ind, R.choice([0, 1, 2, 3, 5]))
    for _ in range(k): st(ind)
    return keep
def st(ind):
    T = "    " * ind; k = R.randrange(40)
    S.left -= 1
    if S.left < 0 or ind > 6: k = R.randrange(12)
    if k < 12: return put(T, ex())
    if k < 15: return pcall(T)
    if k < 21:
        P(f"{T}if ({cond(True)}) {{"); pcall(T + "    "); n = block(ind + 1, R.randrange(3)); 
        if R.random() < .25: P(f"{T}    " + R.choice([f"return {ex(1)};"] + (["break;", "continue;"] if S.loop else [])))
        del S.sc[n:]
        if R.random() < .5: P(f"{T}}} else {{"); n = block(ind + 1, R.randrange(1, 3)); del S.sc[n:]
        P(f"{T}}}"); return
    if k < 25:
        P(f"{T}if ({cond(False)}) {{"); n = block(ind + 1, R.randrange(1, 4)); del S.sc[n:]
        if R.random() < .6: P(f"{T}}} else {{"); n = block(ind + 1, R.randrange(1, 4)); del S.sc[n:]
        P(f"{T}}}"); return
    if k < 28:
        P(f"{T}{{"); n = block(ind + 1, R.randrange(1, 5)); P(f"{T}}}"); del S.sc[n:]; return
    if k < 33 and S.depth < 3:
        i = name(); S.depth += 1; l = S.loop; S.loop = True; form = R.randrange(3); lim = R.choice([3, 7, 12])
        P([f"{T}for (int {i} = 0; {i} < {lim}; {i}++) {{", f"{T}{{ int {i} = {lim}; while ({i}-- > 0) {{", f"{T}{{ int {i} = 0; do {{ {i}++;"][form])
        S.sc.append((i + " + 0", "ro")); S.sc.pop(); n = block(ind + 1, R.randrange(2, 7)); del S.sc[n:]
        P([f"{T}}}", f"{T}}} }}", f"{T}}} while ({i} < {lim}); }}"][form]); S.loop = l; S.depth -= 1; return
    if k < 37:
        m = R.choice([3, 7, 15]); step = R.choice([1, 1, 1, 37]); P(f"{T}switch ((({ex(1)}) & {m}) * {step}) {{"); l = S.loop
        for c in range(R.randrange(3, m + 1)):
            P(f"{T}case {c * step}: {{"); S.loop = False; n = block(ind + 1, R.randrange(1, 4)); del S.sc[n:]; S.loop = l; P(f"{T}}}" + (" break;" if R.random() < .85 else ""))
        if R.random() < .6: P(f"{T}default: {{"); S.loop = False; n = block(ind + 1, 1); del S.sc[n:]; S.loop = l; P(f"{T}}}")
        P(f"{T}}}"); return
    if k == 37:
        v = [n for n, t in S.sc if t == "u64"]
        if v: P(f"{T}kp = &{R.choice(v)};"); pcall(T); P(f"{T}kp = 0;")
        return
    if k == 38 and S.top and ind == 1 and S.back < 3:
        S.back += 1; P(f"{T}if (again-- > 0) goto L0;"); return
    put(T, ex())
for f in range(NF):
    S.n = 0; S.left = R.choice([12, 30, 60, 120]); S.depth = 0; S.loop = False; S.top = True; S.back = 0
    S.sc = [("a", "u64"), ("b", "u32"), ("c", "u64")]
    P(f"NI static u64 f{f}(u64 a, u32 b, u64 c) {{\n    int again = 2;"); decl("    ", R.choice([2, 6, 10, 16])); P("L0:;")
    while S.left > 0: st(1)
    P("    return " + " ^ ".join(f"((u64){n} * {2 * i + 1}ul)" if t != "double" else f"(u64)(long){n}" for i, (n, t) in enumerate(S.sc)) + ";\n}")
P("int main(void) {\n    for (int i = 0; i < 64; i++) mem[i] = i * 0x9E3779B97F4A7C15ul;\n    u64 h = 0;")
for f in range(NF): P(f"    h = 0; for (int i = 0; i < 12; i++) h = h * 31 + f{f}(i * 77 + g, (u32)(h >> 9), h); printf(\"f{f} %016lx %016lx\\n\", h, g);")
P("    return 0;\n}")
