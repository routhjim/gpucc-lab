#!/usr/bin/env python3
"""fuzz_ranges.py <seed> [functions]: print a random C program of functions with more scalar locals than registers:
nested scopes that reuse each other's frame slots with other types, loops, switches in loops (dense and sparse),
calls in unlikely arms and in likely ones, early exits, gotos back and forth, a few locals whose address is taken.
Every third function works on pointers to structures instead: more pointers than registers, handed through several levels of
small functions (so that one value is in many registers at once) in front of calls that take all of them, and read again. And there are functions on linked lists (list_gen.py).
Every operation is defined C, so any two compilers must print the same. (src/gpu_ir_ranges.cuh, GPUCC_RANGES.)"""
import random, sys
import list_gen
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
P("""struct N { struct N *next, *prev; u64 v; u32 k; int z; u16 h; u8 b; };
static struct N pool[32]; static u64 (*volatile fp)(const void *);
NI static u64 peek(const void *p) { g += 3; return ((const struct N *)p)->v; }
NI static u64 pc(struct N *p, u64 x) { g ^= x; p->v += x; p->k ^= (u32)g; return p->v ^ p->b; }
static struct N *via(struct N *p) { struct N *q = p; return q; }
struct Bx { int z; const void *d; };
static u64 vi1(const void *w) { u64 (*f)(const void *) = fp; return f(w); }
static u64 vi2(const void *w) { struct Bx b, *c = &b; b.d = w; return vi1(c->d); }
static u64 vi3(struct N *w) { struct N *t = via(w); return t ? vi2(t) + t->k : 1; }
static void sw(struct N **a, struct N **b) { struct N *t = *a; *a = *b; *b = t; }
static u64 upd(struct N *p, u64 x) { p->v += x; p->k = (u32)(p->k * 3 + x); p->h++; return p->v + p->k; }""")
P(list_gen.HEAD)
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
def reads(T, V):   # a loop that reads the same few fields over and over, its copies of them change
    A = [R.choice(V) + "->" + R.choice(["v", "v", "k", "z", "h", "b", "next->v", "prev->k"]) for _ in range(R.randrange(1, 5))]
    i = name(); t = [name() for _ in range(R.randrange(2, 7))]
    P(f"{T}{{ u64 " + ", ".join(f"{x} = {j + 1}" for j, x in enumerate(t)) + f"; for (int {i} = 0; {i} < {R.choice([2, 5, 9])}; {i}++) {{")
    for _ in range(R.choice([4, 10, 20, 40])):
        x, y = R.choice(t), R.choice(t); k = R.randrange(12); a = R.choice(A)
        P(T + "    " + (f"{x} = {a};" if k < 4 else f"{x} = {y};" if k < 6 else f"{x} += {a};" if k == 6 else f"{x} ^= {y} >> 3;" if k == 7 else f"{x} = {x} * 5 + {y};" if k == 8 else
            f"if ({a} & {1 << R.randrange(5)}) {x} = {y} + 1;" if k == 9 else f"{x} = {y} = {a};" if k == 10 else f"if ({x} < {y}) {{ h += {x}; {y} = {a}; }}"))
    P(f"{T}}} h ^= " + " + ".join(t) + "; }")
def pst(T, V, d=0):
    if R.random() < .15: return reads(T, V)
    p, q = R.choice(V), R.choice(V); k = R.randrange(16)
    if k == 0: P(f"{T}h = h * 3 + pc({p}, h);")
    elif k == 1: P(f"{T}h += peek({p}) * {p}->k;")
    elif k < 5: P(f"{T}h ^= vi{R.randrange(1, 4)}({p});" + (f" h += {p}->{R.choice(['v', 'k', 'z', 'h', 'b'])};" if R.random() < .6 else ""))
    elif k == 5: P(f"{T}h = h * 5 + upd({p}, {q}->v) + {p}->k;")
    elif k == 6: P(f"{T}{p} = {q}->{R.choice(['next', 'prev'])};")
    elif k == 7: P(f"{T}{p} = via({q}); h += {p}->v;")
    elif k == 8: P(f"{T}{{ struct N z = *{p}, y; y = z; y.k += {R.randrange(9)}; y.v ^= h; *{p} = y; }}")
    elif k == 9: P(f"{T}{p}->{R.choice(['v', 'k', 'z', 'h', 'b'])} {R.choice(['=', '+=', '^='])} ({p}->k & 63) + {q}->h;")
    elif k == 10: P(f"{T}sw(&e0, &e1); h += e0->v;")
    elif k == 11 and d < 3:
        i = name(); P(f"{T}for (int {i} = 0; {i} < {R.choice([2, 5, 9])}; {i}++) {{ {p} = {p}->next;")
        for _ in range(R.randrange(1, 5)): pst(T + "    ", V, d + 1)
        P(f"{T}}}")
    elif k in (12, 13) and d < 4:
        P(f"{T}if ({p}->{R.choice(['v', 'k'])} & {1 << R.randrange(6)}) {{")
        for _ in range(R.randrange(1, 4)): pst(T + "    ", V, d + 1)
        if R.random() < .5:
            P(f"{T}}} else {{")
            for _ in range(R.randrange(1, 3)): pst(T + "    ", V, d + 1)
        P(f"{T}}}")
    else: P(f"{T}h = (h ^ {p}->v) + {p}->h * {q}->k;")
def pfunc(f):
    S.n = 0; n = R.choice([4, 9, 16, 24]); V = [f"p{i}" for i in range(n)]
    P(f"NI static u64 f{f}(u64 a, u32 b, u64 h) {{\n    struct N *e0 = &pool[b & 31], *e1 = &pool[a & 31];")
    for i, v in enumerate(V): P(f"    struct N *{v} = " + R.choice([f"&pool[(a + {i * 5}) & 31]", f"&pool[(b >> {i}) & 31]", f"e{i & 1}->next", f"via({V[i - 1]})->prev" if i else "e1"]) + ";")
    for _ in range(R.choice([8, 25, 60])): pst("    ", V)
    P("    return h" + "".join(f" ^ {v}->v * {2 * i + 1}" for i, v in enumerate(V)) + " ^ e0->k ^ e1->h;\n}")
for f in range(NF):
    if f % 3 == 2: pfunc(f); continue
    S.n = 0; S.left = R.choice([12, 30, 60, 120]); S.depth = 0; S.loop = False; S.top = True; S.back = 0
    S.sc = [("a", "u64"), ("b", "u32"), ("c", "u64")]
    P(f"NI static u64 f{f}(u64 a, u32 b, u64 c) {{\n    int again = 2;"); decl("    ", R.choice([2, 6, 10, 16])); P("L0:;")
    while S.left > 0: st(1)
    P("    return " + " ^ ".join(f"((u64){n} * {2 * i + 1}ul)" if t != "double" else f"(u64)(long){n}" for i, (n, t) in enumerate(S.sc)) + ";\n}")
NL = max(1, NF // 4)
for f in range(NL): P(list_gen.func(R, f"ls{f}"))
P("int main(void) {\n    for (int i = 0; i < 64; i++) mem[i] = i * 0x9E3779B97F4A7C15ul;\n    fp = peek; for (int i = 0; i < 32; i++) pool[i] = (struct N){ &pool[(i * 7 + 1) & 31], &pool[(i * 11 + 5) & 31], i * 0x9E3779B97F4A7C15ul, i * 77u, i - 9, (u16)(i * 31), (u8)i };\n    u64 h = 0;")
for f in range(NF): P(f"    h = 0; for (int i = 0; i < 12; i++) h = h * 31 + f{f}(i * 77 + g, (u32)(h >> 9), h); printf(\"f{f} %016lx %016lx\\n\", h, g);")
for f in range(NL): P(list_gen.call(f"ls{f}"))
P("    return 0;\n}")
