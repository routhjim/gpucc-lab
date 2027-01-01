#!/usr/bin/env python3
"""fuzz_frame.py <seed> [functions]: print a random C program around local structs and small local arrays whose
address is taken somewhere: elements read and written by constant and by variable index, pointers to them that
are stepped, selected, stored or handed to calls and inlined helpers, narrow and wide accesses through unions, in loops, switches and
gotos. Every operation is defined C, so any two compilers must print the same. (The frame-slot stage with
splitting, GPUCC_OPT2B bit 15; tests/hip/fuzz_mem.py is about memory in general.)"""
import random, sys
R = random.Random(int(sys.argv[1])); NF = int(sys.argv[2]) if len(sys.argv) > 2 else 20
P = print
P("""#include <stdio.h>
#include <string.h>
typedef unsigned u32; typedef unsigned long u64; typedef unsigned char u8; typedef unsigned short u16;
struct S { u32 a, b; u64 c; u16 d; u8 e; u32 *p; }; struct N { u16 a; u8 b, c; u32 d; };
static u32 *keep; static u32 g;
__attribute__((noinline)) static u32 rd(const u32 *p, int n) { u32 r = 7; for (int i = 0; i < n; i++) r = r * 31 + p[i]; return r; }
__attribute__((noinline)) static void wr(u32 *p, u32 v) { p[0] ^= v; p[1] += v; }
__attribute__((noinline)) static u32 poke(u32 v) { if (keep) *keep += v; return g += v; }
__attribute__((noinline)) static void fin(struct S *s) { s->a ^= s->b; s->c += s->d; s->e++; }
static inline void ih(struct S *s, u32 v) { s->a += v; s->c = (s->c << 3) ^ s->a; if (s->a & 16) s->b++; }
static inline u32 ia(u32 *p, u32 *q, u32 v) { *p += v; *q ^= *p >> 2; return *p + *q; }""")
def lv():
    return R.choice([lambda: f"a[{R.randrange(6)}]", lambda: f"a[{R.randrange(6)}]", lambda: f"b[{R.randrange(4)}]", lambda: f"s.{R.choice('abcde')}",
                     lambda: f"t.{R.choice('abc')}", lambda: R.choice("xyz"), lambda: R.choice("xyz")])()
def vlv(): return R.choice(["a[x % 6]", "a[i % 6]", "b[y & 3]", "*p", "p[1]", "u.w[z & 3]", "u.b[x & 7]", "u.d[1]", "u.q", "*q", lv()])
def ex(d=0):
    k = R.randrange(9)
    if d > 2 or k < 3: return R.choice([lv, lv, lv, vlv, lambda: str(R.randrange(1 << R.choice([3, 8, 31]))) + "u"])()
    if k == 3: return f"((u32)({ex(d+1)}) >> {R.randrange(1, 31)})"
    if k == 4: return f"((u32)({ex(d+1)}) < (u32)({ex(d+1)}) ? (u32)({ex(d+1)}) : {ex(3)})"
    return f"((u32)({ex(d+1)}) {R.choice('+-*^&|+^')} (u32)({ex(d+1)}))"
class C: n = 0; loops = 0
def body(ind, k):
    for _ in range(k): st(ind)
def st(ind):
    T = "    " * ind; k = R.randrange(37)
    if k < 11: P(f"{T}{lv()} {R.choice(['=', '+=', '^=', '='])} {ex()};")
    elif k < 13: P(f"{T}{vlv()} {R.choice(['=', '+=', '^='])} {ex(1)};")
    elif k == 13: P(f"{T}p = {R.choice(['a', '&a[2]', '&a[x % 5]', 'b', '&b[1]', '(y & 1) ? a : b'])};")
    elif k == 14: P(f"{T}q = {R.choice(['&x', '&y', '&s.a', '&t.b', '&a[3]', '(x & 4) ? &z : &s.b'])};")
    elif k == 15: P(f"{T}ih(&{R.choice('st')}, {ex(2)});")
    elif k == 16: P(f"{T}r = ia(&{R.choice(['x', 'a[0]', 's.a'])}, &{R.choice(['y', 'a[1]', 't.b'])}, {ex(2)}); {lv()} += r;")
    elif k == 17: P(f"{T}wr({R.choice(['a', '&a[4]', 'b', '&s.a'])}, {ex(2)});")
    elif k == 18: P(f"{T}r = rd({R.choice(['a, 6', 'b, 4', '&a[1], 3'])}); {lv()} ^= r;")
    elif k == 19: P(f"{T}r = poke({ex(2)}); {lv()} ^= r;")
    elif k == 20 and R.random() < .5: P(f"{T}keep = {R.choice(['&x', '&a[1]', '&s.b', '0', '0'])};")
    elif k == 21: P(f"{T}{R.choice(['fin(&s)', 'fin(&t)', 't = s', 's = t', 's.p = &a[1]', 'if (s.p) *s.p += 3', 'memset(b, 0, sizeof b)', 'memcpy(b, a, sizeof b)'])};")
    elif k == 22: P(f"{T}{{ u32 l{C.n} = {ex()}, m{C.n} = {ex(2)}; r = ia(&l{C.n}, &m{C.n}, y); x ^= r; y += m{C.n}; }}"); C.n += 1
    elif k < 26 and ind < 4:
        P(f"{T}if ({ex(1)} {R.choice(['<', '>', '!='])} {ex(2)}) {{"); body(ind + 1, R.randrange(1, 4))
        if R.random() < .4: P(f"{T}}} else {{"); body(ind + 1, R.randrange(1, 3))
        P(f"{T}}}")
    elif k < 31 and C.loops < 3 and ind < 4:
        v = f"i{C.n}"; C.n += 1; C.loops += 1
        P(f"{T}for (int {v} = 0; {v} < {R.randrange(1, 9)}; {v}++) {{ i = {v};"); body(ind + 1, R.randrange(2, 6))
        if R.random() < .3: P(f"{T}    if (({ex(2)} & 31) == 5) {R.choice(['break', 'continue'])};")
        P(f"{T}}}"); C.loops -= 1
    elif k == 31 and ind < 4:
        P(f"{T}switch (x % {R.choice([3, 7])}) {{")
        for c in range(R.randrange(2, 7)): P(f"{T}case {c}:"); body(ind + 1, R.randrange(1, 3)); P(f"{T}    {R.choice(['break;', 'break;', ';'])}")
        P(f"{T}}}")
    elif k == 34 and C.loops < 3 and ind < 4:     # locals of sibling scopes in the same bytes, an address in one of them, left by jumps
        n = C.n; C.n += 1; C.loops += 1
        P(f"{T}for (int j{n} = 0; j{n} < {R.randrange(2, 9)}; j{n}++) {{ i = j{n};")
        arms = [f"{{ u32 l[2] = {{{ex(2)}, y}}; wr(l, {ex(2)}); if (l[0] & {R.choice([4, 64])}) {R.choice(['continue', 'break'])}; y ^= l[1]; }}",
                f"{{ u64 m = {ex(2)}; u32 o = {ex(2)}; m = m * 5 + o; if (m & 8) {R.choice(['continue', 'break'])}; z += (u32)(m >> 3) ^ o; }}",
                f"{{ u8 c = (u8)({ex(2)}); u16 h = (u16)({ex(2)}); c += (u8)h; x += c * 3u + h; }}",
                f"{{ u32 o = {ex(2)}, *w = &o; *w += {ex(2)}; x ^= o; }}"]
        R.shuffle(arms); P(f"{T}    if ({ex(2)} & {R.choice([1, 2, 16])}) {arms[0]} else {arms[1]}"); P(f"{T}    {arms[2]}"); P(f"{T}}}"); C.loops -= 1
    elif k == 35:                                  # a small struct moved as a whole, read and written in bytes
        n = C.n; C.n += 1; f1, f2 = R.choice("bc"), R.choice("abcd")
        P(f"{T}{{ struct N v = {{(u16)x, (u8)({ex(2)}), 7, y}}, w = {{1, 2, 3, 4}}; if ({ex(2)} & 1) w = v; w.{f1} ^= (u8)({ex(2)}); v = w; {lv()} += v.b + w.c * 3u + v.{f2} + v.d; }}")
    elif k == 36 and C.loops < 3 and ind < 3:      # an interpreter: every case its own scope
        n = C.n; C.n += 1; C.loops += 1; c = R.randrange(3, 9)
        P(f"{T}for (u32 j{n} = {ex(2)}, e{n} = 0; e{n} < {R.randrange(3, 20)}; e{n}++) {{ i = e{n}; switch (j{n} % {c}) {{")
        for q in range(c - R.randrange(2)):
            P(f"{T}case {q}: " + R.choice([f"{{ u32 l = {ex(2)}; u64 m = l * 3ul; j{n} = j{n} * 7 + (u32)m; {lv()} ^= l; break; }}", f"{{ u32 l[2] = {{x, {ex(2)}}}; wr(l, j{n}); j{n} += l[1]; if (l[0] & 1) continue; break; }}",
                f"{{ u16 h = (u16)j{n}; u8 c = (u8)(h >> 3); r = poke(h); y += r ^ c; j{n} += h + 1; break; }}", f"j{n} += 3; /* falls */", f"{{ struct S o = s; fin(&o); j{n} ^= o.a; {lv()} += (u32)o.c; }} break;"]))
        P(f"{T}default: j{n} += 11; }} }}"); C.loops -= 1
    elif k == 32 and ind == 1:
        P(f"{T}n{C.n} = 0; L{C.n}:;"); c = C.n; C.n += 1; body(ind, R.randrange(1, 4)); P(f"{T}if (n{c}++ < {R.randrange(1, 5)}) goto L{c};")
    else: P(f"{T}{R.choice('xyz')} += {ex()};")
import io
for f in range(NF):
    C.n = 0; C.loops = 0; out = sys.stdout; sys.stdout = io.StringIO(); body(1, R.randrange(6, 22)); txt = sys.stdout.getvalue(); sys.stdout = out
    P(f"__attribute__((noinline)) static u32 f{f}(u32 x, u32 y) {{\n    u32 z = x ^ y, i = 0, r, a[6] = {{1, 2, 3, x, y, 6}}, b[4] = {{x, 2, y, 4}}, *p = a, *q = &z; struct S s = {{x, y, 3, 4, 5, 0}}, t = {{1, x, y, 2, 3, 0}}; union {{ u64 q; u32 d[2]; u16 w[4]; u8 b[8]; }} u; u.q = x * 0x100000001ul;")
    ns = [f"n{k}" for k in range(C.n) if f"L{k}:" in txt]
    if ns: P("    int " + ", ".join(ns) + ";")
    P(txt, end="")
    P("    keep = 0; return x ^ y * 3 ^ z * 5 ^ rd(a, 6) ^ rd(b, 4) ^ s.a ^ s.b ^ (u32)s.c ^ s.d ^ s.e ^ t.a ^ t.b ^ (u32)t.c ^ t.d ^ t.e ^ (u32)(u.q ^ u.q >> 32);\n}")
P("int main(void) { static const u32 v[6] = {0, 1, 5, 77, 0x80000001u, 0xffffffffu};")
for f in range(NF): P(f"    for (int k = 0; k < 6; k++) {{ u32 r = f{f}(v[k], v[5 - k]); printf(\"f{f} %d %u %u\\n\", k, r, g); }}")
P("    return 0; }")
