#!/usr/bin/env python3
"""fuzz_shrink.py <seed> [functions]: print a random C program of functions that have short ways without calls and long ways with them
(src/gpu_ir_shrink.cuh): tests in front, calls in some arms, exits that are shared, switches, loops left in the middle, parameters used on
both ways. Every operation is defined C, so any two compilers must print the same."""
import random, sys
R = random.Random(int(sys.argv[1])); NF = int(sys.argv[2]) if len(sys.argv) > 2 else 24; P = print
P("""#include <stdio.h>
typedef unsigned u32; typedef unsigned long u64; typedef unsigned short u16; typedef unsigned char u8;
typedef struct N { struct N *nx; u32 k; u16 h; u8 b; u64 w; double d; } N;
static N pool[16]; static u64 H = 99; static u32 g;
#define NI __attribute__((noinline))
NI static u64 mix(u64 x) { H = (H ^ x) * 1099511628211ul; return H >> 40; }
NI static void touch(u64 *p, u32 *q) { *p = *p * 5 + 3; *q ^= (u32)*p; }
NI static double dm(double d, u32 k) { mix(k); return d * 0.5 + (k & 15); }""")
V32, V64 = ["a", "b", "x", "p->k", "g", "(u32)p->h", "(u32)p->b"], ["c", "e", "y", "p->w"]
def e32(d=0):
    k = R.randrange(7)
    if d > 1 or k < 3: return R.choice(V32 + [str(R.randrange(1 << R.choice([2, 7, 20]))) + "u", "(u32)" + R.choice(V64)])
    if k == 3: return f"({e32(d+1)} >> {R.randrange(1, 20)})"
    if k == 4: return f"({cond()} ? {e32(d+1)} : {e32(d+1)})"
    return f"({e32(d+1)} {R.choice('+-*^&|')} {e32(d+1)})"
def e64(): return R.choice([R.choice(V64), f"({R.choice(V64)} {R.choice('+-*^')} {e32(1)})", f"({R.choice(V64)} ^ ({R.choice(V64)} >> {R.randrange(1, 40)}))"])
def cond(): return R.choice([f"{R.choice(V32)} {R.choice(['<', '>', '==', '!=', '>='])} {R.choice(V32 + ['7u', '100u', '3u'])}", f"(int)({R.choice(V32)}) < {R.randrange(-3, 50)}", f"{R.choice(V64)} & {1 << R.randrange(6)}", f"{R.choice(V64)} > {R.choice(V64)}", "f > 2.5", "p->nx == 0"])
def plain(T):
    P(T + R.choice([lambda: f"x {R.choice(['=', '+=', '^='])} {e32()};", lambda: f"y {R.choice(['=', '+=', '^='])} {e64()};", lambda: f"p->k {R.choice(['=', '+='])} {e32()};", lambda: f"p->w ^= {e64()};", lambda: f"p->h = (u16){e32()};",
                    lambda: "p = p->nx ? p->nx : p;", lambda: f"g += {e32(1)};", lambda: f"{R.choice('ab')} = {e32()};", lambda: f"c += {e32(1)};", lambda: "p->d = f + 1.0;", lambda: "f = f * 0.5 + (x & 7);"])())
def call(T, n):
    P(T + R.choice([lambda: f"mix({e64()});", lambda: f"x += (u32)mix({e64()});", lambda: f"y ^= mix({e32()});", lambda: f"touch(&{R.choice(['y', 'c', 'e'])}, &{R.choice('abx')});", lambda: f"f = dm(f, {e32()});", lambda: f"p->d += dm(f, {e32()});",
                    lambda: f"x ^= (u32)f{R.randrange(n)}(p, {e32()}, {e32()}, {e64()}, {e64()}, f{ARGS(0)});" if n else f"mix({e32()});"])())
def ARGS(k): return ""
def ret(T): P(T + R.choice([f"return {e64()};", f"return {e32()};", "goto out;", "goto out;", "goto fail;"]))
def body(T, k, d, n, calls):
    for _ in range(k):
        q = R.randrange(20)
        if q < 7 or d > 2: plain(T)
        elif q < 9 and calls: call(T, n)
        elif q < 13:
            P(f"{T}if ({R.choice(['', '', '', '__builtin_expect('])}".replace("__builtin_expect(", "!!(") + f"{cond()}) {{" if False else f"{T}if ({cond()}) {{"); body(T + "  ", R.randrange(1, 3), d + 1, n, R.random() < .5); P(T + "}") if R.random() < .6 else (P(T + "} else {"), body(T + "  ", R.randrange(1, 3), d + 1, n, R.random() < .5), P(T + "}"))
        elif q < 16:
            P(f"{T}if ({cond()}) {{"); body(T + "  ", R.randrange(0, 2), d + 1, n, R.random() < .4); ret(T + "  "); P(T + "}")
        elif q == 16:
            i = "ijk"[d]; P(f"{T}for (u32 {i} = 0; {i} < (x & 7u) + 1u; {i}++) {{"); body(T + "  ", R.randrange(1, 3), d + 1, n, R.random() < .4)
            if R.random() < .5: P(f"{T}  if ({cond()}) "); ret(T + "    ")
            P(T + "}")
        elif q == 17:
            P(f"{T}switch ({R.choice(V32)} & 7u) {{")
            for c in range(R.choice([3, 7, 8])):
                P(f"{T}case {c}:"); body(T + "  ", 1, 3, n, False); calls and R.random() < .3 and call(T + "  ", n); ret(T + "  ") if R.random() < .4 else R.random() < .8 and P(T + "  break;")
            P(T + "}")
        else: plain(T)
for n in range(NF):
    P(f"{R.choice(['NI static ', 'NI '])}u64 f{n}(N *p, u32 a, u32 b, u64 c, u64 e, double f) {{\n  u32 x = {R.choice(['a', '1', 'b', 'p->k'])}; u64 y = {R.choice(['c', '5', 'e'])};")
    if R.random() < .7: P(f"  if ({cond()}) return {R.choice([e32(), e64()])};")
    body("  ", R.randrange(2, 6), 0, n, False); body("  ", R.randrange(1, 5), 0, n, True)
    P(f"  return x + y;\nfail:\n  {R.choice(['x = ~x;', 'mix(x);', 'y = 0;'])}\nout:\n  return {R.choice(['x', 'y', 'x ^ y', 'x + (u64)p->k'])};\n}}")
P("""int main(void) {
  u64 s = 1, t = 2, u = 3, v = 5, w = 7;
  for (int i = 0; i < 16; i++) { pool[i].nx = i % 5 ? &pool[(i * 7) & 15] : 0; pool[i].k = i * 9; pool[i].h = i; pool[i].b = i * 3; pool[i].w = i * 1000003ul; pool[i].d = i; }
  for (u32 i = 0; i < 40; i++) {""")
for n in range(NF): P(f"    s = s * 3 + f{n}(&pool[i & 15], (u32)s & 63, i, t, u & 0xffff, (double)(i & 7)); t ^= s >> 7; u += t; v = v * 5 + u; w ^= v;")
P("""    printf("%lu %lu %lu %lu %lu %lu %u\\n", s, t, u, v, w, H, g);
    for (int k = 0; k < 16; k++) if (!(pool[k].d < 1e6 && pool[k].d > -1e6)) pool[k].d = k;
  }
  return 0;
}""")
