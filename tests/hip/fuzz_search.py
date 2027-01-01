#!/usr/bin/env python3
"""fuzz_search.py <seed> [functions]: a random C program of loops that look for an element (src/gpu_ir_search.cuh): element types, compares, ways to write the
loop, where the bound and the key come from, what else the loop carries, what it does on its way out; and look-alikes that must stay as they are. The
arrays end where the memory ends. Defined C throughout: two compilers must print the same."""
import random, sys
R = random.Random(int(sys.argv[1])); NF = int(sys.argv[2]) if len(sys.argv) > 2 else 40
P = print; C = R.choice
T = ["char", "signed char", "unsigned char", "short", "unsigned short", "int", "int", "int", "unsigned", "long", "unsigned long", "float", "double", "double"]
P("""#define _GNU_SOURCE
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#define NI __attribute__((noinline))
typedef struct S { int n; long ln; const void *v; int k; struct S *nx; } S;
static int gn, hits; static char *end;
NI static void note(int x) { hits = hits * 31 + x; }""")
fs = []
for f in range(NF):
    t = C(T); op = C(["==", "==", "!=", "!=", "<", "<=", ">", ">="]); it = C(["int", "int", "int", "long", "unsigned long", "unsigned"]); st = C([0, 0, 1, 3])
    bn = C(["n", "n", "n", "s->n", "gn", "(int)s->ln", "(n > 0 ? n - 1 : 0)"]); key = C(["k", "k", "k", "k", f"({t})s->k", f"({t})3", f"({t})(k + 1)", "k2"])
    at = C(["v[i]"] * 6 + ["w[i]", "v[i + 1]", "v[i * 2]", "(((const S *)s->nx)->v == 0 ? k : v[i])"]); sides = [f"{at} {op} {key}", f"{key} {op} {at}"]; cond = C(sides); bn = "(n > 0 ? n - 1 : 0)" if "+ 1" in at else "n / 2" if "* 2" in at else bn
    both = C([""] * 6 + [f" || v[i] == ({t})9", f" && v[i] != ({t})9", " || i == 40"])
    pre = C(["", "", "", "last = i;", "j++;", "m = s->n;", "j += 2; last = j;"]); arm = C(["break;", "break;", "r = i; break;", "return (long)i * 3 + 1;", "note((int)i); break;", "goto out;", "r = v[i] == v[i] ? (long)v[i] : 5; break;", "{ m = 5; r = i; break; }"])
    b = f"({it}){bn}" if "unsigned" in it else bn
    body = C([
        f"for (i = {st}; i < {b}; i++) {{ if ({cond}{both}) {{ {arm} }} {pre} }}",
        f"for (i = {st}; i < {b}; i++) if ({cond}{both}) {{ {arm} }} else {{ {pre} }}",
        f"i = {st}; while (i < {b} && !({cond}{both})) {{ {pre} i++; }}",
        f"i = {st}; while (i < {b}) {{ if (!({cond})) i++; else {{ {arm} }} {pre} }}",
        f"i = {st}; if (i < {b}) do {{ if ({cond}) {{ {arm} }} {pre} i++; }} while (i < {b});",
        f"{{ const {t} *p = v + {st}, *e = v + n; if (n > {st}) for (; p != e; p++) {{ if (*p {op} {key}) break; {pre.replace('last = i;', 'last = 1;')} }} else p = v; i = ({it})(p - v); }}",
        f"{{ const {t} *p = v + {st}, *e = v + n; while (p < e && !(*p {op} {key})) ++p; i = ({it})(p - v); }}",
        f"for (x = 0; x < 3; x++) {{ for (i = x; i < {b}; i++) if ({cond}) break; r += (long)i; }}"])
    P(f"""NI static long f{f}(const {t} *v, int n, {t} k, const S *s) {{ {it} i = 0; long r = -1, last = 7, j = 0, m = 3; int x = 0; const {t} *w = (const {t} *)s->v; {t} k2 = ({t})(k * 1); (void)w; (void)k2;
  {body}
  {"out: " if "goto" in body else ""}return (long)i * 1000 + r * 7 + last + j * 11 + m + x; }}""")
    fs.append(t)
P("""int main(void) { unsigned h = 1; int n, a, z; char *m = mmap(0, 16384, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); mprotect(m + 12288, 4096, PROT_NONE); end = m + 12288;""")
for f, t in enumerate(fs):
    P(f"""  {{ long q = 0; for (z = 0; z < 60; z++) {{ h = h * 1103515245u + 12345u; n = z < 20 ? z : z < 40 ? 20 + (int)(h >> 8) % 60 : (int)((h >> 8) % 900); {t} *v = ({t} *)(end - (z & 1) * 8) - n; S s = {{n, n, v, (int)(h >> 20 & 7), 0, }}; s.nx = &s; gn = n;
    for (a = 0; a < n; a++) v[a] = ({t}){C([2, 3, 4])}; if (n) {{ int p = (int)((h >> 5) % (unsigned)n); v[p] = ({t}){C([1, 5, 3, 9, -1])}; if (z & 2) v[n - 1] = ({t}){C([0, 7, 3])}; {"if (z % 7 == 3) v[p / 2] = (v[0] - v[0]) / (v[0] - v[0]);" if t in ("float", "double") else ""} }}
    q = q * 31 + f{f}(v, n, ({t})({C([2, 3, 3, 4, 5])}), &s); }} printf("{f} %ld %d\\n", q, hits); }}""")
P("  return 0; }")
