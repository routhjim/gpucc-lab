#!/usr/bin/env python3
"""fuzz_tricks.py <seed> [functions] [--wrong N]: print a random C program full of loops that the compiler rewrites as the
language model's accepted rewrites did (docs/llm-rewrite-branchy2.md), and of look-alikes it must leave alone.
  1  __ctype_b_loc() and its relatives in loops of every form, nested, entered by goto / case, with the tables changed
  2  fields that a loop reads and updates, through pointers that may be equal, overlap in type only, or be null where
     the loop never gets to (--wrong 2: a store through another pointer is not seen; --wrong 3: a null pointer is read early)
Every operation is defined C, so any two compilers must print the same. --wrong N prints the program with trick N done
by hand without its safety condition: built with gcc it must print something else for most seeds, which shows that the
programs would notice a compiler that does it."""
import random, sys
A = [a for a in sys.argv[1:] if not a.startswith("--")]; WRONG = int(sys.argv[sys.argv.index("--wrong") + 1]) if "--wrong" in sys.argv else 0
if WRONG: A = [a for i, a in enumerate(sys.argv[1:]) if a != "--wrong" and sys.argv[i] != "--wrong"]
R = random.Random(int(A[0])); NF = int(A[1]) if len(A) > 1 else 24
O = []; P = O.append
P("""#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <string.h>
typedef unsigned u32; typedef unsigned long u64; typedef unsigned char u8; typedef unsigned short u16;
#define NI __attribute__((noinline))
#ifndef __GNUC__
#define __GNUC__ 4
#endif
extern const u16 **__ctype_b_loc(void); extern const int **__ctype_tolower_loc(void); extern const int **__ctype_toupper_loc(void);
static u32 gc; static u16 mytab[384]; static int mylow[384]; static const u16 *oldtab; static const int *oldlow;
NI static u32 ext(u32 x) { gc = gc * 5 + x; return gc >> 3; }
NI static u32 eset(u32 x) { errno = (int)(x & 15); gc ^= x; return x + 1; }
NI static void swap(u32 k) { *__ctype_b_loc() = (k & 1) ? mytab + 128 : oldtab; if (k & 2) *__ctype_tolower_loc() = (k & 4) ? mylow + 128 : oldlow; }
static const u16 **wr_b(void) { static const u16 *z; static u16 t[384]; z = t + 128; return &z; }   // (what an unset slot might hold)""")

# ---- 1: calls that return the same pointer ----
class C1:
    def __init__(s): s.n = 0; s.tb = []
    def nm(s, p): s.n += 1; return f"{p}{s.n}"
    def tab(s):
        f = R.choice(["b", "b", "b", "l", "u"]) if not s.one else "b"
        c = R.choice(["*s", "*s", "s[1]", "s[i & 7]", "(h & 127)"])
        if s.tb and f == "b": return f"((*{s.tb[-1]})[(u8)({c})] & {R.choice(['0x2000', '0x0400', '0x0800', '0x0300'])})"
        if f == "b": return f"((*__ctype_b_loc())[(u8)({c})] & {R.choice(['0x2000', '0x0400', '0x0800', '0x0300'])})"
        return f"(u32)(*__ctype_to{'lower' if f == 'l' else 'upper'}_loc())[(u8)({c})]"
    def cond(s): return R.choice([s.tab, lambda: f"!{s.tab()}", lambda: f"({s.tab()} && h & {R.choice([1, 4, 64])})", lambda: f"(*s > 'k' || {s.tab()})", lambda: "(h & 2)", lambda: f"helper{R.randrange(2)}(*s)"])()
    def st(s, ind, lp):
        T = "    " * ind; k = R.randrange(17)
        if k < 5: P(f"{T}h = h * {R.choice([3, 31, 33])} + {s.tab()};")
        elif k < 8: P(f"{T}if ({s.cond()}) h {R.choice(['+=', '^=', '-='])} {R.choice(['i', '7u', 'n * 3', s.tab()])}; else n++;")
        elif k == 8: P(f"{T}h += ext(h ^ i);")
        elif k == 9: P(f"{T}if ((h & 7) == 3) swap(h >> 3);")
        elif k == 10: P(f"{T}errno = {R.choice(['0', '(int)(h & 31)'])}; h += eset(n); if (errno {R.choice(['== 3', '> 7', '& 1'])}) n += 5; h ^= (u32)errno;")
        elif k == 11 and lp: P(f"{T}if ({s.cond()} && n > {R.randrange(3, 30)}) {R.choice(['break', 'break', 'continue'])};")
        elif k == 12: P(f"{T}switch (h & 3) {{ case 0: n += !!{s.tab()}; break; case 1: h ^= 9; default: h += {s.tab()}; }}")
        elif k < 16 and s.left > 0: s.loop(ind)
        else: P(f"{T}n += i ^ (h >> 5);")
    def body(s, ind, entry=None):
        m = R.randrange(1, 5); at = R.randrange(m) if entry else -1
        for j in range(m):
            if j == at: P(entry)
            s.st(ind, True)
    def loop(s, ind):
        s.left -= 1; T = "    " * ind; f = R.randrange(8); v = s.nm("j"); cap = R.choice([3, 6, 11])
        H = ""
        if WRONG == 1: H = f"tb{v} = __ctype_b_loc(); "; P(f"{T}const u16 **tb{v} = wr_b();"); s.tb.append("tb" + v)   # (the call stands at the top of the loop only)
        if f == 0: P(f"{T}{{ const char *s0 = s; {H}while (*s && s - s0 < {cap}) {{ s++;"); s.body(ind + 1); P(f"{T}}} s = s0; }}")
        elif f == 1: P(f"{T}{H}for (u32 {v} = 0; {v} < {cap}; {v}++) {{ i = {v};"); s.body(ind + 1); P(f"{T}}}")
        elif f == 2: P(f"{T}{{ u32 {v} = 0; {H}do {{ i += 2;"); s.body(ind + 1); P(f"{T}}} while (++{v} < {cap} && !({s.cond()} && h & 1024)); }}")
        elif f == 3: P(f"{T}{{ const char *s0 = s; {H}while (*s && !{s.tab()}) s++; h += (u32)(s - s0); s = s0; }}")
        elif f == 4: P(f"{T}{{ u32 {v} = {cap}; {H}while ({v}--) {{"); s.body(ind + 1); P(f"{T}}} }}")
        elif f == 5:   # entered by goto
            l = s.nm("L"); P(f"{T}{{ u32 {v} = {cap}; if (h & {R.choice([1, 2, 5])}) goto {l}; {H}while ({v}-- > 1) {{"); s.body(ind + 1, f"{T}{l}:;"); P(f"{T}}} }}")
        elif f == 6:   # ... by a case label
            P(f"{T}{{ u32 {v} = {cap}; switch (h & 1) {{ case 0: {H}while ({v}-- > 1) {{"); s.body(ind + 1, f"{T}case 1:;"); P(f"{T}}} }} }}")
        else:          # ... by a goto back
            l = s.nm("L"); w = s.nm("w"); P(f"{T}{{ u32 {v} = 0, {w} = 0; {H}while ({v} < {cap}) {{ {v}++; if ({w} > 1) break;"); s.body(ind + 1, f"{T}{l}: {v}++;"); P(f"{T}}} if ({w}++ == 0 && n & 1) goto {l}; }}")
        if H: s.tb.pop()
    def fn(s, f):
        s.left = R.choice([2, 4, 6]); s.one = R.random() < .5
        P(f"NI static u32 f{f}(const char *s, u32 h, u32 n) {{\n    u32 i = 0;")
        for _ in range(R.randrange(1, 4)): s.loop(1); s.st(1, False)
        P("    return h * 31 + n + i;\n}")
# ---- 2: fields read and updated in a loop ----
P("""typedef signed char s8; typedef short s16; typedef int s32; typedef long s64;
struct S { u8 a; s8 b; u16 c; s16 d; u32 e, f; s32 g; s64 h; u64 i; u32 arr[8]; double x; float y; volatile u32 v; u32 *lnk; union { u32 w; u16 hw[2]; } un; u32 z; };
static struct S gs[3]; static u32 g32[8]; static u16 g16[8];
NI static u64 sh(const struct S *s) { u64 h = 7; h = h * 31 + s->a; h = h * 31 + (u64)s->b; h = h * 31 + s->c; h = h * 31 + (u64)s->d; h = h * 31 + s->e; h = h * 31 + s->f; h = h * 31 + (u64)s->g; h = h * 31 + (u64)s->h; h = h * 31 + s->i;
    for (int i = 0; i < 8; i++) h = h * 31 + s->arr[i]; h = h * 31 + (u64)(s64)(s->x * 16); h = h * 31 + (u64)(s64)(s->y * 16); h = h * 31 + s->v; h = h * 31 + s->un.w; return h * 31 + s->z; }""")
class C2:
    FT = {"a": "u8", "b": "s8", "c": "u16", "d": "s16", "e": "u32", "f": "u32", "g": "s32", "h": "s64", "i": "u64", "arr[2]": "u32", "un.w": "u32", "un.hw[1]": "u16", "v": "u32", "z": "u32"}
    def __init__(s): s.n = 0; s.hot = None; s.cache = None
    def ld(s):
        P_, F_ = s.hot if R.random() < .6 else (R.choice(["p", "p", "q"]), R.choice(list(s.FT)))
        if s.cache and (P_, F_) == s.hot: return f"(u32){s.cache}"
        return f"(u32){P_}->{F_}"
    def val(s, d=0):
        k = R.randrange(12)
        if k < 5: return s.ld()
        if k < 8: return R.choice(["x", "y", "i", "3u", "0x80u", "77777u"])
        if k == 8: return R.choice(["a[i & 7]", "b[(x ^ i) & 7]", "(u32)h16[y & 7]", "*w"])
        if d > 1: return "x"
        return f"({s.val(d + 1)} {R.choice(['+', '-', '*', '^', '&', '|'])} {s.val(d + 1)})"
    def store(s, T, P_, F_, op, v):
        t = s.FT[F_]; short = R.random() < .6   # (every draw happens in the --wrong programs as well)
        if t in ("s32", "s64") and op in ("+", "-", "*"): e = f"({t})({'(u32)' if t == 's32' else '(u64)'}{P_}->{F_} {op} {v})"; c = f"({t})({'(u32)' if t == 's32' else '(u64)'}{s.cache} {op} {v})"
        else: e = f"({t})({P_}->{F_} {op} {v})"; c = f"({t})({s.cache} {op} {v})"
        if s.cache and (P_, F_) == s.hot: P(f"{T}{P_}->{F_} = {s.cache} = {c};")
        elif e.startswith(f"({t})({P_}") and short: P(f"{T}{P_}->{F_} {op}= {v};")
        else: P(f"{T}{P_}->{F_} = {e};")
    def st(s, ind, nest):
        T = "    " * ind; k = R.randrange(20)
        if k < 7: s.store(T, *s.hot, R.choice("+-^+*"), s.val())
        elif k < 9: s.store(T, R.choice("pq"), R.choice(list(s.FT)), R.choice("+-^"), s.val())
        elif k < 11: P(f"{T}x = x * {R.choice([3, 5, 33])} + {s.val()};")
        elif k == 11: P(f"{T}{R.choice(['a[x & 7]', 'b[i & 7]', 'h16[x & 7]', 'a[i & 3]', '*w', '*w'])} {R.choice(['=', '+=', '^='])} {s.val()};")
        elif k == 12: P(f"{T}p->x = p->x * 0.5 + (double)(x & 63); q->y += (float)(y & 7);")
        elif k == 13: P(f"{T}if (x & {R.choice([1, 2, 12])}) {{"); s.st(ind + 1, nest); P(f"{T}}}" + (f" else y ^= {s.val()};" if R.random() < .5 else ""))
        elif k == 14: P(f"{T}if ({s.val()} {R.choice(['<', '>', '=='])} {R.choice(['9u', '1000u', '0x7fffffffu'])}) {R.choice(['break', 'continue', 'return x + y'])};")
        elif k == 15:
            # r is null whenever k0 is small, which it always is where r is null
            v = f"rc{s.n}" if s.null else None
            P(f"{T}if (k0 > 50) x ^= {v or 'r->' + s.rf} + {v or 'r->' + s.rf};")
        elif k == 16 and R.random() < .4: P(f"{T}x += ext(x & 255);")
        elif k == 17 and nest < 2: s.loop(ind, nest + 1)
        else: P(f"{T}y += {s.val()};")
    def loop(s, ind, nest):
        T = "    " * ind; s.n += 1; v = f"j{s.n}"; n = R.choice(["n", "3", "7", "(y & 7) + 1"]); f = R.randrange(4); hot, s.hot = s.hot, (R.choice("ppq"), R.choice([k for k in s.FT if k != "v"])); sn, c0 = s.n, s.cache
        s.cache = None; s.null = False; s.rf = R.choice(["e", "h", "a", "z"])
        if WRONG == 2: s.cache = f"c{sn}"; P(f"{T}{{ {s.FT[s.hot[1]]} {s.cache} = {s.hot[0]}->{s.hot[1]};")
        if WRONG == 3: s.null = True; P(f"{T}{{ u32 rc{s.n} = (u32)*(volatile __typeof__(r->{s.rf}) *)&r->{s.rf};")
        P([f"{T}for (u32 {v} = 0; {v} < {n}; {v}++) {{ i = {v};", f"{T}{{ u32 {v} = {n}; do {{ i++;", f"{T}{{ u32 {v} = {n}; while ({v}--) {{ i += 3;", f"{T}{{ u32 {v} = 0; while ({v} != 5 && x != {R.randrange(99)}) {{ {v}++; i = {v};"][f])
        keep = s.n, s.null, s.rf
        for _ in range(R.randrange(1, 5)): s.st(ind + 1, nest + (1 if WRONG != 3 else 1)); s.null = keep[1]; s.rf = keep[2]
        P([f"{T}}}", f"{T}}} while (--{v} && i < 40); }}", f"{T}}} }}", f"{T}}} }}"][f])
        if WRONG in (2, 3): P(f"{T}}}")
        s.hot, s.cache = hot, c0
        if s.cache: P(f"{T}{s.cache} = {s.hot[0]}->{s.hot[1]};")     # (this stage leaves loops with a loop inside alone)
    def fn(s, f):
        P(f"NI static u32 f{f}_(struct S *p, struct S *q, struct S *r, u32 *a, u32 *b, u16 *h16, u32 *w, u32 n, u32 x, u32 k0) {{\n    u32 i = 0, y = x ^ n;"); s.hot = ("p", "e")
        for _ in range(R.randrange(1, 4)): s.loop(1, 1); P("    x ^= y >> 3;")
        P("    return x * 3 + y + i;\n}")
        P(f"NI static u32 f{f}(const char *s, u32 h, u32 n) {{\n    for (int i = 0; i < 3; i++) {{ memset(&gs[i], 0, sizeof gs[i]); gs[i].a = (u8)(h >> i); gs[i].c = (u16)(h * 3); gs[i].e = h ^ i; gs[i].f = n; gs[i].h = -(s64)h; gs[i].v = 3; gs[i].un.w = h * 7; }} for (int i = 0; i < 8; i++) {{ g32[i] = h * (u32)(i + 3); g16[i] = (u16)(h >> i); }}")
        P(f"    u32 r = f{f}_(&gs[n & 1], &gs[n >> 1 & 1], 0, n & 4 ? g32 : gs[2].arr, n & 8 ? g32 + 1 - 1 : (n & 4 ? &gs[1].arr[0] : g32), g16, n & 1 ? &gs[0].e : n & 2 ? &gs[1].f : &gs[0].z, (n & 7) + 1, h + (u32)*s, n); u64 t = sh(&gs[0]) * 3 + sh(&gs[1]); for (int i = 0; i < 8; i++) t = t * 31 + g32[i] + g16[i]; return r + (u32)t + (u32)(t >> 32);\n}}")

P("static u32 helper0(int c) { return ((*__ctype_b_loc())[(u8)c] & 0x0c00) || c == '_'; }")
P("static u32 helper1(int c) { u32 r = 0; while (c > 90 && !((*__ctype_b_loc())[(u8)c] & 0x100)) { c -= 7; r++; } return r; }")
KINDS = [C1, C2, C2]
for f in range(NF): KINDS[f % len(KINDS)]().fn(f)
P('static const char *const T[] = { "hello World 42", "  a1_b2  c3; x-9 # q", "Zz\\t\\n09 end of it", "q", "", "12 34 -5 zz ZZ (x)" };')
P("int main(void) {\n    oldtab = *__ctype_b_loc(); oldlow = *__ctype_tolower_loc(); for (int i = 0; i < 384; i++) { mytab[i] = (u16)(i * 2654435761u >> 9); mylow[i] = i * 3; }")
for f in range(NF):
    P(f"    for (u32 k = 0; k < 12; k++) {{ char b[40] = {{0}}; strcpy(b, T[k % 6]); gc = k; errno = 0; u32 r = f{f}(b, k * 77u + (k << 13), k); swap(2); printf(\"f{f} %u %08x %08x %d\\n\", k, r, gc, errno); }}")
P("    return 0;\n}")
print("\n".join(O))
