#!/usr/bin/env python3
"""Random loops that count, test, sum and change bytes and words (docs/vectorize.md, "Byte loops"), and loops that end at an element (GPUCC_VECTOR_SCAN).
   fuzz_bytes.py SEED N > prog.c     a program of N functions that prints one hash per function; compare gpucc's output with gcc's.
Every function runs with lengths 0 to 70 and some longer ones, at several alignments, in buffers that end right at an unmapped page."""
import random, sys
seed, n = int(sys.argv[1]), int(sys.argv[2]); R = random.Random(seed)
T = {"unsigned char": 1, "signed char": 1, "char": 1, "unsigned short": 2, "short": 2, "int": 4, "unsigned": 4, "long": 8, "unsigned long": 8, "float": 4, "double": 8}
NARROW = ["unsigned char", "signed char", "char", "unsigned short", "short"]
ACC = ["int", "long", "unsigned", "unsigned long", "unsigned char", "short", "signed char"]
def lit(t):
    if T[t] == 1: return str(R.choice([0, 1, 10, 32, 48, 57, 65, 90, 97, 122, 127, 128, 200, 255, 256, -1, -128, R.randrange(-130, 260)]))
    return str(R.choice([0, 1, -1, 7, 100, 255, 32767, -32768, 65535, 32768, R.randrange(-70000, 70000)]))
def elem(t): return R.choice(["a[i]", "a[i]", "a[i]", "b[i]", "a[i + 1]"])
def side(t, tmp):
    x = R.choice(tmp) if tmp and R.random() < .5 else elem(t)
    k = R.random()
    if t in ("float", "double"): return x
    if k < .55: return x
    if k < .65: return "(%s & %s)" % (x, R.choice(["1", "4", "0x7f", "0xc0", "15", "0xf0", "~32"]))
    if k < .72: return "(%s | 32)" % x
    if k < .78: return "(unsigned char)(%s - 48)" % x
    if k < .84: return "(unsigned)(%s - %d)" % (x, R.choice([48, 65, 97, 1]))
    if k < .88: return "(%s >> %d)" % (x, R.randrange(1, 7))
    if k < .92: return "(%s ^ %s)" % (x, elem(t))
    if k < .95: return "(%s + 1)" % x
    return "~" + x
def cond(t, tmp, d=0):
    k = R.random()
    if d < 2 and k < .3: return "(%s %s %s)" % (cond(t, tmp, d + 1), R.choice(["&&", "||"]), cond(t, tmp, d + 1))
    if k < .35: return "!(%s)" % cond(t, tmp, d + 1)
    if k < .4 and t not in ("float", "double"): return "(%s & %d)" % (elem(t), R.choice([1, 8, 64]))
    a = side(t, tmp); b = R.choice([lit(t), lit(t), lit(t), "v", "w", side(t, tmp)])
    if R.random() < .15: a, b = b, a
    return "%s %s %s" % (a, R.choice(["==", "==", "!=", "<", ">", "<=", ">="]), b)
def num(t, tmp):
    """a comparison, && || or ! whose result is used as a number"""
    c = "(%s)" % cond(t, tmp); ty = R.choice(["int", "long", "unsigned", "unsigned long", "unsigned char", "signed char", "short", "double", "float", "char", "unsigned short"]); x = R.choice(["a[i]", "b[i]", "3", "w"])
    if t in ("float", "double") and x == "w": x = "2"
    o = "^" if t not in ("float", "double") else "+"
    return R.choice(["(%s)%s" % (ty, c), "(%s)%s" % (ty, c), "-%s" % c, "~%s" % c, "%s << %d" % (c, R.randrange(1, 6)), "%s >> 1" % c, "%s * %s" % (c, x), "%s * 5" % c, "%s + %s" % (c, cond(t, tmp) if R.random() < .3 else x), "%s - %s" % (x, c),
                     "%s %s %s" % (c, o, x), "%s & 3" % c, "%s | 4" % c, "(%s ? %s : 7)" % (cond(t, tmp), c), "(%s ? %s : %s)" % (cond(t, tmp), c, x), "!%s" % c, "!%s" % elem(t), "(%s)-%s" % (ty, c), "-(%s)%s" % (ty, c), "(%s)(%s)%s" % (R.choice(["long", "int", "unsigned"]), ty, c),
                     "%s > %s" % (c, cond(t, tmp, 2)) if R.random() < .5 else "%s == 1" % c, "(%s)%s * %s" % (ty, c, x)])
def func(k):
    t = R.choice(NARROW * 2 + list(T)); ta = R.choice(ACC); tb = R.choice(ACC); body, tmp = [], []
    if R.random() < .35 and t not in ("float", "double"):
        tt = R.choice([t, t, "int"]); body.append("%s c = %s;" % (tt, R.choice(["a[i]", "a[i]", "a[i] + 1", "a[i] ^ b[i]"]))); tmp = ["c"]
        if R.random() < .4: body.append("if (%s) c %s;" % (cond(t, tmp), R.choice(["+= 32", "= 7", "^= 32", "= b[i]", "-= 1"])))
    form = R.randrange(17)
    if form >= 13:
        v = num(t, tmp); body.append(R.choice(["r += %s;", "r += %s;", "r -= %s;", "r |= (long)(%s);", "d[i] = %s;", "d[i] = %s;", "if (a[i] != b[i]) r += %s;"]) % v)
    elif form <= 2: body.append("if (%s) r%s;" % (cond(t, tmp), R.choice(["++", "--", " += 3", " -= w", " += 1"])))
    elif form == 3: body.append("r += %s;" % cond(t, tmp))
    elif form == 4: body.append("r |= %s;" % cond(t, tmp))
    elif form == 5: body.append("r &= %s;" % cond(t, tmp))
    elif form == 6: body.append("if (%s) r = %s;" % (cond(t, tmp), R.choice(["1", "0", "-1", "w", "5"])))
    elif form == 7: body.append("r %s %s;" % (R.choice(["+=", "-=", "|=", "^=", "&="]), side(t, tmp) if t not in ("float", "double") else "a[i] > 0"))
    elif form == 8: body.append("if (%s) r += a[i];" % cond(t, tmp) if t not in ("float", "double") else "r += a[i] < b[i];")
    elif form in (9, 10) and t not in ("float", "double"):
        x = R.choice(["a[i]", "b[i]", "c" if tmp else "a[i]"]); body.append("d[i] = %s ? %s : %s;" % (cond(t, tmp), R.choice([x + " + 32", x, "0", "w", x + " ^ 32", x + " << 1"]), R.choice([x, "a[i]", "0", x + " - 1", x + " >> 4"])))
    elif form == 11: body.append("if (%s) r |= 4;" % cond(t, tmp)); body.append("if (%s) r |= 2;" % cond(t, tmp))
    else: body.append("d[i] = %s;" % cond(t, tmp)) if t not in ("float", "double") else body.append("r += a[i] >= b[i];")
    if R.random() < .2: body.append("if (%s) s++;" % cond(t, tmp))
    R.shuffle(body) if not tmp else None
    idx = R.choice(["int", "long", "unsigned", "unsigned long"]); bound = R.choice(["n", "n", "n", str(R.choice([4, 7, 8, 12, 15, 16, 20, 24, 31, 32, 33, 40, 63, 64, 70, 100, 300]))])
    if bound != "n": head = "if (n < %s) return 0; " % bound
    else: head = ""
    init = R.choice(["0", "0", "0", "1"]); cmp = "i < (%s)%s" % (idx, bound) if bound == "n" else "i < " + bound
    if bound == "n": cmp = "i < n"
    down = R.random() < .1 and idx in ("int", "long") and bound == "n"
    hd = "for (%s i = %s; %s; i++)" % (idx, init, cmp) if not down else "for (%s i = n - 1; i >= 0; i--)" % idx
    # both arrays are read in every step, so that reading ahead under a condition is allowed
    return """static long f%d(%s *d, const %s *a, const %s *b, %s n, %s v, %s w) { %s%s r = 1; %s s = 0;
  %s { %s } return (long)r * 31 + (long)s; }""" % (k, t, t, t, idx, t, R.choice(["int", t if T[t] > 1 else "int"]), head, ta, tb, hd, " ".join(body)), t, 1
def scan(k):
    """loops with a second way out"""
    t = R.choice(NARROW * 2 + ["int", "long", "unsigned"]); idx = R.choice(["int", "long", "unsigned", "unsigned long"])
    c = R.choice(["a[i] == b[i]"] * 5 + ["a[i] != v", "a[i] >= 48 && a[i] <= 57", "a[i] != 32 && a[i] != 9 && a[i] != 10", "a[i] && a[i] != v", "(a[i] & 127) != v", cond(t, []).replace("i + 1", "i")])
    nc = "!(%s)" % c if "==" not in c or "&&" in c or "||" in c else c.replace("==", "!=", 1) if c == "a[i] == b[i]" else "!(%s)" % c
    st = R.choice(["0", "0", "s0"]); pre = "%s i = %s; " % (idx, st)
    loop = R.choice(["while (i < n && (%s)) i++;" % c, "while (i < n && %s) ++i;" % (c if "||" not in c else "(" + c + ")"), "for (; i < n; i++) if (%s) break;" % nc, "for (; i < n; i++) if (%s) return i * 3 + 1;" % nc,
                     "for (; i < n && (%s); i++) ;" % c, "while (i != n) { if (%s) break; i++; }" % nc])
    return """static long f%d(%s *d, const %s *a, const %s *b, %s n, %s v, %s w) { %s s0 = w & 3; if (s0 > n) s0 = n; (void)d; (void)b; %s%s return i; }""" % (k, t, t, t, idx, t, "int", idx, pre, loop), t, 2
out = ["""#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
static unsigned long x = %d; static unsigned rnd(void) { x = x * 6364136223846793005ul + 1442695040888963407ul; return x >> 40; }
static unsigned long h; static void mix(long v) { h = (h ^ (unsigned long)v) * 1099511628211ul; h ^= h >> 29; }
static char *page(void) { char *p = mmap(0, 3 * 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); mprotect(p + 2 * 4096, 4096, PROT_NONE); return p + 2 * 4096; }
static char *ea, *eb, *ed;
static void fill(char *e, int mode) { for (int i = 1; i <= 2600; i++) { unsigned r = rnd(); e[-i] = mode == 0 ? r : mode == 1 ? "aAzZ09 \\n\\t:"[r %% 10] : mode == 2 ? r %% 3 - 1 : mode == 3 ? 7 : (r %% 40 ? 120 : r >> 8); } }
""" % (seed * 7919 + 1)]
main = []
for k in range(n):
    f, t, kind = (scan if R.random() < .3 else func)(k); out.append(f)
    fl = t in ("float", "double")
    main.append(("""  h = %d; for (int m = %d; m < 5; m++) { fill(ea, m); %s if (m == 1) fill(eb, m); else memcpy(eb - 2600, ea - 2600, 2600);
    for (int q = 0; q < 94; q++) { int n = q <= 70 ? q : (int)(rnd() %% 250); for (int o = 0; o < 3; o++) { int e = 1 + (o ? rnd() %% 33 : 0), g = 1 + (o ? rnd() %% 33 : 0);
      %s *a = (%s *)ea - n - e, *b = (%s *)eb - n - g, *d = (%s *)ed - n - (o == 1 ? e : 0) - 1; %s
      if (q %% 3 == 1 && n) { int at = rnd() %% n; b[at] ^= 1; } if (%d == 2 && n && o == 0) { int at = rnd() %% n; b[at] = a[at] + 1; }
      if (o == 2 && m == 1) d = a;
      mix(f%d(d, a, b, n, a[n / 2], (int)(rnd() %% 300) - 20)); if (n) { mix(d[0]); mix(d[n - 1]); mix(d[n / 2]); } long z = 0; for (int i = 0; i < n + 1; i++) z = z * 31 + (long)d[i]; mix(z); } } }
  printf("%d %%lx\\n", h);""" % (k, 0, "", t, t, t, t, "" if not fl else "for (int i = 0; i < n + 1; i++) { a[i] = (int)(rnd() % 9) - 4; b[i] = (int)(rnd() % 9) - 4; } (void)0;", kind, k, k)).replace("b[at] ^= 1;", "b[at] = b[at] + 1;"))
out.append("int main(void) { ea = page(); eb = page(); ed = page();\n" + "\n".join(main) + "\n  return 0; }")
print("\n".join(out))
