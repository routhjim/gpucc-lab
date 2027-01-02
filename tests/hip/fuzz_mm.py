#!/usr/bin/env python3
"""Random programs of SSE intrinsics: nested expressions, locals kept over loops and calls, arrays, structures, unaligned memory; output against gcc.
fuzz_mm.py <gpucc> <work directory> <first seed> <count> [options];  MM_WIDE=1: with the vectors of 32 bytes (AVX2, FMA, BMI)"""
import os, random, struct, subprocess, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
import gen_mmintrin as g
import mm_all
WIDE = os.environ.get("MM_WIDE") == "1"
VT = "sdiSDI" if WIDE else "sdi"
OPS = {}
for h in ("emmintrin", "xmmintrin", "tmmintrin", "smmintrin") + (("immintrin",) if WIDE else ()):
    for r in g.HDR[h][2]:
        f = r.split()
        if f[0].startswith("__mm") or (not WIDE and set(f[2] + f[3]) & set("NQ")): continue
        f[2:4] = [x.replace("N", "n").replace("Q", "q") for x in f[2:4]]
        if f[2] in VT + "nq" and "p" not in f[3] and not any(x in f[0] for x in ("rcp", "rsqrt")): OPS.setdefault(f[2], []).append((f[0], f[3]))
T = {"s": "__m128", "d": "__m128d", "i": "__m128i", "S": "__m256", "D": "__m256d", "I": "__m256i"}
LD = {"S": "_mm256_loadu_ps((float *)(%s))", "D": "_mm256_loadu_pd((double *)(%s))", "I": "_mm256_loadu_si256((__m256i *)(%s))", "s": "_mm_loadu_ps((float *)(%s))", "d": "_mm_loadu_pd((double *)(%s))", "i": "_mm_loadu_si128((__m128i *)(%s))"}
ST = {"S": "_mm256_storeu_ps((float *)(%s), %s)", "D": "_mm256_storeu_pd((double *)(%s), %s)", "I": "_mm256_storeu_si256((__m256i *)(%s), %s)", "s": "_mm_storeu_ps((float *)(%s), %s)", "d": "_mm_storeu_pd((double *)(%s), %s)", "i": "_mm_storeu_si128((__m128i *)(%s), %s)"}
def prog(seed):
    R = random.Random(seed); o = ["#include <%s.h>\n#include <stdio.h>\n#include <string.h>\nstatic unsigned char m[512]; static __m128i gv[4];\nstruct S { int k; __m128i a; __m128 b; __m128d c; %s};" % (("immintrin", "__m256i A; __m256 B; ") if WIDE else ("smmintrin", ""))]
    def ex(t, d, env):
        if t == "n": return R.choice(["%d" % R.randint(-300, 70000), "n", "(n * 3)", "(int)m[n & 63]"]) if d <= 0 or R.random() < .5 else call("n", d, env)
        if t == "q": return R.choice(["%dll" % R.getrandbits(40), "(long long)n"]) if d <= 0 or R.random() < .5 else call("q", d, env)
        if t == "f": return "%d.5f" % R.randint(-99, 99)
        if t == "g": return "%d.25" % R.randint(-99, 99)
        c = R.random()
        if d <= 0 or c < .2:
            v = [n for n, k in env if k == t]
            if v and R.random() < .7: return R.choice(v)
            return R.choice([LD[t] % ("m + n + %d" % R.randint(0, 300)), {"s": "_mm_set1_ps(%d)" % R.randint(-9, 9), "d": "_mm_set1_pd(0.5)", "i": "_mm_set1_epi16(%d)" % R.randint(-999, 999), "S": "_mm256_set1_ps(n)", "D": "_mm256_set_pd(1, 2, n, 4)", "I": "_mm256_set1_epi32(n + %d)" % R.randint(-9, 9)}[t],
                             {"s": "_mm_setr_ps(1, n, 3, -4)", "d": "_mm_set_pd(n, 7)", "i": "_mm_set_epi32(n, 5, n * 7, -1)", "S": "_mm256_setzero_ps()", "D": "_mm256_set1_pd(-2.5)", "I": "_mm256_setr_epi32(1, n, 3, -4, n, 6, 7, 8)"}[t]])
        N3 = {"s": "ps", "d": "pd", "i": "si128", "S": "ps", "D": "pd", "I": "si256"}
        if WIDE and c < .25: return "_mm256_cast%s_%s(%s)" % ({"s": "ps256", "d": "pd256", "i": "si256"}[t], {"s": "ps128", "d": "pd128", "i": "si128"}[t], ex(t.upper(), d - 1, env)) if t in "sdi" else \
            "_mm256_zext%s_%s(%s)" % ({"S": "ps128", "D": "pd128", "I": "si128"}[t], {"S": "ps256", "D": "pd256", "I": "si256"}[t], ex(t.lower(), d - 1, env))
        if c < .3 and t in "SDI": k = R.choice([x for x in "SDI" if x != t]); return "_mm256_cast%s_%s(%s)" % (N3[k], N3[t], ex(k, d - 1, env))
        if c < .3: k = R.choice([x for x in "sdi" if x != t]); return "_mm_cast%s_%s(%s)" % ({"s": "ps", "d": "pd", "i": "si128"}[k], {"s": "ps", "d": "pd", "i": "si128"}[t], ex(k, d - 1, env))
        if c < .36: return "(n & %d ? %s : %s)" % (R.choice([1, 2, 4]), ex(t, d - 1, env), ex(t, d - 1, env))
        if c < .42 and t == "i" and env[0][0] != "p0": return "h%d(%s, %s, n)" % (R.randint(0, 2), ex("i", d - 1, env), ex("i", d - 2, env))
        if c < .42 and t == "I" and env[0][0] != "p0": return "H%d(%s, %s, n)" % (R.randint(0, 2), ex("I", d - 1, env), ex("S", d - 2, env))
        return call(t, d, env)
    def call(t, d, env):
        n, a = R.choice(OPS[t]); lim = 12 if "round" in n else g.limit(n) + 1
        return "%s(%s)" % (n, ", ".join(str(R.randrange(lim)) if x == "c" else R.choice([str(R.randint(0, 20)), "(n & 15)"]) if x == "C" else ex(x, d - 1, env) for x in a))
    def stmts(env, depth, k):
        out = []
        for _ in range(k):
            c = R.random(); n, t = R.choice(env)
            if c < .55 or depth > 1: out.append("%s = %s;" % (n, ex(t, 3, env)))
            elif c < .7: out.append("if (n %% %d) { %s } else { %s }" % (R.randint(2, 4), stmts(env, depth + 1, 2), stmts(env, depth + 1, 1)))
            elif c < .85: v = "l%d" % depth; out.append("for (int %s = 0; %s < %d; %s++) { n += %s; %s }" % (v, v, R.randint(2, 9), v, v, stmts(env, depth + 1, 3)))
            elif c < .93: out.append(ST[t] % ("m + n + %d" % R.randint(0, 300), ex(t, 2, env)) + ";")
            else: out.append("gv[n & 3] = %s;" % ex("i", 2, env))
        return " ".join(out)
    for h in range(3):
        kw = ["static __attribute__((noinline)) ", "static inline ", "__attribute__((noinline)) "][h]
        o.append("%s__m128i h%d(__m128i p0, __m128i p1, int n) { n &= 127; %s return %s; }" % (kw, h, stmts([("p0", "i"), ("p1", "i")], 1, 2), ex("i", 2, [("p0", "i"), ("p1", "i")])))
    if WIDE:
        for h in range(3):
            kw = ["static __attribute__((noinline)) ", "static inline ", "__attribute__((noinline)) "][h]
            o.append("%s__m256i H%d(__m256i p0, __m256 p1, int n) { n &= 127; %s return %s; }" % (kw, h, stmts([("p0", "I"), ("p1", "S")], 1, 2), ex("I", 2, [("p0", "I"), ("p1", "S")])))
    env = [("%s%d" % (t, i), t) for i in range(R.randint(2, 4 if WIDE else 7)) for t in ("idsIDS" if WIDE else "ids")]; ne = len(env)
    env += [("s.a", "i"), ("s.b", "s"), ("s.c", "d"), ("v[1]", "i")] + ([("s.A", "I"), ("s.B", "S")] if WIDE else [])
    o.append("static void f(int n) { struct S s; __m128i v[3]; " + " ".join("%s %s = %s;" % (T[t], x, LD[t] % ("m + %d" % (8 * i))) for i, (x, t) in enumerate(env[:ne])) +
             " s.k = n; s.a = i0; s.b = s0; s.c = d0; v[0] = v[1] = v[2] = i1;%s" % (" s.A = I0; s.B = S1;" if WIDE else ""))
    o.append(stmts(env, 0, 9))
    o.append(" ".join("{ unsigned char b[%d]; %s; printf(\"%s \"); for (int k = 0; k < sizeof b; k++) printf(\"%%02x\", b[k]); printf(\"\\n\"); }" % (32 if t in "SDI" else 16, ST[t] % ("b", x), x) for x, t in env) + " }")
    o.append("int main(void) { unsigned x = %d; for (int i = 0; i < 512; i++) { x = x * 1103515245 + 12345; m[i] = i & 64 ? x >> 16 & 1 : x >> 16; }\n for (int i = 0; i < 6; i++) f(i * 5); { unsigned h = 0; for (int i = 0; i < 512; i++) h = h * 31 + m[i]; for (int i = 0; i < 64; i++) h = h * 31 + ((unsigned char *)gv)[i]; printf(\"%%u\\n\", h); } return 0; }" % (seed * 7 + 1))
    return "\n".join(o)
def nan_first(x, y):
    """Is the first difference only which NaN came out? (The factors of a fused operation may change places in gcc's code, even at -O0.)"""
    for p, q in zip(x.split("\n"), y.split("\n")):
        if p != q:
            u, v = bytes.fromhex(p.split(" ")[1]), bytes.fromhex(q.split(" ")[1])
            return any(all(a == b or (a != a and b != b) for a, b in zip(struct.unpack("<%d%s" % (len(u) // z, f), u), struct.unpack("<%d%s" % (len(v) // z, f), v))) for f, z in (("f", 4), ("d", 8)))
    return False
def main():
    cc, w, s0, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); opts = sys.argv[5:] or ["-O2"]; bad = nans = 0
    os.makedirs(w, exist_ok=True); os.environ.setdefault("GPUCC_XVEC", "3")        # (additions keep the order of their operands)
    for s in range(s0, s0 + n):
        c = os.path.join(w, "f%d.c" % s); open(c, "w").write(prog(s))
        # (-O0: with -O1 gcc may change the order of the operands, and with it which NaN comes out)
        subprocess.run(["gcc", "-O0", "-msse4.2", "-w"] + (["-mavx2", "-mfma", "-mf16c", "-mbmi", "-mbmi2", "-mlzcnt", "-mpopcnt"] if WIDE else []) + [c, "-o", c + ".g"], check=True)
        p = subprocess.run([cc] + opts + [c, "-o", c + ".e"], capture_output=True, text=True)
        if p.returncode: print(s, "does not compile", (p.stdout + p.stderr)[:300]); bad += 1; continue
        a = subprocess.run([c + ".g"], capture_output=True, text=True, timeout=60); b = subprocess.run([c + ".e"], capture_output=True, text=True, timeout=60)
        if a.stdout != b.stdout or a.returncode != b.returncode:
            if b.returncode == a.returncode and WIDE and nan_first(a.stdout, b.stdout): nans += 1
            else: print(s, "DIFFERENT", b.returncode); bad += 1
    print("fuzz_mm: %d programs, %d bad%s" % (n, bad, ", %d that differ first in which NaN a fused operation gives" % nans if nans else "")); sys.exit(bad != 0)
if __name__ == "__main__": main()
