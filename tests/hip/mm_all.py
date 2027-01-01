#!/usr/bin/env python3
"""Every intrinsic of include/?mmintrin.h against gcc, bit for bit: one C program per header, compiled by both, output compared.
mm_all.py <gpucc> <work directory> [gpucc options]"""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
import gen_mmintrin as g
GCCF = ["-O1", "-msse4.2", "-maes", "-mpclmul", "-w", "-ffp-contract=off"]
IMM = {"extract_epi16": 8, "insert_epi16": 8, "shuffle_pd": 4, "slli_si128": 32, "srli_si128": 32, "extract_epi8": 16, "insert_epi8": 16, "extract_epi32": 4, "insert_epi32": 4,
       "extract_epi64": 2, "insert_epi64": 2, "extract_ps": 4, "blend_ps": 16, "blend_pd": 4, "mpsadbw_epu8": 8, "round_ps": 12, "round_pd": 12, "round_ss": 12, "round_sd": 12, "alignr_epi8": 40}
CT = {"s": "__m128", "d": "__m128d", "i": "__m128i", "S": "__m256", "D": "__m256d", "I": "__m256i", "n": "int", "q": "long long", "f": "float", "g": "double"}
PRE = """#include <%s.h>
#include <stdio.h>
#include <string.h>
#define N 40
typedef union { unsigned char b[32]; unsigned u[8]; unsigned long long q[4]; float f[8]; double d[4]; } V;
static V in[N + 4]; static unsigned char mem[96];
static unsigned long long rs = 88172645463325252ull;
static unsigned long long rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static void put(const char *n, int i, const void *p, int sz) {
    const unsigned char *b = p; int k; printf("%%s %%d ", n, i); for (k = 0; k < sz; k++) printf("%%02x", b[k]); printf("\\n"); }
static const float ef[] = {0.0f, -0.0f, 1.0f, -1.5f, 2.5f, 3e9f, -3e9f, 1e-40f, 1e38f, 0.1f, 127.5f, -128.5f, 65536.0f, 9e18f, 1e19f, 7.0f};
static const double ed[] = {0.0, -0.0, 1.0, -1.5, 2.5, 3e9, -3e9, 1e-310, 1e300, 0.1, 127.5, -128.5, 65536.0, 9e18, 1e19, 7.0};
static void init(void) { int i, k;
    for (i = 0; i < N + 4; i++) for (k = 0; k < 4; k++) in[i].q[k] = rnd();
    for (i = 0; i < 6; i++) for (k = 0; k < 8; k++) in[i].f[k] = ef[rnd() %% 16];
    for (i = 6; i < 12; i++) for (k = 0; k < 4; k++) in[i].d[k] = ed[rnd() %% 16];
    for (i = 12; i < 18; i++) for (k = 0; k < 32; k++) in[i].b[k] = (rnd() & 1 ? 0x7f : 0x80) + (rnd() & 1);
    for (i = 18; i < 22; i++) for (k = 0; k < 4; k++) in[i].q[k] = rnd() %% 70;
    for (i = 22; i < 30; i++) for (k = 0; k < 8; k++) in[i].f[k] = (float)((long)(rnd() %% 200001) - 100000) / 64;
    for (i = 30; i < 36; i++) for (k = 0; k < 4; k++) in[i].d[k] = (double)((long)(rnd() %% 200001) - 100000) / 64;
}
"""
def nan_free(name, args): return False
def body(h, name, res, args):
    o = []
    short = name.split("_", 3)[-1] if name.startswith("_mm_") else name
    short = name[4:] if name.startswith("_mm_") else name[7:]
    lim = IMM.get(short, 256)
    imms = [None]
    if "c" in args: imms = sorted({x % lim for x in (0, 1, 2, 3, 5, 7, 8, 9, 11, 15, 16, 0x1B, 0x4E, 0x91, 0xE4, 0xFF)}) 
    if "C" in args: imms = [0, 1, 7, 8, 15, 16, 31, 32, 63, 64, 200, "(i & 63)"]
    o.append("static void t%s(void) { int i; for (i = 0; i < N; i++) {" % name)
    dec, call, wide = "", [], any(x in "SDI" for x in res + args)
    for k, x in enumerate(args):
        if x in "cC": call.append("@"); continue
        if x == "p":
            if res == "v": dec += " memset(mem, 0xA5, 96);"; call.append("(void *)(mem + 32)" if not ("u_" in name or "epi64" in name or "loadu" in name or "storeu" in name) else "(void *)(mem + 33)")
            else: call.append("(void *)in[i + %d].b" % (k if k < 2 else 2))
            continue
        dec += " %s a%d; memcpy(&a%d, in[i + %d].b, sizeof a%d);" % (CT[x], k, k, k, k); call.append("a%d" % k)
    o.append(dec)
    for im in imms:
        c = "%s(%s)" % (name, ", ".join(call).replace("@", str(im)))
        tag = name + ("" if im is None else ":" + str(im).replace(" ", ""))
        if res == "v": o.append("  %s; put(\"%s\", i, mem, 96);" % (c, tag))
        else: o.append("  { %s r = %s; put(\"%s\", i, &r, sizeof r); }" % (CT[res], c, tag))
    o.append("} }")
    return "\n".join(o)
EXTRA = {"xmmintrin": """static __m128 gs; static __m128 ga[3]; struct S { char c; __m128 v; float f; }; static const __m128 gi = {1.0f, 2.0f, -3.0f, 0.5f};
static void tx(void) { int i; for (i = 0; i < N; i++) { V *v = in + i; __m128 a, b, c, d; float m[4]; struct S s; int r[12];
  a = _mm_loadu_ps(v->f); b = _mm_loadu_ps(v[1].f); put("gi", i, &gi, 16);
#define P1(n, e) { __m128 z = e; put(n, i, &z, 16); }
  P1("zero", _mm_setzero_ps()) P1("set1", _mm_set1_ps(v->f[1])) P1("set1c", _mm_set1_ps(-0.1f)) P1("set", _mm_set_ps(v->f[0], v->f[1], v->f[2], v->f[3]))
  P1("setr", _mm_setr_ps(v->f[0], v->f[1], v->f[2], v->f[3])) P1("setc", _mm_set_ps(1, 2.5f, -3, 0.0f)) P1("set_ss", _mm_set_ss(v->f[2])) P1("load1", _mm_load1_ps(v->f + 1))
  P1("loadr", _mm_loadr_ps(ef + 4 * (i & 3) - 0)) P1("setp", _mm_set_ps(1, v->f[1], 2, 3))
  _mm_storeu_ps(m, _mm_add_ps(_mm_mul_ps(a, b), _mm_sub_ps(b, a))); put("expr", i, m, 16);
  P1("cmpgt_ss", _mm_cmpgt_ss(a, b)) P1("cmpge_ss", _mm_cmpge_ss(a, b)) P1("cmpngt_ss", _mm_cmpngt_ss(a, b)) P1("cmpnge_ss", _mm_cmpnge_ss(a, b))
  r[0] = _mm_comieq_ss(a, b); r[1] = _mm_comilt_ss(a, b); r[2] = _mm_comile_ss(a, b); r[3] = _mm_comigt_ss(a, b); r[4] = _mm_comige_ss(a, b); r[5] = _mm_comineq_ss(a, b);
  r[6] = _mm_ucomieq_ss(a, a); r[7] = _mm_ucomilt_ss(a, b); r[8] = _mm_ucomile_ss(a, a); r[9] = _mm_ucomigt_ss(a, b); r[10] = _mm_ucomige_ss(a, a); r[11] = _mm_ucomineq_ss(a, a); put("comi", i, r, 48);
  s.v = a; s.f = 1; gs = s.v; ga[i % 3] = gs; ga[(i + 1) % 3] = _mm_add_ps(ga[i % 3], b); put("mem", i, ga + (i + 1) % 3, 16);
  c = d = a; put("chain", i, &c, 16); c = i & 1 ? a : b; put("cond", i, &c, 16); put("idx", i, &((float *)&d)[2], 4);
  a = _mm_loadu_ps(v[0].f); b = _mm_loadu_ps(v[1].f); c = _mm_loadu_ps(v[2].f); d = _mm_loadu_ps(v[3].f); _MM_TRANSPOSE4_PS(a, b, c, d); put("tr", i, &a, 16); put("tr", i, &b, 16); put("tr", i, &c, 16); put("tr", i, &d, 16);
  { float q[8] __attribute__((aligned(16))); _mm_store1_ps(q, a); _mm_storer_ps(q + 4, a); put("st1", i, q, 32); _mm_prefetch((char *)q, _MM_HINT_T0); _mm_prefetch(q, _MM_HINT_NTA); _mm_sfence(); }
 } _MM_SET_ROUNDING_MODE(_MM_ROUND_DOWN); i = _mm_cvtss_si32(_mm_set_ss(ef[3])); put("rm", _MM_GET_ROUNDING_MODE(), &i, 4); _MM_SET_ROUNDING_MODE(_MM_ROUND_NEAREST); { void *p = _mm_malloc(100, 64); put("mal", ((unsigned long)p & 63) == 0, "x", 1); _mm_free(p); } }
""", "emmintrin": """static const __m128i gi = {1, -2}; static const __m128i gt[2] = {{3, 4}, {5, 6}}; static const __m128d gd = {1.5, 2}; static __v8hi gh = {1, 2, 3, 4, 5, 6, 7, 8};
static void tx(void) { int i; for (i = 0; i < N; i++) { V *v = in + i; unsigned char *b = v->b; short *w = (short *)v; int *u = (int *)v, r[12]; long long *q = (long long *)v; double *f = v->d; __m128i x = _mm_loadu_si128((__m128i *)v), y; __m128d a, c;
  put("gi", i, &gi, 16); put("gt", i, gt, 32); put("gd", i, &gd, 16); put("gh", i, &gh, 16);
#define P1(n, e) { __m128i z = e; put(n, i, &z, 16); }
#define P2(n, e) { __m128d z = e; put(n, i, &z, 16); }
  P1("zero", _mm_setzero_si128()) P1("s8", _mm_set_epi8(b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]))
  P1("r8", _mm_setr_epi8(b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15])) P1("c8", _mm_setr_epi8(0, 1, 2, -3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 255))
  P1("s16", _mm_set_epi16(w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7])) P1("r16", _mm_setr_epi16(w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7])) P1("s32", _mm_set_epi32(u[0], u[1], u[2], u[3])) P1("r32", _mm_setr_epi32(u[0], u[1], u[2], u[3]))
  P1("c32", _mm_set_epi32(1, -2, 0x7fffffff, 0x80000000)) P1("s64", _mm_set_epi64x(q[0], q[1])) P1("c64", _mm_set_epi64x(-1, 0x123456789abcdefll)) P1("1_8", _mm_set1_epi8(b[3])) P1("1_16", _mm_set1_epi16(w[3])) P1("1_32", _mm_set1_epi32(u[3])) P1("1_64", _mm_set1_epi64x(q[1]))
  P1("1c8", _mm_set1_epi8(0x0f)) P1("1c16", _mm_set1_epi16(-5)) P1("1c64", _mm_set1_epi64x(7)) P1("si16", _mm_loadu_si16(b + 1)) { unsigned char t[4] = {1, 2, 3, 4}; _mm_storeu_si16(t + 1, x); put("st16", i, t, 4); }
  P2("dz", _mm_setzero_pd()) P2("d1", _mm_set1_pd(f[1])) P2("ds", _mm_set_pd(f[0], f[1])) P2("dr", _mm_setr_pd(f[0], f[1])) P2("dc", _mm_set_pd(1, 0.1)) P2("dl1", _mm_load1_pd(f)) P2("dlr", _mm_loadr_pd(ed + 2 * (i & 7)))
  a = _mm_loadu_pd(f); c = _mm_loadu_pd(f + 1); P2("cmpgt_sd", _mm_cmpgt_sd(a, c)) P2("cmpge_sd", _mm_cmpge_sd(a, c)) P2("cmpngt_sd", _mm_cmpngt_sd(a, c)) P2("cmpnge_sd", _mm_cmpnge_sd(a, c))
  r[0] = _mm_comieq_sd(a, c); r[1] = _mm_comilt_sd(a, c); r[2] = _mm_comile_sd(a, c); r[3] = _mm_comigt_sd(a, c); r[4] = _mm_comige_sd(a, c); r[5] = _mm_comineq_sd(a, c);
  r[6] = _mm_ucomieq_sd(a, a); r[7] = _mm_ucomilt_sd(a, c); r[8] = _mm_ucomile_sd(a, a); r[9] = _mm_ucomigt_sd(a, c); r[10] = _mm_ucomige_sd(a, a); r[11] = _mm_ucomineq_sd(a, a); put("comi", i, r, 48);
  P1("cast", _mm_castps_si128(_mm_castpd_ps(_mm_castsi128_pd(x)))) y = _mm_xor_si128(x, _mm_srli_epi64(_mm_add_epi64(x, _mm_slli_si128(x, 8)), 7)); put("expr", i, &y, 16);
  { char o[40] = {0}; _mm_maskmoveu_si128(x, _mm_slli_epi16(x, 1), o + 3); put("mm", i, o, 40); _mm_stream_si32((int *)o, 5); _mm_stream_si64((long long *)(o + 8), q[0]); _mm_store1_pd((double *)(mem + 32), a); _mm_storer_pd((double *)(mem + 48), a); put("st1", i, mem + 32, 32); _mm_clflush(o); _mm_lfence(); _mm_mfence(); put("st2", i, o, 40); }
  { __v4si p = (__v4si)x, k = (__v4si)y; __v8hi g = (__v8hi)x; p = p + k; k = (p ^ k) - (p & k); g = g * gh; put("op", i, &p, 16); put("op", i, &k, 16); put("op", i, &g, 16); i += 0 * k[2]; r[0] = p[1] + k[i & 3]; put("op", i, r, 4); }
 } }
""", "smmintrin": """static void tx(void) { int i, r[6]; for (i = 0; i < N; i++) { __m128i x = _mm_loadu_si128((__m128i *)(in + i)), y = _mm_loadu_si128((__m128i *)(in + i + 1)), z = _mm_setzero_si128(), o = _mm_set1_epi8(-1);
  r[0] = _mm_testz_si128(x, y) + 2 * _mm_testz_si128(x, z); r[1] = _mm_testc_si128(x, y) + 2 * _mm_testc_si128(o, y); r[2] = _mm_testnzc_si128(x, y); r[3] = _mm_test_all_ones(x) + 2 * _mm_test_all_ones(o); r[4] = _mm_test_all_zeros(x, y); r[5] = _mm_test_mix_ones_zeros(o, y); put("test", i, r, 24); } }
"""}
def source(h):
    t = g.HDR[h][2]
    out = [PRE % h]
    names = []
    for r in t:
        f = r.split(); names.append(f[0])
        out.append(body(h, f[0], f[2], f[3]))
    out.append(EXTRA.get(h, "static void tx(void) { }\n"))
    out.append("int main(void) { init();\n" + "\n".join("t%s();" % n for n in names) + "\ntx(); return 0; }\n")
    return "\n".join(out)
def main():
    cc, work, opts = sys.argv[1], sys.argv[2], sys.argv[3:]
    os.makedirs(work, exist_ok=True)
    only = os.environ.get("MM_HEADERS", "").split()
    bad = 0
    for h in g.HDR:
        if only and h not in only: continue
        c = os.path.join(work, h + ".c"); open(c, "w").write(source(h))
        ref, exe = c[:-2] + ".gcc", c[:-2] + ".gpucc"
        subprocess.run(["gcc"] + GCCF + getattr(g, "GCCX", {}).get(h, []) + [c, "-o", ref], check=True)
        p = subprocess.run([cc] + (opts or ["-O2"]) + [c, "-o", exe], capture_output=True, text=True)
        if p.returncode: print(h, "does not compile:", (p.stdout + p.stderr)[:1500]); bad += 1; continue
        a = subprocess.run([ref], capture_output=True, text=True, timeout=60).stdout.split("\n")
        q = subprocess.run([exe], capture_output=True, text=True, timeout=60); b = q.stdout.split("\n")
        diff = {}
        for x, y in zip(a, b):
            if x != y: diff.setdefault(x.split(" ")[0], []).append((x, y))
        print(h, "lines", len(a), len(b), "exit", q.returncode, "different:", len(diff), {k: len(v) for k, v in list(diff.items())[:30]})
        for k, v in list(diff.items())[:int(os.environ.get("MM_SHOW", "3"))]: print("   gcc  ", v[0][0][:150]); print("   gpucc", v[0][1][:150])
        bad += bool(diff) or len(a) != len(b)
    sys.exit(1 if bad else 0)
if __name__ == "__main__": main()
