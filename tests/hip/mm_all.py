#!/usr/bin/env python3
"""Every intrinsic of include/?mmintrin.h against gcc, bit for bit: one C program per header, compiled by both, output compared.
mm_all.py <gpucc> <work directory> [gpucc options]"""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
import gen_mmintrin as g
GCCF = ["-O1", "-msse4.2", "-maes", "-mpclmul", "-mavx2", "-mfma", "-mf16c", "-mbmi", "-mbmi2", "-mlzcnt", "-mpopcnt", "-madx", "-w", "-ffp-contract=off"]
CT = {"s": "__m128", "d": "__m128d", "i": "__m128i", "S": "__m256", "D": "__m256d", "I": "__m256i", "N": "unsigned int", "Q": "unsigned long long", "n": "int", "q": "long long", "f": "float", "g": "double"}
PRE = """#include <%s.h>
#include <stdio.h>
#include <string.h>
#define N 40
typedef union { unsigned char b[32]; unsigned u[8]; unsigned long long q[4]; float f[8]; double d[4]; } __attribute__((aligned(32))) V;
static V in[N + 4]; static unsigned char mem[96] __attribute__((aligned(32)));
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
def same_nan(x, y):
    """Products and sums are commutative for gcc: which of two NaNs comes out of a fused operation or a dot product is its choice."""
    import re, struct
    n, i, v = x.split(" "); m, j, w = y.split(" ")
    if (n, i) != (m, j) or not re.search(r"_f(n?m)(add|sub)|_dp_p", n): return False
    f = "<%d%s" % (len(v) // (16 if "d" == n.split(":")[0][-1] else 8), "d" if n.split(":")[0][-1] == "d" else "f")
    return all(a == b or (a != a and b != b) for a, b in zip(struct.unpack(f, bytes.fromhex(v)), struct.unpack(f, bytes.fromhex(w))))
def body(h, name, res, args):
    o = []
    short = name.split("_", 3)[-1] if name.startswith("_mm_") else name
    short = name[4:] if name.startswith("_mm_") else name[7:]
    lim = g.limit(name) + 1
    imms = [None]
    if "c" in args: imms = sorted({x % lim for x in (0, 1, 2, 3, 5, 7, 8, 9, 11, 15, 16, 0x1B, 0x4E, 0x91, 0xE4, 0xFF)})
    if "round" in name or "cvtps_ph" in name: imms = [x for x in imms if x < 12]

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
EXTRA_AVX = """static const __m256i gi = {1, -2, 3, -4}; static const __m256d gd = {1.5, 2, 0, -1}; static __v8si g8 = {1, 2, 3, 4, 5, 6, 7, 8}; static __m256 ga[2];
struct S { char c; __m256 v; float f; };
static void tx(void) { int i; for (i = 0; i < N; i++) { V *v = in + i; unsigned char *b = v->b; short *w = (short *)v; int *u = (int *)v; long long *q = (long long *)v; float *f = v->f; double *d = v->d;
  __m256i x = _mm256_loadu_si256((__m256i *)v), y = _mm256_loadu_si256((__m256i *)(v + 1)); __m256 a = _mm256_loadu_ps(f), c; __m256d e = _mm256_loadu_pd(d); __m128i l = _mm256_castsi256_si128(x); struct S s;
  put("gi", i, &gi, 32); put("gd", i, &gd, 32);
#define P(t, n, e_) { t z = e_; put(n, i, &z, sizeof z); }
#define PI(n, e_) P(__m256i, n, e_)
  PI("zero", _mm256_setzero_si256()) P(__m256, "zs", _mm256_setzero_ps()) P(__m256d, "zd", _mm256_setzero_pd())
  PI("s8", _mm256_set_epi8(B32)) PI("r8", _mm256_setr_epi8(B32)) PI("s16", _mm256_set_epi16(W16)) PI("r16", _mm256_setr_epi16(W16)) PI("s32", _mm256_set_epi32(u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7]))
  PI("r32", _mm256_setr_epi32(u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7])) PI("s64", _mm256_set_epi64x(q[0], q[1], q[2], q[3])) P(__m256, "sps", _mm256_set_ps(f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]))
  P(__m256, "rps", _mm256_setr_ps(f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7])) P(__m256d, "spd", _mm256_set_pd(d[0], d[1], d[2], d[3])) P(__m256d, "rpd", _mm256_setr_pd(d[0], d[1], d[2], d[3]))
  PI("18", _mm256_set1_epi8(b[3])) PI("116", _mm256_set1_epi16(w[3])) PI("132", _mm256_set1_epi32(u[3])) PI("164", _mm256_set1_epi64x(q[1])) P(__m256, "1ps", _mm256_set1_ps(f[5])) P(__m256d, "1pd", _mm256_set1_pd(d[2]))
  PI("c32", _mm256_setr_epi32(1, -2, 3, -4, 5, 6, 7, 0x80000000)) PI("c1", _mm256_set1_epi8(0x0f)) P(__m256, "cps", _mm256_set_ps(1, 2, 3, 4, 5, 6, 7, 0.1f)) P(__m256d, "cpd", _mm256_set1_pd(0.1))
  P(__m256, "cast", _mm256_castsi256_ps(x)) P(__m256d, "cast", _mm256_castps_pd(_mm256_castsi256_ps(x))) P(__m128i, "lo", _mm256_castsi256_si128(x)) P(__m128, "lo", _mm256_castps256_ps128(a)) P(__m128d, "lo", _mm256_castpd256_pd128(e))
  PI("up", _mm256_inserti128_si256(_mm256_castsi128_si256(l), _mm256_castsi256_si128(y), 1)) PI("m128", _mm256_set_m128i(l, _mm256_castsi256_si128(y))) P(__m256, "m128", _mm256_setr_m128(_mm256_castps256_ps128(a), _mm_loadu_ps(f + 2)))
  P(__m256, "bc", _mm256_broadcast_ps((__m128 *)v)) P(__m256d, "bc", _mm256_broadcast_pd((__m128d *)v)) PI("bc", _mm256_broadcastsi128_si256(l)) PI("lu2", _mm256_loadu2_m128i((__m128i *)v, (__m128i *)(v + 1)))
  { char o[64] = {0}; _mm256_storeu2_m128i((__m128i *)(o + 3), (__m128i *)(o + 30), x); put("su2", i, o, 64); }
  P(int, "c0", _mm256_cvtsi256_si32(x)) EX
  c = _mm256_add_ps(_mm256_mul_ps(a, a), _mm256_set1_ps(1)); P(__m256, "expr", _mm256_sub_ps(c, a)) s.v = c; s.f = 1; ga[i & 1] = s.v; put("mem", i, ga, 64); y = i & 1 ? x : y; put("cond", i, &y, 32); _mm256_zeroupper();
  { __v8si p = (__v8si)x, k = (__v8si)y; p = p + k * g8; k = (p ^ k) - (p & k); put("op", i, &p, 32); u = (int *)&k; i += 0 * k[2]; P(int, "op", p[1] + k[i & 7]) }
  { int ix[8]; long long lx[4]; int k; float ff[8]; const int *ib = (const int *)in; __m256i vi, vl; __m128i hi; for (k = 0; k < 8; k++) ix[k] = b[k]; for (k = 0; k < 4; k++) lx[k] = b[k + 9]; vi = _mm256_loadu_si256((__m256i *)ix); vl = _mm256_loadu_si256((__m256i *)lx); hi = _mm256_castsi256_si128(vi);
    G(_mm256_i32gather_epi32, __m256i, int, vi, 4) G(_mm256_i32gather_ps, __m256, float, vi, 4) G(_mm256_i32gather_pd, __m256d, double, hi, 2) G(_mm256_i32gather_epi64, __m256i, long long, hi, 1) G(_mm256_i64gather_epi64, __m256i, long long, vl, 1) G(_mm256_i64gather_pd, __m256d, double, vl, 2)
    G(_mm256_i64gather_epi32, __m128i, int, vl, 4) G(_mm256_i64gather_ps, __m128, float, vl, 1) G(_mm_i32gather_epi32, __m128i, int, hi, 4) G(_mm_i32gather_pd, __m128d, double, hi, 1) G(_mm_i64gather_epi32, __m128i, int, _mm256_castsi256_si128(vl), 4) G(_mm_i64gather_epi64, __m128i, long long, _mm256_castsi256_si128(vl), 1)
    PI("mg", _mm256_mask_i32gather_epi32(x, ib, vi, y, 4)) P(__m256d, "mg", _mm256_mask_i64gather_pd(e, (double *)ib, vl, _mm256_castsi256_pd(y), 1)) P(__m128i, "mg", _mm_mask_i64gather_epi32(l, ib, _mm256_castsi256_si128(vl), _mm256_castsi256_si128(y), 4)) P(__m128, "mg", _mm256_mask_i64gather_ps(_mm256_castps256_ps128(a), (float *)ib, vl, _mm_castsi128_ps(l), 4)) }
  { unsigned r; unsigned long long R, H; unsigned char cy; q = (long long *)v; cy = _addcarry_u64(i & 1, q[0], q[1], &R); put("adc", cy, &R, 8); cy = _subborrow_u64(i & 1, q[0], q[1], &R); put("sbb", cy, &R, 8); cy = _addcarry_u32(i & 1, q[0], q[1], &r); put("adc", cy, &r, 4); cy = _subborrow_u32(i & 1, q[0], q[0], &r); put("sbb", cy, &r, 4);
    R = _mulx_u64(q[0], q[1], &H); put("mulx", i, &R, 8); put("mulx", i, &H, 8); r = _bextr_u32(q[0], i, 7); put("bextr", i, &r, 4); R = _bextr_u64(q[0], i, 40); put("bextr", i, &R, 8); r = __tzcnt_u16(q[2] & 0xff00) + 100 * __lzcnt16(q[2] & 0xff); put("z16", i, &r, 4);
    P(float, "h", _cvtsh_ss(w[1])) P(unsigned short, "h", _cvtss_sh(f[1], 0)) }
 } }
""".replace("B32", ", ".join("b[%d]" % i for i in range(32))).replace("W16", ", ".join("w[%d]" % i for i in range(16))).replace("EX", " ".join(
    ['P(int, "ex", _mm256_extract_%s(x, %d)) PI("in", _mm256_insert_%s(x, i + 77, %d))' % (t, k, t, k) for t, n in (("epi8", 32), ("epi16", 16), ("epi32", 8), ("epi64", 4)) for k in (0, 1, n // 2 - 1, n // 2, n - 1)])) \
   .replace("static void tx", "#define G(fn, T, E, idx, sc) { T z = fn((const E *)in, idx, sc); put(#fn, i, &z, sizeof z); }\nstatic void tx", 1)
EXTRA_X86 = """static void tx(void) { int i; for (i = 0; i < N; i++) { unsigned long long q = in[i].q[0] | 1; unsigned r[10]; r[0] = __rold(q, i); r[1] = __rord(q, i); r[2] = __rolq(q, i) >> 7; r[3] = __rorq(q, i); r[4] = __bsfd(q); r[5] = __bsrd(q); r[6] = __bsrq(q); r[7] = __popcntq(q); r[8] = __crc32q(1, q); r[9] = __bswapd(q); put("x", i, r, 40); }
 { unsigned long long t = __rdtsc(); unsigned a; i = __rdtscp(&a) >= t; put("tsc", 0, &i, 4); } }
"""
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
""", "immintrin": EXTRA_AVX, "x86intrin": EXTRA_X86, "smmintrin": """static void tx(void) { int i, r[6]; for (i = 0; i < N; i++) { __m128i x = _mm_loadu_si128((__m128i *)(in + i)), y = _mm_loadu_si128((__m128i *)(in + i + 1)), z = _mm_setzero_si128(), o = _mm_set1_epi8(-1);
  { int m[14]; m[0] = _mm_cmpestri(x, i - 3, y, 9, 0x0c); m[1] = _mm_cmpestra(x, 5, y, i, 0x40); m[2] = _mm_cmpestrc(x, 5, y, i, 2); m[3] = _mm_cmpestro(x, 5, y, 16, 8); m[4] = _mm_cmpestrs(x, i, y, 16, 8); m[5] = _mm_cmpestrz(x, 5, y, i, 8); _mm_storeu_si128((__m128i *)(m + 6), _mm_cmpestrm(x, i, y, 11, 0x44)); m[10] = m[11] = m[12] = m[13] = 0; put("estr", i, m, 56); }
  r[0] = _mm_testz_si128(x, y) + 2 * _mm_testz_si128(x, z); r[1] = _mm_testc_si128(x, y) + 2 * _mm_testc_si128(o, y); r[2] = _mm_testnzc_si128(x, y); r[3] = _mm_test_all_ones(x) + 2 * _mm_test_all_ones(o); r[4] = _mm_test_all_zeros(x, y); r[5] = _mm_test_mix_ones_zeros(o, y); put("test", i, r, 24); } }
"""}
def source(h):
    t = g.HDR[h][2]
    out = [PRE % h]
    names = []
    for r in t:
        f = r.split()
        if f[0].startswith("__mm"): continue        # (names of our own)
        names.append(f[0])
        out.append(body(h, f[0], f[2], f[3]))
    out.append(EXTRA.get(h, "static void tx(void) { }\n"))
    out.append("int main(void) { init();\n" + "\n".join("t%s();" % n for n in names) + "\ntx(); return 0; }\n")
    return "\n".join(out)
def refused():
    """Immediates out of range: each function that gcc refuses must be refused here too, with an error."""
    cc, work = sys.argv[1], sys.argv[2]
    import re
    from concurrent.futures import ThreadPoolExecutor
    L = []
    for h in g.HDR:
        for r in g.HDR[h][2]:
            f = r.split()
            if "c" in f[3] and not f[0].startswith("__mm"):
                for v in (g.limit(f[0]) + 1, 256, -1):
                    ps = [(x, "abc"[k]) for k, x in enumerate(f[3]) if x != "c"]
                    call = iter(ps); L.append("%s t%d(%s) { return %s(%s); }" % (CT[f[2]], len(L), ", ".join("%s %s" % (CT[x], n) for x, n in ps), f[0], ", ".join(str(v) if x == "c" else next(call)[1] for x in f[3])))
    c, bad = os.path.join(work, "imm.c"), set()
    for _ in range(3):       # (gcc finds some only when the others are gone)
        open(c, "w").write("#include <immintrin.h>\n" + "\n".join("" if i in bad else x for i, x in enumerate(L)) + "\n")
        e = subprocess.run(["gcc", "-O1"] + GCCF[1:] + ["-c", c, "-o", "/dev/null"], capture_output=True, text=True).stderr
        bad |= {int(m) - 2 for m in re.findall(r"imm\.c:(\d+):\d+:? *(?:error|note|$)", e, re.M)} | {int(m) - 2 for m in re.findall(r" at [^ ]*imm\.c:(\d+)", e)}
    def one(i):
        p = os.path.join(work, "imm%d.c" % i); open(p, "w").write("#include <immintrin.h>\n" + L[i] + "\n")
        return subprocess.run([cc, "-O2", "-c", p, "-o", p + ".o"], capture_output=True).returncode == 0
    with ThreadPoolExecutor(3) as ex: ours = list(ex.map(one, range(len(L))))
    w = [L[i] for i in range(len(L)) if (i in bad) == ours[i]]
    print("immediates out of range:", len(L), "gcc refuses", len(bad), "different:", len(w)); [print("   ", x) for x in w[:12]]
    return bool(w)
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
            if x != y and not same_nan(x, y): diff.setdefault(x.split(" ")[0], []).append((x, y))
        print(h, "lines", len(a), len(b), "exit", q.returncode, "different:", len(diff), {k: len(v) for k, v in list(diff.items())[:30]})
        for k, v in list(diff.items())[:int(os.environ.get("MM_SHOW", "3"))]: print("   gcc  ", v[0][0][:150]); print("   gpucc", v[0][1][:150])
        bad += bool(diff) or len(a) != len(b)
    if os.environ.get("MM_IMM"): bad += refused()
    sys.exit(1 if bad else 0)
if __name__ == "__main__": main()
