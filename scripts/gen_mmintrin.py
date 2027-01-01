#!/usr/bin/env python3
"""Writes include/?mmintrin.h from the table below. Run it again when rows were added to src/gpu_vec_ops.hpp.

A line of the table:  name  instruction  result  arguments  [immediate byte]
with one letter for a type:  s d i  __m128 __m128d __m128i;  S D I  the same of 32 bytes;  n int, q long long, f float, g double,
p the address of the memory operand, c a constant that is the immediate byte, C a shift count, v void.
With '<' behind the immediate the two arguments change places. The instructions are those Intel's documentation names for each function.
--list prints  header name result arguments  for the tests."""
import os, re, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
KIND = {"v": 0, "s": 1, "d": 2, "i": 3, "S": 4, "D": 5, "I": 6, "n": 7, "q": 8, "f": 9, "g": 10, "p": 11, "c": 12, "C": 13}

def numbers():
    text = open(os.path.join(ROOT, "src", "gpu_vec_ops.hpp")).read()
    body = text[text.index("#define GPUCC_VEC_INSNS(X)"):text.index("enum VecInsn")]
    num, n = {}, 0
    for m in re.finditer(r"GPUCC_VEC_FMA3\(X, (\d+),|\bX\((\w+),", body):
        if m.group(1):
            for a in ("MADD", "MSUB", "NMADD", "NMSUB"):
                for b in ("PS", "PD", "SS", "SD"):
                    num["VF%s%s%s" % (a, m.group(1), b)] = n; n += 1
        else:
            num[m.group(2)] = n; n += 1
    num["SET"], num["LOW"] = 510, 511
    return num

def rows(pattern, insns, res, args, names, imm=""):
    return ["%s %s %s %s %s" % (pattern % n, i, res, args, imm) for n, i in zip(names.split(), insns.split())]

SSE = ["_mm_%s_ps V%sPS s ss" % (n, n.upper()) for n in "add sub mul div min max".split()] + \
      ["_mm_%s_ss V%sSS s ss" % (n, n.upper()) for n in "add sub mul div min max".split()] + """
_mm_and_ps VANDPS s ss
_mm_andnot_ps VANDNPS s ss
_mm_or_ps VORPS s ss
_mm_xor_ps VXORPS s ss
_mm_sqrt_ps VSQRTPS s s
_mm_rcp_ps VRCPPS s s
_mm_rsqrt_ps VRSQRTPS s s
_mm_sqrt_ss VSQRTSS s s
_mm_rcp_ss VRCPSS s s
_mm_rsqrt_ss VRSQRTSS s s
_mm_unpacklo_ps VUNPCKLPS s ss
_mm_unpackhi_ps VUNPCKHPS s ss
_mm_movehl_ps VMOVHLPS s ss
_mm_movelh_ps VMOVLHPS s ss
_mm_move_ss VMOVSS_RR s ss
_mm_shuffle_ps VSHUFPS s ssc
_mm_movemask_ps VMOVMSKPS n s
_mm_load_ps VMOVUPS_LD s p
_mm_loadu_ps VMOVUPS_LD s p
_mm_load_ss VMOVSS_LD s p
_mm_loadl_pi VMOVLPD_LD s sp
_mm_loadh_pi VMOVHPD_LD s sp
_mm_store_ps VMOVUPS_ST v ps
_mm_storeu_ps VMOVUPS_ST v ps
_mm_store_ss VMOVSS_ST v ps
_mm_storel_pi VMOVLPS_ST v ps
_mm_storeh_pi VMOVHPS_ST v ps
_mm_stream_ps VMOVNTPS v ps
_mm_cvtss_f32 LOW f s
_mm_cvtss_si32 VCVTSS2SI n s
_mm_cvtss_si64 VCVTSS2SIQ q s
_mm_cvttss_si32 VCVTTSS2SI n s
_mm_cvttss_si64 VCVTTSS2SIQ q s
_mm_cvtsi32_ss VCVTSI2SS s sn
_mm_cvtsi64_ss VCVTSI2SSQ s sq""".strip().split("\n")
PRED = [("eq", 0, ""), ("lt", 1, ""), ("le", 2, ""), ("unord", 3, ""), ("neq", 4, ""), ("nlt", 5, ""), ("nle", 6, ""), ("ord", 7, ""),
        ("gt", 1, "<"), ("ge", 2, "<"), ("ngt", 5, "<"), ("nge", 6, "<")]
SSE += ["_mm_cmp%s_ps VCMPPS s ss %d%s" % p for p in PRED] + ["_mm_cmp%s_ss VCMPSS s ss %d" % p[:2] for p in PRED[:8]]

SSE2 = ["_mm_%s_pd V%sPD d dd" % (n, n.upper()) for n in "add sub mul div min max".split()] + \
       ["_mm_%s_sd V%sSD d dd" % (n, n.upper()) for n in "add sub mul div min max".split()] + \
       ["_mm_cmp%s_pd VCMPPD d dd %d%s" % p for p in PRED] + ["_mm_cmp%s_sd VCMPSD d dd %d" % p[:2] for p in PRED[:8]] + """
_mm_and_pd VANDPD d dd
_mm_andnot_pd VANDNPD d dd
_mm_or_pd VORPD d dd
_mm_xor_pd VXORPD d dd
_mm_sqrt_pd VSQRTPD d d
_mm_sqrt_sd VSQRTSD d dd
_mm_unpacklo_pd VUNPCKLPD d dd
_mm_unpackhi_pd VUNPCKHPD d dd
_mm_move_sd VMOVSD_RR d dd
_mm_shuffle_pd VSHUFPD d ddc
_mm_movemask_pd VMOVMSKPD n d
_mm_load_pd VMOVUPS_LD d p
_mm_loadu_pd VMOVUPS_LD d p
_mm_load_sd VMOVSD_LD d p
_mm_loadl_pd VMOVLPD_LD d dp
_mm_loadh_pd VMOVHPD_LD d dp
_mm_store_pd VMOVUPS_ST v pd
_mm_storeu_pd VMOVUPS_ST v pd
_mm_store_sd VMOVSD_ST v pd
_mm_storel_pd VMOVSD_ST v pd
_mm_storeh_pd VMOVHPS_ST v pd
_mm_stream_pd VMOVNTPD v pd
_mm_stream_si128 VMOVNTDQ v pi
_mm_set_sd VMOVQ_LD d g
_mm_cvtsd_f64 LOW g d
_mm_cvtepi32_pd VCVTDQ2PD d i
_mm_cvtepi32_ps VCVTDQ2PS s i
_mm_cvtpd_epi32 VCVTPD2DQ i d
_mm_cvttpd_epi32 VCVTTPD2DQ i d
_mm_cvtpd_ps VCVTPD2PS s d
_mm_cvtps_pd VCVTPS2PD d s
_mm_cvtps_epi32 VCVTPS2DQ i s
_mm_cvttps_epi32 VCVTTPS2DQ i s
_mm_cvtsd_si32 VCVTSD2SI n d
_mm_cvtsd_si64 VCVTSD2SIQ q d
_mm_cvttsd_si32 VCVTTSD2SI n d
_mm_cvttsd_si64 VCVTTSD2SIQ q d
_mm_cvtsi32_sd VCVTSI2SD d dn
_mm_cvtsi64_sd VCVTSI2SDQ d dq
_mm_cvtsd_ss VCVTSD2SS s sd
_mm_cvtss_sd VCVTSS2SD d ds
_mm_cvtsi32_si128 VMOVD_GX i n
_mm_cvtsi64_si128 VMOVQ_GX i q
_mm_cvtsi128_si32 VMOVD_XG n i
_mm_cvtsi128_si64 VMOVQ_XG q i
_mm_load_si128 VMOVUPS_LD i p
_mm_loadu_si128 VMOVUPS_LD i p
_mm_loadl_epi64 VMOVQ_LD i p
_mm_loadu_si64 VMOVQ_LD i p
_mm_loadu_si32 VMOVD_LD i p
_mm_store_si128 VMOVUPS_ST v pi
_mm_storeu_si128 VMOVUPS_ST v pi
_mm_storel_epi64 VMOVQ_ST v pi
_mm_storeu_si64 VMOVQ_ST v pi
_mm_storeu_si32 VMOVD_ST v pi
_mm_move_epi64 VMOVQ_LD i i
_mm_movemask_epi8 VPMOVMSKB n i
_mm_extract_epi16 VPEXTRW n ic
_mm_insert_epi16 VPINSRW i inc
_mm_shuffle_epi32 VPSHUFD i ic
_mm_shufflelo_epi16 VPSHUFLW i ic
_mm_shufflehi_epi16 VPSHUFHW i ic
_mm_slli_si128 VPSLLDQ i ic
_mm_srli_si128 VPSRLDQ i ic
_mm_mul_epu32 VPMULUDQ i ii
_mm_mullo_epi16 VPMULLW i ii
_mm_mulhi_epi16 VPMULHW i ii
_mm_mulhi_epu16 VPMULHUW i ii
_mm_madd_epi16 VPMADDWD i ii
_mm_sad_epu8 VPSADBW i ii
_mm_avg_epu8 VPAVGB i ii
_mm_avg_epu16 VPAVGW i ii
_mm_max_epi16 VPMAXSW i ii
_mm_max_epu8 VPMAXUB i ii
_mm_min_epi16 VPMINSW i ii
_mm_min_epu8 VPMINUB i ii
_mm_packs_epi16 VPACKSSWB i ii
_mm_packs_epi32 VPACKSSDW i ii
_mm_packus_epi16 VPACKUSWB i ii
_mm_and_si128 VPAND i ii
_mm_andnot_si128 VPANDN i ii
_mm_or_si128 VPOR i ii
_mm_xor_si128 VPXOR i ii""".strip().split("\n")
ADDS = [("%s_epi" + w, "VP%s" + x) for w, x in (("8", "B"), ("16", "W"), ("32", "D"), ("64", "Q"))]
INT = []          # (name without prefix, instruction, arguments behind the first)
for op in ("add", "sub"):
    INT += [(n % op, i % op.upper(), "i") for n, i in ADDS] + [("%ss_ep%s" % (op, t), "VP%sS%s" % (op.upper(), x), "i") for t, x in (("i8", "B"), ("i16", "W"))] + \
           [("%ss_ep%s" % (op, t), "VP%sUS%s" % (op.upper(), x), "i") for t, x in (("u8", "B"), ("u16", "W"))]
for w, x in (("8", "B"), ("16", "W"), ("32", "D")):
    INT += [("cmpeq_epi" + w, "VPCMPEQ" + x, "i"), ("cmpgt_epi" + w, "VPCMPGT" + x, "i")]
for t, lo, hi in (("epi8", "LBW", "HBW"), ("epi16", "LWD", "HWD"), ("epi32", "LDQ", "HDQ"), ("epi64", "LQDQ", "HQDQ")):
    INT += [("unpacklo_" + t, "VPUNPCK" + lo, "i"), ("unpackhi_" + t, "VPUNPCK" + hi, "i")]
for d, k, ts in (("sll", "SLL", "WDQ"), ("srl", "SRL", "WDQ"), ("sra", "SRA", "WD")):
    for x in ts:
        w = {"W": "16", "D": "32", "Q": "64"}[x]
        INT += [("%s_epi%s" % (d, w), "VP%s%s_X" % (k, x), "x"), ("%si_epi%s" % (d, w), "VP%s%s_I" % (k, x), "C")]
SSE2 += ["_mm_%s %s i i%s" % (n, i, a.replace("x", "i")) for n, i, a in INT] + ["_mm_cmplt_epi%s VPCMPGT%s i ii 0<" % p for p in (("8", "B"), ("16", "W"), ("32", "D"))]

SSE3 = """_mm_addsub_ps VADDSUBPS s ss
_mm_addsub_pd VADDSUBPD d dd
_mm_hadd_ps VHADDPS s ss
_mm_hadd_pd VHADDPD d dd
_mm_hsub_ps VHSUBPS s ss
_mm_hsub_pd VHSUBPD d dd
_mm_movehdup_ps VMOVSHDUP s s
_mm_moveldup_ps VMOVSLDUP s s
_mm_movedup_pd VMOVDDUP d d
_mm_loaddup_pd VMOVDDUP d p
_mm_lddqu_si128 VLDDQU i p""".split("\n")
S3 = [("hadd_epi16", "VPHADDW", "i"), ("hadd_epi32", "VPHADDD", "i"), ("hadds_epi16", "VPHADDSW", "i"), ("hsub_epi16", "VPHSUBW", "i"), ("hsub_epi32", "VPHSUBD", "i"),
      ("hsubs_epi16", "VPHSUBSW", "i"), ("maddubs_epi16", "VPMADDUBSW", "i"), ("mulhrs_epi16", "VPMULHRSW", "i"), ("shuffle_epi8", "VPSHUFB", "i"),
      ("sign_epi8", "VPSIGNB", "i"), ("sign_epi16", "VPSIGNW", "i"), ("sign_epi32", "VPSIGND", "i"), ("alignr_epi8", "VPALIGNR", "ic"),
      ("abs_epi8", "VPABSB", ""), ("abs_epi16", "VPABSW", ""), ("abs_epi32", "VPABSD", "")]
SSSE3 = ["_mm_%s %s i i%s" % t for t in S3]
S41 = [("blend_epi16", "VPBLENDW", "ic"), ("blendv_epi8", "VPBLENDVB", "ii"), ("mpsadbw_epu8", "VMPSADBW", "ic"), ("packus_epi32", "VPACKUSDW", "i"), ("mul_epi32", "VPMULDQ", "i"),
       ("mullo_epi32", "VPMULLD", "i"), ("cmpeq_epi64", "VPCMPEQQ", "i")] + \
      [("%s_ep%s" % (m, t), "VP%s%s" % (m.upper(), x), "i") for m in ("min", "max") for t, x in (("i8", "SB"), ("i32", "SD"), ("u16", "UW"), ("u32", "UD"))]
CVTX = [("cvtep%s%s_epi%s" % (u, a, b), "VPMOV%sX%s%s" % ("Z" if u == "u" else "S", x, y)) for u in "iu" for a, x, b, y in
        (("8", "B", "16", "W"), ("8", "B", "32", "D"), ("8", "B", "64", "Q"), ("16", "W", "32", "D"), ("16", "W", "64", "Q"), ("32", "D", "64", "Q"))]
SSE41 = ["_mm_%s %s i i%s" % t for t in S41] + ["_mm_%s %s i i" % t for t in CVTX] + """
_mm_blend_ps VBLENDPS s ssc
_mm_blend_pd VBLENDPD d ddc
_mm_blendv_ps VBLENDVPS s sss
_mm_blendv_pd VBLENDVPD d ddd
_mm_dp_ps VDPPS s ssc
_mm_dp_pd VDPPD d ddc
_mm_minpos_epu16 VPHMINPOSUW i i
_mm_extract_epi8 VPEXTRB n ic
_mm_extract_epi32 VPEXTRD n ic
_mm_extract_epi64 VPEXTRQ q ic
_mm_extract_ps VEXTRACTPS n sc
_mm_insert_epi8 VPINSRB i inc
_mm_insert_epi32 VPINSRD i inc
_mm_insert_epi64 VPINSRQ i iqc
_mm_insert_ps VINSERTPS s ssc
_mm_round_ps VROUNDPS s sc
_mm_round_pd VROUNDPD d dc
_mm_round_ss VROUNDSS s ssc
_mm_round_sd VROUNDSD d ddc
_mm_floor_ps VROUNDPS s s 9
_mm_floor_pd VROUNDPD d d 9
_mm_floor_ss VROUNDSS s ss 9
_mm_floor_sd VROUNDSD d dd 9
_mm_ceil_ps VROUNDPS s s 10
_mm_ceil_pd VROUNDPD d d 10
_mm_ceil_ss VROUNDSS s ss 10
_mm_ceil_sd VROUNDSD d dd 10
_mm_stream_load_si128 VMOVNTDQA i p""".strip().split("\n")
SSE42 = ["_mm_cmpgt_epi64 VPCMPGTQ i ii"]
AES = """_mm_aesenc_si128 VAESENC i ii
_mm_aesenclast_si128 VAESENCLAST i ii
_mm_aesdec_si128 VAESDEC i ii
_mm_aesdeclast_si128 VAESDECLAST i ii
_mm_aesimc_si128 VAESIMC i i
_mm_aeskeygenassist_si128 VAESKEYGEN i ic""".split("\n")
CLMUL = ["_mm_clmulepi64_si128 VPCLMULQDQ i iic"]

NUM = numbers()
def macro(row):
    f = row.split()
    name, insn, res, args = f[:4]
    imm = f[4] if len(f) > 4 else "0"
    swap = imm.endswith("<"); imm = int(imm.rstrip("<"))
    spec = KIND[res] | imm << 24 | (1 << 16 if any(x in "SDI" for x in res + args) else 0)
    ps = [chr(97 + i) for i in range(len(args))]
    for i, x in enumerate(args): spec |= KIND[x] << (4 + 4 * i)
    return "#define %s(%s) __builtin_gpucc_mm(%d, 0x%x, %s)" % (name, ", ".join(ps), NUM[insn], spec, ", ".join(reversed(ps) if swap else ps))
def setter(name, res, el, n, fwd=0, splat=0):
    ps = ["a%d" % i for i in range(1 if splat else n)]
    spec = KIND[res] | el << 4 | fwd << 16 | splat << 17
    return "#define %s(%s) __builtin_gpucc_mm(510, 0x%x, %s)" % (name, ", ".join(ps), spec, ", ".join(ps))
def sets(pre, t, ps, pd, si, k):
    o = []
    for nm, res, el, n in ((ps, t[0], 9, 4 * k), (pd, t[1], 10, 2 * k), (si + "8", t[2], 1, 16 * k), (si + "16", t[2], 2, 8 * k), (si + "32", t[2], 4, 4 * k), (si + "64x", t[2], 8, 2 * k)):
        o += [setter("%s_set_%s" % (pre, nm), res, el, n), setter("%s_set1_%s" % (pre, nm), res, el, n, 0, 1)]
        if nm != si + "64x" or k == 2: o.append(setter("%s_setr_%s" % (pre, nm), res, el, n, 1))
    return o

HEAD = """/* Made by scripts/gen_mmintrin.py: change that. The functions are those of Intel's Intrinsics Guide. */
#ifndef _GPUCC_%s_H
#define _GPUCC_%s_H
"""
S = sets("_mm", "sdi", "ps", "pd", "epi", 1)
XMM = """#include <mm_malloc.h>

typedef float __m128 __attribute__((__vector_size__(16), __may_alias__));
typedef float __m128_u __attribute__((__vector_size__(16), __may_alias__, __aligned__(1)));
typedef float __v4sf __attribute__((__vector_size__(16)));
typedef long long __m64 __attribute__((__vector_size__(8), __may_alias__));   /* no MMX: only for pointers to 8 bytes */

#define _MM_SHUFFLE(d, c, b, a) (((d) << 6) | ((c) << 4) | ((b) << 2) | (a))
enum _mm_hint { _MM_HINT_ET0 = 7, _MM_HINT_ET1 = 6, _MM_HINT_T0 = 3, _MM_HINT_T1 = 2, _MM_HINT_T2 = 1, _MM_HINT_NTA = 0 };
#define _mm_prefetch(p, h) __builtin_prefetch((const void *)(p), ((h) & 4) >> 2, (h) & 3)
"""
XMM2 = """#define _mm_setzero_ps() _mm_set1_ps(0.0f)
#define _mm_undefined_ps() _mm_set1_ps(0.0f)
#define _mm_set_ps1(a) _mm_set1_ps(a)
#define _mm_set_ss(a) __builtin_gpucc_mm(%d, 0x911, _mm_setzero_ps(), a)
#define _mm_load1_ps(p) _mm_set1_ps(*(const float *)(p))
#define _mm_load_ps1(p) _mm_load1_ps(p)
#define _mm_loadr_ps(p) __mm_shuf1_ps(_mm_load_ps(p), 0x1B)
#define _mm_store1_ps(p, a) _mm_store_ps(p, __mm_shuf1_ps(a, 0))
#define _mm_store_ps1(p, a) _mm_store1_ps(p, a)
#define _mm_storer_ps(p, a) _mm_store_ps(p, __mm_shuf1_ps(a, 0x1B))
#define __mm_shuf1_ps(a, c) __builtin_gpucc_mm(%d, 0xc31, a, c)
#define _mm_cvt_ss2si(a) _mm_cvtss_si32(a)
#define _mm_cvtt_ss2si(a) _mm_cvttss_si32(a)
#define _mm_cvt_si2ss(a, b) _mm_cvtsi32_ss(a, b)
#define _mm_cvtss_si64x(a) _mm_cvtss_si64(a)
#define _mm_cvttss_si64x(a) _mm_cvttss_si64(a)
#define _mm_cvtsi64x_ss(a, b) _mm_cvtsi64_ss(a, b)
""" % (NUM["VMOVSS_RR"], NUM["VPSHUFD"])
COMI = [("eq", "=="), ("lt", "<"), ("le", "<="), ("gt", ">"), ("ge", ">="), ("neq", "!=")]
def comi(x, get): return "".join("#define _mm_%s%s_%s(a, b) (%s(a) %s %s(b))\n" % (c, n, x, get, o, get) for c in ("comi", "ucomi") for n, o in COMI)
def rev(x, t): return "".join("__GPUCC_MM_FN %s _mm_cmp%s_%s(%s __a, %s __b) { return _mm_move_%s(__a, _mm_cmp%s_%s(__b, __a)); }\n" % (t, n, x, t, t, x, m, x)
                              for n, m in (("gt", "lt"), ("ge", "le"), ("ngt", "nlt"), ("nge", "nle")))
XMM3 = """
#ifndef __GPUCC_MM_FN
#define __GPUCC_MM_FN static __inline__ __attribute__((__always_inline__, __unused__))
#endif
""" + rev("ss", "__m128") + """__GPUCC_MM_FN unsigned int _mm_getcsr(void) { unsigned int __r; __asm__ __volatile__("stmxcsr %0" : "=m"(__r)); return __r; }
__GPUCC_MM_FN void _mm_setcsr(unsigned int __r) { __asm__ __volatile__("ldmxcsr %0" : : "m"(__r) : "memory"); }
__GPUCC_MM_FN void _mm_sfence(void) { __asm__ __volatile__("sfence" : : : "memory"); }
#define _mm_pause() __builtin_ia32_pause()

#define _MM_EXCEPT_MASK 0x003f
#define _MM_EXCEPT_INVALID 0x0001
#define _MM_EXCEPT_DENORM 0x0002
#define _MM_EXCEPT_DIV_ZERO 0x0004
#define _MM_EXCEPT_OVERFLOW 0x0008
#define _MM_EXCEPT_UNDERFLOW 0x0010
#define _MM_EXCEPT_INEXACT 0x0020
#define _MM_MASK_MASK 0x1f80
#define _MM_MASK_INVALID 0x0080
#define _MM_MASK_DENORM 0x0100
#define _MM_MASK_DIV_ZERO 0x0200
#define _MM_MASK_OVERFLOW 0x0400
#define _MM_MASK_UNDERFLOW 0x0800
#define _MM_MASK_INEXACT 0x1000
#define _MM_ROUND_MASK 0x6000
#define _MM_ROUND_NEAREST 0x0000
#define _MM_ROUND_DOWN 0x2000
#define _MM_ROUND_UP 0x4000
#define _MM_ROUND_TOWARD_ZERO 0x6000
#define _MM_FLUSH_ZERO_MASK 0x8000
#define _MM_FLUSH_ZERO_ON 0x8000
#define _MM_FLUSH_ZERO_OFF 0x0000
""" + "".join("#define _MM_GET_%s() (_mm_getcsr() & %s)\n#define _MM_SET_%s(m) _mm_setcsr((_mm_getcsr() & ~%s) | (m))\n" % (a, b, a, b) for a, b in
              (("EXCEPTION_STATE", "_MM_EXCEPT_MASK"), ("EXCEPTION_MASK", "_MM_MASK_MASK"), ("ROUNDING_MODE", "_MM_ROUND_MASK"), ("FLUSH_ZERO_MODE", "_MM_FLUSH_ZERO_MASK"))) + """
#define _MM_TRANSPOSE4_PS(r0, r1, r2, r3) do { \\
    __m128 __t0 = _mm_unpacklo_ps(r0, r1), __t1 = _mm_unpacklo_ps(r2, r3), __t2 = _mm_unpackhi_ps(r0, r1), __t3 = _mm_unpackhi_ps(r2, r3); \\
    (r0) = _mm_movelh_ps(__t0, __t1); (r1) = _mm_movehl_ps(__t1, __t0); (r2) = _mm_movelh_ps(__t2, __t3); (r3) = _mm_movehl_ps(__t3, __t2); } while (0)
"""
EMM = """#include <xmmintrin.h>

typedef double __m128d __attribute__((__vector_size__(16), __may_alias__));
typedef long long __m128i __attribute__((__vector_size__(16), __may_alias__));
typedef double __m128d_u __attribute__((__vector_size__(16), __may_alias__, __aligned__(1)));
typedef long long __m128i_u __attribute__((__vector_size__(16), __may_alias__, __aligned__(1)));
typedef double __v2df __attribute__((__vector_size__(16)));
typedef long long __v2di __attribute__((__vector_size__(16)));
typedef unsigned long long __v2du __attribute__((__vector_size__(16)));
typedef int __v4si __attribute__((__vector_size__(16)));
typedef unsigned int __v4su __attribute__((__vector_size__(16)));
typedef short __v8hi __attribute__((__vector_size__(16)));
typedef unsigned short __v8hu __attribute__((__vector_size__(16)));
typedef char __v16qi __attribute__((__vector_size__(16)));
typedef signed char __v16qs __attribute__((__vector_size__(16)));
typedef unsigned char __v16qu __attribute__((__vector_size__(16)));

#define _MM_SHUFFLE2(b, a) (((b) << 1) | (a))
"""
CASTS = "".join("#define _mm_cast%s_%s(a) ((%s)(a))\n" % (a, b, t[b]) for t in ({"ps": "__m128", "pd": "__m128d", "si128": "__m128i"},) for a in t for b in t if a != b)
EMM2 = CASTS + """#define _mm_setzero_pd() _mm_set1_pd(0.0)
#define _mm_setzero_si128() _mm_set1_epi32(0)
#define _mm_undefined_pd() _mm_set1_pd(0.0)
#define _mm_undefined_si128() _mm_set1_epi32(0)
#define _mm_set_pd1(a) _mm_set1_pd(a)
#define _mm_load1_pd(p) _mm_set1_pd(*(const double *)(p))
#define _mm_load_pd1(p) _mm_load1_pd(p)
#define _mm_loadr_pd(p) __mm_shuf1_pd(_mm_load_pd(p), 0x4E)
#define _mm_store1_pd(p, a) _mm_store_pd(p, __mm_shuf1_pd(a, 0x44))
#define _mm_store_pd1(p, a) _mm_store1_pd(p, a)
#define _mm_storer_pd(p, a) _mm_store_pd(p, __mm_shuf1_pd(a, 0x4E))
#define __mm_shuf1_pd(a, c) __builtin_gpucc_mm(%d, 0xc32, a, c)
#define _mm_bslli_si128(a, n) _mm_slli_si128(a, n)
#define _mm_bsrli_si128(a, n) _mm_srli_si128(a, n)
#define _mm_loadu_si16(p) _mm_cvtsi32_si128(*(const __mm_u16 *)(p))
#define _mm_storeu_si16(p, a) ((void)(*(__mm_u16 *)(p) = (unsigned short)_mm_cvtsi128_si32(a)))
#define _mm_cvtsi64x_si128(a) _mm_cvtsi64_si128(a)
#define _mm_cvtsi128_si64x(a) _mm_cvtsi128_si64(a)
#define _mm_cvtsd_si64x(a) _mm_cvtsd_si64(a)
#define _mm_cvttsd_si64x(a) _mm_cvttsd_si64(a)
#define _mm_cvtsi64x_sd(a, b) _mm_cvtsi64_sd(a, b)
#define _mm_stream_si32(p, a) ((void)(*(volatile int *)(p) = (a)))
#define _mm_stream_si64(p, a) ((void)(*(volatile long long *)(p) = (a)))
typedef unsigned short __mm_u16 __attribute__((__may_alias__, __aligned__(1)));
""" % NUM["VPSHUFD"]
EMM3 = rev("sd", "__m128d") + """__GPUCC_MM_FN void _mm_lfence(void) { __asm__ __volatile__("lfence" : : : "memory"); }
__GPUCC_MM_FN void _mm_mfence(void) { __asm__ __volatile__("mfence" : : : "memory"); }
__GPUCC_MM_FN void _mm_clflush(const void *__p) { __asm__ __volatile__("clflush %0" : : "m"(*(const char *)__p) : "memory"); }
__GPUCC_MM_FN void _mm_maskmoveu_si128(__m128i __a, __m128i __m, char *__p) {
    char __b[16]; int __k = _mm_movemask_epi8(__m), __i;
    _mm_storeu_si128((__m128i *)__b, __a);
    for (__i = 0; __i < 16; __i++) if (__k >> __i & 1) __p[__i] = __b[__i];
}
"""
TEST41 = """#define _mm_testz_si128(a, b) (_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_and_si128(a, b), _mm_setzero_si128())) == 0xFFFF)
#define _mm_testc_si128(a, b) (_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_andnot_si128(a, b), _mm_setzero_si128())) == 0xFFFF)
__GPUCC_MM_FN int _mm_testnzc_si128(__m128i __a, __m128i __b) { return !_mm_testz_si128(__a, __b) && !_mm_testc_si128(__a, __b); }
#define _mm_test_all_zeros(m, a) _mm_testz_si128(m, a)
#define _mm_test_mix_ones_zeros(m, a) _mm_testnzc_si128(m, a)
#define _mm_test_all_ones(a) (_mm_movemask_epi8(_mm_cmpeq_epi32(a, _mm_set1_epi32(-1))) == 0xFFFF)
#define _MM_FROUND_TO_NEAREST_INT 0
#define _MM_FROUND_TO_NEG_INF 1
#define _MM_FROUND_TO_POS_INF 2
#define _MM_FROUND_TO_ZERO 3
#define _MM_FROUND_CUR_DIRECTION 4
#define _MM_FROUND_RAISE_EXC 0
#define _MM_FROUND_NO_EXC 8
#define _MM_FROUND_NINT 0
#define _MM_FROUND_FLOOR 1
#define _MM_FROUND_CEIL 2
#define _MM_FROUND_TRUNC 3
#define _MM_FROUND_RINT 4
#define _MM_FROUND_NEARBYINT 12
#define _MM_EXTRACT_FLOAT(r, a, n) ((r) = ((float *)&(a))[(n) & 3])
#define _MM_MK_INSERTPS_NDX(s, d, m) (((s) << 6) | ((d) << 4) | (m))
"""
HDR = {
    "xmmintrin": (XMM, [S[0], S[1], S[2]], SSE, XMM2 + comi("ss", "_mm_cvtss_f32") + XMM3),
    "emmintrin": (EMM, S[3:], SSE2, EMM2 + comi("sd", "_mm_cvtsd_f64") + EMM3),
    "pmmintrin": ("#include <emmintrin.h>\n", [], SSE3, "#define _MM_DENORMALS_ZERO_MASK 0x0040\n#define _MM_DENORMALS_ZERO_ON 0x0040\n#define _MM_DENORMALS_ZERO_OFF 0x0000\n"
                  "#define _MM_GET_DENORMALS_ZERO_MODE() (_mm_getcsr() & _MM_DENORMALS_ZERO_MASK)\n#define _MM_SET_DENORMALS_ZERO_MODE(m) _mm_setcsr((_mm_getcsr() & ~_MM_DENORMALS_ZERO_MASK) | (m))\n"),
    "tmmintrin": ("#include <pmmintrin.h>\n", [], SSSE3, ""),
    "smmintrin": ("#include <tmmintrin.h>\n", [], SSE41 + SSE42, TEST41),
    "wmmintrin": ("#include <emmintrin.h>\n", [], AES + CLMUL, ""),
}
if __name__ == "__main__":
    if "--list" in sys.argv:
        for h, (_, _, t, _) in HDR.items():
            for r in t: print(h, *r.split()[:1], *r.split()[2:4])
        sys.exit()
    for h, (pre, st, t, post) in HDR.items():
        out = HEAD % (h.upper(), h.upper()) + pre + "\n" + "\n".join(st + [macro(r) for r in t]) + "\n" + post + "\n#endif\n"
        open(os.path.join(ROOT, "include", h + ".h"), "w").write(out)
