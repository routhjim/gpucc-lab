#!/usr/bin/env python3
"""Writes include/?mmintrin.h from the table below. Run it again when rows were added to src/gpu_vec_ops.hpp.

A line of the table:  name  instruction  result  arguments  [immediate byte]
with one letter for a type:  s d i  __m128 __m128d __m128i;  S D I  the same of 32 bytes;  n int, q long long, f float, g double,
p the address of the memory operand, c a constant that is the immediate byte (at most LIM), C a shift count, N Q unsigned n and q, v void.
A 'x' behind the immediate: the 16-byte form of the instruction although a type has 32 bytes.
With '<' behind the immediate the two arguments change places. The instructions are those Intel's documentation names for each function.
--list prints  header name result arguments  for the tests."""
import os, re, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
KIND = {"v": 0, "s": 1, "d": 2, "i": 3, "S": 4, "D": 5, "I": 6, "n": 7, "q": 8, "f": 9, "g": 10, "p": 11, "c": 12, "C": 13, "N": 14, "Q": 15}
FLAG = {"e": 1, "b": 2, "a": 3, "s": 4, "o": 5}      # the result is this flag: ?e in the place of the immediate byte

# The largest immediate, where it is not 255 (docs: what the instruction uses; gcc refuses the same)
LIM = {1: "extract_epi64 insert_epi64 insertf128_ps insertf128_pd insertf128_si256 extractf128_ps extractf128_pd extractf128_si256 inserti128_si256 extracti128_si256".split(),
       3: "extract_epi32 insert_epi32 extract_ps blend_pd".split(), 7: "extract_epi16 insert_epi16".split(),
       15: "extract_epi8 insert_epi8 blend_ps round_ps round_pd round_ss round_sd 256blend_pd 256round_ps 256round_pd".split(),
       31: "cmp_ps cmp_pd cmp_ss cmp_sd 256cmp_ps 256cmp_pd".split()}
# These take any constant and use its low 8 bits, as with gcc
MASKED = ["_mm_" + n for n in "shuffle_ps shuffle_pd shuffle_epi32 shufflelo_epi16 shufflehi_epi16".split()] + ["_mm256_shuffle_ps", "_mm256_shuffle_pd"]
def limit(name):
    n = name[4:] if name.startswith("_mm_") else "256" + name[7:]
    for k, v in LIM.items():
        if n in v or (n.startswith("256") and "f128" in n + "f128" * ("i128" in n) and n[3:] in v): return k
    return 255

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
SSE42 = ["_mm_cmpgt_epi64 VPCMPGTQ i ii", "_mm_crc32_u8 CRC32B N NN", "_mm_crc32_u16 CRC32W N NN", "_mm_crc32_u32 CRC32D N NN", "_mm_crc32_u64 CRC32Q Q QQ",
         "_mm_cmpistrm VPCMPISTRM i iic", "_mm_cmpistri VPCMPISTRI n iic", "__mm_cmpestrm VPCMPESTRM i iQic", "__mm_cmpestri VPCMPESTRI n iQic"] + \
        ["_mm_cmpistr%s VPCMPISTRI n iic ?%s" % (x, f) for x, f in zip("acosz", "abose")] + ["__mm_cmpestr%s VPCMPESTRI n iQic ?%s" % (x, f) for x, f in zip("acosz", "abose")]
POPCNT = ["_mm_popcnt_u32 POPCNTD n N", "_mm_popcnt_u64 POPCNTQ q Q"]
TEST = ["_mm_testz_si128 VPTEST n ii ?e", "_mm_testc_si128 VPTEST n ii ?b", "_mm_testnzc_si128 VPTEST n ii ?a"]
BMI = []
for n, w, t in (("u32", "D", "N"), ("u64", "Q", "Q")):
    BMI += ["_tzcnt_%s TZCNT%s %s %s" % (n, w, t, t), "_lzcnt_%s LZCNT%s %s %s" % (n, w, t, t), "_andn_%s ANDN%s %s %s" % (n, w, t, t + t), "__bextr_%s BEXTR%s %s %s 0<" % (n, w, t, t + t),
            "_bzhi_%s BZHI%s %s %s 0<" % (n, w, t, t + "N" if w == "D" else "QN"), "_pdep_%s PDEP%s %s %s" % (n, w, t, t + t), "_pext_%s PEXT%s %s %s" % (n, w, t, t + t),
            "_blsr_%s BLSR%s %s %s" % (n, w, t, t), "_blsmsk_%s BLSMSK%s %s %s" % (n, w, t, t), "_blsi_%s BLSI%s %s %s" % (n, w, t, t)]
F16C = ["_mm_cvtph_ps VCVTPH2PS s i", "_mm256_cvtph_ps VCVTPH2PS S i", "_mm_cvtps_ph VCVTPS2PH i sc", "_mm256_cvtps_ph VCVTPS2PH i Sc"]
# ---- 32 bytes: what the rows of 16 bytes say, in both halves ----
W = str.maketrans("sdi", "SDI")
def wide(rows, skip=()):
    o = []
    for r in rows:
        f = r.split()
        if any(k in f[0] for k in skip): continue
        o.append(" ".join([f[0].replace("_mm_", "_mm256_").replace("si128", "si256"), f[1], f[2].translate(W), f[3].translate(W)] + f[4:]))
    return o
def pick(rows, names, pre="_mm_"): return [r for r in rows if r.split()[0] in [pre + n for n in names.split()]]
AVX = wide(pick(SSE, " ".join("%s_ps" % x for x in "add sub mul div min max and andnot or xor sqrt rcp rsqrt unpacklo unpackhi shuffle movemask load loadu store storeu stream".split())))
AVX += wide(pick(SSE2, " ".join("%s_pd" % x for x in "add sub mul div min max and andnot or xor sqrt unpacklo unpackhi movemask load loadu store storeu stream".split()) +
                 " load_si128 loadu_si128 store_si128 storeu_si128 stream_si128 cvtepi32_ps cvtps_epi32 cvttps_epi32"))
AVX += wide(SSE3, ("loaddup",)) + wide(pick(SSE41, "blend_ps blend_pd blendv_ps blendv_pd dp_ps round_ps round_pd floor_ps floor_pd ceil_ps ceil_pd"))
AVX += """_mm256_shuffle_pd VSHUFPD D DDc
_mm256_cmp_ps VCMPPS S SSc
_mm256_cmp_pd VCMPPD D DDc
_mm_cmp_ps VCMPPS s ssc
_mm_cmp_pd VCMPPD d ddc
_mm_cmp_ss VCMPSS s ssc
_mm_cmp_sd VCMPSD d ddc
_mm256_cvtepi32_pd VCVTDQ2PD D i
_mm256_cvtpd_ps VCVTPD2PS s D
_mm256_cvtpd_epi32 VCVTPD2DQ i D
_mm256_cvttpd_epi32 VCVTTPD2DQ i D
_mm256_cvtps_pd VCVTPS2PD D s
_mm256_extractf128_ps VEXTRACTF128 s Sc
_mm256_extractf128_pd VEXTRACTF128 d Dc
_mm256_extractf128_si256 VEXTRACTF128 i Ic
_mm256_insertf128_ps VINSERTF128 S Ssc
_mm256_insertf128_pd VINSERTF128 D Ddc
_mm256_insertf128_si256 VINSERTF128 I Iic
_mm256_permute2f128_ps VPERM2F128 S SSc
_mm256_permute2f128_pd VPERM2F128 D DDc
_mm256_permute2f128_si256 VPERM2F128 I IIc
_mm_permute_ps VPERMILPS_I s sc
_mm_permute_pd VPERMILPD_I d dc
_mm256_permute_ps VPERMILPS_I S Sc
_mm256_permute_pd VPERMILPD_I D Dc
_mm_permutevar_ps VPERMILPS s si
_mm_permutevar_pd VPERMILPD d di
_mm256_permutevar_ps VPERMILPS S SI
_mm256_permutevar_pd VPERMILPD D DI
_mm_broadcast_ss VBROADCASTSS s p
_mm256_broadcast_ss VBROADCASTSS S p
_mm256_broadcast_sd VBROADCASTSD D p
_mm_maskload_ps VMASKMOVPS_LD s pi 0<
_mm_maskload_pd VMASKMOVPD_LD d pi 0<
_mm256_maskload_ps VMASKMOVPS_LD S pI 0<
_mm256_maskload_pd VMASKMOVPD_LD D pI 0<
_mm_maskstore_ps VMASKMOVPS_ST v pis
_mm_maskstore_pd VMASKMOVPD_ST v pid
_mm256_maskstore_ps VMASKMOVPS_ST v pIS
_mm256_maskstore_pd VMASKMOVPD_ST v pID
_mm256_zextps128_ps256 VMOVAPS S s x
_mm256_zextpd128_pd256 VMOVAPS D d x
_mm256_zextsi128_si256 VMOVAPS I i x
_mm256_cvtss_f32 LOW f S
_mm256_cvtsd_f64 LOW g D""".split("\n")
for w, t, r in (("_mm", "sdi", ("si128",)), ("_mm256", "SDI", ("si256",))):
    for n, insn, a in (("ps", "VTESTPS", t[0]), ("pd", "VTESTPD", t[1]), ("si256", "VPTEST", t[2])):
        if n == "si256" and w == "_mm": continue
        AVX += ["%s_test%s_%s %s n %s ?%s" % (w, c, n, insn, a + a, f) for c, f in (("z", "e"), ("c", "b"), ("nzc", "a"))]
AVX2 = wide(["_mm_%s %s i i%s" % (n, i, a) for n, i, a in INT + S3 + S41], ("sll_", "srl_", "sra_"))
AVX2 += ["_mm256_%s %s I Ii" % (n, i) for n, i, a in INT if a == "x"] + ["_mm256_%s %s I i" % t for t in CVTX]
AVX2 += wide(pick(SSE2, "mul_epu32 mullo_epi16 mulhi_epi16 mulhi_epu16 madd_epi16 sad_epu8 avg_epu8 avg_epu16 max_epi16 max_epu8 min_epi16 min_epu8 packs_epi16 packs_epi32 packus_epi16 and_si128 andnot_si128 "
                  "or_si128 xor_si128 movemask_epi8 shuffle_epi32 shufflelo_epi16 shufflehi_epi16 slli_si128 srli_si128")) + ["_mm256_cmpgt_epi64 VPCMPGTQ I II", "_mm256_stream_load_si256 VMOVNTDQA I p"]
for n, x in (("sllv_epi32", "VPSLLVD"), ("srlv_epi32", "VPSRLVD"), ("srav_epi32", "VPSRAVD"), ("sllv_epi64", "VPSLLVQ"), ("srlv_epi64", "VPSRLVQ")):
    AVX2 += ["_mm_%s %s i ii" % (n, x), "_mm256_%s %s I II" % (n, x)]
AVX2 += """_mm_blend_epi32 VPBLENDD i iic
_mm256_blend_epi32 VPBLENDD I IIc
_mm_broadcastb_epi8 VPBROADCASTB i i
_mm_broadcastw_epi16 VPBROADCASTW i i
_mm_broadcastd_epi32 VPBROADCASTD i i
_mm_broadcastq_epi64 VPBROADCASTQ i i
_mm_broadcastss_ps VBROADCASTSS s s
_mm_broadcastsd_pd VMOVDDUP d d
_mm256_broadcastb_epi8 VPBROADCASTB I i
_mm256_broadcastw_epi16 VPBROADCASTW I i
_mm256_broadcastd_epi32 VPBROADCASTD I i
_mm256_broadcastq_epi64 VPBROADCASTQ I i
_mm256_broadcastss_ps VBROADCASTSS S s
_mm256_broadcastsd_pd VBROADCASTSD D d
_mm256_extracti128_si256 VEXTRACTI128 i Ic
_mm256_inserti128_si256 VINSERTI128 I Iic
_mm256_permute2x128_si256 VPERM2I128 I IIc
_mm256_permute4x64_epi64 VPERMQ I Ic
_mm256_permute4x64_pd VPERMPD_I D Dc
_mm256_permutevar8x32_epi32 VPERMD I II 0<
_mm256_permutevar8x32_ps VPERMPS S SI 0<
_mm_maskload_epi32 VPMASKMOVD_LD i pi 0<
_mm_maskload_epi64 VPMASKMOVQ_LD i pi 0<
_mm256_maskload_epi32 VPMASKMOVD_LD I pI 0<
_mm256_maskload_epi64 VPMASKMOVQ_LD I pI 0<
_mm_maskstore_epi32 VPMASKMOVD_ST v pii
_mm_maskstore_epi64 VPMASKMOVQ_ST v pii
_mm256_maskstore_epi32 VPMASKMOVD_ST v pII
_mm256_maskstore_epi64 VPMASKMOVQ_ST v pII""".split("\n")
FMA = []
for n, i in (("fmadd", "VFMADD"), ("fmsub", "VFMSUB"), ("fnmadd", "VFNMADD"), ("fnmsub", "VFNMSUB")):
    FMA += ["_mm_%s_%s %s213%s %s %s" % (n, x, i, x.upper(), t, t * 3) for x, t in (("ps", "s"), ("pd", "d"), ("ss", "s"), ("sd", "d"))] + ["_mm256_%s_%s %s213%s %s %s" % (n, x, i, x.upper(), t, t * 3) for x, t in (("ps", "S"), ("pd", "D"))]
for n in ("fmaddsub", "fmsubadd"):
    FMA += ["%s_%s_%s V%s213%s %s %s" % (w, n, x, n.upper(), x.upper(), t, t * 3) for w, x, t in (("_mm", "ps", "s"), ("_mm", "pd", "d"), ("_mm256", "ps", "S"), ("_mm256", "pd", "D"))]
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
    swap = imm.endswith("<"); w16 = imm == "x"; cond = FLAG[imm[1]] if imm[0] == "?" else 0; imm = 0 if cond or w16 else int(imm.rstrip("<"))
    if "c" in args: imm = limit(name)
    spec = KIND[res] | imm << 24 | (1 << 16 if any(x in "SDI" for x in res + args) and not w16 else 0) | cond << 17
    ps = [chr(97 + i) for i in range(len(args))]
    for i, x in enumerate(reversed(args) if swap else args): spec |= KIND[x] << (4 + 4 * i if i < 3 else 20)
    return "#define %s(%s) __builtin_gpucc_mm(%d, 0x%xu, %s)" % (name, ", ".join(ps), NUM[insn], spec, ", ".join("(%s) & 255" % p if x == "c" and name in MASKED else p for p, x in (reversed(list(zip(ps, args))) if swap else zip(ps, args))))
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
#define __mm_shuf1_ps(a, c) __builtin_gpucc_mm(%d, 0xff000c31u, a, c)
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
#define __mm_shuf1_pd(a, c) __builtin_gpucc_mm(%d, 0xff000c32u, a, c)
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
TEST41 = """#define _mm_test_all_zeros(m, a) _mm_testz_si128(m, a)
#define _mm_test_mix_ones_zeros(m, a) _mm_testnzc_si128(m, a)
#define _mm_test_all_ones(a) _mm_testc_si128(a, _mm_set1_epi32(-1))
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
#define _SIDD_UBYTE_OPS 0x00
#define _SIDD_UWORD_OPS 0x01
#define _SIDD_SBYTE_OPS 0x02
#define _SIDD_SWORD_OPS 0x03
#define _SIDD_CMP_EQUAL_ANY 0x00
#define _SIDD_CMP_RANGES 0x04
#define _SIDD_CMP_EQUAL_EACH 0x08
#define _SIDD_CMP_EQUAL_ORDERED 0x0c
#define _SIDD_POSITIVE_POLARITY 0x00
#define _SIDD_NEGATIVE_POLARITY 0x10
#define _SIDD_MASKED_POSITIVE_POLARITY 0x20
#define _SIDD_MASKED_NEGATIVE_POLARITY 0x30
#define _SIDD_LEAST_SIGNIFICANT 0x00
#define _SIDD_MOST_SIGNIFICANT 0x40
#define _SIDD_BIT_MASK 0x00
#define _SIDD_UNIT_MASK 0x40
#define __mm_lens(a, b) ((unsigned long long)(unsigned int)(a) | (unsigned long long)(unsigned int)(b) << 32)
""" + "".join("#define _mm_cmpestr%s(a, la, b, lb, m) __mm_cmpestr%s(a, __mm_lens(la, lb), b, m)\n" % (x, x) for x in "miacosz")
BMI2 = """__GPUCC_MM_FN unsigned int _bextr_u32(unsigned int __x, unsigned int __s, unsigned int __n) { return __bextr_u32(__x, (__s & 255) | (__n & 255) << 8); }
__GPUCC_MM_FN unsigned long long _bextr_u64(unsigned long long __x, unsigned int __s, unsigned int __n) { return __bextr_u64(__x, (__s & 255) | (__n & 255) << 8); }
#define _bextr2_u32(a, c) __bextr_u32(a, c)
#define _bextr2_u64(a, c) __bextr_u64(a, c)
__GPUCC_MM_FN unsigned int _mulx_u32(unsigned int __a, unsigned int __b, unsigned int *__h) { unsigned long long __r = (unsigned long long)__a * __b; *__h = (unsigned int)(__r >> 32); return (unsigned int)__r; }
__GPUCC_MM_FN unsigned long long _mulx_u64(unsigned long long __a, unsigned long long __b, unsigned long long *__h) { unsigned __int128 __r = (unsigned __int128)__a * __b; *__h = (unsigned long long)(__r >> 64); return (unsigned long long)__r; }
__GPUCC_MM_FN unsigned short __tzcnt_u16(unsigned short __a) { return (unsigned short)_tzcnt_u32(__a | 0x10000u); }
__GPUCC_MM_FN unsigned short __lzcnt16(unsigned short __a) { return (unsigned short)(_lzcnt_u32(__a) - 16); }
""" + "".join("#define __%s_%s(%s) _%s_%s(%s)\n" % (n, w, a, n, w, a) for w in ("u32", "u64") for n, a in (("tzcnt", "a"), ("blsr", "a"), ("blsmsk", "a"), ("blsi", "a"), ("andn", "a, b"))) + """#define __lzcnt32(a) _lzcnt_u32(a)
#define __lzcnt64(a) _lzcnt_u64(a)
#define _mm_tzcnt_32(a) ((int)_tzcnt_u32(a))
#define _mm_tzcnt_64(a) ((long long)_tzcnt_u64(a))
"""
POP2 = "#define _popcnt32(a) _mm_popcnt_u32(a)\n#define _popcnt64(a) ((int)_mm_popcnt_u64(a))\n"
S256 = sets("_mm256", "SDI", "ps", "pd", "epi", 2)
CAST256 = "".join("#define _mm256_cast%s_%s(a) ((%s)(a))\n" % (a, b, t[b]) for t in ({"ps": "__m256", "pd": "__m256d", "si256": "__m256i"},) for a in t for b in t if a != b) + \
          "".join("#define _mm256_cast%s128_%s256(a) __builtin_gpucc_mm(511, 0x%x, a)\n#define _mm256_cast%s256_%s128(a) __builtin_gpucc_mm(511, 0x%x, a)\n" % (n, n, h | l << 4, n, n, l | h << 4)
                  for n, l, h in (("ps", 1, 4), ("pd", 2, 5), ("si", 3, 6))).replace("si256_si128", "si256_si128")
IMM1 = """#include <wmmintrin.h>
#include <smmintrin.h>

typedef float __m256 __attribute__((__vector_size__(32), __may_alias__));
typedef double __m256d __attribute__((__vector_size__(32), __may_alias__));
typedef long long __m256i __attribute__((__vector_size__(32), __may_alias__));
typedef float __m256_u __attribute__((__vector_size__(32), __may_alias__, __aligned__(1)));
typedef double __m256d_u __attribute__((__vector_size__(32), __may_alias__, __aligned__(1)));
typedef long long __m256i_u __attribute__((__vector_size__(32), __may_alias__, __aligned__(1)));
typedef float __v8sf __attribute__((__vector_size__(32)));
typedef double __v4df __attribute__((__vector_size__(32)));
typedef long long __v4di __attribute__((__vector_size__(32)));
typedef unsigned long long __v4du __attribute__((__vector_size__(32)));
typedef int __v8si __attribute__((__vector_size__(32)));
typedef unsigned int __v8su __attribute__((__vector_size__(32)));
typedef short __v16hi __attribute__((__vector_size__(32)));
typedef unsigned short __v16hu __attribute__((__vector_size__(32)));
typedef char __v32qi __attribute__((__vector_size__(32)));
typedef signed char __v32qs __attribute__((__vector_size__(32)));
typedef unsigned char __v32qu __attribute__((__vector_size__(32)));
"""
CMPN = "EQ_OQ LT_OS LE_OS UNORD_Q NEQ_UQ NLT_US NLE_US ORD_Q EQ_UQ NGE_US NGT_US FALSE_OQ NEQ_OQ GE_OS GT_OS TRUE_UQ EQ_OS LT_OQ LE_OQ UNORD_S NEQ_US NLT_UQ NLE_UQ ORD_S EQ_US NGE_UQ NGT_UQ FALSE_OS NEQ_OS GE_OQ GT_OQ TRUE_US"
def gathers():
    o = []
    for v, n in (("_mm", 16), ("_mm256", 32)):
        for el, c, e, t, st in (("epi32", "int", 4, "i", "si"), ("epi64", "long long", 8, "i", "si"), ("ps", "float", 4, "", "ps"), ("pd", "double", 8, "d", "pd")):
            for ix, ic, ie in (("i32", "int", 4), ("i64", "long long", 8)):
                k = n // max(e, ie)                                   # elements
                rb = 32 if k * e == 32 else 16                        # (a result of 8 bytes: the rest is zero)
                ib = 32 if k * ie == 32 else 16
                T = ("__m128" if rb == 16 else "__m256") + t
                X = "__m128i" if ib == 16 else "__m256i"
                p = "_mm" if rb == 16 else "_mm256"
                lo = lambda q: {"epi32": "%s_loadu_si%d((const %si *)%s)" % (p, 8 * rb, T[:6], q), "epi64": "%s_loadu_si%d((const %si *)%s)" % (p, 8 * rb, T[:6], q)}.get(el, "%s_loadu_%s(%s)" % (p, el, q))
                sto = lambda q, a: "%s_storeu_%s(%s%s, %s)" % (p, "si%d" % (8 * rb) if t == "i" else el, "(%s *)" % T if t == "i" else "", q, a)
                ld = "*(const __mm_%s *)((const char *)__p + (long long)__x[%%d] * __s)" % {"int": "ui", "long long": "uq", "float": "uf", "double": "ud"}[c]
                xs = "%s __x[%d]; %s_storeu_si%d((%s *)__x, __i);" % (ic, ib // ie, "_mm" if ib == 16 else "_mm256", 8 * ib, X)
                vals = [ld % i for i in range(k)] + ["0"] * (rb // e - k)
                setn = {"epi32": "epi32", "epi64": "epi64x", "ps": "ps", "pd": "pd"}[el]
                o.append("__GPUCC_MM_FN %s %s_%sgather_%s(const %s *__p, %s __i, const int __s) { %s return %s_set_%s(%s); }" % (T, v, ix, el, c, X, xs, p, setn, ", ".join(reversed(vals))))
                mi = {"int": "int", "float": "int"}.get(c, "long long")
                o.append("__GPUCC_MM_FN %s %s_mask_%sgather_%s(%s __o, const %s *__p, %s __i, %s __m, const int __s) { %s %s __k[%d]; %s __r[%d]; int __n; %s; %s; for (__n = 0; __n < %d; __n++) if (__k[__n] < 0) __r[__n] = %s;%s return %s; }" %
                         (T, v, ix, el, T, c, X, T, xs, mi, rb // e, c, rb // e, sto("(%s *)__k" % c if t != "i" else "__k", "__m"), sto("__r", "__o"), k, ld.replace("%d", "__n"),
                          " __r[%d] = 0; __r[%d] = 0;" % (k, k + 1) if k * e == 8 else "", lo("__r")))
    return "typedef int __mm_ui __attribute__((__may_alias__, __aligned__(1)));\ntypedef long long __mm_uq __attribute__((__may_alias__, __aligned__(1)));\n" \
           "typedef float __mm_uf __attribute__((__may_alias__, __aligned__(1)));\ntypedef double __mm_ud __attribute__((__may_alias__, __aligned__(1)));\n" + "\n".join(o) + "\n"
IMM2 = CAST256 + "".join("#define _CMP_%s 0x%02x\n" % (n, i) for i, n in enumerate(CMPN.split())) + """#define _mm256_setzero_ps() _mm256_set1_ps(0.0f)
#define _mm256_setzero_pd() _mm256_set1_pd(0.0)
#define _mm256_setzero_si256() _mm256_set1_epi32(0)
#define _mm256_undefined_ps() _mm256_set1_ps(0.0f)
#define _mm256_undefined_pd() _mm256_set1_pd(0.0)
#define _mm256_undefined_si256() _mm256_set1_epi32(0)
#define _mm256_broadcast_ps(p) __mm256_dup_ps(_mm_loadu_ps((const float *)(p)))
#define _mm256_broadcast_pd(p) __mm256_dup_pd(_mm_loadu_pd((const double *)(p)))
#define _mm256_broadcastsi128_si256(a) __mm256_dup_si(a)
#define _mm_broadcastsi128_si256(a) __mm256_dup_si(a)
__GPUCC_MM_FN __m256 __mm256_dup_ps(__m128 __a) { return _mm256_insertf128_ps(_mm256_castps128_ps256(__a), __a, 1); }
__GPUCC_MM_FN __m256d __mm256_dup_pd(__m128d __a) { return _mm256_insertf128_pd(_mm256_castpd128_pd256(__a), __a, 1); }
__GPUCC_MM_FN __m256i __mm256_dup_si(__m128i __a) { return _mm256_inserti128_si256(_mm256_castsi128_si256(__a), __a, 1); }
#define _mm256_set_m128(h, l) _mm256_insertf128_ps(_mm256_castps128_ps256(l), h, 1)
#define _mm256_set_m128d(h, l) _mm256_insertf128_pd(_mm256_castpd128_pd256(l), h, 1)
#define _mm256_set_m128i(h, l) _mm256_inserti128_si256(_mm256_castsi128_si256(l), h, 1)
#define _mm256_setr_m128(l, h) _mm256_set_m128(h, l)
#define _mm256_setr_m128d(l, h) _mm256_set_m128d(h, l)
#define _mm256_setr_m128i(l, h) _mm256_set_m128i(h, l)
#define _mm256_loadu2_m128(h, l) _mm256_set_m128(_mm_loadu_ps(h), _mm_loadu_ps(l))
#define _mm256_loadu2_m128d(h, l) _mm256_set_m128d(_mm_loadu_pd(h), _mm_loadu_pd(l))
#define _mm256_loadu2_m128i(h, l) _mm256_set_m128i(_mm_loadu_si128(h), _mm_loadu_si128(l))
__GPUCC_MM_FN void _mm256_storeu2_m128(float *__h, float *__l, __m256 __a) { _mm_storeu_ps(__l, _mm256_castps256_ps128(__a)); _mm_storeu_ps(__h, _mm256_extractf128_ps(__a, 1)); }
__GPUCC_MM_FN void _mm256_storeu2_m128d(double *__h, double *__l, __m256d __a) { _mm_storeu_pd(__l, _mm256_castpd256_pd128(__a)); _mm_storeu_pd(__h, _mm256_extractf128_pd(__a, 1)); }
__GPUCC_MM_FN void _mm256_storeu2_m128i(__m128i_u *__h, __m128i_u *__l, __m256i __a) { _mm_storeu_si128(__l, _mm256_castsi256_si128(__a)); _mm_storeu_si128(__h, _mm256_extracti128_si256(__a, 1)); }
#define _mm256_cvtsi256_si32(a) _mm_cvtsi128_si32(_mm256_castsi256_si128(a))
#define _mm256_bslli_epi128(a, n) _mm256_slli_si256(a, n)
#define _mm256_bsrli_epi128(a, n) _mm256_srli_si256(a, n)
#define _mm256_zeroall() _mm256_zeroupper()
#define _mm256_zeroupper() ((void)0)     /* the compiler puts vzeroupper where it belongs */
#define _cvtsh_ss(a) _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((unsigned short)(a))))
#define _cvtss_sh(a, r) ((unsigned short)_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(a), r)))
""" + "".join("#define _mm256_extract_%s(a, n) _mm_extract_%s(__builtin_choose_expr(((n) & %d) != 0, _mm256_extracti128_si256(a, 1), _mm256_castsi256_si128(a)), __mm_lane(n, %d))\n"
              "#define _mm256_insert_%s(a, b, n) __builtin_choose_expr(((n) & %d) != 0, _mm256_inserti128_si256(a, _mm_insert_%s(_mm256_extracti128_si256(a, 1), b, __mm_lane(n, %d)), 1), _mm256_inserti128_si256(a, _mm_insert_%s(_mm256_castsi256_si128(a), b, __mm_lane(n, %d)), 0))\n"
              % (t, t, k, k, t, k, t, k, t, k) for t, k in (("epi8", 16), ("epi16", 8), ("epi32", 4), ("epi64", 2))) + "#define __mm_lane(n, k) ((n) < 0 || (n) >= 2 * (k) ? 255 : (n) & ((k) - 1))\n" + gathers() + """
__GPUCC_MM_FN unsigned char _addcarry_u32(unsigned char __c, unsigned int __a, unsigned int __b, unsigned int *__r) { unsigned long long __s = (unsigned long long)__a + __b + (__c != 0); *__r = (unsigned int)__s; return (unsigned char)(__s >> 32); }
__GPUCC_MM_FN unsigned char _subborrow_u32(unsigned char __c, unsigned int __a, unsigned int __b, unsigned int *__r) { unsigned long long __s = (unsigned long long)__a - __b - (__c != 0); *__r = (unsigned int)__s; return (unsigned char)(__s >> 63); }
__GPUCC_MM_FN unsigned char _addcarry_u64(unsigned char __c, unsigned long long __a, unsigned long long __b, unsigned long long *__r) { unsigned long long __s = __a + __b, __t = __s + (__c != 0); *__r = __t; return (unsigned char)((__s < __a) | (__t < __s)); }
__GPUCC_MM_FN unsigned char _subborrow_u64(unsigned char __c, unsigned long long __a, unsigned long long __b, unsigned long long *__r) { unsigned long long __s = __a - __b, __t = __s - (__c != 0); *__r = __t; return (unsigned char)((__a < __b) | (__s < (unsigned long long)(__c != 0))); }
#define _addcarryx_u32(c, a, b, r) _addcarry_u32(c, a, b, r)
#define _addcarryx_u64(c, a, b, r) _addcarry_u64(c, a, b, r)
"""
X86I = """#include <immintrin.h>
__GPUCC_MM_FN unsigned long long __rdtsc(void) { unsigned int __l, __h; __asm__ __volatile__("rdtsc" : "=a"(__l), "=d"(__h)); return (unsigned long long)__h << 32 | __l; }
__GPUCC_MM_FN unsigned long long __rdtscp(unsigned int *__p) { unsigned int __l, __h, __c; __asm__ __volatile__("rdtscp" : "=a"(__l), "=d"(__h), "=c"(__c)); *__p = __c; return (unsigned long long)__h << 32 | __l; }
#define _rdtsc() __rdtsc()
#define __popcntd(a) _mm_popcnt_u32(a)
#define __popcntq(a) ((int)_mm_popcnt_u64(a))
#define __bsfd(a) __builtin_ctz(a)
#define __bsfq(a) __builtin_ctzll(a)
#define __bsrd(a) (31 - __builtin_clz(a))
#define __bsrq(a) (63 - __builtin_clzll(a))
#define _bit_scan_forward(a) __bsfd(a)
#define _bit_scan_reverse(a) __bsrd(a)
#define __bswapd(a) ((int)__builtin_bswap32(a))
#define __bswapq(a) ((long long)__builtin_bswap64(a))
#define _bswap(a) __bswapd(a)
#define _bswap64(a) __bswapq(a)
#define __crc32b(c, v) _mm_crc32_u8(c, v)
#define __crc32w(c, v) _mm_crc32_u16(c, v)
#define __crc32d(c, v) _mm_crc32_u32(c, v)
#define __crc32q(c, v) _mm_crc32_u64(c, v)
__GPUCC_MM_FN unsigned int __rold(unsigned int __a, int __n) { return __a << (__n & 31) | __a >> (-__n & 31); }
__GPUCC_MM_FN unsigned int __rord(unsigned int __a, int __n) { return __a >> (__n & 31) | __a << (-__n & 31); }
__GPUCC_MM_FN unsigned long long __rolq(unsigned long long __a, int __n) { return __a << (__n & 63) | __a >> (-__n & 63); }
__GPUCC_MM_FN unsigned long long __rorq(unsigned long long __a, int __n) { return __a >> (__n & 63) | __a << (-__n & 63); }
#define _rotl(a, n) __rold(a, n)
#define _rotr(a, n) __rord(a, n)
#define _lrotl(a, n) __rolq(a, n)
#define _lrotr(a, n) __rorq(a, n)
"""
HDR = {
    "xmmintrin": (XMM, [S[0], S[1], S[2]], SSE, XMM2 + comi("ss", "_mm_cvtss_f32") + XMM3),
    "emmintrin": (EMM, S[3:], SSE2, EMM2 + comi("sd", "_mm_cvtsd_f64") + EMM3),
    "pmmintrin": ("#include <emmintrin.h>\n", [], SSE3, "#define _MM_DENORMALS_ZERO_MASK 0x0040\n#define _MM_DENORMALS_ZERO_ON 0x0040\n#define _MM_DENORMALS_ZERO_OFF 0x0000\n"
                  "#define _MM_GET_DENORMALS_ZERO_MODE() (_mm_getcsr() & _MM_DENORMALS_ZERO_MASK)\n#define _MM_SET_DENORMALS_ZERO_MODE(m) _mm_setcsr((_mm_getcsr() & ~_MM_DENORMALS_ZERO_MASK) | (m))\n"),
    "tmmintrin": ("#include <pmmintrin.h>\n", [], SSSE3, ""),
    "popcntintrin": ("", [], POPCNT, POP2),
    "smmintrin": ("#include <tmmintrin.h>\n#include <popcntintrin.h>\n", [], SSE41 + SSE42 + TEST, TEST41),
    "nmmintrin": ("#include <smmintrin.h>\n", [], [], ""),
    "wmmintrin": ("#include <emmintrin.h>\n", [], AES + CLMUL, ""),
    "immintrin": (IMM1, S256, BMI + F16C + AVX + AVX2 + FMA, BMI2 + IMM2),
    "x86intrin": (X86I, [], [], ""),
}
if __name__ == "__main__":
    if "--list" in sys.argv:
        for h, (_, _, t, _) in HDR.items():
            for r in t: print(h, *r.split()[:1], *r.split()[2:4])
        sys.exit()
    for h, (pre, st, t, post) in HDR.items():
        out = HEAD % (h.upper(), h.upper()) + pre + "\n" + "\n".join(st + [macro(r) for r in t]) + "\n" + post + "\n#endif\n"
        open(os.path.join(ROOT, "include", h + ".h"), "w").write(out)
