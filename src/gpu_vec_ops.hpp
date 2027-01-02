#pragma once
// ============================================================
// Vector (AVX/AVX2, VEX-encoded) instructions for the loop vectoriser.
//
// One IR opcode, IR_VEX, carries every vector instruction; which one is a row of the table below.
// The table is shared by
//   - the host-side loop rewriter (src/gpu_vec_rewrite.hpp), which writes the vector loop as calls of
//     `__builtin_gpucc_vec(insn, L, d, s1, s2, imm [, expr])`,
//   - the code generator, which turns each call into one IR_VEX op (plus the code for `expr`),
//   - the optimizer's register model (o2_du) and the encoders (GPU lowering, host emitters).
// Adding an instruction is adding a row.
//
// IR_VEX layout (IrOp):
//   r1    = d   (register operand "d" of the builtin)
//   r2    = base GPR of the memory operand (when VX_MEM is set), else 0
//   imm   = displacement of the memory operand
//   aux   = insn (its bit 8 is bit 15) | s1 << 8 | L << 12 | mem << 13 | store << 14 | imm8 << 16 | s2 << 24
//           with a memory operand s2 is free; the optimizer may then put an index register there:
//           aux |= VX_IDX | index << 24 | scale << 29, for [base + index * 2^scale + disp]
// Operand roles by form (reg / vvvv / rm are the fields of the VEX encoding):
//   VF_RVM   d = op(s1, s2 or memory)             reg = d,  vvvv = s1, rm = s2 | mem
//   VF_RM    d = op(s2 or memory)                 reg = d,             rm = s2 | mem
//   VF_MR    d or memory = op(s1)                 reg = s1,            rm = d  | mem
//   VF_VMI   d = op(s1 or memory, imm8)           reg = /digit, vvvv = d, rm = s1 | mem
//   VF_GX    xmm d = GPR s2                        reg = d,             rm = GPR s2
//   VF_XG    GPR d = xmm s1                        reg = s1,            rm = GPR d
//   VF_NONE  no operands (vzeroupper)
//   VF_GR    GPR d = xmm s2                        reg = GPR d,         rm = s2
//   VF_RVG   d = op(s1, GPR s2)                    reg = d,  vvvv = s1, rm = GPR s2
//   Between general registers, no operand in memory; the first source is in the field of the base register (r2):
//   VF_GGG   GPR d = op(r2, s2)                    reg = d,  vvvv = r2, rm = s2
//   VF_GG    GPR d = op(s2)                        reg = d,             rm = s2
//   VF_GVM   GPR d = op(s2)                        reg = /digit, vvvv = d, rm = s2
//   VF_GDG   GPR d = op(d, s2)                     reg = d,             rm = s2       (crc32; digit 1: s2 is a byte, 2: 16 bits)
//   With registers that no field names:
//   VF_FLG   EFLAGS = op(s1, s2)                   reg = s1,            rm = s2       (ptest, vtestp*)
//   VF_STRI  ECX = op(s1, s2, imm8)                reg = s1,            rm = s2       (pcmp?stri; VXF_ELEN: the lengths are in EAX and EDX)
//   VF_STRM  XMM0 = op(s1, s2, imm8)               the same
// Flags: VXF_IMM  an imm8 follows;  VXF_FMA  d is read as well as written;
//        VXF_IS4  a fourth register operand, number imm8 >> 4, is read (vblendv*; the mask of vmaskmov*, which is vvvv when it stores).
//        VXF_EFL  EFLAGS are written;  VXF_NOVEX  not a VEX instruction on any processor
// No instruction in the table reads EFLAGS, and none touches memory other than through
// its one memory operand.
// ============================================================
#include <stdint.h>
#if defined(__CUDACC__) || defined(__HIPCC__)
#define GPUCC_VEC_HD __host__ __device__
#else
#define GPUCC_VEC_HD
#endif

enum VecForm : uint8_t { VF_RVM = 0, VF_RM, VF_MR, VF_VMI, VF_GX, VF_XG, VF_NONE, VF_GR, VF_RVG, VF_GGG, VF_GG, VF_GVM, VF_GDG, VF_FLG, VF_STRI, VF_STRM };
#define VXF_IMM 1u
#define VXF_FMA 2u
#define VXF_IS4 4u
#define VXF_EFL 8u
#define VXF_ELEN 16u
#define VXF_NOVEX 32u

// The fused multiply-adds. With s2 | mem as the operand that may be in memory:
//   132: d = d * (s2 | mem) + s1     213: d = s1 * d + (s2 | mem)     231: d = s1 * (s2 | mem) + d
//   MADD a*b+c, MSUB a*b-c, NMADD c-a*b, NMSUB -(a*b)-c
#define GPUCC_VEC_FMA1(X, N, O, op) \
    X(VF##N##O##PS, 1, 2, 0, op, VF_RVM, 0, VXF_FMA) X(VF##N##O##PD, 1, 2, 1, op, VF_RVM, 0, VXF_FMA) \
    X(VF##N##O##SS, 1, 2, 0, (op) + 1, VF_RVM, 0, VXF_FMA) X(VF##N##O##SD, 1, 2, 1, (op) + 1, VF_RVM, 0, VXF_FMA)
#define GPUCC_VEC_FMA3(X, O, op) \
    GPUCC_VEC_FMA1(X, MADD, O, op) GPUCC_VEC_FMA1(X, MSUB, O, (op) + 2) GPUCC_VEC_FMA1(X, NMADD, O, (op) + 4) GPUCC_VEC_FMA1(X, NMSUB, O, (op) + 6)

// X(name, pp, map, W, opcode, form, digit, flags)    pp: 0 none, 1 66, 2 F3, 3 F2;  map: 1 0F, 2 0F38, 3 0F3A
#define GPUCC_VEC_INSNS(X) \
    X(VZEROUPPER,   0, 1, 0, 0x77, VF_NONE, 0, 0) \
    /* map 0: no VEX prefix, 0F opcode /digit with the memory operand; reads and writes no register but those of the address */ \
    X(PREFETCHNTA,  0, 0, 0, 0x18, VF_NONE, 0, 0) \
    X(PREFETCHT0,   0, 0, 0, 0x18, VF_NONE, 1, 0) \
    X(PREFETCHT1,   0, 0, 0, 0x18, VF_NONE, 2, 0) \
    X(PREFETCHT2,   0, 0, 0, 0x18, VF_NONE, 3, 0) \
    /* moves */ \
    X(VMOVUPS_LD,   0, 1, 0, 0x10, VF_RM,  0, 0) \
    X(VMOVUPS_ST,   0, 1, 0, 0x11, VF_MR,  0, 0) \
    X(VMOVUPD_LD,   1, 1, 0, 0x10, VF_RM,  0, 0) \
    X(VMOVUPD_ST,   1, 1, 0, 0x11, VF_MR,  0, 0) \
    X(VMOVDQU_LD,   2, 1, 0, 0x6F, VF_RM,  0, 0) \
    X(VMOVDQU_ST,   2, 1, 0, 0x7F, VF_MR,  0, 0) \
    X(VMOVAPS,      0, 1, 0, 0x28, VF_RM,  0, 0) \
    X(VMOVD_GX,     1, 1, 0, 0x6E, VF_GX,  0, 0) \
    X(VMOVQ_GX,     1, 1, 1, 0x6E, VF_GX,  0, 0) \
    X(VMOVD_XG,     1, 1, 0, 0x7E, VF_XG,  0, 0) \
    X(VMOVQ_XG,     1, 1, 1, 0x7E, VF_XG,  0, 0) \
    X(VMOVD_LD,     1, 1, 0, 0x6E, VF_RM,  0, 0) \
    X(VMOVQ_LD,     2, 1, 0, 0x7E, VF_RM,  0, 0) \
    X(VMOVD_ST,     1, 1, 0, 0x7E, VF_MR,  0, 0) \
    X(VMOVQ_ST,     1, 1, 0, 0xD6, VF_MR,  0, 0) \
    /* packed single / double */ \
    X(VADDPS,       0, 1, 0, 0x58, VF_RVM, 0, 0) \
    X(VMULPS,       0, 1, 0, 0x59, VF_RVM, 0, 0) \
    X(VSUBPS,       0, 1, 0, 0x5C, VF_RVM, 0, 0) \
    X(VDIVPS,       0, 1, 0, 0x5E, VF_RVM, 0, 0) \
    X(VMINPS,       0, 1, 0, 0x5D, VF_RVM, 0, 0) \
    X(VMAXPS,       0, 1, 0, 0x5F, VF_RVM, 0, 0) \
    X(VANDPS,       0, 1, 0, 0x54, VF_RVM, 0, 0) \
    X(VANDNPS,      0, 1, 0, 0x55, VF_RVM, 0, 0) \
    X(VORPS,        0, 1, 0, 0x56, VF_RVM, 0, 0) \
    X(VXORPS,       0, 1, 0, 0x57, VF_RVM, 0, 0) \
    X(VSQRTPS,      0, 1, 0, 0x51, VF_RM,  0, 0) \
    X(VCMPPS,       0, 1, 0, 0xC2, VF_RVM, 0, VXF_IMM) \
    X(VADDPD,       1, 1, 0, 0x58, VF_RVM, 0, 0) \
    X(VMULPD,       1, 1, 0, 0x59, VF_RVM, 0, 0) \
    X(VSUBPD,       1, 1, 0, 0x5C, VF_RVM, 0, 0) \
    X(VDIVPD,       1, 1, 0, 0x5E, VF_RVM, 0, 0) \
    X(VMINPD,       1, 1, 0, 0x5D, VF_RVM, 0, 0) \
    X(VMAXPD,       1, 1, 0, 0x5F, VF_RVM, 0, 0) \
    X(VANDPD,       1, 1, 0, 0x54, VF_RVM, 0, 0) \
    X(VANDNPD,      1, 1, 0, 0x55, VF_RVM, 0, 0) \
    X(VORPD,        1, 1, 0, 0x56, VF_RVM, 0, 0) \
    X(VXORPD,       1, 1, 0, 0x57, VF_RVM, 0, 0) \
    X(VSQRTPD,      1, 1, 0, 0x51, VF_RM,  0, 0) \
    X(VCMPPD,       1, 1, 0, 0xC2, VF_RVM, 0, VXF_IMM) \
    X(VADDSS,       2, 1, 0, 0x58, VF_RVM, 0, 0) \
    X(VADDSD,       3, 1, 0, 0x58, VF_RVM, 0, 0) \
    X(VMINSS,       2, 1, 0, 0x5D, VF_RVM, 0, 0) \
    X(VMINSD,       3, 1, 0, 0x5D, VF_RVM, 0, 0) \
    X(VMAXSS,       2, 1, 0, 0x5F, VF_RVM, 0, 0) \
    X(VMAXSD,       3, 1, 0, 0x5F, VF_RVM, 0, 0) \
    X(VBROADCASTSS, 1, 2, 0, 0x18, VF_RM,  0, 0) \
    X(VBROADCASTSD, 1, 2, 0, 0x19, VF_RM,  0, 0) \
    X(VMOVDDUP,     3, 1, 0, 0x12, VF_RM,  0, 0) \
    X(VBLENDVPS,    1, 3, 0, 0x4A, VF_RVM, 0, VXF_IMM | VXF_IS4) \
    X(VBLENDVPD,    1, 3, 0, 0x4B, VF_RVM, 0, VXF_IMM | VXF_IS4) \
    X(VPBLENDVB,    1, 3, 0, 0x4C, VF_RVM, 0, VXF_IMM | VXF_IS4) \
    X(VEXTRACTF128, 1, 3, 0, 0x19, VF_MR,  0, VXF_IMM) \
    X(VEXTRACTI128, 1, 3, 0, 0x39, VF_MR,  0, VXF_IMM) \
    X(VMOVHPD_LD,   1, 1, 0, 0x16, VF_RVM, 0, 0)       /* memory form only: low half of s1, high half from memory */ \
    X(VINSERTPS,    1, 3, 0, 0x21, VF_RVM, 0, VXF_IMM) \
    X(VINSERTF128,  1, 3, 0, 0x18, VF_RVM, 0, VXF_IMM) \
    X(VMOVHLPS,     0, 1, 0, 0x12, VF_RVM, 0, 0) \
    X(VMOVSHDUP,    2, 1, 0, 0x16, VF_RM,  0, 0) \
    X(VUNPCKHPD,    1, 1, 0, 0x15, VF_RVM, 0, 0) \
    X(VSHUFPS,      0, 1, 0, 0xC6, VF_RVM, 0, VXF_IMM) \
    /* packed integer */ \
    X(VPADDB,       1, 1, 0, 0xFC, VF_RVM, 0, 0) \
    X(VPADDW,       1, 1, 0, 0xFD, VF_RVM, 0, 0) \
    X(VPADDD,       1, 1, 0, 0xFE, VF_RVM, 0, 0) \
    X(VPADDQ,       1, 1, 0, 0xD4, VF_RVM, 0, 0) \
    X(VPSUBB,       1, 1, 0, 0xF8, VF_RVM, 0, 0) \
    X(VPSUBW,       1, 1, 0, 0xF9, VF_RVM, 0, 0) \
    X(VPSUBD,       1, 1, 0, 0xFA, VF_RVM, 0, 0) \
    X(VPSUBQ,       1, 1, 0, 0xFB, VF_RVM, 0, 0) \
    X(VPMULLW,      1, 1, 0, 0xD5, VF_RVM, 0, 0) \
    X(VPMULLD,      1, 2, 0, 0x40, VF_RVM, 0, 0) \
    X(VPMULDQ,      1, 2, 0, 0x28, VF_RVM, 0, 0) \
    X(VPMULUDQ,     1, 1, 0, 0xF4, VF_RVM, 0, 0) \
    X(VPAND,        1, 1, 0, 0xDB, VF_RVM, 0, 0) \
    X(VPANDN,       1, 1, 0, 0xDF, VF_RVM, 0, 0) \
    X(VPOR,         1, 1, 0, 0xEB, VF_RVM, 0, 0) \
    X(VPXOR,        1, 1, 0, 0xEF, VF_RVM, 0, 0) \
    X(VPCMPEQB,     1, 1, 0, 0x74, VF_RVM, 0, 0) \
    X(VPCMPEQW,     1, 1, 0, 0x75, VF_RVM, 0, 0) \
    X(VPCMPEQD,     1, 1, 0, 0x76, VF_RVM, 0, 0) \
    X(VPCMPEQQ,     1, 2, 0, 0x29, VF_RVM, 0, 0) \
    X(VPCMPGTB,     1, 1, 0, 0x64, VF_RVM, 0, 0) \
    X(VPCMPGTW,     1, 1, 0, 0x65, VF_RVM, 0, 0) \
    X(VPCMPGTD,     1, 1, 0, 0x66, VF_RVM, 0, 0) \
    X(VPCMPGTQ,     1, 2, 0, 0x37, VF_RVM, 0, 0) \
    X(VPMINSB,      1, 2, 0, 0x38, VF_RVM, 0, 0) \
    X(VPMINSD,      1, 2, 0, 0x39, VF_RVM, 0, 0) \
    X(VPMINUB,      1, 1, 0, 0xDA, VF_RVM, 0, 0) \
    X(VPMINUD,      1, 2, 0, 0x3B, VF_RVM, 0, 0) \
    X(VPMAXSB,      1, 2, 0, 0x3C, VF_RVM, 0, 0) \
    X(VPMAXSD,      1, 2, 0, 0x3D, VF_RVM, 0, 0) \
    X(VPMAXUB,      1, 1, 0, 0xDE, VF_RVM, 0, 0) \
    X(VPMAXUD,      1, 2, 0, 0x3F, VF_RVM, 0, 0) \
    X(VPSLLW_I,     1, 1, 0, 0x71, VF_VMI, 6, VXF_IMM) \
    X(VPSRLW_I,     1, 1, 0, 0x71, VF_VMI, 2, VXF_IMM) \
    X(VPSRAW_I,     1, 1, 0, 0x71, VF_VMI, 4, VXF_IMM) \
    X(VPSLLD_I,     1, 1, 0, 0x72, VF_VMI, 6, VXF_IMM) \
    X(VPSRLD_I,     1, 1, 0, 0x72, VF_VMI, 2, VXF_IMM) \
    X(VPSRAD_I,     1, 1, 0, 0x72, VF_VMI, 4, VXF_IMM) \
    X(VPSLLQ_I,     1, 1, 0, 0x73, VF_VMI, 6, VXF_IMM) \
    X(VPSRLQ_I,     1, 1, 0, 0x73, VF_VMI, 2, VXF_IMM) \
    X(VPSLLD_X,     1, 1, 0, 0xF2, VF_RVM, 0, 0) \
    X(VPSRLD_X,     1, 1, 0, 0xD2, VF_RVM, 0, 0) \
    X(VPSRAD_X,     1, 1, 0, 0xE2, VF_RVM, 0, 0) \
    X(VPSLLQ_X,     1, 1, 0, 0xF3, VF_RVM, 0, 0) \
    X(VPSRLQ_X,     1, 1, 0, 0xD3, VF_RVM, 0, 0) \
    X(VPSLLVD,      1, 2, 0, 0x47, VF_RVM, 0, 0) \
    X(VPSRLVD,      1, 2, 0, 0x45, VF_RVM, 0, 0) \
    X(VPSRAVD,      1, 2, 0, 0x46, VF_RVM, 0, 0) \
    X(VPSLLVQ,      1, 2, 1, 0x47, VF_RVM, 0, 0) \
    X(VPSRLVQ,      1, 2, 1, 0x45, VF_RVM, 0, 0) \
    X(VPMOVSXBW,    1, 2, 0, 0x20, VF_RM,  0, 0) \
    X(VPMOVSXBD,    1, 2, 0, 0x21, VF_RM,  0, 0) \
    X(VPMOVSXBQ,    1, 2, 0, 0x22, VF_RM,  0, 0) \
    X(VPMOVSXWD,    1, 2, 0, 0x23, VF_RM,  0, 0) \
    X(VPMOVSXWQ,    1, 2, 0, 0x24, VF_RM,  0, 0) \
    X(VPMOVSXDQ,    1, 2, 0, 0x25, VF_RM,  0, 0) \
    X(VPMOVZXBW,    1, 2, 0, 0x30, VF_RM,  0, 0) \
    X(VPMOVZXBD,    1, 2, 0, 0x31, VF_RM,  0, 0) \
    X(VPMOVZXBQ,    1, 2, 0, 0x32, VF_RM,  0, 0) \
    X(VPMOVZXWD,    1, 2, 0, 0x33, VF_RM,  0, 0) \
    X(VPMOVZXWQ,    1, 2, 0, 0x34, VF_RM,  0, 0) \
    X(VPMOVZXDQ,    1, 2, 0, 0x35, VF_RM,  0, 0) \
    X(VPBROADCASTB, 1, 2, 0, 0x78, VF_RM,  0, 0) \
    X(VPBROADCASTW, 1, 2, 0, 0x79, VF_RM,  0, 0) \
    X(VPBROADCASTD, 1, 2, 0, 0x58, VF_RM,  0, 0) \
    X(VPBROADCASTQ, 1, 2, 0, 0x59, VF_RM,  0, 0) \
    X(VPSHUFD,      1, 1, 0, 0x70, VF_RM,  0, VXF_IMM) \
    X(VPSHUFB,      1, 2, 0, 0x00, VF_RVM, 0, 0) \
    X(VPERMD,       1, 2, 0, 0x36, VF_RVM, 0, 0) \
    X(VPERMQ,       1, 3, 1, 0x00, VF_RM,  0, VXF_IMM) \
    X(VPACKSSWB,    1, 1, 0, 0x63, VF_RVM, 0, 0) \
    X(VPACKSSDW,    1, 1, 0, 0x6B, VF_RVM, 0, 0) \
    X(VPACKUSWB,    1, 1, 0, 0x67, VF_RVM, 0, 0) \
    X(VPACKUSDW,    1, 2, 0, 0x2B, VF_RVM, 0, 0) \
    X(VPSADBW,      1, 1, 0, 0xF6, VF_RVM, 0, 0) \
    X(VPABSD,       1, 2, 0, 0x1E, VF_RM,  0, 0) \
    X(VCVTDQ2PS,    0, 1, 0, 0x5B, VF_RM,  0, 0) \
    X(VCVTTPS2DQ,   2, 1, 0, 0x5B, VF_RM,  0, 0) \
    X(VCVTDQ2PD,    2, 1, 0, 0xE6, VF_RM,  0, 0) \
    X(VCVTPS2PD,    0, 1, 0, 0x5A, VF_RM,  0, 0) \
    X(VCVTPD2PS,    1, 1, 0, 0x5A, VF_RM,  0, 0) \
    /* one bit per byte into a general register (src/gpu_ir_search.cuh) */ \
    X(VPMOVMSKB,    1, 1, 0, 0xD7, VF_GR,  0, 0) \
    X(VSUBSS,       2, 1, 0, 0x5C, VF_RVM, 0, 0) \
    X(VPAVGB,       1, 1, 0, 0xE0, VF_RVM, 0, 0) \
    X(VSUBSD,       3, 1, 0, 0x5C, VF_RVM, 0, 0) \
    X(VPBLENDD,     1, 3, 0, 0x02, VF_RVM, 0, VXF_IMM) \
    /* F16C */ \
    X(VCVTPH2PS,    1, 2, 0, 0x13, VF_RM,  0, 0) \
    X(VCVTPS2PH,    1, 3, 0, 0x1D, VF_MR,  0, VXF_IMM) \
    /* words: sums of two products, shifts by a count in a register */ \
    X(VPMADDWD,     1, 1, 0, 0xF5, VF_RVM, 0, 0) \
    X(VPSLLW_X,     1, 1, 0, 0xF1, VF_RVM, 0, 0) \
    X(VPSRLW_X,     1, 1, 0, 0xD1, VF_RVM, 0, 0) \
    X(VPSRAW_X,     1, 1, 0, 0xE1, VF_RVM, 0, 0) \
    /* fused multiply-add, in the order vec_fma() counts on */ \
    GPUCC_VEC_FMA3(X, 132, 0x98) GPUCC_VEC_FMA3(X, 213, 0xA8) GPUCC_VEC_FMA3(X, 231, 0xB8) \
    /* ---- for the intrinsics (include/?mmintrin.h hold these numbers: new rows go to the end, then scripts/gen_mmintrin.py) ---- */ \
    X(VSQRTSS,      2, 1, 0, 0x51, VF_RVM, 0, 0) \
    X(VSQRTSD,      3, 1, 0, 0x51, VF_RVM, 0, 0) \
    X(VRCPPS,       0, 1, 0, 0x53, VF_RM, 0, 0) \
    X(VRCPSS,       2, 1, 0, 0x53, VF_RVM, 0, 0) \
    X(VRSQRTPS,     0, 1, 0, 0x52, VF_RM, 0, 0) \
    X(VRSQRTSS,     2, 1, 0, 0x52, VF_RVM, 0, 0) \
    X(VMULSS,       2, 1, 0, 0x59, VF_RVM, 0, 0) \
    X(VMULSD,       3, 1, 0, 0x59, VF_RVM, 0, 0) \
    X(VDIVSS,       2, 1, 0, 0x5E, VF_RVM, 0, 0) \
    X(VDIVSD,       3, 1, 0, 0x5E, VF_RVM, 0, 0) \
    X(VCMPSS,       2, 1, 0, 0xC2, VF_RVM, 0, VXF_IMM) \
    X(VCMPSD,       3, 1, 0, 0xC2, VF_RVM, 0, VXF_IMM) \
    X(VMOVSS_RR,    2, 1, 0, 0x10, VF_RVM, 0, 0) \
    X(VMOVSD_RR,    3, 1, 0, 0x10, VF_RVM, 0, 0) \
    X(VMOVSS_LD,    2, 1, 0, 0x10, VF_RM, 0, 0) \
    X(VMOVSD_LD,    3, 1, 0, 0x10, VF_RM, 0, 0) \
    X(VMOVSS_ST,    2, 1, 0, 0x11, VF_MR, 0, 0) \
    X(VMOVSD_ST,    3, 1, 0, 0x11, VF_MR, 0, 0) \
    X(VMOVLPD_LD,   1, 1, 0, 0x12, VF_RVM, 0, 0) \
    X(VMOVLPS_ST,   0, 1, 0, 0x13, VF_MR, 0, 0) \
    X(VMOVHPS_ST,   0, 1, 0, 0x17, VF_MR, 0, 0) \
    X(VMOVLHPS,     0, 1, 0, 0x16, VF_RVM, 0, 0) \
    X(VUNPCKLPS,    0, 1, 0, 0x14, VF_RVM, 0, 0) \
    X(VUNPCKHPS,    0, 1, 0, 0x15, VF_RVM, 0, 0) \
    X(VUNPCKLPD,    1, 1, 0, 0x14, VF_RVM, 0, 0) \
    X(VSHUFPD,      1, 1, 0, 0xC6, VF_RVM, 0, VXF_IMM) \
    X(VMOVMSKPS,    0, 1, 0, 0x50, VF_GR, 0, 0) \
    X(VMOVMSKPD,    1, 1, 0, 0x50, VF_GR, 0, 0) \
    X(VCVTPS2DQ,    1, 1, 0, 0x5B, VF_RM, 0, 0) \
    X(VCVTTPD2DQ,   1, 1, 0, 0xE6, VF_RM, 0, 0) \
    X(VCVTPD2DQ,    3, 1, 0, 0xE6, VF_RM, 0, 0) \
    X(VCVTSS2SI,    2, 1, 0, 0x2D, VF_GR, 0, 0) \
    X(VCVTSS2SIQ,   2, 1, 1, 0x2D, VF_GR, 0, 0) \
    X(VCVTTSS2SI,   2, 1, 0, 0x2C, VF_GR, 0, 0) \
    X(VCVTTSS2SIQ,  2, 1, 1, 0x2C, VF_GR, 0, 0) \
    X(VCVTSD2SI,    3, 1, 0, 0x2D, VF_GR, 0, 0) \
    X(VCVTSD2SIQ,   3, 1, 1, 0x2D, VF_GR, 0, 0) \
    X(VCVTTSD2SI,   3, 1, 0, 0x2C, VF_GR, 0, 0) \
    X(VCVTTSD2SIQ,  3, 1, 1, 0x2C, VF_GR, 0, 0) \
    X(VCVTSI2SS,    2, 1, 0, 0x2A, VF_RVG, 0, 0) \
    X(VCVTSI2SSQ,   2, 1, 1, 0x2A, VF_RVG, 0, 0) \
    X(VCVTSI2SD,    3, 1, 0, 0x2A, VF_RVG, 0, 0) \
    X(VCVTSI2SDQ,   3, 1, 1, 0x2A, VF_RVG, 0, 0) \
    X(VCVTSD2SS,    3, 1, 0, 0x5A, VF_RVM, 0, 0) \
    X(VCVTSS2SD,    2, 1, 0, 0x5A, VF_RVM, 0, 0) \
    X(VPSHUFLW,     3, 1, 0, 0x70, VF_RM, 0, VXF_IMM) \
    X(VPSHUFHW,     2, 1, 0, 0x70, VF_RM, 0, VXF_IMM) \
    X(VPUNPCKLBW,   1, 1, 0, 0x60, VF_RVM, 0, 0) \
    X(VPUNPCKLWD,   1, 1, 0, 0x61, VF_RVM, 0, 0) \
    X(VPUNPCKLDQ,   1, 1, 0, 0x62, VF_RVM, 0, 0) \
    X(VPUNPCKLQDQ,  1, 1, 0, 0x6C, VF_RVM, 0, 0) \
    X(VPUNPCKHBW,   1, 1, 0, 0x68, VF_RVM, 0, 0) \
    X(VPUNPCKHWD,   1, 1, 0, 0x69, VF_RVM, 0, 0) \
    X(VPUNPCKHDQ,   1, 1, 0, 0x6A, VF_RVM, 0, 0) \
    X(VPUNPCKHQDQ,  1, 1, 0, 0x6D, VF_RVM, 0, 0) \
    X(VPADDSB,      1, 1, 0, 0xEC, VF_RVM, 0, 0) \
    X(VPADDSW,      1, 1, 0, 0xED, VF_RVM, 0, 0) \
    X(VPADDUSB,     1, 1, 0, 0xDC, VF_RVM, 0, 0) \
    X(VPADDUSW,     1, 1, 0, 0xDD, VF_RVM, 0, 0) \
    X(VPSUBSB,      1, 1, 0, 0xE8, VF_RVM, 0, 0) \
    X(VPSUBSW,      1, 1, 0, 0xE9, VF_RVM, 0, 0) \
    X(VPSUBUSB,     1, 1, 0, 0xD8, VF_RVM, 0, 0) \
    X(VPSUBUSW,     1, 1, 0, 0xD9, VF_RVM, 0, 0) \
    X(VPMULHW,      1, 1, 0, 0xE5, VF_RVM, 0, 0) \
    X(VPMULHUW,     1, 1, 0, 0xE4, VF_RVM, 0, 0) \
    X(VPMINSW,      1, 1, 0, 0xEA, VF_RVM, 0, 0) \
    X(VPMAXSW,      1, 1, 0, 0xEE, VF_RVM, 0, 0) \
    X(VPAVGW,       1, 1, 0, 0xE3, VF_RVM, 0, 0) \
    X(VPSLLDQ,      1, 1, 0, 0x73, VF_VMI, 7, VXF_IMM) \
    X(VPSRLDQ,      1, 1, 0, 0x73, VF_VMI, 3, VXF_IMM) \
    X(VPEXTRW,      1, 1, 0, 0xC5, VF_GR, 0, VXF_IMM) \
    X(VPINSRW,      1, 1, 0, 0xC4, VF_RVG, 0, VXF_IMM) \
    X(VMOVNTDQ,     1, 1, 0, 0xE7, VF_MR, 0, 0) \
    X(VMOVNTPS,     0, 1, 0, 0x2B, VF_MR, 0, 0) \
    X(VMOVNTPD,     1, 1, 0, 0x2B, VF_MR, 0, 0) \
    X(VHADDPS,      3, 1, 0, 0x7C, VF_RVM, 0, 0) \
    X(VHADDPD,      1, 1, 0, 0x7C, VF_RVM, 0, 0) \
    X(VHSUBPS,      3, 1, 0, 0x7D, VF_RVM, 0, 0) \
    X(VHSUBPD,      1, 1, 0, 0x7D, VF_RVM, 0, 0) \
    X(VADDSUBPS,    3, 1, 0, 0xD0, VF_RVM, 0, 0) \
    X(VADDSUBPD,    1, 1, 0, 0xD0, VF_RVM, 0, 0) \
    X(VMOVSLDUP,    2, 1, 0, 0x12, VF_RM, 0, 0) \
    X(VLDDQU,       3, 1, 0, 0xF0, VF_RM, 0, 0) \
    X(VPHADDW,      1, 2, 0, 0x01, VF_RVM, 0, 0) \
    X(VPHADDD,      1, 2, 0, 0x02, VF_RVM, 0, 0) \
    X(VPHADDSW,     1, 2, 0, 0x03, VF_RVM, 0, 0) \
    X(VPMADDUBSW,   1, 2, 0, 0x04, VF_RVM, 0, 0) \
    X(VPHSUBW,      1, 2, 0, 0x05, VF_RVM, 0, 0) \
    X(VPHSUBD,      1, 2, 0, 0x06, VF_RVM, 0, 0) \
    X(VPHSUBSW,     1, 2, 0, 0x07, VF_RVM, 0, 0) \
    X(VPSIGNB,      1, 2, 0, 0x08, VF_RVM, 0, 0) \
    X(VPSIGNW,      1, 2, 0, 0x09, VF_RVM, 0, 0) \
    X(VPSIGND,      1, 2, 0, 0x0A, VF_RVM, 0, 0) \
    X(VPMULHRSW,    1, 2, 0, 0x0B, VF_RVM, 0, 0) \
    X(VPABSB,       1, 2, 0, 0x1C, VF_RM, 0, 0) \
    X(VPABSW,       1, 2, 0, 0x1D, VF_RM, 0, 0) \
    X(VPALIGNR,     1, 3, 0, 0x0F, VF_RVM, 0, VXF_IMM) \
    X(VPBLENDW,     1, 3, 0, 0x0E, VF_RVM, 0, VXF_IMM) \
    X(VBLENDPS,     1, 3, 0, 0x0C, VF_RVM, 0, VXF_IMM) \
    X(VBLENDPD,     1, 3, 0, 0x0D, VF_RVM, 0, VXF_IMM) \
    X(VDPPS,        1, 3, 0, 0x40, VF_RVM, 0, VXF_IMM) \
    X(VDPPD,        1, 3, 0, 0x41, VF_RVM, 0, VXF_IMM) \
    X(VMPSADBW,     1, 3, 0, 0x42, VF_RVM, 0, VXF_IMM) \
    X(VPHMINPOSUW,  1, 2, 0, 0x41, VF_RM, 0, 0) \
    X(VPMAXUW,      1, 2, 0, 0x3E, VF_RVM, 0, 0) \
    X(VPMINUW,      1, 2, 0, 0x3A, VF_RVM, 0, 0) \
    X(VPINSRB,      1, 3, 0, 0x20, VF_RVG, 0, VXF_IMM) \
    X(VPINSRD,      1, 3, 0, 0x22, VF_RVG, 0, VXF_IMM) \
    X(VPINSRQ,      1, 3, 1, 0x22, VF_RVG, 0, VXF_IMM) \
    X(VPEXTRB,      1, 3, 0, 0x14, VF_XG, 0, VXF_IMM) \
    X(VPEXTRD,      1, 3, 0, 0x16, VF_XG, 0, VXF_IMM) \
    X(VPEXTRQ,      1, 3, 1, 0x16, VF_XG, 0, VXF_IMM) \
    X(VEXTRACTPS,   1, 3, 0, 0x17, VF_XG, 0, VXF_IMM) \
    X(VROUNDPS,     1, 3, 0, 0x08, VF_RM, 0, VXF_IMM) \
    X(VROUNDPD,     1, 3, 0, 0x09, VF_RM, 0, VXF_IMM) \
    X(VROUNDSS,     1, 3, 0, 0x0A, VF_RVM, 0, VXF_IMM) \
    X(VROUNDSD,     1, 3, 0, 0x0B, VF_RVM, 0, VXF_IMM) \
    X(VMOVNTDQA,    1, 2, 0, 0x2A, VF_RM, 0, 0) \
    X(VAESIMC,      1, 2, 0, 0xDB, VF_RM, 0, 0) \
    X(VAESENC,      1, 2, 0, 0xDC, VF_RVM, 0, 0) \
    X(VAESENCLAST,  1, 2, 0, 0xDD, VF_RVM, 0, 0) \
    X(VAESDEC,      1, 2, 0, 0xDE, VF_RVM, 0, 0) \
    X(VAESDECLAST,  1, 2, 0, 0xDF, VF_RVM, 0, 0) \
    X(VAESKEYGEN,   1, 3, 0, 0xDF, VF_RM, 0, VXF_IMM) \
    X(VPCLMULQDQ,   1, 3, 0, 0x44, VF_RVM, 0, VXF_IMM) \
    X(VPERMILPS_I,  1, 3, 0, 0x04, VF_RM, 0, VXF_IMM) \
    X(VPERMILPD_I,  1, 3, 0, 0x05, VF_RM, 0, VXF_IMM) \
    X(VPERMILPS,    1, 2, 0, 0x0C, VF_RVM, 0, 0) \
    X(VPERMILPD,    1, 2, 0, 0x0D, VF_RVM, 0, 0) \
    X(VPERM2F128,   1, 3, 0, 0x06, VF_RVM, 0, VXF_IMM) \
    X(VPERM2I128,   1, 3, 0, 0x46, VF_RVM, 0, VXF_IMM) \
    X(VINSERTI128,  1, 3, 0, 0x38, VF_RVM, 0, VXF_IMM) \
    X(VPERMPS,      1, 2, 0, 0x16, VF_RVM, 0, 0) \
    X(VPERMPD_I,    1, 3, 1, 0x01, VF_RM, 0, VXF_IMM) \
    X(POPCNTD,       2, 1, 0, 0xB8, VF_GG, 0, VXF_EFL | VXF_NOVEX) \
    X(LZCNTD,        2, 1, 0, 0xBD, VF_GG, 0, VXF_EFL | VXF_NOVEX) \
    X(TZCNTD,        2, 1, 0, 0xBC, VF_GG, 0, VXF_EFL | VXF_NOVEX) \
    X(ANDND,         0, 2, 0, 0xF2, VF_GGG, 0, VXF_EFL) \
    X(BEXTRD,        0, 2, 0, 0xF7, VF_GGG, 0, VXF_EFL) \
    X(BZHID,         0, 2, 0, 0xF5, VF_GGG, 0, VXF_EFL) \
    X(PDEPD,         3, 2, 0, 0xF5, VF_GGG, 0, 0) \
    X(PEXTD,         2, 2, 0, 0xF5, VF_GGG, 0, 0) \
    X(BLSRD,         0, 2, 0, 0xF3, VF_GVM, 1, VXF_EFL) \
    X(BLSMSKD,       0, 2, 0, 0xF3, VF_GVM, 2, VXF_EFL) \
    X(BLSID,         0, 2, 0, 0xF3, VF_GVM, 3, VXF_EFL) \
    X(POPCNTQ,       2, 1, 1, 0xB8, VF_GG, 0, VXF_EFL | VXF_NOVEX) \
    X(LZCNTQ,        2, 1, 1, 0xBD, VF_GG, 0, VXF_EFL | VXF_NOVEX) \
    X(TZCNTQ,        2, 1, 1, 0xBC, VF_GG, 0, VXF_EFL | VXF_NOVEX) \
    X(ANDNQ,         0, 2, 1, 0xF2, VF_GGG, 0, VXF_EFL) \
    X(BEXTRQ,        0, 2, 1, 0xF7, VF_GGG, 0, VXF_EFL) \
    X(BZHIQ,         0, 2, 1, 0xF5, VF_GGG, 0, VXF_EFL) \
    X(PDEPQ,         3, 2, 1, 0xF5, VF_GGG, 0, 0) \
    X(PEXTQ,         2, 2, 1, 0xF5, VF_GGG, 0, 0) \
    X(BLSRQ,         0, 2, 1, 0xF3, VF_GVM, 1, VXF_EFL) \
    X(BLSMSKQ,       0, 2, 1, 0xF3, VF_GVM, 2, VXF_EFL) \
    X(BLSIQ,         0, 2, 1, 0xF3, VF_GVM, 3, VXF_EFL) \
    X(CRC32B,        3, 2, 0, 0xF0, VF_GDG, 1, VXF_NOVEX) \
    X(CRC32W,        3, 2, 0, 0xF1, VF_GDG, 2, VXF_NOVEX) \
    X(CRC32D,        3, 2, 0, 0xF1, VF_GDG, 0, VXF_NOVEX) \
    X(CRC32Q,        3, 2, 1, 0xF1, VF_GDG, 0, VXF_NOVEX) \
    X(VPTEST,        1, 2, 0, 0x17, VF_FLG, 0, VXF_EFL) \
    X(VTESTPS,       1, 2, 0, 0x0E, VF_FLG, 0, VXF_EFL) \
    X(VTESTPD,       1, 2, 0, 0x0F, VF_FLG, 0, VXF_EFL) \
    X(VPCMPISTRI,    1, 3, 0, 0x63, VF_STRI, 0, VXF_IMM | VXF_EFL) \
    X(VPCMPISTRM,    1, 3, 0, 0x62, VF_STRM, 0, VXF_IMM | VXF_EFL) \
    X(VPCMPESTRI,    1, 3, 0, 0x61, VF_STRI, 0, VXF_IMM | VXF_EFL | VXF_ELEN) \
    X(VPCMPESTRM,    1, 3, 0, 0x60, VF_STRM, 0, VXF_IMM | VXF_EFL | VXF_ELEN) \
    X(VMASKMOVPS_LD, 1, 2, 0, 0x2C, VF_RVM, 0, 0) \
    X(VMASKMOVPD_LD, 1, 2, 0, 0x2D, VF_RVM, 0, 0) \
    X(VPMASKMOVD_LD, 1, 2, 0, 0x8C, VF_RVM, 0, 0) \
    X(VPMASKMOVQ_LD, 1, 2, 1, 0x8C, VF_RVM, 0, 0) \
    X(VMASKMOVPS_ST, 1, 2, 0, 0x2E, VF_MR, 0, VXF_IS4) \
    X(VMASKMOVPD_ST, 1, 2, 0, 0x2F, VF_MR, 0, VXF_IS4) \
    X(VPMASKMOVD_ST, 1, 2, 0, 0x8E, VF_MR, 0, VXF_IS4) \
    X(VPMASKMOVQ_ST, 1, 2, 1, 0x8E, VF_MR, 0, VXF_IS4) \
    X(VFMADDSUB213PS, 1, 2, 0, 0xA6, VF_RVM, 0, VXF_FMA) \
    X(VFMADDSUB213PD, 1, 2, 1, 0xA6, VF_RVM, 0, VXF_FMA) \
    X(VFMSUBADD213PS, 1, 2, 0, 0xA7, VF_RVM, 0, VXF_FMA) \
    X(VFMSUBADD213PD, 1, 2, 1, 0xA7, VF_RVM, 0, VXF_FMA)

enum VecInsn : uint16_t {
#define X(name, pp, map, w, opc, form, digit, fl) VI_##name,
    GPUCC_VEC_INSNS(X)
#undef X
    VI_COUNT,
    // Pseudo instructions of the builtin (never in the IR):
    //   VI_BCAST  d = every lane set to the scalar `expr` converted to element kind imm (VK_*); L = width
    //   VI_OUT    the builtin's value: lane 0 of s1 as a scalar of element kind imm
    //   VI_COPY   two expressions follow, dst and src: copy imm bytes (16, 32, 48 or 64) with 16-byte
    //             moves, all loads before all stores (so correct for overlapping ranges too); the
    //             builtin's value is dst
    //   VI_ISREG  names follow (identifiers only). The builtin's value is the constant 1 when every one
    //             of them is, at this point of the function, an automatic scalar variable or parameter
    //             whose address the function never takes (so no store through a pointer can change
    //             it), else 0. See gen_gpucc_vec.
    //   VI_SET    of __builtin_gpucc_mm: a vector of scalars;  VI_LOW: the low part of a vector as a scalar
    VI_BCAST = 506,
    VI_OUT   = 507,
    VI_COPY  = 508,
    VI_ISREG = 509,
    VI_SET   = 510,
    VI_LOW   = 511
};
// One fused multiply-add: order 0 = 132, 1 = 213, 2 = 231; neg: the product is negated; sub: the addend is.
GPUCC_VEC_HD constexpr uint32_t vec_fma(uint32_t order, bool neg, bool sub, bool scalar, bool dbl) {
    return (uint32_t)VI_VFMADD132PS + order * 16u + (neg ? 8u : 0u) + (sub ? 4u : 0u) + (scalar ? 2u : 0u) + (dbl ? 1u : 0u);
}
static_assert(vec_fma(0, false, true, true, false) == VI_VFMSUB132SS && vec_fma(1, true, false, false, true) == VI_VFNMADD213PD &&
              vec_fma(2, true, true, true, true) == VI_VFNMSUB231SD && VI_COUNT < 506, "vec_fma");
GPUCC_VEC_HD constexpr bool vec_is_fma(uint32_t insn) { return insn >= VI_VFMADD132PS && insn <= VI_VFNMSUB231SD; }
GPUCC_VEC_HD constexpr bool vec_is_fma_scalar(uint32_t insn) { return vec_is_fma(insn) && ((insn - VI_VFMADD132PS) & 2u); }
// element kinds of VI_BCAST / VI_OUT
enum VecKind : uint8_t { VK_F32 = 0, VK_F64, VK_I8, VK_U8, VK_I16, VK_U16, VK_I32, VK_U32, VK_I64, VK_U64 };

// pp | map << 2 | W << 4 | form << 5 | digit << 9 | flags << 12 (4 bits) | opcode << 16 | flags >> 4 << 24;  0 for an unknown instruction
GPUCC_VEC_HD inline uint32_t vec_insn_info(uint32_t k) {
    switch (k) {
#define X(name, pp, map, w, opc, form, digit, fl) \
        case VI_##name: return (uint32_t)(pp) | ((uint32_t)(map) << 2) | ((uint32_t)(w) << 4) | ((uint32_t)(form) << 5) | \
                               ((uint32_t)(digit) << 9) | (((uint32_t)(fl) & 15u) << 12) | (((uint32_t)(fl) >> 4) << 24) | ((uint32_t)(opc) << 16) | 0x80000000u;
        GPUCC_VEC_INSNS(X)
#undef X
        default: return 0u;
    }
}
#define VX_PP(i)    ((i) & 3u)
#define VX_MAP(i)   (((i) >> 2) & 3u)
#define VX_W(i)     (((i) >> 4) & 1u)
#define VX_FORM(i)  (((i) >> 5) & 15u)
#define VX_DIGIT(i) (((i) >> 9) & 7u)
#define VX_FLAGS(i) ((((i) >> 12) & 15u) | ((((i) >> 24) & 7u) << 4))
#define VX_OPC(i)   (((i) >> 16) & 0xFFu)

#define VX_MEM 0x2000u
#define VX_STORE 0x4000u   // set with VX_MEM when the instruction writes its memory operand (form VF_MR)
#define VX_IDX 0x10000000u
#define VX_LEGACY 0x80000000u   // for a processor without AVX: the encoding of SSE (vec_encode_sse)
#define VX_YMM VX_LEGACY         // the same bit on an op of 32 bytes: no vzeroupper stands in this function, so the value may stay in its register (mm32_unit)
#define VX_AUX_SCALE(a) (((a) >> 29) & 3u)
GPUCC_VEC_HD inline uint32_t vec_mk_aux(uint32_t insn, uint32_t l, uint32_t s1, uint32_t s2, uint32_t imm8, bool mem) {
    const bool store = mem && VX_FORM(vec_insn_info(insn)) == VF_MR;
    return (insn & 0xFFu) | ((insn & 0x100u) << 7) | ((s1 & 15u) << 8) | ((l & 1u) << 12) | (mem ? VX_MEM : 0u) | (store ? VX_STORE : 0u) |
           ((imm8 & 0xFFu) << 16) | ((s2 & 15u) << 24);
}
#define VX_AUX_INSN(a) (((a) & 0xFFu) | (((a) >> 7) & 0x100u))
#define VX_AUX_S1(a)   (((a) >> 8) & 15u)
#define VX_AUX_L(a)    (((a) >> 12) & 1u)
#define VX_AUX_IMM(a)  (((a) >> 16) & 0xFFu)
#define VX_AUX_S2(a)   (((a) >> 24) & 15u)

// Registers read and written by one IR_VEX op, as sets: bit r of the g* words = GPR r, bit x of the
// x* words = XMM/YMM x. `store` = the op writes memory.
struct VecDu { uint32_t gdef, guse, xdef, xuse; bool store, load; };
GPUCC_VEC_HD inline VecDu vec_du(uint32_t d, uint32_t base, uint32_t aux) {
    VecDu r{0u, 0u, 0u, 0u, false, false};
    const uint32_t in = vec_insn_info(VX_AUX_INSN(aux));
    const uint32_t s1 = VX_AUX_S1(aux), s2 = VX_AUX_S2(aux), fl = VX_FLAGS(in);
    const bool mem = (aux & VX_MEM) != 0u;
    if (mem) r.guse |= 1u << (base & 15u);
    if (mem && (aux & VX_IDX)) r.guse |= 1u << s2;
    switch (VX_FORM(in)) {
        case VF_RVM: r.xdef = 1u << d; r.xuse = 1u << s1; if (!mem) r.xuse |= 1u << s2; r.load = mem; break;
        case VF_RM:  r.xdef = 1u << d; if (!mem) r.xuse |= 1u << s2; r.load = mem; break;
        case VF_MR:  r.xuse = 1u << s1; if (mem) r.store = true; else r.xdef = 1u << d; break;
        case VF_VMI: r.xdef = 1u << d; if (!mem) r.xuse |= 1u << s1; r.load = mem; break;
        case VF_GX:  r.xdef = 1u << d; r.guse |= 1u << s2; break;
        case VF_XG:  r.gdef = 1u << d; r.xuse = 1u << s1; break;
        case VF_GR:  r.gdef = 1u << d; r.xuse = 1u << s2; break;
        case VF_RVG: r.xdef = 1u << d; r.xuse = 1u << s1; r.guse |= 1u << s2; break;
        case VF_GGG: r.gdef = 1u << d; r.guse = (1u << (base & 15u)) | (1u << s2); break;
        case VF_GG: case VF_GVM: r.gdef = 1u << d; r.guse = 1u << s2; break;
        case VF_GDG: r.gdef = 1u << d; r.guse = (1u << d) | (1u << s2); break;
        case VF_FLG: r.xuse = (1u << s1) | (1u << s2); break;
        case VF_STRI: case VF_STRM:
            r.xuse = (1u << s1) | (1u << s2);
            if (fl & VXF_ELEN) r.guse = 5u;                                     // EAX, EDX
            if (VX_FORM(in) == VF_STRI) r.gdef = 2u; else r.xdef = 1u;          // ECX, XMM0
            break;
        default: break;
    }
    if (fl & VXF_FMA) r.xuse |= 1u << d;
    if (fl & VXF_IS4) r.xuse |= 1u << ((VX_AUX_IMM(aux) >> 4) & 15u);
    return r;
}

// The op writes a general register, as 32 bits with the upper half zero
GPUCC_VEC_HD inline bool vec_zx32(uint32_t aux) { const uint32_t in = vec_insn_info(VX_AUX_INSN(aux)); return (VX_FORM(in) == VF_XG || VX_FORM(in) == VF_GR || (VX_FORM(in) >= VF_GGG && VX_FORM(in) <= VF_GDG) || VX_FORM(in) == VF_STRI) && !VX_W(in); }
// Is the register the op writes the one its field d names? (pcmp?str?: no, ECX or XMM0)
GPUCC_VEC_HD inline bool vec_names_d(uint32_t aux) { return VX_FORM(vec_insn_info(VX_AUX_INSN(aux))) < VF_FLG; }
GPUCC_VEC_HD inline bool vec_sets_flags(uint32_t aux) { return (VX_FLAGS(vec_insn_info(VX_AUX_INSN(aux))) & VXF_EFL) != 0u; }

// A move of a whole vector between a register and memory, without alignment
GPUCC_VEC_HD inline bool vec_is_plain_move(uint32_t aux) { const uint32_t k = VX_AUX_INSN(aux); return k >= VI_VMOVUPS_LD && k <= VI_VMOVDQU_ST; }
// A load of a constant the compiler has put into .rodata: the immediate byte, which such a move does not have, is 1 (gpu_cg_mm.cuh)
GPUCC_VEC_HD inline bool vec_is_const_load(uint32_t aux) { return (aux & (VX_MEM | VX_STORE | 0x10000u)) == (VX_MEM | 0x10000u) && vec_is_plain_move(aux); }

// Bytes of memory a move reads or writes, 0 for other ops with a memory operand
GPUCC_VEC_HD inline uint32_t vec_move_bytes(uint32_t aux) {
    const uint32_t full = 16u << VX_AUX_L(aux);
    switch (VX_AUX_INSN(aux)) {
        case VI_VMOVUPS_LD: case VI_VMOVUPS_ST: case VI_VMOVUPD_LD: case VI_VMOVUPD_ST: case VI_VMOVDQU_LD: case VI_VMOVDQU_ST: case VI_VMOVAPS:
        case VI_VMOVNTDQ: case VI_VMOVNTPS: case VI_VMOVNTPD: case VI_VMOVNTDQA: case VI_VLDDQU: return full;
        case VI_VMOVQ_LD: case VI_VMOVQ_ST: case VI_VMOVSD_LD: case VI_VMOVSD_ST: case VI_VMOVLPD_LD: case VI_VMOVHPD_LD: case VI_VMOVLPS_ST: case VI_VMOVHPS_ST: return 8u;
        case VI_VMOVD_LD: case VI_VMOVD_ST: case VI_VMOVSS_LD: case VI_VMOVSS_ST: return 4u;
        default: return 0u;
    }
}
// The same for all ops with a memory operand, at most the width of the vector
GPUCC_VEC_HD inline uint32_t vec_mem_bytes(uint32_t aux) { const uint32_t w = vec_move_bytes(aux); return w ? w : 16u << VX_AUX_L(aux); }

// Has the op an encoding of SSE? (Otherwise it is VEX even where the target has no AVX: a program asks for it behind a test of the processor.)
GPUCC_VEC_HD inline bool vec_has_sse(uint32_t aux, uint32_t in) {
    const uint32_t form = VX_FORM(in);
    if (VX_AUX_L(aux) || (form >= VF_GGG && form <= VF_GDG)) return false;
    if (VX_FLAGS(in) & VXF_FMA) return false;
    if ((VX_FLAGS(in) & VXF_IS4) && form != VF_RVM) return false;
    switch (VX_AUX_INSN(aux)) {
        case VI_VBROADCASTSS: case VI_VBROADCASTSD: case VI_VEXTRACTF128: case VI_VEXTRACTI128: case VI_VPSLLVD: case VI_VPSRLVD: case VI_VPSRAVD: case VI_VPSLLVQ: case VI_VPSRLVQ:
        case VI_VPBROADCASTB: case VI_VPBROADCASTW: case VI_VPBROADCASTD: case VI_VPBROADCASTQ: case VI_VPBLENDD: case VI_VCVTPH2PS: case VI_VCVTPS2PH:
        case VI_VPERMILPS_I: case VI_VPERMILPD_I: case VI_VPERMILPS: case VI_VPERMILPD: case VI_VTESTPS: case VI_VTESTPD:
        case VI_VMASKMOVPS_LD: case VI_VMASKMOVPD_LD: case VI_VPMASKMOVD_LD: case VI_VPMASKMOVQ_LD: return false;
        case VI_VCMPPS: case VI_VCMPPD: case VI_VCMPSS: case VI_VCMPSD: return VX_AUX_IMM(aux) < 8u;
        case VI_VMOVAPS: return false;        // (_mm256_zext*: the upper half becomes zero)
        default: return true;
    }
}

// Every operand of the op (r1 = d, r2 = base) that is general register (xm: XMM register) a becomes b; uses: only those that are read and not written
GPUCC_VEC_HD inline void vec_rename(uint8_t& d, uint8_t& base, uint32_t& aux, uint32_t a, uint32_t b, bool xm, bool uses) {
    const uint32_t in = vec_insn_info(VX_AUX_INSN(aux)), form = VX_FORM(in);
    const bool mem = (aux & VX_MEM) != 0u;
    auto s1 = [&]() { if (VX_AUX_S1(aux) == a) aux = (aux & ~(15u << 8)) | (b << 8); };
    auto s2 = [&]() { if (VX_AUX_S2(aux) == a) aux = (aux & ~(15u << 24)) | (b << 24); };
    if (xm) {
        const bool dx = form == VF_RVM || form == VF_RM || form == VF_VMI || form == VF_GX || form == VF_RVG || (form == VF_MR && !mem);
        if (!uses && dx && d == a) d = (uint8_t)b;
        if (form == VF_RVM || form == VF_MR || form == VF_XG || form == VF_RVG || form >= VF_FLG || (form == VF_VMI && !mem)) s1();
        if (((form == VF_RVM || form == VF_RM) && !mem) || form == VF_GR || form >= VF_FLG) s2();
        // (without AVX the mask of a blend is always XMM0: vec_encode_sse)
        if ((VX_FLAGS(in) & VXF_IS4) && (!(aux & VX_LEGACY) || !vec_has_sse(aux, in)) && ((VX_AUX_IMM(aux) >> 4) & 15u) == a) aux = (aux & ~(15u << 20)) | (b << 20);
    } else {
        const bool gp = form >= VF_GGG && form <= VF_GDG;
        if (!uses && (form == VF_XG || form == VF_GR || gp) && d == a) d = (uint8_t)b;
        if ((mem || form == VF_GGG) && base == a) base = (uint8_t)b;
        if ((mem && (aux & VX_IDX)) || (!mem && (form == VF_GX || form == VF_RVG || gp))) s2();
    }
}
GPUCC_VEC_HD inline bool vec_is_fma231(uint32_t k) { return k >= VI_VFMADD231PS && k <= VI_VFNMSUB231SD; }
GPUCC_VEC_HD inline bool vec_is_fp_arith(uint32_t k) { return vec_is_fma231(k) || k == VI_VADDPS || k == VI_VMULPS || k == VI_VADDPD || k == VI_VMULPD; }
// Can the second source of the op, a register, be 16 bytes of memory (or the part of them it reads)? comm: may the two sources change places?
GPUCC_VEC_HD inline bool vec_takes_mem(uint32_t aux, bool& comm) {
    const uint32_t k = VX_AUX_INSN(aux), in = vec_insn_info(k), form = VX_FORM(in);
    comm = false;
    if ((aux & VX_MEM) || (form != VF_RVM && form != VF_RM) || ((aux & VX_LEGACY) && !VX_AUX_L(aux) && (VX_FLAGS(in) & VXF_IS4))) return false;
    switch (k) {
        case VI_VMOVHLPS: case VI_VMOVLHPS: case VI_VMOVSS_RR: case VI_VMOVSD_RR: case VI_VINSERTPS:        // (other instructions with an operand in memory)
        case VI_VMOVUPS_LD: case VI_VMOVUPD_LD: case VI_VMOVDQU_LD: case VI_VMOVAPS: case VI_VMOVD_LD: case VI_VMOVQ_LD: case VI_VMOVSS_LD: case VI_VMOVSD_LD:
        case VI_VMOVHPD_LD: case VI_VMOVLPD_LD: case VI_VLDDQU: case VI_VMOVNTDQA:
        case VI_VMASKMOVPS_LD: case VI_VMASKMOVPD_LD: case VI_VPMASKMOVD_LD: case VI_VPMASKMOVQ_LD: return false;
        case VI_VPADDB: case VI_VPADDW: case VI_VPADDD: case VI_VPADDQ: case VI_VPMULLW: case VI_VPMULLD: case VI_VPMULDQ: case VI_VPMULUDQ: case VI_VPMULHW: case VI_VPMULHUW:
        case VI_VPMULHRSW: case VI_VPMADDWD: case VI_VPAND: case VI_VPOR: case VI_VPXOR: case VI_VPCMPEQB: case VI_VPCMPEQW: case VI_VPCMPEQD: case VI_VPCMPEQQ:
        case VI_VPMINSB: case VI_VPMINSW: case VI_VPMINSD: case VI_VPMINUB: case VI_VPMINUW: case VI_VPMINUD: case VI_VPMAXSB: case VI_VPMAXSW: case VI_VPMAXSD:
        case VI_VPMAXUB: case VI_VPMAXUW: case VI_VPMAXUD: case VI_VPADDSB: case VI_VPADDSW: case VI_VPADDUSB: case VI_VPADDUSW: case VI_VPAVGB: case VI_VPAVGW: case VI_VPSADBW:
        case VI_VANDPS: case VI_VORPS: case VI_VXORPS: case VI_VANDPD: case VI_VORPD: case VI_VXORPD: comm = true; return true;
        case VI_VFMADD231PS: case VI_VFMADD231PD: case VI_VFMSUB231PS: case VI_VFMSUB231PD: case VI_VFNMADD231PS: case VI_VFNMADD231PD: case VI_VFNMSUB231PS: case VI_VFNMSUB231PD:
        case VI_VADDPS: case VI_VMULPS: case VI_VADDPD: case VI_VMULPD: comm = true; return true;     // (which NaN comes out of two may differ: as for addsd)
        default: return true;
    }
}

// Bytes the op reads when its last source is in memory (at most; the width of the vector for those not named here)
GPUCC_VEC_HD inline uint32_t vec_src_bytes(uint32_t aux) {
    const uint32_t k = VX_AUX_INSN(aux);
    switch (k) {
        case VI_VPMOVSXBW: case VI_VPMOVSXBD: case VI_VPMOVSXBQ: case VI_VPMOVSXWD: case VI_VPMOVSXWQ: case VI_VPMOVSXDQ:
        case VI_VPMOVZXBW: case VI_VPMOVZXBD: case VI_VPMOVZXBQ: case VI_VPMOVZXWD: case VI_VPMOVZXWQ: case VI_VPMOVZXDQ:
        case VI_VCVTDQ2PD: case VI_VCVTPS2PD: case VI_VCVTPH2PS: case VI_VINSERTF128: case VI_VINSERTI128:
        case VI_VPSLLW_X: case VI_VPSRLW_X: case VI_VPSRAW_X: case VI_VPSLLD_X: case VI_VPSRLD_X: case VI_VPSRAD_X: case VI_VPSLLQ_X: case VI_VPSRLQ_X:
        case VI_VPBROADCASTB: case VI_VPBROADCASTW: case VI_VPBROADCASTD: case VI_VPBROADCASTQ: case VI_VBROADCASTSS: case VI_VBROADCASTSD: return 16u;
        default: return 16u << VX_AUX_L(aux);
    }
}

// ModRM, SIB and displacement of an operand in register rm or at [rm (+ index) + disp]
template <class A>
GPUCC_VEC_HD inline void vec_modrm(A& a, uint32_t reg, uint32_t rm, bool mem, bool idx, int32_t disp, uint32_t aux) {
    const uint32_t s2 = VX_AUX_S2(aux);
    if (!mem) {
        a.emit8((uint8_t)(0xC0u | ((reg & 7u) << 3) | (rm & 7u)));
    } else {
        const uint32_t b3 = rm & 7u;
        const uint32_t mod = (disp == 0 && b3 != 5u) ? 0u : (disp >= -128 && disp <= 127) ? 1u : 2u;
        if (idx) {   // [base + index * 2^scale + disp]: always a SIB byte (the index is never RSP)
            a.emit8((uint8_t)((mod << 6) | ((reg & 7u) << 3) | 4u));
            a.emit8((uint8_t)((VX_AUX_SCALE(aux) << 6) | ((s2 & 7u) << 3) | b3));
        } else {
            a.emit8((uint8_t)((mod << 6) | ((reg & 7u) << 3) | b3));
            if (b3 == 4u) a.emit8(0x24);
        }
        if (mod == 1u) a.emit8((uint8_t)(int8_t)disp);
        else if (mod == 2u) {
            a.emit8((uint8_t)disp); a.emit8((uint8_t)(disp >> 8)); a.emit8((uint8_t)(disp >> 16)); a.emit8((uint8_t)(disp >> 24));
        }
    }
}
// One instruction in the encoding of SSE: [prefix] [REX] 0F [38 / 3A] opcode, reg, rm or memory, [immediate]
template <class A>
GPUCC_VEC_HD inline void vec_sse1(A& a, uint32_t pp, uint32_t map, uint32_t W, uint32_t opc, uint32_t reg, uint32_t rm, bool mem, int32_t disp, uint32_t aux, bool has_imm, bool byte_rm = false) {
    const bool idx = mem && (aux & VX_IDX) != 0u;
    const uint32_t s2 = VX_AUX_S2(aux), X = idx ? (s2 >> 3) & 1u : 0u;
    if (pp) a.emit8(pp == 1u ? 0x66 : pp == 2u ? 0xF3 : 0xF2);
    const uint32_t rex = (W << 3) | (((reg >> 3) & 1u) << 2) | (X << 1) | ((rm >> 3) & 1u);
    if (rex || byte_rm) a.emit8((uint8_t)(0x40u | rex));
    a.emit8(0x0F);
    if (map == 2u) a.emit8(0x38); else if (map == 3u) a.emit8(0x3A);
    a.emit8((uint8_t)opc);
    vec_modrm(a, reg, rm, mem, idx, disp, aux);
    if (has_imm) a.emit8((uint8_t)VX_AUX_IMM(aux));
}
// The same op for a processor without AVX. The result is one of the operands there, and packed operands in memory must be aligned: XMM15, which
// nothing else uses, helps out.
template <class A>
GPUCC_VEC_HD inline void vec_encode_sse(A& a, uint32_t d, uint32_t base, int32_t disp, uint32_t aux, uint32_t in) {
    const uint32_t k = VX_AUX_INSN(aux), form = VX_FORM(in), pp = VX_PP(in), map = VX_MAP(in), W = VX_W(in), opc = VX_OPC(in);
    const bool imm = (VX_FLAGS(in) & VXF_IMM) != 0u;
    uint32_t s1 = VX_AUX_S1(aux), s2 = VX_AUX_S2(aux);
    bool mem = (aux & VX_MEM) != 0u;
    if ((VX_FLAGS(in) & VXF_IS4) && !VX_AUX_L(aux) && !mem && VX_AUX_IMM(aux) == 0u) {      // blendv*: the mask is always XMM0
        vec_sse1(a, 0u, 1u, 0u, 0x28u, 15u, s1, false, 0, 0u, false);
        vec_sse1(a, 1u, 2u, 0u, opc == 0x4Cu ? 0x10u : opc == 0x4Au ? 0x14u : 0x15u, 15u, s2, false, 0, 0u, false);
        vec_sse1(a, 0u, 1u, 0u, 0x28u, d, 15u, false, 0, 0u, false);
        return;
    }
    auto mov = [&](uint32_t to, uint32_t from) { if (to != from) vec_sse1(a, 0u, 1u, 0u, 0x28u, to, from, false, 0, 0u, false); };
    if (mem && (form == VF_RVM || form == VF_RM) && vec_move_bytes(aux) == 0u) {          // (the moves say how much they read)
        const bool scalar = pp >= 2u && map == 1u && opc != 0x5Bu && (opc == 0xC2u || (opc >= 0x51u && opc <= 0x5Fu));     // (0x5B: cvttps2dq)
        if (!scalar) { vec_sse1(a, 0u, 1u, 0u, 0x10u, 15u, base, true, disp, aux, false); mem = false; s2 = 15u; }
    }
    switch (form) {
        case VF_RVM: case VF_RVG:
            if (form == VF_RVM && !mem && s2 == d && s1 != d) { mov(15u, s2); s2 = 15u; }
            mov(d, s1);
            vec_sse1(a, pp, map, W, opc, d, mem ? base : s2, mem, disp, aux, imm); break;
        case VF_RM: case VF_GX: case VF_GR: vec_sse1(a, pp, map, W, opc, d, mem ? base : s2, mem, disp, aux, imm); break;
        case VF_MR: case VF_XG: case VF_FLG: case VF_STRI: case VF_STRM: vec_sse1(a, pp, map, W, opc, s1, mem ? base : form >= VF_FLG ? s2 : d, mem, disp, aux, imm); break;
        case VF_VMI: mov(d, s1); vec_sse1(a, pp, map, W, opc, VX_DIGIT(in), d, false, 0, aux, imm); break;
        default: if (map == 0u) vec_sse1(a, 0u, 1u, 0u, opc, VX_DIGIT(in), base, mem, disp, aux, false); break;       // (vzeroupper: nothing)
    }
}

// Encodes one IR_VEX op. A: anything with emit8(uint8_t).
template <class A>
GPUCC_VEC_HD inline void vec_encode(A& a, uint32_t d, uint32_t base, int32_t disp, uint32_t aux) {
    const uint32_t in = vec_insn_info(VX_AUX_INSN(aux));
    if (!in) { a.emit8(0x0F); a.emit8(0x0B); return; }   // ud2: not an instruction of this table
    const uint32_t s1 = VX_AUX_S1(aux), s2 = VX_AUX_S2(aux), form = VX_FORM(in), fl = VX_FLAGS(in);
    if (fl & VXF_NOVEX) {
        if (VX_DIGIT(in) == 2u) a.emit8(0x66);
        vec_sse1(a, VX_PP(in), VX_MAP(in), VX_W(in), VX_OPC(in), d, s2, false, 0, aux, false, VX_DIGIT(in) == 1u && s2 >= 4u);
        return;
    }
    if ((aux & VX_LEGACY) && vec_has_sse(aux, in)) { vec_encode_sse(a, d, base, disp, aux, in); return; }
    const bool mem = (aux & VX_MEM) != 0u;
    uint32_t reg = 0u, vvvv = 0u, rm = 0u;
    switch (form) {
        case VF_RVM: reg = d; vvvv = s1; rm = mem ? base : s2; break;
        case VF_RM:  reg = d; rm = mem ? base : s2; break;
        case VF_MR:  reg = s1; rm = mem ? base : d; if (fl & VXF_IS4) vvvv = (VX_AUX_IMM(aux) >> 4) & 15u; break;
        case VF_GGG: reg = d; vvvv = base; rm = s2; break;
        case VF_GG:  reg = d; rm = s2; break;
        case VF_GVM: reg = VX_DIGIT(in); vvvv = d; rm = s2; break;
        case VF_FLG: case VF_STRI: case VF_STRM: reg = s1; rm = s2; break;
        case VF_VMI: reg = VX_DIGIT(in); vvvv = d; rm = mem ? base : s1; break;
        case VF_GX:  reg = d; rm = s2; break;
        case VF_XG:  reg = s1; rm = d; break;
        case VF_GR:  reg = d; rm = s2; break;
        case VF_RVG: reg = d; vvvv = s1; rm = s2; break;
        default: reg = VX_DIGIT(in); rm = base; break;
    }
    const bool idx = mem && (aux & VX_IDX) != 0u;
    const uint32_t R = (reg >> 3) & 1u, B = (rm >> 3) & 1u, X = idx ? ((s2 >> 3) & 1u) : 0u;
    const uint32_t W = VX_W(in), L = VX_AUX_L(aux), pp = VX_PP(in), map = VX_MAP(in);
    if (map == 0u) {
        if (B | X) a.emit8((uint8_t)(0x40u | (X << 1) | B));
        a.emit8(0x0F);
    } else if (!B && !X && !W && map == 1u) {
        a.emit8(0xC5);
        a.emit8((uint8_t)(((R ^ 1u) << 7) | ((~vvvv & 15u) << 3) | (L << 2) | pp));
    } else {
        a.emit8(0xC4);
        a.emit8((uint8_t)(((R ^ 1u) << 7) | ((X ^ 1u) << 6) | ((B ^ 1u) << 5) | map));
        a.emit8((uint8_t)((W << 7) | ((~vvvv & 15u) << 3) | (L << 2) | pp));
    }
    a.emit8((uint8_t)VX_OPC(in));
    if (form == VF_NONE && map) return;
    vec_modrm(a, reg, rm, mem, idx, disp, aux);
    if (VX_FLAGS(in) & VXF_IMM) a.emit8((uint8_t)VX_AUX_IMM(aux));
}

#if !defined(__HIP_DEVICE_COMPILE__)
inline const char* vec_insn_name(uint32_t k) {
    switch (k) {
#define X(name, pp, map, w, opc, form, digit, fl) case VI_##name: return #name;
        GPUCC_VEC_INSNS(X)
#undef X
        default: return "?";
    }
}
#endif
