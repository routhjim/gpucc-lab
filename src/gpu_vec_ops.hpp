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
//   aux   = insn | s1 << 8 | L << 12 | mem << 13 | store << 14 | imm8 << 16 | s2 << 24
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
// Flags: VXF_IMM  an imm8 follows;  VXF_FMA  d is read as well as written;
//        VXF_IS4  a fourth register operand, number imm8 >> 4, is read (vblendv*).
// No instruction in the table reads or writes EFLAGS, and none touches memory other than through
// its one memory operand.
// ============================================================
#include <stdint.h>
#if defined(__CUDACC__) || defined(__HIPCC__)
#define GPUCC_VEC_HD __host__ __device__
#else
#define GPUCC_VEC_HD
#endif

enum VecForm : uint8_t { VF_RVM = 0, VF_RM, VF_MR, VF_VMI, VF_GX, VF_XG, VF_NONE, VF_GR };
#define VXF_IMM 1u
#define VXF_FMA 2u
#define VXF_IS4 4u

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
    GPUCC_VEC_FMA3(X, 132, 0x98) GPUCC_VEC_FMA3(X, 213, 0xA8) GPUCC_VEC_FMA3(X, 231, 0xB8)

enum VecInsn : uint8_t {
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
    VI_BCAST = 250,
    VI_OUT   = 251,
    VI_COPY  = 252,
    VI_ISREG = 253
};
// One fused multiply-add: order 0 = 132, 1 = 213, 2 = 231; neg: the product is negated; sub: the addend is.
GPUCC_VEC_HD constexpr uint32_t vec_fma(uint32_t order, bool neg, bool sub, bool scalar, bool dbl) {
    return (uint32_t)VI_VFMADD132PS + order * 16u + (neg ? 8u : 0u) + (sub ? 4u : 0u) + (scalar ? 2u : 0u) + (dbl ? 1u : 0u);
}
static_assert(vec_fma(0, false, true, true, false) == VI_VFMSUB132SS && vec_fma(1, true, false, false, true) == VI_VFNMADD213PD &&
              vec_fma(2, true, true, true, true) == VI_VFNMSUB231SD && VI_COUNT < 250, "vec_fma");
GPUCC_VEC_HD constexpr bool vec_is_fma(uint32_t insn) { return insn >= VI_VFMADD132PS && insn <= VI_VFNMSUB231SD; }
GPUCC_VEC_HD constexpr bool vec_is_fma_scalar(uint32_t insn) { return vec_is_fma(insn) && ((insn - VI_VFMADD132PS) & 2u); }
// element kinds of VI_BCAST / VI_OUT
enum VecKind : uint8_t { VK_F32 = 0, VK_F64, VK_I8, VK_U8, VK_I16, VK_U16, VK_I32, VK_U32, VK_I64, VK_U64 };

// pp | map << 2 | W << 4 | form << 5 | digit << 8 | flags << 11 | opcode << 16;  0 for an unknown instruction
GPUCC_VEC_HD inline uint32_t vec_insn_info(uint32_t k) {
    switch (k) {
#define X(name, pp, map, w, opc, form, digit, fl) \
        case VI_##name: return (uint32_t)(pp) | ((uint32_t)(map) << 2) | ((uint32_t)(w) << 4) | ((uint32_t)(form) << 5) | \
                               ((uint32_t)(digit) << 8) | ((uint32_t)(fl) << 11) | ((uint32_t)(opc) << 16) | 0x80000000u;
        GPUCC_VEC_INSNS(X)
#undef X
        default: return 0u;
    }
}
#define VX_PP(i)    ((i) & 3u)
#define VX_MAP(i)   (((i) >> 2) & 3u)
#define VX_W(i)     (((i) >> 4) & 1u)
#define VX_FORM(i)  (((i) >> 5) & 7u)
#define VX_DIGIT(i) (((i) >> 8) & 7u)
#define VX_FLAGS(i) (((i) >> 11) & 7u)
#define VX_OPC(i)   (((i) >> 16) & 0xFFu)

#define VX_MEM 0x2000u
#define VX_STORE 0x4000u   // set with VX_MEM when the instruction writes its memory operand (form VF_MR)
#define VX_IDX 0x10000000u
#define VX_AUX_SCALE(a) (((a) >> 29) & 3u)
GPUCC_VEC_HD inline uint32_t vec_mk_aux(uint32_t insn, uint32_t l, uint32_t s1, uint32_t s2, uint32_t imm8, bool mem) {
    const bool store = mem && VX_FORM(vec_insn_info(insn)) == VF_MR;
    return (insn & 0xFFu) | ((s1 & 15u) << 8) | ((l & 1u) << 12) | (mem ? VX_MEM : 0u) | (store ? VX_STORE : 0u) |
           ((imm8 & 0xFFu) << 16) | ((s2 & 15u) << 24);
}
#define VX_AUX_INSN(a) ((a) & 0xFFu)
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
        default: break;
    }
    if (fl & VXF_FMA) r.xuse |= 1u << d;
    if (fl & VXF_IS4) r.xuse |= 1u << ((VX_AUX_IMM(aux) >> 4) & 15u);
    return r;
}

// Encodes one IR_VEX op. A: anything with emit8(uint8_t).
template <class A>
GPUCC_VEC_HD inline void vec_encode(A& a, uint32_t d, uint32_t base, int32_t disp, uint32_t aux) {
    const uint32_t in = vec_insn_info(VX_AUX_INSN(aux));
    if (!in) { a.emit8(0x0F); a.emit8(0x0B); return; }   // ud2: not an instruction of this table
    const uint32_t s1 = VX_AUX_S1(aux), s2 = VX_AUX_S2(aux), form = VX_FORM(in);
    const bool mem = (aux & VX_MEM) != 0u;
    uint32_t reg = 0u, vvvv = 0u, rm = 0u;
    switch (form) {
        case VF_RVM: reg = d; vvvv = s1; rm = mem ? base : s2; break;
        case VF_RM:  reg = d; rm = mem ? base : s2; break;
        case VF_MR:  reg = s1; rm = mem ? base : d; break;
        case VF_VMI: reg = VX_DIGIT(in); vvvv = d; rm = mem ? base : s1; break;
        case VF_GX:  reg = d; rm = s2; break;
        case VF_XG:  reg = s1; rm = d; break;
        case VF_GR:  reg = d; rm = s2; break;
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
