#pragma once
#include "x87_ops.hpp"
#include "common.cuh"
#include "gpu_x86_enc.cuh"
#include "gpu_vec_ops.hpp"

// ============================================================
// Architecture D: Compact Typed Micro-Op IR (16 bytes/op)
// + GPU Peephole Optimizer, Compare-Branch Fusion, & Callee-Saved RegAlloc
// + Parallel x86-64 Lowering Kernel
// ============================================================

#define IR_CALL_SELF 1u      // r1 of IR_CALL_SYM: the function calls itself
enum IrOpcode : uint8_t {
    IR_NOP = 0,
    IR_UD2,
    IR_RET,
    IR_LEAVE,
    IR_PUSH,
    IR_POP,
    IR_MOV_RR64,
    IR_MOV_RR32,
    IR_MOV_RI64,
    IR_MOV_RI32,
    IR_MOV_RM64,
    IR_MOV_RM32,
    IR_MOVSXD_RM,
    IR_MOVSX_RM8,
    IR_MOVZX_RM8,
    IR_MOVSX_RM16,
    IR_MOVZX_RM16,
    IR_MOV_MR64,
    IR_MOV_MR32,
    IR_MOV_MR16,
    IR_MOV_MR8,
    IR_MOVSX_RR8,
    IR_MOVZX_RR8,
    IR_MOVSX_RR16,
    IR_MOVZX_RR16,
    IR_MOVSXD_RR,
    IR_LEA,
    IR_LEA_RIP_RELOC,
    IR_MOV_RIP_GOT,
    IR_MOV_SYM_32S,
    IR_ADD_RR64, IR_SUB_RR64, IR_AND_RR64, IR_OR_RR64, IR_XOR_RR64, IR_CMP_RR64, IR_TEST_RR64,
    IR_ADD_RR32, IR_SUB_RR32, IR_AND_RR32, IR_OR_RR32, IR_XOR_RR32, IR_CMP_RR32, IR_TEST_RR32,
    IR_ADD_RI64, IR_OR_RI64,  IR_AND_RI64, IR_SUB_RI64, IR_XOR_RI64, IR_CMP_RI64,
    IR_ADD_RI32, IR_OR_RI32,  IR_AND_RI32, IR_SUB_RI32, IR_XOR_RI32, IR_CMP_RI32,
    IR_IMUL_RR64, IR_IMUL_RR32, IR_IMUL_RRI64,
    IR_CQO, IR_CDQ, IR_IDIV64, IR_DIV64, IR_MUL64, IR_IDIV32, IR_DIV32,
    IR_NEG64, IR_NOT64, IR_NEG32, IR_NOT32,
    IR_SHL_CL64, IR_SHR_CL64, IR_SAR_CL64,
    IR_SHL_CL32, IR_SHR_CL32, IR_SAR_CL32,
    IR_SHL_I64,  IR_SHR_I64,  IR_SAR_I64,
    IR_SETCC,
    IR_JMP,          // target_ir_idx in imm
    IR_JCC,          // r1 = cc, target_ir_idx in imm
    IR_CALL_SYM,     // imm = sym_id; r1 = IR_CALL_SELF: of the function it stands in
    IR_CALL_R64,     // r1 = reg
    IR_REP_MOVSB,
    IR_REP_STOSB,
    IR_BSWAP32, IR_BSWAP64, IR_BSR32, IR_BSR64, IR_BSF32, IR_BSF64, IR_POPCNT32, IR_POPCNT64,
    // SSE2 scalar FP
    IR_MOVSD_RR, IR_MOVSS_RR,
    IR_MOVSD_XM, IR_MOVSD_MX, IR_MOVSS_XM, IR_MOVSS_MX,
    IR_MOVQ_XR,  IR_MOVQ_RX,  IR_MOVD_XR,  IR_MOVD_RX,
    IR_ADDSD, IR_SUBSD, IR_MULSD, IR_DIVSD,
    IR_ADDSS, IR_SUBSS, IR_MULSS, IR_DIVSS,
    IR_UCOMISD, IR_UCOMISS, IR_PXOR_XX,
    IR_CVTSS2SD, IR_CVTSD2SS,
    IR_CVTSI2SD64, IR_CVTSI2SS64, IR_CVTTSD2SI64, IR_CVTTSS2SI64,
    // Frame placeholder (patched with aligned frame size!)
    IR_PROLOGUE_SUB_RSP,
    // Inline assembly & symbolic C labels for asm goto
    IR_ASM_BARRIER,
    IR_INLINE_ASM,   // imm = ((uint64_t)len << 32) | off in env.asm_text
    IR_CLABEL,       // imm = ((uint64_t)len << 32) | off in ts.d_src
    IR_RAW_BYTES,    // r1 = len (1..8), imm = packed LE machine bytes (Tier-1 GPU inline asm!)
    // Added by opt2 (never produced by the code generator):
    IR_LEA_IDX,      // r1 = dst, r2 = base, imm = disp, aux = index operand (see ir_has_idx)
    IR_MOVAPS_XX,    // r1 = dst xmm, r2 = src xmm: whole-register copy
    IR_CMOV64,       // r1 = dst, r2 = src, imm = condition code: 64-bit conditional move
    IR_ROL32_I,      // r1 = reg, r2 = count (1..31): 32-bit rotate left, result zero-extended
    IR_ROL64_I,      // r1 = reg, r2 = count (1..63)
    // Marker, no code: every frame byte below rbp + imm (a negative displacement) belongs to no live
    // object at this point - the frame allocator has nothing allocated there, so no valid pointer into
    // that range exists and its contents are indeterminate. r1 = 1: the function has a backward goto
    // that may keep such an object alive; opt2 then ignores all markers of the function.
    IR_FRAME_KILL,
    // Jump table dispatch of a dense switch: r1 = index register (already checked to be below the
    // number of entries), r2 = scratch register. Code: `lea r2,[rip+table]; movsxd r1,[r2+r1*4];
    // add r1,r2; jmp r1`, and the table follows directly: one IR_JCC with r1 = IR_CC_JTAB per entry
    // (aux = entry number, imm = target IR index), each a 32-bit offset of its target from the start
    // of the table. Being IR_JCCs, the entries are branches for every pass that walks the control
    // flow; the op itself "falls through" into them, so the successors of the dispatch are found
    // without anything knowing about tables. No pass may delete or move an entry.
    IR_JTAB,
    // -fprofile: `add qword [rip + counter], 1`. r2 = REL_DATA, imm = offset of the counter in the TU's
    // .data (operands laid out as for IR_LEA_RIP_RELOC). Overwrites EFLAGS, reads and writes no register
    // and no frame slot; the code generator plants it only where EFLAGS are dead.
    IR_PROF_INC,
    // ---- loop vectoriser (src/gpu_vec_ops.hpp) ----
    IR_VEX,          // one VEX-encoded vector instruction: r1 = d, r2 = memory base, imm = disp, aux = vec_mk_aux()
    // Failed test of a 32-bit pointer (docs/ptr32.md): `ud2`, "P32" and the number of register r1, which holds the
    // pointer, for the message of runtime/gpucc_ptr32.c.
    IR_UD2_P32,
    // Small pointers with an overflow window, imm = the window's shift. Plain operations to every pass, no control flow:
    // the usual case (a value or an address below 2^31) is a test and a jump that is not taken; the rest stands in a
    // stub behind the function (ir_p32_stub). Both overwrite EFLAGS.
    IR_P32_DEC,      // r1: the stored form, zero-extended, becomes the pointer; afterwards ZF says whether it is null
    IR_P32_ENC,      // r1 = the stored form (zero-extended) of the pointer in r2
    // ---- library math in line (try_gen_math_builtin) ----
    IR_SQRTSD, IR_SQRTSS,  // r1 = dst xmm, r2 = src xmm (the upper bits of dst are kept, as for IR_ADDSD)
    // ---- long double (docs/longdouble.md) ----
    IR_X87,          // r1 = X87_*: one operation of the x87 on st(0) and [rcx], [rax], [rdx]. To every pass what `rep movsb` is: it reads and
                     // writes memory anywhere, and is neither moved nor removed nor doubled. Between two of them st(0) may hold a value.
                     // ATOM_*: the atomic operations, fences, pause and rdtsc, for the same reasons.
    // ---- instruction-set extensions of the target (TargetCfg::isa) ----
    // Created only by ir_target_select(), in the lowering kernel, after every optimizer pass: no pass
    // ever meets one (o2_du describes them all the same). The three encoders share ir_emit_target_op().
    IR_SHLX64, IR_SHRX64, IR_SARX64,   // BMI2: r1 = r1 shifted by register r2 (count taken modulo 64); EFLAGS untouched
    IR_SHLX32, IR_SHRX32, IR_SARX32,   //       32-bit, count modulo 32, result zero-extended
    IR_RORX32, IR_RORX64,              // BMI2: r1 = r2 rotated right by imm; EFLAGS untouched
    IR_ANDN32, IR_ANDN64,              // BMI1: r1 = ~r1 & r2
    IR_LZCNT32, IR_LZCNT64,            // r1 = leading zero bits of r2
    IR_TZCNT32, IR_TZCNT64,            // BMI1: r1 = trailing zero bits of r2
    IR_MOVBE_RM32, IR_MOVBE_RM64,      // r1 = byte-swapped load from [r2 + imm (+ index)]
    IR_RORX_RM32, IR_RORX_RM64,        // BMI2: r1 = load from [r2 + low half of imm (+ index)] rotated right by bits 32..39 of imm
    // ---- combiner (src/gpu_ir_opt2k.cuh): operations with a memory operand ----
    // Only opt2's last stage creates them. r1 = register operand, r2 = base, imm = displacement,
    // aux = index (ir_has_idx), flag bits 4-5 = segment prefix: the layout of a load.
    // The order within each group is fixed (ir_k_encode computes the machine opcode from it).
    IR_ADD_RM64, IR_OR_RM64, IR_AND_RM64, IR_SUB_RM64, IR_XOR_RM64, IR_CMP_RM64,   // op r1,[m]
    IR_ADD_RM32, IR_OR_RM32, IR_AND_RM32, IR_SUB_RM32, IR_XOR_RM32, IR_CMP_RM32,
    IR_TEST_RM64, IR_TEST_RM32,     // test [m],r1
    IR_IMUL_RM64, IR_IMUL_RM32,     // imul r1,[m]
    IR_CMP_MR64, IR_CMP_MR32,       // cmp [m],r1: the flags of [m] - r1
    IR_CMP_MR16, IR_CMP_MR8,        // the same on 16 and 8 bits       (these two and the next: gpu_ir_latefold.cuh)
    IR_RMW_MR,                      // op [m],r1: read-modify-write; the upper half of imm is ir_rmw_kind()
    IR_ADDSD_XM, IR_MULSD_XM, IR_SUBSD_XM, IR_DIVSD_XM,   // op xmm r1,[m]
    IR_ADDSS_XM, IR_MULSS_XM, IR_SUBSS_XM, IR_DIVSS_XM,
    IR_UCOMISD_XM, IR_UCOMISS_XM,
    // Memory operand and immediate: r2 = base, aux = index, imm = (immediate << 32) | (uint32_t)displacement
    // (ir_k_imm / ir_set_disp). The immediate is 32 bits, sign-extended for the 64-bit forms.
    IR_CMP_MI64, IR_CMP_MI32, IR_CMP_MI16, IR_CMP_MI8,   // cmp [m],imm
    IR_TEST_MI32, IR_TEST_MI8,                           // test [m],imm
    IR_MOV_MI64, IR_MOV_MI32, IR_MOV_MI16, IR_MOV_MI8,   // mov [m],imm
    IR_RMW_MI,                                           // op [m],imm; r1 = ir_rmw_kind()
    // ---- late folding (src/gpu_ir_latefold.cuh), created behind the combiner ----
    IR_LEA32,                            // r1 = low 32 bits of r2 + imm (+ index), zero-extended; operands as for IR_LEA_IDX, index optional
    IR_SHL_I32, IR_SHR_I32, IR_SAR_I32,  // r1 shifted by the constant r2 (1..31), 32-bit
    IR_IMUL_RRI32,                       // r1 = r2 * imm, 32-bit
    IR_BZHI64, IR_BZHI32,                // BMI2: r1 = the low (aux & 15 = register) bits of r2
    // ---- whole-function registers (src/gpu_ir_vreg.cuh) ----
    IR_RESTORE64,                        // r1 = load from [r2 + imm]: the caller's value back into a callee-saved register. Never removable,
                                         // although nothing in the function reads it (IR_LEAVE counts as writing these registers)
    // ---- smallest / largest without a branch (src/gpu_ir_fminmax.cuh), created behind the loop stage ----
    IR_MINSD, IR_MAXSD, IR_MINSS, IR_MAXSS   // r1 = r1 < r2 (> for MAX) ? r1 : r2, so r2 when they are equal or one is a NaN
    ,
    // ---- floating-point constants (src/gpu_ir_fpconst.cuh), created behind late folding ----
    IR_RIPMEM,                           // a load, store or operation with a memory operand at [rip + symbol + disp]: see ir_ripmem_plain
    IR_BLSR64, IR_BLSR32,                // BMI1: r1 = r2 & (r2 - 1) (src/gpu_ir_latefold2.cuh)
    IR_ROT16, IR_ROT32, IR_ROT64,        // r1 rotated by CL to the left (r2 = 0) or right (1); 16 bits: the rest of r1 stays, 32: zero-extended
    IR_CMP8_RI, IR_CMP8_RR,              // the low 8 bits of r1 compared with the constant imm, with those of r2 (src/gpu_ir_cmpjmp.cuh)
    IR_ABSMEM,                           // the same at [symbol + index * 2^scale + disp], in programs that are not position-independent (gpu_ir_ripmem.cuh)
    IR_FPC                               // xmm r1 = xmm r1 <r2: an operation FPC_*> the constant imm, which stands behind the function's code
};
// FPC_FMASD / FPC_FMASS: a fused multiply-add whose operand in memory is the constant; aux = vec_mk_aux(instruction, 0, s1, 0, 0, false).
// The operations of IR_FPC. Up to FPC_UCOMISD the constant is 8 bytes; FPC_ANDPS and FPC_XORPS take 16, the upper 8 of them zero.
enum : uint8_t { FPC_MOVSD = 0, FPC_ADDSD, FPC_SUBSD, FPC_MULSD, FPC_DIVSD, FPC_UCOMISD, FPC_MOVSS, FPC_ADDSS, FPC_SUBSS, FPC_MULSS, FPC_DIVSS, FPC_UCOMISS, FPC_ANDPS, FPC_XORPS, FPC_FMASD, FPC_FMASS, FPC_N };
#define IR_K_FIRST    IR_ADD_RM64
#define IR_K_LAST     IR_RMW_MI
#define IR_K_MI_FIRST IR_CMP_MI64
#define IR_CC_JTAB 0x10u
// Machine code of IR_JTAB (E: any encoder with emit8 / emit32). The index register must not be RSP. RBP and R13 as the scratch
// register need a displacement (an 8-bit 0): without one the same bits mean "no base, 32-bit displacement".
template <class E>
__host__ __device__ inline void ir_emit_jtab(E& e, uint8_t ix, uint8_t sc) {
    const uint32_t jl = 2u + (ix >= 8 ? 1u : 0u), d8 = (sc & 7u) == 5u ? 1u : 0u;
    e.emit8((uint8_t)(0x48u | ((sc >> 3) << 2))); e.emit8(0x8D); e.emit8((uint8_t)(((sc & 7u) << 3) | 5u));
    e.emit32(4u + d8 + 3u + jl);                                                   // lea sc,[rip + table]
    e.emit8((uint8_t)(0x48u | ((ix >> 3) << 2) | ((ix >> 3) << 1) | (sc >> 3))); e.emit8(0x63);
    e.emit8((uint8_t)((d8 << 6) | ((ix & 7u) << 3) | 4u)); e.emit8((uint8_t)(0x80u | ((ix & 7u) << 3) | (sc & 7u)));   // movsxd ix,[sc+ix*4]
    if (d8) e.emit8(0);
    e.emit8((uint8_t)(0x48u | ((sc >> 3) << 2) | (ix >> 3))); e.emit8(0x01);
    e.emit8((uint8_t)(0xC0u | ((sc & 7u) << 3) | (ix & 7u)));                 // add ix,sc
    if (ix >= 8) e.emit8(0x41);
    e.emit8(0xFF); e.emit8((uint8_t)(0xE0u | (ix & 7u)));                     // jmp ix
}

template <class E>
__host__ __device__ inline void ir_emit_ud2_p32(E& e, uint8_t r) {
    e.emit8(0x0F); e.emit8(0x0B); e.emit8('P'); e.emit8('3'); e.emit8('2'); e.emit8(r);
}

struct alignas(16) IrOp {
    uint8_t  op;
    uint8_t  r1;      // dst / base / cc / tkind
    uint8_t  r2;      // src / aux
    uint8_t  flags;   // bit 0 = is_branch_target, bit 1 = IR_FL_PLAIN
    uint32_t aux;     // addend or secondary field
    uint64_t imm;     // imm64, disp32, target IR idx, or sym_id
};

__host__ __device__ constexpr __forceinline__ bool ir_is_asm(uint8_t op) { return op == IR_INLINE_ASM || op == IR_RAW_BYTES || op == IR_ASM_BARRIER; }
__host__ __device__ constexpr __forceinline__ bool ir_asm_known(const IrOp& o) { return (o.r2 & 0xF8u) == IR_ASM_KNOWN; }

// ---- floating-point constants: machine code of IR_FPC ----
__host__ __device__ __forceinline__ uint32_t ir_fpc_size(uint8_t k) { return k <= FPC_UCOMISD || k == FPC_FMASD ? 8u : k <= FPC_UCOMISS || k == FPC_FMASS ? 4u : 16u; }
// The distance to the constant is the last 4 bytes of the instruction; it is filled in when the constant has its place.
template <class E>
__host__ __device__ inline void ir_emit_fpc(E& e, const IrOp& o) {
    if (o.r2 >= FPC_FMASD) {                                   // VEX, 0F38, [rip + 0]
        const uint32_t in = vec_insn_info(VX_AUX_INSN(o.aux));
        e.emit8(0xC4); e.emit8((uint8_t)((o.r1 >= 8 ? 0u : 0x80u) | 0x60u | VX_MAP(in)));
        e.emit8((uint8_t)((VX_W(in) << 7) | ((~VX_AUX_S1(o.aux) & 15u) << 3) | VX_PP(in)));
        e.emit8((uint8_t)VX_OPC(in)); e.emit8((uint8_t)(((o.r1 & 7u) << 3) | 5u));
        for (int i = 0; i < 4; i++) e.emit8(0);
        return;
    }
    const uint8_t k = o.r2, a = k >= FPC_ANDPS ? k : (uint8_t)(k % 6u);
    if (k == FPC_UCOMISD) e.emit8(0x66); else if (k < FPC_UCOMISD) e.emit8(0xF2); else if (k < FPC_UCOMISS) e.emit8(0xF3);
    if (o.r1 >= 8) e.emit8(0x44);
    e.emit8(0x0F);
    e.emit8(a == FPC_ANDPS ? 0x54 : a == FPC_XORPS ? 0x57 : a == 0u ? 0x10 : a == 1u ? 0x58 : a == 2u ? 0x5C : a == 3u ? 0x59 : a == 4u ? 0x5E : 0x2E);
    e.emit8((uint8_t)(((o.r1 & 7u) << 3) | 5u));
    for (int i = 0; i < 4; i++) e.emit8(0);
}
__host__ __device__ __forceinline__ uint32_t ir_fpc_len(const IrOp& o) { return o.r2 >= FPC_FMASD ? 9u : 7u + (o.r1 >= 8 ? 1u : 0u) + (o.r2 < FPC_UCOMISS ? 1u : 0u); }
// The constants of a function: equal ones once, the 16-byte ones first. One lane (or the host) makes the list, in the order of the ops; what does not
// fit into the list any more gets a place of its own behind it.
#define FPC_POOL 32u
struct FpcPool {   // (sizes 16, 8 and 4 are asked for in three rounds, so that nothing is lost between them)
    uint64_t v[FPC_POOL]; uint8_t sz[FPC_POOL]; uint32_t at[FPC_POOL]; uint32_t n = 0u, bytes = 0u;
    __host__ __device__ uint32_t find(uint64_t x, uint32_t s) const { for (uint32_t k = 0u; k < n; k++) if (v[k] == x && sz[k] == s) return k; return FPC_POOL; }
    // place of a constant from the start of the pool
    __host__ __device__ uint32_t place(const IrOp& o) {
        const uint32_t s = ir_fpc_size(o.r2);
        const uint32_t k = find(o.imm, s);
        if (k != FPC_POOL) return at[k];
        bytes = (bytes + s - 1u) & ~(s - 1u);
        const uint32_t r = bytes;
        if (n < FPC_POOL) { v[n] = o.imm; sz[n] = (uint8_t)s; at[n] = r; n++; }
        bytes += s;
        return r;
    }
};

// ---- small pointers: machine code of IR_P32_DEC and IR_P32_ENC ----
__host__ __device__ __forceinline__ bool ir_is_p32(uint8_t op) { return op == IR_P32_DEC || op == IR_P32_ENC; }
// In the function: the jump's 4-byte distance is at offset ir_p32_jcc_at(o) and is filled in when the stub's place is known.
__host__ __device__ __forceinline__ uint32_t ir_p32_jcc_at(const IrOp& o) { return o.op == IR_P32_DEC ? (o.r1 >= 8 ? 5u : 4u) : 9u; }
template <class E>
__host__ __device__ inline void ir_emit_p32(E& e, const IrOp& o) {
    const uint8_t d = o.r1, s = o.r2;
    if (o.op == IR_P32_DEC) {
        if (d >= 8) e.emit8(0x45);
        e.emit8(0x85); e.emit8((uint8_t)(0xC0u | ((d & 7u) << 3) | (d & 7u)));                       // test d32,d32
        e.emit8(0x0F); e.emit8(0x88);                                                                // js stub
        for (int k = 0; k < 4; k++) e.emit8(0);
        return;
    }
    e.emit8((uint8_t)(0x48u | (s >> 3))); e.emit8(0x81); e.emit8((uint8_t)(0xF8u | (s & 7u)));       // cmp s,0x7fffffff
    e.emit8(0xFF); e.emit8(0xFF); e.emit8(0xFF); e.emit8(0x7F);
    e.emit8(0x0F); e.emit8(0x87);                                                                    // ja stub
    for (int k = 0; k < 4; k++) e.emit8(0);
    if (d != s) {
        if ((d | s) >= 8) e.emit8((uint8_t)(0x40u | ((s >> 3) << 2) | (d >> 3)));
        e.emit8(0x89); e.emit8((uint8_t)(0xC0u | ((s & 7u) << 3) | (d & 7u)));                       // mov d32,s32
    }
}
// The stub: its bytes, and where the distances back to the op's end stand in it.
struct P32Stub { uint8_t b[96]; uint32_t n = 0u, nb = 0u; uint8_t back[3];
    __host__ __device__ void u8(uint32_t x) { b[n++] = (uint8_t)x; }
    __host__ __device__ void u32(uint32_t x) { for (int k = 0; k < 4; k++) u8(x >> (8 * k)); }
    __host__ __device__ void leave(int cc) { if (cc < 0) u8(0xE9); else { u8(0x0F); u8(0x80u | (uint32_t)cc); } back[nb++] = (uint8_t)n; u32(0u); }
};
__host__ __device__ inline void ir_p32_stub(const IrOp& o, P32Stub& t) {
    const uint32_t d = o.r1, s = o.r2, sh = (uint32_t)o.imm & 31u, db = d >> 3, d7 = d & 7u, sb = s >> 3, s7 = s & 7u;
    if (o.op == IR_P32_DEC) {
        if (db) t.u8(0x41);
        t.u8(0x81); t.u8(0xF8u | d7); t.u32(GPUCC_P32_TAB);                     // cmp d32,TAB
        t.u8(0x73); t.u8(9);                                                    // jae table
        t.u8(0x48u | db); t.u8(0xC1); t.u8(0xE0u | d7); t.u8(sh);               // shl d,sh
        t.leave(-1);
        t.u8(0x48u | db); t.u8(0xC1); t.u8(0xE0u | d7); t.u8(3);                // table: shl d,3 (ZF = 0 on both ways)
        t.u8(0x48u | db | (db << 2)); t.u8(0x8B);                               // mov d,[d]
        if (d7 == 4u) { t.u8((d7 << 3) | 4u); t.u8(0x24); } else if (d7 == 5u) { t.u8(0x40u | (d7 << 3) | d7); t.u8(0); } else t.u8((d7 << 3) | d7);
        t.leave(-1);
        return;
    }
    uint32_t j1 = 0u, j2 = 0u;
    if (d != s) {                                                               // in the window, on a unit?
        t.u8(0x48u | (sb << 2) | db); t.u8(0x89); t.u8(0xC0u | (s7 << 3) | d7); // mov d,s
        t.u8(0x48u | db); t.u8(0xC1); t.u8(0xE8u | d7); t.u8(31u + sh);         // shr d,31+sh
        if (db) t.u8(0x41);
        t.u8(0x83); t.u8(0xF8u | d7); t.u8(1);                                  // cmp d32,1
        t.u8(0x75); j1 = t.n; t.u8(0);                                          // jne other
        if (sb) t.u8(0x41);
        t.u8(0xF7); t.u8(0xC0u | s7); t.u32((1u << sh) - 1u);                   // test s32,unit-1
        t.u8(0x75); j2 = t.n; t.u8(0);                                          // jne other
        t.u8(0x48u | (sb << 2) | db); t.u8(0x89); t.u8(0xC0u | (s7 << 3) | d7); // mov d,s
        t.u8(0x48u | db); t.u8(0xC1); t.u8(0xE8u | d7); t.u8(sh);               // shr d,sh
        if (db) t.u8(0x41);
        t.u8(0x81); t.u8(0xF8u | d7); t.u32(GPUCC_P32_TAB);                     // cmp d32,TAB
        t.leave(2);                                                             // jb back
        t.b[j1] = (uint8_t)(t.n - j1 - 1u); t.b[j2] = (uint8_t)(t.n - j2 - 1u);
    }
    t.u8(0x48); t.u8(0x8D); t.u8(0x64); t.u8(0x24); t.u8(0x80);                 // other: lea rsp,[rsp-128]   (the red zone)
    t.u8(0x6A); t.u8(s | (d << 4));                                             // push the register numbers
    t.u8(0xFF); t.u8(0x14); t.u8(0x25); t.u32(GPUCC_P32_ENC);                   // call [GPUCC_P32_ENC]
    t.u8(0x48); t.u8(0x8D); t.u8(0xA4); t.u8(0x24); t.u32(136u);                // lea rsp,[rsp+136]
    t.leave(-1);
}

// IrOp::flags bit 1, on a load or store through a pointer: an ordinary access of a non-volatile lvalue
// (it had an access class in its fact word, docs/facts.md). It says less than the fact word and lives
// longer: the word stays with the index and is dropped when ops start to move, the bit moves with the
// op. Without it an access may be volatile: it may move or become a memory operand, but it happens
// exactly as often as in the source, at its width, and in order with every other such access.
// r2 of a call or return: YMM registers hold arguments or the result; a vzeroupper goes in front of the instruction (o2vz_stage)
#define IR_YMM_LIVE 1u
#define IR_YMM_CLEAR 2u
#define IR_FL_PLAIN 0x02u
// Bit 32 of `imm` in IR_LEA_RIP_RELOC / IR_MOV_RIP_GOT (the symbol is in the lower half): another symbol may name the same storage.
#define IR_SYM_SHARED (1ull << 32)
// Bit 33 of it in IR_LEA_RIP_RELOC: every reader has become an IR_RIPMEM, the op makes no code (gpu_ir_ripmem.cuh).
#define IR_SYM_FOLDED (1ull << 33)
#define IR_FL_INV   0x40u   // on a load, between o2i_stage and the end of the loop stage only (gpu_ir_invload.cuh)
// IrOp::flags bit 2, on a floating-point load or store of a frame slot: the slot stays in memory (some
// `lea` covered it before the optimizer ran: a volatile local, or one whose address is taken). Set by
// opt_regalloc_warp, read by o2_xslot_stage. (On other ops the bit is scratch of opt_regalloc_warp.)
#define IR_FL_NOREG 0x04u

// Indexed memory operands. opt2 may give a load, store or IR_LEA_IDX the address
// [base + index * 2^scale + disp] by setting aux = IR_IDX_MAGIC | (scale << 8) | index register.
// The code generator leaves aux = 0 on those ops, and index never is RSP.
#define IR_IDX_MAGIC 0x49440000u
__host__ __device__ constexpr __forceinline__ bool ir_is_mem_op(uint8_t op) {
    switch (op) {
        case IR_MOV_RM64: case IR_MOV_RM32: case IR_MOVSXD_RM:
        case IR_MOVSX_RM8: case IR_MOVZX_RM8: case IR_MOVSX_RM16: case IR_MOVZX_RM16:
        case IR_MOV_MR64: case IR_MOV_MR32: case IR_MOV_MR16: case IR_MOV_MR8:
        case IR_MOVSD_XM: case IR_MOVSD_MX: case IR_MOVSS_XM: case IR_MOVSS_MX:
        case IR_RESTORE64: case IR_LEA_IDX: case IR_LEA32: case IR_MOVBE_RM32: case IR_MOVBE_RM64: case IR_RORX_RM32: case IR_RORX_RM64:
            return true;
        default: return op >= IR_K_FIRST && op <= IR_K_LAST;   // the combiner's memory-operand ops
    }
}
__host__ __device__ constexpr __forceinline__ bool ir_has_idx(const IrOp& o) {
    return (o.aux & 0xFFFF0000u) == IR_IDX_MAGIC && ir_is_mem_op(o.op);
}
__host__ __device__ constexpr __forceinline__ uint8_t  ir_idx_reg(const IrOp& o)   { return (uint8_t)(o.aux & 15u); }
__host__ __device__ __forceinline__ uint8_t  ir_idx_scale(const IrOp& o) { return (uint8_t)((o.aux >> 8) & 3u); }
__host__ __device__ __forceinline__ uint32_t ir_mk_idx(uint8_t idx, uint8_t scale) {
    return IR_IDX_MAGIC | ((uint32_t)(scale & 3u) << 8) | (uint32_t)(idx & 15u);
}

// Machine code of the target-extension ops. E: an encoder with emit8, rex, modrm and emit_mem_disp
// (X64Asm on the device, HostX64Enc on the host). Returns false for any other op.
template <class E>
__host__ __device__ inline void ir_emit_vex_gpr(E& e, uint8_t map, uint8_t pp, bool w, uint8_t opc, uint8_t reg, uint8_t vvvv, uint8_t rm) {
    e.emit8(0xC4);
    e.emit8((uint8_t)((((reg >> 3) & 1u) ? 0u : 0x80u) | 0x40u | (((rm >> 3) & 1u) ? 0u : 0x20u) | map));
    e.emit8((uint8_t)((w ? 0x80u : 0u) | ((~(uint32_t)vvvv & 15u) << 3) | pp));
    e.emit8(opc);
    e.emit8((uint8_t)(0xC0u | ((reg & 7u) << 3) | (rm & 7u)));
}
template <class E>
__host__ __device__ inline bool ir_emit_target_op(E& e, const IrOp& o) {
    switch (o.op) {
        case IR_SHLX64: case IR_SHLX32: ir_emit_vex_gpr(e, 2, 1, o.op == IR_SHLX64, 0xF7, o.r1, o.r2, o.r1); return true;
        case IR_SARX64: case IR_SARX32: ir_emit_vex_gpr(e, 2, 2, o.op == IR_SARX64, 0xF7, o.r1, o.r2, o.r1); return true;
        case IR_SHRX64: case IR_SHRX32: ir_emit_vex_gpr(e, 2, 3, o.op == IR_SHRX64, 0xF7, o.r1, o.r2, o.r1); return true;
        case IR_RORX64: case IR_RORX32:
            ir_emit_vex_gpr(e, 3, 3, o.op == IR_RORX64, 0xF0, o.r1, 0, o.r2); e.emit8((uint8_t)o.imm); return true;
        case IR_ANDN64: case IR_ANDN32: ir_emit_vex_gpr(e, 2, 0, o.op == IR_ANDN64, 0xF2, o.r1, o.r1, o.r2); return true;
        case IR_LZCNT64: case IR_LZCNT32:
            e.emit8(0xF3); e.rex(o.op == IR_LZCNT64, o.r1, 0, o.r2); e.emit8(0x0F); e.emit8(0xBD); e.modrm(3, o.r1, o.r2); return true;
        case IR_TZCNT64: case IR_TZCNT32:
            e.emit8(0xF3); e.rex(o.op == IR_TZCNT64, o.r1, 0, o.r2); e.emit8(0x0F); e.emit8(0xBC); e.modrm(3, o.r1, o.r2); return true;
        case IR_MOVBE_RM64: case IR_MOVBE_RM32:   // the caller has set the index register, if any
            e.rex(o.op == IR_MOVBE_RM64, o.r1, 0, o.r2); e.emit8(0x0F); e.emit8(0x38); e.emit8(0xF0);
            e.emit_mem_disp(o.r1, o.r2, (int32_t)(int64_t)o.imm); return true;
        case IR_LEA32: e.rex(false, o.r1, 0, o.r2); e.emit8(0x8D); e.emit_mem_disp(o.r1, o.r2, (int32_t)(int64_t)o.imm); return true;
        case IR_SHL_I32: case IR_SHR_I32: case IR_SAR_I32: {
            const uint8_t ext = (o.op == IR_SHL_I32) ? 4 : (o.op == IR_SHR_I32) ? 5 : 7;
            e.rex(false, 0, 0, o.r1); e.emit8(0xC1); e.modrm(3, ext, o.r1); e.emit8((uint8_t)(o.r2 & 31u)); return true;
        }
        case IR_IMUL_RRI32: {
            const int32_t v = (int32_t)(uint32_t)o.imm;
            const bool s8 = v >= -128 && v <= 127;
            e.rex(false, o.r1, 0, o.r2); e.emit8(s8 ? 0x6B : 0x69); e.modrm(3, o.r1, o.r2);
            for (int k = 0; k < (s8 ? 1 : 4); k++) e.emit8((uint8_t)((uint32_t)v >> (8 * k)));
            return true;
        }
        case IR_BZHI64: case IR_BZHI32: ir_emit_vex_gpr(e, 2, 0, o.op == IR_BZHI64, 0xF5, o.r1, (uint8_t)(o.aux & 15u), o.r2); return true;
        case IR_ROT16: e.emit8(0x66); // fall through
        case IR_ROT32: case IR_ROT64: e.rex(o.op == IR_ROT64, 0, 0, o.r1); e.emit8(0xD3); e.modrm(3, (uint8_t)(o.r2 & 1u), o.r1); return true;
        case IR_BLSR64: case IR_BLSR32: ir_emit_vex_gpr(e, 2, 0, o.op == IR_BLSR64, 0xF3, 1, o.r1, o.r2); return true;
        case IR_CMP8_RI: case IR_CMP8_RR: {
            const bool zero = o.op == IR_CMP8_RI && (uint8_t)o.imm == 0u; const uint8_t r = o.op == IR_CMP8_RR ? o.r2 : zero ? o.r1 : (uint8_t)0;
            const uint8_t x = (uint8_t)((r >= 8u ? 4u : 0u) | (o.r1 >= 8u ? 1u : 0u));
            if (x || r >= 4u || o.r1 >= 4u) e.emit8((uint8_t)(0x40u | x));        // (without it 4 to 7 are ah to bh)
            e.emit8(zero ? 0x84 : o.op == IR_CMP8_RR ? 0x38 : 0x80); e.modrm(3, zero || o.op == IR_CMP8_RR ? r : (uint8_t)7, o.r1);
            if (!zero && o.op == IR_CMP8_RI) e.emit8((uint8_t)o.imm);
            return true;
        }
        case IR_RORX_RM64: case IR_RORX_RM32: {   // VEX.LZ.F2.0F3A F0 /r ib with a memory operand
            const uint8_t ix = (e.idx_reg != 0xFFu) ? e.idx_reg : (uint8_t)0;
            e.emit8(0xC4);
            e.emit8((uint8_t)((((o.r1 >> 3) & 1u) ? 0u : 0x80u) | (((ix >> 3) & 1u) ? 0u : 0x40u) | (((o.r2 >> 3) & 1u) ? 0u : 0x20u) | 3u));
            e.emit8((uint8_t)(((o.op == IR_RORX_RM64) ? 0x80u : 0u) | 0x78u | 3u));
            e.emit8(0xF0);
            e.emit_mem_disp(o.r1, o.r2, (int32_t)(uint32_t)o.imm);
            e.emit8((uint8_t)(o.imm >> 32)); return true;
        }
        default: return false;
    }
}
// cgfix: unlikely code out of the fall-through path.
// A forward IR_JMP or IR_JCC whose `aux` is IR_COLD_MAGIC | <its own target> says: the ops between me
// and my target are an arm that __builtin_expect calls unlikely. Nothing about the IR changes: read in
// order it means what it meant without the mark, and every pass and every emitter may ignore it. The
// GPU lowering (lower_x86_warp) places such a region behind the rest of the function:
//     jcc  E; <region>; E:        ->   j!cc R; E: ...  ret;   R: <region>; jmp E
//     jmp  E; <region>; E:        ->   E: ...  ret;           R: <region>; jmp E      (the jmp is dropped)
// This is a permutation of the layout, correct for any region whatever it contains: the only way in by
// falling through is from the marked jump, the only way out by falling through is into E, and both
// become jumps. A pass that retargets the jump changes `imm` and not `aux`, and the mark is void.
#define IR_COLD_MAGIC 0xC0000000u
// `aux` of a jump that goes backward only because its block has moved (gpu_ir_blockorder.cuh): its target is no loop head.
#define IR_NO_HEAD 0x4E480000u
__host__ __device__ inline uint8_t ir_odds_inv(uint8_t r2) { return (uint8_t)(0u - r2); }
__host__ __device__ inline bool ir_cold_mark(const IrOp* ops, uint32_t n, uint32_t i, uint32_t& e) {
    const IrOp& o = ops[i];
    if ((o.aux & 0xC0000000u) != IR_COLD_MAGIC) return false;
    if (!(o.op == IR_JMP || (o.op == IR_JCC && o.r1 <= 15u)) || (o.flags & 0x30u)) return false;
    e = (uint32_t)o.imm;
    if ((o.aux & 0x3FFFFFFFu) != e || o.imm != (uint64_t)e || e <= i + 1u || e >= n) return false;
    bool any = false;
    for (uint32_t k = i + 1u; k < e; k++) {
        const uint8_t op = ops[k].op;
        if (op == IR_NOP || op == IR_FRAME_KILL) continue;
        // (ops whose place in the function means something to someone else stay where they are)
        if (op == IR_PROLOGUE_SUB_RSP || op == IR_INLINE_ASM || op == IR_ASM_BARRIER || op == IR_RAW_BYTES || op == IR_CLABEL) return false;
        any = true;
    }
    return any;
}

// ---- the combiner's memory-operand ops (IR_K_FIRST .. IR_K_LAST) ----
__host__ __device__ __forceinline__ bool ir_is_k(uint8_t op)    { return op >= IR_K_FIRST && op <= IR_K_LAST; }
__host__ __device__ __forceinline__ bool ir_is_k_mi(uint8_t op) { return op >= IR_K_MI_FIRST && op <= IR_K_LAST; }
__host__ __device__ __forceinline__ bool ir_k_r1_gpr(uint8_t op) { return op >= IR_K_FIRST && op <= IR_RMW_MR; }   // r1 is a general register that the op reads
__host__ __device__ __forceinline__ int32_t ir_k_imm(const IrOp& o) { return (int32_t)(uint32_t)(o.imm >> 32); }
__host__ __device__ __forceinline__ uint64_t ir_k_mk_imm(int32_t imm, int32_t disp) {
    return ((uint64_t)(uint32_t)imm << 32) | (uint64_t)(uint32_t)disp;
}
// What a read-modify-write op does: bits 0-2 the operation as x86 numbers it (0 add, 1 or, 4 and, 5 sub,
// 6 xor), bits 4-5 log2 of the width in bytes.
__host__ __device__ __forceinline__ uint32_t ir_rmw_kind(uint32_t ext, uint32_t wl) { return ext | (wl << 4); }
// The `imm` field of memory op `o` with the displacement replaced by d (a memory-immediate op keeps
// its immediate in the upper half, IR_RMW_MR its kind; every other memory op holds the sign-extended displacement).
__host__ __device__ __forceinline__ uint64_t ir_set_disp(const IrOp& o, int64_t d) {
    return (ir_is_k_mi(o.op) || o.op == IR_RMW_MR) ? ((o.imm & 0xFFFFFFFF00000000ull) | (uint64_t)(uint32_t)(int32_t)d) : (uint64_t)d;
}
// Machine code of one of them. E: anything with emit8(uint8_t); the index operand is read from the op
// itself (an encoder with a pending index for the "next memory operand" must drop it).
// IR_RIPMEM (gpu_ir_ripmem.cuh): r2 = the op it was, r1 = its register operand (or what stands in r1 of an op with an immediate), low half of imm = the symbol,
// high half = the immediate, aux = displacement (28 bits, signed) | the register that holds the symbol's address if its lea is emitted << 28.
// This gives the op back as it was, with that register as base.
__host__ __device__ __forceinline__ int32_t ir_ripmem_disp(const IrOp& o) { return (int32_t)(o.aux << 4) >> 4; }
// IR_ABSMEM: as IR_RIPMEM, but aux = displacement (20 bits, signed) | index register << 20 | scale << 24 | address register << 28. The symbol's address is
// the 32-bit displacement (R_X86_64_32S). Scale 0: the index is encoded as the base, which is a byte shorter.
__host__ __device__ __forceinline__ int32_t ir_absmem_disp(const IrOp& o) { return (int32_t)(o.aux << 12) >> 12; }
__host__ __device__ __forceinline__ IrOp ir_ripmem_plain(const IrOp& o) {
    if (o.op != IR_RIPMEM && o.op != IR_ABSMEM) return o;
    const bool ab = o.op == IR_ABSMEM;
    const uint8_t op = o.r2, b = (uint8_t)(o.aux >> 28);
    const bool st = op == IR_MOV_MR64 || op == IR_MOV_MR32 || op == IR_MOV_MR16 || op == IR_MOV_MR8 || op == IR_MOVSD_MX || op == IR_MOVSS_MX;
    const uint64_t d = (uint64_t)(int64_t)(ab ? ir_absmem_disp(o) : ir_ripmem_disp(o));
    return IrOp{op, st ? b : o.r1, st ? o.r1 : b, o.flags, ab ? ir_mk_idx((uint8_t)((o.aux >> 20) & 15u), (o.aux >> 24) & 3u) : 0u, ir_is_k(op) ? ((o.imm & 0xFFFFFFFF00000000ull) | (uint32_t)d) : d};
}
// at: 1 = [rip + 0] in place of the base, 2 = [index * 2^scale + 0], or [base + 0] without an index, with 4 bytes of displacement; returns the number of bytes behind the displacement
template <class E>
__host__ __device__ inline uint32_t ir_k_encode(E& e, const IrOp& o, uint32_t at = 0u) {
    const uint8_t op = o.op, base = o.r2;
    const bool idx = (o.aux & 0xFFFF0000u) == IR_IDX_MAGIC;
    const uint8_t ix = (uint8_t)(o.aux & 15u), sc = (uint8_t)((o.aux >> 8) & 3u);
    const int32_t disp = (int32_t)(uint32_t)o.imm;
    uint8_t reg = o.r1, pfx = 0u, b0 = 0u, b1 = 0u, immw = 0u;   // pfx: mandatory prefix, b0: 0x0F escape or 0, b1: opcode
    bool w = false, opsz = false, two = false, r8 = false;   // r8: reg is a byte register
    int32_t imm = 0;
    if (op <= IR_CMP_RM32) {
        static const uint8_t EXT[6] = {0u, 1u, 4u, 5u, 6u, 7u};
        const uint8_t k = (uint8_t)(op - IR_ADD_RM64);
        w = k < 6u; b1 = (uint8_t)(0x03u + 8u * EXT[k % 6u]);
    } else if (op == IR_TEST_RM64 || op == IR_TEST_RM32) { w = (op == IR_TEST_RM64); b1 = 0x85u; }
    else if (op == IR_IMUL_RM64 || op == IR_IMUL_RM32) { w = (op == IR_IMUL_RM64); two = true; b1 = 0xAFu; }
    else if (op == IR_CMP_MR64 || op == IR_CMP_MR32) { w = (op == IR_CMP_MR64); b1 = 0x39u; }
    else if (op == IR_CMP_MR16) { opsz = true; b1 = 0x39u; }
    else if (op == IR_CMP_MR8) { r8 = true; b1 = 0x38u; }
    else if (op == IR_RMW_MR) {
        const uint32_t k = (uint32_t)(o.imm >> 32), wl = (k >> 4) & 3u;
        w = wl == 3u; opsz = wl == 1u; r8 = wl == 0u; b1 = (uint8_t)(8u * (k & 7u) + (wl ? 1u : 0u));
    }
    else if (op <= IR_UCOMISS_XM) {
        static const uint8_t SOP[4] = {0x58u, 0x59u, 0x5Cu, 0x5Eu};
        two = true;
        if (op == IR_UCOMISD_XM) { pfx = 0x66u; b1 = 0x2Eu; }
        else if (op == IR_UCOMISS_XM) { b1 = 0x2Eu; }
        else { const uint8_t k = (uint8_t)(op - IR_ADDSD_XM); pfx = (k < 4u) ? 0xF2u : 0xF3u; b1 = SOP[k & 3u]; }
    } else {
        imm = (int32_t)(uint32_t)(o.imm >> 32);
        const bool s8 = (imm >= -128 && imm <= 127);
        switch (op) {
            case IR_CMP_MI64: w = true;   // fall through
            case IR_CMP_MI32: reg = 7u; b1 = s8 ? 0x83u : 0x81u; immw = s8 ? 1u : 4u; break;
            case IR_CMP_MI16: reg = 7u; opsz = true; b1 = s8 ? 0x83u : 0x81u; immw = s8 ? 1u : 2u; break;
            case IR_CMP_MI8:  reg = 7u; b1 = 0x80u; immw = 1u; break;
            case IR_TEST_MI32: reg = 0u; b1 = 0xF7u; immw = 4u; break;
            case IR_TEST_MI8:  reg = 0u; b1 = 0xF6u; immw = 1u; break;
            case IR_MOV_MI64: w = true;   // fall through
            case IR_MOV_MI32: reg = 0u; b1 = 0xC7u; immw = 4u; break;
            case IR_MOV_MI16: reg = 0u; opsz = true; b1 = 0xC7u; immw = 2u; break;
            case IR_RMW_MI: {
                const uint32_t wl = (o.r1 >> 4) & 3u;
                reg = o.r1 & 7u; w = wl == 3u; opsz = wl == 1u;
                b1 = wl == 0u ? 0x80u : s8 ? 0x83u : 0x81u; immw = (wl == 0u || s8) ? 1u : (wl == 1u ? 2u : 4u); break;
            }
            default:          reg = 0u; b1 = 0xC6u; immw = 1u; break;   // IR_MOV_MI8
        }
    }
    if (two) b0 = 0x0Fu;
    const uint8_t seg = (uint8_t)((o.flags >> 4) & 3u);
    if (seg == 1u) e.emit8(0x65); else if (seg == 2u) e.emit8(0x64);
    if (opsz) e.emit8(0x66);
    if (pfx) e.emit8(pfx);
    const uint8_t rex = (uint8_t)(0x40u | (w ? 8u : 0u) | ((reg >> 3) << 2) | ((idx ? (ix >> 3) : 0u) << 1) | (base >> 3));
    if (rex != 0x40u || (r8 && reg >= 4u)) e.emit8(rex);   // (spl .. dil need the prefix)
    if (b0) e.emit8(b0);
    e.emit8(b1);
    if (at != 0u) {
        if (at == 1u) e.emit8((uint8_t)(((reg & 7u) << 3) | 5u));
        else if (idx) { e.emit8((uint8_t)(((reg & 7u) << 3) | 4u)); e.emit8((uint8_t)((sc << 6) | ((ix & 7u) << 3) | 5u)); }
        else { e.emit8((uint8_t)(0x80u | ((reg & 7u) << 3) | (base & 7u))); if ((base & 7u) == 4u) e.emit8(0x24u); }
        for (int k = 0; k < 4; k++) e.emit8(0u);
        for (uint8_t k = 0; k < immw; k++) e.emit8((uint8_t)((uint32_t)imm >> (8u * k)));
        return immw;
    }
    const uint8_t b3 = base & 7u;
    const uint8_t mod = (disp == 0 && b3 != 5u) ? 0u : ((disp >= -128 && disp <= 127) ? 1u : 2u);
    const bool sib = idx || b3 == 4u;
    e.emit8((uint8_t)((mod << 6) | ((reg & 7u) << 3) | (sib ? 4u : b3)));
    if (sib) e.emit8((uint8_t)(((idx ? sc : 0u) << 6) | ((idx ? (ix & 7u) : 4u) << 3) | b3));
    if (mod == 1u) e.emit8((uint8_t)(int8_t)disp);
    else if (mod == 2u) { for (int k = 0; k < 4; k++) e.emit8((uint8_t)((uint32_t)disp >> (8 * k))); }
    for (uint8_t k = 0; k < immw; k++) e.emit8((uint8_t)((uint32_t)imm >> (8u * k)));
    return immw;
}

// ============================================================
// X64IrRec: Drop-in IR Recorder matching X64Asm's API for Kernel D1
// ============================================================
struct X64IrRec {
    IrOp*    ops;
    uint32_t pos;        // current IR instruction count
    uint32_t cap;
    uint32_t num_relocs; // unused in IR stage (relocs emitted in Kernel D3!)
    bool     overflow;
    uint8_t  next_seg;   // 0=none, 1=%gs:, 2=%fs: (applied to next emitted IrOp!)
    // F (front-end facts, see IRF_*): the word of op i goes to facts[i]; f_amb is the place part
    // (loop depth, cold) of everything emitted from now on, f_next the access part of the next op only.
    uint32_t* facts;     // nullptr: not recorded
    uint32_t  f_amb;
    uint32_t  f_next;
    mutable uint32_t f_plain;   // IRF_NONVOL while nothing volatile has been named (fx_plain of the code generator), else 0

    __device__ __forceinline__ void set_next_seg(uint8_t seg) { next_seg = seg; }
    __device__ __forceinline__ void f_acc(uint32_t f) { f_next = f; }
    __device__ __forceinline__ void f_nonvol(bool y) const { f_plain = y ? IRF_NONVOL : 0u; }
    __device__ __forceinline__ void f_depth(int d) { f_amb = (f_amb & ~IRF_DEPTH_MASK) | (uint32_t)(d < 0 ? 0 : (d > 7 ? 7 : d)); }
    __device__ __forceinline__ void f_cold(bool c) { f_amb = c ? (f_amb | IRF_COLD) : (f_amb & ~IRF_COLD); }
    __device__ __forceinline__ bool f_is_cold() const { return (f_amb & IRF_COLD) != 0u; }
    // every op in [from, to) lies on a path the source marks cold
    __device__ __forceinline__ void f_mark_cold(uint32_t from, uint32_t to) {
        if (facts == nullptr) return;
        if (to > pos) to = pos;
        if (to > cap) to = cap;
        for (uint32_t i = from; i < to; i++) facts[i] |= IRF_COLD;
    }

    // A call marked IRF_CALL_CONST out of the loop that stands behind the dead ops [at, at + 8) (gpu_cg_constcall.cuh):
    // into those ops, with its result in the frame slot, which every such call of the same function in the loop now loads.
    __device__ __forceinline__ bool cc_shape(uint32_t i) const {
        if (ops[i].op != IR_CALL_SYM || !(facts[i] & IRF_CALL_CONST)) return false;
        const IrOp& m = ops[i - 5u]; const IrOp& s = ops[i - 4u]; const IrOp& n = ops[i - 3u]; const IrOp& p = ops[i - 2u]; const IrOp& r = ops[i + 1u];
        return m.op == IR_MOV_RR64 && m.r1 == R11 && m.r2 == RSP && s.op == IR_SUB_RI64 && s.r1 == RSP && n.op == IR_AND_RI64 && n.r1 == RSP &&
               p.op == IR_MOV_MR64 && p.r1 == RSP && p.r2 == R11 && ops[i - 1u].op == IR_MOV_RI32 && ops[i - 1u].r1 == RAX &&
               r.op == IR_MOV_RM64 && r.r1 == RSP && r.r2 == RSP && r.imm == 0ull;
    }
    __device__ __noinline__ bool cc_move(uint32_t at, int32_t slot) {
        if (facts == nullptr || pos + 1u >= cap || at + 8u >= pos) return false;
        for (uint32_t k = at; k < at + 8u; k++) if (ops[k].op != IR_NOP) return false;
        uint32_t i = at + 13u;
        while (i + 1u < pos && ((facts[i] & IRF_COLD) || !cc_shape(i))) i++;
        if (i + 1u >= pos) return false;
        const uint64_t sym = ops[i].imm;
        for (uint32_t k = 0; k < 7u; k++) { ops[at + k] = ops[i - 5u + k]; facts[at + k] = (facts[at + k] & IRF_PLACE_MASK) | (facts[i - 5u + k] & ~IRF_PLACE_MASK); }
        ops[at + 7u] = IrOp{IR_MOV_MR64, RBP, RAX, 0, 0u, (uint64_t)(int64_t)slot};
        facts[at + 7u] = (facts[at + 7u] & IRF_PLACE_MASK) | IRF_NONVOL;
        for (i = at + 13u; i + 1u < pos; i++) {
            if (!cc_shape(i) || ops[i].imm != sym) continue;
            for (uint32_t k = i - 5u; k <= i + 1u; k++) { ops[k] = IrOp{IR_NOP, 0, 0, 0, 0u, 0ull}; facts[k] &= IRF_PLACE_MASK; }
            ops[i] = IrOp{IR_MOV_RM64, RAX, RBP, 0, 0u, (uint64_t)(int64_t)slot};
            facts[i] |= IRF_NONVOL;
        }
        return true;
    }

    // The ops from `from` on compute a subscript of type `int` into RAX. Its sums, differences and products with at most one
    // variable in them are done in 64 bits: signed arithmetic does not overflow, so the sign extension behind each of them
    // changes nothing and goes, and the address can take the rest. (With two variables in registers each would need an
    // extension of its own in place of the one of the sum.) Nothing is done where the subscript has a jump or a call in it.
    // What RAX, RCX and the pushed values hold: IXW_NO = not known to be sign-extended, IXW_LEAF = it is, IXW_CST = a constant, k >= 0 = result of pair k.
    #define IXW_NO   (-3)
    #define IXW_CST  (-2)
    #define IXW_LEAF (-1)
    __device__ __noinline__ void widen_index(uint32_t from) {
        if (overflow || pos > cap || pos < from + 3u || pos - from > 64u) return;
        int8_t st[12], pa[12], pb[12]; uint8_t at[12];
        int sp = 0, np = 0, ax = IXW_NO, cx = IXW_NO;
        for (uint32_t i = from; i < pos; i++) {
            const IrOp o = ops[i];
            if (o.op == IR_NOP) continue;
            if (o.flags & 0x30u) return;
            const bool ext = i + 1u < pos && ops[i + 1u].op == IR_MOVSXD_RR && ops[i + 1u].r1 == RAX && ops[i + 1u].r2 == RAX;
            int v = IXW_NO;
            switch (o.op) {
                case IR_PUSH: if (o.r1 != RAX || sp >= 12) return; st[sp++] = (int8_t)ax; continue;
                case IR_POP: if (sp == 0 || o.r1 != RCX) return; cx = st[--sp]; continue;
                case IR_MOV_RI64: case IR_MOV_RI32:
                    if ((int64_t)o.imm == (int64_t)(int32_t)(int64_t)o.imm && (o.op == IR_MOV_RI64 || (int64_t)o.imm >= 0)) v = IXW_CST;
                    break;
                case IR_MOV_RR64: v = (o.r2 == RAX) ? ax : (o.r2 == RCX) ? cx : IXW_NO; break;
                case IR_MOVSXD_RM: case IR_MOVSXD_RR: case IR_MOVSX_RM8: case IR_MOVZX_RM8: case IR_MOVSX_RM16: case IR_MOVZX_RM16: v = IXW_LEAF; break;
                case IR_ADD_RR32: case IR_IMUL_RR32:
                    if (o.r1 != RAX || o.r2 != RCX || !ext) return;
                    if (ax >= IXW_CST && cx >= IXW_CST && np < 12) { pa[np] = (int8_t)ax; pb[np] = (int8_t)cx; at[np] = (uint8_t)(i - from); v = np++; }
                    else v = IXW_LEAF;
                    i++; break;
                case IR_SUB_RR32:   // `sub ecx,eax; mov eax,ecx; movsxd rax,eax`
                    if (o.r1 != RCX || o.r2 != RAX || i + 2u >= pos || ops[i + 1u].op != IR_MOV_RR32 || ops[i + 1u].r1 != RAX || ops[i + 1u].r2 != RCX ||
                        ops[i + 2u].op != IR_MOVSXD_RR || ops[i + 2u].r1 != RAX || ops[i + 2u].r2 != RAX) return;
                    if (ax >= IXW_CST && cx >= IXW_CST && np < 12) { pa[np] = (int8_t)ax; pb[np] = (int8_t)cx; at[np] = (uint8_t)(i - from); v = np++; }
                    else v = IXW_LEAF;
                    cx = IXW_NO; ax = v; i += 2u; continue;
                case IR_ADD_RI32: case IR_SUB_RI32: case IR_IMUL_RRI64:
                    if (o.r1 != RAX || !ext || (o.op == IR_IMUL_RRI64 && o.r2 != RAX)) return;
                    if (ax >= IXW_CST && np < 12) { pa[np] = (int8_t)ax; pb[np] = IXW_CST; at[np] = (uint8_t)(i - from); v = np++; }
                    else v = IXW_LEAF;
                    i++; break;
                default: return;
            }
            if (o.r1 == RAX) ax = v; else if (o.r1 == RCX) cx = v;
        }
        if (ax < 0 || sp != 0) return;
        // the pairs the result is made of, and the variables in them
        uint32_t take = 1u << ax, leaves = 0u;
        for (int k = ax; k >= 0; k--) {
            if (!((take >> k) & 1u)) continue;
            if (pa[k] >= 0) take |= 1u << pa[k]; else if (pa[k] == IXW_LEAF) leaves++;
            if (pb[k] >= 0) take |= 1u << pb[k]; else if (pb[k] == IXW_LEAF) leaves++;
        }
        if (leaves > 1u) return;
        for (int k = 0; k <= ax; k++) {
            if (!((take >> k) & 1u)) continue;
            uint32_t i = from + at[k];
            IrOp& o = ops[i];
            if (o.op == IR_SUB_RR32) { o.op = IR_SUB_RR64; ops[++i].op = IR_MOV_RR64; }
            else if (o.op != IR_IMUL_RRI64) o.op = (uint8_t)(o.op == IR_ADD_RR32 ? IR_ADD_RR64 : o.op == IR_IMUL_RR32 ? IR_IMUL_RR64 : o.op == IR_ADD_RI32 ? IR_ADD_RI64 : IR_SUB_RI64);
            ops[i + 1u].op = IR_NOP;
        }
    }

    // the jumps in [from, here) dispatch a `switch`
    __device__ __forceinline__ void f_mark_switch(uint32_t from) {
        if (facts == nullptr) return;
        for (uint32_t i = from; i < pos && i < cap; i++) if (ops[i].op == IR_JCC || ops[i].op == IR_JMP) facts[i] |= IRF_SWITCH;
    }

    __device__ __forceinline__ uint32_t emit_ir(uint8_t op, uint8_t r1 = 0, uint8_t r2 = 0, uint64_t imm = 0, uint32_t aux = 0) {
        uint32_t idx = pos;
        const uint8_t next_seg0 = next_seg;
        uint8_t fl = (uint8_t)((next_seg & 3u) << 4);
        next_seg = 0;
        if ((f_next & IRF_CLS_MASK) != 0u && op != IR_CALL_SYM && op != IR_LEA_IDX && ir_is_mem_op(op)) fl |= IR_FL_PLAIN;
        if (pos < cap) {
            uint64_t lo = (uint64_t)op | ((uint64_t)r1 << 8) | ((uint64_t)r2 << 16) |
                          ((uint64_t)fl << 24) | ((uint64_t)aux << 32);
            reinterpret_cast<ulonglong2*>(ops)[pos] = make_ulonglong2(lo, imm);
            if (facts != nullptr) {
                uint32_t fa = f_next;
                // (the access part only ever sits on the load, store or call it was made for)
                if (fa != 0u && !(op == IR_CALL_SYM || (ir_is_mem_op(op) && op != IR_LEA_IDX))) fa = 0u;
                // (nothing is known of what it touches, but it is no volatile access)
                if (fa == 0u && next_seg0 == 0u && op != IR_LEA_IDX && ir_is_mem_op(op)) fa = f_plain;
                facts[pos] = f_amb | fa;
            }
        } else {
            overflow = true;
        }
        f_next = 0u;
        pos++;
        return idx;
    }

    // Special raw-byte hooks used only by prologue `sub rsp, imm32` in compile_function():
    __device__ __forceinline__ void emit8(uint8_t) {}
    __device__ __forceinline__ void rex(bool, uint8_t, uint8_t, uint8_t) {}
    __device__ __forceinline__ void modrm(uint8_t, uint8_t, uint8_t) {}
    __device__ __forceinline__ void emit32(uint32_t imm) { emit_ir(IR_PROLOGUE_SUB_RSP, RSP, 0, imm); }
    __device__ __forceinline__ void patch32(uint32_t at, uint32_t v) {
        if (at < cap) ops[at].imm = v;
    }
    // Vectors (gpu_cg_mm.cuh). `lea rax,[rbp + k]` as the last op, taken back; the store of XMM0 to [rbp + k] in front of it; `pop rcx`
    __device__ __noinline__ bool take_frame_lea(int32_t& k) {
        if (overflow || pos > cap || pos < 1u || last_target == pos) return false;
        const IrOp& o = ops[pos - 1u];
        if (o.op != IR_LEA || o.r1 != RAX || o.r2 != RBP || (o.flags & 0x30u)) return false;
        k = (int32_t)(int64_t)o.imm; pos--;
        return true;
    }
    __device__ __noinline__ bool drop_vec_store(int32_t k) {
        if (overflow || pos > cap || pos < 1u || last_target == pos) return false;
        const IrOp& o = ops[pos - 1u];
        if (o.op != IR_VEX || o.r2 != RBP || (int32_t)(int64_t)o.imm != k || VX_AUX_INSN(o.aux) != VI_VMOVUPS_ST || VX_AUX_S1(o.aux) != 0u || !(o.aux & VX_MEM)) return false;
        pos--;
        return true;
    }
    __device__ __noinline__ bool drop_pop_rcx() {
        if (overflow || pos > cap || pos < 1u || last_target == pos || ops[pos - 1u].op != IR_POP || ops[pos - 1u].r1 != RCX) return false;
        pos--;
        return true;
    }
    // The last ops store st(0) in a temporary and give its address, `lea rdx,[t]; fstpt [rdx]; lea rax,[t]` (end: behind them): take them back,
    // the value stays in st(0). pop_rcx: one `pop rcx` came behind them; it stays.
    __device__ __noinline__ bool x87_unstore(uint32_t end, bool pop_rcx) {
        if (overflow || pos > cap || end < 3u || end > pos || last_target == end || pos != end + (pop_rcx ? 1u : 0u) || !x87_is_store(end)) return false;
        if (pop_rcx && !(ops[end].op == IR_POP && ops[end].r1 == RCX)) return false;
        pos = end - 3u;
        if (pop_rcx) emit_ir(IR_POP, RCX);
        return true;
    }
    __device__ __forceinline__ bool x87_is_store(uint32_t end) const {
        const IrOp &x = ops[end - 3u], &y = ops[end - 2u], &z = ops[end - 1u];
        return x.op == IR_LEA && x.r1 == RDX && x.r2 == RBP && y.op == IR_X87 && (y.r1 == X87_STORE || y.r1 == X87_TAKE) && z.op == IR_LEA && z.r1 == RAX && z.r2 == RBP && z.imm == x.imm;
    }
    // The same for a left operand, `...; push rax; <the right one>; pop rcx`, if the code of the right one is simple: moves and address arithmetic
    __device__ __noinline__ bool x87_unstore_left(uint32_t end) {
        if (overflow || pos > cap || end < 3u || end > pos || last_target == end || pos < end + 3u || pos > end + 16u || !x87_is_store(end)) return false;
        if (ops[end].op != IR_PUSH || ops[end].r1 != RAX || ops[pos - 1u].op != IR_POP || ops[pos - 1u].r1 != RCX) return false;
        int d = 0;
        for (uint32_t i = end + 1u; i < pos - 1u; i++) {
            switch (ops[i].op) {
                case IR_PUSH: d++; break;
                case IR_POP: if (--d < 0) return false; break;
                case IR_LEA: case IR_MOV_RR64: case IR_MOV_RI64: case IR_MOV_RI32: case IR_MOV_RM64: case IR_MOV_RM32: case IR_MOVSXD_RM: case IR_MOVSXD_RR: case IR_MOV_RR32:
                case IR_ADD_RR64: case IR_ADD_RI64: case IR_IMUL_RRI64: case IR_SHL_I64: case IR_LEA_RIP_RELOC: case IR_MOV_RIP_GOT: case IR_NOP: break;
                default: return false;
            }
        }
        if (d) return false;
        for (uint32_t i = end - 3u; i <= end; i++) ops[i] = IrOp{IR_NOP, 0, 0, 0, 0u, 0ull};
        pos--;
        return true;
    }
    __device__ __forceinline__ bool try_get_single_imm(uint32_t start_pos, int64_t& out_val) const {
        if (!overflow && pos == start_pos + 1u && start_pos < cap) {
            const IrOp& o = ops[start_pos];
            if ((o.op == IR_MOV_RI64 || o.op == IR_MOV_RI32) && o.r1 == RAX) {
                out_val = (int64_t)o.imm;
                return true;
            }
        }
        return false;
    }
    __device__ __forceinline__ bool try_pop_rax_load(uint32_t start_pos) {
        if (!overflow && pos > start_pos && pos <= cap) {
            const IrOp& o = ops[pos - 1u];
            if (((o.op == IR_MOV_RM64 || o.op == IR_MOV_RM32 || o.op == IR_MOVSXD_RM ||
                  o.op == IR_MOVSX_RM8 || o.op == IR_MOVZX_RM8 || o.op == IR_MOVSX_RM16 || o.op == IR_MOVZX_RM16) &&
                 o.r1 == RAX && o.r2 == RAX && o.imm == 0) ||
                ((o.op == IR_MOVSD_XM || o.op == IR_MOVSS_XM) &&
                 o.r1 == XMM0 && o.r2 == RAX && o.imm == 0)) {
                pos--;
                return true;
            }
        }
        return false;
    }

    // core1: is everything recorded since start_pos one `lea rax,[rbp+d]` followed only by
    // `add rax,imm`s, that is, RAX = a constant frame address and no other effect? Gives the
    // address and the lea's aux (the frame object it points into, see o2_lea_cover).
    __device__ __forceinline__ bool c1_frame_addr(uint32_t start_pos, int32_t& disp, uint32_t& cover) const {
        if (overflow || next_seg || pos <= start_pos || pos > cap || pos - start_pos > 8u) return false;
        const IrOp& l = ops[start_pos];
        if (l.op != IR_LEA || l.r1 != RAX || l.r2 != RBP || (l.flags & 0x30u)) return false;
        int64_t d = (int64_t)(int32_t)(int64_t)l.imm;
        for (uint32_t i = start_pos + 1u; i < pos; i++) {
            const IrOp& o = ops[i];
            if (o.op != IR_ADD_RI64 || o.r1 != RAX || (o.flags & 0x30u)) return false;
            d += (int64_t)o.imm;
        }
        if (d < -0x40000000ll || d > 0x40000000ll) return false;
        disp = (int32_t)d; cover = l.aux;
        return true;
    }

    // core1: is the only thing recorded since start_pos one plain load of a frame location into RAX /
    // XMM0 (what the code generator emits for a field or constant-index element of a local aggregate)?
    __device__ __forceinline__ bool c1_frame_load(uint32_t start_pos, int32_t& disp) const {
        if (overflow || next_seg || pos != start_pos + 1u || pos > cap) return false;
        const IrOp& o = ops[start_pos];
        if (o.r2 != RBP || (o.flags & 0x30u) || o.aux != 0u) return false;
        const bool gpr = (o.op == IR_MOV_RM64 || o.op == IR_MOV_RM32 || o.op == IR_MOVSXD_RM || o.op == IR_MOVSX_RM8 ||
                          o.op == IR_MOVZX_RM8 || o.op == IR_MOVSX_RM16 || o.op == IR_MOVZX_RM16) && o.r1 == RAX;
        const bool fp = (o.op == IR_MOVSD_XM || o.op == IR_MOVSS_XM) && o.r1 == XMM0;
        if (!gpr && !fp) return false;
        disp = (int32_t)(int64_t)o.imm;
        return true;
    }
    // cgfix: do the last ops push RAX, make a constant in RAX and pop RCX? Gives the constant and the number of ops. The constant may
    // be computed: `x / (sizeof(unsigned) * 8)` is `push rax; mov rax, 4; shl rax, 3; pop rcx`.
    __device__ __noinline__ bool cg_tail_push_imm_pop(int64_t& c, uint32_t& n) const {
        if (overflow || next_seg || pos < 3u || pos > cap) return false;
        const IrOp& last = ops[pos - 1u];
        if (last.op != IR_POP || last.r1 != RCX || (last.flags & 0x30u)) return false;
        uint32_t b = pos - 2u;                      // the `mov rax, imm`: behind it only ops on RAX and constants
        for (uint32_t k = 0; ; k++, b--) {
            const IrOp& o = ops[b];
            if (o.r1 != RAX || (o.flags & 0x30u) || b == 0u || k > 6u) return false;
            if (o.op == IR_MOV_RI64 || o.op == IR_MOV_RI32) break;
            if (!(o.op == IR_SHL_I64 || o.op == IR_ADD_RI64 || o.op == IR_SUB_RI64 || o.op == IR_NEG64 || (o.op == IR_NEG32) || ((o.op == IR_IMUL_RRI64 || o.op == IR_MOVSXD_RR || o.op == IR_MOV_RR32) && o.r2 == RAX))) return false;
        }
        const IrOp& p0 = ops[b - 1u];
        if (p0.op != IR_PUSH || p0.r1 != RAX || (p0.flags & 0x30u)) return false;
        uint64_t v = (ops[b].op == IR_MOV_RI32) ? (uint64_t)(uint32_t)ops[b].imm : (uint64_t)ops[b].imm;
        for (uint32_t k = b + 1u; k < pos - 1u; k++) {
            const IrOp& o = ops[k];
            if (o.op == IR_SHL_I64) v <<= (o.r2 & 63u);
            else if (o.op == IR_ADD_RI64) v += (uint64_t)o.imm;
            else if (o.op == IR_IMUL_RRI64) v *= (uint64_t)o.imm;
            else if (o.op == IR_NEG64) v = 0ull - v;
            else if (o.op == IR_NEG32) v = (uint32_t)(0u - (uint32_t)v);
            else if (o.op == IR_SUB_RI64) v -= (uint64_t)o.imm;
            else if (o.op == IR_MOVSXD_RR) v = (uint64_t)(int64_t)(int32_t)(uint32_t)v;
            else v = (uint32_t)v;
        }
        c = (int64_t)v; n = pos - (b - 1u);
        return true;
    }
    // cgfix: is the last op the plain byte load `movzx eax, byte [rax]`? Drops it (the address stays in RAX).
    __device__ __forceinline__ bool cg_pop_byte_load() {
        if (overflow || next_seg || pos == 0u || pos > cap) return false;
        const IrOp& o = ops[pos - 1u];
        if (o.op != IR_MOVZX_RM8 || o.r1 != RAX || o.r2 != RAX || o.imm != 0ull || o.aux != 0u || (o.flags & 0x30u)) return false;
        pos--;
        return true;
    }
    __device__ __forceinline__ void nop()   { emit_ir(IR_NOP); }
    __device__ __forceinline__ void ud2()   { emit_ir(IR_UD2); }
    __device__ __forceinline__ void ud2_p32(uint8_t r) { emit_ir(IR_UD2_P32, r); }
    __device__ __forceinline__ void p32_enc(uint8_t d, uint8_t s, uint8_t sh) { emit_ir(IR_P32_ENC, d, s, sh); }
    __device__ __forceinline__ void p32_dec(uint8_t r, uint8_t sh) { emit_ir(IR_P32_DEC, r, 0, sh); }
    // Is the value generated from `from` on just the address of a local (1) or static object (2)?
    __device__ __forceinline__ uint32_t p32_addr_kind(uint32_t from) const {
        if (overflow || pos != from + 1u || pos > cap) return 0u;
        const IrOp& o = ops[from];
        return (o.op == IR_LEA && o.r2 == RBP) ? 1u : (o.op == IR_LEA_RIP_RELOC || o.op == IR_MOV_RIP_GOT || o.op == IR_MOV_SYM_32S) ? 2u : 0u;
    }
    // (what, regs: IR_ASM_KNOWN and what the statement reads and writes, or 0)
    __device__ __forceinline__ void asm_barrier(uint8_t what = 0, uint32_t regs = 0) { emit_ir(IR_ASM_BARRIER, 0, what, 0ull, regs); }
    __device__ __forceinline__ void inline_asm(uint32_t off, uint32_t len, uint8_t what = 0, uint32_t regs = 0) {
        emit_ir(IR_INLINE_ASM, 0, what, ((uint64_t)len << 32) | (uint64_t)off, regs);
    }
    // IR_FRAME_KILL marker (no code); it must not take a pending segment prefix
    __device__ __forceinline__ void frame_kill(int32_t below, uint8_t off = 0, uint32_t from = 0u) {      // off 3: only the bytes from rbp - from up to there
#ifdef GPUCC_NO_FRAME_KILL
        return;
#endif
        const uint8_t seg = next_seg; next_seg = 0;
        emit_ir(IR_FRAME_KILL, off, 0, (uint64_t)(int64_t)below, from);
        next_seg = seg;
    }
    // The same op as a marker for a volatile object in the frame: bytes [off, off + size) stay in memory
    __device__ __forceinline__ void frame_volatile(int32_t off, uint32_t size) {
        const uint8_t seg = next_seg; next_seg = 0;
        emit_ir(IR_FRAME_KILL, 2, 0, (uint64_t)(int64_t)off, size);
        next_seg = seg;
    }
    // -fprofile-use: ask for the target of backward jump `idx` to be aligned (code 1 / 2 / 3 = 16 / 32 / 64 bytes)
    __device__ __forceinline__ void mark_align(uint32_t idx, uint8_t code) {
        if (idx < cap && idx < pos) ops[idx].flags |= (uint8_t)((code & 3u) << 6);
    }
    // -fprofile-use: forward conditional jump `idx` belongs to an `if` that goes one way nearly always:
    // if-conversion leaves it a branch (flag bit 6; on a backward jump the bit is part of the alignment code)
    __device__ __forceinline__ void mark_biased(uint32_t idx) {
        if (idx < cap && idx < pos && ops[idx].op == IR_JCC) ops[idx].flags |= 0x40u;
    }
    // -fprofile-use: how likely conditional jump `idx` is taken (prof_odds, gpu_prof.cuh), kept in `r2`. A pass that turns the jump round and
    // gives it the other target must keep ir_odds_inv(r2); one that does not know of it loses the odds and nothing else.
    __device__ __forceinline__ void mark_odds(uint32_t idx, uint32_t odds) {
        if (idx < cap && idx < pos && ops[idx].op == IR_JCC && ops[idx].r1 <= 15u) ops[idx].r2 = (uint8_t)odds;
    }
    // ... and how often entry `idx` of a jump table is taken (prof_weight), in the same place
    __device__ __forceinline__ void mark_weight(uint32_t idx, uint32_t w) { if (idx < cap && idx < pos && ops[idx].op == IR_JCC && ops[idx].r1 == IR_CC_JTAB) ops[idx].r2 = (uint8_t)w; }
    // cgfix: the ops between forward jump `idx` and its target (already patched in) are unlikely to run
    // (__builtin_expect): see ir_cold_mark. The mark is the target itself, kept in `aux`.
    __device__ __forceinline__ void mark_cold(uint32_t idx) {
        if (idx >= cap || idx >= pos || overflow) return;
        IrOp& o = ops[idx];
        if (!(o.op == IR_JMP || (o.op == IR_JCC && o.r1 <= 15u)) || o.aux != 0u) return;
        if (o.imm <= (uint64_t)idx + 1ull || o.imm >= 0x3FFFFFFFull) return;
        o.aux = IR_COLD_MAGIC | (uint32_t)o.imm;
    }
    __device__ __forceinline__ void prof_inc(uint32_t data_off) {
        const uint8_t seg = next_seg; next_seg = 0;
        emit_ir(IR_PROF_INC, 0, REL_DATA, data_off);
        next_seg = seg;
    }
    __device__ __forceinline__ void clabel(uint32_t off, uint32_t len, uint32_t inline_id = 0) {
        emit_ir(IR_CLABEL, 0, 0, ((uint64_t)len << 32) | (uint64_t)off, inline_id);
    }
    __device__ __forceinline__ void ret(bool half = false) { emit_ir(IR_RET, half ? 1 : 0); }   // half: the result is 32 bits or less, the rest of RAX means nothing
    __device__ __forceinline__ void leave() { emit_ir(IR_LEAVE); }
    __device__ __forceinline__ void push(uint8_t r) { emit_ir(IR_PUSH, r); }
    __device__ __forceinline__ void pop(uint8_t r)  { emit_ir(IR_POP, r); }
    // dead op i becomes `[rbp + d] = rsp` / `rsp = [rbp + d]`
    __device__ __forceinline__ void patch_rsp_save(uint32_t i, int32_t d)    { if (i < cap) { ops[i].op = IR_MOV_MR64; ops[i].r1 = RBP; ops[i].r2 = RSP; ops[i].imm = (uint64_t)(int64_t)d; } }
    __device__ __forceinline__ void patch_rsp_restore(uint32_t i, int32_t d) { if (i < cap) { ops[i].op = IR_MOV_RM64; ops[i].r1 = RSP; ops[i].r2 = RBP; ops[i].imm = (uint64_t)(int64_t)d; } }
    // values pushed so far and not popped yet (the arms of a branch are balanced, so counting along the code will do)
    __device__ __noinline__ uint32_t pending_pushes() const {
        uint32_t k = 0u;
        for (uint32_t i = 0u; i < pos && i < cap; i++) {
            const uint8_t op = ops[i].op;
            if (op == IR_PROLOGUE_SUB_RSP) k = 0u;       // (rbp, pushed in front of it, is not one of them)
            else if (op == IR_PUSH) k++;
            else if (op == IR_POP && k) k--;
        }
        return k;
    }

    __device__ __forceinline__ void mov_rr64(uint8_t d, uint8_t s) { emit_ir(IR_MOV_RR64, d, s); }
    __device__ __forceinline__ void mov_rr32(uint8_t d, uint8_t s) { emit_ir(IR_MOV_RR32, d, s); }
    __device__ __forceinline__ void mov_ri64(uint8_t d, uint64_t imm) { emit_ir(IR_MOV_RI64, d, 0, imm); }
    __device__ __forceinline__ void mov_ri32(uint8_t d, uint32_t imm) { emit_ir(IR_MOV_RI32, d, 0, imm); }

    __device__ __forceinline__ void mov_rm64(uint8_t d, uint8_t b, int32_t disp)   { emit_ir(IR_MOV_RM64, d, b, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void mov_rm32(uint8_t d, uint8_t b, int32_t disp)   { emit_ir(IR_MOV_RM32, d, b, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void movsxd_rm(uint8_t d, uint8_t b, int32_t disp)  { emit_ir(IR_MOVSXD_RM, d, b, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void movsx_rm8(uint8_t d, uint8_t b, int32_t disp)  { emit_ir(IR_MOVSX_RM8, d, b, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void movzx_rm8(uint8_t d, uint8_t b, int32_t disp)  { emit_ir(IR_MOVZX_RM8, d, b, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void movsx_rm16(uint8_t d, uint8_t b, int32_t disp) { emit_ir(IR_MOVSX_RM16, d, b, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void movzx_rm16(uint8_t d, uint8_t b, int32_t disp) { emit_ir(IR_MOVZX_RM16, d, b, (uint64_t)(int64_t)disp); }

    __device__ __forceinline__ void mov_mr64(uint8_t b, int32_t disp, uint8_t s) { emit_ir(IR_MOV_MR64, b, s, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void mov_mr32(uint8_t b, int32_t disp, uint8_t s) { emit_ir(IR_MOV_MR32, b, s, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void mov_mr16(uint8_t b, int32_t disp, uint8_t s) { emit_ir(IR_MOV_MR16, b, s, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void mov_mr8(uint8_t b, int32_t disp, uint8_t s)  { emit_ir(IR_MOV_MR8,  b, s, (uint64_t)(int64_t)disp); }

    __device__ __forceinline__ void movsx_rr8(uint8_t d, uint8_t s)  { emit_ir(IR_MOVSX_RR8, d, s); }
    __device__ __forceinline__ void movzx_rr8(uint8_t d, uint8_t s)  { emit_ir(IR_MOVZX_RR8, d, s); }
    __device__ __forceinline__ void movsx_rr16(uint8_t d, uint8_t s) { emit_ir(IR_MOVSX_RR16, d, s); }
    __device__ __forceinline__ void movzx_rr16(uint8_t d, uint8_t s) { emit_ir(IR_MOVZX_RR16, d, s); }
    __device__ __forceinline__ void movsxd_rr(uint8_t d, uint8_t s)  { emit_ir(IR_MOVSXD_RR, d, s); }

    __device__ __forceinline__ void lea(uint8_t d, uint8_t b, int32_t disp, uint32_t obj_sz = 0) { emit_ir(IR_LEA, d, b, (uint64_t)(int64_t)disp, obj_sz); }
    __device__ __forceinline__ void lea_rip_reloc(uint8_t d, uint32_t tid, int32_t addend, uint8_t tkind) {
        emit_ir(IR_LEA_RIP_RELOC, d, tkind, tid, (uint32_t)addend);
    }
    // tls: not the address but the distance from the thread pointer (r2 = 1)
    __device__ __forceinline__ void mov_rip_got(uint8_t d, uint32_t sym_id, uint8_t tls = 0u) { emit_ir(IR_MOV_RIP_GOT, d, tls, sym_id); }
    // the address of symbol sym_id, just emitted: see IR_SYM_SHARED
    __device__ __forceinline__ void mark_shared() { if (pos != 0u && pos <= cap) ops[pos - 1u].imm |= IR_SYM_SHARED; }
    __device__ __forceinline__ void mov_sym_32s(uint8_t d, uint32_t sym_id) { emit_ir(IR_MOV_SYM_32S, d, 0, sym_id); }

    __device__ __forceinline__ void add_rr64(uint8_t d, uint8_t s)  { emit_ir(IR_ADD_RR64, d, s); }
    __device__ __forceinline__ void sub_rr64(uint8_t d, uint8_t s)  { emit_ir(IR_SUB_RR64, d, s); }
    __device__ __forceinline__ void and_rr64(uint8_t d, uint8_t s)  { emit_ir(IR_AND_RR64, d, s); }
    __device__ __forceinline__ void or_rr64(uint8_t d, uint8_t s)   { emit_ir(IR_OR_RR64, d, s); }
    __device__ __forceinline__ void xor_rr64(uint8_t d, uint8_t s)  { emit_ir(IR_XOR_RR64, d, s); }
    __device__ __forceinline__ void cmp_rr64(uint8_t d, uint8_t s)  { emit_ir(IR_CMP_RR64, d, s); }
    __device__ __forceinline__ void test_rr64(uint8_t d, uint8_t s) { emit_ir(IR_TEST_RR64, d, s); }

    __device__ __forceinline__ void add_rr32(uint8_t d, uint8_t s)  { emit_ir(IR_ADD_RR32, d, s); }
    __device__ __forceinline__ void sub_rr32(uint8_t d, uint8_t s)  { emit_ir(IR_SUB_RR32, d, s); }
    __device__ __forceinline__ void and_rr32(uint8_t d, uint8_t s)  { emit_ir(IR_AND_RR32, d, s); }
    __device__ __forceinline__ void or_rr32(uint8_t d, uint8_t s)   { emit_ir(IR_OR_RR32, d, s); }
    __device__ __forceinline__ void xor_rr32(uint8_t d, uint8_t s)  { emit_ir(IR_XOR_RR32, d, s); }
    __device__ __forceinline__ void cmp_rr32(uint8_t d, uint8_t s)  { emit_ir(IR_CMP_RR32, d, s); }
    __device__ __forceinline__ void test_rr32(uint8_t d, uint8_t s) { emit_ir(IR_TEST_RR32, d, s); }

    __device__ __forceinline__ void add_ri64(uint8_t d, int32_t imm) { emit_ir(IR_ADD_RI64, d, 0, (uint64_t)(int64_t)imm); }
    __device__ __forceinline__ void or_ri64(uint8_t d, int32_t imm)  { emit_ir(IR_OR_RI64,  d, 0, (uint64_t)(int64_t)imm); }
    __device__ __forceinline__ void and_ri64(uint8_t d, int32_t imm) { emit_ir(IR_AND_RI64, d, 0, (uint64_t)(int64_t)imm); }
    __device__ __forceinline__ void sub_ri64(uint8_t d, int32_t imm) { emit_ir(IR_SUB_RI64, d, 0, (uint64_t)(int64_t)imm); }
    __device__ __forceinline__ void xor_ri64(uint8_t d, int32_t imm) { emit_ir(IR_XOR_RI64, d, 0, (uint64_t)(int64_t)imm); }
    __device__ __forceinline__ void cmp_ri64(uint8_t d, int32_t imm) { emit_ir(IR_CMP_RI64, d, 0, (uint64_t)(int64_t)imm); }
    __device__ __forceinline__ void add_ri32(uint8_t d, int32_t imm) { emit_ir(IR_ADD_RI32, d, 0, (uint64_t)(int64_t)imm); }
    __device__ __forceinline__ void or_ri32(uint8_t d, int32_t imm)  { emit_ir(IR_OR_RI32,  d, 0, (uint64_t)(int64_t)imm); }
    __device__ __forceinline__ void and_ri32(uint8_t d, int32_t imm) { emit_ir(IR_AND_RI32, d, 0, (uint64_t)(int64_t)imm); }
    __device__ __forceinline__ void sub_ri32(uint8_t d, int32_t imm) { emit_ir(IR_SUB_RI32, d, 0, (uint64_t)(int64_t)imm); }
    __device__ __forceinline__ void xor_ri32(uint8_t d, int32_t imm) { emit_ir(IR_XOR_RI32, d, 0, (uint64_t)(int64_t)imm); }
    __device__ __forceinline__ void cmp_ri32(uint8_t d, int32_t imm) { emit_ir(IR_CMP_RI32, d, 0, (uint64_t)(int64_t)imm); }

    __device__ __forceinline__ void imul_rr64(uint8_t d, uint8_t s) { emit_ir(IR_IMUL_RR64, d, s); }
    __device__ __forceinline__ void imul_rr32(uint8_t d, uint8_t s) { emit_ir(IR_IMUL_RR32, d, s); }
    __device__ __forceinline__ void imul_rri64(uint8_t d, uint8_t s, int32_t imm) { emit_ir(IR_IMUL_RRI64, d, s, (uint64_t)(int64_t)imm); }

    __device__ __forceinline__ void cqo() { emit_ir(IR_CQO); }
    __device__ __forceinline__ void cdq() { emit_ir(IR_CDQ); }
    __device__ __forceinline__ void idiv64(uint8_t r) { emit_ir(IR_IDIV64, r); }
    __device__ __forceinline__ void div64(uint8_t r)  { emit_ir(IR_DIV64, r); }
    __device__ __forceinline__ void mul64(uint8_t r)  { emit_ir(IR_MUL64, r); }
    __device__ __forceinline__ void idiv32(uint8_t r) { emit_ir(IR_IDIV32, r); }
    __device__ __forceinline__ void div32(uint8_t r)  { emit_ir(IR_DIV32, r); }
    __device__ __forceinline__ void neg64(uint8_t r)  { emit_ir(IR_NEG64, r); }
    __device__ __forceinline__ void not64(uint8_t r)  { emit_ir(IR_NOT64, r); }
    __device__ __forceinline__ void neg32(uint8_t r)  { emit_ir(IR_NEG32, r); }
    __device__ __forceinline__ void not32(uint8_t r)  { emit_ir(IR_NOT32, r); }

    __device__ __forceinline__ void shl_cl64(uint8_t d) { emit_ir(IR_SHL_CL64, d); }
    __device__ __forceinline__ void shr_cl64(uint8_t d) { emit_ir(IR_SHR_CL64, d); }
    __device__ __forceinline__ void sar_cl64(uint8_t d) { emit_ir(IR_SAR_CL64, d); }
    __device__ __forceinline__ void shl_cl32(uint8_t d) { emit_ir(IR_SHL_CL32, d); }
    __device__ __forceinline__ void shr_cl32(uint8_t d) { emit_ir(IR_SHR_CL32, d); }
    __device__ __forceinline__ void sar_cl32(uint8_t d) { emit_ir(IR_SAR_CL32, d); }
    __device__ __forceinline__ void shl_i64(uint8_t d, uint8_t i) { emit_ir(IR_SHL_I64, d, i); }
    __device__ __forceinline__ void shr_i64(uint8_t d, uint8_t i) { emit_ir(IR_SHR_I64, d, i); }
    __device__ __forceinline__ void sar_i64(uint8_t d, uint8_t i) { emit_ir(IR_SAR_I64, d, i); }

    // core1: rotate left by a constant (count 1..31 / 1..63), from the code generator's rotate idiom
    __device__ __forceinline__ void rol32_i(uint8_t d, uint8_t i) { emit_ir(IR_ROL32_I, d, i); }
    __device__ __forceinline__ void rol64_i(uint8_t d, uint8_t i) { emit_ir(IR_ROL64_I, d, i); }
    __device__ __forceinline__ void setcc(uint8_t cc, uint8_t d) { emit_ir(IR_SETCC, cc, d); }
    __device__ __forceinline__ uint32_t jmp_rel32(int32_t = 0) { return emit_ir(IR_JMP, 0, 0, UINT32_MAX); }
    __device__ __forceinline__ uint32_t jcc_rel32(uint8_t cc, int32_t = 0) { return emit_ir(IR_JCC, cc, 0, UINT32_MAX); }
    // jump table (see IR_JTAB): the dispatch, then one entry per index value, each patched like a branch
    __device__ __forceinline__ void jtab(uint8_t ix, uint8_t sc) { emit_ir(IR_JTAB, ix, sc); }
    __device__ __forceinline__ uint32_t jtab_ent(uint32_t k) { return emit_ir(IR_JCC, IR_CC_JTAB, 0, UINT32_MAX, k); }
    uint32_t last_target = UINT32_MAX;       // of a branch that was patched: no peephole may take back ops in front of it
    __device__ __forceinline__ void patch_branch(uint32_t br_idx, uint32_t target_ir_idx) {
        last_target = target_ir_idx;
        if (br_idx < cap) ops[br_idx].imm = target_ir_idx;
    }
    __device__ __forceinline__ void call_sym(uint32_t sym_id, bool self = false) { emit_ir(IR_CALL_SYM, self ? IR_CALL_SELF : 0u, 0, sym_id); }
    __device__ __forceinline__ void call_r64(uint8_t r) { emit_ir(IR_CALL_R64, r); }
    __device__ __forceinline__ void rep_movsb() { emit_ir(IR_REP_MOVSB); }
    __device__ __forceinline__ void rep_stosb() { emit_ir(IR_REP_STOSB); }
    __device__ __forceinline__ void x87(uint8_t k) { emit_ir(IR_X87, k); }

    __device__ __forceinline__ void bswap32(uint8_t r) { emit_ir(IR_BSWAP32, r); }
    // The last op decodes the small pointer that the op before it loaded into RAX: take it back, RAX then
    // holds the stored form.
    __device__ __forceinline__ bool pop_p32_dec(uint32_t from) {
        if (overflow || pos < from + 2u || pos > cap || ops[pos - 1u].op != IR_P32_DEC || ops[pos - 1u].r1 != RAX) return false;
        if (ops[pos - 2u].op != IR_MOV_RM32 || ops[pos - 2u].r1 != RAX) return false;
        pos--;
        return true;
    }
    __device__ __forceinline__ void bswap64(uint8_t r) { emit_ir(IR_BSWAP64, r); }
    __device__ __forceinline__ void bsr32(uint8_t d, uint8_t s) { emit_ir(IR_BSR32, d, s); }
    __device__ __forceinline__ void bsr64(uint8_t d, uint8_t s) { emit_ir(IR_BSR64, d, s); }
    __device__ __forceinline__ void bsf32(uint8_t d, uint8_t s) { emit_ir(IR_BSF32, d, s); }
    __device__ __forceinline__ void bsf64(uint8_t d, uint8_t s) { emit_ir(IR_BSF64, d, s); }
    __device__ __forceinline__ void popcnt32(uint8_t d, uint8_t s) { emit_ir(IR_POPCNT32, d, s); }
    __device__ __forceinline__ void popcnt64(uint8_t d, uint8_t s) { emit_ir(IR_POPCNT64, d, s); }
    // __builtin_clz / __builtin_ctz: the result for a zero operand is undefined, so (unlike a bsr / bsf
    // written in inline asm, which may rely on the destination staying as it was) the op may become
    // lzcnt / tzcnt. aux = 1 says so to ir_target_select().
    __device__ __forceinline__ void bsr32_nz(uint8_t d, uint8_t s) { emit_ir(IR_BSR32, d, s, 0, 1u); }
    __device__ __forceinline__ void bsr64_nz(uint8_t d, uint8_t s) { emit_ir(IR_BSR64, d, s, 0, 1u); }
    __device__ __forceinline__ void bsf32_nz(uint8_t d, uint8_t s) { emit_ir(IR_BSF32, d, s, 0, 1u); }
    __device__ __forceinline__ void bsf64_nz(uint8_t d, uint8_t s) { emit_ir(IR_BSF64, d, s, 0, 1u); }

    __device__ __forceinline__ void movsd_rr(uint8_t d, uint8_t s) { emit_ir(IR_MOVAPS_XX, d, s); }   // (only the scalar is ever read; `movsd` would wait for the old d)
    __device__ __forceinline__ void movss_rr(uint8_t d, uint8_t s) { emit_ir(IR_MOVAPS_XX, d, s); }
    __device__ __forceinline__ void movsd_xm(uint8_t d, uint8_t b, int32_t disp) { emit_ir(IR_MOVSD_XM, d, b, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void movsd_mx(uint8_t b, int32_t disp, uint8_t s) { emit_ir(IR_MOVSD_MX, b, s, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void movss_xm(uint8_t d, uint8_t b, int32_t disp) { emit_ir(IR_MOVSS_XM, d, b, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void movss_mx(uint8_t b, int32_t disp, uint8_t s) { emit_ir(IR_MOVSS_MX, b, s, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void movq_xr(uint8_t d, uint8_t s) { emit_ir(IR_MOVQ_XR, d, s); }
    __device__ __forceinline__ void movq_rx(uint8_t d, uint8_t s) { emit_ir(IR_MOVQ_RX, d, s); }
    __device__ __forceinline__ void movd_xr(uint8_t d, uint8_t s) { emit_ir(IR_MOVD_XR, d, s); }
    __device__ __forceinline__ void movd_rx(uint8_t d, uint8_t s) { emit_ir(IR_MOVD_RX, d, s); }
    __device__ __forceinline__ void addsd(uint8_t d, uint8_t s) { emit_ir(IR_ADDSD, d, s); }
    __device__ __forceinline__ void subsd(uint8_t d, uint8_t s) { emit_ir(IR_SUBSD, d, s); }
    __device__ __forceinline__ void mulsd(uint8_t d, uint8_t s) { emit_ir(IR_MULSD, d, s); }
    __device__ __forceinline__ void divsd(uint8_t d, uint8_t s) { emit_ir(IR_DIVSD, d, s); }
    __device__ __forceinline__ void addss(uint8_t d, uint8_t s) { emit_ir(IR_ADDSS, d, s); }
    __device__ __forceinline__ void subss(uint8_t d, uint8_t s) { emit_ir(IR_SUBSS, d, s); }
    __device__ __forceinline__ void mulss(uint8_t d, uint8_t s) { emit_ir(IR_MULSS, d, s); }
    __device__ __forceinline__ void divss(uint8_t d, uint8_t s) { emit_ir(IR_DIVSS, d, s); }
    __device__ __forceinline__ void ucomisd(uint8_t d, uint8_t s) { emit_ir(IR_UCOMISD, d, s); }
    __device__ __forceinline__ void ucomiss(uint8_t d, uint8_t s) { emit_ir(IR_UCOMISS, d, s); }
    __device__ __forceinline__ void pxor_xx(uint8_t d, uint8_t s) { emit_ir(IR_PXOR_XX, d, s); }
    __device__ __forceinline__ void cvtss2sd(uint8_t d, uint8_t s) { emit_ir(IR_CVTSS2SD, d, s); }
    __device__ __forceinline__ void cvtsd2ss(uint8_t d, uint8_t s) { emit_ir(IR_CVTSD2SS, d, s); }
    __device__ __forceinline__ void cvtsi2sd64(uint8_t d, uint8_t s) { emit_ir(IR_CVTSI2SD64, d, s); }
    __device__ __forceinline__ void cvtsi2ss64(uint8_t d, uint8_t s) { emit_ir(IR_CVTSI2SS64, d, s); }
    __device__ __forceinline__ void cvttsd2si64(uint8_t d, uint8_t s) { emit_ir(IR_CVTTSD2SI64, d, s); }
    __device__ __forceinline__ void cvttss2si64(uint8_t d, uint8_t s) { emit_ir(IR_CVTTSS2SI64, d, s); }
    __device__ __forceinline__ void sqrtsd(uint8_t d, uint8_t s) { emit_ir(IR_SQRTSD, d, s); }
    __device__ __forceinline__ void sqrtss(uint8_t d, uint8_t s) { emit_ir(IR_SQRTSS, d, s); }
    // ---- loop vectoriser: one IR_VEX op (operands as in src/gpu_vec_ops.hpp) ----
    __device__ __forceinline__ void vec_insn(uint32_t insn, uint32_t l, uint8_t d, uint8_t s1, uint8_t s2, uint8_t imm8,
                                             bool mem, uint8_t base, int32_t disp) {
        if (insn == VI_VZEROUPPER && vec_mark) return;
        emit_ir(IR_VEX, d, mem || VX_FORM(vec_insn_info(insn)) == VF_GGG ? base : 0, (uint64_t)(int64_t)disp, vec_mk_aux(insn, l, s1, s2, imm8, mem) | (l ? vec_mark : 0u));
    }
    __device__ __forceinline__ bool mov_ymm(uint8_t d, uint8_t s) { if (!vec_mark) return false; emit_ir(IR_MOVAPS_XX, d, s, 0ull, 1u); return true; }      // (a copy the optimizer knows)
    uint32_t vec_mark = 0u;      // VX_YMM: see mm32_unit
    __device__ __forceinline__ void ymm_live() { if (pos && pos <= cap) ops[pos - 1u].r2 = IR_YMM_LIVE; }      // (the last op, a call or return)
    __device__ __forceinline__ void vec_legacy() { if (pos && pos <= cap) ops[pos - 1u].aux |= VX_LEGACY; }
    __device__ __forceinline__ void raw_bytes(const uint8_t* b, uint8_t n, uint8_t what = 0, uint32_t regs = 0) {
        uint8_t p = 0;
        while (p < n) {
            uint8_t chunk = (n - p > 8) ? 8 : (n - p);
            uint64_t v = 0;
            for (uint8_t k = 0; k < chunk; k++) v |= ((uint64_t)b[p + k]) << (k * 8);
            emit_ir(IR_RAW_BYTES, chunk, what, v, regs);
            p += chunk;
        }
    }
};

// ============================================================
// Kernel D2: GPU Peephole Optimizer + Compare-Branch Fusion + Hot-Local Register Allocation!
// ============================================================
// Places for code the optimizer adds (gpu_ir_search.cuh, o2v_pad)
#define O2V_ROOM 256u   // free places behind every function in the IR arena
#define O2V_PAD  72u    // ... and in the optimizer's own arrays, on top of the function's first length
struct IrFuncMeta {
    uint32_t ir_off;
    uint32_t ir_len;
    uint8_t  used_callee_mask; // bit 0=RBX, 1=R12, 2=R13, 3=R14, 4=R15
    uint8_t  vr;               // GPUCC_VREGS: 1 = opt2 stopped behind the loop stage, 2 = k_vreg is through (0 otherwise, set by k_vreg_clear)
    int32_t  callee_save_base; // negative rbp offset where callee-saved regs are stored
    uint32_t len0;             // GPUCC_VREGS: ir_len in front of the optimizer
    uint32_t frame0;           // GPUCC_VREGS: size of the frame in front of the loop stage; the slots of hoisted values lie below
    // GPUCC_O2_CHECK=1: the first promise the optimiser broke in this function (O2CHK_*, 0: none), where, which registers
    uint32_t chk = 0, chk_op = 0, chk_regs = 0;
    uint32_t chk_cap = 0, chk_len = 0;   // ops in chk_ops: the code in front of the remembered-memory stage, behind it, and the facts
    IrOp*    chk_ops = nullptr;
};
enum : uint32_t { O2CHK_BEFORE_MEM = 1, O2CHK_MEM, O2CHK_VALUES, O2CHK_RANGES, O2CHK_RANGE_EDGE, O2CHK_RANGE_TWICE, O2CHK_NOT_DONE };
__device__ __forceinline__ void o2_check_fail(IrFuncMeta* fm, uint32_t what, uint32_t op, uint32_t regs) {
    if (atomicCAS(&fm->chk, 0u, what) == 0u) { fm->chk_op = op; fm->chk_regs = regs; }
}

#if GPUCC_PARTS & (GPUCC_PART_OPT | GPUCC_PART_VREG | GPUCC_PART_HOST)  // optimizer and lowering, to the end of the file
#define GPUCC_KERNELS_IN GPUCC_PART_OPT
#include "build_parts.cuh"
#include "gpu_ir_opt2.cuh"

__device__ __forceinline__ bool ir_is_load_local(uint8_t op) {
    return op == IR_MOV_RM64 || op == IR_MOV_RM32 || op == IR_MOVSXD_RM;
}
__device__ __forceinline__ bool ir_is_store_local(uint8_t op) {
    return op == IR_MOV_MR64 || op == IR_MOV_MR32;
}

struct OptTraceRec {
    uint32_t max_kclk;
    uint32_t tu_id;
    uint32_t sym_id;
    uint32_t ir_len;
    uint32_t s0_kclk;
    uint32_t s1_kclk;
    uint32_t s2_setjmp_kclk;
    uint32_t s2_cand_kclk;
    uint32_t s2_lea_kclk;
    uint32_t s2_rew_kclk;
    uint32_t s3_kclk;
    uint32_t nc;
};

struct OptWarpSmem {
    int32_t  ht_disp[256];     // 0 = empty, <0 = negative rbp disp
    uint32_t ht_state[256];    // top 8 bits = kind (0/1/2/3/4/255), low 24 bits = uses
    int32_t  ht_lea_span[256]; // >0 = max LEA span seen at this disp (deduplicates 1,000+ identical LEAs!)
    uint32_t loop_bits[64];    // 1 bit per 64 IR ops (covers up to 131,072 ops!)
    int32_t  lea_disp[128];
    int32_t  lea_span[128];
    uint32_t n_leas;
    uint32_t lea_ovf;
    uint32_t ht_count;
    uint32_t opt2_ok;          // set by lane 0 when the function may go through opt2 (no asm, no setjmp)
    uint32_t ht_fail;          // a frame slot did not fit in the table: slot overlap can no longer be ruled out
};

__device__ inline void opt_regalloc_warp(
    uint32_t jid,
    uint32_t lane,
    OptWarpSmem& ws,
    const FuncJob* __restrict__ d_jobs,
    const TuEnv* __restrict__ d_envs,
    const char* __restrict__ d_src,
    IrOp* __restrict__ d_ir_arena,
    IrFuncMeta* __restrict__ d_meta,
    OptTraceRec* __restrict__ d_opt_tr = nullptr,
    int max_prom = 5,   // callee-saved registers Step 2C may hand out
    bool fp_prom = true)   // Step 2B' (off when o2_xslot_stage will do its work)
{
    if (d_jobs[jid].func_flags & 512u) return; // FJ_ICF_DUP: canonical representative optimizes shared IR!
    uint64_t t_all = (d_opt_tr && lane == 0) ? clock64() : 0ULL;
    IrFuncMeta& fm = d_meta[jid];
    uint32_t n = fm.ir_len;
    if (n < 4) return;
    IrOp* ops = d_ir_arena + fm.ir_off;

    uint64_t t_s0 = (d_opt_tr && lane == 0) ? clock64() : 0ULL;
    // Clear SMEM tables cooperatively (4 stores/lane for ht, 2 stores/lane for loop_bits)
    ws.loop_bits[lane]      = 0u;
    ws.loop_bits[lane + 32] = 0u;
    for (uint32_t s = lane; s < 256u; s += 32u) {
        ws.ht_disp[s]     = 0;
        ws.ht_state[s]    = 0u;
        ws.ht_lea_span[s] = 0;
    }
    if (lane == 0) { ws.n_leas = 0u; ws.lea_ovf = 0u; ws.ht_count = 0u; ws.ht_fail = 0u; }

    // Step 0a (32-lane coalesced): clear flags, detect inline-asm/barrier AND setjmp!
    const TuEnv& env = d_envs[d_jobs[jid].tu_id];
    auto cexpr_fnv = [](const char* s) constexpr -> uint64_t {
        uint64_t h = 14695981039346656037ULL;
        for (const char* p = s; *p; p++) { h ^= (uint8_t)(*p); h *= 1099511628211ULL; }
        return h;
    };
    const uint64_t H_SETJMP    = cexpr_fnv("setjmp");
    const uint64_t H__SETJMP   = cexpr_fnv("_setjmp");
    const uint64_t H_SIGSETJMP = cexpr_fnv("__sigsetjmp");
    uint32_t my_asm = 0u, my_sj = 0u, my_call = 0u;
    uint32_t nsyms = env.num_syms;
    for (uint32_t i = lane; i < n; i += 32u) {
        uint8_t op = ops[i].op;
        ops[i].flags &= (uint8_t)(0xF0u | IR_FL_PLAIN); // preserve IR_FL_PLAIN, segment prefix bits (4..5) and the loop alignment code (6..7, IR_FL_ALIGN)!
        if (op == IR_CALL_SYM || op == IR_CALL_R64) my_call = 1u;
        if (ir_is_asm(op)) { if (ir_asm_known(ops[i])) my_call = 1u; else my_asm = 1u; }
        else if (op == IR_CALL_SYM) {
            uint32_t sid = (uint32_t)ops[i].imm;
            if (sid < nsyms) {
                uint64_t nh = env.syms[sid].name_hash;
                if (nh == H_SETJMP || nh == H__SETJMP || nh == H_SIGSETJMP) my_sj = 1u;
            }
        }
    }
    bool has_asm    = (__any_sync(0xFFFFFFFFu, my_asm) != 0);
    bool has_setjmp = (__any_sync(0xFFFFFFFFu, my_sj) != 0);
    bool has_call   = (__any_sync(0xFFFFFFFFu, my_call) != 0);
    __syncwarp();

    // Step 0b (32-lane coalesced): mark branch targets (bit 0) & loop-bucket bitmask in SMEM!
    for (uint32_t i = lane; i < n; i += 32u) {
        uint8_t op = ops[i].op;
        if (op == IR_JMP || op == IR_JCC) {
            uint32_t tgt = (uint32_t)ops[i].imm;
            if (tgt < n) ops[tgt].flags |= 1u;
            if (!has_asm && !has_setjmp && tgt < i && i - tgt <= 2048u) {
                uint32_t b0 = tgt >> 6;
                uint32_t b1 = i >> 6;
                if (b1 >= 2048u) b1 = 2047u;
                for (uint32_t b = b0; b <= b1; b++) {
                    atomicOr(&ws.loop_bits[b >> 5], 1u << (b & 31u));
                }
            }
        }
    }
    __syncwarp();
    if (has_asm) return;

    // Partition [0, n) into L1-friendly tiled chunks (256 ops/lane per tile = 128 KB/tile!) for Step 1 & Step 3
    auto is_tgt_c = [&](uint32_t idx) -> bool { return (ops[idx].flags & 1u) != 0; };
    uint64_t t_s1 = (d_opt_tr && lane == 0) ? clock64() : 0ULL;

    // Step 1 (32-lane L1-tiled chunk-parallel): Peephole Push/Pop & Assignment Fusion + Compare-Branch Fusion!
    uint32_t tile_stride = (n < 256u) ? n : (32u * 256u);
    uint32_t lane_chunk  = (n < 256u) ? n : 256u;
    for (uint32_t tbase = 0; tbase < n; tbase += tile_stride) {
        uint32_t c_s = (n < 256u) ? (lane == 0u ? 0u : n) : (tbase + lane * lane_chunk);
        uint32_t c_e = (c_s + lane_chunk < n) ? (c_s + lane_chunk) : n;
        for (uint32_t i = c_s; i < c_e; i++) {
            uint8_t op = ops[i].op;
            if ((ops[i].flags & 0x30u) != 0) continue;
            // Fast 1-byte pre-filter: skip 85% of ops that cannot start 1A/1B/1C/1D!
            if (op != IR_PUSH && op != IR_LEA && op != IR_ADD_RI64 && op != IR_SUB_RI64 && op != IR_MOV_RR64 &&
                op != IR_CMP_RR64 && op != IR_CMP_RR32 && op != IR_CMP_RI64 && op != IR_CMP_RI32) continue;

            // 1A: Eliminate `ADD_RI64 r, 0` / `SUB_RI64 r, 0` / `MOV_RR r, r`
            if ((op == IR_ADD_RI64 || op == IR_SUB_RI64) && ops[i].imm == 0) {
                ops[i].op = IR_NOP; continue;
            }
            if (op == IR_MOV_RR64 && ops[i].r1 == ops[i].r2) {
                ops[i].op = IR_NOP; continue;
            }

            // 1B: Direct Local Assignment Fusion!
            if (op == IR_LEA && ops[i].r1 == RAX && ops[i].r2 == RBP && i + 4 < c_e &&
                !is_tgt_c(i+1) && !is_tgt_c(i+2) && !is_tgt_c(i+3) && !is_tgt_c(i+4) &&
                ops[i+1].op == IR_PUSH && ops[i+1].r1 == RAX &&
                ops[i+3].op == IR_POP  && ops[i+3].r1 == RCX &&
                (ops[i+4].op == IR_MOV_MR64 || ops[i+4].op == IR_MOV_MR32 || ops[i+4].op == IR_MOV_MR16 || ops[i+4].op == IR_MOV_MR8) &&
                (ops[i+4].flags & 0x30u) == 0 &&
                ops[i+4].r1 == RCX && ops[i+4].r2 == RAX && ops[i+4].imm == 0)
            {
                uint8_t mid = ops[i+2].op;
                bool safe_mid = (mid == IR_MOV_RI64 || mid == IR_MOV_RI32 || mid == IR_MOV_RM64 ||
                                 mid == IR_MOV_RM32 || mid == IR_MOVSXD_RM || mid == IR_MOVZX_RM8 ||
                                 mid == IR_MOVSX_RM8 || mid == IR_MOVZX_RM16 || mid == IR_MOVSX_RM16 ||
                                 mid == IR_LEA || mid == IR_LEA_RIP_RELOC || mid == IR_MOV_RIP_GOT || mid == IR_MOV_SYM_32S);
                if (safe_mid && ops[i+2].r1 == RAX) {
                    uint64_t disp = ops[i].imm;
                    ops[i].op = IR_NOP;
                    ops[i+1].op = IR_NOP;
                    ops[i+3].op = IR_NOP;
                    ops[i+4].r1 = RBP;
                    ops[i+4].imm = disp;
                    continue;
                }
            }

            // 1C: Binary Push/Pop Elimination + Immediate-RHS ALU Fusion!
            if (op == IR_PUSH && ops[i].r1 == RAX && i + 3 < c_e &&
                !is_tgt_c(i+1) && !is_tgt_c(i+2) && !is_tgt_c(i+3) &&
                ops[i+2].op == IR_POP && ops[i+2].r1 == RCX)
            {
                uint8_t m = ops[i+1].op;
                bool simple_load = (m == IR_MOV_RI64 || m == IR_MOV_RI32 ||
                                    ((m == IR_MOV_RM64 || m == IR_MOV_RM32 || m == IR_MOVSXD_RM ||
                                      m == IR_MOVSX_RM8 || m == IR_MOVZX_RM8 || m == IR_MOVSX_RM16 || m == IR_MOVZX_RM16) &&
                                     ops[i+1].r2 == RBP && (ops[i+1].flags & 0x30u) == 0));
                uint8_t alu = ops[i+3].op;
                if (simple_load && ops[i+1].r1 == RAX) {
                    uint8_t fl3 = ops[i+3].flags;
                    ops[i] = {IR_MOV_RR64, RCX, RAX, ops[i].flags, 0, 0};
                    ops[i+2].op = IR_NOP;
                    if ((m == IR_MOV_RI64 || m == IR_MOV_RI32) &&
                        (int64_t)ops[i+1].imm >= -2147483648LL && (int64_t)ops[i+1].imm <= 2147483647LL) {
                        uint64_t imm = ops[i+1].imm;
                        if (alu == IR_CMP_RR64 && ops[i+3].r1 == RCX && ops[i+3].r2 == RAX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_CMP_RI64, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_CMP_RR32 && ops[i+3].r1 == RCX && ops[i+3].r2 == RAX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_CMP_RI32, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_ADD_RR64 && ops[i+3].r1 == RAX && ops[i+3].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_ADD_RI64, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_AND_RR64 && ops[i+3].r1 == RAX && ops[i+3].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_AND_RI64, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_OR_RR64 && ops[i+3].r1 == RAX && ops[i+3].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_OR_RI64, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_XOR_RR64 && ops[i+3].r1 == RAX && ops[i+3].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_XOR_RI64, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_IMUL_RR64 && ops[i+3].r1 == RAX && ops[i+3].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_IMUL_RRI64, RAX, RAX, fl3, 0, imm};
                        } else if (alu == IR_SUB_RR64 && ops[i+3].r1 == RCX && ops[i+3].r2 == RAX &&
                                   i + 4 < c_e && !is_tgt_c(i+4) && ops[i+4].op == IR_MOV_RR64 &&
                                   ops[i+4].r1 == RAX && ops[i+4].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP; ops[i+4].op = IR_NOP;
                            ops[i+3] = {IR_SUB_RI64, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_ADD_RR32 && ops[i+3].r1 == RAX && ops[i+3].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_ADD_RI32, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_AND_RR32 && ops[i+3].r1 == RAX && ops[i+3].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_AND_RI32, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_OR_RR32 && ops[i+3].r1 == RAX && ops[i+3].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_OR_RI32, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_XOR_RR32 && ops[i+3].r1 == RAX && ops[i+3].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_XOR_RI32, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_SUB_RR32 && ops[i+3].r1 == RCX && ops[i+3].r2 == RAX &&
                                   i + 4 < c_e && !is_tgt_c(i+4) && ops[i+4].op == IR_MOV_RR32 &&
                                   ops[i+4].r1 == RAX && ops[i+4].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP; ops[i+4].op = IR_NOP;
                            ops[i+3] = {IR_SUB_RI32, RAX, 0, fl3, 0, imm};
                        } else if (imm < 64 && alu == IR_MOV_RR64 && ops[i+3].r1 == RDX && ops[i+3].r2 == RAX &&
                                   i + 6 < c_e && !is_tgt_c(i+4) && !is_tgt_c(i+5) && !is_tgt_c(i+6) &&
                                   ops[i+4].op == IR_MOV_RR64 && ops[i+4].r1 == RAX && ops[i+4].r2 == RCX &&
                                   ops[i+5].op == IR_MOV_RR64 && ops[i+5].r1 == RCX && ops[i+5].r2 == RDX &&
                                   (ops[i+6].op == IR_SHL_CL64 || ops[i+6].op == IR_SHR_CL64 || ops[i+6].op == IR_SAR_CL64) &&
                                   ops[i+6].r1 == RAX) {
                            uint8_t sh_op = (ops[i+6].op == IR_SHL_CL64) ? IR_SHL_I64 :
                                            (ops[i+6].op == IR_SHR_CL64) ? IR_SHR_I64 : IR_SAR_I64;
                            uint8_t fl6 = ops[i+6].flags;
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3].op = IR_NOP; ops[i+4].op = IR_NOP; ops[i+5].op = IR_NOP;
                            ops[i+6] = {sh_op, RAX, (uint8_t)imm, fl6, 0, 0};
                        }
                    }
                    continue;
                }
            }

            // 1D: Compare + SetCC + Test + JCC Branch Fusion (4 ops -> 2 ops!)
            if ((op == IR_CMP_RR64 || op == IR_CMP_RR32 || op == IR_CMP_RI64 || op == IR_CMP_RI32) &&
                i + 3 < c_e && !is_tgt_c(i+1) && !is_tgt_c(i+2) && !is_tgt_c(i+3) &&
                ops[i+1].op == IR_SETCC && ops[i+1].r2 == RAX &&
                ops[i+2].op == IR_TEST_RR64 && ops[i+2].r1 == RAX && ops[i+2].r2 == RAX &&
                ops[i+3].op == IR_JCC && (ops[i+3].r1 == CC_E || ops[i+3].r1 == CC_NE))
            {
                uint8_t cc = ops[i+1].r1;
                if (ops[i+3].r1 == CC_E) cc ^= 1;
                ops[i].flags |= 4u;
                ops[i+1].op = IR_NOP;
                ops[i+2].op = IR_NOP;
                ops[i+3].r1 = cc;
                continue;
            }
        }
    }
    __syncwarp();
    if (has_setjmp) return;
    if (lane == 0u) ws.opt2_ok = 1u;
    __syncwarp();

    uint64_t t_s2cand = (d_opt_tr && lane == 0) ? clock64() : 0ULL;

    // Step 2A (32-lane coalesced + O(1) bounded-probe SMEM hash table): Collect candidates & stack LEAs!
    auto ht_find_or_add = [&](int32_t d, bool allow_insert) -> int {
        uint32_t h = (((uint32_t)(-d) >> 2) * 2654435761u) & 255u;
        for (uint32_t step = 0; step < 16u; step++) {
            uint32_t p = (h + step) & 255u;
            int32_t cur_d = ws.ht_disp[p];
            if (cur_d == d) return (int)p;
            if (cur_d == 0) {
                if (!allow_insert || ws.ht_count >= 192u) return -1;
                int32_t prev = atomicCAS(&ws.ht_disp[p], 0, d);
                if (prev == 0) { atomicAdd(&ws.ht_count, 1u); return (int)p; }
                if (prev == d) return (int)p;
            }
        }
        return -1;
    };

    for (uint32_t i = lane; i < n; i += 32u) {
        IrOp o = ops[i];
        uint8_t op = o.op;
        if (op == IR_NOP || (o.flags & 0x30u) != 0) continue;
        int32_t d = (int32_t)(int64_t)o.imm;
        if (d >= 0) continue;
        uint8_t req_k = 0;
        int32_t lea_sp = 0;
        if (op == IR_LEA && o.r2 == RBP) {
            req_k = 255;
            lea_sp = o.aux ? (int32_t)o.aux : 1024;
        } else if (op == IR_MOV_RM64 && o.r2 == RBP) req_k = 1;
        else if (op == IR_MOV_MR64 && o.r1 == RBP) req_k = 1;
        else if (op == IR_MOVSXD_RM && o.r2 == RBP) req_k = 2;
        else if (op == IR_MOV_RM32 && o.r2 == RBP) req_k = 3;
        else if (op == IR_MOV_MR32 && o.r1 == RBP) req_k = 4;
        else if ((op == IR_MOVSX_RM8 || op == IR_MOVZX_RM8 || op == IR_MOVSX_RM16 || op == IR_MOVZX_RM16) &&
                 o.r2 == RBP) req_k = 255;
        else if ((op == IR_MOV_MR8 || op == IR_MOV_MR16) && o.r1 == RBP) req_k = 255;
        // kind 5 / 6: a slot only ever read and written as a double / as a float (see Step 2B')
        else if ((op == IR_MOVSD_XM && o.r2 == RBP) || (op == IR_MOVSD_MX && o.r1 == RBP)) req_k = 5;
        else if ((op == IR_MOVSS_XM && o.r2 == RBP) || (op == IR_MOVSS_MX && o.r1 == RBP)) req_k = 6;
        else continue;

        int slot = ht_find_or_add(d, lea_sp == 0);
        if (slot < 0 && lea_sp == 0) ws.ht_fail = 1u;
        if (lea_sp > 0) {
            if (slot >= 0) {
                // Deduplicate identical LEAs directly in SMEM hash slot!
                if (ws.ht_lea_span[slot] < lea_sp) atomicMax(&ws.ht_lea_span[slot], lea_sp);
                if ((ws.ht_state[slot] >> 24) != 255u) atomicOr(&ws.ht_state[slot], 255u << 24);
            } else {
                // LEA for a slot not in candidate table: still record deduplicated in lea_disp[128]!
                uint32_t nl = ws.n_leas;
                bool dup = false;
                for (uint32_t l = 0; l < nl && l < 128u; l++) {
                    if (ws.lea_disp[l] == d && ws.lea_span[l] >= lea_sp) { dup = true; break; }
                }
                if (!dup) {
                    uint32_t li = atomicAdd(&ws.n_leas, 1u);
                    if (li < 128u) { ws.lea_disp[li] = d; ws.lea_span[li] = lea_sp; }
                    else ws.lea_ovf = 1u;
                }
            }
            continue;
        }
        if (slot < 0) continue;
        uint32_t b = i >> 6;
        uint32_t w = (b < 2048u && (ws.loop_bits[b >> 5] & (1u << (b & 31u)))) ? 8u : 1u;
        uint32_t old = ws.ht_state[slot];
        while (true) {
            uint8_t cur_k = (uint8_t)(old >> 24);
            uint32_t cur_u = old & 0x00FFFFFFu;
            uint8_t new_k = cur_k;
            if (cur_k == 255u || req_k == 255u) new_k = 255u;
            else if (cur_k == 0u) new_k = req_k;
            else if (cur_k == 4u && (req_k == 2u || req_k == 3u)) new_k = req_k;
            else if (req_k == 4u && (cur_k == 2u || cur_k == 3u)) new_k = cur_k;
            else if (cur_k != req_k) new_k = 255u;
            uint32_t new_u = (new_k == 255u) ? 0u : ((cur_u + w > 65000u) ? 65000u : (cur_u + w));
            uint32_t nv = ((uint32_t)new_k << 24) | new_u;
            if (nv == old) break;
            uint32_t prev = atomicCAS(&ws.ht_state[slot], old, nv);
            if (prev == old) break;
            old = prev;
        }
    }
    __syncwarp();

    uint64_t t_s2lea = (d_opt_tr && lane == 0) ? clock64() : 0ULL;
    // Step 2B (32-lane parallel): Compact unique deduplicated LEAs from ht_lea_span[256] & check overlap!
    if (ws.lea_ovf == 0u) {
        for (uint32_t s = lane; s < 256u; s += 32u) {
            int32_t sp = ws.ht_lea_span[s];
            if (sp > 0) {
                uint32_t li = atomicAdd(&ws.n_leas, 1u);
                if (li < 128u) {
                    ws.lea_disp[li] = ws.ht_disp[s];
                    ws.lea_span[li] = sp;
                } else {
                    ws.lea_ovf = 1u;
                }
            }
        }
        __syncwarp();
        if (ws.lea_ovf == 0u) {
            uint32_t nleas = ws.n_leas;
            if (nleas > 0u) {
                for (uint32_t s = lane; s < 256u; s += 32u) {
                    int32_t cd = ws.ht_disp[s];
                    if (cd < 0 && (ws.ht_state[s] >> 24) != 255u) {
                        for (uint32_t l = 0; l < nleas; l++) {
                            if (cd < ws.lea_disp[l] + ws.lea_span[l] && cd + 8 > ws.lea_disp[l]) {
                                ws.ht_state[s] = (255u << 24);
                                break;
                            }
                        }
                    }
                }
            }
        }
    }
    if (ws.lea_ovf != 0u) {
        // Rare fallback (>256 distinct stack locals or >128 unique LEAs): scan ops[] in parallel
        for (uint32_t i = lane; i < n; i += 32u) {
            IrOp o = ops[i];
            if (o.op == IR_LEA && o.r2 == RBP) {
                int32_t bd = (int32_t)(int64_t)o.imm;
                if (bd < 0) {
                    int32_t span = o.aux ? (int32_t)o.aux : 1024;
                    for (uint32_t s = 0; s < 256u; s++) {
                        int32_t cd = ws.ht_disp[s];
                        if (cd < 0 && cd < bd + span && cd + 8 > bd) {
                            atomicOr(&ws.ht_state[s], 255u << 24);
                        }
                    }
                }
            }
        }
    }
    __syncwarp();

    // Floating-point accesses of slots whose address is taken: the optimizer must not rename them, and
    // the `lea`s that say so may be gone when it looks (see IR_FL_NOREG).
    if (ws.n_leas != 0u || ws.lea_ovf != 0u) {
        for (uint32_t i = lane; i < n; i += 32u) {
            const IrOp o = ops[i];
            const bool ld = (o.op == IR_MOVSD_XM || o.op == IR_MOVSS_XM) && o.r2 == RBP;
            const bool st = (o.op == IR_MOVSD_MX || o.op == IR_MOVSS_MX) && o.r1 == RBP;
            if (!ld && !st) continue;
            const int32_t d = (int32_t)(int64_t)o.imm;
            const int32_t w = (o.op == IR_MOVSD_XM || o.op == IR_MOVSD_MX) ? 8 : 4;
            bool cov = ws.lea_ovf != 0u;
            for (uint32_t l = 0; l < ws.n_leas && l < 128u && !cov; l++) cov = d < ws.lea_disp[l] + ws.lea_span[l] && d + w > ws.lea_disp[l];
            if (cov) ops[i].flags |= IR_FL_NOREG;
        }
        __syncwarp();
    }

    // Step 2B' : floating-point locals -> XMM8..XMM13, in functions that make no call.
    // Every XMM register is caller-saved, so a promoted value could not survive a call; without calls
    // nothing else in the function touches XMM8 and up (the code generator only uses XMM0..XMM7).
    // A slot qualifies when all its accesses are movsd (kind 5) or all are movss (kind 6), no LEA
    // covers it (Step 2B), and no other frame access overlaps its bytes.
    if (!has_call && fp_prom) {
        uint32_t my_fp = 0u;
        for (uint32_t s = lane; s < 256u; s += 32u) {
            const uint32_t k = ws.ht_state[s] >> 24;
            if (ws.ht_disp[s] < 0 && (k == 5u || k == 6u) && (ws.ht_state[s] & 0x00FFFFFFu) > 1u) my_fp = 1u;
        }
        // (checked rather than assumed: no op of this function mentions XMM8 or above)
        uint32_t my_hi = 0u;
        if (__any_sync(0xFFFFFFFFu, my_fp)) {
            for (uint32_t i = lane; i < n; i += 32u) {
                const O2Du du = o2_du(ops[i]);
                if ((du.use | du.def) & 0xFE000000u) my_hi = 1u;
            }
        } else my_hi = 1u;
        if (!__any_sync(0xFFFFFFFFu, my_hi) && ws.ht_fail == 0u && ws.lea_ovf == 0u) {
            int32_t fdisp[6]; uint8_t fkind[6]; int nf = 0;
            for (int r = 0; r < 6; r++) {
                uint32_t best_u = 1u; // require >=2 uses
                int32_t  best_s = -1;
                for (uint32_t s = lane; s < 256u; s += 32u) {
                    if (ws.ht_disp[s] < 0) {
                        const uint32_t st = ws.ht_state[s];
                        const uint8_t k = (uint8_t)(st >> 24);
                        const uint32_t u = st & 0x00FFFFFFu;
                        if ((k == 5u || k == 6u) && u > best_u) { best_u = u; best_s = (int32_t)s; }
                    }
                }
                for (int off = 16; off > 0; off >>= 1) {
                    uint32_t ou = __shfl_xor_sync(0xFFFFFFFFu, best_u, off);
                    int32_t  os = __shfl_xor_sync(0xFFFFFFFFu, best_s, off);
                    if (os >= 0 && (best_s < 0 || ou > best_u || (ou == best_u && os < best_s))) { best_u = ou; best_s = os; }
                }
                if (best_s < 0) break;
                const int32_t d = ws.ht_disp[best_s];
                const uint8_t k = (uint8_t)(ws.ht_state[best_s] >> 24);
                const int32_t w = (k == 5u) ? 8 : 4;
                uint32_t my_ov = 0u;
                for (uint32_t s = lane; s < 256u; s += 32u) {
                    const int32_t e = ws.ht_disp[s];
                    if (e < 0 && (int32_t)s != best_s) {
                        const uint32_t ek = ws.ht_state[s] >> 24;
                        const int32_t ew = ((ek >= 2u && ek <= 4u) || ek == 6u) ? 4 : 8;
                        if (d < e + ew && e < d + w) my_ov = 1u;
                    }
                }
                const bool ov = (__any_sync(0xFFFFFFFFu, my_ov) != 0);
                if (lane == 0) ws.ht_state[best_s] = (ov ? 255u : 254u) << 24;
                __syncwarp();
                if (!ov) { fdisp[nf] = d; fkind[nf] = k; nf++; }
            }
            if (nf > 0) {
                for (uint32_t i = lane; i < n; i += 32u) {
                    const IrOp o = ops[i];
                    if ((o.flags & 0x30u) != 0) continue;
                    const bool ld = (o.op == IR_MOVSD_XM || o.op == IR_MOVSS_XM) && o.r2 == RBP;
                    const bool st = (o.op == IR_MOVSD_MX || o.op == IR_MOVSS_MX) && o.r1 == RBP;
                    if (!ld && !st) continue;
                    const int32_t d = (int32_t)(int64_t)o.imm;
                    for (int r = 0; r < nf; r++) {
                        if (fdisp[r] == d) {
                            const uint8_t preg = (uint8_t)(XMM8 + r);
                            if (ld) ops[i] = {IR_MOVAPS_XX, o.r1, preg, o.flags, 0, 0};
                            else    ops[i] = {IR_MOVAPS_XX, preg, o.r2, o.flags, 0, 0};
                            break;
                        }
                    }
                }
            }
            __syncwarp();
        }
    }

    uint64_t t_s2rew = (d_opt_tr && lane == 0) ? clock64() : 0ULL;
    // Step 2C (32-lane warp reduction): Pick top 5 hottest eligible locals -> RBX, R12, R13, R14, R15!
    static const uint8_t CALLEE_REGS[5] = {RBX, R12, R13, R14, R15};
    int32_t prom_disp[5];
    uint8_t prom_kind[5];
    int nprom = 0;

    for (int r = 0; r < max_prom; r++) {
        uint32_t best_u = 1u; // require >=2 uses
        int32_t  best_s = -1;
        for (uint32_t s = lane; s < 256u; s += 32u) {
            if (ws.ht_disp[s] < 0) {
                uint32_t st = ws.ht_state[s];
                uint8_t k = (uint8_t)(st >> 24);
                uint32_t u = st & 0x00FFFFFFu;
                if (k >= 1u && k <= 3u && u > best_u) {
                    best_u = u;
                    best_s = (int32_t)s;
                }
            }
        }
        // Butterfly warp max reduction (deterministic tie-break on smaller slot index!)
        for (int off = 16; off > 0; off >>= 1) {
            uint32_t ou = __shfl_xor_sync(0xFFFFFFFFu, best_u, off);
            int32_t  os = __shfl_xor_sync(0xFFFFFFFFu, best_s, off);
            if (os >= 0 && (best_s < 0 || ou > best_u || (ou == best_u && os < best_s))) {
                best_u = ou;
                best_s = os;
            }
        }
        if (best_s < 0) break;
        {   // core1: the code generator reads and writes fields and elements of local aggregates in place
            // now, so a candidate can overlap a frame access at another displacement (a union member,
            // half of a 64-bit field) without any LEA to say so. Such a slot stays in memory.
            const int32_t c1_d = ws.ht_disp[best_s];
            const int32_t c1_w = ((ws.ht_state[best_s] >> 24) == 1u) ? 8 : 4;
            uint32_t c1_ov = ws.ht_fail;   // (a full table: some access is not in it)
            for (uint32_t s = lane; s < 256u; s += 32u) {
                const int32_t e = ws.ht_disp[s];
                if (e < 0 && (int32_t)s != best_s) {
                    const uint32_t ek = ws.ht_state[s] >> 24;
                    const int32_t ew = ((ek >= 2u && ek <= 4u) || ek == 6u) ? 4 : 8;
                    if (c1_d < e + ew && e < c1_d + c1_w) c1_ov = 1u;
                }
            }
            if (__any_sync(0xFFFFFFFFu, c1_ov != 0u)) {
                if (lane == 0) ws.ht_state[best_s] = (255u << 24);
                __syncwarp();
                r--;   // (terminates: every pass through here takes one entry out of the running)
                GPUCC_REJOIN();
                continue;
            }
        }
        prom_disp[nprom] = ws.ht_disp[best_s];
        prom_kind[nprom] = (uint8_t)(ws.ht_state[best_s] >> 24);
        if (lane == 0) ws.ht_state[best_s] = (254u << 24);
        __syncwarp();
        nprom++;
    }

    if (nprom == 0) {
        if (d_opt_tr && lane == 0) {
            uint64_t t_end = clock64();
            uint32_t kclk = (uint32_t)((t_end - t_all) >> 10);
            if (kclk > atomicMax(&d_opt_tr->max_kclk, kclk)) {
                d_opt_tr->tu_id = d_jobs[jid].tu_id; d_opt_tr->sym_id = d_jobs[jid].sym_id; d_opt_tr->ir_len = n;
                d_opt_tr->s0_kclk = (uint32_t)((t_s1 - t_s0) >> 10);
                d_opt_tr->s1_kclk = (uint32_t)((t_s2cand - t_s1) >> 10);
                d_opt_tr->s2_setjmp_kclk = 0u;
                d_opt_tr->s2_cand_kclk = (uint32_t)((t_s2lea - t_s2cand) >> 10);
                d_opt_tr->s2_lea_kclk = (uint32_t)((t_s2rew - t_s2lea) >> 10);
                d_opt_tr->s2_rew_kclk = 0u; d_opt_tr->s3_kclk = 0u; d_opt_tr->nc = ws.n_leas;
            }
        }
        return;
    }

    uint32_t used_mask = 0u;
    if (lane == 0) {
        for (uint32_t i = 0; i < 8u && i < n; i++) {
            if (ops[i].op == IR_PROLOGUE_SUB_RSP) {
                uint32_t orig_frame = (uint32_t)ops[i].imm;
                uint32_t save_bytes = ((uint32_t)nprom * 8u + 15u) & ~15u;
                ops[i].imm = orig_frame + save_bytes;
                fm.callee_save_base = -(int32_t)(orig_frame + 8);
                used_mask = (1u << nprom) - 1u;
                fm.used_callee_mask = (uint8_t)used_mask;
                break;
            }
        }
    }
    used_mask = __shfl_sync(0xFFFFFFFFu, used_mask, 0);
    if (used_mask == 0u) return;

    // Step 2D (32-lane coalesced): Rewrite promoted local accesses using prom_disp[0..4] in REGISTERS!
    for (uint32_t i = lane; i < n; i += 32u) {
        IrOp o = ops[i];
        uint8_t op = o.op;
        if ((o.flags & 0x30u) != 0) continue;
        if ((op == IR_MOV_RM64 || op == IR_MOVSXD_RM || op == IR_MOV_RM32) && o.r2 == RBP) {
            int32_t d = (int32_t)(int64_t)o.imm;
            for (int r = 0; r < nprom; r++) {
                if (prom_disp[r] == d) {
                    uint8_t preg = CALLEE_REGS[r];
                    if (op == IR_MOV_RM64) ops[i] = {IR_MOV_RR64, o.r1, preg, o.flags, 0, 0};
                    else if (op == IR_MOVSXD_RM) ops[i] = {IR_MOVSXD_RR, o.r1, preg, o.flags, 0, 0};
                    else ops[i] = {IR_MOV_RR32, o.r1, preg, o.flags, 0, 0};
                    break;
                }
            }
        } else if ((op == IR_MOV_MR64 || op == IR_MOV_MR32) && o.r1 == RBP) {
            int32_t d = (int32_t)(int64_t)o.imm;
            for (int r = 0; r < nprom; r++) {
                if (prom_disp[r] == d) {
                    uint8_t preg = CALLEE_REGS[r];
                    if (op == IR_MOV_MR64) ops[i] = {IR_MOV_RR64, preg, o.r2, o.flags, 0, 0};
                    else if (prom_kind[r] == 2) ops[i] = {IR_MOVSXD_RR, preg, o.r2, o.flags, 0, 0};
                    else ops[i] = {IR_MOV_RR32, preg, o.r2, o.flags, 0, 0};
                    break;
                }
            }
        }
    }
    __syncwarp();

    uint64_t t_s3 = (d_opt_tr && lane == 0) ? clock64() : 0ULL;
    // Step 3 (32-lane L1-tiled chunk-parallel): Post-RegAlloc Peephole Pass!
    auto is_prom_reg = [](uint8_t r) -> bool {
        return r == RBX || r == R12 || r == R13 || r == R14 || r == R15;
    };
    auto is_load_from_prom = [&](const IrOp& o) -> bool {
        return (o.op == IR_MOV_RR64 || o.op == IR_MOV_RR32 || o.op == IR_MOVSXD_RR) &&
               o.r1 == RAX && is_prom_reg(o.r2);
    };
    for (uint32_t tbase = 0; tbase < n; tbase += tile_stride) {
        uint32_t c_s = (n < 256u) ? (lane == 0u ? 0u : n) : (tbase + lane * lane_chunk);
        uint32_t c_e = (c_s + lane_chunk < n) ? (c_s + lane_chunk) : n;
        for (uint32_t i = c_s; i < c_e; i++) {
            uint8_t op = ops[i].op;
            if ((ops[i].flags & 0x30u) != 0) continue;
            if (op != IR_MOV_RR64 && op != IR_MOV_RR32 && op != IR_MOVSXD_RR) continue;

            // 3A: Store-reload / copy-back elimination
            if (i + 1 < c_e && !is_tgt_c(i+1) &&
                ((op == IR_MOV_RR64 && ops[i+1].op == IR_MOV_RR64) ||
                 (op == IR_MOV_RR32 && ops[i+1].op == IR_MOV_RR32)) &&
                ops[i].r1 == ops[i+1].r2 && ops[i].r2 == ops[i+1].r1) {
                ops[i+1].op = IR_NOP;
                continue;
            }

            // 3B: `MOV RAX, p; CMP_RI64/32 RAX, imm` (flags&4) -> `CMP_RI p, imm`
            if (is_load_from_prom(ops[i]) && i + 1 < c_e && !is_tgt_c(i+1) &&
                (ops[i+1].op == IR_CMP_RI64 || ops[i+1].op == IR_CMP_RI32) &&
                ops[i+1].r1 == RAX && (ops[i+1].flags & 4u)) {
                uint8_t p = ops[i].r2;
                ops[i].op = IR_NOP;
                ops[i+1].r1 = p;
                continue;
            }

            // 3C/3D: Promoted-register binary compare/ALU fusion
            if (is_load_from_prom(ops[i]) && i + 4 < c_e &&
                !is_tgt_c(i+1) && !is_tgt_c(i+2) && !is_tgt_c(i+3) && !is_tgt_c(i+4) &&
                ops[i+1].op == IR_MOV_RR64 && ops[i+1].r1 == RCX && ops[i+1].r2 == RAX &&
                is_load_from_prom(ops[i+2]) && ops[i+3].op == IR_NOP) {
                uint8_t p1 = ops[i].r2;
                uint8_t p2 = ops[i+2].r2;
                uint8_t op4 = ops[i+4].op;
                if ((op4 == IR_CMP_RR64 || op4 == IR_CMP_RR32) &&
                    ops[i+4].r1 == RCX && ops[i+4].r2 == RAX && (ops[i+4].flags & 4u)) {
                    ops[i].op = IR_NOP; ops[i+1].op = IR_NOP; ops[i+2].op = IR_NOP;
                    ops[i+4].r1 = p1; ops[i+4].r2 = p2;
                    continue;
                }
                if ((op4 == IR_ADD_RR64 || op4 == IR_ADD_RR32 || op4 == IR_AND_RR64 || op4 == IR_AND_RR32 ||
                     op4 == IR_OR_RR64  || op4 == IR_OR_RR32  || op4 == IR_XOR_RR64 || op4 == IR_XOR_RR32 ||
                     op4 == IR_IMUL_RR64 || op4 == IR_IMUL_RR32) &&
                    ops[i+4].r1 == RAX && ops[i+4].r2 == RCX) {
                    ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                    ops[i+4].r2 = p1;
                    continue;
                }
                if (i + 5 < c_e && !is_tgt_c(i+5) &&
                    ((op4 == IR_SUB_RR64 && ops[i+5].op == IR_MOV_RR64) ||
                     (op4 == IR_SUB_RR32 && ops[i+5].op == IR_MOV_RR32)) &&
                    ops[i+4].r1 == RCX && ops[i+4].r2 == RAX &&
                    ops[i+5].r1 == RAX && ops[i+5].r2 == RCX) {
                    ops[i+1].op = IR_NOP; ops[i+2].op = IR_NOP; ops[i+5].op = IR_NOP;
                    ops[i+4].r1 = RAX; ops[i+4].r2 = p2;
                    continue;
                }
            }

            // 3E: Direct in-place promoted-register update
            if (op == IR_MOV_RR64 && ops[i].r1 == RAX && is_prom_reg(ops[i].r2) &&
                i + 2 < c_e && !is_tgt_c(i+1) && !is_tgt_c(i+2) &&
                (ops[i+1].op == IR_ADD_RI64 || ops[i+1].op == IR_SUB_RI64) && ops[i+1].r1 == RAX &&
                ops[i+2].op == IR_MOV_RR64 && ops[i+2].r1 == ops[i].r2 && ops[i+2].r2 == RAX) {
                uint8_t p = ops[i].r2;
                uint8_t aop = ops[i+1].op;
                uint64_t imm = ops[i+1].imm;
                ops[i]   = {aop, p, 0, ops[i].flags, 0, imm};
                ops[i+1] = {IR_MOV_RR64, RAX, p, 0, 0, 0};
                ops[i+2].op = IR_NOP;
                continue;
            }
        }
    }
    __syncwarp();
    if (d_opt_tr && lane == 0) {
        uint64_t t_end = clock64();
        uint32_t kclk = (uint32_t)((t_end - t_all) >> 10);
        if (kclk > atomicMax(&d_opt_tr->max_kclk, kclk)) {
            d_opt_tr->tu_id = d_jobs[jid].tu_id; d_opt_tr->sym_id = d_jobs[jid].sym_id; d_opt_tr->ir_len = n;
            d_opt_tr->s0_kclk = (uint32_t)((t_s1 - t_s0) >> 10);
            d_opt_tr->s1_kclk = (uint32_t)((t_s2cand - t_s1) >> 10);
            d_opt_tr->s2_setjmp_kclk = 0u;
            d_opt_tr->s2_cand_kclk = (uint32_t)((t_s2lea - t_s2cand) >> 10);
            d_opt_tr->s2_lea_kclk = (uint32_t)((t_s2rew - t_s2lea) >> 10);
            d_opt_tr->s2_rew_kclk = (uint32_t)((t_s3 - t_s2rew) >> 10);
            d_opt_tr->s3_kclk = (uint32_t)((t_end - t_s3) >> 10);
            d_opt_tr->nc = ws.n_leas;
        }
    }
}

// Longest function and total IR length of the batch, into ctl[O2C_MAX_LEN] and ctl[O2C_SUM_LEN]
// (both zero before).
__global__ void k_opt2_measure(const IrFuncMeta* __restrict__ d_meta, const uint32_t* __restrict__ d_sorted_job_idx,
                               uint32_t num_jobs, uint32_t* __restrict__ ctl) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_jobs) return;
    const uint32_t len = d_meta[d_sorted_job_idx ? d_sorted_job_idx[i] : i].ir_len;
    if (len > ctl[O2C_MAX_LEN]) atomicMax(ctl + O2C_MAX_LEN, len);
    if (len) atomicAdd(ctl + O2C_SUM_LEN, len);
}

__global__ void k_arch_d_opt_regalloc(
    const FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_sorted_job_idx,
    const TuEnv* __restrict__ d_envs,
    const char* __restrict__ d_src,
    uint32_t num_jobs,
    uint32_t* __restrict__ d_next_job,
    IrOp* __restrict__ d_ir_arena,
    IrFuncMeta* __restrict__ d_meta,
    OptTraceRec* __restrict__ d_opt_tr = nullptr,
    uint32_t* __restrict__ d_opt2_scratch = nullptr,   // one word per IR op, or null to skip opt2
    uint32_t opt2_passes = 0xFFFFu, uint32_t opt2_lo = 0u, uint32_t opt2_hi = 0xFFFFFFFFu,
    O2Pre* __restrict__ d_opt2_pre = nullptr,             // opt2 scratch, handed out through ctl[O2C_PRE_BUMP]
    // Functions of at least opt2_big_min IR ops are left to k_opt2_big while its list
    // (ctl[O2C_BIG_CNT] entries of {ir_off, ir_len, pre_off, ret_use} from ctl[O2C_LIST]) has room.
    uint32_t* __restrict__ d_opt2_ctl = nullptr,
    uint32_t opt2_big_min = 0xFFFFFFFFu, uint32_t opt2_big_cap = 0u,
    uint32_t* __restrict__ d_opt2_slot = nullptr,          // O2S_W words per O2Pre record (frame-slot stage), or null
    uint32_t* __restrict__ d_opt2_work = nullptr,          // O2S_WORK words per warp of this kernel
    int max_prom = 5,                                      // callee-saved registers for the old promotion (Step 2C)
    uint32_t opt2_passes2 = O2B_DEFAULT,                   // GPUCC_OPT2B (see O2B_* in gpu_ir_opt2.cuh)
    uint32_t opt2_tgt = 4u,                                // o2_target_word()
    uint32_t* __restrict__ d_ir_facts = nullptr,           // F: one word per op of the IR arena (IRF_*), or null
    uint64_t opt2_sw = 0u)                                 // O2_SW_*
{
    __shared__ OptWarpSmem s_warps[4];
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane    = threadIdx.x & 31u;
    OptWarpSmem& ws  = s_warps[warp_id];
    while (true) {
        uint32_t slot = 0u;
        if (lane == 0u) slot = atomicAdd(d_next_job, 1u);
        slot = __shfl_sync(0xFFFFFFFFu, slot, 0);
        if (slot >= num_jobs) break;
        uint32_t jid = d_sorted_job_idx ? d_sorted_job_idx[slot] : slot;
        if (lane == 0u) ws.opt2_ok = 0u;
        __syncwarp();
        opt_regalloc_warp(jid, lane, ws, d_jobs, d_envs, d_src, d_ir_arena, d_meta, d_opt_tr, max_prom,
                         !(d_opt2_scratch && d_opt2_slot && d_opt2_work && (opt2_tgt & O2_TGT_XSLOT) && slot >= opt2_lo && slot < opt2_hi));
        __syncwarp();
        if (d_opt2_scratch && ws.opt2_ok && slot >= opt2_lo && slot < opt2_hi) {
            const uint32_t o2_off = d_meta[jid].ir_off, o2_len = d_meta[jid].ir_len;
            // What a RET of this function hands back, from its type (0 = unknown: assume everything).
            uint32_t ret_use = 0u;
            if (!(d_jobs[jid].func_flags & 256u)) {   // not for functions whose types live in a PCH environment
                const TuEnv& renv = d_envs[d_jobs[jid].tu_id];
                const uint32_t ftid = d_jobs[jid].type_id;
                if (ftid < renv.num_types && renv.types[ftid].kind == TY_FUNC && renv.types[ftid].base < renv.num_types) {
                    const uint8_t rk = renv.types[renv.types[ftid].base].kind;
                    if (rk == TY_VOID) ret_use = O2_FLAGS;
                    else if ((rk >= TY_BOOL && rk <= TY_U64) || rk == TY_PTR || rk == TY_ENUM) ret_use = O2_FLAGS | O2_G(RAX);
                    else if (rk == TY_F32 || rk == TY_F64) ret_use = O2_FLAGS | o2_x(XMM0);
                }
            }
            // this function's part of the O2Pre buffer, and its place in the list for k_opt2_big
            uint32_t pre_off = 0u, big_k = 0xFFFFFFFFu;
            if (lane == 0u) {
                pre_off = atomicAdd(d_opt2_ctl + O2C_PRE_BUMP, o2_len);
                if (o2_len >= opt2_big_min) big_k = atomicAdd(d_opt2_ctl + O2C_BIG_CNT, 1u);
            }
            pre_off = __shfl_sync(0xFFFFFFFFu, pre_off, 0);
            big_k   = __shfl_sync(0xFFFFFFFFu, big_k, 0);
            if (big_k < opt2_big_cap) {
                if (lane == 0u) {
                    uint32_t* e = d_opt2_ctl + O2C_LIST + O2C_ENT * big_k;
                    e[0] = o2_off; e[1] = o2_len; e[2] = pre_off; e[3] = ret_use; e[4] = jid;
                }
            } else {
                opt2_warp(lane, d_ir_arena + o2_off, o2_len, d_opt2_scratch + o2_off, d_opt2_pre + pre_off, opt2_passes, ret_use,
                          d_opt2_slot ? d_opt2_slot + O2S_W * (size_t)pre_off : nullptr, d_meta + jid,
                          d_opt2_work ? d_opt2_work + O2S_WORK * (size_t)(blockIdx.x * 4u + warp_id) : nullptr, opt2_passes2, opt2_tgt,
                          d_ir_facts ? d_ir_facts + o2_off : nullptr, opt2_sw);
            }
        }
        GPUCC_REJOIN();
    }
}

// ============================================================
// Kernel D3: 32-Lane Warp-Cooperative x86-64 Machine Code Lowering!
// ============================================================
__device__ __forceinline__ void emit_one_ir_op(const IrOp& o_in, const IrFuncMeta& fm, X64Asm& a) {
    static const uint8_t CALLEE_REGS[5] = {RBX, R12, R13, R14, R15};
    IrOp o = o_in;
    if (o.op == IR_ABSMEM) {
        const int32_t d = ir_absmem_disp(o_in);
        const uint8_t ix = (uint8_t)((o.aux >> 20) & 15u);
        const bool one = ((o.aux >> 24) & 3u) == 0u;      // one: the index takes the place of the base
        o.aux = (o.aux & 0x0FFFFFFFu) | (one ? (uint32_t)ix << 28 : 0u);                     // (else base register 0: no REX bit)
        o = ir_ripmem_plain(o);
        if (one) o.aux = 0u;
        if (ir_is_k(o.op)) {
            const uint32_t iw = ir_k_encode(a, o, 2u);
            a.add_reloc(a.pos - 4u - iw, (uint32_t)o_in.imm, d, R_X86_64_32S, REL_SYM);
            return;
        }
        a.rip_sym = (uint32_t)o_in.imm; a.rip_on = 2u;
    } else if (o.op == IR_RIPMEM) {
        o.aux &= 0x0FFFFFFFu;                       // (base register 0: no REX bit)
        o = ir_ripmem_plain(o);
        const int32_t d = ir_ripmem_disp(o_in);
        if (ir_is_k(o.op)) {
            const uint32_t iw = ir_k_encode(a, o, 1u);
            a.add_reloc(a.pos - 4u - iw, (uint32_t)o_in.imm, d - 4 - (int32_t)iw, R_X86_64_PC32, REL_SYM);
            return;
        }
        a.rip_sym = (uint32_t)o_in.imm; a.rip_on = 1u;
    }
    if (ir_has_idx(o)) a.set_next_index(ir_idx_reg(o), ir_idx_scale(o));
    switch (o.op) {
            case IR_LEA_IDX:   a.lea(o.r1, o.r2, (int32_t)(int64_t)o.imm); break;
            case IR_MOVAPS_XX: if (o.aux & 1u) vec_encode(a, o.r1, 0u, 0, vec_mk_aux(VI_VMOVAPS, 1u, 0u, o.r2, 0u, false)); else a.movaps_xx(o.r1, o.r2); break;
            case IR_VEX:       vec_encode(a, o.r1, o.r2, (int32_t)(int64_t)o.imm, o.aux); break;   // loop vectoriser
            case IR_SHLX64: case IR_SHRX64: case IR_SARX64: case IR_SHLX32: case IR_SHRX32: case IR_SARX32:
            case IR_RORX32: case IR_RORX64: case IR_ANDN32: case IR_ANDN64:
            case IR_LZCNT32: case IR_LZCNT64: case IR_TZCNT32: case IR_TZCNT64:
            case IR_MOVBE_RM32: case IR_MOVBE_RM64: case IR_RORX_RM32: case IR_RORX_RM64:
            case IR_LEA32: case IR_SHL_I32: case IR_SHR_I32: case IR_SAR_I32: case IR_IMUL_RRI32: case IR_BZHI64: case IR_BZHI32: case IR_CMP8_RI: case IR_CMP8_RR: case IR_BLSR64: case IR_BLSR32: case IR_ROT16: case IR_ROT32: case IR_ROT64:
                ir_emit_target_op(a, o); break;
            default:
                if (ir_is_k(o.op)) { a.idx_reg = 0xFFu; ir_k_encode(a, o); }   // combiner: memory-operand ops
                break;
            case IR_CMOV64:    a.cmov64((uint8_t)o.imm, o.r1, o.r2); break;
            case IR_ROL32_I:   a.rol_i(false, o.r1, o.r2); break;
            case IR_ROL64_I:   a.rol_i(true, o.r1, o.r2); break;
            case IR_NOP:
            case IR_FRAME_KILL:
            case IR_ASM_BARRIER:
            case IR_INLINE_ASM:
            case IR_CLABEL: break;
            case IR_RAW_BYTES:
                for (uint8_t k = 0; k < o.r1; k++) a.emit8((uint8_t)(o.imm >> (k * 8)));
                break;
            case IR_UD2: a.ud2(); break;
            case IR_UD2_P32: ir_emit_ud2_p32(a, o.r1); break;
            case IR_P32_DEC: case IR_P32_ENC: ir_emit_p32(a, o); break;
            case IR_RET: if (o.r2 == IR_YMM_CLEAR) vec_encode(a, 0u, 0u, 0, VI_VZEROUPPER); a.ret(); break;
            case IR_LEAVE:
                if (o.r1 != 0) {   // core1: frameless function (o2c_frame_stage): pops instead of `leave`
                    if (o.r1 == 2) a.pop(RCX);
                    for (int r = 4; r >= 0; r--) if (fm.used_callee_mask & (1u << r)) a.pop(CALLEE_REGS[r]);
                    break;
                }
                // Restore callee-saved registers before `leave; ret`!
                if (fm.used_callee_mask) {
                    int slot = 0;
                    for (int r = 0; r < 5; r++) {
                        if (fm.used_callee_mask & (1u << r)) {
                            a.mov_rm64(CALLEE_REGS[r], RBP, fm.callee_save_base - slot * 8);
                            slot++;
                        }
                    }
                }
                a.leave();
                break;
            case IR_PROLOGUE_SUB_RSP:
                if (o.r2 != 0) {   // core1: frameless function: callee-saved registers are pushed, r2 == 2: one more push aligns rsp for calls
                    for (int r = 0; r < 5; r++) if (fm.used_callee_mask & (1u << r)) a.push(CALLEE_REGS[r]);
                    if (o.r2 == 2) a.push(RAX);
                    break;
                }
                if (o.imm != 0) {
                    a.rex(true, 0, 0, RSP); a.emit8(0x81); a.modrm(3, 5, RSP); a.emit32((uint32_t)o.imm);
                }
                // Save callee-saved registers right after allocating stack frame!
                if (fm.used_callee_mask) {
                    int slot = 0;
                    for (int r = 0; r < 5; r++) {
                        if (fm.used_callee_mask & (1u << r)) {
                            a.mov_mr64(RBP, fm.callee_save_base - slot * 8, CALLEE_REGS[r]);
                            slot++;
                        }
                    }
                }
                break;
            case IR_PUSH: a.push(o.r1); break;
            case IR_POP:  a.pop(o.r1); break;
            case IR_MOV_RR64: a.mov_rr64(o.r1, o.r2); break;
            case IR_MOV_RR32: a.mov_rr32(o.r1, o.r2); break;
            case IR_MOV_RI64: a.mov_ri64(o.r1, o.imm); break;
            case IR_MOV_RI32: a.mov_ri32(o.r1, (uint32_t)o.imm); break;
            case IR_RESTORE64: a.mov_rm64(o.r1, o.r2, (int32_t)(int64_t)o.imm); break;
            case IR_MOV_RM64:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.mov_rm64(o.r1, o.r2, (int32_t)(int64_t)o.imm); break; }
            case IR_MOV_RM32:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.mov_rm32(o.r1, o.r2, (int32_t)(int64_t)o.imm); break; }
            case IR_MOVSXD_RM:  { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.movsxd_rm(o.r1, o.r2, (int32_t)(int64_t)o.imm); break; }
            case IR_MOVSX_RM8:  { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.movsx_rm8(o.r1, o.r2, (int32_t)(int64_t)o.imm); break; }
            case IR_MOVZX_RM8:  { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.movzx_rm8(o.r1, o.r2, (int32_t)(int64_t)o.imm); break; }
            case IR_MOVSX_RM16: { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.movsx_rm16(o.r1, o.r2, (int32_t)(int64_t)o.imm); break; }
            case IR_MOVZX_RM16: { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.movzx_rm16(o.r1, o.r2, (int32_t)(int64_t)o.imm); break; }
            case IR_MOV_MR64:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.mov_mr64(o.r1, (int32_t)(int64_t)o.imm, o.r2); break; }
            case IR_MOV_MR32:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.mov_mr32(o.r1, (int32_t)(int64_t)o.imm, o.r2); break; }
            case IR_MOV_MR16:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.mov_mr16(o.r1, (int32_t)(int64_t)o.imm, o.r2); break; }
            case IR_MOV_MR8:    { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.mov_mr8(o.r1,  (int32_t)(int64_t)o.imm, o.r2); break; }
            case IR_MOVSX_RR8:  a.movsx_rr8(o.r1, o.r2); break;
            case IR_MOVZX_RR8:  a.movzx_rr8(o.r1, o.r2); break;
            case IR_MOVSX_RR16: a.movsx_rr16(o.r1, o.r2); break;
            case IR_MOVZX_RR16: a.movzx_rr16(o.r1, o.r2); break;
            case IR_MOVSXD_RR:  a.movsxd_rr(o.r1, o.r2); break;
            case IR_LEA:        a.lea(o.r1, o.r2, (int32_t)(int64_t)o.imm); break;
            case IR_LEA_RIP_RELOC: if (!(o.imm & IR_SYM_FOLDED)) a.lea_rip_reloc(o.r1, (uint32_t)o.imm, (int32_t)o.aux, o.r2); break;
            case IR_PROF_INC:      a.prof_inc((uint32_t)o.imm); break;
            case IR_MOV_RIP_GOT:   a.mov_rip_got(o.r1, (uint32_t)o.imm, o.r2); break;
            case IR_MOV_SYM_32S:   a.mov_sym_32s(o.r1, (uint32_t)o.imm); break;
            case IR_ADD_RR64: a.add_rr64(o.r1, o.r2); break;
            case IR_SUB_RR64: a.sub_rr64(o.r1, o.r2); break;
            case IR_AND_RR64: a.and_rr64(o.r1, o.r2); break;
            case IR_OR_RR64:  a.or_rr64(o.r1, o.r2); break;
            case IR_XOR_RR64: a.xor_rr64(o.r1, o.r2); break;
            case IR_CMP_RR64: a.cmp_rr64(o.r1, o.r2); break;
            case IR_TEST_RR64: a.test_rr64(o.r1, o.r2); break;
            case IR_ADD_RR32: a.add_rr32(o.r1, o.r2); break;
            case IR_SUB_RR32: a.sub_rr32(o.r1, o.r2); break;
            case IR_AND_RR32: a.and_rr32(o.r1, o.r2); break;
            case IR_OR_RR32:  a.or_rr32(o.r1, o.r2); break;
            case IR_XOR_RR32: a.xor_rr32(o.r1, o.r2); break;
            case IR_CMP_RR32: a.cmp_rr32(o.r1, o.r2); break;
            case IR_TEST_RR32: a.test_rr32(o.r1, o.r2); break;
            case IR_ADD_RI64: a.add_ri64(o.r1, (int32_t)(int64_t)o.imm); break;
            case IR_OR_RI64:  a.or_ri64(o.r1,  (int32_t)(int64_t)o.imm); break;
            case IR_AND_RI64: a.and_ri64(o.r1, (int32_t)(int64_t)o.imm); break;
            case IR_SUB_RI64: a.sub_ri64(o.r1, (int32_t)(int64_t)o.imm); break;
            case IR_XOR_RI64: a.xor_ri64(o.r1, (int32_t)(int64_t)o.imm); break;
            case IR_CMP_RI64: a.cmp_ri64(o.r1, (int32_t)(int64_t)o.imm); break;
            case IR_ADD_RI32: a.add_ri32(o.r1, (int32_t)(int64_t)o.imm); break;
            case IR_OR_RI32:  a.or_ri32(o.r1,  (int32_t)(int64_t)o.imm); break;
            case IR_AND_RI32: a.and_ri32(o.r1, (int32_t)(int64_t)o.imm); break;
            case IR_SUB_RI32: a.sub_ri32(o.r1, (int32_t)(int64_t)o.imm); break;
            case IR_XOR_RI32: a.xor_ri32(o.r1, (int32_t)(int64_t)o.imm); break;
            case IR_CMP_RI32: a.cmp_ri32(o.r1, (int32_t)(int64_t)o.imm); break;
            case IR_IMUL_RR64: a.imul_rr64(o.r1, o.r2); break;
            case IR_IMUL_RR32: a.imul_rr32(o.r1, o.r2); break;
            case IR_IMUL_RRI64: a.imul_rri64(o.r1, o.r2, (int32_t)(int64_t)o.imm); break;
            case IR_CQO: a.cqo(); break;
            case IR_CDQ: a.cdq(); break;
            case IR_IDIV64: a.idiv64(o.r1); break;
            case IR_DIV64:  a.div64(o.r1); break;
            case IR_MUL64:  a.mul64(o.r1); break;
            case IR_IDIV32: a.idiv32(o.r1); break;
            case IR_DIV32:  a.div32(o.r1); break;
            case IR_NEG64:  a.neg64(o.r1); break;
            case IR_NOT64:  a.not64(o.r1); break;
            case IR_NEG32:  a.neg32(o.r1); break;
            case IR_NOT32:  a.not32(o.r1); break;
            case IR_SHL_CL64: a.shl_cl64(o.r1); break;
            case IR_SHR_CL64: a.shr_cl64(o.r1); break;
            case IR_SAR_CL64: a.sar_cl64(o.r1); break;
            case IR_SHL_CL32: a.shl_cl32(o.r1); break;
            case IR_SHR_CL32: a.shr_cl32(o.r1); break;
            case IR_SAR_CL32: a.sar_cl32(o.r1); break;
            case IR_SHL_I64:  a.shl_i64(o.r1, o.r2); break;
            case IR_SHR_I64:  a.shr_i64(o.r1, o.r2); break;
            case IR_SAR_I64:  a.sar_i64(o.r1, o.r2); break;
            case IR_SETCC:    a.setcc(o.r1, o.r2); break;
            case IR_JMP:      a.jmp_rel32(0); break;
            case IR_JCC:      if (o.r1 == IR_CC_JTAB) a.emit32(0u); else a.jcc_rel32(o.r1, 0); break;
            case IR_JTAB:     ir_emit_jtab(a, o.r1, o.r2); break;
            case IR_FPC:      ir_emit_fpc(a, o); break;
            case IR_CALL_SYM: if (o.r2 == IR_YMM_CLEAR) vec_encode(a, 0u, 0u, 0, VI_VZEROUPPER); a.call_sym((uint32_t)o.imm); break;
            case IR_CALL_R64: if (o.r2 == IR_YMM_CLEAR) vec_encode(a, 0u, 0u, 0, VI_VZEROUPPER); a.call_r64(o.r1); break;
            case IR_REP_MOVSB: a.rep_movsb(); break;
            case IR_REP_STOSB: a.rep_stosb(); break;
            case IR_X87: ir_emit_x87(a, o.r1); break;
            case IR_BSWAP32:  a.bswap32(o.r1); break;
            case IR_BSWAP64:  a.bswap64(o.r1); break;
            case IR_BSR32:    a.bsr32(o.r1, o.r2); break;
            case IR_BSR64:    a.bsr64(o.r1, o.r2); break;
            case IR_BSF32:    a.bsf32(o.r1, o.r2); break;
            case IR_BSF64:    a.bsf64(o.r1, o.r2); break;
            case IR_POPCNT32: a.popcnt32(o.r1, o.r2); break;
            case IR_POPCNT64: a.popcnt64(o.r1, o.r2); break;
            case IR_MOVSD_RR: a.movsd_rr(o.r1, o.r2); break;
            case IR_MOVSS_RR: a.movss_rr(o.r1, o.r2); break;
            case IR_MOVSD_XM: a.movsd_xm(o.r1, o.r2, (int32_t)(int64_t)o.imm); break;
            case IR_MOVSD_MX: a.movsd_mx(o.r1, (int32_t)(int64_t)o.imm, o.r2); break;
            case IR_MOVSS_XM: a.movss_xm(o.r1, o.r2, (int32_t)(int64_t)o.imm); break;
            case IR_MOVSS_MX: a.movss_mx(o.r1, (int32_t)(int64_t)o.imm, o.r2); break;
            case IR_MOVQ_XR:  a.movq_xr(o.r1, o.r2); break;
            case IR_MOVQ_RX:  a.movq_rx(o.r1, o.r2); break;
            case IR_MOVD_XR:  a.movd_xr(o.r1, o.r2); break;
            case IR_MOVD_RX:  a.movd_rx(o.r1, o.r2); break;
            case IR_ADDSD:    a.addsd(o.r1, o.r2); break;
            case IR_SUBSD:    a.subsd(o.r1, o.r2); break;
            case IR_MULSD:    a.mulsd(o.r1, o.r2); break;
            case IR_DIVSD:    a.divsd(o.r1, o.r2); break;
            case IR_ADDSS:    a.addss(o.r1, o.r2); break;
            case IR_SUBSS:    a.subss(o.r1, o.r2); break;
            case IR_MULSS:    a.mulss(o.r1, o.r2); break;
            case IR_DIVSS:    a.divss(o.r1, o.r2); break;
            case IR_UCOMISD:  a.ucomisd(o.r1, o.r2); break;
            case IR_UCOMISS:  a.ucomiss(o.r1, o.r2); break;
            case IR_PXOR_XX:  a.pxor_xx(o.r1, o.r2); break;
            case IR_CVTSS2SD: a.cvtss2sd(o.r1, o.r2); break;
            case IR_CVTSD2SS: a.cvtsd2ss(o.r1, o.r2); break;
            case IR_CVTSI2SD64: a.cvtsi2sd64(o.r1, o.r2); break;
            case IR_CVTSI2SS64: a.cvtsi2ss64(o.r1, o.r2); break;
            case IR_CVTTSD2SI64: a.cvttsd2si64(o.r1, o.r2); break;
            case IR_CVTTSS2SI64: a.cvttss2si64(o.r1, o.r2); break;
            case IR_SQRTSD:   a.sqrtsd(o.r1, o.r2); break;
            case IR_SQRTSS:   a.sqrtss(o.r1, o.r2); break;
            case IR_MINSD: case IR_MAXSD: case IR_MINSS: case IR_MAXSS: a.minmax(o.op == IR_MINSD || o.op == IR_MAXSD, o.op == IR_MAXSD || o.op == IR_MAXSS, o.r1, o.r2); break;
    }
}

// ---- Target instruction selection (TargetCfg::isa; nothing happens when it is 0) ----
// Rewrites the final IR of one function in place, all lanes together, before it is encoded:
//   BMI2   mov rcx, X ; shl/shr/sar T, cl   ->  shlx/shrx/sarx T, T, X     when RCX is dead afterwards
//          mov D, S   ; rol D, k            ->  rorx D, S, width - k      (S a register or a memory operand;
//                                                                           not a frame slot with TGT_MEM_RENAME)
//   BMI1   not T      ; and T, S            ->  andn T, T, S
//          bsf D, S (from __builtin_ctz)    ->  tzcnt D, S                  when EFLAGS are dead afterwards
//   LZCNT  bsr D, S ; xor D, 31|63 (__builtin_clz) -> lzcnt D, S            when EFLAGS are dead afterwards
//   MOVBE  mov D, [mem] ; bswap D           ->  movbe D, [mem]
// A pair is two ops with nothing but NOPs between them and no jump into the second one or into the
// NOPs. The first op becomes a NOP and the second the new instruction, so IR indices stay valid.
// `mark` is one scratch word per op (the lowering's ir_pos, not yet in use): bit 0 = some jump lands
// here, bits 4.. = the decision for the pair that starts here. Deciding and rewriting are separate
// sweeps, so every decision is made on the unchanged function; no op is the first of one pair and
// the second of another (the two kinds of op are disjoint), so the rewrites do not meet.
// "Dead afterwards" is found by walking forward through straight-line code until the register is
// overwritten (or the function returns); anything else - a use, a jump, a join, inline asm, more
// than 32 ops - counts as alive.
__device__ inline bool ir_tsel_dead_after(const IrOp* ops, const uint32_t* mark, uint32_t n, uint32_t j, uint32_t x) {
    uint32_t steps = 0u;
    for (uint32_t k = j + 1u; k < n && steps < 32u; k++) {
        if (mark[k] & 1u) return false;
        const IrOp& o = ops[k];
        if (o.op == IR_NOP) continue;
        if (o.op == IR_CLABEL) return false;
        steps++;
        const O2Du d = o2_du(o);
        if ((d.prop & (O2P_BAIL | O2P_BRANCH)) || (d.use & x)) return false;
        x &= ~d.def;
        if (!x) return true;
        if (d.prop & O2P_STOP) return o.op == IR_RET || o.op == IR_UD2 || o.op == IR_UD2_P32;
    }
    return false;
}
#define IR_TSEL_SHLX  1u
#define IR_TSEL_RORX  2u
#define IR_TSEL_ANDN  3u
#define IR_TSEL_LZCNT 4u
#define IR_TSEL_TZCNT 5u
#define IR_TSEL_MOVBE 6u    // also: any pair that starts with a load, until its second op is known
#define IR_TSEL_RORXM 7u
__device__ inline void ir_target_select(uint32_t lane, IrOp* ops, uint32_t* mark, uint32_t n, uint32_t isa) {
    for (uint32_t i = lane; i < n; i += 32u) mark[i] = 0u;
    __syncwarp();
    for (uint32_t i = lane; i < n; i += 32u) {
        const uint8_t op = ops[i].op;
        if ((op == IR_JMP || op == IR_JCC) && (uint32_t)ops[i].imm < n) atomicOr(&mark[(uint32_t)ops[i].imm], 1u);
    }
    __syncwarp();
    for (uint32_t i = lane; i < n; i += 32u) {
        const IrOp a = ops[i];
        if (a.flags & 0x30u) continue;                      // segment prefix
        uint32_t kind = 0u;
        switch (a.op) {
            case IR_MOV_RR64: case IR_MOV_RR32: case IR_MOVSXD_RR:
            case IR_MOVZX_RR8: case IR_MOVSX_RR8: case IR_MOVZX_RR16: case IR_MOVSX_RR16:
                // every one of these leaves the low six bits of the source in the destination
                if ((isa & TGT_BMI2) && a.r1 == RCX && a.r2 != RCX && a.r2 < 16u) kind = IR_TSEL_SHLX;
                else if ((isa & TGT_BMI2) && (a.op == IR_MOV_RR64 || a.op == IR_MOV_RR32) && a.r1 != a.r2 && a.r1 < 16u && a.r2 < 16u) kind = IR_TSEL_RORX;
                break;
            case IR_NOT64: case IR_NOT32: if (isa & TGT_BMI1) kind = IR_TSEL_ANDN; break;
            case IR_BSR32: case IR_BSR64: if ((isa & TGT_LZCNT) && a.aux == 1u) kind = IR_TSEL_LZCNT; break;
            case IR_BSF32: case IR_BSF64: if ((isa & TGT_BMI1) && a.aux == 1u) kind = IR_TSEL_TZCNT; break;
            case IR_MOV_RM64: case IR_MOV_RM32: case IR_MOVSXD_RM: if (isa & (TGT_MOVBE | TGT_BMI2)) kind = IR_TSEL_MOVBE; break;
            default: break;
        }
        if (!kind) continue;
        if (kind == IR_TSEL_TZCNT) {
            if (ir_tsel_dead_after(ops, mark, n, i, O2_FLAGS)) atomicOr(&mark[i], kind << 4);
            continue;
        }
        uint32_t j = i + 1u;
        while (j < n && j < i + 8u && ops[j].op == IR_NOP && !(mark[j] & 1u)) j++;
        if (j >= n || j >= i + 8u || (mark[j] & 1u)) continue;
        const IrOp b = ops[j];
        if (b.flags & 0x30u) continue;
        bool ok = false;
        if (kind == IR_TSEL_SHLX || kind == IR_TSEL_RORX) {
            const bool sh = b.op == IR_SHL_CL64 || b.op == IR_SHR_CL64 || b.op == IR_SAR_CL64 ||
                            b.op == IR_SHL_CL32 || b.op == IR_SHR_CL32 || b.op == IR_SAR_CL32;
            if (kind == IR_TSEL_SHLX && sh && b.r1 != RCX && b.r1 < 16u) ok = ir_tsel_dead_after(ops, mark, n, j, O2_G(RCX));
            else if (!sh && (a.op == IR_MOV_RR64 || a.op == IR_MOV_RR32) && a.r1 != a.r2 && b.r1 == a.r1 &&
                     ((b.op == IR_ROL32_I && b.r2 >= 1u && b.r2 <= 31u) ||
                      (b.op == IR_ROL64_I && a.op == IR_MOV_RR64 && b.r2 >= 1u && b.r2 <= 63u))) { kind = IR_TSEL_RORX; ok = true; }
        } else if (kind == IR_TSEL_ANDN) {
            ok = b.r1 == a.r1 && b.r2 != a.r1 && b.r2 < 16u &&
                 (b.op == IR_AND_RR32 || (b.op == IR_AND_RR64 && a.op == IR_NOT64));
        } else if (kind == IR_TSEL_LZCNT) {
            const uint32_t want = (a.op == IR_BSR32) ? 31u : 63u;
            ok = (b.op == IR_XOR_RI64 || b.op == IR_XOR_RI32) && b.r1 == a.r1 && (uint32_t)b.imm == want &&
                 (b.op == IR_XOR_RI32 || b.imm == (uint64_t)want) && ir_tsel_dead_after(ops, mark, n, j, O2_FLAGS);
        } else if (kind == IR_TSEL_MOVBE) {
            if (b.r1 != a.r1 || a.r1 >= 16u) continue;
            // A frame slot on a core that renames memory (TGT_MEM_RENAME): the plain load costs nothing when
            // the slot was stored to shortly before, a load folded into another instruction waits for the store.
            // (SHA-256, whose state lives in frame slots: 9% fewer instructions folded, but 1.7% more cycles.)
            if ((isa & TGT_MEM_RENAME) && (a.r2 == RBP || a.r2 == RSP) && !ir_has_idx(a)) continue;
            if ((isa & TGT_MOVBE) && ((a.op == IR_MOV_RM32 && b.op == IR_BSWAP32) || (a.op == IR_MOV_RM64 && b.op == IR_BSWAP64))) ok = true;
            else if ((isa & TGT_BMI2) &&     // a 32-bit rotate reads only the low half, so a sign-extending load will do too
                     ((b.op == IR_ROL32_I && a.op != IR_MOV_RM64 && b.r2 >= 1u && b.r2 <= 31u) ||
                      (b.op == IR_ROL64_I && a.op == IR_MOV_RM64 && b.r2 >= 1u && b.r2 <= 63u))) { kind = IR_TSEL_RORXM; ok = true; }
        }
        if (ok) atomicOr(&mark[i], (kind << 4) | ((j - i) << 8));
    }
    __syncwarp();
    for (uint32_t i = lane; i < n; i += 32u) {
        const uint32_t m = mark[i], kind = (m >> 4) & 15u, j = i + (m >> 8);
        if (!kind) continue;
        const IrOp a = ops[i], b = ops[j];
        IrOp r = b;
        switch (kind) {
            case IR_TSEL_SHLX:
                r.op = (uint8_t)((b.op == IR_SHL_CL64) ? IR_SHLX64 : (b.op == IR_SHR_CL64) ? IR_SHRX64 : (b.op == IR_SAR_CL64) ? IR_SARX64 :
                                 (b.op == IR_SHL_CL32) ? IR_SHLX32 : (b.op == IR_SHR_CL32) ? IR_SHRX32 : IR_SARX32);
                r.r2 = a.r2; r.aux = 0u; r.imm = 0ull; break;
            case IR_TSEL_RORX:
                r.op = (uint8_t)((b.op == IR_ROL64_I) ? IR_RORX64 : IR_RORX32);
                r.imm = (uint64_t)(((b.op == IR_ROL64_I) ? 64u : 32u) - (uint32_t)b.r2); r.r2 = a.r2; r.aux = 0u; break;
            case IR_TSEL_ANDN:
                r.op = (uint8_t)((b.op == IR_AND_RR64) ? IR_ANDN64 : IR_ANDN32); break;
            case IR_TSEL_LZCNT:
                r.op = (uint8_t)((a.op == IR_BSR64) ? IR_LZCNT64 : IR_LZCNT32); r.r2 = a.r2; r.aux = 0u; r.imm = 0ull; break;
            case IR_TSEL_TZCNT:
                r.op = (uint8_t)((a.op == IR_BSF64) ? IR_TZCNT64 : IR_TZCNT32); r.aux = 0u; break;
            case IR_TSEL_MOVBE:
                r = a; r.op = (uint8_t)((a.op == IR_MOV_RM64) ? IR_MOVBE_RM64 : IR_MOVBE_RM32);
                r.flags = (uint8_t)((b.flags & 0xCFu) | (a.flags & 0x30u)); break;
            case IR_TSEL_RORXM:
                r = a; r.op = (uint8_t)((b.op == IR_ROL64_I) ? IR_RORX_RM64 : IR_RORX_RM32);
                r.imm = (uint64_t)(uint32_t)a.imm | ((uint64_t)(((b.op == IR_ROL64_I) ? 64u : 32u) - (uint32_t)b.r2) << 32);
                r.flags = (uint8_t)((b.flags & 0xCFu) | (a.flags & 0x30u)); break;
            default: continue;
        }
        if (j != i) ops[i].op = IR_NOP;
        ops[j] = r;
    }
    __syncwarp();
}

// ---- Jump tables and the 64-byte line (TGT_JTAB_LINE; docs/placement.md) ----
// An interpreter runs every operation through the code in front of its jump table. Zen predicts a jump and the one
// that follows at its target together only if the second ends in the line where its piece begins. A "piece" is straight code
// from a jump target to the jump that leaves it, without a call (behind one, fetching starts anew): the one that ends in the table, the one that jumps to that, and so on up to
// the join where several jumps arrive. Pieces of at most 64 bytes are kept inside one line, by NOPs at a place nothing
// falls into, at a loop head (the NOPs run when the loop is entered) or behind a call.
// Sizes are final here: target selection has run, every jump has a 32-bit displacement, and nothing behind the lowering changes a length.
//
// One word per op (ir_pos). First: bits 0-23 the first jump to the op (all ones: none), then the op's position; above them flags.
// At the end: bits 0-23 the final position, 24-29 the bytes of NOPs in front of it.
#define JT_POS    0xFFFFFFu
#define JT_MULTI  (1u << 24)   // more than one jump arrives            (first phase only)
#define JT_COLD   (1u << 24)   // laid out behind the function's other code (from the sizing on)
#define JT_LOOP   (1u << 25)   // target of a backward jump
#define JT_HEAD   (1u << 26)   // first op of a piece
#define JT_END    (1u << 27)   // the jump that ends a piece
#define JT_PLACE  (1u << 28)   // NOPs may go in front of this op, and a piece follows before the next op that nothing falls into
#define JT_MOVE   (1u << 29)   // this jump alone leads to a dispatch block: the block takes its place (TGT_JTAB_MOVE)
#define JT_MOVED  (1u << 31)   // first op of such a block
#define JT_DONE   (1u << 30)   // the word is final
#define JT_FLAGS  (JT_LOOP | JT_HEAD | JT_END | JT_PLACE | JT_MOVE | JT_MOVED)
__host__ __device__ __forceinline__ bool jt_entry(const IrOp& o) { return o.op == IR_JCC && o.r1 == IR_CC_JTAB; }
__host__ __device__ __forceinline__ bool jt_empty(const IrOp& o) { return o.op == IR_NOP || o.op == IR_FRAME_KILL || o.op == IR_CLABEL; }
// Control cannot come from the op in front of op i.
__host__ __device__ __forceinline__ bool jt_nofall(const IrOp* ops, uint32_t i) {
    uint32_t k = i, lim = 8192u;                                // (dead code leaves long runs of empty ops)
    while (k > 0u && lim-- && jt_empty(ops[k - 1u])) k--;
    if (k == 0u || jt_empty(ops[k - 1u])) return false;
    const IrOp& o = ops[k - 1u];
    if (jt_entry(o)) return !jt_entry(ops[i]);
    return o.op == IR_JMP || o.op == IR_RET || o.op == IR_UD2 || o.op == IR_UD2_P32;
}
// What falls into op i has just come back from a call: a few NOPs are nothing there.
__host__ __device__ __forceinline__ bool jt_aftercall(const IrOp* ops, uint32_t i) {
    for (uint32_t k = i, c = 0u, lim = 1024u; k > 0u && c < 8u && lim; k--, lim--) {
        if (jt_empty(ops[k - 1u])) continue;
        const uint32_t pr = o2_du(ops[k - 1u]).prop;
        if (pr & O2P_CALL) return true;
        if ((pr & O2P_STOP) || ((pr & O2P_BRANCH) && ops[k - 1u].op != IR_JCC)) return false;
        c++;
    }
    return false;
}
// All lanes: jump targets, loop heads and pieces of the function.
__device__ __noinline__ void jt_marks(uint32_t lane, const IrOp* __restrict__ ops, uint32_t* __restrict__ w, uint32_t n, bool move) {
    for (uint32_t i = lane; i < n; i += 32u) w[i] = JT_POS;
    __syncwarp();
    for (uint32_t i = lane; i < n; i += 32u)
        if ((ops[i].op == IR_JMP || ops[i].op == IR_JCC) && (uint32_t)ops[i].imm < n) atomicMin(&w[(uint32_t)ops[i].imm], i);
    __syncwarp();
    for (uint32_t i = lane; i < n; i += 32u) {
        if ((ops[i].op != IR_JMP && ops[i].op != IR_JCC) || (uint32_t)ops[i].imm >= n) continue;
        uint32_t* t = &w[(uint32_t)ops[i].imm];
        const uint32_t f = ((GPUCC_VLOAD(t) & JT_POS) != i ? JT_MULTI : 0u) | ((uint32_t)ops[i].imm <= i && (jt_entry(ops[i]) || ops[i].aux != IR_NO_HEAD) ? JT_LOOP : 0u);
        if (f) atomicOr(t, f);
    }
    __syncwarp();
    for (uint32_t i = lane; i < n; i += 32u) {
        if (ops[i].op != IR_JTAB) continue;
        uint32_t e = i;
        for (uint32_t c = 0u; c < 4u; c++) {
            uint32_t s = e, lim = 8192u;
            while (s > 0u && lim && (GPUCC_VLOAD(&w[s]) & JT_POS) == JT_POS && !(o2_du(ops[s - 1u]).prop & O2P_CALL) &&
                   (jt_empty(ops[s - 1u]) || !jt_nofall(ops, s))) { s--; lim--; }   // (the jump may go to an empty op in front)
            const uint32_t m = GPUCC_VLOAD(&w[s]);
            if (s == 0u || lim == 0u || (m & JT_POS) == JT_POS) break;
            atomicOr(&w[s], JT_HEAD); atomicOr(&w[e], JT_END);
            if (m & JT_MULTI) break;
            e = m & JT_POS;
            if (e >= n || jt_entry(ops[e])) break;
            if (move && c == 0u && ops[e].op == IR_JMP && jt_nofall(ops, s)) { atomicOr(&w[e], JT_MOVE); atomicOr(&w[s], JT_MOVED); }
        }
    }
    __syncwarp();
    for (uint32_t i = lane; i < n; i += 32u) {
        if (!(GPUCC_VLOAD(&w[i]) & JT_HEAD)) continue;
        if (jt_aftercall(ops, i)) atomicOr(&w[i], JT_PLACE);
        for (uint32_t k = i, lim = 256u; k > 0u && lim; k--) {
            if (k != i && jt_empty(ops[k])) { if (GPUCC_VLOAD(&w[k]) & JT_LOOP) atomicOr(&w[k], JT_PLACE); continue; }
            lim--;
            const bool nf = jt_nofall(ops, k);
            if (nf || (GPUCC_VLOAD(&w[k]) & JT_LOOP)) atomicOr(&w[k], JT_PLACE);
            if (nf) break;
        }
    }
    __syncwarp();
}
struct JtPlace {
    const IrOp* ops; uint32_t* w; uint32_t n, end, bias, la, la_max;
    __host__ __device__ __forceinline__ uint32_t pos(uint32_t i) const { return i < n ? (w[i] & JT_POS) : end; }
    // Size of the piece that starts at s, with the block that takes the place of its last jump. Several pieces may share a start, as a
    // conditional jump can end one and run on in another: the longest that fits in a line; 65 if none does. whole: only the last one counts.
    __host__ __device__ uint32_t len(uint32_t s, bool whole = false) const {
        uint32_t f = 0u, best = 65u;
        for (uint32_t k = s, lim = 8192u; k < n && lim; k++, lim--) {
            if ((w[k] & JT_DONE) || ((w[k] ^ w[s]) & JT_COLD)) continue;   // laid out elsewhere
            const uint32_t l = f + (w[k] & JT_POS) - (w[s] & JT_POS);
            if (l > 64u) break;
            if (w[k] & JT_MOVE) { f = l; s = (uint32_t)ops[k].imm; k = s - 1u; continue; }
            const bool last = ops[k].op == IR_JMP || ops[k].op == IR_JTAB;
            if ((w[k] & JT_END) && (last || !whole)) {
                const uint32_t t = l + (ops[k].op == IR_JMP ? 5u : ops[k].op == IR_JCC ? 6u : 16u + (ops[k].r1 >= 8u));
                if (t <= 64u) best = t;
            }
            if (last) break;
        }
        return best;
    }
    __host__ __device__ __forceinline__ bool crosses(uint32_t s, uint32_t at) const { const uint32_t l = len(s); return l <= 64u && ((at + bias) & 63u) + l > 64u; }
    // the rule of loop_pad() in the lowering, from positions
    __host__ __device__ uint32_t loop(uint32_t i, uint32_t p0) const {
        if (!la) return 0u;
        const uint32_t at = p0 + bias, p = (la != 1u) ? ((0u - at) & (la - 1u)) : 0u;
        if (la != 1u && p <= la_max) return p;
        uint32_t b = 65u;
        for (uint32_t k = i; k < n && k < i + 8192u; k++) {
            const uint32_t l = (w[k] & JT_POS) - (w[i] & JT_POS);
            if (l > 64u || ((w[k] ^ w[i]) & JT_COLD)) break;
            if ((ops[k].op == IR_JMP || ops[k].op == IR_JCC) && (uint32_t)ops[k].imm == i) { b = l + (ops[k].op == IR_JMP ? 5u : jt_entry(ops[k]) ? 4u : 6u); break; }
        }
        if (b > 64u || (at & 63u) + b <= 64u) return 0u;
        return (la != 1u && ((at + p) & 63u) + b <= 64u) ? p : ((0u - at) & 63u);
    }
    // pieces in [i, e) that lie across a line if op i moves to byte `at`
    __host__ __device__ uint32_t bad(uint32_t i, uint32_t e, uint32_t at) const {
        uint32_t d = at - (w[i] & JT_POS), c = 0u;
        for (uint32_t k = i; k < e; k++) {
            if (!(w[k] & (JT_LOOP | JT_HEAD))) continue;
            if (k > i && (w[k] & JT_LOOP)) d += loop(k, (w[k] & JT_POS) + d);
            if ((w[k] & JT_HEAD) && crosses(k, (w[k] & JT_POS) + d)) c++;
        }
        return c;
    }
    // The NOPs in front of op i when everything in front of it has moved by d. Looks at words from i on only.
    __host__ __device__ uint32_t pad(uint32_t i, uint32_t d) const {
        const uint32_t x = w[i], p0 = (x & JT_POS) + d;
        uint32_t r = (x & JT_LOOP) ? loop(i, p0) : 0u;
        if (!(x & JT_PLACE)) return r;
        // All pieces up to the next op that nothing falls into count, so the first place, the one outside the most loops, gets the NOPs.
        uint32_t e = i + 1u, lim = 256u;
        while (e < n && lim && (jt_empty(ops[e]) || (lim-- && !jt_nofall(ops, e))) && !(w[e] & JT_DONE) && !((w[e] ^ x) & JT_COLD)) e++;
        uint32_t best = bad(i, e, p0 + r);
        for (uint32_t k = 0u; k < 64u && best; k++) { const uint32_t b = bad(i, e, p0 + k); if (b < best) { best = b; r = k; } }
        return r;
    }
    // One lane, functions with regions laid out elsewhere: positions without padding become final words. Returns the new end of the code.
    __host__ __device__ uint32_t run_cold() {
        uint32_t d = 0u;                                        // how far everything from here on has moved
        for (uint32_t ph = 0u; ph < 2u; ph++)
            for (uint32_t i = 0u; i < n; i++) {
                const uint32_t x = w[i];
                if ((x & JT_DONE) || (ph == 0u && (x & JT_COLD))) continue;
                // behind a region the source's place is none: the code in front of the region falls in
                const uint32_t k = ((x & JT_PLACE) && i > 0u && (ph != 0u || (w[i - 1u] & JT_DONE))) ? pad(i, d) : 0u;
                d += k;
                w[i] = ((x & JT_POS) + d) | (k << 24) | JT_DONE;
            }
        return end + d;
    }
};
// The dispatch blocks that take the place of a jump: at most JT_NMOVE per function.
#define JT_NMOVE 8u
struct JtMoves {
    uint32_t m, at[JT_NMOVE], t[JT_NMOVE], te[JT_NMOVE], tpos[JT_NMOVE], size[JT_NMOVE];
    // how far the moves alone shift op i, which is in none of the blocks
    __device__ __forceinline__ uint32_t shift(uint32_t i) const {
        uint32_t d = 0u;
        for (uint32_t k = 0u; k < m; k++) { if (i > at[k]) d += size[k] - 5u; if (i >= te[k]) d -= size[k]; }
        return d;
    }
    __device__ __forceinline__ bool inside(uint32_t i) const {
        for (uint32_t k = 0u; k < m; k++) if (i >= t[k] && i < te[k]) return true;
        return false;
    }
};
__device__ __noinline__ void jt_moves(uint32_t lane, const JtPlace& p, uint32_t lo, uint32_t hi, JtMoves& mv) {
    uint32_t i = lo;
    mv.m = 0u;
    while (true) {
        while (i < hi && !(GPUCC_VLOAD(&p.w[i]) & JT_MOVE)) i++;
        GPUCC_REJOIN();
        const uint32_t some = __ballot_sync(0xFFFFFFFFu, i < hi);
        if (!some) break;
        const uint32_t l = (uint32_t)__ffs((int)some) - 1u;
        uint32_t t = 0u, te = 0u, tp = 0u, sz = 0u, ok = 0u;
        if (lane == l) {
            // only if the joined piece fits in a line; else everything stays as it is
            t = (uint32_t)p.ops[i].imm;
            uint32_t h = i, lim = 8192u;
            while (h > 0u && lim && !(p.w[h] & JT_HEAD)) { h--; lim--; }
            te = t;
            while (te < p.n && p.ops[te].op != IR_JTAB) te++;
            do te++; while (te < p.n && jt_entry(p.ops[te]));
            tp = p.pos(t); sz = p.pos(te) - tp;
            ok = mv.m < JT_NMOVE && lim != 0u && (p.w[h] & JT_HEAD) && !(i >= t && i < te) && p.len(h, true) <= 64u;
            atomicAnd(&p.w[t], ok ? ~(JT_HEAD | JT_PLACE | JT_LOOP) : ~JT_MOVED);
            if (!ok) atomicAnd(&p.w[i], ~JT_MOVE);
        }
        GPUCC_REJOIN();
        if (__shfl_sync(0xFFFFFFFFu, ok, l)) {
            const uint32_t k = mv.m++;
            mv.at[k] = __shfl_sync(0xFFFFFFFFu, i, l);  mv.t[k] = __shfl_sync(0xFFFFFFFFu, t, l); mv.te[k] = __shfl_sync(0xFFFFFFFFu, te, l);
            mv.tpos[k] = __shfl_sync(0xFFFFFFFFu, tp, l); mv.size[k] = __shfl_sync(0xFFFFFFFFu, sz, l);
        }
        if (lane == l) i++;
        GPUCC_REJOIN();
    }
}
// All lanes. The decisions depend on each other and are made one lane after the other, but only at the few ops that can get NOPs.
__device__ __noinline__ uint32_t jt_place(uint32_t lane, IrOp* __restrict__ ops, uint32_t* __restrict__ w, uint32_t n, uint32_t end, const TargetCfg& tgt, uint32_t la, bool cold) {
    JtPlace p; p.ops = ops; p.w = w; p.n = n; p.end = end; p.bias = tgt.func_pad; p.la = la; p.la_max = tgt.loop_align_max_pad;
    uint32_t d = 0u;
    if (cold) {
        if (lane == 0u) d = p.run_cold();
        GPUCC_REJOIN();
        return __shfl_sync(0xFFFFFFFFu, d, 0);
    }
    const uint32_t want = JT_PLACE | (la ? JT_LOOP : 0u), c = (n + 31u) >> 5, g = (c + 31u) >> 5;
    const uint32_t lo = lane * c < n ? lane * c : n, hi = lo + c < n ? lo + c : n;
    JtMoves mv; mv.m = 0u;
    if (tgt.isa & TGT_JTAB_MOVE) jt_moves(lane, p, lo, hi, mv);
    uint32_t m = 0u, d0 = 0u;                                   // bit k: something to decide in the k-th group of g ops
    for (uint32_t i = lo; i < hi; i++) if (w[i] & want) m |= 1u << ((i - lo) / g);
    GPUCC_REJOIN();
    const uint32_t some = __ballot_sync(0xFFFFFFFFu, m != 0u);
    for (uint32_t l = 0u; l < 32u; l++) {
        if (lane == l) d0 = d;
        if (!((some >> l) & 1u)) continue;
        if (lane == l)
            for (uint32_t k = 0u; k < 32u; k++) {
                if (!((m >> k) & 1u)) continue;
                for (uint32_t i = lo + k * g; i < hi && i < lo + (k + 1u) * g; i++) {
                    const uint32_t x = w[i];
                    if (!(x & want)) continue;
                    const uint32_t sh = mv.shift(i), q = p.pad(i, d + sh);
                    d += q;
                    w[i] = ((x & JT_POS) + d + sh) | (q << 24) | JT_DONE;
                }
            }
        GPUCC_REJOIN();
        d = __shfl_sync(0xFFFFFFFFu, d, l);
    }
    for (uint32_t i = lo; i < hi; i++) {
        if (w[i] & JT_DONE) d0 += (w[i] >> 24) & 63u;
        else if (!mv.inside(i)) w[i] = (((w[i] & JT_POS) + d0 + mv.shift(i)) & JT_POS) | JT_DONE;
    }
    GPUCC_REJOIN();
    __syncwarp();
    for (uint32_t k = 0u; k < mv.m; k++) {                      // the blocks follow the jumps they replace, whose places are final now
        const uint32_t to = GPUCC_VLOAD(&w[mv.at[k]]) & JT_POS;
        for (uint32_t i = mv.t[k] + lane; i < mv.te[k]; i += 32u) w[i] = ((w[i] & JT_POS) - mv.tpos[k] + to) | JT_DONE;
        if (lane == 0u) ops[mv.at[k]].op = IR_NOP;
    }
    __syncwarp();
    return end + d - 5u * mv.m;
}
// k bytes of NOPs, at most 11 bytes each
template <class E>
__host__ __device__ inline void jt_nops(E& a, uint32_t k) {
    while (k != 0u) {
        uint32_t c = k > 11u ? 11u : k; k -= c;
        if (c <= 2u) { if (c == 2u) a.emit8(0x66); a.emit8(0x90); continue; }
        if (c == 6u) { a.emit8(0x66); c = 5u; }
        for (; c > 8u; c--) a.emit8(0x66);
        a.emit8(0x0F); a.emit8(0x1F);
        a.emit8(c == 3u ? 0x00 : c == 4u ? 0x40 : c == 5u ? 0x44 : c == 7u ? 0x80 : 0x84);
        for (uint32_t z = 3u; z < c; z++) a.emit8(0x00);
    }
}

// cgfix: one function in layout order, the regions marked unlikely (ir_cold_mark) behind everything else.
// nn = n on the lane that does the work and 0 on the others. `write`: record ir_pos and fill in the jumps
// that end the regions. Out of line and with one call of emit_one_ir_op, so that the lowering of
// functions without marks is the code it was.
template <class PAD>
__device__ __noinline__ void ir_cold_walk(const IrOp* __restrict__ ops, uint32_t n, uint32_t nn, const IrFuncMeta& fm,
                                          X64Asm& as, uint32_t* __restrict__ ir_pos, uint32_t write, bool pads, const PAD& head) {
    // write: 0 = sizes only, 1 = code, 2 = sizes, and the positions into the low bits of the words (jt_place). pads: the words hold padding (code only). head(i, pos): bytes in front of op i, the head of a loop
    uint32_t i = 0u, phase = 0u, reg_e = 0u;
    uint8_t last = IR_NOP;
    while (true) {
        IrOp q = ops[0];
        bool have = false;
        if (phase == 0u) {                                  // everything outside the regions
            if (i >= nn) { phase = 1u; i = 0u; reg_e = 0u; if (nn == 0u) break; continue; }
            uint32_t e = 0u;
            if (pads) jt_nops(as, (ir_pos[i] >> 24) & 63u); else jt_nops(as, head(i, as.pos));
            if (write) ir_pos[i] = write == 2u ? ((ir_pos[i] & JT_FLAGS) | as.pos) : as.pos;
            if (ir_cold_mark(ops, n, i, e)) {
                if (ops[i].op == IR_JCC) { q = ops[i]; q.r1 ^= 1u; have = true; }   // inverted, to the region (an IR_JMP: nothing)
                i = e;
            } else { q = ops[i]; have = true; i++; }
        } else if (reg_e == 0u) {                           // find the next region
            if (i >= nn) break;
            uint32_t e = 0u;
            if (ir_cold_mark(ops, n, i, e)) { reg_e = e; last = IR_NOP; }
            i++;
            continue;
        } else if (i < reg_e) {                             // inside a region
            if (pads) jt_nops(as, (ir_pos[i] >> 24) & 63u);
            if (write) ir_pos[i] = write == 2u ? ((ir_pos[i] & JT_FLAGS) | JT_COLD | as.pos) : as.pos;
            q = ops[i]; have = true;
            if (q.op != IR_NOP && q.op != IR_FRAME_KILL) last = q.op;
            i++;
        } else {                                            // its end: back to where the source goes on
            if (last != IR_JMP && last != IR_RET && last != IR_UD2 && last != IR_UD2_P32) {
                const uint32_t at = as.pos;
                as.jmp_rel32(0);
                if (write == 1u) as.patch_branch(at + 1u, ir_pos[reg_e]);   // (reg_e is outside every region: its place is known)
            }
            reg_e = 0u;                                     // (i == the region's end: the search goes on from there)
            continue;
        }
        if (have) emit_one_ir_op(q, fm, as);
    }
}

// The stubs of the first nn ops (n on lane 0, 0 on the others): their size; with `code`, also written at the end of the function's
// `tot` bytes, `len` of which are stubs.
__device__ __noinline__ uint32_t p32_stubs(const IrOp* __restrict__ ops, uint32_t nn, uint8_t* code, uint32_t tot, uint32_t len, const uint32_t* ir_pos) {
    uint32_t at = tot - len, sum = 0u;
    for (uint32_t i = 0u; i < nn; i++) {
        const IrOp o = ops[i];
        if (!ir_is_p32(o.op)) continue;
        P32Stub t; ir_p32_stub(o, t);
        if (code) {
            X64Asm z{nullptr, 0, 0, nullptr, 0, 0, false}; ir_emit_p32(z, o);
            const uint32_t jcc = ir_pos[i] + ir_p32_jcc_at(o), end = ir_pos[i] + z.pos, d = at - (jcc + 4u);
            for (uint32_t k = 0u; k < 4u; k++) code[jcc + k] = (uint8_t)(d >> (8u * k));
            for (uint32_t b = 0u; b < t.nb; b++) { const uint32_t q = end - (at + t.back[b] + 4u); for (uint32_t k = 0u; k < 4u; k++) t.b[t.back[b] + k] = (uint8_t)(q >> (8u * k)); }
            for (uint32_t k = 0u; k < t.n; k++) code[at + k] = t.b[k];
        }
        at += t.n; sum += t.n;
    }
    return sum;
}

// The floating-point constants of the first nn ops (n on lane 0, 0 on the others): the size of the pool; with `code`, also the constants at
// byte `at` of the function's code and the distances to them in the instructions.
__device__ __noinline__ uint32_t fpc_pool(const IrOp* __restrict__ ops, uint32_t nn, uint8_t* code, uint32_t at, const uint32_t* ir_pos) {
    FpcPool p;
    for (uint32_t s = 16u; s >= 4u; s >>= 1)
        for (uint32_t i = 0u; i < nn; i++) {
            const IrOp o = ops[i];
            if (o.op != IR_FPC || ir_fpc_size(o.r2) != s) continue;
            const uint32_t q = p.place(o);
            if (!code) continue;
            const uint32_t end = ir_pos[i] + ir_fpc_len(o), d = at + q - end;
            for (uint32_t k = 0u; k < 4u; k++) code[end - 4u + k] = (uint8_t)(d >> (8u * k));
            for (uint32_t k = 0u; k < s; k++) code[at + q + k] = k < 8u ? (uint8_t)(o.imm >> (8u * k)) : (uint8_t)0;
        }
    return p.bytes;
}

__device__ inline void lower_x86_warp(
    uint32_t jid,
    uint32_t lane,
    FuncJob* __restrict__ d_jobs,
    IrOp* __restrict__ d_ir_arena,
    const IrFuncMeta* __restrict__ d_meta,
    uint32_t* __restrict__ d_ir_to_byte,
    uint8_t* __restrict__ d_code_arena,
    uint32_t* __restrict__ d_code_bump,
    uint32_t code_arena_cap,
    RelocRec* __restrict__ d_reloc_arena,
    uint32_t* __restrict__ d_reloc_bump,
    uint32_t reloc_arena_cap,
    TargetCfg tgt)
{
    FuncJob& fj = d_jobs[jid];
    if (fj.func_flags & 512u) return; // FJ_ICF_DUP: receives code/reloc from canonical in k_icf_scatter_code!
    const bool no_code = (fj.func_flags & 16u) && !(fj.func_flags & 1024u);
    const IrFuncMeta fm = d_meta[jid];
    uint32_t n = fm.ir_len;
    uint32_t* ir_pos = d_ir_to_byte + fm.ir_off;
    // Instruction-set extensions of the target: also for a function the host will encode from this IR (flag 64).
    if (!no_code && (tgt.isa & (TGT_BMI1 | TGT_BMI2 | TGT_LZCNT | TGT_MOVBE)))
        ir_target_select(lane, d_ir_arena + fm.ir_off, ir_pos, n, tgt.isa);
    if (no_code || (fj.func_flags & 64u)) {
        if (lane == 0u) { fj.code_len = 0; fj.reloc_count = 0; }
        return;
    }
    const IrOp* ops = d_ir_arena + fm.ir_off;

    // Target field loop_align (TargetCfg; GPUCC_LOOP_ALIGN overrides it): pad loop heads, i.e. targets of
    // backward jumps, to `la` bytes. The padding depends on the byte position, so lane 0 lowers the whole
    // function; a function without a backward jump, or of more than loop_align_max_ops ops, is lowered as
    // if the field were 0. Until the emit pass overwrites it, ir_pos[i] != 0 marks op i as a loop head and
    // is the number of ops up to and including the nearest backward jump to it.
    const uint32_t la_cfg = (tgt.loop_align_max_ops == 0u || n <= tgt.loop_align_max_ops) ? tgt.loop_align : 0u;
    // A function with jump tables under TGT_JTAB_LINE is placed by jt_place() instead, loop heads included, and keeps its 32 lanes.
    uint32_t jt = 0u;
    if ((tgt.isa & TGT_JTAB_LINE) && tgt.func_align >= 64u && n < 0x100000u) {
        for (uint32_t i = lane; i < n; i += 32u) if (ops[i].op == IR_JTAB) jt = 1u;
        jt = __ballot_sync(0xFFFFFFFFu, jt != 0u);
    }
    const uint32_t la = jt ? 0u : la_cfg;
    const uint32_t la_bias = tgt.func_pad, la_max = tgt.loop_align_max_pad;
    uint32_t la_on = 0u;
    if (la) {
        for (uint32_t i = lane; i < n; i += 32u) ir_pos[i] = 0xFFFFFFFFu;
        __syncwarp();
        for (uint32_t i = lane; i < n; i += 32u) {
            uint8_t op = ops[i].op;
            if ((op == IR_JMP || op == IR_JCC) && (uint32_t)ops[i].imm <= i && ops[i].aux != IR_NO_HEAD) atomicMin(&ir_pos[(uint32_t)ops[i].imm], i - (uint32_t)ops[i].imm + 1u);
        }
        __syncwarp();
        uint32_t any = 0u;
        for (uint32_t i = lane; i < n; i += 32u) { if (ir_pos[i] == 0xFFFFFFFFu) ir_pos[i] = 0u; else any = 1u; }
        la_on = __ballot_sync(0xFFFFFFFFu, any != 0u);
    }
    // -fprofile-use, hot loop heads (docs/profile.md), when loop_align is 0: a backward jump
    // that carries an alignment code in flag bits 6-7 asks for its target to be padded with NOPs to
    // 16 / 32 / 64 bytes from the function start. Same mechanism: lane 0 lowers the whole function, and
    // ir_pos[i] != 0 marks op i as such a loop head; here it holds the alignment. Without a profile no op
    // carries the code and nothing changes.
    uint32_t pgo_al = 0u;
    if (!la && !jt) {
        for (uint32_t i = lane; i < n; i += 32u) {
            const IrOp& o = ops[i];
            if ((o.flags & 0xC0u) && (o.op == IR_JMP || (o.op == IR_JCC && o.r1 <= 15u)) && (uint32_t)o.imm <= i) pgo_al = 1u;
        }
        pgo_al = __ballot_sync(0xFFFFFFFFu, pgo_al != 0u);
        if (pgo_al) {
            for (uint32_t i = lane; i < n; i += 32u) ir_pos[i] = 0u;
            __syncwarp();
            for (uint32_t i = lane; i < n; i += 32u) {
                const IrOp& o = ops[i];
                if ((o.flags & 0xC0u) && (o.op == IR_JMP || (o.op == IR_JCC && o.r1 <= 15u)) && (uint32_t)o.imm <= i)
                    ir_pos[(uint32_t)o.imm] = 8u << (o.flags >> 6);
            }
            __syncwarp();
        }
    }
    // Bytes of padding in front of loop head i when the assembler stands at byte `pos`.
    // A head that needs at most loop_align_max_pad bytes is aligned. Otherwise ("fit", and the whole rule
    // when loop_align is 1): a loop of at most 64 bytes that would lie across a 64-byte boundary is moved,
    // to the alignment if it then fits in one line, else to the boundary; that is only meaningful when
    // functions start on 64-byte boundaries, and anything else stays where it is.
    auto loop_pad = [&](uint32_t i, uint32_t pos) -> uint32_t {
        if (!la) return (0u - pos) & (ir_pos[i] - 1u);      // -fprofile-use: ir_pos[i] is the alignment
        const uint32_t at = pos + la_bias;
        const uint32_t p = (la != 1u) ? ((0u - at) & (la - 1u)) : 0u;
        if (la != 1u && p <= la_max) return p;
        if (la != 1u && tgt.func_align < 64u) return 0u;
        X64Asm lz{nullptr, 0, 0, nullptr, 0, 0, false};   // size the loop body
        for (uint32_t k = i; k < i + ir_pos[i] && lz.pos <= 64u; k++) emit_one_ir_op(ops[k], fm, lz);
        if (lz.pos > 64u || (at & 63u) + lz.pos <= 64u) return 0u;
        return (la != 1u && ((at + p) & 63u) + lz.pos <= 64u) ? p : ((0u - at) & 63u);
    };

    // cgfix: a function with regions marked unlikely (ir_cold_mark) is lowered by lane 0 in layout
    // order: everything else first, the regions behind it (ir_cold_walk; loop heads outside the regions are
    // padded, unless the function has a jump table). GPUCC_NO_COLD_LAYOUT=1 (TGT_NO_COLD_LAYOUT in the target word) switches the layout off.
    uint32_t cg_cold = 0u;
    if (!(tgt.isa & TGT_NO_COLD_LAYOUT)) {
        for (uint32_t i = lane; i < n; i += 32u) {
            const IrOp& o = ops[i];
            if ((o.aux & 0xC0000000u) == IR_COLD_MAGIC && (o.op == IR_JMP || o.op == IR_JCC)) cg_cold = 1u;
        }
    }
    cg_cold = __ballot_sync(0xFFFFFFFFu, cg_cold != 0u);
    auto cold_pad = [&](uint32_t i, uint32_t pos) -> uint32_t { return ((la_on || pgo_al) && !jt && ir_pos[i]) ? loop_pad(i, pos) : 0u; };
    // Small pointers: lane 0 lowers the function and puts the stubs behind it.
    uint32_t p32 = 0u;
    for (uint32_t i = lane; i < n; i += 32u) if (ir_is_p32(ops[i].op)) p32 = 1u;
    p32 = __ballot_sync(0xFFFFFFFFu, p32 != 0u);
    uint32_t fpc = 0u;                                          // floating-point constants: a pool behind all code
    for (uint32_t i = lane; i < n; i += 32u) if (ops[i].op == IR_FPC) fpc = 1u;
    fpc = __ballot_sync(0xFFFFFFFFu, fpc != 0u);

    // Unified 32-lane Warp-Cooperative Lowering (for n < 128 only lane 0 does work; eliminates 3rd switch copy!)
    uint32_t c_s = 0u, c_e = 0u;
    if (n < 128u || la_on || pgo_al || cg_cold || p32) {
        if (lane == 0u) { c_s = 0u; c_e = n; }
    } else {
        uint32_t chunk = (n + 31u) >> 5;
        c_s = lane * chunk;
        c_e = (c_s + chunk < n) ? (c_s + chunk) : n;
    }

    if (jt) { jt_marks(lane, ops, ir_pos, n, (tgt.isa & TGT_JTAB_MOVE) && !cg_cold); __syncwarp(); }
    // Pass 1A: Zero-write exact sizing per chunk
    X64Asm sizer{nullptr, 0, 0, nullptr, 0, 0, false};
    if (cg_cold) {   // cgfix (c_e is n on lane 0 and 0 on the others; an assembler of its own, so that `sizer` stays in registers)
        X64Asm cg_sz{nullptr, 0, 0, nullptr, 0, 0, false};
        ir_cold_walk(ops, n, c_e, fm, cg_sz, ir_pos, jt ? 2u : 0u, false, cold_pad);
        sizer.pos = cg_sz.pos; sizer.num_relocs = cg_sz.num_relocs;
    } else
    for (uint32_t i = c_s; i < c_e; i++) {
        if ((la_on || pgo_al) && ir_pos[i]) sizer.pos += loop_pad(i, sizer.pos);
        if (jt) ir_pos[i] = (ir_pos[i] & JT_FLAGS) | sizer.pos;
        emit_one_ir_op(ops[i], fm, sizer);
    }
    if (p32) sizer.pos += p32_stubs(ops, c_e, nullptr, 0u, 0u, nullptr);
    uint32_t my_cb = sizer.pos;
    uint32_t my_rc = sizer.num_relocs;

    // Warp prefix sum for exact per-lane byte & reloc offsets
    uint32_t inc_cb = my_cb, inc_rc = my_rc;
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t ncb = __shfl_up_sync(0xFFFFFFFFu, inc_cb, off);
        uint32_t nrc = __shfl_up_sync(0xFFFFFFFFu, inc_rc, off);
        if (lane >= (uint32_t)off) { inc_cb += ncb; inc_rc += nrc; }
    }
    uint32_t my_code_off = inc_cb - my_cb;
    uint32_t my_rel_off  = inc_rc - my_rc;
    uint32_t tot_code    = __shfl_sync(0xFFFFFFFFu, inc_cb, 31);
    uint32_t tot_rel     = __shfl_sync(0xFFFFFFFFu, inc_rc, 31);
    if (jt) {
        if (!cg_cold && my_code_off) for (uint32_t i = c_s; i < c_e; i++) ir_pos[i] += my_code_off;
        __syncwarp();
        tot_code = jt_place(lane, d_ir_arena + fm.ir_off, ir_pos, n, tot_code, tgt, cg_cold ? 0u : la_cfg, cg_cold != 0u);
        __syncwarp();
    }

    // `full`: with the pool. tot_code stays the end of the code (jumps to the end go there).
    uint32_t full = tot_code, pool_at = 0u;
    if (fpc) {
        uint32_t pb = (lane == 0u) ? fpc_pool(ops, n, nullptr, 0u, nullptr) : 0u;
        GPUCC_REJOIN();
        pb = __shfl_sync(0xFFFFFFFFu, pb, 0);
        pool_at = ((tot_code + tgt.func_pad + 15u) & ~15u) - tgt.func_pad;      // (functions start func_pad bytes behind a multiple of 16)
        full = pool_at + pb;
    }

    uint32_t code_off = 0u, rel_off = 0u;
    if (lane == 0u) {
        code_off = atomicAdd(d_code_bump, (full + 15u) & ~15u);
        rel_off  = atomicAdd(d_reloc_bump, tot_rel);
    }
    code_off = __shfl_sync(0xFFFFFFFFu, code_off, 0);
    rel_off  = __shfl_sync(0xFFFFFFFFu, rel_off, 0);
    if (code_off + full > code_arena_cap || rel_off + tot_rel > reloc_arena_cap) {
        if (lane == 0u) fj.error_code = -99;
        return;
    }

    // Pass 1B: Parallel emit into exact disjoint slices!
    X64Asm a{d_code_arena + code_off, my_code_off, tot_code, d_reloc_arena + rel_off, my_rel_off, tot_rel, false};
    if (cg_cold) {   // cgfix
        X64Asm cg_a{d_code_arena + code_off, my_code_off, tot_code, d_reloc_arena + rel_off, my_rel_off, tot_rel, false};
        ir_cold_walk(ops, n, c_e, fm, cg_a, ir_pos, 1u, jt != 0u, cold_pad);
    } else
    for (uint32_t i = c_s; i < c_e; i++) {
        if ((la_on || pgo_al) && ir_pos[i]) {
            // multi-byte NOPs, at most 8 bytes each
            for (uint32_t k = loop_pad(i, a.pos); k != 0u; ) {
                uint32_t c = k > 8u ? 8u : k; k -= c;
                if (c <= 2u) { if (c == 2u) a.emit8(0x66); a.emit8(0x90); continue; }
                if (c == 6u) { a.emit8(0x66); c = 5u; }
                a.emit8(0x0F); a.emit8(0x1F);
                a.emit8(c == 3u ? 0x00 : c == 4u ? 0x40 : c == 5u ? 0x44 : c == 7u ? 0x80 : 0x84);
                for (uint32_t z = 3u; z < c; z++) a.emit8(0x00);
            }
        }
        if (jt) { const uint32_t k = (ir_pos[i] >> 24) & 63u; a.pos = (ir_pos[i] & JT_POS) - k; jt_nops(a, k); }
        ir_pos[i] = a.pos;
        emit_one_ir_op(ops[i], fm, a);
    }
    __syncwarp();

    if (p32) p32_stubs(ops, c_e, d_code_arena + code_off, tot_code, p32_stubs(ops, c_e, nullptr, 0u, 0u, nullptr), ir_pos);
    __syncwarp();
    if (fpc) {
        if (lane == 0u) {
            for (uint32_t k = tot_code; k < pool_at; k++) d_code_arena[code_off + k] = 0xCCu;
            fpc_pool(ops, n, d_code_arena + code_off, pool_at, ir_pos);
        }
        GPUCC_REJOIN();
        __syncwarp();
    }

    // Pass 2: Parallel JMP / JCC patching!
    X64Asm pa{d_code_arena + code_off, tot_code, tot_code, nullptr, 0, 0, false};
    // cgfix: with regions moved, lane 0 patches in IR order, so that it knows which marks the walk used
    // (a mark inside a region was not one): their jumps go to the region, or are not there at all.
    if (cg_cold) {
        uint32_t in_e = 0u;
        for (uint32_t i = 0; i < c_e; i++) {
            const uint8_t op = ops[i].op;
            if (op != IR_JMP && op != IR_JCC) continue;
            uint32_t e = 0u;
            if (i >= in_e && ir_cold_mark(ops, n, i, e)) {
                in_e = e;
                if (op == IR_JCC) pa.patch_branch(ir_pos[i] + 2u, ir_pos[i + 1u]);
                continue;
            }
            const uint32_t tgt_ir = (uint32_t)ops[i].imm;
            const uint32_t tgt_byte = (tgt_ir < n) ? ir_pos[tgt_ir] : tot_code;
            if (op == IR_JCC && ops[i].r1 == IR_CC_JTAB) { pa.patch32(ir_pos[i], tgt_byte - (ir_pos[i] - 4u * ops[i].aux)); continue; }
            pa.patch_branch(ir_pos[i] + ((op == IR_JMP) ? 1u : 2u), tgt_byte);
        }
    } else
    for (uint32_t i = lane; i < n; i += 32u) {
        uint8_t op = ops[i].op;
        if (op == IR_JMP || op == IR_JCC) {
            uint32_t tgt_ir = (uint32_t)ops[i].imm;
            uint32_t tgt_byte = (tgt_ir < n) ? ir_pos[tgt_ir] : tot_code;
            if (op == IR_JCC && ops[i].r1 == IR_CC_JTAB) {   // table entry: offset from the start of the table
                pa.patch32(ir_pos[i], tgt_byte - (ir_pos[i] - 4u * ops[i].aux));
                continue;
            }
            uint32_t disp_at = ir_pos[i] + ((op == IR_JMP) ? 1u : 2u);
            pa.patch_branch(disp_at, tgt_byte);
        }
    }
    __syncwarp();

    if (lane == 0u) {
        fj.code_off    = code_off;
        fj.code_len    = full;
        fj.reloc_off   = rel_off;
        fj.reloc_count = tot_rel;
        fj.error_code  = 0;
    }
}

__global__ void k_arch_d_lower_x86(
    FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_sorted_job_idx,
    uint32_t num_jobs,
    uint32_t* __restrict__ d_next_job,
    IrOp* __restrict__ d_ir_arena,
    const IrFuncMeta* __restrict__ d_meta,
    uint32_t* __restrict__ d_ir_to_byte,
    uint8_t* __restrict__ d_code_arena,
    uint32_t* __restrict__ d_code_bump,
    uint32_t code_arena_cap,
    RelocRec* __restrict__ d_reloc_arena,
    uint32_t* __restrict__ d_reloc_bump,
    uint32_t reloc_arena_cap,
    TargetCfg tgt)
{
    uint32_t lane = threadIdx.x & 31u;
    while (true) {
        uint32_t slot = 0u;
        if (lane == 0u) slot = atomicAdd(d_next_job, 1u);
        slot = __shfl_sync(0xFFFFFFFFu, slot, 0);
        if (slot >= num_jobs) break;
        uint32_t jid = d_sorted_job_idx ? d_sorted_job_idx[slot] : slot;
        lower_x86_warp(jid, lane, d_jobs, d_ir_arena, d_meta, d_ir_to_byte,
                       d_code_arena, d_code_bump, code_arena_cap,
                       d_reloc_arena, d_reloc_bump, reloc_arena_cap, tgt);
        GPUCC_REJOIN();  // AMD: all lanes must re-join before the next pass reads lane 0's slot
    }
}
#if GPUCC_PARTS & (GPUCC_PART_VREG | GPUCC_PART_HOST)
#include "gpu_ir_vreg_k.cuh"
#endif
#endif // GPUCC_PART_OPT | GPUCC_PART_VREG | GPUCC_PART_HOST
