#pragma once
// ============================================================
// opt2, late folding: a value read from where it was stored a moment ago.
//
//     mov [b + x*s + d],S; ...; mov D,[b + x*s + d]      ->   mov [..],S; ...; mov D,S       (gone when D is S)
//     mov [b + x*s + d],S; ...; op D,[b + x*s + d]       ->   mov [..],S; ...; op D,S        (cmp, test, arithmetic, both register files)
//
// `a[i] = x; s += a[i];`. The value pass does this for [register + displacement]; it runs before the addresses of elements have taken the form
// [base + index * scale] and looks at no such operand. A value that goes through memory takes 5 cycles more, and in a sum or a recurrence that
// is time in every step of the loop.
//
// Anchored at the reader, i. Going up from it in a straight run (conditional jumps out of it do not matter; no label, call or unknown op) to the
// store with the same operand. In between nothing may write the registers of the address or S, and every other write must be to [the same
// base and index] at bytes that do not overlap. The store may be wider than the read (general registers only: the low bytes). S then lives up to
// i, and L says so. Only ordinary reads (IR_FL_PLAIN): a volatile object is read as often as the source says. Frame slots are left
// to the stages that know them.
// O2F_STFWD (GPUCC_OPT2C bit 15). Test: tests/hip/stfwd.c.
// ============================================================
// A plain store of one register or immediate: its width in bytes (0: not one), base and displacement.
__host__ __device__ __forceinline__ uint32_t o2f_store(const IrOp& q, uint8_t& base, int32_t& disp) {
    uint32_t w = 0u;
    switch (q.op) {
        case IR_MOV_MR64: case IR_MOVSD_MX: case IR_MOV_MI64: w = 8u; break;
        case IR_MOV_MR32: case IR_MOVSS_MX: case IR_MOV_MI32: w = 4u; break;
        case IR_MOV_MR16: case IR_MOV_MI16: w = 2u; break;
        case IR_MOV_MR8:  case IR_MOV_MI8:  w = 1u; break;
        default: return 0u;
    }
    if (q.flags & 0x30u) return 0u;
    base = ir_is_k(q.op) ? q.r2 : q.r1; disp = (int32_t)(uint32_t)q.imm;
    return w;
}
__host__ __device__ inline bool o2f_stfwd(IrOp* ops, uint32_t* L, uint32_t c_s, uint32_t i) {
    const IrOp o = ops[i];
    if (!(o.flags & IR_FL_PLAIN) || (o.flags & 0x31u) || o.r2 == RBP || o.r2 == RSP || o.r2 > 15u || o.r1 > 15u) return false;
    uint32_t w = 0u; uint8_t rop = 0u;
    bool xm = false, load = false, swap = false;               // swap: the stored value is the first operand
    switch (o.op) {
        case IR_MOV_RM64:   w = 8u; rop = IR_MOV_RR64; load = true; break;
        case IR_MOV_RM32:   w = 4u; rop = IR_MOV_RR32; break;
        case IR_MOVSXD_RM:  w = 4u; rop = IR_MOVSXD_RR; break;
        case IR_MOVZX_RM16: w = 2u; rop = IR_MOVZX_RR16; break;
        case IR_MOVSX_RM16: w = 2u; rop = IR_MOVSX_RR16; break;
        case IR_MOVZX_RM8:  w = 1u; rop = IR_MOVZX_RR8; break;
        case IR_MOVSX_RM8:  w = 1u; rop = IR_MOVSX_RR8; break;
        case IR_ADD_RM64:  w = 8u; rop = IR_ADD_RR64; break;
        case IR_OR_RM64:   w = 8u; rop = IR_OR_RR64; break;
        case IR_AND_RM64:  w = 8u; rop = IR_AND_RR64; break;
        case IR_SUB_RM64:  w = 8u; rop = IR_SUB_RR64; break;
        case IR_XOR_RM64:  w = 8u; rop = IR_XOR_RR64; break;
        case IR_CMP_RM64:  w = 8u; rop = IR_CMP_RR64; break;
        case IR_TEST_RM64: w = 8u; rop = IR_TEST_RR64; break;
        case IR_IMUL_RM64: w = 8u; rop = IR_IMUL_RR64; break;
        case IR_CMP_MR64:  w = 8u; rop = IR_CMP_RR64; swap = true; break;
        case IR_ADD_RM32:  w = 4u; rop = IR_ADD_RR32; break;
        case IR_OR_RM32:   w = 4u; rop = IR_OR_RR32; break;
        case IR_AND_RM32:  w = 4u; rop = IR_AND_RR32; break;
        case IR_SUB_RM32:  w = 4u; rop = IR_SUB_RR32; break;
        case IR_XOR_RM32:  w = 4u; rop = IR_XOR_RR32; break;
        case IR_CMP_RM32:  w = 4u; rop = IR_CMP_RR32; break;
        case IR_TEST_RM32: w = 4u; rop = IR_TEST_RR32; break;
        case IR_IMUL_RM32: w = 4u; rop = IR_IMUL_RR32; break;
        case IR_CMP_MR32:  w = 4u; rop = IR_CMP_RR32; swap = true; break;
        case IR_MOVSD_XM: w = 8u; rop = IR_MOVAPS_XX; xm = load = true; break;
        case IR_MOVSS_XM: w = 4u; rop = IR_MOVAPS_XX; xm = load = true; break;
        case IR_ADDSD_XM: w = 8u; rop = IR_ADDSD; xm = true; break;
        case IR_MULSD_XM: w = 8u; rop = IR_MULSD; xm = true; break;
        case IR_SUBSD_XM: w = 8u; rop = IR_SUBSD; xm = true; break;
        case IR_DIVSD_XM: w = 8u; rop = IR_DIVSD; xm = true; break;
        case IR_UCOMISD_XM: w = 8u; rop = IR_UCOMISD; xm = true; break;
        case IR_ADDSS_XM: w = 4u; rop = IR_ADDSS; xm = true; break;
        case IR_MULSS_XM: w = 4u; rop = IR_MULSS; xm = true; break;
        case IR_SUBSS_XM: w = 4u; rop = IR_SUBSS; xm = true; break;
        case IR_DIVSS_XM: w = 4u; rop = IR_DIVSS; xm = true; break;
        case IR_UCOMISS_XM: w = 4u; rop = IR_UCOMISS; xm = true; break;
        default: return false;
    }
    const bool idx = ir_has_idx(o);
    const int32_t disp = (int32_t)(uint32_t)o.imm;
    const uint32_t addr = O2_G(o.r2) | (idx ? O2_G(ir_idx_reg(o)) : 0u);
    uint32_t defs = 0u;                                        // written between the place reached and i
    uint32_t c = i;
    for (int steps = 0; c > c_s && steps < 24; steps++) {
        if (ops[c].flags & 1u) return false;
        const IrOp q = ops[--c];
        if (q.op == IR_NOP || q.op == IR_FRAME_KILL) { steps--; continue; }
        if (q.op == IR_CLABEL) return false;
        const O2Du d = o2_du(q);
        if ((d.prop & (O2P_BAIL | O2P_STOP | O2P_CALL)) || (d.def & addr)) return false;   // (no store writes a register: the address is the same one)
        if (q.op == IR_JCC && q.r1 <= 15u) continue;           // (left behind when it is taken)
        int32_t a = 0, b = 0;
        if (o2k_mem_write(q, d, a, b) != 0) {
            uint8_t qb = 0xFFu; int32_t qd = 0;
            const uint32_t qw = o2f_store(q, qb, qd);
            if (!qw || qb != o.r2 || ir_has_idx(q) != idx || (idx && q.aux != o.aux)) return false;
            if ((int64_t)qd + qw <= (int64_t)disp || (int64_t)disp + w <= (int64_t)qd) { defs |= d.def; continue; }
            const bool qx = q.op == IR_MOVSD_MX || q.op == IR_MOVSS_MX;
            if (ir_is_k(q.op) || qx != xm || qd != disp || (xm ? qw != w : qw < w)) return false;
            const uint8_t S = q.r2;
            if (xm ? (S >= 14u || o.r1 >= 14u) : (S > 15u || S == RSP || S == RBP)) return false;
            const uint32_t bS = xm ? o2_x(S) : O2_G(S);
            if (defs & bS) return false;
            for (uint32_t x = c + 1u; x <= i; x++) L[x] |= bS;
            bool same = load;
            if (rop == IR_MOV_RR32 && o.r1 == S) {             // the upper half is zero already if a 32-bit op made S
                for (uint32_t k = c, t = 0u; k > c_s && t < 8u && !(ops[k].flags & 1u); t++) {
                    const IrOp p = ops[--k];
                    const uint32_t pd = o2_du(p).def;
                    if (!(pd & bS)) continue;
                    uint32_t nx = 0u;
                    same = p.r1 == S && ((o2f_xfer(p, pd, nx) >> 24) & 13u) != 0u;
                    break;
                }
            }
            if (same && o.r1 == S) { ops[i].op = IR_NOP; return true; }
            ops[i] = IrOp{rop, swap ? S : o.r1, swap ? o.r1 : S, (uint8_t)(o.flags & 0xC0u), 0u, 0ull};
            return true;
        }
        defs |= d.def;
    }
    return false;
}
