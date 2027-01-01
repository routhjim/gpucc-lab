#pragma once
// ============================================================
// opt2, late folding: a floating-point value that was computed a moment ago.
//
//     movss D1,[a]; subss D1,[b]; ...; movss D2,[a]; subss D2,[b]     ->   ...; movaps D2,D1
//
// `(a[i] - b[i]) * (a[i] - b[i])` computes the difference twice. The same for add, mul and div, in both precisions.
// The copy costs nothing (it is renamed away); the two loads and the operation are gone. Either operand may be in a register instead
// (`movaps D2,A`, `subss D2,B`): in straight code the loads have been shared already.
//
// Anchored at the second operation, i. Going up from it in a straight run (no label, branch, call or unknown op): the load
// that began D2, the first operation, the load that began D1. In between nothing may write memory, the registers the
// operands come from (from where each is read first), or D1 behind its operation; nothing may read D2 before i. D1 has to be wanted behind i already, so that no life gets longer. Only
// ordinary accesses (IR_FL_PLAIN): a volatile object is read as often as the source says.
// O2F_FPAGAIN (GPUCC_OPT2C bit 14). Test: tests/hip/fpagain.c.
// ============================================================
// The same source operand: memory at the same address, or the same XMM register. What must not be written for that: o2f_src_regs.
__host__ __device__ __forceinline__ bool o2f_same_src(const IrOp& p, const IrOp& q, bool mem) {
    if (p.op != q.op || p.r2 != q.r2) return false;
    return !mem || (p.imm == q.imm && ((p.flags ^ q.flags) & 0x30u) == 0u && ir_has_idx(p) == ir_has_idx(q) && (!ir_has_idx(p) || p.aux == q.aux));
}
__host__ __device__ __forceinline__ uint32_t o2f_src_regs(const IrOp& q, bool mem) { return !mem ? o2_x(q.r2) : O2_G(q.r2) | (ir_has_idx(q) ? O2_G(ir_idx_reg(q)) : 0u); }
__host__ __device__ inline bool o2f_fp_again(IrOp* ops, const uint32_t* L, uint32_t n, uint32_t c_s, uint32_t i) {
    const IrOp o = ops[i];
    const bool omem = ir_is_k(o.op);                              // op D2,[m], or op D2,B
    if ((omem && !(o.flags & IR_FL_PLAIN)) || (o.flags & 1u) || o.r1 >= 14u || (!omem && (o.r2 >= 14u || o.r2 == o.r1))) return false;
    const bool dbl = o.op == IR_ADDSD_XM || o.op == IR_SUBSD_XM || o.op == IR_MULSD_XM || o.op == IR_DIVSD_XM ||
                     o.op == IR_ADDSD || o.op == IR_SUBSD || o.op == IR_MULSD || o.op == IR_DIVSD;
    const uint8_t ld = dbl ? IR_MOVSD_XM : IR_MOVSS_XM;
    const uint8_t D2 = o.r1;
    uint32_t addr = o2f_src_regs(o, omem), defs = 0u;             // registers of both operands; written between the place reached and i
    bool jmem = false;
    uint32_t j = 0xFFFFFFFFu, k = 0xFFFFFFFFu, c = i;
    for (int steps = 0; c > c_s && steps < 20; steps++) {
        if (ops[c].flags & 1u) return false;
        const IrOp q = ops[--c];
        if (q.op == IR_NOP || q.op == IR_FRAME_KILL) { steps--; continue; }
        if (q.op == IR_CLABEL) return false;
        const O2Du d = o2_du(q);
        int32_t a = 0, b = 0;
        if ((d.prop & (O2P_BAIL | O2P_STOP | O2P_BRANCH | O2P_CALL)) || o2k_mem_write(q, d, a, b) != 0) return false;
        if (j == 0xFFFFFFFFu) {                                   // looking for the load of D2
            if ((d.def | d.use) & o2_x(D2)) {
                jmem = q.op == ld;
                if (!(jmem ? (q.flags & IR_FL_PLAIN) != 0u : (q.op == IR_MOVAPS_XX && q.r2 < 14u && q.r2 != D2)) || q.r1 != D2) return false;
                j = c; addr |= o2f_src_regs(q, jmem);
                if (defs & addr) return false;
                continue;
            }
        } else if (k == 0xFFFFFFFFu) {                            // for the first operation
            if (q.op == o.op && q.r1 < 14u && q.r1 != D2 && (!omem || (q.flags & IR_FL_PLAIN)) && o2f_same_src(q, o, omem) && !(defs & o2_x(q.r1)) && (((i + 1u < n) ? L[i + 1u] : 0u) & o2_x(q.r1))) {
                if (addr & o2_x(q.r1)) return false;                  // (it writes what the second one reads)
                k = c; addr = o2f_src_regs(ops[j], jmem);             // (the second operand may be made between D1's load and its operation)
                continue;
            }
        } else if (d.def & o2_x(ops[k].r1)) {                     // for what began it
            if (q.r1 != ops[k].r1 || (jmem && !(q.flags & IR_FL_PLAIN)) || !o2f_same_src(q, ops[j], jmem)) return false;
            ops[j].op = IR_NOP;
            ops[i] = IrOp{IR_MOVAPS_XX, D2, ops[k].r1, (uint8_t)(o.flags & 0xC0u), 0u, 0ull};
            return true;
        }
        defs |= d.def;
        if (d.def & addr) return false;
    }
    return false;
}
