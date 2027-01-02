#pragma once
// ============================================================
// Compares and the jumps behind them, in the finished code (O2_SW_CMPJMP; GPUCC_CMPJMP=0 switches it off). Included by gpu_ir_opt2.cuh; opt2_tail calls
// ocj_stage when operands have been folded into the compares. scripts/gccstudy/jumpforms.py counts the forms over many programs. Test: tests/hip/cmpjmp.c.
//
//   1. `x != y` and `x == y` of floating-point values as a condition are a value of two parts (an unordered result sets the same flags as an equal one):
//          ucomisd;  setne a;  setp b;  or a, b;  jne T      ->      ucomisd;  jp T;  jne T
//      and with `je T`, or as `sete; setnp; and`:  jp on;  je T;  on:
//   2. A compare of the same operands again, when the flags of the first are still there (the arms of `if (a < p->x) .. else if (a > p->x)`, the test of a
//      loop behind the one in front of it):      cmp A;  jg X;  cmp A;  jge Y      ->      cmp A;  jg X;  jge Y
//
// Each lane looks at its own part of the code only. The copies of short tests at the jumps that lead to them are made by the block order (obo_test).
// ============================================================
__device__ __forceinline__ uint32_t ocj_next(const IrOp* __restrict__ ops, uint32_t i, uint32_t e) {      // the next op that is code and that nothing jumps to, or e
    for (i++; i < e; i++) { if (ops[i].flags & 1u) return e; if (ops[i].op != IR_NOP && ops[i].op != IR_FRAME_KILL) return i; }
    return e;
}
__device__ __noinline__ void ocj_fpcond(IrOp* __restrict__ ops, const uint32_t* __restrict__ L, uint32_t n, uint32_t e, uint32_t i) {
    const uint8_t c1 = ops[i].r1, c2 = c1 == CC_NE ? CC_P : c1 == CC_P ? CC_NE : c1 == CC_E ? CC_NP : c1 == CC_NP ? CC_E : 0xFFu;
    if (c2 == 0xFFu) return;
    const uint8_t a = ops[i].r2; uint32_t at[8], m = 0u;
    at[m++] = i;
    auto wide = [&](uint32_t x, uint8_t r) { return x < e && ops[x].op == IR_MOVZX_RR8 && ops[x].r1 == r && ops[x].r2 == r; };
    uint32_t x = ocj_next(ops, i, e);
    if (wide(x, a)) { at[m++] = x; x = ocj_next(ops, x, e); }
    if (x >= e || ops[x].op != IR_SETCC || ops[x].r1 != c2 || ops[x].r2 == a) return;
    const uint8_t b = ops[x].r2; at[m++] = x; x = ocj_next(ops, x, e);
    if (wide(x, b)) { at[m++] = x; x = ocj_next(ops, x, e); }
    if (x >= e) return;
    const bool ne = c1 == CC_NE || c1 == CC_P; const IrOp q = ops[x];
    if (!(ne ? (q.op == IR_OR_RR64 || q.op == IR_OR_RR32) : (q.op == IR_AND_RR64 || q.op == IR_AND_RR32)) || !((q.r1 == a && q.r2 == b) || (q.r1 == b && q.r2 == a))) return;
    const uint8_t r = q.r1; at[m++] = x; x = ocj_next(ops, x, e);
    if (wide(x, r)) { at[m++] = x; x = ocj_next(ops, x, e); }
    if (x < e && (ops[x].op == IR_TEST_RR64 || ops[x].op == IR_TEST_RR32) && ops[x].r1 == r && ops[x].r2 == r) { at[m++] = x; x = ocj_next(ops, x, e); }
    if (x >= e || ops[x].op != IR_JCC || (ops[x].r1 != CC_E && ops[x].r1 != CC_NE) || (ops[x].flags & 0x30u)) return;
    const uint32_t t = (uint32_t)ops[x].imm, dead = O2_G(a) | O2_G(b) | O2_FLAGS;
    if (t >= n || x + 1u >= n || ((L[t] | L[x + 1u]) & dead)) return;
    // (the sets in front of the last one are upper halves the loads of 8 bits left: nobody reads them, a and b are dead)
    const bool on = ne == (ops[x].r1 == CC_NE);             // the jump is taken when the values are not equal
    for (uint32_t k = 0u; k < m; k++) { const uint8_t f = ops[at[k]].flags & 1u; ops[at[k]] = IrOp{IR_NOP, 0, 0, f, 0u, 0ull}; }
    const uint32_t p = at[m - 1u], to = on ? t : x + 1u;
    ops[p] = IrOp{IR_JCC, CC_P, 0, (uint8_t)(ops[p].flags & 1u), 0u, (uint64_t)to};
    ops[x].r1 = on ? CC_NE : CC_E;
    o2_mark_target(ops, to, !(to > p && to - p <= 8u));
}
__host__ __device__ __forceinline__ bool ocj_cmp(uint8_t op) {
    switch (op) {
        case IR_CMP_RR64: case IR_CMP_RR32: case IR_CMP_RI64: case IR_CMP_RI32: case IR_TEST_RR64: case IR_TEST_RR32: case IR_UCOMISD: case IR_UCOMISS:
        case IR_CMP_RM64: case IR_CMP_RM32: case IR_CMP_MR64: case IR_CMP_MR32: case IR_CMP_MR16: case IR_CMP_MR8: case IR_TEST_RM64: case IR_TEST_RM32:
        case IR_CMP_MI64: case IR_CMP_MI32: case IR_CMP_MI16: case IR_CMP_MI8: case IR_TEST_MI32: case IR_TEST_MI8: return true;
        default: return false;
    }
}
__device__ __noinline__ bool ocj_again(const IrOp* __restrict__ ops, uint32_t lo, uint32_t i) {
    const IrOp o = ops[i]; const O2Du d = o2_du(o);
    const bool mem = ir_is_k(o.op);
    if ((o.flags & 0x31u) || (mem && !(o.flags & IR_FL_PLAIN))) return false;
    for (uint32_t k = i, c = 0u; k-- > lo && c < 24u;) {
        const IrOp q = ops[k];
        if (q.op == IR_NOP || q.op == IR_FRAME_KILL) { if (q.flags & 1u) return false; continue; }
        if (q.op == o.op && q.r1 == o.r1 && q.r2 == o.r2 && q.imm == o.imm && (!mem || q.aux == o.aux) && !(q.flags & 0x30u) && (!mem || (q.flags & IR_FL_PLAIN))) return true;
        c++;
        if (q.op != IR_JCC) {
            const O2Du e = o2_du(q); int32_t a, b;
            if (!(e.prop & O2P_PURE) && !ir_is_mem_op(q.op)) return false;
            if (o2_fl_wr(e) || (e.def & d.use) || (e.prop & (O2P_STOP | O2P_BRANCH | O2P_CALL | O2P_BAIL)) || (mem && o2k_mem_write(q, e, a, b) != 0)) return false;
        } else if (q.r1 > 15u) return false;
        if (q.flags & 1u) return false;
    }
    return false;
}
template <class SY>
__device__ __noinline__ void ocj_stage(SY& sy, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ L, O2Pre* __restrict__ P, uint32_t c_s, uint32_t c_e) {
    uint32_t my_fp = 0u;
    for (uint32_t i = c_s; i < c_e; i++) {
        if (ops[i].op == IR_SETCC && (ops[i].r1 == CC_P || ops[i].r1 == CC_NP)) my_fp = 1u;
        else if (ocj_cmp(ops[i].op) && ocj_again(ops, c_s, i)) ops[i] = IrOp{IR_NOP, 0, 0, 0, 0u, 0ull};
    }
    if (!sy.any(my_fp != 0u)) return;
    if (!o2k_liveness(sy, ops, n, L, P, c_s, c_e)) return;
    for (uint32_t i = c_s; i < c_e; i++) if (ops[i].op == IR_SETCC) ocj_fpcond(ops, L, n, c_e, i);
    sy.sync();
}
