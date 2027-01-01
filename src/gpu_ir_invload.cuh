#pragma once
// ============================================================
// Loads that give the same value in every iteration of a loop (O2_SW_INVLD; GPUCC_INVLOAD=0 switches it off). docs/gaps.md.
// Included by gpu_ir_opt2.cuh; opt2_run calls o2i_stage right before the fact words of the accesses are dropped.
//
//     for (j = 0; j < n; j++) h->me[i][j] = z->me[i][j] * v;
//
// The loop stage (o2_loop_stage) moves computations of a loop-invariant value in front of the loop, but of loads only those from
// the frame: it does not know what a pointer may reach. Here the facts are still there. This stage only marks: IR_FL_INV on a load
// says that, as long as its address does not change, it gives the same value wherever in its loop it runs, and that it may run in
// front of the loop. The loop stage then treats it like any other computation, so that a chain of loads and whatever lies
// between them (the decoding of a small pointer) moves as one.
//
// Marked are loads
//   - in a loop with no loop inside, of up to O2I_SPAN ops, without assembly, vector code, atomic or volatile accesses (class 0),
//     and with no calls but those known not to write memory the program can read (sqrt, atan, ...);
//   - that are ordinary accesses (class, IR_FL_PLAIN);
//   - that no store of the loop may overlap: irf_may_alias() on the fact words, and a store into the frame counts if it
//     reaches the part whose address is taken;
//   - that are certain to run once the loop is entered: on the way from the top to the first way out, and not jumped over.
//     So nothing is read that the program would not have read.
// The mark is gone when the loop stage is done; a copy it makes does not carry it, since the mark is about one loop.
// ============================================================
#define O2I_SPAN   1536u   // longest loop, in IR ops
#define O2I_STORES 24u     // different kinds of stores told apart; a loop with more is left alone
#define O2I_E(i)   S[O2S_W * (i) + 2u]   // last backward jump to op i, + 1

// The class of the access fits the op (o2p_fact), small pointers in memory included.
__device__ __forceinline__ uint32_t o2i_fact(const IrOp& o, uint32_t f) {
    if (irf_cls(f) == IRF_C_PTR && o2m_width(o.op) == 4u && (o2m_kind(o.op) & 1u) != 0u && (o.flags & IR_FL_PLAIN)) return f & IRF_ACC_MASK;
    return o2p_fact(o, f);
}
// Frame bytes whose address is taken, as a set of 8-byte cells (cells 1024 bytes apart share a bit). a: displacement + 2^31
__device__ __forceinline__ bool o2i_cell(const uint32_t* esc, uint32_t a) { const uint32_t c = (a >> 3) & 127u; return ((esc[c >> 5] >> (c & 31u)) & 1u) != 0u; }
__device__ __noinline__ uint32_t o2i_loop(IrOp* __restrict__ ops, const uint32_t* __restrict__ S, const uint32_t* __restrict__ F, uint32_t t, uint32_t e,
                                          const O2MCtx& cx, const uint32_t* esc) {
    uint32_t st[O2I_STORES], ns = 0u, nl = 0u;
    for (uint32_t i = t; i <= e; i++) {
        const IrOp o = ops[i];
        if (i > t && O2I_E(i) != 0u) return 0u;             // a loop inside
        if (o.op == IR_NOP || o.op == IR_FRAME_KILL || o.op == IR_JMP || (o.op == IR_JCC && o.r1 <= 15u)) continue;
        if (o.flags & 0x30u) return 0u;
        const O2Du du = o2_du(o);
        const uint32_t mk = o2m_kind(o.op);
        if (mk != 0u) {
            const uint8_t b = (mk >= 3u) ? o.r1 : o.r2;
            const bool frame = (b == RBP || b == RSP) && !ir_has_idx(o);
            if (frame) {
                if (mk >= 3u) {
                    const uint32_t a = (uint32_t)(int32_t)(int64_t)o.imm + 0x80000000u;
                    if (b == RSP || cx.esc_all) return 0u;
                    // (the range as a whole first, then the 8-byte cells in it)
                    if (a < cx.esc_hi && cx.esc_lo < a + o2m_width(o.op) && (o2i_cell(esc, a) || o2i_cell(esc, a + o2m_width(o.op) - 1u))) return 0u;
                }
                continue;
            }
            const uint32_t f = o2i_fact(o, F[i]);
            if (f == 0u) return 0u;
            if (mk <= 2u) { nl++; continue; }
            uint32_t k = 0u;
            while (k < ns && st[k] != f) k++;
            if (k == ns) { if (ns == O2I_STORES) return 0u; st[ns++] = f; }
            continue;
        }
        if (o.op == IR_LEA_IDX) continue;
        if (o.op == IR_CALL_SYM && (F[i] & IRF_CALL_NOWRITE)) continue;
        if (ir_is_mem_op(o.op) || o.op == IR_VEX || (du.prop & (O2P_BAIL | O2P_CALL | O2P_BRANCH))) return 0u;
        if (o.op == IR_IDIV64 || o.op == IR_DIV64 || o.op == IR_IDIV32 || o.op == IR_DIV32 || o.op == IR_RET || o.op == IR_UD2 || o.op == IR_UD2_P32) continue;
        if (!(du.prop & O2P_PURE)) return 0u;
    }
    if (nl == 0u) return 0u;
    uint32_t chg = 0u, skip = t;
    for (uint32_t i = t; i <= e; i++) {
        const IrOp o = ops[i];
        if (o.op == IR_NOP) continue;
        if (o.op == IR_JMP || o.op == IR_JCC) {
            const uint32_t g = (uint32_t)o.imm;
            if (g <= i || g > e) break;                     // a way out, or round again: nothing behind it is certain
            if (g > skip) skip = g;
            continue;
        }
        if (o2_du(o).prop & (O2P_STOP | O2P_CALL)) break;   // (a call might not come back)
        const uint32_t mk = o2m_kind(o.op);
        if (i < skip || mk == 0u || mk > 2u || o.r2 == RBP || o.r2 == RSP || (ir_has_idx(o) && ir_idx_reg(o) == RBP)) continue;
        const uint32_t f = o2i_fact(o, F[i]);
        uint32_t k = 0u;
        while (k < ns && !irf_may_alias(f, st[k], false)) k++;
        if (k < ns) continue;
        ops[i].flags |= IR_FL_INV; chg = 1u;
    }
    return chg;
}
// Every loop by the lane that owns its first op; the loops looked at are disjoint.
template <class SY>
__device__ __noinline__ void o2i_stage(SY& sy, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ S, uint32_t* __restrict__ F, const IrFuncMeta* fm,
                                       uint32_t c_s, uint32_t c_e) {
    uint32_t my_any = 0u;
    for (uint32_t i = c_s; i < c_e; i++) {
        O2M_JMIN(i) = 0xFFFFFFFFu; O2M_JMAX(i) = 0u; O2I_E(i) = 0u;
        if ((ops[i].op == IR_JCC || ops[i].op == IR_JMP) && (uint32_t)ops[i].imm <= i && i - (uint32_t)ops[i].imm <= O2I_SPAN) my_any = 1u;
    }
    if (!sy.any(my_any != 0u)) return;
    O2MCtx mx;
    o2m_escapes(sy, ops, n, S, c_s, c_e, mx, fm);
    uint32_t my_esc[4] = {0u, 0u, 0u, 0u}, esc[4];
    for (uint32_t i = c_s; i < c_e; i++) {
        int32_t d; uint32_t w;
        if (ops[i].op == IR_LEA && ops[i].r2 == RBP) { o2_lea_cover(ops[i], d, w); if (w == 0u) continue; }   // (unknown extent: esc_all)
        else if (ops[i].op == IR_FRAME_KILL && ops[i].r1 == 2u) { d = (int32_t)(int64_t)ops[i].imm; w = ops[i].aux; if (w == 0u) continue; }
        else continue;
        const uint32_t a = (uint32_t)d + 0x80000000u, c0 = a >> 3, c1 = (a + w - 1u) >> 3;
        if (c1 - c0 >= 127u) { my_esc[0] = my_esc[1] = my_esc[2] = my_esc[3] = 0xFFFFFFFFu; continue; }
        for (uint32_t c = c0; c <= c1; c++) my_esc[(c & 127u) >> 5] |= 1u << (c & 31u);
    }
    for (uint32_t k = 0u; k < 4u; k++) esc[k] = sy.or_all(my_esc[k]);
    sy.sync();
    for (uint32_t i = c_s; i < c_e; i++)
        if (O2M_JMIN(i) != 0xFFFFFFFFu && O2M_JMAX(i) >= i) O2I_E(i) = O2M_JMAX(i) + 1u;
    sy.sync();
    for (uint32_t i = c_s; i < c_e; i++) {
        const uint32_t e1 = O2I_E(i);
        if (e1 != 0u && e1 > i + 2u && e1 - 1u - i <= O2I_SPAN && !(F[i] & IRF_COLD)) o2i_loop(ops, S, F, i, e1 - 1u, mx, esc);
    }
    sy.sync();
}
