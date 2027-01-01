#pragma once
// ============================================================
// Arguments passed in memory, used where the caller put them (O2_SW_HOME; GPUCC_ARGHOME=0 switches it off). docs/gaps.md.
// Included by gpu_ir_opt2.cuh; opt2_tail calls o2h_stage first, when every slot that gets a register has it.
//
// The code generator copies every such argument into the frame at the entry, 8 bytes at a time, so that the stages for frame slots
// can give its parts registers. What is left in the frame then is a second copy of memory that is the function's own anyway
// (System V ABI 3.2.3): each access waits for two stores to be forwarded instead of one.
//
//     mov r10,[rbp+40] ; mov [rbp-72],r10 ; ... movsd xmm0,[rbp-72]     ->     ... movsd xmm0,[rbp+40]
//
// One slot at a time: [rbp-72] is renamed to [rbp+40] everywhere, stores included, when
//   - the copy stands in the straight code at the entry, in front of the first label, jump and call;
//   - every access of the function that touches the slot's bytes lies inside them and is a plain one ([rbp + disp], no index), and
//     no address of them is taken;
//   - nothing but the copy touches the argument's own 8 bytes.
// Whatever else used the slot later in the function simply moves along: it is only a place.
// ============================================================
#define O2H_MAX 16u     // slots per function
#define O2H_PRE 160u    // ops looked at at the entry
struct O2HCopy { uint32_t ld, st, s, h, w; };   // s, h: displacement + 2^31

// Bytes [d, d + w) of the frame that op i touches; w = 0: none; -1: unknown. addr: takes their address.
__device__ __forceinline__ void o2h_ref(const IrOp& o, uint32_t i, int32_t& d, int32_t& w, bool& addr) {
    o2x_frame_ref(o, i, d, w, addr);
    if (w > 0 && !addr && o.op < IR_K_FIRST && o.op != IR_VEX && ir_is_mem_op(o.op)) w = o2l_width(o.op);
    if (o.op == IR_LEA && o.r2 == RBP && w == 0) { d = (int32_t)(int64_t)o.imm; w = 0x1000000; }   // (the caller's side, up to anywhere)
}
template <class SY>
__device__ __noinline__ void o2h_stage(SY& sy, uint32_t lane, IrOp* __restrict__ ops, uint32_t n, uint32_t c_s, uint32_t c_e) {
    O2HCopy C[O2H_MAX]; uint32_t nc = 0u;
    if (lane == 0u && ops[0].op == IR_PUSH && ops[0].r1 == RBP && ops[1].op == IR_MOV_RR64 && ops[1].r1 == RBP && ops[1].r2 == RSP) {
        for (uint32_t i = 2u; i < n && i < O2H_PRE && nc < O2H_MAX; i++) {
            const IrOp o = ops[i];
            const O2Du du = o2_du(o);
            if (((o.flags & 1u) && o.op != IR_NOP) || o.op == IR_CLABEL || (du.prop & (O2P_BAIL | O2P_STOP | O2P_BRANCH | O2P_CALL))) break;
            if (o.op != IR_MOV_RM64 || o.r2 != RBP || ir_has_idx(o) || (o.flags & 0x30u) || (int32_t)(int64_t)o.imm < 16) continue;
            // the store of it: the only op that reads the register before it is written again
            uint32_t at = 0u, uses = 0u;
            for (uint32_t k = i + 1u; k < n && k < i + 64u; k++) {
                const IrOp q = ops[k];
                if (q.op == IR_NOP || q.op == IR_FRAME_KILL) continue;
                const O2Du dq = o2_du(q);
                if ((q.flags & 1u) || q.op == IR_CLABEL || (dq.prop & (O2P_BAIL | O2P_STOP | O2P_BRANCH | O2P_CALL))) break;
                if (dq.use & O2_G(o.r1)) {
                    if ((q.op == IR_MOV_MR64 || q.op == IR_MOV_MR32) && q.r1 == RBP && q.r2 == o.r1 && !ir_has_idx(q) && !(q.flags & 0x30u) && (int32_t)(int64_t)q.imm < 0 && at == 0u) at = k;
                    else uses++;
                }
                if (dq.def & O2_G(o.r1)) break;
            }
            if (at == 0u) continue;
            C[nc++] = O2HCopy{i, at, (uint32_t)(int32_t)(int64_t)ops[at].imm + 0x80000000u, (uint32_t)(int32_t)(int64_t)o.imm + 0x80000000u, ops[at].op == IR_MOV_MR64 ? 8u : 4u};
        }
    }
    nc = sy.max_all(lane == 0u ? nc : 0u);
    if (nc == 0u) return;
    for (uint32_t k = 0u; k < nc; k++) {
        if (lane != 0u) C[k] = O2HCopy{0u, 0u, 0u, 0u, 0u};
        C[k].ld = sy.max_all(C[k].ld); C[k].st = sy.max_all(C[k].st); C[k].s = sy.max_all(C[k].s); C[k].h = sy.max_all(C[k].h); C[k].w = sy.max_all(C[k].w);
    }
    uint32_t my_bad = 0u;
    for (uint32_t k = 0u; k < nc; k++)          // (two arguments in one slot)
        for (uint32_t j = k + 1u; j < nc; j++) if (C[j].s < C[k].s + C[k].w && C[k].s < C[j].s + C[j].w) my_bad |= (1u << j) | (1u << k);
    for (uint32_t i = c_s; i < c_e; i++) {
        int32_t d, w; bool addr;
        if (ops[i].op == IR_FRAME_KILL && ops[i].r1 == 2u) { d = (int32_t)(int64_t)ops[i].imm; w = (int32_t)ops[i].aux; addr = true; }   // a volatile object
        else o2h_ref(ops[i], i, d, w, addr);
        if (w == 0) continue;
        if (w < 0) { my_bad = 0xFFFFFFFFu; break; }
        const uint32_t a = (uint32_t)d + 0x80000000u, b = a + (uint32_t)w;
        for (uint32_t k = 0u; k < nc; k++) {
            if (a < C[k].s + C[k].w && C[k].s < b && (addr || a < C[k].s || b > C[k].s + C[k].w)) my_bad |= 1u << k;
            if (a < C[k].h + 8u && C[k].h < b && i != C[k].ld) my_bad |= 1u << k;
            if (i < C[k].st && a < C[k].s + C[k].w && C[k].s < b) my_bad |= 1u << k;          // (used before the copy)
        }
    }
    const uint32_t bad = sy.or_all(my_bad), good = ~bad & ((1u << nc) - 1u);
    if (good == 0u) return;
    for (uint32_t i = c_s; i < c_e; i++) {
        int32_t d, w; bool addr;
        if (ops[i].op == IR_FRAME_KILL) continue;
        o2h_ref(ops[i], i, d, w, addr);
        if (w <= 0 || addr) continue;
        const uint32_t a = (uint32_t)d + 0x80000000u;
        for (uint32_t k = 0u; k < nc; k++) {
            if (!((good >> k) & 1u) || a < C[k].s || a >= C[k].s + C[k].w) continue;
            if (i == C[k].st) ops[i].op = IR_NOP;
            else ops[i].imm = ir_set_disp(ops[i], (int64_t)d + (int64_t)C[k].h - (int64_t)C[k].s);
            break;
        }
    }
    sy.sync();
}
