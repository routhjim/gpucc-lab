#pragma once
// ============================================================
// Registers per live range for what the frame-slot stage left in memory (O2_TGT_RANGES, O2_TGT_RSPLIT;
// GPUCC_RANGES=0 switches both off, 1 the second). Included by gpu_ir_opt2.cuh in front of opt2_run,
// which calls o2_range_stage once o2_slot_stage is through. docs/ranges.md has the reasons and the numbers.
//
// o2_slot_stage gives a slot one register for all its live ranges (two: one for those with a call). The
// code generator lets the locals of different scopes share a slot, so a slot of a large function has
// dozens of unrelated live ranges, and no register is free in all of them. And a register that one
// cold call destroys is lost to the slot in the whole function.
//
// This stage turns the question round. It proposes a register r for a slot and marks every place where
// r is taken (r is live, or an op writes it while the slot is live) as one where the slot is in memory. The
// "memory mode" bits (T) then spread along the edges on which the slot is live, and whatever they do
// not reach can live in r. For up to 32 slots at a time, one bit each:
//   A  whole live ranges: T spreads along every edge. What is free of T is renamed at once, enters the
//      register liveness L and leaves the slot's; then the next proposal for what is left.
//   B  parts of live ranges: T does not spread over an edge between places that run differently often
//      (freq, below), and the value moves between register and frame there. So a value that a call in an unlikely
//      arm would push out of its register is stored and loaded inside that arm. A proposal is accepted
//      if it saves more accesses than the moves cost, both weighted; the moves are laid by o2s_lay_moves.
// Two slots may be offered the same register: where both want it, the one with more accesses has it.
//
// Registers: the caller-saved ones and the callee-saved ones the function saves already.
//
// How often a place runs (4 bits, a factor of 4 per step): the loop depth from the backward jumps; one or two steps
// less in the arm of an `if` that makes a call where the other arm makes none, O2R_ARMS less in an arm of a jump table; 0 where
// the source says cold.
//
// Scratch: S (O2S_W words per op): 0 seeds (the slot has escaped or is accessed through memory here: T
// whatever the register), 1 LV (slot live in front of the op), 2 unused / 0, 3 T, 4 U (register part with an
// access) / 0, 5 slot mask, 6 kind (bits 0-7), edges on which a slot may move (8, 9), freq (16-19).
// ============================================================

#ifndef O2R_MAX_N
#define O2R_MAX_N 16384u // longer functions are left alone: they decide the compile time (sqlite3VdbeExec has 34000 ops)
#endif
#define O2R_SCORE 448u   // [32 * 16] accesses of slot j at which register r is free (weighted)
#define O2R_TRIED 960u   // [32] registers slot j has been offered
#define O2R_RM    992u   // [16] slots that are offered register r now
#define O2R_ANY   1008u  // slots with an offer
#define O2R_BUSY  448u   // [16] ... until the first offer: how often register r is taken; then in the upper half of O2R_TRIED[0..15]
#define O2R_SUM   O2S_SSA
#define O2R_WT(f) (1u << (2u * (f)))
#define O2R_REGS  (0xFFFFu & ~(O2_G(RSP) | O2_G(RBP)))
#define O2R_ARMS 3u      // an arm of a jump table runs this many steps less often than the jump
#define O2R_ARM_MAX 384u // longest arm of an `if` that is looked through for calls

#define O2R_SEED(i) S[O2S_W * (i)]
#define O2R_LV(i)   S[O2S_W * (i) + 1u]
#define O2R_HI(i)   S[O2S_W * (i) + 2u]
#define O2R_T(i)    S[O2S_W * (i) + 3u]
#define O2R_U(i)    S[O2S_W * (i) + 4u]
#define O2R_M(i)    S[O2S_W * (i) + 5u]
#define O2R_KW(i)   S[O2S_W * (i) + 6u]
#define O2R_K(i)    (O2R_KW(i) & 0xFFu)
#define O2R_FQ(i)   ((O2R_KW(i) >> 16) & 15u)
#define O2R_FALLS(i) (!(P[i].nx & O2_NX_STOP) && (i) + 1u < n)
#define O2R_S1(i)   (O2R_FALLS(i) ? (i) + 1u : 0xFFFFFFFFu)
#define O2R_S2(i)   (((P[i].nx & O2_NX_OUT) && (P[i].nx & O2_NX_OUT) != O2_NX_OUT) ? (P[i].nx & O2_NX_OUT) - 1u : 0xFFFFFFFFu)
#define O2R_MST 9u        // kind: a floating-point store of the whole slot. Its old value ends here, the new one is in memory
#define O2R_IS_ST(kd) ((kd) == O2S_S64 || (kd) == O2S_S32)
#define O2R_IS_LD(kd) ((kd) == O2S_L64 || (kd) == O2S_L32)
#define O2R_LOW(m)  ((uint32_t)__popc(((m) & (0u - (m))) - 1u))   // number of the lowest set bit

// 1: the ops [a, b) make a call on every way through them; 2: a jump back to `top` or further up; 0: neither.
// (Arms as the code generator lays them out: what a forward jump inside the stretch skips is conditional.)
__device__ inline uint32_t o2r_arm(const IrOp* ops, uint32_t a, uint32_t b, uint32_t top) {
    uint32_t skip = a, call = 0u;
    for (uint32_t x = a; x < b; x++) {
        const uint8_t op = ops[x].op;
        if (op == IR_JCC || op == IR_JMP) {
            const uint32_t t = (uint32_t)ops[x].imm;
            if (t <= top) return 2u;
            if (t > x && t <= b && t > skip) skip = t;
        } else if ((op == IR_CALL_SYM || op == IR_CALL_R64) && x >= skip) call = 1u;
    }
    return call;
}

// How often every op runs, into bits 16-19 of its KW word (see the head of this file).
template <class SY>
__device__ __noinline__ void o2r_freq(SY& sy, uint32_t lane, const IrOp* __restrict__ ops, uint32_t n, const O2Pre* __restrict__ P,
                                      uint32_t* __restrict__ S, const uint32_t* __restrict__ F, uint32_t* __restrict__ W, uint32_t c_s, uint32_t c_e) {
    for (uint32_t i = c_s; i < c_e; i++) { O2R_LV(i) = 0u; O2R_M(i) = 0u; O2R_T(i) = 0u; O2R_HI(i) = 0u; }
    sy.sync();
    for (uint32_t i = c_s; i < c_e; i++) {
        if (ops[i].op == IR_JCC && ops[i].r1 == IR_CC_JTAB) {   // an entry of a jump table: one arm of many
            const uint32_t t = O2R_S2(i);
            if (t != 0xFFFFFFFFu) atomicOr(&O2R_HI(t), 1u);
            continue;
        }
        if (ops[i].op == IR_JTAB) {   // the arms: from the first target to the last one
            uint32_t lo = 0xFFFFFFFFu, hi = 0u;
            for (uint32_t x = i + 1u; x < n && ((ops[x].op == IR_JCC && ops[x].r1 == IR_CC_JTAB) || ops[x].op == IR_NOP); x++) {
                const uint32_t t = (ops[x].op == IR_JCC) ? (uint32_t)ops[x].imm : 0u;
                if (t > 0u && t < n) { if (t < lo) lo = t; if (t > hi) hi = t; }
            }
            if (lo < hi) { atomicAdd(&O2R_T(lo), O2R_ARMS); atomicAdd(&O2R_T(hi), 0u - O2R_ARMS); }
            continue;
        }
        if (F[i] & IRF_COLD) continue;
        const uint32_t t = O2R_S2(i);
        if (t == 0xFFFFFFFFu) continue;
        if (o2_is_dispatch(ops[i], F, i)) continue;
        if (t <= i) { atomicMax(&O2R_LV(t), i + 1u); continue; }   // one loop per target, up to its last backward jump
        if (ops[i].op != IR_JCC || ops[i].r1 > 15u || t - i > O2R_ARM_MAX || t < i + 3u) continue;
        uint32_t e = t - 1u;
        while (e > i && ops[e].op == IR_NOP) e--;
        if (e == i) continue;
        const uint32_t e2 = (ops[e].op == IR_JMP) ? (uint32_t)ops[e].imm : 0u;
        const uint32_t ca = o2r_arm(ops, i + 1u, t, i);
        const uint32_t cb = (e2 > t && e2 < n && e2 - t <= O2R_ARM_MAX) ? o2r_arm(ops, t, e2, i) : 0u;
        if (ca + cb != 1u) continue;
        // (the arm that is jumped to keeps its first op at the old value: a move cannot stand on the jump)
        const uint32_t a = ca ? i + 1u : t + 1u, b = ca ? t : e2;
        if (a >= b) continue;
        atomicAdd(&O2R_T(a), 1u); atomicAdd(&O2R_T(b), 0xFFFFFFFFu);
    }
    sy.sync();
    for (uint32_t i = c_s; i < c_e; i++) {
        const uint32_t b = O2R_LV(i);
        if (b) { atomicAdd(&O2R_M(i), 1u); if (b < n) atomicAdd(&O2R_M(b), 0xFFFFFFFFu); }
    }
    sy.sync();
    uint32_t d = 0u, u = 0u;
    for (uint32_t i = c_s; i < c_e; i++) { d += O2R_M(i); u += O2R_T(i); }
    W[O2R_SUM + 2u * (lane & 31u)] = d; W[O2R_SUM + 2u * (lane & 31u) + 1u] = u;
    sy.sync();
    d = 0u; u = 0u;
    for (uint32_t l = 0; l < (lane & 31u); l++) { d += W[O2R_SUM + 2u * l]; u += W[O2R_SUM + 2u * l + 1u]; }
    for (uint32_t i = c_s; i < c_e; i++) {
        d += O2R_M(i); u += O2R_T(i);
        // (the first op of an arm runs, for this purpose, as often as the jump: a move cannot stand on the jump)
        int32_t un = (int32_t)u - ((O2R_HI(i) & 1u) ? (int32_t)O2R_ARMS : 0);
        un = (un < 0) ? 0 : (un > (int32_t)O2R_ARMS + 2) ? (int32_t)O2R_ARMS + 2 : un;
        int32_t f = 4 + (int32_t)((d > 4u) ? 4u : d) - un;
        if (f < 1) f = 1;
        if (F[i] & IRF_COLD) f = 0;
        O2R_KW(i) = (uint32_t)f << 16;
    }
    sy.sync();
}

// The 32 most used slots that are still accessed in memory, into the work area; false: none, or not a function for this.
template <class SY>
__device__ __noinline__ bool o2r_pick_slots(SY& sy, uint32_t lane, const IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ S,
                                            uint32_t* __restrict__ W, uint32_t batch, uint32_t c_s, uint32_t c_e, bool& use_kill) {
    const uint32_t cap = (n < O2S_CELLS) ? n : O2S_CELLS;
    for (uint32_t i = c_s; i < c_e; i++) { O2R_SEED(i) = 0u; O2R_T(i) = 0u; }
    if (lane == 0u) W[O2S_NC] = 0u;
    sy.sync();
    const bool paged = n < 1024u;   // (see o2_slot_stage: the table leaves out unused parts of the frame)
    if (paged) {
        if (lane == 0u) for (uint32_t q = 0; q < 64u; q++) W[O2S_CL + q] = 0u;
        sy.sync();
        for (uint32_t i = c_s; i < c_e; i++) {
            const IrOp o = ops[i];
            if (!ir_is_mem_op(o.op) || (o.r1 != RBP && o.r2 != RBP) || (int32_t)(int64_t)o.imm >= 0) continue;
            const uint32_t k = (uint32_t)(-(int32_t)(int64_t)o.imm - 1) >> 2;
            for (uint32_t x = k ? k - 1u : 0u; x <= k; x++) if (x < 32768u) atomicOr(&W[O2S_CL + (x >> 9)], 1u << ((x >> 4) & 31u));
        }
        sy.sync();
        if (lane == 0u) { uint32_t r = 0u; for (uint32_t q = 0; q < 64u; q++) { W[O2S_REG + q] = r; r += (uint32_t)__popc(W[O2S_CL + q]); } }
        sy.sync();
    }
    #define O2R_CK(k) (paged ? o2s_cell_row(W, (k)) : (k))
    uint32_t my_bad = 0u, my_nokill = 0u;
    for (uint32_t i = c_s; i < c_e; i++) {
        const IrOp o = ops[i];
        if (o.op == IR_NOP) continue;
        if (o.op == IR_FRAME_KILL) {
            if (o.r1 == 1u) my_nokill = 1u;
            if (o.r1 == 2u) {   // a volatile object: none of its cells is a slot
                const int64_t a = -(int64_t)(int32_t)(int64_t)o.imm, b = a - (int64_t)o.aux;
                for (int64_t k = (b > 0) ? (b >> 2) : 0; 4 * k < a && k < 32768; k++) { const uint32_t c = O2R_CK((uint32_t)k); if (c < cap) atomicOr(&S[O2S_W * c], O2S_F_BAD); }
            }
            continue;
        }
        if (!ir_is_mem_op(o.op) || o.op == IR_LEA_IDX || ir_has_idx(o) || (o.flags & 0x30u) != 0u) continue;
        int32_t w = 0; bool st = false;
        switch (o.op) {
            case IR_MOV_RM64: w = 8; break;
            case IR_MOV_MR64: w = 8; st = true; break;
            case IR_MOV_RM32: case IR_MOVSXD_RM: w = 4; break;
            case IR_MOV_MR32: w = 4; st = true; break;
            case IR_MOVSX_RM16: case IR_MOVZX_RM16: w = 2; break;
            case IR_MOV_MR16: w = 2; st = true; break;
            case IR_MOVSX_RM8: case IR_MOVZX_RM8: w = 1; break;
            case IR_MOV_MR8: w = 1; st = true; break;
            default: break;   // floating point: an escape of what it overlaps, see o2s_classify
        }
        if (w == 0 || (st ? o.r1 : o.r2) != RBP) continue;
        const int32_t d = (int32_t)(int64_t)o.imm;
        if (d >= 0) continue;
        if (d + w > 0) { my_bad = 1u; continue; }
        const uint32_t wt = O2R_WT(O2R_FQ(i));
        if (w >= 4 && (d & 3) == 0) {
            const uint32_t k0 = (uint32_t)(-d - 4) >> 2, k = O2R_CK(k0);
            if (k < cap) {
                atomicOr(&S[O2S_W * k], (w == 8) ? O2S_F_H8 : O2S_F_H4);
                atomicAdd(&S[O2S_W * k + 3u], wt);
                if (w == 8) atomicOr(&S[O2S_W * (k - 1u)], O2S_F_TL);
            } else if (w == 8) { const uint32_t u = O2R_CK(k0 - 1u); if (u < cap) atomicOr(&S[O2S_W * u], O2S_F_BAD); }
        } else if (w < 4 && (d & 3) == 0) {
            const uint32_t k = O2R_CK((uint32_t)(-d - 4) >> 2);
            if (k < cap) { atomicOr(&S[O2S_W * k], (w == 1) ? (st ? O2S_F_S1 : O2S_F_L1) : (st ? O2S_F_S2 : O2S_F_L2)); atomicAdd(&S[O2S_W * k + 3u], wt); }
        } else if (w < 4) {
            const uint32_t k = O2R_CK((uint32_t)(-d - 1) >> 2);
            if (k < cap) atomicOr(&S[O2S_W * k], O2S_F_ODD);
        }
    }
    #undef O2R_CK
    if (sy.any(my_bad != 0u)) return false;
    use_kill = !sy.any(my_nokill != 0u);
    if (lane == 0u) {
        uint32_t* const K = W + O2S_WT;
        uint32_t cnt = 0u;
        for (uint32_t k = 0; k < cap; k++) {
            const uint32_t wt = S[O2S_W * k + 3u];
            if (wt == 0u) continue;
            const uint32_t f = S[O2S_W * k];
            if (!(f & (O2S_F_H4 | O2S_F_H8 | O2S_F_S1 | O2S_F_S2)) || (f & (O2S_F_TL | O2S_F_BAD))) continue;
            if (!(f & (O2S_F_H4 | O2S_F_H8)) && (f & O2S_F_ODD)) continue;
            if ((f & O2S_F_H8) && (S[O2S_W * (k - 1u)] & (O2S_F_H4 | O2S_F_H8 | O2S_F_BAD))) continue;
            const uint32_t key = (((wt > 0xFFFFFu) ? 0xFFFFFu : wt) << 12) | (4095u - k);
            if (cnt == 32u && key <= K[31]) continue;
            if (batch) {
                const int32_t d = -(int32_t)(4u * (paged ? o2s_row_cell(W, k) : k) + 4u);
                bool seen = false;
                for (uint32_t q = 0; q < 32u * batch && q < 64u; q++) if ((int32_t)W[O2S_SKIP + q] == d) { seen = true; break; }
                if (seen) continue;
            }
            uint32_t j = (cnt < 32u) ? cnt : 31u;
            while (j > 0u && K[j - 1u] < key) { K[j] = K[j - 1u]; j--; }
            K[j] = key;
            if (cnt < 32u) cnt++;
        }
        uint32_t w8m = 0u, w2m = 0u, w1m = 0u;
        for (uint32_t j = 0; j < cnt; j++) {
            const uint32_t k = 4095u - (K[j] & 4095u), f = S[O2S_W * k];
            ((int32_t*)(W + O2S_DISP))[j] = -(int32_t)(4u * (paged ? o2s_row_cell(W, k) : k) + 4u);
            K[j] >>= 12;
            if (f & O2S_F_H8) w8m |= (1u << j);
            else if (!(f & O2S_F_H4)) { if (f & O2S_F_S2) w2m |= (1u << j); else w1m |= (1u << j); }
        }
        W[O2S_W2] = w2m; W[O2S_W1] = w1m;
        for (uint32_t u = 0; u < 64u; u++) W[O2S_REG + u] = 0xFFu;
        if (batch < 2u) for (uint32_t j = 0; j < 32u; j++) W[O2S_SKIP + 32u * batch + j] = (j < cnt) ? W[O2S_DISP + j] : 0u;
        W[O2S_NC] = cnt; W[O2S_W8] = w8m;
    }
    sy.sync();
    return W[O2S_NC] != 0u;
}

// What every op does with the slots, where they have escaped, where they are live. ns: slots that must not be
// moved between register and frame; act: slots this stage may rename.
template <class SY>
__device__ __noinline__ bool o2r_analyse(SY& sy, const IrOp* __restrict__ ops, uint32_t n, const uint32_t* __restrict__ L, const O2Pre* __restrict__ P,
                                         uint32_t* __restrict__ S, const uint32_t* __restrict__ F, const uint32_t* __restrict__ W,
                                         bool use_kill, uint32_t c_s, uint32_t c_e, uint32_t& ns, uint32_t& act) {
    const uint32_t nc = W[O2S_NC], w8 = W[O2S_W8], w2 = W[O2S_W2], w1 = W[O2S_W1];
    const uint32_t all_sl = (nc >= 32u) ? 0xFFFFFFFFu : ((1u << nc) - 1u);
    uint32_t my_bad = 0u, my_vol = 0u, my_ns = 0u, my_esc = 0u;
    for (uint32_t i = c_s; i < c_e; i++) {
        uint32_t m = 0u;
        const uint32_t kd = o2s_classify(ops[i], i, W, nc, w8, use_kill, m, true, w2, w1);
        if (kd == O2S_BAD) my_bad = 1u;
        if (kd == O2S_ESC) my_esc = 1u;
        if (kd >= O2S_L64 && kd <= O2S_S32 && !irf_nonvol(F[i])) my_vol |= m;
        if (kd == O2S_ESC && ops[i].r1 == RBP && !ir_has_idx(ops[i])) {   // a store narrower than the slot: a load behind it would stall
            const uint8_t so = ops[i].op;
            const uint32_t sw = (so == IR_MOV_MR8) ? 1u : (so == IR_MOV_MR16) ? 2u : (so == IR_MOV_MR32 || so == IR_MOVSS_MX) ? 4u : 0u;
            if (sw) my_ns |= m & ((sw < 4u) ? ~((sw == 2u) ? (w2 | w1) : w1) : w8);
        }
        O2R_M(i) = m; O2R_KW(i) = (O2R_KW(i) & 0xF0000u) | kd;
        O2R_SEED(i) = 0u; O2R_LV(i) = 0u; O2R_HI(i) = 0u; O2R_T(i) = 0u; O2R_U(i) = 0u;
    }
    if (sy.any(my_bad != 0u)) return false;
    const uint32_t vol = sy.or_all(my_vol);   // may be volatile: its address escapes where it is taken
    ns = vol | sy.or_all(my_ns);
    // escapes, forward: SEED = escaped slots; T = registers that hold a frame address; U = slots those addresses belong to
    if (sy.any(my_esc != 0u)) {
        bool again = true; uint32_t iters = 0u;
        while (again && iters < 400u) {
            uint32_t my_ch = 0u;
            for (uint32_t i = c_s; i < c_e; i++) {
                const uint32_t kd = O2R_K(i), R = O2R_T(i);
                uint32_t e = O2R_SEED(i), A = O2R_U(i);
                if (e == 0u && R == 0u && kd != O2S_ESC) continue;
                O2Prov v{0u, 0u, 0u, 0u, 0u};
                if (kd == O2S_KILL) { e &= ~O2R_M(i); A &= ~O2R_M(i); }
                if (R || kd == O2S_ESC) v = o2s_prov(ops[i], P[i], kd, O2R_M(i), vol, R, A);
                e |= v.leak;
                for (uint32_t k = 0; k < 2u; k++) {
                    const uint32_t s = k ? O2R_S2(i) : O2R_S1(i);
                    if (s == 0xFFFFFFFFu) continue;
                    if (e & ~O2R_SEED(s)) { atomicOr(&O2R_SEED(s), e); my_ch = 1u; }
                    const uint32_t ro = v.rold & L[s] & 0xFFFFu, rn = v.rnew & L[s] & 0xFFFFu;
                    if ((ro | rn) == 0u) continue;
                    const uint32_t a = (ro ? A : 0u) | (rn ? v.anew : 0u);
                    if (a == 0u) continue;
                    if ((ro | rn) & ~O2R_T(s)) { atomicOr(&O2R_T(s), ro | rn); my_ch = 1u; }
                    if (a & ~O2R_U(s)) { atomicOr(&O2R_U(s), a); my_ch = 1u; }
                }
            }
            again = sy.any(my_ch != 0u);
            iters++;
        }
        if (again) return false;
        for (uint32_t i = c_s; i < c_e; i++) {
            const uint32_t kd = O2R_K(i), R = O2R_T(i);
            if (kd >= O2S_L64 && kd <= O2S_S32) continue;
            uint32_t t = 0u, nk = kd;
            if (R || kd == O2S_ESC) t = o2s_prov(ops[i], P[i], kd, O2R_M(i), vol, R, O2R_U(i)).touch;
            if (kd == O2S_ESC) t |= O2R_M(i) & vol;
            if (t) { nk = O2S_ESC; O2R_M(i) = t; }
            else if (kd == O2S_ESC) { nk = O2S_NONE; O2R_M(i) = 0u; }
            if (nk == O2S_ESC && (ops[i].op == IR_MOVSD_MX || ops[i].op == IR_MOVSS_MX) && ops[i].r1 == RBP && !ir_has_idx(ops[i]) &&
                (t & (t - 1u)) == 0u && !(t & vol) && (int32_t)W[O2S_DISP + O2R_LOW(t)] == (int32_t)(int64_t)ops[i].imm &&
                ((ops[i].op == IR_MOVSD_MX) ? (w8 & t) != 0u : ((w8 | w2 | w1) & t) == 0u)) nk = O2R_MST;
            if (ops[i].op == IR_LEAVE) { nk = O2S_END; O2R_M(i) = all_sl & ~vol; }
            O2R_KW(i) = (O2R_KW(i) & ~0xFFu) | nk;
        }
        sy.sync();
    }
    // the low and the upper half may still be read, backward (as in o2_slot_stage)
    {
        bool again = true; uint32_t iters = 0u;
        while (again && iters < 400u) {
            uint32_t my_ch = 0u;
            uint32_t nlo = (c_e < n) ? O2R_LV(c_e) : 0u, nhi = (c_e < n) ? O2R_HI(c_e) : 0u;
            for (uint32_t i = c_e; i-- > c_s;) {
                const uint32_t nx = P[i].nx, kd = O2R_K(i), m = O2R_M(i), t = O2R_S2(i), e = O2R_SEED(i);
                uint32_t olo = (nx & O2_NX_STOP) ? 0u : nlo, ohi = (nx & O2_NX_STOP) ? 0u : nhi;
                if (t != 0xFFFFFFFFu) { olo |= O2R_LV(t); ohi |= O2R_HI(t); }
                switch (kd) {
                    case O2S_L64: case O2S_ESC: nlo = olo | m; nhi = ohi | (m & w8); break;
                    case O2S_L32: nlo = olo | m; nhi = ohi; break;
                    case O2S_S64: case O2S_KILL: case O2R_MST: nlo = olo & ~m; nhi = ohi & ~m; break;
                    case O2S_S32: nlo = olo & ~m; nhi = ohi; break;
                    case O2S_END: nlo = (olo | e) & ~m; nhi = (ohi | (e & w8)) & ~m; break;
                    default: nlo = olo; nhi = ohi; break;
                }
                if (kd != O2S_END) { nlo |= e; nhi |= (e & w8); }
                if (nlo != O2R_LV(i)) { O2R_LV(i) = nlo; my_ch = 1u; }
                if (nhi != O2R_HI(i)) { O2R_HI(i) = nhi; my_ch = 1u; }
            }
            again = sy.any(my_ch != 0u);
            iters++;
        }
        if (again) return false;
    }
    uint32_t my_half = 0u;
    for (uint32_t i = c_s; i < c_e; i++) O2R_LV(i) |= O2R_HI(i);
    sy.sync();
    for (uint32_t i = c_s; i < c_e; i++) {
        const uint32_t kd = O2R_K(i), m = O2R_M(i);
        uint32_t in = (kd == O2S_ESC) ? m : 0u, out = (kd == O2R_MST) ? m : 0u;
        // a 32-bit store whose old upper half is read later: this live range is no plain scalar
        const uint32_t half = (kd == O2S_S32 && i + 1u < n) ? m & O2R_HI(i + 1u) : 0u;
        if (half) { O2R_KW(i) = (O2R_KW(i) & ~0xFFu) | O2S_ESC; my_half |= half; in = half; out = half; }
        if (in) atomicOr(&O2R_SEED(i), in);
        if (out && i + 1u < n) atomicOr(&O2R_SEED(i + 1u), out);
    }
    ns |= sy.or_all(my_half);
    act = all_sl;
    sy.sync();
    for (uint32_t i = c_s; i < c_e; i++) { O2R_HI(i) = 0u; O2R_U(i) = 0u; O2R_T(i) = 0u; }
    sy.sync();
    return true;
}

// Offers every slot of `want` the register it has not been offered yet that is free at most of its accesses. False: no offers.
template <class SY>
__device__ __noinline__ bool o2r_offer(SY& sy, uint32_t lane, uint32_t n, const uint32_t* __restrict__ L, const O2Pre* __restrict__ P,
                                       uint32_t* __restrict__ S, uint32_t* __restrict__ W, uint32_t want, uint32_t cand, uint32_t turn, uint32_t c_s, uint32_t c_e) {
    for (uint32_t r = 0; r < 16u; r++) W[O2R_SCORE + (lane & 31u) * 16u + r] = 0u;
    sy.sync();
    for (uint32_t i = c_s; i < c_e; i++) {
        const uint32_t kd = O2R_K(i), b = O2R_M(i) & want;
        if (b == 0u || kd < O2S_L64 || kd > O2S_S32) continue;
        const uint32_t j = O2R_LOW(b);
        uint32_t fr = cand & ~W[O2R_TRIED + j];   // (cand: low half only)
        if (O2R_IS_LD(kd)) {
            if (O2R_SEED(i) & b) continue;
            fr &= ~L[i];
            if (i + 1u < n && (O2R_LV(i + 1u) & b)) fr &= ~P[i].def;
        } else {
            if (i + 1u >= n || !(O2R_LV(i + 1u) & b) || (O2R_SEED(i + 1u) & b)) continue;
            fr &= ~L[i + 1u];
        }
        const uint32_t w = O2R_WT(O2R_FQ(i));
        while (fr) { const uint32_t r = O2R_LOW(fr); fr &= fr - 1u; atomicAdd(&W[O2R_SCORE + 16u * j + r], w); }
    }
    sy.sync();
    if (lane == 0u) {
        uint32_t any = 0u;
        for (uint32_t r = 0; r < 16u; r++) W[O2R_RM + r] = 0u;
        for (uint32_t j = 0; j < 32u; j++) {
            if (!((want >> j) & 1u)) continue;
            W[O2S_REG + j] = 0xFFu;
            uint32_t br = 16u; uint64_t bs = 0u;
            for (uint32_t r = 0; r < 16u; r++) {
                const uint32_t sc = W[O2R_SCORE + 16u * j + r];
                if (sc == 0u) continue;
                // a register that few others are offered and that is free in most of the function; now and then a callee-saved one, for what lives across calls
                uint64_t s = (uint64_t)sc * 4096u / ((3u + (uint32_t)__popc(W[O2R_RM + r])) * (8u + (W[O2R_TRIED + r] >> 16)));
                if (turn % 3u == 1u && (O2_CALLEE_SAVED & O2_G(r))) s *= 8u;
                if (s > bs) { bs = s; br = r; }
            }
            if (br == 16u) continue;
            W[O2S_REG + j] = br; W[O2R_TRIED + j] |= 1u << br; W[O2R_RM + br] |= 1u << j; any |= 1u << j;
        }
        W[O2R_ANY] = any;
    }
    sy.sync();
    return W[O2R_ANY] != 0u;
}

// Places where the register offered to a slot of `on` is taken, or the slot is in memory for other reasons, into T.
__device__ __forceinline__ uint32_t o2r_taken(uint32_t i, uint32_t n, const uint32_t* __restrict__ L, const O2Pre* __restrict__ P,
                                              const uint32_t* __restrict__ S, const uint32_t* __restrict__ W, uint32_t on, uint32_t done, uint32_t cand) {
    const uint32_t live = O2R_LV(i) & on;
    if (live == 0u) return 0u;
    uint32_t t = O2R_SEED(i), b = L[i] & cand;
    while (b) { t |= W[O2R_RM + O2R_LOW(b)]; b &= b - 1u; }
    b = P[i].def & cand;
    if (b) {
        uint32_t out = 0u;
        const uint32_t s1 = O2R_S1(i), s2 = O2R_S2(i);
        if (s1 != 0xFFFFFFFFu) out |= O2R_LV(s1);
        if (s2 != 0xFFFFFFFFu) out |= O2R_LV(s2);
        if (O2R_IS_ST(O2R_K(i))) out &= ~O2R_M(i);
        uint32_t d = 0u;
        while (b) { d |= W[O2R_RM + O2R_LOW(b)]; b &= b - 1u; }
        t |= d & out;
    }
    // A store of a slot that has a register writes it at the op, in front of the moves on the edge behind it:
    if (done && O2R_IS_ST(O2R_K(i)) && i + 1u < n) {                         // ... an accepted slot's, while this one is live
        const uint32_t a = O2R_M(i) & done & O2R_LV(i + 1u) & ~O2R_T(i + 1u);
        if (a) t |= W[O2R_RM + W[O2S_REG + O2R_LOW(a)]] & O2R_LV(i + 1u);
    }
    if (done && i > 0u && O2R_IS_ST(O2R_K(i - 1u)) && (O2R_M(i - 1u) & live)) {   // ... this one's, while an accepted slot leaves the register
        const uint32_t a = O2R_M(i - 1u);
        uint32_t q = O2R_LV(i - 1u) & O2R_LV(i) & ~O2R_T(i - 1u) & done;
        while (q) { if (W[O2S_REG + O2R_LOW(q)] == W[O2S_REG + O2R_LOW(a)]) t |= a; q &= q - 1u; }
    }
    return t & live;
}

// Spreads word w (3: T, 4: U) of the slots in `on` along the edges on which they are live (as phase 4 of o2_slot_stage).
// split: T stops at the edges on which a slot may move; U stays among places in register mode.
template <class SY>
__device__ __noinline__ bool o2r_spread(SY& sy, uint32_t n, const O2Pre* __restrict__ P, uint32_t* __restrict__ S, uint32_t w, uint32_t on, bool split,
                                        uint32_t c_s, uint32_t c_e) {
    bool again = true; uint32_t iters = 0u;
    while (again && iters < 800u) {
        uint32_t my_ch = 0u;
        const bool fwd = (iters & 1u) == 0u;
        for (uint32_t x = c_s; x < c_e; x++) {
            const uint32_t i = fwd ? x : (c_e - 1u - (x - c_s));
            const uint32_t s1 = O2R_S1(i), s2 = O2R_S2(i), kw = O2R_KW(i), kd = kw & 0xFFu;
            uint32_t l1 = (s1 != 0xFFFFFFFFu) ? O2R_LV(s1) & on : 0u, l2 = (s2 != 0xFFFFFFFFu) ? O2R_LV(s2) & on : 0u;
            if ((l1 | l2) == 0u) continue;
            uint32_t la = O2R_LV(i) & on;
            const uint32_t sb = O2R_IS_ST(kd) ? O2R_M(i) : 0u;
            if (w == 3u) {
                if (split) { if (kw & 0x100u) l1 &= sb; if (kw & 0x200u) l2 &= sb; }
            } else {
                if (l1) l1 &= ~O2R_T(s1);
                if (l2) l2 &= ~O2R_T(s2);
                la &= ~O2R_T(i);
            }
            uint32_t g = 0u, my = S[O2S_W * i + w];
            if (l1) g |= S[O2S_W * s1 + w] & l1;
            if (l2) g |= S[O2S_W * s2 + w] & l2;
            const uint32_t need = g & la & ~sb & ~my;
            if (need) { atomicOr(&S[O2S_W * i + w], need); my |= need; my_ch = 1u; }
            const uint32_t out = (my & la & ~sb) | (g & sb);
            if (out) {
                if (l1) { const uint32_t nd = out & l1 & ~S[O2S_W * s1 + w]; if (nd) { atomicOr(&S[O2S_W * s1 + w], nd); my_ch = 1u; } }
                if (l2) { const uint32_t nd = out & l2 & ~S[O2S_W * s2 + w]; if (nd) { atomicOr(&S[O2S_W * s2 + w], nd); my_ch = 1u; } }
            }
        }
        again = sy.any(my_ch != 0u);
        iters++;
    }
    return !again;
}

// Of two slots that want the same register at the same place the one with fewer accesses goes to memory. True: there were such places.
template <class SY>
__device__ __noinline__ bool o2r_settle(SY& sy, uint32_t n, uint32_t* __restrict__ S, const uint32_t* __restrict__ W, uint32_t on, uint32_t c_s, uint32_t c_e) {
    uint32_t multi = 0u;
    for (uint32_t r = 0; r < 16u; r++) if (__popc(W[O2R_RM + r] & on) > 1) multi |= 1u << r;
    uint32_t my_c = 0u;
    if (multi) for (uint32_t i = c_s; i < c_e; i++) {
        const uint32_t reg = O2R_LV(i) & ~O2R_T(i) & on;
        if (reg == 0u) continue;
        uint32_t t = 0u;
        if (reg & (reg - 1u)) {
            uint32_t q = multi;
            while (q) { const uint32_t x = reg & W[O2R_RM + O2R_LOW(q)]; q &= q - 1u; t |= x & (x - 1u); }
        }
        // A store writes the register at the op, in front of the moves on the edge behind it: a slot that is in the
        // same register up to there must be in memory already, unless it keeps the register (then the stored one loses it).
        const uint32_t a = (O2R_IS_ST(O2R_K(i)) && i + 1u < n) ? O2R_M(i) & on & O2R_LV(i + 1u) & ~O2R_T(i + 1u) : 0u;
        if (a) {
            const uint32_t x = reg & O2R_LV(i + 1u) & ~a & W[O2R_RM + W[O2S_REG + O2R_LOW(a)]];
            t |= x & (~(a - 1u) | O2R_T(i + 1u));
        }
        if (t) O2R_U(i) = t;
        my_c |= t;
    }
    sy.sync();   // (all of them first: the rule reads T of the next op)
    if (multi) for (uint32_t i = c_s; i < c_e; i++) if (O2R_LV(i) & ~O2R_T(i) & on) { O2R_T(i) |= O2R_U(i); O2R_U(i) = 0u; }
    return sy.any(my_c != 0u);
}

// Accesses of the slots in `on` that are in register mode become register moves. True (in every chunk) when something changed.
template <class SY>
__device__ __noinline__ bool o2r_rename(SY& sy, IrOp* __restrict__ ops, uint32_t n, O2Pre* __restrict__ P, uint32_t* __restrict__ S,
                                        const uint32_t* __restrict__ W, uint32_t on, bool keep, uint32_t c_s, uint32_t c_e) {
    uint32_t my_chg = 0u;
    for (uint32_t i = c_s; i < c_e; i++) {
        const uint32_t kd = O2R_K(i), b = O2R_M(i) & on;
        if (b == 0u || kd < O2S_L64 || kd > O2S_S32) continue;
        const uint8_t r = (uint8_t)W[O2S_REG + O2R_LOW(b)];
        const IrOp o = ops[i];
        if (O2R_IS_LD(kd)) {
            if (O2R_T(i) & b) continue;
            if (o.op == IR_MOV_RM64) {
                if (o.r1 == r) ops[i].op = IR_NOP; else ops[i] = IrOp{IR_MOV_RR64, o.r1, r, o.flags, 0u, 0ull};
            } else {
                const uint8_t rop = (o.op == IR_MOVSXD_RM) ? IR_MOVSXD_RR : (o.op == IR_MOVZX_RM8) ? IR_MOVZX_RR8 :
                                    (o.op == IR_MOVSX_RM8) ? IR_MOVSX_RR8 : (o.op == IR_MOVZX_RM16) ? IR_MOVZX_RR16 :
                                    (o.op == IR_MOVSX_RM16) ? IR_MOVSX_RR16 : IR_MOV_RR32;
                ops[i] = IrOp{rop, o.r1, r, o.flags, 0u, 0ull};
            }
        } else {
            const uint32_t v = (i + 1u < n) ? O2R_LV(i + 1u) : 0u, t = (i + 1u < n) ? O2R_T(i + 1u) : 0u;
            if (v & t & b) continue;
            if (!(v & b)) ops[i].op = IR_NOP;   // nobody reads this value
            else if (o.r2 == r) ops[i].op = IR_NOP;
            else ops[i] = IrOp{(uint8_t)((o.op == IR_MOV_MR64) ? IR_MOV_RR64 : IR_MOV_RR32), r, o.r2, o.flags, 0u, 0ull};
        }
        if (!keep) { O2R_KW(i) &= ~0xFFu; O2R_M(i) = 0u; }   // the op is no access any more (o2s_moves wants to know where it was one)
        P[i] = o2_pre(ops[i], o2_du(ops[i]), n);
        my_chg = 1u;
    }
    return sy.any(my_chg != 0u);
}

// Debug aid (GPUCC_O2_CHECK=1), behind o2r_rename's choice and in front of its work: where a slot of `on` is in its
// register, that register got the slot's value on every way there. So for every edge into such a place: the op
// in front stores the slot, or starts its scope (then the value is undefined on this way: `int x; if (a) x = 1; if (a) f(x);`
// reads it only behind the store, which no stage here can see), or the slot is in its register there too and the op leaves the register alone; an edge
// that carries a move (kept: phase B) may also come from memory.
template <class SY>
__device__ __noinline__ void o2r_check(SY& sy, uint32_t n, const uint32_t* __restrict__ L, const O2Pre* __restrict__ P, const uint32_t* __restrict__ S,
                                       const uint32_t* __restrict__ W, uint32_t on, bool moves, IrFuncMeta* fm, uint32_t c_s, uint32_t c_e) {
    sy.sync();
    for (uint32_t i = c_s; i < c_e; i++) {
        const uint32_t sb = (O2R_IS_ST(O2R_K(i)) || O2R_K(i) == O2S_KILL) ? O2R_M(i) : 0u, here = O2R_LV(i) & ~O2R_T(i) & on;
        for (uint32_t k = 0; k < 2u; k++) {
            const uint32_t s = k ? O2R_S2(i) : O2R_S1(i);
            if (s == 0xFFFFFFFFu) continue;
            uint32_t in = O2R_LV(s) & ~O2R_T(s) & on & ~sb;
            if (moves && (O2R_KW(i) & (k ? 0x200u : 0x100u))) in &= ~(O2R_LV(i) & O2R_T(i));
            uint32_t bad = in & ~here;
            for (uint32_t q = in & here; q; q &= q - 1u) if ((P[i].def >> W[O2S_REG + O2R_LOW(q)]) & 1u) bad |= q & (0u - q);
            if (bad) o2_check_fail(fm, O2CHK_RANGE_EDGE, i, bad);
        }
        // and two slots never share a register, nor a slot one that is in use
        uint32_t u = 0u;
        for (uint32_t q = here; q; q &= q - 1u) { const uint32_t r = 1u << W[O2S_REG + O2R_LOW(q)]; if ((u | (moves ? 0u : L[i])) & r) o2_check_fail(fm, O2CHK_RANGE_TWICE, i, r); u |= r; }
    }
    sy.sync();
}
#define O2R_CHECK(on, moves) do { if (check && fm != nullptr) o2r_check(sy, n, L, P, S, W, on, moves, fm, c_s, c_e); } while (0)

// Bit 0: the function changed (L, P and the scratch still describe it); bit 1: moves were put between the ops (they do
// not: the caller starts a new round).
template <class SY>
__device__ __noinline__ uint32_t o2_range_stage(SY& sy, uint32_t lane, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ L, O2Pre* __restrict__ P,
                                                uint32_t* __restrict__ S, IrFuncMeta* fm, uint32_t c_s, uint32_t c_e, uint32_t* __restrict__ W,
                                                uint32_t* __restrict__ F, uint32_t batch, uint32_t whole, uint32_t part, bool check) {
    sy.sync();
    bool use_kill = false;
    o2r_freq(sy, lane, ops, n, P, S, F, W, c_s, c_e);
    if (!o2r_pick_slots(sy, lane, ops, n, S, W, batch, c_s, c_e, use_kill)) return 0u;
    uint32_t ns = 0u, act = 0u, res = 0u;
    if (!o2r_analyse(sy, ops, n, L, P, S, F, W, use_kill, c_s, c_e, ns, act)) return 0u;
    if (act == 0u) return 0u;
    uint32_t cand = O2_CALLER_SAVED;
    {
        static const uint8_t CSR[5] = {RBX, R12, R13, R14, R15};
        const uint32_t m = fm ? (uint32_t)fm->used_callee_mask : 0u;
        for (int r = 0; r < 5; r++) if ((m >> r) & 1u) cand |= O2_G(CSR[r]);
    }
    // how much of the time each register is taken, in 64ths
    if (lane == 0u) for (uint32_t r = 0; r < 17u; r++) W[O2R_BUSY + r] = 0u;
    sy.sync();
    for (uint32_t i = c_s; i < c_e; i++) {
        if (ops[i].op == IR_NOP) continue;
        const uint32_t w = (O2R_WT(O2R_FQ(i)) + 63u) >> 6;   // (sums of a whole function fit)
        uint32_t b = ((L[i] | P[i].def) & cand) | (1u << 16);
        while (b) { atomicAdd(&W[O2R_BUSY + O2R_LOW(b)], w); b &= b - 1u; }
    }
    sy.sync();
    if (lane == 0u) for (uint32_t j = 0; j < 32u; j++)
        W[O2R_TRIED + j] = (j < 16u) ? (uint32_t)((uint64_t)W[O2R_BUSY + j] * 64u / (W[O2R_BUSY + 16u] + 1u)) << 16 : 0u;
    sy.sync();

    // ---- A: whole live ranges ----
    for (uint32_t turn = 0u; turn < whole; turn++) {
        if (!o2r_offer(sy, lane, n, L, P, S, W, act, cand, turn, c_s, c_e)) break;
        const uint32_t on = W[O2R_ANY];
        for (uint32_t i = c_s; i < c_e; i++) { O2R_U(i) = 0u; O2R_T(i) = 0u; }
        sy.sync();
        for (uint32_t i = c_s; i < c_e; i++) O2R_T(i) = o2r_taken(i, n, L, P, S, W, on, 0u, cand);
        sy.sync();
        if (!o2r_spread(sy, n, P, S, 3u, on, false, c_s, c_e)) return res;
        if (o2r_settle(sy, n, S, W, on, c_s, c_e) && !o2r_spread(sy, n, P, S, 3u, on, false, c_s, c_e)) return res;
        O2R_CHECK(on, false);
        if (!o2r_rename(sy, ops, n, P, S, W, on, false, c_s, c_e)) continue;
        res |= 1u;
        // (for o2_check_live: registers that hold a slot's undefined value from the start of its scope on are written there)
        if (check) for (uint32_t i = c_s; i + 1u < n && i < c_e; i++) if (O2R_K(i) == O2S_KILL && ops[i].r1 == 0u)
            for (uint32_t m = O2R_M(i) & on & O2R_LV(i + 1u) & ~O2R_T(i + 1u); m; m &= m - 1u) ops[i].aux |= 1u << W[O2S_REG + O2R_LOW(m)];
        sy.sync();
        for (uint32_t i = c_s; i < c_e; i++) {
            const uint32_t g = O2R_LV(i) & ~O2R_T(i) & on;
            if (g == 0u) continue;
            uint32_t m = g, rs = 0u;
            while (m) { rs |= O2_G(W[O2S_REG + O2R_LOW(m)]); m &= m - 1u; }
            L[i] |= rs; O2R_LV(i) &= ~g;
        }
        sy.sync();
    }
#ifdef GPUCC_O2R_DIAG
    for (uint32_t i = c_s; i < c_e; i++) {   // why an access is still one, for the "4opt" dump (the code is not meant to run)
        const uint32_t b = O2R_M(i), kd = O2R_K(i);
        if (b && kd >= O2S_L64 && kd <= O2S_S32) ops[i].aux = 0x80000000u | (use_kill ? 1u << 30 : 0u) | ((ns & b) ? 1u << 29 : 0u) | ((O2R_SEED(i) & b) ? 1u << 28 : 0u) |
            (O2R_FQ(i) << 24) | (O2R_LOW(b) << 16) | (W[O2R_TRIED + O2R_LOW(b)] & 0xFFFFu);
    }
    sy.sync();
#endif
    act &= ~ns;
    if (part == 0u || act == 0u) return res;

    // ---- B: parts of live ranges ----
    for (uint32_t i = c_s; i < c_e; i++) {   // edges on which a slot may move: bit 8 to the next op, bit 9 the jump (see o2_slot_stage)
        uint32_t e = 0u;
        if (i >= 8u) {
            const bool tab = ops[i].op == IR_JTAB || (ops[i].op == IR_JCC && ops[i].r1 == IR_CC_JTAB);
            if (!tab && O2R_FALLS(i) && !(ops[i + 1u].op == IR_JCC && ops[i + 1u].r1 == IR_CC_JTAB) && O2R_FQ(i) != O2R_FQ(i + 1u)) e |= 0x100u;
            const uint32_t t = O2R_S2(i);
            if (ops[i].op == IR_JMP && (ops[i].flags & 0x30u) == 0u && t != 0xFFFFFFFFu && O2R_FQ(i) != O2R_FQ(t)) e |= 0x200u;
        }
        atomicOr(&O2R_KW(i), e);
        O2R_T(i) = 0u;
    }
    if (lane == 0u) for (uint32_t j = 0; j < 32u; j++) W[O2R_TRIED + j] &= 0xFFFF0000u;
    sy.sync();
    uint32_t done = 0u;   // slots with an accepted offer
    for (uint32_t turn = 0u; turn < part && (act & ~done); turn++) {
        if (!o2r_offer(sy, lane, n, L, P, S, W, act & ~done, cand, turn, c_s, c_e)) break;
        uint32_t on = W[O2R_ANY];
        for (uint32_t i = c_s; i < c_e; i++) { O2R_T(i) = (O2R_T(i) & done) | o2r_taken(i, n, L, P, S, W, on, done, cand); }
        sy.sync();
        if (!o2r_spread(sy, n, P, S, 3u, on, true, c_s, c_e)) return res;
        for (uint32_t pass = 0u; pass < 2u && on; pass++) {
            if (pass == 1u) {
                for (uint32_t i = c_s; i < c_e; i++) O2R_U(i) = 0u;
                sy.sync();
                if (!o2r_settle(sy, n, S, W, on, c_s, c_e)) break;
                if (!o2r_spread(sy, n, P, S, 3u, on, true, c_s, c_e)) return res;
            }
            // a part in a register that nobody accesses is one in memory
            for (uint32_t i = c_s; i < c_e; i++) {
                const uint32_t kd = O2R_K(i);
                uint32_t u = O2R_IS_LD(kd) ? O2R_M(i) : 0u;
                if (i > 0u && O2R_IS_ST(O2R_K(i - 1u))) u |= O2R_M(i - 1u) & O2R_LV(i);
                O2R_U(i) = u & ~O2R_T(i) & on;
            }
            sy.sync();
            if (!o2r_spread(sy, n, P, S, 4u, on, true, c_s, c_e)) return res;
            for (uint32_t i = c_s; i < c_e; i++) O2R_T(i) |= O2R_LV(i) & ~O2R_U(i) & on;
            if (lane == 0u) for (uint32_t j = 0; j < 32u; j++) W[O2S_BEN + j] = 0u;
            sy.sync();
            uint32_t seen = 0u;   // slots this straight run has accessed already: another load of one is mostly removed anyway (o2m_stage)
            for (uint32_t i = c_s; i < c_e; i++) {
                const uint32_t kd = O2R_K(i), fi = O2R_FQ(i);
                if ((ops[i].flags & 1u) || (P[i].def & O2_CALLER_SAVED) == O2_CALLER_SAVED) seen = 0u;
                uint32_t got = 0u;
                if (O2R_IS_LD(kd)) got = O2R_M(i) & ~O2R_T(i) & on;
                else if (O2R_IS_ST(kd) && i + 1u < n) got = O2R_M(i) & O2R_LV(i + 1u) & ~O2R_T(i + 1u) & on;
                if (got && !(O2R_IS_LD(kd) && (seen & got))) atomicAdd(&W[O2S_BEN + O2R_LOW(got)], O2R_WT(fi));
                if (kd >= O2S_L64 && kd <= O2S_S32) seen |= O2R_M(i);
                for (uint32_t k = 0; k < 2u; k++) {
                    const uint32_t s = k ? ((ops[i].op == IR_JMP) ? O2R_S2(i) : 0xFFFFFFFFu) : O2R_S1(i);
                    if (s == 0xFFFFFFFFu) continue;
                    uint32_t st = 0u, ld = 0u;
                    o2s_moves(S, i, s, ~on, st, ld);
                    uint32_t mv = st | ld;
                    const uint32_t fs = O2R_FQ(s), c = O2S_MVW * O2R_WT((fs < fi) ? fs : fi);
                    while (mv) { atomicAdd(&W[O2S_BEN + O2R_LOW(mv)], 0u - c); mv &= mv - 1u; }
                }
            }
            sy.sync();
            uint32_t good = 0u;
            for (uint32_t j = 0; j < 32u; j++) if (((on >> j) & 1u) && (int32_t)W[O2S_BEN + j] > 0) good |= 1u << j;
            sy.sync();
            for (uint32_t i = c_s; i < c_e; i++) O2R_T(i) |= on & ~good;
            sy.sync();
            on = good;
        }
        // what these slots hold is taken for the next offers
        if (on == 0u) continue;
        for (uint32_t i = c_s; i < c_e; i++) {
            uint32_t m = O2R_LV(i) & ~O2R_T(i) & on, rs = 0u;
            while (m) { rs |= O2_G(W[O2S_REG + O2R_LOW(m)]); m &= m - 1u; }
            if (rs) L[i] |= rs;
        }
        done |= on;
        sy.sync();
    }
    if (done == 0u) return res;
    for (uint32_t i = c_s; i < c_e; i++) { O2R_HI(i) = 0u; O2R_U(i) = 0u; }   // (o2s_lay_moves: one register per slot, no upper halves)
    sy.sync();
    // room for the moves (as in o2_slot_stage)
    uint32_t l_s = c_s, l_e = c_e;
    bool moves = false;
    uint32_t len = (((n + 31u) >> 5) < 192u) ? 192u : ((n + 31u) >> 5);
    for (;; len *= 4u) {
        const uint32_t nl = (n / len) ? (n / len) : 1u;
        l_s = (lane < nl) ? lane * len : n;
        l_e = (lane + 1u < nl) ? l_s + len : n;
        uint32_t my_mv = 0u, cnt = (l_e == n && l_s < n && ops[n - 1u].op == IR_NOP) ? 1u : 0u;
        for (uint32_t i = l_s; i < l_e; i++) {
            if (ops[i].op != IR_NOP) cnt++;
            uint32_t ms = 0u, ml = 0u;
            if (i > 0u && O2R_FALLS(i - 1u)) { o2s_moves(S, i - 1u, i, ~done, ms, ml); cnt += (uint32_t)(__popc(ms) + __popc(ml)); my_mv |= ms | ml; }
            const uint32_t t = O2R_S2(i);
            if (ops[i].op == IR_JMP && t != 0xFFFFFFFFu) { o2s_moves(S, i, t, ~done, ms, ml); cnt += (uint32_t)(__popc(ms) + __popc(ml)); my_mv |= ms | ml; }
        }
        const uint32_t mv = sy.or_all(my_mv);
        moves = mv != 0u;
        if (!moves || !sy.any(cnt > l_e - l_s)) break;
        if (nl > 1u) continue;
        done &= ~mv; moves = false;   // no room: the slots that need moves stay in the frame
        break;
    }
    O2R_CHECK(done, true);
    if (!o2r_rename(sy, ops, n, P, S, W, done, true, c_s, c_e) && !moves) return res;
    if (moves) o2s_lay_moves(sy, ops, n, L, P, S, F, W, l_s, l_e, ~done, W[O2S_W8], W[O2S_W2], W[O2S_W1]);
    return 3u;
}
