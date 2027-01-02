#pragma once
// ============================================================
// Loops that look for the first element with some property, 32 bytes at a time (O2_SW_SEARCH; GPUCC_SEARCH=0 switches it off). docs/gaps.md.
// Included by gpu_ir_opt2.cuh; opt2_tail calls o2v_stage first, when every value has its register.
//
//     for (i = a; i < n; i++) if (v[i] >= x) break;        while (i < n && key > k[i]) i++;        while (p != e && *p != c) p++;
//
// In front of such a loop goes code that runs ahead: while the next 32 bytes hold no element that would end the loop, the counter
// moves on by a whole vector. Then the loop itself starts where that stopped, at the same counter value it would have reached by itself. It finds
// the element, does whatever it does with it, and need not be understood: nothing but the counter carries from one iteration to the next.
//
//        fewer than a vector and one element left ?  -> loop
//        the aligned 32 bytes that v[i] lies in, without what lies in front of it: an element that would end the loop ?  -> H ;  i goes on to the next 32 bytes
//     V: fewer left ?  -> loop ;  any of the vector at v[i] ?  -> H ;  i += a vector ;  -> V
//        (from a multiple of 256 bytes on, four vectors to a branch: 1.5 times as fast from some 300 doubles on. A hit goes back to V.)
//     H: i += its place in the vector (the lowest bit)
//     loop:
//
// Reading ahead. The source may stop at an element behind which there is no memory, whatever n says. An aligned vector lies inside one page, and one of its
// elements is one the loop does read, so it cannot fault. An aligned block of four starts with such an element and lies inside one page as well.
//
// The loop: entered from above only; one way out, by a compare of one loaded element (an ordinary access: not volatile) with a value that
// does not change, and the test of the counter; no store, no call. Compares: double and float all orders, int and long signed or for equality, bytes and shorts for
// equality. NaNs compare as in the source.
// ============================================================
#define O2V_SPAN 96u    // longest loop, in IR ops
#define O2V_NEW  96u    // most ops put in front
#define O2V_PER  4u     // loops per chunk
#define O2V_LOOP 0xFFFFFFF0ull   // a jump of the new code to the loop, until its place is known
struct O2VPlan { uint32_t t, k; IrOp nw[O2V_NEW]; };
#define O2V_T(i) S[O2S_W * (i) + 2u]   // new index of op i

__device__ __forceinline__ bool o2v_dead(const IrOp& o) { return o.op == IR_NOP || o.op == IR_FRAME_KILL; }
// The value register r holds in the loop, when an op of ph[0 .. np) copies it there: the register the copy came from.
__device__ __noinline__ uint8_t o2v_from(const IrOp* ph, uint32_t np, uint8_t r, bool xmm) {
    for (uint32_t k = np; k-- > 0u;) {
        const O2Du du = o2_du(ph[k]);
        if (!(du.def & (xmm ? o2_x(r) : O2_G(r)))) continue;
        if (ph[k].op != (xmm ? IR_MOVAPS_XX : IR_MOV_RR64)) return 0xFFu;
        r = ph[k].r2;                                        // (no recursion: a kernel with that gets its stack by the worst case)
    }
    return r;
}
// Code that starts at op i, inside [t, e], leaves the loop for good: in a straight run up to a jump out of it, or a return.
__device__ __noinline__ bool o2v_out(const IrOp* ops, uint32_t t, uint32_t e, uint32_t i) {
    for (uint32_t k = 0u; k < 2u * O2V_SPAN; k++) {
        if (i < t || i > e) return true;
        if (i == t) return false;
        const IrOp o = ops[i];
        if (o.op == IR_JMP) { i = (uint32_t)o.imm; continue; }
        if (o.op == IR_RET) return true;
        if (o.op == IR_JTAB || (o.op == IR_JCC && (uint32_t)o.imm >= t && (uint32_t)o.imm <= e)) return false;
        if (o2_du(o).prop & O2P_STOP) return false;
        i++;
    }
    return false;
}
__device__ __noinline__ bool o2v_match(const IrOp* ops, const uint32_t* L, const uint32_t* S, uint32_t n, uint32_t t, uint32_t e, O2VPlan& pl) {
    // ---- the way round: ph[0 .. n1) up to the way out at the element, ph[nb - 1] the test of the counter: behind it when the loop ends with that test
    //      (`for`, `do`), in front of it when the loop ends with a jump to its top (`while`) ----
    // Followed the way it runs. What is not on it is an arm that leaves (o2v_out) or cannot be reached: nothing outside jumps in (the caller looked).
    IrOp ph[16]; uint32_t np = 0u, n1 = 0u, nb = 0u, stop = 99u, defs = 0u, ecc = 99u, i = t;
    bool top = false, first = true;
    for (uint32_t steps = 0u; ; steps++) {
        if (steps > O2V_SPAN || i < t || i > e) return false;
        if (i == t && !first) { top = true; break; }
        first = false;
        const IrOp o = ops[i];
        if (o2v_dead(o)) { i++; continue; }
        if (o.flags & 0x30u) return false;
        if (o.op == IR_JMP) { i = (uint32_t)o.imm; if (i == t) { top = true; break; } continue; }
        if (o.op == IR_JCC) {
            if (o.r1 > 15u || np == 0u) return false;
            const uint32_t g = (uint32_t)o.imm;
            uint32_t g2 = g;                                 // (past jumps to jumps)
            for (uint32_t k = 0u; k < 4u && g2 > t && g2 <= e; k++) { while (g2 < e && o2v_dead(ops[g2])) g2++; if (ops[g2].op != IR_JMP) break; g2 = (uint32_t)ops[g2].imm; }
            if (g2 == t) { if (!o2v_out(ops, t, e, i + 1u) || stop == 99u || nb != 0u) return false; nb = np; ecc = o.r1; break; }   // the test at the end
            uint32_t cc;                                     // when it leaves
            if (o2v_out(ops, t, e, g)) { cc = o.r1; i++; } else if (o2v_out(ops, t, e, i + 1u)) { cc = o.r1 ^ 1u; i = g; } else return false;
            if (n1 == 0u && nb == 0u) { n1 = np; stop = cc; }
            else if (nb == 0u) { nb = n1; ecc = stop ^ 1u; n1 = np; stop = cc; }   // two ways out: the first was the counter's
            else return false;
            continue;
        }
        const O2Du du = o2_du(o);
        const uint32_t mk = o2m_kind(o.op);
        if (np == 16u || (du.prop & (O2P_BAIL | O2P_STOP | O2P_BRANCH | O2P_CALL | O2P_STACK)) || mk >= 3u || !((du.prop & O2P_PURE) || mk != 0u)) return false;
        if (ir_is_mem_op(o.op) && o.op != IR_LEA_IDX && mk == 0u) return false;
        defs |= du.def; ph[np++] = o; i++;
    }
    if (top ? nb == 0u : (nb == 0u || n1 == nb)) return false;
    if (stop == 99u || n1 > 10u || np <= n1 || n1 <= (top ? nb : 0u)) return false;
    const uint32_t lt = L[t];
    if (lt & O2_FLAGS) return false;
    // ---- the counter: the only thing that carries over, but for values that are the same every time (below) ----
    uint32_t carry = defs & lt & ~O2_FLAGS, step = 0u; bool w64 = false;
    uint8_t C = 0xFFu;
    for (uint32_t k = 0u; k < np; k++) if ((ph[k].op == IR_ADD_RI64 || ph[k].op == IR_ADD_RI32 || (ph[k].op == IR_LEA && ph[k].r1 == ph[k].r2)) && (carry & O2_G(ph[k].r1))) { if (C != 0xFFu) return false; C = ph[k].r1; }
    if (C == 0xFFu) return false;
    carry &= ~O2_G(C);
    if (top) {                                               // which of the two ways out is the counter's?
        const IrOp a = ph[nb - 1u];
        if (!((a.op == IR_CMP_RR32 || a.op == IR_CMP_RR64) && (a.r1 == C || a.r2 == C)) && !((a.op == IR_CMP_RI32 || a.op == IR_CMP_RI64) && a.r1 == C)) {
            const uint32_t x = nb, y = ecc; nb = n1; n1 = x; ecc = stop ^ 1u; stop = y ^ 1u;
        }
    }
    for (uint32_t k = 0u; k < np; k++) {
        if (!(o2_du(ph[k]).def & O2_G(C))) continue;
        if (step != 0u || k < n1 || (top && k < nb) || (ph[k].op != IR_ADD_RI64 && ph[k].op != IR_ADD_RI32 && !(ph[k].op == IR_LEA && ph[k].r2 == C && ph[k].aux == 0u)) || ph[k].imm == 0ull || ph[k].imm > 8ull) return false;
        step = (uint32_t)ph[k].imm; w64 = ph[k].op != IR_ADD_RI32;
    }
    // ---- its test ----
    const IrOp ct = ph[nb - 1u];
    uint32_t kb = 99u;                                       // the op that reads it from memory
    IrOp bound{};                                            // puts the bound into r1
    bool c64;
    if (ct.op == IR_CMP_RI32 || ct.op == IR_CMP_RI64) {
        if (ct.r1 != C) return false;
        c64 = ct.op == IR_CMP_RI64; bound = IrOp{IR_MOV_RI64, 0, 0, 0, 0u, c64 ? (uint64_t)(int64_t)(int32_t)(int64_t)ct.imm : (uint64_t)(uint32_t)ct.imm};
    } else if (ct.op == IR_CMP_RR32 || ct.op == IR_CMP_RR64) {
        c64 = ct.op == IR_CMP_RR64;
        uint8_t N = ct.r2;
        if (ct.r2 == C) { N = ct.r1; ecc = ecc == 0xFu ? 0xCu : ecc == 7u ? 2u : ecc == 5u ? 5u : 99u; }
        else if (ct.r1 != C) return false;
        for (uint32_t k = nb - 1u; k-- > 0u && kb == 99u;) {  // where it comes from: copies, a load
            if (!(o2_du(ph[k]).def & O2_G(N))) continue;
            if (ph[k].op == IR_MOV_RR64) N = ph[k].r2; else kb = k;
        }
        if (N == C || N > 15u) return false;
        if (kb == 99u) { if (defs & O2_G(N)) return false; bound = IrOp{IR_MOV_RR64, 0, N, 0, 0u, 0ull}; }
        else {
            bound = ph[kb];
            if ((bound.op != IR_MOV_RM64 && bound.op != IR_MOV_RM32 && bound.op != IR_MOVSXD_RM) || ir_has_idx(bound) || bound.r2 == RSP) return false;
            if (bound.r2 != RBP && (!(bound.flags & IR_FL_PLAIN) || (defs & O2_G(bound.r2)))) return false;   // (nothing in the loop writes to memory)
        }
    } else return false;
    // ---- what else is live around the loop: values made anew every time that are always the same (the bound, read from memory and used behind the loop).
    //      The new code makes them too, once it has moved the counter. ----
    uint32_t inv = 0u, made = 0u;
    if (carry != 0u) {
        uint32_t same = 0u;                                  // registers that hold such a value at this point of the round
        for (uint32_t k = 0u; k < np; k++) {
            const O2Du du = o2_du(ph[k]);
            if ((du.def & O2_FLAGS) || (du.use & (O2_FLAGS | (defs & ~same))) || (o2m_kind(ph[k].op) != 0u && !(ph[k].flags & IR_FL_PLAIN) && ph[k].r2 != RBP)) { same &= ~du.def; continue; }
            inv |= 1u << k; same |= du.def; made |= du.def;
        }
        if ((carry & ~same) || __popc(inv) > 4) return false;
    }
    if (ecc != 0xCu && ecc != 2u && ecc != 5u) return false;  // i < n signed, unsigned; p != e
    if (c64 && !w64) return false;
    // ---- the element ----
    const IrOp cmp = ph[n1 - 1u];
    uint32_t ld = 99u;
    for (uint32_t k = 0u; k < n1; k++) if (k != kb && o2m_kind(ph[k].op) != 0u && !(ph[k].r2 == RBP && !ir_has_idx(ph[k]))) { if (ld != 99u) return false; ld = k; }
    if (ld == 99u) return false;
    const IrOp el = ph[ld];
    if (!(el.flags & IR_FL_PLAIN) || el.r2 == RBP || el.r2 == RSP) return false;
    const uint32_t w = (uint32_t)o2m_width(el.op);
    IrOp jm{}; uint8_t ix = 0xFFu; uint32_t sc = 0u;         // jm: the copy of the counter that is the index
    if (ir_has_idx(el)) {
        ix = ir_idx_reg(el); sc = ir_idx_scale(el);
        if (ix != C) {
            uint32_t k = ld;
            while (k > 0u && !(o2_du(ph[k - 1u]).def & O2_G(ix))) k--;
            if (k == 0u) return false;
            jm = ph[k - 1u];
            if ((jm.op != IR_MOVSXD_RR && jm.op != IR_MOV_RR64 && jm.op != IR_MOV_RR32) || jm.r2 != C || ix == RSP || ix == RBP) return false;
        }
        if ((defs & O2_G(el.r2)) || (step << sc) != w) return false;
    } else if (el.r2 != C || step != w || !w64) return false;
    // ---- the compare: element ? key, for ending the loop ----
    bool fp = false, neg = false; uint32_t vop = 0u, pred = 0u; uint8_t key = 0xFFu; uint64_t kimm = 0ull; bool gx = false;   // gx: element > key, else key > element
    if (cmp.op == IR_UCOMISD || cmp.op == IR_UCOMISS) {
        if ((cmp.op == IR_UCOMISD) != (w == 8u) || (el.op != IR_MOVSD_XM && el.op != IR_MOVSS_XM)) return false;
        const uint8_t a = o2v_from(ph + ld + 1u, n1 - ld - 2u, cmp.r1, true), b = o2v_from(ph + ld + 1u, n1 - ld - 2u, cmp.r2, true);
        bool first;
        if (a == el.r1) { first = true; key = o2v_from(ph, n1 - 1u, cmp.r2, true); } else if (b == el.r1) { first = false; key = o2v_from(ph, n1 - 1u, cmp.r1, true); } else return false;
        if (key > 13u || (defs & o2_x(key))) return false;
        fp = true; vop = w == 8u ? VI_VCMPPD : VI_VCMPPS;
        // predicates of `element OP key`, quiet; unordered ends the loop exactly for B and BE
        if (stop == 7u) pred = first ? 0x1Eu : 0x11u; else if (stop == 3u) pred = first ? 0x1Du : 0x12u;
        else if (stop == 2u) pred = first ? 0x19u : 0x16u; else if (stop == 6u) pred = first ? 0x1Au : 0x15u; else return false;
    } else {
        uint32_t cc = stop;
        bool imm = false, t0 = false, kx = false; uint8_t x = cmp.r1, k = cmp.r2; bool q64;
        switch (cmp.op) {
            case IR_CMP_RR32: q64 = false; break; case IR_CMP_RR64: q64 = true; break;
            case IR_CMP_RI32: q64 = false; imm = true; break; case IR_CMP_RI64: q64 = true; imm = true; break;
            case IR_TEST_RR32: q64 = false; t0 = true; break; case IR_TEST_RR64: q64 = true; t0 = true; break;
            default: return false;
        }
        if (t0 && x != k) return false;
        if (t0) { imm = true; kimm = 0ull; } else if (imm) kimm = (uint64_t)(int64_t)(int32_t)(int64_t)cmp.imm;
        if (el.op == IR_MOVSD_XM || el.op == IR_MOVSS_XM) return false;
        if (!imm) {
            if (k == el.r1) { const uint8_t h = x; x = k; k = h; cc = cc == 0xCu ? 0xFu : cc == 0xFu ? 0xCu : cc == 0xDu ? 0xEu : cc == 0xEu ? 0xDu : cc; }
            key = o2v_from(ph, n1 - 1u, k, false);
            if (key == 0xFFu && w <= 2u) {                   // a byte or short, extended as the element is
                uint32_t j = n1 - 1u;
                while (j > 0u && !(o2_du(ph[j - 1u]).def & O2_G(k))) j--;
                const bool sx = el.op == IR_MOVSX_RM8 || el.op == IR_MOVSX_RM16;
                if (j > 0u && ph[j - 1u].op == (w == 2u ? (sx ? IR_MOVSX_RR16 : IR_MOVZX_RR16) : (sx ? IR_MOVSX_RR8 : IR_MOVZX_RR8))) { key = ph[j - 1u].r2; kx = true; }
            }
            if (key > 15u || (defs & O2_G(key)) || key == RSP || key == RBP) return false;
        }
        if (x != el.r1) return false;
        for (uint32_t j = ld + 1u; j + 1u < n1; j++) if (o2_du(ph[j]).def & O2_G(x)) return false;
        const bool eq = cc == 4u || cc == 5u;
        if (w == 8u) { if (!q64) return false; }
        else if (w == 4u) {
            // (a 64-bit compare of an extended element: only with a constant it can equal)
            if (q64 && !(imm && ((el.op == IR_MOVSXD_RM && (int64_t)kimm == (int64_t)(int32_t)kimm) || (el.op == IR_MOV_RM32 && eq && kimm <= 0x7FFFFFFFull)))) return false;
        } else {
            if (!eq) return false;
            const bool sx = el.op == IR_MOVSX_RM8 || el.op == IR_MOVSX_RM16;
            const int64_t top = w == 1u ? 256 : 65536, v = (int64_t)kimm;
            // (a key that no element can equal: stopping too often is harmless, running on is not)
            if (imm ? (sx ? (v < -top / 2 || v >= top / 2) : (v < 0 || v >= top)) : (cc != 4u && !kx)) return false;
        }
        neg = cc == 5u || cc == 0xDu || cc == 0xEu;          // the opposite is tested: a vector without an end is all ones
        if (eq) vop = w == 8u ? VI_VPCMPEQQ : w == 4u ? VI_VPCMPEQD : w == 2u ? VI_VPCMPEQW : VI_VPCMPEQB;
        else if (cc == 0xFu || cc == 0xEu) { vop = w == 8u ? VI_VPCMPGTQ : VI_VPCMPGTD; gx = true; }
        else if (cc == 0xCu || cc == 0xDu) vop = w == 8u ? VI_VPCMPGTQ : VI_VPCMPGTD;
        else return false;
    }
    // ---- registers ----
    uint8_t R1 = 0xFFu, R2 = 0xFFu, X1 = 0xFFu, X2 = 0xFFu;
    static const uint8_t cand[9] = {RAX, RCX, RDX, RSI, RDI, R8, R9, R10, R11};
    for (uint32_t k = 0u; k < 9u; k++) {
        if ((lt | made | O2_G(ix)) & O2_G(cand[k])) continue;
        if (R1 == 0xFFu) R1 = cand[k]; else { R2 = cand[k]; break; }
    }
    uint8_t x3[3] = {0xFFu, 0xFFu, 0xFFu}; uint32_t n3 = 0u; // (for four vectors at a time)
    for (uint8_t r = 0u; r < 14u; r++) { if (lt & o2_x(r)) continue; if (X1 == 0xFFu) X1 = r; else if (X2 == 0xFFu) X2 = r; else { x3[n3++] = r; if (n3 == 3u) break; } }
    if (R2 == 0xFFu || X2 == 0xFFu) return false;
    // ---- the new code; jump targets: 1000 + place in it, 999: the loop ----
    const uint32_t vl = 32u / w, far = (vl + 1u) * step;     // (one more than a vector: the loop, entered behind its test, must still have an element)
    if (bound.op == IR_MOV_RI64 && bound.imm < far) return false;
    uint32_t m = 0u;
    auto put = [&](uint8_t op, uint8_t r1, uint8_t r2, uint64_t imm, uint32_t aux = 0u) { if (m < O2V_NEW) pl.nw[m] = IrOp{op, r1, r2, 0, aux, imm}; m++; };
    auto lim = [&](uint8_t r) { IrOp b = bound; b.r1 = r; b.flags &= (uint8_t)IR_FL_PLAIN; if (m < O2V_NEW) pl.nw[m] = b; m++; };
    auto again = [&]() { for (uint32_t k = 0u; k < np; k++) if ((inv >> k) & 1u) { if (m < O2V_NEW) { pl.nw[m] = ph[k]; pl.nw[m].flags &= (uint8_t)IR_FL_PLAIN; } m++; } };
    auto idx = [&]() { if (jm.op != IR_NOP) { if (m < O2V_NEW) { pl.nw[m] = jm; pl.nw[m].flags = 0; } m++; } };
    auto addr = [&](uint8_t r) { idx(); if (ix != 0xFFu) put(IR_LEA_IDX, r, el.r2, el.imm, el.aux); else put(IR_LEA, r, el.r2, el.imm); };
    auto vex = [&](uint32_t in, uint32_t l, uint8_t d, uint8_t s1, uint8_t s2, uint32_t i8 = 0u) { put(IR_VEX, d, 0, 0ull, vec_mk_aux(in, l, s1, s2, i8, false)); };
    auto cmpv = [&](uint8_t x) { if (fp) vex(vop, 1u, x, x, X1, pred); else vex(vop, 1u, x, gx ? x : X1, gx ? X1 : x); };   // x = the elements of x that end the loop (neg: that do not)
    auto look = [&](uint8_t x, uint32_t q) {                 // ... of vector q from the counter on
        put(IR_VEX, x, el.r2, el.imm + 32ull * q, vec_mk_aux(VI_VMOVDQU_LD, 1u, 0u, ix != 0xFFu ? ix : 0u, 0u, true) | (ix != 0xFFu ? VX_IDX | (sc << 29) : 0u));
        cmpv(x);
    };
    auto bits = [&]() { vex(VI_VPMOVMSKB, 1u, R1, 0u, X2); if (neg) put(IR_NOT32, R1, 0, 0ull); };   // R1 = a bit for every byte of those that end it
    const uint8_t add = (uint8_t)(w64 ? IR_ADD_RI64 : IR_ADD_RI32), adr = (uint8_t)(w64 ? IR_ADD_RR64 : IR_ADD_RR32), over = ecc == 0xCu ? 0xFu : 7u;
    const uint8_t cmpc = (uint8_t)(c64 ? IR_CMP_RR64 : IR_CMP_RR32), sbi = (uint8_t)(c64 ? IR_SUB_RI64 : IR_SUB_RI32);
    // (the loop may have been entered without the test, as a do-while is)
    lim(R1); put(cmpc, C, R1, 0ull); put(IR_JCC, ecc == 0xCu ? 0xDu : 3u, 0, 999ull);
    put((uint8_t)(c64 ? IR_SUB_RR64 : IR_SUB_RR32), R1, C, 0ull); put(c64 ? IR_CMP_RI64 : IR_CMP_RI32, R1, 0, far); put(IR_JCC, 2u /* B */, 0, 999ull);
    addr(R2);
    if (w > 1u) { put(IR_MOV_RR64, R1, R2, 0ull); put(IR_AND_RI64, R1, 0, w - 1u); put(IR_JCC, 5u, 0, 999ull); }
    if (fp) vex(w == 8u ? VI_VBROADCASTSD : VI_VBROADCASTSS, 1u, X1, 0u, key);
    else {
        if (key == 0xFFu) put(IR_MOV_RI64, R1, 0, kimm);
        vex(w == 8u ? VI_VMOVQ_GX : VI_VMOVD_GX, 0u, X1, 0u, key == 0xFFu ? R1 : key);
        vex(w == 8u ? VI_VPBROADCASTQ : w == 4u ? VI_VPBROADCASTD : w == 2u ? VI_VPBROADCASTW : VI_VPBROADCASTB, 1u, X1, 0u, X1);
    }
    // the aligned vector v[i] lies in, without what lies in front of it
    put(IR_MOV_RR64, R1, R2, 0ull); put(IR_AND_RI64, R1, 0, ~31ull);
    put(IR_VEX, X2, R1, 0ull, vec_mk_aux(VI_VMOVDQU_LD, 1u, 0u, 0u, 0u, true)); cmpv(X2);
    bits(); put(IR_SHRX32, R1, R2, 0ull); put(IR_TEST_RR32, R1, R1, 0ull);
    const uint32_t j0 = m; put(IR_JCC, 5u, 0, 0ull);
    put(IR_OR_RI64, R2, 0, ~31ull); put(IR_NEG64, R2, 0, 0ull); if (sc) put(IR_SHR_I64, R2, (uint8_t)sc, 0ull);   // on to the next one
    again(); put(adr, C, R2, 0ull);
    lim(R2); put(sbi, R2, 0, far);
    const uint32_t V = m;
    put(cmpc, C, R2, 0ull);
    const uint32_t j1 = m; put(IR_JCC, over, 0, 0ull);
    idx(); look(X2, 0u); bits(); put(IR_TEST_RR32, R1, R1, 0ull);
    const uint32_t j2 = m; put(IR_JCC, 5u, 0, 0ull);
    again(); put(add, C, 0, vl * step);
    if (x3[2] == 0xFFu) put(IR_JMP, 0, 0, 1000ull + V);
    else {
        addr(R1); put(IR_AND_RI64, R1, 0, 255ull); put(IR_JCC, 5u, 0, 1000ull + V);
        const uint32_t Q = m;
        put(IR_LEA, R1, C, 3ull * vl * step); put(cmpc, R1, R2, 0ull); put(IR_JCC, over, 0, 1000ull + V);
        idx(); look(X2, 0u); for (uint32_t q = 0u; q < 3u; q++) look(x3[q], q + 1u);
        const uint32_t cm = neg ? VI_VPAND : VI_VPOR;
        vex(cm, 1u, X2, X2, x3[0]); vex(cm, 1u, x3[1], x3[1], x3[2]); vex(cm, 1u, X2, X2, x3[1]);
        bits(); put(IR_TEST_RR32, R1, R1, 0ull); put(IR_JCC, 5u, 0, 1000ull + V);
        again(); put(add, C, 0, 4ull * vl * step); put(IR_JMP, 0, 0, 1000ull + Q);
    }
    const uint32_t H = m;                                    // a hit: straight to it
    put(IR_TZCNT32, R1, R1, 0ull); if (sc) put(IR_SHR_I64, R1, (uint8_t)sc, 0ull);
    uint32_t j3 = 0u;
    if (inv) { put(IR_TEST_RR32, R1, R1, 0ull); j3 = m; put(IR_JCC, 4u, 0, 0ull); again(); }
    put(adr, C, R1, 0ull);
    if (m < O2V_NEW) { pl.nw[j0].imm = pl.nw[j2].imm = 1000ull + H; pl.nw[j1].imm = 1000ull + m; if (j3) pl.nw[j3].imm = 1000ull + m; }
    put(IR_VEX, 0, 0, 0ull, vec_mk_aux(VI_VZEROUPPER, 0u, 0u, 0u, 0u, false));
    if (m > O2V_NEW) return false;
    pl.t = t; pl.k = m;
    return true;
}
// A function that has a short loop, or may be given its frame later (shr: gpu_ir_shrink.cuh), gets dead ops behind its end: places for the new code. Returns its new length.
template <class SY>
__device__ __noinline__ uint32_t o2v_pad(SY& sy, uint32_t lane, IrOp* __restrict__ ops, uint32_t n, uint32_t room, IrFuncMeta* fm, bool shr) {
    if (room == 0u || n == 0u) return n;
    const uint32_t chunk = (n + 31u) >> 5, c_s = lane * chunk < n ? lane * chunk : n, c_e = c_s + chunk < n ? c_s + chunk : n;
    uint32_t my_any = 0u;
    for (uint32_t i = c_s; i < c_e; i++) if ((ops[i].op == IR_JMP || (ops[i].op == IR_JCC && ops[i].r1 <= 15u)) && (uint32_t)ops[i].imm < i && i - (uint32_t)ops[i].imm <= O2V_SPAN) my_any = 1u;
    if (shr && n <= 6000u) for (uint32_t i = c_s; i < c_e && i < 64u; i++) if (ops[i].op == IR_JCC) my_any = 1u;
    if (!sy.any(my_any != 0u)) return n;
    if (lane == 0u) { for (uint32_t i = 0u; i < room; i++) ops[n + i] = IrOp{IR_NOP, 0, 0, 0, 0u, 0ull}; fm->ir_len = n + room; }
    sy.sync();
    return n + room;
}
template <class SY>
__device__ __noinline__ void o2v_stage(SY& sy, uint32_t lane, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ L, O2Pre* __restrict__ P, uint32_t* __restrict__ S,
                                       uint32_t c_s, uint32_t c_e) {
    uint32_t my_any = 0u, my_ymm = 0u;      // (ymm: the vzeroupper behind such a loop would end values that are kept in YMM registers)
    for (uint32_t i = c_s; i < c_e; i++) {
        if (ops[i].op == IR_VEX && VX_AUX_L(ops[i].aux) && (ops[i].aux & VX_YMM)) my_ymm = 1u;
        O2M_JMIN(i) = 0xFFFFFFFFu; O2M_JMAX(i) = 0u;
        if ((ops[i].op == IR_JMP || (ops[i].op == IR_JCC && ops[i].r1 <= 15u)) && (uint32_t)ops[i].imm < i && i - (uint32_t)ops[i].imm <= O2V_SPAN) my_any = 1u;
    }
    if (!sy.any(my_any != 0u) || sy.any(my_ymm != 0u)) return;
    for (uint32_t i = c_s; i < c_e; i++)
        if ((ops[i].op == IR_JMP || ops[i].op == IR_JCC) && (uint32_t)ops[i].imm < n) { atomicMin(&O2M_JMIN((uint32_t)ops[i].imm), i); atomicMax(&O2M_JMAX((uint32_t)ops[i].imm), i); }
    if (!o2l_liveness(sy, ops, n, L, P, c_s, c_e)) return;
    sy.sync();
    O2VPlan pl; uint32_t at[O2V_PER], np = 0u;               // (one plan: a lane's own memory is dear, so it is made again when its turn comes)
    for (uint32_t t = c_s; t < c_e && np < O2V_PER; t++) {
        const uint32_t e = O2M_JMAX(t);
        if (t < 4u || O2M_JMIN(t) == 0xFFFFFFFFu || O2M_JMIN(t) <= t || e - t > O2V_SPAN) continue;   // (jumps to its top come from below)
        bool in = false;
        for (uint32_t i = t + 1u; i <= e && !in; i++) in = O2M_JMIN(i) != 0xFFFFFFFFu && (O2M_JMIN(i) < t || O2M_JMAX(i) > e);
        if (in) continue;
        uint32_t p = t - 1u;
        while (p > 2u && o2v_dead(ops[p])) p--;
        if ((o2_du(ops[p]).prop & O2P_STOP) || ops[p].op == IR_JTAB || (ops[p].op == IR_JCC && ops[p].r1 > 15u)) continue;
        if (o2v_match(ops, L, S, n, t, e, pl)) at[np++] = t;
    }
    sy.sync();
    // ---- the code goes in, the last loop first, so that the places of the others stay ----
    uint32_t done = 0u;
    while (true) {
        const uint32_t t = sy.max_all(np ? at[np - 1u] : 0u);
        if (t == 0u) break;
        const bool turn = np != 0u && at[np - 1u] == t;
        if (turn) np--;
        const bool mine = turn && o2v_match(ops, L, S, n, t, O2M_JMAX(t), pl);   // (what went in lies behind this loop)
        // dead ops from t on give their places
        uint32_t my_q = 0u;
        if (mine) {
            uint32_t k = pl.k, q = t;
            while (q < n && k != 0u) { if (ops[q].op == IR_NOP) k--; q++; }
            if (k == 0u) {
                my_q = q;
                uint32_t to = q;
                for (uint32_t i = q; i-- > t;) { if (ops[i].op != IR_NOP) ops[--to] = ops[i]; O2V_T(i) = to; }   // (a jump to a dead op goes on to the next live one)
                for (uint32_t i = 0u; i < pl.k; i++) {
                    IrOp o = pl.nw[i];
                    if (o.op == IR_JMP || o.op == IR_JCC) o.imm = o.imm == 999ull ? O2V_LOOP : (uint64_t)t + (o.imm - 1000ull);
                    ops[t + i] = o;
                }
            }
        }
        const uint32_t q = sy.max_all(my_q);
        if (q == 0u) continue;
        done = 1u;
        const uint32_t top = sy.max_all(mine ? O2V_T(t) : 0u), kk = top;   // the loop's first op now
        for (uint32_t i = c_s; i < c_e; i++) {
            if (ops[i].op != IR_JMP && ops[i].op != IR_JCC) continue;
            const uint32_t g = (uint32_t)ops[i].imm;
            if (g == (uint32_t)O2V_LOOP) { ops[i].imm = top; continue; }
            if (i >= t && i < kk) continue;                 // (the new code names its own places already)
            if (g >= t && g < q) ops[i].imm = O2V_T(g);
        }
        sy.sync();
    }
    if (!done) return;
    o2l_marks(sy, ops, n, c_s, c_e);
    o2l_liveness(sy, ops, n, L, P, c_s, c_e);
    sy.sync();
}
