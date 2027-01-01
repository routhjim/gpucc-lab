#pragma once
// ============================================================
// Memory that a loop reads again and again, in a register (O2_TGT_LMEM; GPUCC_LOOPMEM=0 switches it off). docs/facts.md,
// "Loops". Included by gpu_ir_opt2.cuh in front of opt2_run, which calls o2p_stage once, behind loop inversion.
//
//     do { if (++s->pos <= lim) ...; } while (--s->left);
//
// reads s->pos and s->left from memory in every iteration, a few cycles after the iteration before stored them: each
// iteration waits for the store to be forwarded. This stage loads such a place into a free register H in front of the loop:
//   - a load of it in the loop becomes a copy of H;
//   - a store to it stays, and H takes the stored value as well.
// The stores are not moved to the exits. That would save an instruction each, and need a place on every exit and a proof that
// the store has happened on the way there (C11: another thread must never see a store the source does not make). By hand on
// zlib's deflate_slow the loads alone give 4.9% of the 6.0% cycles that moving both gives.
//
// Loops: innermost, entered at the top from above only, up to O2P_SPAN ops, no call, no assembly, no vector code. Places:
// [r + d] with r never written in the loop, every access with the same access class, struct member and width, no access that
// may be volatile (class 0), and no store in the loop that may overlap it: same base register by the byte ranges, else
// irf_may_alias() on the fact words; a store into the frame counts only in the part whose address is taken.
//
// The load in front of the loop must not fault where the loop would not have loaded. So there must be accesses that are
// certain to run once the loop is entered (from the top on until the first way out, and not skipped by a jump; or in front of
// the loop in the same straight line) and that cover the place or enclose it within a page, through the same register;
// or one of them is a later member of the same object (the object is there up to that member).
//
// Named objects: the loop makes the address of a global anew at every access (`lea r,[rip + sym]`), often in one register. o2p_syms puts the
// addresses of the objects that the loop stores into in front of the loop, each into a register of its own, and the accesses use that;
// then they are places like any other. Two objects with different names do not overlap (IR_SYM_SHARED excepted), and a load of
// one is safe in front of the loop.
//
// Scratch: S words 0 and 1 as in o2m_stage (lowest and highest jump to each op), word 2: a loop to work on starts here; the
// candidates are private.
// ============================================================
#define O2P_SPAN 400u   // longest loop, in IR ops
#define O2P_K    12u    // places looked at per loop
#define O2P_RUN  64u    // ops looked at in front of the loop
#define O2P_GO(i) S[O2S_W * (i) + 2u]

struct O2PCand { uint32_t key, fact, lop, nld, nst, wt; int32_t d; };   // key: base | width << 8 | xmm << 12; lop: first load's opcode
struct O2PCtx { uint32_t esc_lo, esc_hi; bool esc_all; uint32_t regs; bool syms; };
#define O2P_SYMS 6u     // named objects per loop

// The access part of the fact word of load / store o. 0 unless it fits the op: a pass that moved the op without its word shows here.
__device__ __forceinline__ uint32_t o2p_fact(const IrOp& o, uint32_t f) {
    const uint32_t c = irf_cls(f), w = o2m_width(o.op);
    const bool xmm = (o2m_kind(o.op) & 1u) == 0u;
    if (c == IRF_C_NONE || !(o.flags & IR_FL_PLAIN)) return 0u;
    const bool fits = (c == IRF_C_ANY) || (c == IRF_C_I16 && w == 2u) || (c == IRF_C_I32 && w == 4u && !xmm) || ((c == IRF_C_I64 || c == IRF_C_PTR) && w == 8u && !xmm) ||
                      (c == IRF_C_F32 && w == 4u && xmm) || (c == IRF_C_F64 && w == 8u && xmm);
    return fits ? (f & IRF_ACC_MASK) : 0u;
}
// The place a plain load / store names; false: none ([r + d] with a class, r a general register other than RSP / RBP)
__device__ __forceinline__ bool o2p_place(const IrOp& o, uint32_t f, uint32_t mk, uint32_t& key, int32_t& d) {
    if (mk == 0u || (o.flags & 0x30u) || ir_has_idx(o) || o2p_fact(o, f) == 0u) return false;
    const uint8_t b = (mk >= 3u) ? o.r1 : o.r2, v = (mk >= 3u) ? o.r2 : o.r1;
    const bool xmm = (mk & 1u) == 0u;
    if (b >= 16u || b == RSP || b == RBP || v >= (xmm ? 14u : 16u) || (!xmm && (v == RSP || v == RBP))) return false;
    key = (uint32_t)b | (o2m_width(o.op) << 8) | (xmm ? 0x1000u : 0u);
    d = (int32_t)(int64_t)o.imm;
    return true;
}
// Moves ops [a, b) by one place, up (to a + 1) or down (to a - 1) in the array. The marks belong to the places.
__device__ __forceinline__ void o2p_put(IrOp* ops, uint32_t* F, uint32_t to, uint32_t from) {
    IrOp q = ops[from];
    q.flags = (uint8_t)((q.flags & ~9u) | (ops[to].flags & 9u));
    ops[to] = q; F[to] = F[from];
}
__device__ __forceinline__ void o2p_set(IrOp* ops, uint32_t* F, uint32_t at, IrOp q, uint32_t f) {
    q.flags = (uint8_t)((q.flags & ~9u) | (ops[at].flags & 9u));
    ops[at] = q; F[at] = f;
}
// Jumps to the ops [lo, hi] now go one op further (dir = 1) or one less far (dir = -1). All of them are inside [t, e].
__device__ __noinline__ void o2p_labels(IrOp* ops, uint32_t* S, uint32_t t, uint32_t e, uint32_t lo, uint32_t hi, int dir) {
    for (uint32_t k = t; k <= e; k++)
        if ((ops[k].op == IR_JMP || ops[k].op == IR_JCC) && (uint32_t)ops[k].imm >= lo && (uint32_t)ops[k].imm <= hi) ops[k].imm = (uint64_t)((uint32_t)ops[k].imm + (uint32_t)dir);
    for (uint32_t c = 0; c <= hi - lo; c++) {
        const uint32_t p = (dir > 0) ? hi - c : lo + c, q = p + (uint32_t)dir;
        const uint32_t mn = O2M_JMIN(p), mx = O2M_JMAX(p);
        if (mn == 0xFFFFFFFFu) continue;
        if (O2M_JMIN(q) == 0xFFFFFFFFu || mn < O2M_JMIN(q)) O2M_JMIN(q) = mn;
        if (mx > O2M_JMAX(q)) O2M_JMAX(q) = mx;
        O2M_JMIN(p) = 0xFFFFFFFFu; O2M_JMAX(p) = 0u;
    }
}
// Makes op i + 1 free, inside the loop [t, e]: the ops up to the next dead one move down by one place, and their labels with them, so
// only what runs through op i runs the new op. i = t - 1: the new op is in front of the loop, whose top is then t + 1.
__device__ __noinline__ bool o2p_open(IrOp* ops, uint32_t* F, uint32_t* S, uint32_t t, uint32_t e, uint32_t i) {
    uint32_t x = i + 1u;
    while (x < e && ops[x].op != IR_NOP) x++;
    if (x >= e) return false;
    for (uint32_t k = x; k > i + 1u; k--) o2p_put(ops, F, k, k - 1u);
    ops[i + 1u].op = IR_NOP;
    o2p_labels(ops, S, (i + 1u < t) ? i + 1u : t, e, i + 1u, x, 1);
    return true;
}
// A free op next to store i: behind it (i + 1), or in front of it (i - 1: the ops back to the last dead one move up by one place, and
// what jumped to the store jumps to the new op). 0: there is no dead op in the loop.
__device__ __noinline__ uint32_t o2p_room(IrOp* ops, uint32_t* F, uint32_t* S, uint32_t t, uint32_t e, uint32_t i) {
    uint32_t x = i;
    while (x > t && ops[x - 1u].op != IR_NOP) x--;
    uint32_t y = i + 1u;
    while (y < e && ops[y].op != IR_NOP) y++;
    if (y < e && (x == t || y - i <= i - x)) return o2p_open(ops, F, S, t, e, i) ? i + 1u : 0u;
    if (x == t) return 0u;
    for (uint32_t k = x - 1u; k + 1u < i; k++) o2p_put(ops, F, k, k + 1u);
    ops[i - 1u].op = IR_NOP;
    o2p_labels(ops, S, t, e, x, i, -1);
    return i - 1u;
}
// A free op in front of the loop [t, e]: behind the ops that fall into it, or its own ops move and t with them.
__device__ __noinline__ uint32_t o2p_front(IrOp* ops, uint32_t* F, uint32_t* S, uint32_t& t, uint32_t e) {
    for (uint32_t x = t - 1u; x > 2u && x + O2P_RUN > t; x--) {
        const IrOp o = ops[x];
        if (o.op == IR_NOP) {
            for (uint32_t k = x; k + 1u < t; k++) o2p_put(ops, F, k, k + 1u);
            ops[t - 1u].op = IR_NOP;
            return t - 1u;
        }
        if (O2M_JMIN(x) != 0xFFFFFFFFu || (o2_du(o).prop & (O2P_BRANCH | O2P_STOP | O2P_CALL | O2P_BAIL)) || o.op == IR_PROLOGUE_SUB_RSP || o.op == IR_JTAB) break;
    }
    if (!o2p_open(ops, F, S, t, e, t - 1u)) return 0u;
    t++;
    return t - 1u;
}
// Is a load of candidate c certain not to fault in front of the loop? (see the head of this file)
__device__ __noinline__ bool o2p_safe(const IrOp* ops, const uint32_t* F, const uint32_t* S, uint32_t t, uint32_t e, const O2PCand& c) {
    const uint32_t base = c.key & 15u, w = (c.key >> 8) & 15u, fs = c.fact & (IRF_SID_MASK | IRF_SID_EXACT);
    int64_t lo = 0, hi = 0; bool any = false, bmoved = false;
    uint32_t skip = t, k = t;
    bool fwd = true;
    for (uint32_t steps = 0; steps < O2P_SPAN + O2P_RUN; steps++) {
        uint32_t i;
        if (fwd) { i = k++; if (i > e) { fwd = false; k = t; continue; } }
        else { if (k <= 2u || k + O2P_RUN <= t) break; i = --k; }
        const IrOp o = ops[i];
        if (o.op != IR_NOP) {
            const O2Du du = o2_du(o);
            if (!fwd) {
                if ((du.prop & (O2P_STOP | O2P_CALL | O2P_BAIL)) || o.op == IR_PROLOGUE_SUB_RSP || o.op == IR_JTAB) break;
                if (du.def & O2_G(base)) bmoved = true;     // (what stands in front of this op names another place)
            }
            if (o.op == IR_JMP || o.op == IR_JCC) {
                if (!fwd && (uint32_t)o.imm <= i) break;       // (the end of another loop, which may be changing)
                if (fwd) {
                    const uint32_t tg = (uint32_t)o.imm;
                    if (tg <= i || tg > e) { fwd = false; k = t; continue; }   // a way out, or round again: nothing behind it is certain
                    if (tg > skip) skip = tg;
                }
            } else if (fwd && (du.prop & O2P_STOP)) { fwd = false; k = t; continue; }
            else if ((!fwd || i >= skip) && !bmoved && ir_is_mem_op(o.op) && o.op != IR_LEA_IDX && !ir_has_idx(o) && !(o.flags & 0x30u)) {
                const uint32_t mk = o2m_kind(o.op);
                if (mk != 0u && ((mk >= 3u) ? o.r1 : o.r2) == base) {
                    const int64_t d = (int32_t)(int64_t)o.imm, x = d + o2m_width(o.op);
                    if (!any || d < lo) lo = d;
                    if (!any || x > hi) hi = x;
                    any = true;
                    if (irf_sid(fs) != 0u && ((F[i] ^ fs) & (IRF_SID_MASK | IRF_SID_EXACT)) == 0u && o2p_fact(o, F[i]) != 0u &&
                        irf_off(F[i]) > irf_off(c.fact) && d - (int64_t)irf_off(F[i]) == (int64_t)c.d - (int64_t)irf_off(c.fact)) return true;
                }
            }
        }
        if (!fwd && O2M_JMIN(i) != 0xFFFFFFFFu) break;
    }
    return any && lo <= c.d && (int64_t)c.d + w <= hi && hi - lo <= 4096;
}

// Is [t, e] a loop this stage looks at? (asked for all loops before the first one changes: the answers must not depend on timing)
__device__ __noinline__ bool o2p_ok(const IrOp* ops, const uint32_t* F, const uint32_t* S, uint32_t t, uint32_t e) {
    uint32_t nl = 0u;
    for (uint32_t i = t; i <= e; i++) {
        if (i > t && O2M_JMIN(i) != 0xFFFFFFFFu && (O2M_JMIN(i) < t || O2M_JMAX(i) > e || O2M_JMAX(i) >= i)) return false;   // entered here, or a loop inside
        const IrOp o = ops[i];
        if (o.op == IR_NOP || o.op == IR_FRAME_KILL) continue;
        const O2Du du = o2_du(o);
        const uint32_t mk = o2m_kind(o.op);
        if (o.op == IR_JMP || (o.op == IR_JCC && o.r1 <= 15u)) continue;
        if (o.flags & 0x30u) return false;
        if (mk != 0u) {
            // (an access of class 0 may be an atomic one: nothing is loaded earlier than it)
            const uint8_t b = (mk >= 3u) ? o.r1 : o.r2;
            if (b != RBP && b != RSP && o2p_fact(o, F[i]) == 0u) return false;
            if (mk <= 2u) nl++;
            continue;
        }
        if (o.op == IR_LEA_IDX) continue;
        if (ir_is_mem_op(o.op) || o.op == IR_VEX || (du.prop & (O2P_BAIL | O2P_CALL | O2P_BRANCH))) return false;
        if (o.op == IR_IDIV64 || o.op == IR_DIV64 || o.op == IR_IDIV32 || o.op == IR_DIV32 || o.op == IR_RET || o.op == IR_UD2) continue;
        if (!(du.prop & O2P_PURE)) return false;
    }
    if (nl == 0u) return false;
    // entered by falling in
    uint32_t p = t - 1u;
    while (p > 2u && ops[p].op == IR_NOP) p--;
    return !((o2_du(ops[p]).prop & O2P_STOP) || ops[p].op == IR_JTAB || (ops[p].op == IR_JCC && ops[p].r1 > 15u));
}

// See "Named objects" above. Returns the registers that now hold the address of an object in the whole loop, `apart`: those of them whose object no other
// symbol names. May move the loop's top, t. `avail`: registers that are free in the loop.
__device__ __noinline__ uint32_t o2p_syms(IrOp* __restrict__ ops, uint32_t* __restrict__ S, uint32_t* __restrict__ F, uint32_t& t, uint32_t e, uint32_t& avail, uint32_t& apart) {
    IrOp sy[O2P_SYMS]; uint32_t use[O2P_SYMS], ns = 0u, got = 0u; uint8_t reg[O2P_SYMS];
    apart = 0u;
    for (uint32_t step = 0; step < 2u; step++) {
        uint32_t known = 0u; uint8_t of[16];        // registers that hold the address of sy[of[r]]
        for (uint32_t i = t; i <= e; i++) {
            const IrOp o = ops[i];
            if (O2M_JMIN(i) != 0xFFFFFFFFu) known = 0u;
            if (o.op == IR_NOP || o.op == IR_FRAME_KILL) continue;
            const uint32_t mk = o2m_kind(o.op);
            if (mk != 0u && !(o.flags & 0x30u)) {
                const uint8_t b = (mk >= 3u) ? o.r1 : o.r2;
                if (b < 16u && ((known >> b) & 1u) && o2p_fact(o, F[i]) != 0u) {
                    const uint32_t k = of[b];
                    if (step == 0u) use[k] |= (mk >= 3u) ? (ir_has_idx(o) ? 4u : 2u) : ir_has_idx(o) ? 0u : 1u;
                    else if (reg[k] != 0xFFu) { if (mk >= 3u) ops[i].r1 = reg[k]; else ops[i].r2 = reg[k]; }
                }
            }
            known &= ~o2_du(o).def;
            if (o.r1 < 16u && !(o.flags & 0x30u) && ((o.op == IR_LEA_RIP_RELOC && o.r2 == REL_SYM) || (o.op == IR_MOV_RIP_GOT && o.r2 == 0u))) {
                uint32_t k = 0u;
                while (k < ns && !(sy[k].op == o.op && sy[k].imm == o.imm && sy[k].aux == o.aux)) k++;
                if (k == ns) { if (ns == O2P_SYMS) continue; sy[k] = o; use[k] = 0u; reg[k] = 0xFFu; ns++; }
                known |= 1u << o.r1; of[o.r1] = (uint8_t)k;
            }
        }
        if (step == 1u) break;
        bool any = false;
        for (uint32_t k = 0; k < ns; k++) any = any || (use[k] & 3u) == 3u;      // (a place loaded and stored)
        if (!any) return 0u;
        for (uint32_t w = 3u; w != 0u; w = (w == 3u) ? 4u : 0u)
            for (uint32_t k = 0; k < ns; k++) {
                const uint32_t m = avail & 0xFFFFu;
                if (reg[k] != 0xFFu || (use[k] & w) != w || (m & (m - 1u)) == 0u) continue;
                const uint32_t at = o2p_front(ops, F, S, t, e);
                if (at == 0u) continue;
                const uint32_t hb = m & (0u - m);
                IrOp q = sy[k]; q.flags = 0u; q.r1 = reg[k] = (uint8_t)__popc(hb - 1u);
                o2p_set(ops, F, at, q, F[t] & IRF_PLACE_MASK);
                avail &= ~hb; got |= hb;
                if (!(q.imm & IR_SYM_SHARED)) apart |= hb;
            }
        if (got == 0u) return 0u;
    }
    return got;
}

__device__ __noinline__ uint32_t o2p_loop(IrOp* __restrict__ ops, uint32_t* __restrict__ L, uint32_t* __restrict__ S, uint32_t* __restrict__ F,
                                          uint32_t t, uint32_t e, const O2PCtx& cx) {
    uint32_t named = 0u, def = 0u;
    for (uint32_t i = t; i <= e; i++) {
        if (ops[i].op == IR_NOP || ops[i].op == IR_FRAME_KILL) continue;
        const O2Du du = o2_du(ops[i]);
        named |= du.use | du.def; def |= du.def;
    }
    uint32_t avail = cx.regs & ~named & ~L[t], apart = 0u;
    uint32_t chg = (cx.syms && o2p_syms(ops, S, F, t, e, avail, apart) != 0u) ? 1u : 0u;
    // ---- the places ----
    O2PCand C[O2P_K]; uint32_t nc = 0u;
    for (uint32_t i = t, skip = t; i <= e; i++) {
        const IrOp o = ops[i];
        if (o.op == IR_JMP || o.op == IR_JCC) { const uint32_t tg = (uint32_t)o.imm; if (tg > i && tg <= e && tg > skip) skip = tg; continue; }
        const uint32_t mk = o2m_kind(o.op);
        uint32_t key; int32_t d;
        if (!o2p_place(o, F[i], mk, key, d) || (def & O2_G(key & 15u))) continue;
        uint32_t c = 0u;
        while (c < nc && (C[c].key != key || C[c].d != d)) c++;
        if (c == nc) {
            if (nc == O2P_K) continue;
            C[c].key = key; C[c].d = d; C[c].fact = F[i] & IRF_ACC_MASK; C[c].lop = 0u; C[c].nld = 0u; C[c].nst = 0u; C[c].wt = 0u;
            nc++;
        } else if (C[c].fact != (F[i] & IRF_ACC_MASK)) C[c].wt = 0x80000000u;   // (read as two types: leave it)
        if (mk <= 2u) { if (C[c].nld++ == 0u) C[c].lop = o.op; } else C[c].nst++;
        if (!(C[c].wt & 0x80000000u) && !(F[i] & IRF_COLD)) C[c].wt += (i >= skip) ? 4u : 1u;
    }
    if (nc == 0u) return chg;
    // ---- stores that may overlap them ----
    for (uint32_t i = t; i <= e; i++) {
        const IrOp o = ops[i];
        const uint32_t mk = o2m_kind(o.op);
        if (mk < 3u) continue;
        const int32_t d = (int32_t)(int64_t)o.imm; const int32_t w = (int32_t)o2m_width(o.op);
        const bool idx = ir_has_idx(o);
        if (o.r1 == RBP || o.r1 == RSP) {
            const uint32_t a = (uint32_t)d + 0x80000000u;
            if (o.r1 == RBP && !idx && !cx.esc_all && !(a < cx.esc_hi && cx.esc_lo < a + (uint32_t)w)) continue;
            return chg;
        }
        for (uint32_t c = 0; c < nc; c++) {
            if (!idx && o.r1 == (C[c].key & 15u)) {
                const int32_t cw = (int32_t)((C[c].key >> 8) & 15u);
                if (d >= C[c].d + cw || C[c].d >= d + w) continue;
                if (d == C[c].d && w == cw && ((mk == 4u) == ((C[c].key & 0x1000u) != 0u)) && o2p_fact(o, F[i]) != 0u) continue;   // its own
            } else if (((apart >> o.r1) & 1u) && ((apart >> (C[c].key & 15u)) & 1u) && o.r1 != (C[c].key & 15u) && o2p_fact(o, F[i]) != 0u) continue;    // (two objects)
            else if (!irf_may_alias(C[c].fact, F[i] & IRF_ACC_MASK, false)) continue;
            C[c].wt = 0x80000000u;
        }
    }
    // ---- registers, best place first ----
    for (uint32_t pass = 0; pass < 2u; pass++) {
        // (first what the loop stores as well: there a load waits for the store of the iteration before)
        for (;;) {
            uint32_t best = O2P_K, bw = 0u;
            for (uint32_t c = 0; c < nc; c++) {
                if ((C[c].wt & 0x80000000u) || C[c].nld == 0u || (C[c].nst != 0u) != (pass == 0u)) continue;
                if (pass == 1u && C[c].wt < 4u) continue;
                if (C[c].wt > bw) { bw = C[c].wt; best = c; }
            }
            if (best == O2P_K) break;
            const O2PCand c = C[best];
            C[best].wt = 0x80000000u;
            const bool xmm = (c.key & 0x1000u) != 0u;
            uint32_t m = avail & (xmm ? 0x7FFE0000u : 0xFFFFu);
            // (registers are left for the loop stage behind this one: addresses of tables, constants)
            if (m == 0u || (pass == 1u && (m & (m - 1u)) == 0u)) continue;
            if (!(((apart >> (c.key & 15u)) & 1u) && c.d >= 0 && c.d < 64) && !o2p_safe(ops, F, S, t, e, c)) continue;
            const uint32_t hb = m & (0u - m);
            const uint8_t H = (uint8_t)((uint32_t)__popc(hb - 1u) - (xmm ? 17u : 0u));
            // Room for a copy at every store. Each copy is put in place at once: H is free, so until the loads
            // change, which they do once all the room is there, the copies mean nothing.
            const uint8_t cp = xmm ? (uint8_t)IR_MOVAPS_XX : o2m_rr((uint8_t)c.lop);
            uint32_t left = c.nst; bool ok = true;
            for (uint32_t i = t; i <= e && left != 0u && ok; i++) {
                const IrOp o = ops[i];
                uint32_t key; int32_t d;
                if (o2m_kind(o.op) < 3u || !o2p_place(o, F[i], o2m_kind(o.op), key, d) || key != c.key || d != c.d) continue;
                left--;
                const uint32_t at = o2p_room(ops, F, S, t, e, i);
                if (at == 0u) { ok = false; break; }
                o2p_set(ops, F, at, IrOp{cp, H, o.r2, 0, 0u, 0ull}, F[i] & IRF_PLACE_MASK);
                chg = 1u;
                if (at > i) i = at;    // (behind it; in front of it the store stays at i)
            }
            avail &= ~hb;
            if (!ok) continue;
            const uint32_t at = o2p_front(ops, F, S, t, e);
            if (at == 0u) continue;
            o2p_set(ops, F, at, IrOp{(uint8_t)c.lop, H, (uint8_t)(c.key & 15u), IR_FL_PLAIN, 0u, (uint64_t)(int64_t)c.d},
                    c.fact | (F[t] & IRF_PLACE_MASK));
            for (uint32_t i = t; i <= e; i++) {
                const IrOp o = ops[i];
                const uint32_t mk = o2m_kind(o.op);
                uint32_t key; int32_t d;
                if (mk == 0u || mk > 2u || !o2p_place(o, F[i], mk, key, d) || key != c.key || d != c.d) continue;
                const uint8_t op = xmm ? (uint8_t)IR_MOVAPS_XX : (o.op == c.lop) ? (uint8_t)IR_MOV_RR64 : o2m_rr(o.op);
                o2p_set(ops, F, i, IrOp{op, o.r1, H, 0, 0u, 0ull}, F[i] & IRF_PLACE_MASK);
            }
            chg = 1u;
        }
    }
    return chg;
}

// Returns true (in every chunk alike) when it changed the function; L and P are stale then, the marks are right.
template <class SY>
__device__ __noinline__ bool o2p_stage(SY& sy, uint32_t lane, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ L,
                                       O2Pre* __restrict__ P, uint32_t* __restrict__ S, uint32_t* __restrict__ F, const IrFuncMeta* fm,
                                       uint32_t c_s, uint32_t c_e, bool syms) {
    uint32_t my_any = 0u;
    for (uint32_t i = c_s; i < c_e; i++) {
        O2M_JMIN(i) = 0xFFFFFFFFu; O2M_JMAX(i) = 0u;
        if ((ops[i].op == IR_JCC || ops[i].op == IR_JMP) && (uint32_t)ops[i].imm <= i && i - (uint32_t)ops[i].imm <= O2P_SPAN && !(F[i] & IRF_COLD)) my_any = 1u;
    }
    if (!sy.any(my_any != 0u)) return false;
    O2MCtx mx;
    o2m_escapes(sy, ops, n, S, c_s, c_e, mx, fm);
    if (!o2l_liveness(sy, ops, n, L, P, c_s, c_e)) return false;
    sy.sync();
    O2PCtx cx{mx.esc_lo, mx.esc_hi, mx.esc_all, (mx.park_g & ~(O2_G(RSP) | O2_G(RBP))) | 0x7FFE0000u, syms};
    uint32_t my_chg = 0u;
    for (uint32_t i = c_s; i < c_e; i++) {
        O2P_GO(i) = 0u;
        if (O2M_JMIN(i) == 0xFFFFFFFFu || i < 4u) continue;
        const uint32_t e = O2M_JMAX(i);
        if (O2M_JMIN(i) < i || e <= i + 1u || e - i > O2P_SPAN || (F[i] & IRF_COLD)) continue;
        if (o2p_ok(ops, F, S, i, e)) { O2P_GO(i) = e; my_chg = 1u; }
    }
    if (!sy.any(my_chg != 0u)) return false;
    // (the loops are disjoint, and so are they and the code in front of them that changes, up to the last jump or label)
    my_chg = 0u;
    for (uint32_t i = c_s; i < c_e; i++) if (O2P_GO(i) != 0u) my_chg |= o2p_loop(ops, L, S, F, i, O2P_GO(i), cx);
    if (!sy.any(my_chg != 0u)) return false;
    o2l_marks(sy, ops, n, c_s, c_e);
    return true;
}
