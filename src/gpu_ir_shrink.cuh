#pragma once
// ============================================================
// The frame is made where it is needed. Included by gpu_ir_opt2.cuh; opt2_tail calls shr_stage and shr_exits behind the frame stage
// (hosted code only; GPUCC_SHRINK=0 switches them off). docs/gaps.md.
//
// Many functions have a short way through that calls nothing and keeps everything in registers the caller gave away, and long ways
// that need a frame and saved registers: an allocator that finds a free block, a growing array with room left. The
// prologue and the epilogue are most of what the short way executes. shr_stage walks the code from the entry and stops at every op
// that needs the frame: these ops are the cuts. What it has seen is the short part; it must contain a return. Everything that can be reached from
// a cut is the long part. Ops in both (a shared exit, mostly) are written twice, without and with the frame. New order:
//     short part, in the old order; in the place of the first cut that is reached by falling into it:
//         P C          the prologue, the parameters into their saved registers and slots
//         long part, in the old order
//     P C jmp          for every other cut
// So nothing ever goes back from the long part to the short one, and each op knows whether there is a frame.
//
// What leads nowhere but to a cut is no short way: a first walk finds the ops of the short part from which no return can be reached without a cut, and the cut goes
// in front of them. (Otherwise `if (big) return slow(..)` has as many cuts as `slow`, taken in, has places that need the frame.)
//
// The short part often reads a parameter in the saved register it has moved to. There it gets r10, r11 (no parameter comes in
// these) or one that the long part never reads, and the prologue's place moves it on.
//
// Conditions: EFLAGS dead at a cut (the prologue subtracts); no op of the short part writes a register that C reads (or C's target gets a register as above); C is plain: register moves
// and stores of registers to the frame; the result fits in the slots of the function (dead ops leave plenty).
//
// shr_exits: a jump to `ret`, or to `leave; ret` with at most one register to restore, becomes that.
// ============================================================

#define SHR_MAX_N   6000u     // longer functions stay as they are: one lane does the work
#define SHR_HOT     320u      // ops in the short part
#define SHR_TWICE   16u       // ops in both parts
#define SHR_CUTS    6u
#define SHR_C       10u       // ops in C
// L[i]
#define SHR_F_HOT   1u
#define SHR_F_COLD  2u
#define SHR_F_FALL  4u        // a cut, reached by falling into it
#define SHR_F_JUMP  8u        // a cut, reached by a jump
#define SHR_F_CUT   12u
#define SHR_F_C     16u
#define SHR_F_NOWAY 128u      // leads to a cut only
#define SHR_F_RET   64u       // a register stored to the frame in front of the exit that loads it again: only the `ret` is left
#define SHR_CJ      0x100000000ull   // in `imm` of a new jump: it stands in the long part

#define SHR_FRAME (O2_G(RSP) | O2_G(RBP) | O2_CALLEE_SAVED)

__device__ __forceinline__ uint32_t shr_skip(const IrOp* __restrict__ ops, uint32_t n, uint32_t i) { while (i < n && o2e_nop(ops[i])) i++; return i; }
__device__ __forceinline__ bool shr_jtab(const IrOp& o) { return o.op == IR_JCC && o.r1 == IR_CC_JTAB; }

// Needs the frame, or a register the function has to save first.
__device__ __forceinline__ bool shr_need(const IrOp& o, const O2Du& du) {
    if (o.op == IR_RET || o.op == IR_LEAVE) return false;
    return ((du.use | du.def) & SHR_FRAME) != 0u || (du.prop & (O2P_CALL | O2P_BAIL)) != 0u || o.op == IR_P32_ENC;
}
// May wait until the frame is made.
__device__ __forceinline__ bool shr_later(const IrOp& o, const O2Du& du) {
    switch (o.op) {
        case IR_MOV_RI64: if (o.imm == 0ull) return false; break;
        case IR_MOV_RI32: if ((uint32_t)o.imm == 0u) return false; break;
        case IR_MOV_RR64: case IR_MOV_RR32: case IR_MOVSX_RR8: case IR_MOVZX_RR8: case IR_MOVSX_RR16: case IR_MOVZX_RR16: case IR_MOVSXD_RR: break;
        case IR_MOV_MR64: case IR_MOV_MR32: case IR_MOV_MR16: case IR_MOV_MR8: case IR_MOVSD_MX: case IR_MOVSS_MX:
            return o.r1 == RBP && !ir_has_idx(o) && (o.flags & 0x30u) == 0u && !(o.op != IR_MOVSD_MX && o.op != IR_MOVSS_MX && (O2_G(o.r2) & (O2_G(RSP) | O2_G(RBP))));
        default: return false;
    }
    return !(du.use & (O2_G(RSP) | O2_G(RBP))) && !(du.def & ~O2_CALLEE_SAVED);
}
__device__ __forceinline__ bool shr_flags_dead(const IrOp* __restrict__ ops, uint32_t n, uint32_t i) {
    for (uint32_t c = 0u; i < n && c < 200u; i++, c++) {
        if (o2e_nop(ops[i])) continue;
        const O2Du du = o2_du(ops[i]);
        if (du.use & O2_FLAGS) return false;
        if (du.prop & (O2P_CALL | O2P_STOP)) return ops[i].op != IR_JMP;
        if ((o2_wr(du) & O2_FLAGS) && !(du.prop & O2P_MAYFLAGS)) return true;
        if (du.prop & (O2P_BRANCH | O2P_BAIL)) return false;
    }
    return false;
}
// 1: `ret` is all there is at op t, 2: `leave; ret`, 0: something else
__device__ __forceinline__ uint32_t shr_exit(const IrOp* __restrict__ ops, uint32_t n, uint32_t t, uint32_t& lv, uint32_t& rt) {
    t = shr_skip(ops, n, t); uint32_t k = 1u;
    if (t < n && ops[t].op == IR_LEAVE) { lv = t; k = 2u; t = shr_skip(ops, n, t + 1u); }
    if (t >= n || ops[t].op != IR_RET) return 0u;
    rt = t; return k;
}

// A callee-saved register stored to the frame at op i for nothing: from here the code runs straight into the restores and the return. Gives the `ret`, or 0.
__device__ __forceinline__ uint32_t shr_undone(const IrOp* __restrict__ ops, uint32_t n, uint32_t i) {
    uint32_t reg = 0u; int32_t at[16]; bool left = false;
    for (uint32_t c = 0u; c < 24u; c++) {
        i = shr_skip(ops, n, i);
        if (i >= n) return 0u;
        const IrOp o = ops[i];
        if (o.op == IR_JMP && !(o.flags & 0x30u) && (uint32_t)o.imm < n) { i = (uint32_t)o.imm; continue; }
        if (o.op == IR_RET) return left ? i : 0u;
        if (o.op == IR_LEAVE) left = true;
        else if (left) return 0u;
        else if (o.op == IR_MOV_MR64 && o.r1 == RBP && o.r2 < 16u && (O2_G(o.r2) & O2_CALLEE_SAVED) && !ir_has_idx(o) && !(o.flags & 0x30u) && !(reg & O2_G(o.r2))) { reg |= O2_G(o.r2); at[o.r2] = (int32_t)(int64_t)o.imm; }
        else if (!(o.op == IR_RESTORE64 && o.r2 == RBP && o.r1 < 16u && (reg & O2_G(o.r1)) && at[o.r1] == (int32_t)(int64_t)o.imm)) return 0u;
        i++;
    }
    return 0u;
}
// The op reading register r in the place of D, for every D of the list; false if that cannot be written.
struct ShrRen { uint8_t d[4], r[4]; uint32_t n; };
__device__ __forceinline__ bool shr_renamed(IrOp& o, const ShrRen& z) {
    if (o.op == IR_RET || o.op == IR_LEAVE) return true;
    for (uint32_t k = 0u; k < z.n; k++) {
        const O2Du du = o2_du(o);
        if (!(du.use & O2_G(z.d[k]))) continue;
        IrOp t;
        if (!o2t_rename_use(o, du, z.d[k], z.r[k], t)) return false;
        o = t;
    }
    return true;
}

// One lane. Returns the new length, 0: the function stays as it is. The new code is in B, with final targets.
#ifdef SHR_DIAG
#define SHR_NO return 0x80000000u | __LINE__
#else
#define SHR_NO return 0u
#endif
__device__ __noinline__ uint32_t shr_plan(const IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ L, uint32_t* __restrict__ HM, uint32_t* __restrict__ KM, IrOp* __restrict__ B, bool one_restore, bool look) {      // look: only find SHR_F_NOWAY; 0: there is none
    IrOp pc[3u + SHR_C]; uint32_t np = 0u;
    uint32_t i = 0u; bool flags_kept = false;
    for (;; i++) {
        i = shr_skip(ops, n, i);
        if (i >= n || i > 16u || (i != 0u && (ops[i].flags & 1u))) SHR_NO;
        const IrOp o = ops[i];
        if (!((o.op == IR_PUSH && o.r1 == RBP && np == 0u) || (o.op == IR_MOV_RR64 && o.r1 == RBP && o.r2 == RSP && np == 1u) || (o.op == IR_PROLOGUE_SUB_RSP && (np == 2u || (np == 0u && o.r2 != 0u))))) SHR_NO;
        pc[np] = o; pc[np].flags = 0u; np++;
        if (o.op == IR_PROLOGUE_SUB_RSP) { flags_kept = o.r2 != 0u; i++; break; }
    }
    const uint32_t p_end = np;
    uint32_t csrc[3u + SHR_C], later = 0u, seen = 0u, hot = 0u;      // later: registers C writes; seen: registers the short part names
    ShrRen z{{0u, 0u, 0u, 0u}, {R10, R11, R9, R8}, 0u};
    // D gets a register of its own in the short part, one that no parameter comes in and nothing there uses
    auto own = [&](uint32_t d) -> bool {
        for (uint32_t k = 0u; k < z.n; k++) if (z.d[k] == d) return true;
        if (z.n >= 4u) return false;
        for (uint32_t k = p_end; k < np; k++) if (!(pc[k].r1 == RBP) && pc[k].r1 == d && (o2_du(pc[k]).def & O2_G(d)) && (o2_du(pc[k]).use & SHR_FRAME)) return false;
        z.d[z.n++] = (uint8_t)d; return true;
    };
    uint32_t steps = 0u, nc = 0u, cut[SHR_CUTS], site[SHR_CUTS], st[80], ns = 0u;
    bool first = true, ret = false, fall = true;
    while (true) {
        i = shr_skip(ops, n, i);
        if (i >= n || ++steps > 1600u) SHR_NO;
        bool stop = false;
        const IrOp o = ops[i]; const uint32_t f = L[i];
        if (first && !fall) SHR_NO;
        if (first && (o.flags & 1u)) first = false;
        if (f & SHR_F_HOT) stop = true;
        else if (f & SHR_F_CUT) { L[i] = f | (fall ? SHR_F_FALL : SHR_F_JUMP); stop = true; }
        else {
            const O2Du du = o2_du(o);
            if (o.op == IR_CLABEL || o.op == IR_PROLOGUE_SUB_RSP) SHR_NO;
            bool need = shr_need(o, du); const bool noway = (f & SHR_F_NOWAY) != 0u;
            if (need && !noway && first && np < 3u + SHR_C && shr_later(o, du) && !(du.def & later)) {
                pc[np] = o; pc[np].flags &= (uint8_t)~9u; csrc[np] = du.use & ~SHR_FRAME; np++; later |= du.def; L[i] = SHR_F_C; i++; continue;
            }
            // reads what C would have written by now, and that is all
            const uint32_t dd = du.use & SHR_FRAME;
            if (need && !noway && dd && !(dd & ~later) && !(du.def & SHR_FRAME) && !(du.prop & (O2P_CALL | O2P_BAIL)) && o.op != IR_P32_ENC) {
                bool ok = true;
                for (uint32_t d = 0u; d < 16u; d++) if ((dd & O2_G(d)) && !own(d)) ok = false;
                IrOp t = o;
                if (ok && shr_renamed(t, z)) need = false;
            }
            need |= noway;
            if (need && !noway && shr_undone(ops, n, i)) { if (++hot > SHR_HOT) SHR_NO; L[i] = SHR_F_HOT | SHR_F_RET; ret = stop = true; }
            else if (need) {
                if (first || (!look && (nc >= SHR_CUTS || (!flags_kept && !shr_flags_dead(ops, n, i))))) SHR_NO;
                L[i] = fall ? SHR_F_FALL : SHR_F_JUMP; if (!look) cut[nc] = i; nc++; stop = true;
            } else {
                seen |= du.use | du.def;
                for (uint32_t k = p_end; k < np; k++) if (du.def & csrc[k]) {     // the source is gone by the time C runs
                    if (pc[k].r1 == RBP || !own(pc[k].r1)) SHR_NO;
                }
                if (++hot > SHR_HOT) SHR_NO;
                L[i] = SHR_F_HOT;
                if (o.op == IR_JMP || o.op == IR_JCC) {
                    if ((o.flags & 0x30u) || (uint32_t)o.imm >= n || ns >= 80u) SHR_NO;
                    st[ns++] = (uint32_t)o.imm; first = false;
                }
                if (o.op == IR_RET) ret = true;
                if (du.prop & O2P_STOP) stop = true;
            }
        }
        if (!stop) { i++; fall = true; continue; }
        if (ns == 0u) break;
        i = st[--ns]; fall = false; first = false;
    }
    if (!ret || nc == 0u) SHR_NO;
    if (look) {                // HM: a return can be reached from here
        uint32_t a = n, e = 0u, no = 0u;
        for (uint32_t k = 0u; k < n; k++) { HM[k] = 0u; if (L[k] & (SHR_F_HOT | SHR_F_C)) { if (k < a) a = k; e = k + 1u; } }
        bool again = true;
        for (uint32_t c = 0u; again && c < 12u; c++) {
            again = false;
            for (uint32_t k = e; k-- > a;) {
                if (HM[k] || !(L[k] & (SHR_F_HOT | SHR_F_C))) continue;
                const IrOp o = ops[k]; const uint32_t prop = o2_du(o).prop; uint32_t x = 0u;
                if (o.op == IR_RET || (L[k] & SHR_F_RET)) x = 1u;
                if (o.op == IR_JMP || o.op == IR_JCC) { const uint32_t t = shr_skip(ops, n, (uint32_t)o.imm); if (t < n) x |= HM[t]; }
                if (!(prop & O2P_STOP)) { const uint32_t t = shr_skip(ops, n, k + 1u); if (t < n) x |= HM[t]; }
                if (x) { HM[k] = 1u; again = true; }
            }
        }
        for (uint32_t k = 0u; k < n; k++) { const bool x = !again && (L[k] & SHR_F_HOT) && !HM[k]; L[k] = x ? SHR_F_NOWAY : 0u; no += x ? 1u : 0u; }
        return no;
    }
    // the long part
    uint32_t lo = n, hi = 0u, reads = 0u;
    for (uint32_t k = 0u; k < nc; k++) { L[cut[k]] |= SHR_F_COLD; if (cut[k] < lo) lo = cut[k]; }
    for (bool again = true; again;) {
        again = false;
        for (uint32_t k = lo; k < n; k++) {
            if (!(L[k] & SHR_F_COLD) || (L[k] & 32u)) continue;
            L[k] |= 32u; if (k > hi) hi = k;
            const IrOp o = ops[k];
            if (o.op == IR_CLABEL || o.op == IR_PROLOGUE_SUB_RSP || (L[k] & SHR_F_C)) SHR_NO;
            const O2Du du = o2_du(o); const uint32_t prop = du.prop;
            reads |= du.use;
            if (prop & O2P_BAIL) SHR_NO;
            if (o.op == IR_JMP || o.op == IR_JCC) {
                const uint32_t t = shr_skip(ops, n, (uint32_t)o.imm);
                if ((o.flags & 0x30u) || t >= n) SHR_NO;
                if (!(L[t] & SHR_F_COLD)) { L[t] |= SHR_F_COLD; if (t < lo) lo = t; if (t <= k) again = true; }
            }
            if (!(prop & O2P_STOP)) { const uint32_t t = shr_skip(ops, n, k + 1u); if (t >= n) SHR_NO; L[t] |= SHR_F_COLD; }
        }
    }
    if (z.n) {       // r10, r11, or what the long part never reads: nothing it expects from the caller or from the short part
        static const uint8_t CAND[9] = {R10, R11, R9, R8, RCX, RSI, RDI, RDX, RAX};
        for (uint32_t k = p_end; k < np; k++) { seen |= csrc[k]; reads |= o2_du(pc[k]).use; }
        uint32_t k = 0u;
        for (uint32_t c = 0u; c < 9u && k < z.n; c++) if (!((seen | (c < 2u ? 0u : reads)) & O2_G(CAND[c]))) z.r[k++] = CAND[c];
        if (k < z.n) SHR_NO;
    }
    uint32_t twice = 0u;
    for (uint32_t k = lo; k <= hi; k++) if ((L[k] & 3u) == 3u && ops[k].op != IR_LEAVE && ops[k].op != IR_RET) twice++;
    if (twice > SHR_TWICE) SHR_NO;
    for (uint32_t k = 0u; k < nc; k++) site[k] = ~0u;
    // the new order
    uint32_t m = 0u, ownat[4] = {~0u, ~0u, ~0u, ~0u}; bool full = false, placed = false;
    IrOp ownc[4];
    auto put = [&](const IrOp& o) { if (m < n) { B[m] = o; B[m].flags &= (uint8_t)~9u; m++; } else full = true; };
    auto jump = [&](uint32_t t, uint64_t side) { put(IrOp{IR_JMP, 0, 0, 0, 0u, (uint64_t)t | side}); };
    auto emit = [&](uint32_t k, bool cold) {
        IrOp o = ops[k];
        if (o.op == IR_LEAVE && !cold) { HM[k] = m; return; }
        (cold ? KM : HM)[k] = m;
        if (!cold && (L[k] & SHR_F_RET)) { put(ops[shr_undone(ops, n, k)]); return; }
        if (!cold && z.n && !shr_renamed(o, z)) full = true;
        if (o.op == IR_JMP) {
            uint32_t lv = 0u, rt = 0u; const uint32_t x = shr_exit(ops, n, (uint32_t)o.imm, lv, rt);
            if (x == 1u || (x == 2u && (!cold || one_restore))) { if (x == 2u && cold) put(ops[lv]); put(ops[rt]); return; }
        }
        if (o.op == IR_JMP || o.op == IR_JCC) o.imm = (uint64_t)shr_skip(ops, n, (uint32_t)o.imm) | (cold ? SHR_CJ : 0ull);
        put(o);
    };
    auto enter = [&](uint32_t c, bool body) {
        for (uint32_t k = 0u; k < nc; k++) if (cut[k] == c) site[k] = m;
        for (uint32_t k = 0u; k < np; k++) put(pc[k]);
        if (!body || lo != c) jump(c, SHR_CJ);
        if (body) { for (uint32_t k = lo; k <= hi; k++) if (L[k] & SHR_F_COLD) emit(k, true); placed = true; }
    };
    for (uint32_t k = p_end, q = 0u; k < np; k++) {          // C in the short part: into the register of its own; behind the prologue from there
        while (q < n && !(L[q] & SHR_F_C)) q++;
        for (uint32_t x = 0u; x < z.n; x++) if (pc[k].r1 == z.d[x] && !(pc[k].r1 == RBP)) { ownat[x] = q; ownc[x] = pc[k]; ownc[x].r1 = z.r[x]; pc[k] = IrOp{IR_MOV_RR64, z.d[x], z.r[x], 0, 0u, 0ull}; }
        q++;
    }
    uint32_t cold_to = 0u;         // in front of here: code that a jump marked as seldom reached
    for (uint32_t k = 0u; k < n && hot != 0u; k++) {
        const uint32_t f = L[k];
        if (f & SHR_F_C) { for (uint32_t x = 0u; x < z.n; x++) if (ownat[x] == k) put(ownc[x]); continue; }
        if (f & SHR_F_HOT) {
            emit(k, false); hot--;
            if ((ops[k].op == IR_JMP || ops[k].op == IR_JCC) && !shr_jtab(ops[k]) && ops[k].aux == (IR_COLD_MAGIC | (uint32_t)ops[k].imm) && (uint32_t)ops[k].imm > cold_to) cold_to = (uint32_t)ops[k].imm;
            if (hot == 0u) { const uint32_t c = shr_skip(ops, n, k + 1u); if (c < n && (L[c] & SHR_F_FALL) && !(o2_du(ops[k]).prop & O2P_STOP)) { if (placed) enter(c, false); else enter(c, true); } }
        } else if (f & SHR_F_FALL) {
            if (k < cold_to) jump(k, 0ull);
            else enter(k, !placed);
        }
    }
    if (!placed) {
        uint32_t c = ~0u;
        for (uint32_t k = 0u; k < nc; k++) if (site[k] == ~0u && (c == ~0u || cut[k] == lo)) c = cut[k];
        if (c == ~0u) SHR_NO;
        enter(c, true);
    }
    for (uint32_t k = 0u; k < nc; k++) if (site[k] == ~0u) enter(cut[k], false);
    if (full) SHR_NO;
    for (uint32_t k = 0u; k < m; k++) {
        IrOp& o = B[k];
        if (o.op != IR_JMP && o.op != IR_JCC) continue;
        const uint32_t t = (uint32_t)o.imm; uint32_t u;
        if (o.imm & SHR_CJ) u = KM[t];
        else if (L[t] & SHR_F_CUT) { u = ~0u; for (uint32_t c = 0u; c < nc; c++) if (cut[c] == t) u = site[c]; }
        else u = HM[t];
        if (u >= m) SHR_NO;
        if (!shr_jtab(o) && o.aux) o.aux = ((o.aux & 0xC0000000u) == IR_COLD_MAGIC && u > k) ? (IR_COLD_MAGIC | u) : 0u;
        o.imm = (uint64_t)u;
    }
    return m;
}

// True: the function has its new order.
template <class SY>
__device__ __noinline__ bool shr_stage(SY& sy, uint32_t lane, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ L, O2Pre* __restrict__ P, uint32_t* __restrict__ S, const IrFuncMeta* fm, uint32_t c_s, uint32_t c_e) {
    if (n > SHR_MAX_N || n < 8u || S == nullptr || fm == nullptr) return false;
    for (uint32_t i = c_s; i < c_e; i++) L[i] = 0u;
    sy.sync();
    IrOp* const B = (IrOp*)(((uintptr_t)S + 15u) & ~(uintptr_t)15u);      // (28 bytes for every op)
    uint32_t m = 0u;
    if (lane == 0u) {
        const bool one = __popc((uint32_t)fm->used_callee_mask & 31u) <= 1;
        m = shr_plan(ops, n, L, (uint32_t*)P, (uint32_t*)P + n, B, one, true);
        if (m && !(m & 0x80000000u)) { m = shr_plan(ops, n, L, (uint32_t*)P, (uint32_t*)P + n, B, one, false); if (m & 0x80000000u) m = 0u; } else m = 0u;
        if (!m) { for (uint32_t k = 0u; k < n; k++) L[k] = 0u; m = shr_plan(ops, n, L, (uint32_t*)P, (uint32_t*)P + n, B, one, false); }
    }
    m = sy.max_all(m);
#ifdef SHR_DIAG      // the line that gave up goes into the frame size (code to look at, not to run)
    if (m & 0x80000000u) { if (lane == 0u) for (uint32_t i = 0u; i < 20u && i < n; i++) if (ops[i].op == IR_PROLOGUE_SUB_RSP) ops[i].imm += (uint64_t)(m & 0xFFFu) << 16; m = 0u; sy.sync(); }
#endif
    if (m == 0u) return false;
    for (uint32_t i = c_s; i < c_e; i++) ops[i] = (i < m) ? B[i] : IrOp{IR_NOP, 0, 0, 0, 0u, 0ull};
    sy.sync();
    o2_remark(sy, ops, n, c_s, c_e);
    return true;
}

template <class SY>
__device__ __noinline__ void shr_exits(SY& sy, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ L, const IrFuncMeta* fm, uint32_t c_s, uint32_t c_e) {
    if (fm == nullptr) return;
    const bool one = __popc((uint32_t)fm->used_callee_mask & 31u) <= 1;
    for (uint32_t i = c_s; i < c_e; i++) {
        L[i] = ~0u;
        const IrOp o = ops[i];
        if (o.op != IR_JMP || (o.flags & 0x30u) || o.aux || (uint32_t)o.imm >= n) continue;
        uint32_t lv = 0u, rt = 0u; const uint32_t x = shr_exit(ops, n, (uint32_t)o.imm, lv, rt);
        if (x == 1u || (x == 2u && one && i > c_s && ops[i - 1u].op == IR_NOP && !(o.flags & 1u))) L[i] = (uint32_t)o.imm;
    }
    sy.sync();
    // (the exits themselves do not change here, so they can be read while others write)
    for (uint32_t i = c_s; i < c_e; i++) {
        if (L[i] == ~0u) continue;
        uint32_t lv = 0u, rt = 0u; const uint32_t x = shr_exit(ops, n, L[i], lv, rt);
        if (x == 2u) { const uint8_t f = ops[i - 1u].flags & 9u; ops[i - 1u] = ops[lv]; ops[i - 1u].flags = (uint8_t)((ops[lv].flags & ~9u) | f); }
        if (x != 0u) { const uint8_t f = ops[i].flags & 9u; ops[i] = ops[rt]; ops[i].flags = (uint8_t)((ops[rt].flags & ~9u) | f); }
    }
    sy.sync();
}
