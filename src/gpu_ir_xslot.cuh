#pragma once
// ============================================================
// Floating-point frame slots in XMM registers (O2_TGT_XSLOT; GPUCC_XSLOT=0 switches it off). Included by gpu_ir_opt2.cuh in front of
// opt2_run, which calls o2_xslot_stage once, behind the frame-slot stage for general registers.
// (Not inlined: inside opt2_run it brings the stale-register defect of docs/amd-toolchain.md back; the build check reports it.)
//
// The code generator keeps every `double` / `float` local, and every floating-point temporary, in the
// frame. A sum in a loop then goes through memory once per iteration: about 8 cycles instead of the 3
// of the addition. This stage does for them what o2_slot_stage does for integers, with the same
// dataflow: up to 32 slots, those with the most accesses (weighted by loop depth), each connected live
// range either in memory or in a register, a register for a slot chosen by the clash rule "R is written
// while S is live, or S is written while R is live".
//
// It is simpler in two ways. Every XMM register is caller-saved, so there is one allocation unit per slot. And there is no flow-sensitive
// escape analysis: a slot covered by any address computation stays in memory everywhere.
//
// Calls (O2_SW_XCALL; GPUCC_XCALL=0: a live range that contains a call stays in memory as a whole). The value is stored in front of the
// call and loaded behind it, if that costs less than the accesses it saves, both weighted by how often the places run (o2r_freq).
// It matters most for calls that hardly ever run: `sqrt` is one instruction and, for a negative operand, a call that sets errno, and
// that call kept every value around a square root in the frame. In terms of the dataflow: the slot is in memory mode in front of the
// call op alone, so the edge into the call stores and the edge out of it loads. o2s_lay_moves puts the moves between the ops.
//
// The same for other ops that touch the bytes of a slot directly (O2X_ESC). The code generator lets values whose scopes do not overlap share a
// place, so the 8 bytes of a saved argument may lie where a `float` local lies later; and if that local is not set on every path (a sum set
// inside a loop that may run zero times), its live range reaches back to the store of the argument, which kept the whole sum in memory.
// Now the slot is in memory mode in front of that op alone. A store that covers the slot ends the value in front of it (word 5).
//
// Vector code of the loop vectoriser is no obstacle: IR_VEX says which registers it reads and writes,
// so its YMM registers clash like any others; vzeroupper leaves the scalar in the low half alone.
// XMM14 and XMM15 share one bit of the register sets and are not used.
//
// Slots of volatile objects: opt_regalloc_warp marks every floating-point frame access whose bytes some
// `lea` covers (the code generator emits one for a volatile local) with IR_FL_NOREG while those ops
// still exist; dead code removal deletes them before this stage runs.
//
// Vectors of 16 and 32 bytes (gpu_cg_mm.cuh; of 32 only those with VX_YMM) are slots like the others: an access is a VMOVUPS / VMOVUPD / VMOVDQU of the whole slot. Any other access to
// its bytes (an element of a union, a vector as memory operand) is an O2X_ESC.
//
// Scratch: S (O2S_W words per op): word 0 V (slot live in front of the op), 1 T (memory mode),
// 2 mask, 3 kind, 4 T of the slots that are split, 5 the slots a store by other means covers, 6 how often the op runs (bits 16-19); in phase 0 words 0, 2 and 3 are a hash table of frame cells, so that a slot behind a
// large local array is found in a short function too. W: the layout of o2_slot_stage.
// ============================================================

#define O2X_NONE 0u
#define O2X_LD   1u
#define O2X_ST   2u
#define O2X_ESC  3u   // reads (or may read) the slots in the mask in memory
#define O2X_REJ  4u   // the slots in the mask cannot be renamed at all
#define O2X_REGS 0x3FFFu   // XMM0..13, as bits 17..30 of the optimizer's register sets

// frame bytes [d, d + w) an op touches directly; w = 0: none, -1: any part of the frame
__host__ __device__ inline void o2x_frame_ref(const IrOp& o, uint32_t i, int32_t& d, int32_t& w, bool& addr) {
    d = 0; w = 0; addr = false;
    if (o.op == IR_NOP || o.op == IR_FRAME_KILL) return;
    if (o.op == IR_VEX) {
        if (!(o.aux & VX_MEM)) return;
        if ((o.aux & VX_IDX) && VX_AUX_S2(o.aux) == RBP) { w = -1; return; }
        if (o.r2 != RBP) return;
        if (o.aux & VX_IDX) { w = -1; return; }
        d = (int32_t)(int64_t)o.imm; w = (int32_t)vec_mem_bytes(o.aux); return;
    }
    if (o.op == IR_LEA && o.r2 == RBP) {
        int32_t cd; uint32_t cs;
        o2_lea_cover(o, cd, cs);
        addr = true;
        if (cs == 0u) { w = ((int32_t)(int64_t)o.imm >= 0) ? 0 : -1; return; }   // (the caller's side of the frame: no local)
        d = cd; w = (int32_t)cs; return;
    }
    if (ir_is_mem_op(o.op)) {
        const bool st = (o.op == IR_MOV_MR64 || o.op == IR_MOV_MR32 || o.op == IR_MOV_MR16 || o.op == IR_MOV_MR8 ||
                         o.op == IR_MOVSD_MX || o.op == IR_MOVSS_MX);
        const uint8_t base = st ? o.r1 : o.r2;
        const bool idx = ir_has_idx(o);
        if (idx && ir_idx_reg(o) == RBP) { w = -1; return; }
        if (st && o.op != IR_MOVSD_MX && o.op != IR_MOVSS_MX && o.r2 == RBP) { w = -1; return; }   // stores the frame pointer
        if (base != RBP) return;
        if (idx || o.op == IR_LEA_IDX || (o.flags & 0x30u) != 0u) { w = -1; return; }
        d = (int32_t)(int64_t)o.imm;
        if (o.op >= IR_K_FIRST) d = (int32_t)(uint32_t)o.imm;
        w = (o.op == IR_MOVSS_XM || o.op == IR_MOVSS_MX || o.op == IR_MOV_RM32 || o.op == IR_MOVSXD_RM || o.op == IR_MOV_MR32) ? 4 : 8;
        return;
    }
    switch (o.op) {
        case IR_RET: case IR_LEAVE: case IR_PROLOGUE_SUB_RSP: case IR_CALL_SYM: case IR_UD2: case IR_UD2_P32: case IR_JMP: case IR_JCC: case IR_CLABEL: return;
        default: break;
    }
    if (i < 2u && ((o.op == IR_PUSH && o.r1 == RBP) || (o.op == IR_MOV_RR64 && o.r1 == RBP && o.r2 == RSP))) return;
    const O2Du du = o2_du(o);
    if ((du.use | du.def) & O2_G(RBP)) w = -1;
}

// `f(&x, &y)` of a function that is compiled in line: its parameters hold the addresses, and the stages in front of this one have put them into the
// accesses. IR_FL_NOREG still says that there was an `lea` of the slot. It was for volatile objects, and those have a marker of their own now (IR_FRAME_KILL with
// r1 = 2) or, where a type name hides the keyword, accesses without facts. So the mark goes in a function without such a marker, from every access known to name
// nothing volatile. An address that is still somewhere is an `lea` this stage sees (o2x_frame_ref), and the slot stays in memory. Returns whether there was such a mark.
template <class SY>
__device__ __noinline__ bool o2x_unmark(SY& sy, IrOp* __restrict__ ops, const uint32_t* __restrict__ F, uint32_t c_s, uint32_t c_e) {
    uint32_t my_vol = 0u;
    for (uint32_t i = c_s; i < c_e; i++) if (ops[i].op == IR_FRAME_KILL && ops[i].r1 == 2u) my_vol = 1u;
    if (sy.any(my_vol != 0u)) return false;
    uint32_t my_any = 0u;
    for (uint32_t i = c_s; i < c_e; i++) {
        const uint8_t p = ops[i].op;
        if ((p == IR_MOVSD_XM || p == IR_MOVSS_XM || p == IR_MOVSD_MX || p == IR_MOVSS_MX) && (ops[i].flags & IR_FL_NOREG) && irf_nonvol(F[i])) { ops[i].flags &= (uint8_t)~IR_FL_NOREG; my_any = 1u; }
    }
    return sy.any(my_any != 0u);
}

// 0: not a renamable access; 32 / 16 / 8 / 4: a vector / double / float load or store of one frame slot
__host__ __device__ __forceinline__ int32_t o2x_access(const IrOp& o, bool& st) {
    if (o.op == IR_VEX) {
        st = (o.aux & VX_STORE) != 0u;
        return vec_is_plain_move(o.aux) && (o.aux & (VX_MEM | VX_IDX)) == VX_MEM && o.r2 == RBP && !(o.flags & 0x30u) ? (!VX_AUX_L(o.aux) ? 16 : (o.aux & VX_YMM) ? 32 : 0) : 0;
    }
    st = (o.op == IR_MOVSD_MX || o.op == IR_MOVSS_MX);
    const bool ld = (o.op == IR_MOVSD_XM || o.op == IR_MOVSS_XM);
    if (!st && !ld) return 0;
    if ((st ? o.r1 : o.r2) != RBP || ir_has_idx(o) || (o.flags & (0x30u | IR_FL_NOREG)) != 0u) return 0;
    return (o.op == IR_MOVSD_XM || o.op == IR_MOVSD_MX) ? 8 : 4;
}

// The register such an access loads or stores
__host__ __device__ __forceinline__ uint8_t o2x_reg(const IrOp& o, bool st) { return !st ? o.r1 : o.op == IR_VEX ? (uint8_t)VX_AUX_S1(o.aux) : o.r2; }

// Spreads word w of S (memory mode) along the edges on which the slot is live, both ways. False: no end found.
template <class SY>
__device__ __noinline__ bool o2x_spread(SY& sy, uint32_t n, const O2Pre* __restrict__ P, uint32_t* __restrict__ S, uint32_t w, uint32_t c_s, uint32_t c_e) {
    #define O2X_A(i) S[O2S_W * (i) + w]
    bool again = true;
    uint32_t iters = 0u;
    while (again && iters < 800u) {
        uint32_t my_ch = 0u;
        const bool fwd = (iters & 1u) != 0u;
        for (uint32_t x = c_s; x < c_e; x++) {
            const uint32_t i = fwd ? x : (c_e - 1u - (x - c_s));
            const uint32_t nx = P[i].nx, bt = nx & O2_NX_OUT;
            const uint32_t s1 = (!(nx & O2_NX_STOP) && i + 1u < n) ? (i + 1u) : 0xFFFFFFFFu, s2 = (bt && bt != O2_NX_OUT) ? (bt - 1u) : 0xFFFFFFFFu;
            const uint32_t l1 = (s1 != 0xFFFFFFFFu) ? S[O2S_W * s1] : 0u, l2 = (s2 != 0xFFFFFFFFu) ? S[O2S_W * s2] : 0u;
            if ((l1 | l2) == 0u) continue;
            const uint32_t la = S[O2S_W * i], sb = (S[O2S_W * i + 3u] == O2X_ST) ? S[O2S_W * i + 2u] : 0u;
            uint32_t g = 0u, my = O2X_A(i);
            if (l1) g |= O2X_A(s1) & l1;
            if (l2) g |= O2X_A(s2) & l2;
            const uint32_t need = g & la & ~sb & ~my;
            if (need) { atomicOr(&O2X_A(i), need); my |= need; my_ch = 1u; }
            const uint32_t out = (my & la & ~sb) | (g & sb);
            if (out & l1) { const uint32_t nd = out & l1 & ~O2X_A(s1); if (nd) { atomicOr(&O2X_A(s1), nd); my_ch = 1u; } }
            if (out & l2) { const uint32_t nd = out & l2 & ~O2X_A(s2); if (nd) { atomicOr(&O2X_A(s2), nd); my_ch = 1u; } }
        }
        again = sy.any(my_ch != 0u);
        iters++;
    }
    #undef O2X_A
    return !again;
}

// A store of other bytes than the slot's reads nothing: whether the value in front of it is needed depends on the code behind it alone. (`for (k = 0; k < 3; k++)` written
// out left `movl $0` in the place a `double` uses in the next scope; taken for a read, it had the double stored and loaded around it: 8 bytes loaded behind a store of 4
// wait until both are in the cache. CoMD spent half its time there.)
__host__ __device__ __forceinline__ bool o2x_only_stores(uint8_t p) {
    return p == IR_MOV_MR64 || p == IR_MOV_MR32 || p == IR_MOV_MR16 || p == IR_MOV_MR8 || p == IR_MOVSD_MX || p == IR_MOVSS_MX ||
           p == IR_MOV_MI64 || p == IR_MOV_MI32 || p == IR_MOV_MI16 || p == IR_MOV_MI8;
}

// Is op i behind the prologue (whose ops must stay where they are)?
__host__ __device__ __forceinline__ bool o2x_body(const IrOp* ops, uint32_t i) {
    for (uint32_t k = 2u; k < i && k < 8u; k++) if (ops[k].op == IR_PROLOGUE_SUB_RSP) return true;
    return i >= 8u;
}

// A call, or an op of kind O2X_ESC (kd), in front of which and behind which a move can stand: entered from the op above only, and left to the op below.
__host__ __device__ __forceinline__ bool o2x_split_at(const IrOp* ops, const O2Pre* P, uint32_t n, uint32_t i, uint32_t kd) {
    return (kd == O2X_ESC || ((ops[i].op == IR_CALL_SYM || ops[i].op == IR_CALL_R64) && (P[i].def & O2_XMM_ALL) == O2_XMM_ALL)) && !(ops[i].flags & 1u) &&
           o2x_body(ops, i) && i + 1u < n && !(P[i - 1u].nx & O2_NX_STOP) && P[i].nx == 0u;
}

// Returns true (in every chunk alike) when it changed the function. L and P describe the ops exactly.
// F: front-end facts, or null: no splitting at calls.
template <class SY>
__device__ __noinline__ bool o2_xslot_stage(SY& sy, uint32_t lane, IrOp* __restrict__ ops, uint32_t n,
                                      uint32_t* __restrict__ L, O2Pre* __restrict__ P, uint32_t* __restrict__ S,
                                      uint32_t c_s, uint32_t c_e, uint32_t* __restrict__ W, uint32_t* __restrict__ F, bool vec) {     // vec: slots of 16 bytes too
    #define O2X_V(i) S[O2S_W * (i)]
    #define O2X_T(i) S[O2S_W * (i) + 1u]
    #define O2X_M(i) S[O2S_W * (i) + 2u]
    #define O2X_K(i) S[O2S_W * (i) + 3u]
    #define O2X_T0(i) S[O2S_W * (i) + 4u]
    #define O2X_C(i) S[O2S_W * (i) + 5u]
    #define O2X_AT(i) o2x_split_at(ops, P, n, i, O2X_K(i))
    #define O2X_SM(i) ((O2X_K(i) == O2X_ESC) ? (O2X_M(i) & (O2X_V(i) | O2X_C(i))) : O2X_V(i))   // the slots split at op i, if O2X_AT(i)
    uint32_t my_any = 0u;
    for (uint32_t i = c_s; i < c_e; i++) { bool st; const int32_t w = o2x_access(ops[i], st); if (w && !st && (vec || w < 16)) { my_any = 1u; break; } }
    if (!sy.any(my_any != 0u)) return false;

    if (F) o2r_freq(sy, lane, ops, n, P, S, F, W, c_s, c_e);   // (word 6 of S; nothing below writes it)
    sy.sync();

    // ---- phase 0: the slots, most used first ----
    // table entry h: M = cell + 1 (0: free), V = widths seen, K = weight
    const uint32_t cap = (n < O2S_CELLS) ? n : O2S_CELLS;
    uint32_t my_full = 0u;
    for (uint32_t i = c_s; i < c_e; i++) { O2X_V(i) = 0u; O2X_T(i) = 0u; O2X_M(i) = 0u; O2X_K(i) = 0u; }
    sy.sync();
    // (loop depth as in o2_slot_stage: +1 at the target of a backward branch, -1 behind the branch)
    for (uint32_t i = c_s; i < c_e; i++) {
        const uint32_t bt = P[i].nx & O2_NX_OUT;
        if (bt && bt != O2_NX_OUT && bt - 1u <= i) {
            atomicAdd(&O2X_T(bt - 1u), 1u);
            if (i + 1u < n) atomicAdd(&O2X_T(i + 1u), 0xFFFFFFFFu);
        }
    }
    sy.sync();
    uint32_t depth = 0u;
    {
        uint32_t sum = 0u;
        for (uint32_t i = c_s; i < c_e; i++) sum += O2X_T(i);
        W[O2S_SSA + (lane & 31u)] = sum;
        sy.sync();
        for (uint32_t l = 0; l < (lane & 31u); l++) depth += W[O2S_SSA + l];
    }
    for (uint32_t i = c_s; i < c_e; i++) {
        depth += O2X_T(i);
        bool st;
        const int32_t w = o2x_access(ops[i], st);
        if (!w || (w >= 16 && !vec)) continue;
        const int32_t d = (int32_t)(int64_t)ops[i].imm;
        if (d >= 0 || (d & 3) != 0 || d + w > 0) continue;
        const uint32_t k = ((uint32_t)(-d - 4) >> 2) + 1u;
        uint32_t h = (k * 2654435761u >> 12) % cap, tries = 0u;
        for (; tries < cap; tries++) {
            uint32_t c = O2X_M(h);
            if (c == 0u) c = atomicCAS(&O2X_M(h), 0u, k);
            if (c == 0u || c == k) break;
            h = (h + 1u < cap) ? h + 1u : 0u;
        }
        if (tries == cap) { my_full = 1u; break; }
        atomicOr(&O2X_V(h), (uint32_t)w >> 2);
        atomicAdd(&O2X_K(h), 1u << (2u * ((depth > 5u) ? 5u : depth)));
    }
    if (sy.any(my_full != 0u)) return false;   // (more slots than entries: which ones got one would depend on timing)
    if (lane == 0u) {
        // (K: table entries, best first; the lower cell wins a tie, so the order of insertion does not show)
        uint32_t* const K = W + O2S_WT;
        uint32_t cnt = 0u, w8m = 0u, w16m = 0u, w32m = 0u;
        for (uint32_t h = 0; h < cap; h++) {
            const uint32_t wt = O2X_K(h), c = O2X_M(h);
            if (wt < 2u || O2X_V(h) == 3u) continue;   // (both widths at one place: a union; beside a vector they are partial accesses)
            uint32_t j = cnt;
            while (j > 0u && (O2X_K(K[j - 1u]) < wt || (O2X_K(K[j - 1u]) == wt && O2X_M(K[j - 1u]) > c))) {
                if (j < 32u) K[j] = K[j - 1u];
                j--;
            }
            if (j < 32u) { K[j] = h; if (cnt < 32u) cnt++; }
        }
        for (uint32_t j = 0; j < cnt; j++) {
            ((int32_t*)(W + O2S_DISP))[j] = -(int32_t)(4u * O2X_M(K[j]));
            if (O2X_V(K[j]) & 8u) w32m |= (1u << j); else if (O2X_V(K[j]) & 4u) w16m |= (1u << j); else if (O2X_V(K[j]) == 2u) w8m |= (1u << j);
        }
        for (uint32_t u = 0; u < 32u; u++) { W[O2S_CL + u] = 0u; W[O2S_SSA + u] = 0u; W[O2S_REG + u] = 0xFFu; }
        W[O2S_NC] = cnt; W[O2S_W8] = w8m; W[O2S_W2] = w16m; W[O2S_W1] = w32m;
    }
    sy.sync();
    const uint32_t nc = W[O2S_NC], w8 = W[O2S_W8], w16 = W[O2S_W2], w32 = W[O2S_W1];
    if (nc == 0u) return false;
    const uint32_t all = (nc >= 32u) ? 0xFFFFFFFFu : ((1u << nc) - 1u);

    #define O2X_SW(j) (((w32 >> (j)) & 1u) ? 32 : ((w16 >> (j)) & 1u) ? 16 : ((w8 >> (j)) & 1u) ? 8 : 4)
    // ---- phase 1: what every op does to the slots ----
    uint32_t my_rej = 0u, my_leg = 0u;      // (leg: there is no AVX)
    for (uint32_t i = c_s; i < c_e; i++) {
        O2X_V(i) = 0u; O2X_T(i) = 0u; O2X_M(i) = 0u; O2X_K(i) = O2X_NONE; O2X_C(i) = 0u;
        const IrOp o = ops[i];
        if (o.op == IR_NOP) continue;
        int32_t d, w; bool addr;
        o2x_frame_ref(o, i, d, w, addr);
        if (o.op == IR_FRAME_KILL && o.r1 == 2u) { d = (int32_t)(int64_t)o.imm; w = (int32_t)o.aux; addr = true; }      // (a volatile object)
        if (w == 0) continue;
        if (w < 0) { my_rej = all; continue; }
        bool st;
        const int32_t aw = o2x_access(o, st);
        if (aw == 16) my_leg |= o.aux & VX_LEGACY;
        const int32_t* const disp = (const int32_t*)(W + O2S_DISP);
        uint32_t m = 0u, exact = 0u;
        for (uint32_t j = 0; j < nc; j++) {
            const int32_t sw = O2X_SW(j);
            if (disp[j] < d + w && d < disp[j] + sw) m |= (1u << j);
            if (disp[j] == d && aw == sw) exact = 1u << j;
        }
        if (!m) continue;
        if (addr || (o.flags & IR_FL_NOREG) || (o.op == IR_VEX && VX_AUX_L(o.aux) && !(o.aux & VX_YMM))) { my_rej |= m; continue; }
        if (exact && m == exact) { O2X_M(i) = m; O2X_K(i) = st ? O2X_ST : O2X_LD; }
        else {
            O2X_M(i) = m; O2X_K(i) = O2X_ESC;
            if (F && ((st && (o.op != IR_VEX || aw)) || o.op == IR_MOV_MR64 || o.op == IR_MOV_MR32) && o2x_split_at(ops, P, n, i, O2X_ESC)) {
                uint32_t cv = 0u;
                for (uint32_t j = 0; j < nc; j++) if (((m >> j) & 1u) && d <= disp[j] && disp[j] + O2X_SW(j) <= d + w) cv |= 1u << j;
                O2X_C(i) = cv;
            }
        }
    }
    const uint32_t rej = sy.or_all(my_rej), leg = sy.or_all(my_leg);
    if ((rej & all) == all) return false;

    // ---- phase 2: V, backward ----
    {
        bool again = true; uint32_t iters = 0u;
        while (again && iters < 400u) {
            uint32_t my_ch = 0u;
            uint32_t nv = (c_e < n) ? O2X_V(c_e) : 0u;
            for (uint32_t i = c_e; i-- > c_s;) {
                const uint32_t nx = P[i].nx, kd = O2X_K(i), m = O2X_M(i);
                uint32_t out = (nx & O2_NX_STOP) ? 0u : nv;
                const uint32_t bt = nx & O2_NX_OUT;
                if (bt && bt != O2_NX_OUT) out |= O2X_V(bt - 1u);
                nv = (kd == O2X_ST) ? (out & ~m) : (kd == O2X_NONE) ? out : o2x_only_stores(ops[i].op) ? (out & ~O2X_C(i)) : ((out | m) & ~O2X_C(i));
                if (nv != O2X_V(i)) { O2X_V(i) = nv; my_ch = 1u; }
            }
            again = sy.any(my_ch != 0u);
            iters++;
        }
        if (again) return false;
    }

    // ---- phase 3: T, spread along the edges on which the slot is live, both ways ----
    uint32_t sp = 0u;   // slots that are split at calls
    {
        uint32_t my_t = 0u, my_c = 0u;
        for (uint32_t i = c_s; i < c_e; i++) {
            const uint32_t t = (O2X_K(i) == O2X_ESC) ? O2X_M(i) : 0u, c = ((P[i].def & O2_XMM_ALL) == O2_XMM_ALL) ? O2X_V(i) : 0u;   // (a call)
            const bool at = F && (t | c) && O2X_AT(i);
            O2X_T(i) = t | c; my_t |= t | c;
            O2X_T0(i) = at ? 0u : (t | c);
            if (at) my_c |= t | c;
        }
        sy.sync();
        for (uint32_t i = c_s; i < c_e; i++) { const uint32_t v = O2X_C(i); if (v) atomicOr(&O2X_T(i + 1u), v); }   // (not live in front of the op: the spreading would stop there)
        sy.sync();
        if (sy.any(my_t != 0u) && !o2x_spread(sy, n, P, S, 1u, c_s, c_e)) return false;
        const uint32_t cand = sy.or_all(my_c) & ~rej;
        if (cand) {
            if (!o2x_spread(sy, n, P, S, 4u, c_s, c_e)) return false;
            // worth it? (a copy is not free either, so the two moves count as three accesses)
            if (lane == 0u) for (uint32_t j = 0; j < 32u; j++) W[O2S_BEN + j] = 0u;
            sy.sync();
            for (uint32_t i = c_s; i < c_e; i++) {
                const uint32_t kd = O2X_K(i), w = O2R_WT(O2R_FQ(i));
                uint32_t g = 0u, c = 0u;
                if (kd == O2X_LD) g = O2X_M(i) & O2X_T(i) & ~O2X_T0(i);
                else if (kd == O2X_ST && i + 1u < n) g = O2X_M(i) & O2X_V(i + 1u) & O2X_T(i + 1u) & ~O2X_T0(i + 1u);
                g &= cand;
                if (g) atomicAdd(&W[O2S_BEN + O2R_LOW(g)], 2u * w);
                if (O2X_SM(i) && O2X_AT(i)) c = O2X_SM(i) & (O2X_V(i) | O2X_V(i + 1u)) & ~O2X_T0(i) & cand;
                for (; c; c &= c - 1u) atomicAdd(&W[O2S_BEN + O2R_LOW(c)], 0u - 6u * w);
            }
            sy.sync();
            for (uint32_t j = 0; j < nc; j++) if (((cand >> j) & 1u) && (int32_t)W[O2S_BEN + j] > 0) sp |= 1u << j;
            sy.sync();
            if (sp) {
                for (uint32_t i = c_s; i < c_e; i++) {
                    const uint32_t t0 = O2X_T0(i), sm = O2X_SM(i), c = (sm && O2X_AT(i)) ? sm : 0u;
                    O2X_T(i) = (O2X_T(i) & ~sp) | ((t0 | c) & sp);
                }
                sy.sync();
            }
        }
    }

    // ---- phase 4: clashes ----
    #define O2X_OR(idx, bits) do { const uint32_t b_ = (bits); if (b_ & ~W[idx]) atomicOr(&W[idx], b_); } while (0)
    uint32_t my_has = 0u;
    for (uint32_t i = c_s; i < c_e; i++) {
        const uint32_t D = (P[i].def >> 17) & O2X_REGS, kd = O2X_K(i);
        if (D == 0u && kd != O2X_ST && kd != O2X_LD && !(sp && kd == O2X_ESC)) continue;
        const uint32_t nx = P[i].nx, bt = nx & O2_NX_OUT;
        uint32_t so = 0u;   // slots live behind this op, in register mode
        if (!(nx & O2_NX_STOP) && i + 1u < n) so |= O2X_V(i + 1u) & ~O2X_T(i + 1u);
        if (bt && bt != O2_NX_OUT) so |= O2X_V(bt - 1u) & ~O2X_T(bt - 1u);
        // in front of an op at which slots are split they are stored behind this op: it must leave their registers alone too
        if (sp && i + 1u < n && O2X_AT(i + 1u)) so |= O2X_V(i + 1u) & O2X_T(i + 1u) & ~O2X_T(i) & sp & ~(kd == O2X_ST ? O2X_M(i) : 0u);
        so &= ~rej;
        uint32_t excl = 0u;
        const uint32_t b = O2X_M(i) & ~rej;
        if (kd == O2X_LD && b && !(O2X_T(i) & b)) {
            uint32_t j = 0; while (!((b >> j) & 1u)) j++;
            my_has |= b;
            if (ops[i].r1 < 14u) O2X_OR(O2S_CL + j, 1u << (16u + ops[i].r1));   // (also the register of a vector load)
            excl = b;   // loading the slot into its own register keeps both
        } else if (kd == O2X_ST && (so & b)) {
            uint32_t j = 0; while (!((b >> j) & 1u)) j++;
            my_has |= b;
            const uint8_t sr = o2x_reg(ops[i], true);
            const uint32_t src = (sr < 14u) ? (1u << sr) : 0u;
            const uint32_t rout = (((i + 1u < n) ? L[i + 1u] : O2_ALL) >> 17) & O2X_REGS;   // (a store neither branches nor stops)
            O2X_OR(O2S_CL + j, (src << 16) | (rout & ~src));
            O2X_OR(O2S_SSA + j, so & ~b);
        }
        // behind an op at which slots are split each of them is loaded: that writes its register, where a call's result may be live
        if ((so & O2X_T(i) & (O2X_V(i) | O2X_C(i))) && O2X_AT(i)) {
            const uint32_t back = so & O2X_T(i) & (O2X_V(i) | O2X_C(i)), rout = (L[i + 1u] >> 17) & O2X_REGS;   // (such an op goes on to the next op)
            for (uint32_t m = back; m; m &= m - 1u) { const uint32_t j = O2R_LOW(m); O2X_OR(O2S_CL + j, rout); O2X_OR(O2S_SSA + j, so & ~(1u << j)); }
            excl |= back;
        }
        if (D) {
            uint32_t m = so & ~excl;
            while (m) { uint32_t j = 0; while (!((m >> j) & 1u)) j++; m &= ~(1u << j); O2X_OR(O2S_CL + j, D); }
        }
    }
    if (c_s == 0u && c_e > 0u) {
        const uint32_t ein = O2X_V(0u) & ~O2X_T(0u) & ~rej;
        uint32_t m = ein;
        while (m) {
            uint32_t j = 0; while (!((m >> j) & 1u)) j++; m &= ~(1u << j);
            O2X_OR(O2S_CL + j, (L[0] >> 17) & O2X_REGS);
            O2X_OR(O2S_SSA + j, ein & ~(1u << j));
        }
    }
    #undef O2X_OR
    const uint32_t has = sy.or_all(my_has);

    // ---- phase 5: registers (lane 0) ----
    if (lane == 0u) {
        uint32_t* const cl = W + O2S_CL; uint32_t* const ssa = W + O2S_SSA; uint32_t* const reg = W + O2S_REG;
        for (uint32_t u = 0; u < nc; u++) {
            uint32_t m = ssa[u];
            while (m) { uint32_t k = 0; while (!((m >> k) & 1u)) k++; m &= ~(1u << k); ssa[k] |= (1u << u); }
        }
        for (uint32_t u = 0; u < nc; u++) {
            if (!((has >> u) & 1u)) continue;
            uint32_t busy = cl[u] & O2X_REGS, m = ssa[u];
            while (m) { uint32_t k = 0; while (!((m >> k) & 1u)) k++; m &= ~(1u << k); if (reg[k] != 0xFFu) busy |= 1u << reg[k]; }
            const uint32_t avail = O2X_REGS & ~busy;
            uint32_t pick = avail & (cl[u] >> 16);
            if (pick) pick &= 0u - pick;
            // (XMM8 and up first: the code generator's scratch registers are XMM0 to 7)
            for (uint32_t c = 0; c < 14u && !pick; c++) { const uint32_t r = (c < 6u) ? 8u + c : 13u - c; pick = avail & (1u << r); }
            if (!pick) continue;
            uint32_t r = 0; while (!((pick >> r) & 1u)) r++;
            reg[u] = r;
        }
    }
    sy.sync();

    // Room for the moves among the ops (as in o2_slot_stage): stretches of a chunk, longer ones if some stretch is too full.
    uint32_t l_s = c_s, l_e = c_e, in_reg = 0u;
    bool moves = false;
    if (sp) {
        for (uint32_t j = 0; j < nc; j++) if (W[O2S_REG + j] != 0xFFu) in_reg |= 1u << j;
        in_reg &= sp;
        // (as o2s_moves finds them: the edge from op i - 1 to op i, and the one from i to i + 1)
        #define O2X_FRONT(i) (O2X_AT(i) ? (O2X_V((i) - 1u) & ~O2X_T((i) - 1u) & (O2X_V(i) | O2X_C(i)) & O2X_T(i) & in_reg) : 0u)
        #define O2X_BACK(i) (O2X_AT(i) ? ((O2X_V(i) | O2X_C(i)) & O2X_T(i) & O2X_V((i) + 1u) & ~O2X_T((i) + 1u) & in_reg) : 0u)
        for (uint32_t len = (((n + 31u) >> 5) < 192u) ? 192u : ((n + 31u) >> 5); in_reg; len *= 4u) {
            const uint32_t nl = (n / len) ? (n / len) : 1u;
            l_s = (lane < nl) ? lane * len : n;
            l_e = (lane + 1u < nl) ? l_s + len : n;
            uint32_t my_mv = 0u, cnt = (l_e == n && l_s < n && ops[n - 1u].op == IR_NOP) ? 1u : 0u;
            for (uint32_t i = l_s; i < l_e; i++) {
                if (ops[i].op != IR_NOP) cnt++;
                const uint32_t a = O2X_FRONT(i), b = i ? O2X_BACK(i - 1u) : 0u;
                cnt += (uint32_t)(__popc(a) + __popc(b)); my_mv |= a | b;
            }
            moves = sy.any(my_mv != 0u);
            if (!moves || !sy.any(cnt > l_e - l_s)) break;
            if (nl > 1u) continue;
            moves = false;                                          // none: the split slots stay in the frame
            if (lane == 0u) for (uint32_t m = sp; m; m &= m - 1u) W[O2S_REG + O2R_LOW(m)] = 0xFFu;
            sy.sync();
            break;
        }
        #undef O2X_BACK
        #undef O2X_FRONT
    }

    // ---- phase 6: rewrite ----
    uint32_t my_chg = 0u;
    for (uint32_t i = c_s; i < c_e; i++) {
        const uint32_t kd = O2X_K(i), b = O2X_M(i);
        if ((kd != O2X_LD && kd != O2X_ST) || (rej & b)) continue;
        uint32_t j = 0; while (!((b >> j) & 1u)) j++;
        const uint8_t r = (uint8_t)W[O2S_REG + j];
        const IrOp o = ops[i];
        if (kd == O2X_LD) {
            if ((O2X_T(i) & b) || r == 0xFFu) continue;
            if (o.r1 == r) ops[i].op = IR_NOP; else ops[i] = IrOp{IR_MOVAPS_XX, o.r1, r, (uint8_t)(o.flags & 0xF9u), (w32 >> j) & 1u, 0ull};
        } else {
            const uint32_t v = (i + 1u < n) ? O2X_V(i + 1u) : 0u, t = (i + 1u < n) ? O2X_T(i + 1u) : 0u;
            if (v & t & b) continue;
            if (!(v & b)) { ops[i].op = IR_NOP; my_chg = 1u; continue; }   // nobody reads this value
            if (r == 0xFFu) continue;
            if (o2x_reg(o, true) == r) ops[i].op = IR_NOP; else ops[i] = IrOp{IR_MOVAPS_XX, r, o2x_reg(o, true), (uint8_t)(o.flags & 0xF9u), (w32 >> j) & 1u, 0ull};
        }
        my_chg = 1u;
    }
    if (moves) {
        // the words as o2s_lay_moves reads them: 1 live, 2 none, 3 T, 4 none, 5 the slot a store writes, 6 kind
        sy.sync();
        for (uint32_t i = c_s; i < c_e; i++) {
            uint32_t* const q = S + O2S_W * i;
            const uint32_t v = q[0] | q[5], t = q[1], m = (q[3] == O2X_ST) ? q[2] : 0u;
            q[1] = v; q[2] = 0u; q[3] = t; q[4] = 0u; q[5] = m; q[6] = (q[6] & 0xF0000u) | (m ? O2S_S64 : O2S_NONE);
        }
        sy.sync();
        o2s_lay_moves(sy, ops, n, L, P, S, F, W, l_s, l_e, ~in_reg, w8, w16, leg, true);
        my_chg = 1u;
    }
    #undef O2X_SW
    #undef O2X_T0
    #undef O2X_C
    #undef O2X_AT
    #undef O2X_SM
    #undef O2X_V
    #undef O2X_T
    #undef O2X_M
    #undef O2X_K
    return sy.any(my_chg != 0u);
}
