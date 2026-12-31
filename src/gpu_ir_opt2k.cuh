#pragma once
// ============================================================
// opt2, combiner stage ("o2k"): roadmap step 2 of docs/gcc-gap-plan.md.
//
// The code generator evaluates every expression through RAX / RCX and shuffles the results to where
// they are wanted; the stages before this one put locals into registers but leave the shuffles and
// the one-instruction-per-operation shape. This stage runs once, behind the loop stage (a load that
// the loop stage could hoist must still be a load when it looks), on fresh liveness, as ONE forward
// sweep per chunk. Every rewrite is anchored at its LAST op and changes only ops at or in front of
// the anchor, inside a straight run that no jump enters (no branch-target mark strictly inside):
//   - the live-in sets in L stay exact for every op behind the anchor, at every label and at the
//     start of every chunk, which is all the sweep (and the other lanes) ever read;
//   - nothing is inserted: ops are rewritten in place or become IR_NOP (the mark of a NOP stays).
//
// passes2 (GPUCC_OPT2B) bits:
//   8  O2K_COPY  copies. `<A = ...>; ...; mov B,A` with A dead behind the copy (or dead once the reads
//                behind it take B): the value is computed in B and the copy goes. The chain that
//                computes it is renamed back to the op that writes A without reading it; a commutative
//                `op A,B` in front of the copy is turned round instead (`op B,A`). When B is busy in
//                between and A is itself a copy of C, the copy reads C.
//   9  O2K_SWAP  save / compute / use. `mov S,A; <A recomputed>; use of S and A` with S untouched in
//                between: the recomputation is renamed to S, A keeps the saved value, the use swaps
//                the two (a restoring `mov A,S` disappears) and the save goes.
//   10 O2K_MEM   a load whose only reader is the next arithmetic / compare op becomes that op's memory
//                operand (integer and scalar SSE); compares and tests of a loaded value against an
//                immediate read memory directly.
//   11 O2K_IMM   `mov R,imm; mov [m],R` with R dead becomes `mov [m],imm`.
// A load is never moved across a store, a call or an op this file does not know, except a frame
// load ([rbp + d], no index) across frame stores that do not overlap it. A load through a pointer
// keeps its width (it may be a device register).
// ============================================================

#define O2K_COPY (1u << 8)
#define O2K_SWAP (1u << 9)
#define O2K_MEM  (1u << 10)
#define O2K_IMM  (1u << 11)
#define O2K_ALL  (O2K_COPY | O2K_SWAP | O2K_MEM | O2K_IMM)

__host__ __device__ __forceinline__ uint32_t o2k_bit(bool xm, uint8_t r) { return xm ? o2_x(r) : O2_G(r); }

// `q` with every occurrence of register A replaced by B (general registers, or XMM when xm), accepted
// only if o2_du() agrees: B appears in the use / def sets exactly where A did. The caller makes sure
// that q does not name B already, except as an input of an op that only writes A.
__host__ __device__ inline bool o2k_ren(const IrOp& q, const O2Du& dq, uint8_t A, uint8_t B, bool xm, IrOp& out) {
    const uint32_t bA = o2k_bit(xm, A), bB = o2k_bit(xm, B);
    const bool idx = !xm && ir_has_idx(q);
    const bool f1 = (q.r1 == A), f2 = (q.r2 == A), fi = idx && ir_idx_reg(q) == A;
    const uint32_t wu = (dq.use & bA) ? ((dq.use & ~bA) | bB) : dq.use;
    const uint32_t wd = (dq.def & bA) ? ((dq.def & ~bA) | bB) : dq.def;
    // every non-empty subset of the fields that hold A, the smallest first (a field that holds a
    // count or a condition code is then never touched: without it the sets already match)
    for (uint32_t m = 1u; m < 8u; m++) {
        if (((m & 1u) && !f2) || ((m & 2u) && !f1) || ((m & 4u) && !fi)) continue;
        IrOp t = q;
        if (m & 1u) t.r2 = B;
        if (m & 2u) t.r1 = B;
        if (m & 4u) t.aux = ir_mk_idx(B, ir_idx_scale(q));
        const O2Du dt = o2_du(t);
        if (dt.use == wu && dt.def == wd && dt.prop == dq.prop) { out = t; return true; }
    }
    return false;
}

// r1 = r1 op r2 gives the same value and flags with the operands exchanged
__host__ __device__ __forceinline__ bool o2k_commut(uint8_t op) {
    switch (op) {
        case IR_ADD_RR64: case IR_AND_RR64: case IR_OR_RR64: case IR_XOR_RR64: case IR_IMUL_RR64:
        case IR_ADD_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_XOR_RR32: case IR_IMUL_RR32:
            return true;
        default: return false;
    }
}
// The same for scalar SSE: the sum / product is the same; which NaN comes out of two NaN operands may differ.
__host__ __device__ __forceinline__ bool o2k_commut_x(uint8_t op) {
    return op == IR_ADDSD || op == IR_MULSD || op == IR_ADDSS || op == IR_MULSS;
}
// The op leaves a zero-extended 32-bit value in the general register it writes.
__host__ __device__ __forceinline__ bool o2k_zx32_def(const IrOp& q) {
    if (o2_is_op32(q.op)) return true;
    switch (q.op) {
        case IR_MOV_RM32: case IR_MOVZX_RM8: case IR_MOVZX_RM16: case IR_MOVZX_RR8: case IR_MOVZX_RR16:
        case IR_MOV_RI32: case IR_SETCC: case IR_ROL32_I: case IR_BSWAP32: case IR_POPCNT32:
        case IR_ADD_RM32: case IR_OR_RM32: case IR_AND_RM32: case IR_SUB_RM32: case IR_XOR_RM32: case IR_IMUL_RM32:
            return true;
        case IR_MOV_RI64: return q.imm <= 0xFFFFFFFFull;
        default: return false;
    }
}

// ---- O2K_COPY: op i is `mov B,A` (MOV_RR64, MOV_RR32 or MOVAPS_XX) ----
// Runs twice: with apply == false it only decides, with apply == true it repeats the same walk and
// writes (no list of ops to keep in between). Returns whether the rewrite is possible / was done.
__host__ __device__ inline bool o2k_copy(IrOp* ops, const uint32_t* L, uint32_t n, uint32_t c_s, uint32_t c_e,
                                         uint32_t i, bool apply) {
    const IrOp o = ops[i];
    const bool xm = (o.op == IR_MOVAPS_XX), z32 = (o.op == IR_MOV_RR32);
    const uint8_t B = o.r1, A = o.r2;
    if (A == B || A >= 16u || B >= 16u || (o.flags & 0x31u)) return false;
    if (xm) { if (A >= 14u || B >= 14u) return false; }
    else if (A == RSP || A == RBP || B == RSP || B == RBP) return false;
    const uint32_t bA = o2k_bit(xm, A), bB = o2k_bit(xm, B);
    // -- behind the copy: A must be dead, at the latest once its readers read B --
    {
        bool dead = false, b_gone = false;
        uint32_t k = i + 1u;
        for (; k < c_e && k < i + 20u; k++) {
            if (!(L[k] & bA)) { dead = true; break; }
            const IrOp q = ops[k];
            if ((q.flags & 1u) || q.op == IR_CLABEL) return false;   // A lives on into a join
            if (q.op == IR_NOP || q.op == IR_FRAME_KILL) continue;
            const O2Du dq = o2_du(q);
            if (dq.prop & O2P_BAIL) return false;
            if (dq.use & bA) {
                IrOp t;
                if (b_gone || (dq.def & bA) || ((dq.use | dq.def) & bB) || !o2k_ren(q, dq, A, B, xm, t)) return false;
                if (apply) ops[k] = t;
            } else if (dq.def & bB) b_gone = true;
            if (dq.prop & O2P_BRANCH) { const uint32_t t = (uint32_t)q.imm; if (t >= n || (L[t] & bA)) return false; }
            if (dq.prop & O2P_STOP) { dead = true; break; }
        }
        if (!dead && !(k == c_e && k < n && !(L[k] & bA))) return false;
    }
    // -- in front of the copy: the chain that computes A --
    bool busy = false, zchk = !z32, uses = false;
    uint32_t dmask = 0u;
    uint32_t k = i;
    for (int steps = 0; k > c_s && steps < 28; steps++) {
        if (ops[k].flags & 1u) return false;   // a jump lands between the definition and the copy
        k--;
        const IrOp q = ops[k];
        if (q.op == IR_NOP || q.op == IR_FRAME_KILL) continue;
        if (q.op == IR_CLABEL) return false;
        const O2Du dq = o2_du(q);
        if (dq.prop & (O2P_BAIL | O2P_STOP | O2P_BRANCH | O2P_CALL)) return false;
        const uint32_t tch = dq.use | dq.def;
        if (!(tch & bA)) { if (tch & bB) busy = true; dmask |= dq.def; continue; }
        if (q.flags & 0x30u) return false;
        const bool defA = (dq.def & bA) != 0u, useA = (dq.use & bA) != 0u;
        if (defA && !zchk) { if (!o2k_zx32_def(q)) return false; zchk = true; }
        if (defA && !useA) {
            // the head: writes A without reading it (it may read B)
            if (dq.def & bB) return false;
            if (!busy) {
                IrOp t;
                if (!o2k_ren(q, dq, A, B, xm, t)) return false;
                if (apply) {
                    // (`mov B,B` in all 64 bits does nothing)
                    if ((t.op == IR_MOV_RR64 || t.op == IR_MOVAPS_XX) && t.r1 == t.r2) ops[k].op = IR_NOP; else ops[k] = t;
                    ops[i].op = IR_NOP;
                }
                return true;
            }
            // B is busy in between. If A is a copy of C and C is still intact at the copy, read C there.
            if (uses || q.op != o.op) return false;
            const uint8_t C = q.r2;
            if (C >= 16u || (!xm && (C == RSP)) || (xm && C >= 14u) || (dmask & o2k_bit(xm, C))) return false;
            if (apply) {
                ops[k].op = IR_NOP;
                if (C == B && !z32) ops[i].op = IR_NOP; else ops[i].r2 = C;
            }
            return true;
        }
        if (busy) return false;
        if (defA && useA && q.r1 == A && q.r2 == B && !ir_has_idx(q) && (xm ? o2k_commut_x(q.op) : o2k_commut(q.op))) {
            // `op A,B` commutative: `op B,A` leaves the result in B and A as it was
            IrOp t = q; t.r1 = B; t.r2 = A;
            const O2Du dt = o2_du(t);
            if (dt.use != dq.use || dt.def != ((dq.def & ~bA) | bB) || dt.prop != dq.prop) return false;
            if (apply) { ops[k] = t; ops[i].op = IR_NOP; }
            return true;
        }
        if (tch & bB) return false;
        IrOp t;
        if (!o2k_ren(q, dq, A, B, xm, t)) return false;
        if (apply) ops[k] = t;
        uses = true;
    }
    return false;
}

// ---- O2K_SWAP: op i reads S, whose value is a copy of A taken at `mov S,A` further up ----
// Between the save and op i (S untouched there) every A becomes S: S carries the computation on and A
// keeps the saved value, so at op i the two registers hold each other's old content.
//   kind 0  op i is `mov A,S` (the restore): it goes. S must be dead behind it.
//   kind 1  op i is a commutative `X = X op Y` on the two: unchanged. Y must be dead behind it.
//   kind 2  op i reads both and writes neither (compare, test, store): its two register fields are
//           exchanged. Both must be dead behind it.
// The save goes too when the first op in between that names A writes it without reading it; without
// that only kind 0 gains anything.
__host__ __device__ inline bool o2k_swap(IrOp* ops, uint32_t c_s, uint32_t i, uint8_t A, uint8_t S, bool xm,
                                         int kind, bool apply) {
    if (A == S || A >= 16u || S >= 16u) return false;
    if (xm) { if (A >= 14u || S >= 14u) return false; }
    else if (A == RSP || A == RBP || S == RSP || S == RBP) return false;
    const uint32_t bA = o2k_bit(xm, A), bS = o2k_bit(xm, S);
    const uint8_t cop = xm ? (uint8_t)IR_MOVAPS_XX : (uint8_t)IR_MOV_RR64;
    bool any = false, top_pure = false;   // an op in between names A; the uppermost of them only writes it
    uint32_t k = i;
    for (int steps = 0; k > c_s && steps < 28; steps++) {
        if (ops[k].flags & 1u) return false;
        k--;
        const IrOp q = ops[k];
        if (q.op == IR_NOP || q.op == IR_FRAME_KILL) continue;
        if (q.op == IR_CLABEL) return false;
        const O2Du dq = o2_du(q);
        if (dq.prop & (O2P_BAIL | O2P_STOP | O2P_BRANCH | O2P_CALL)) return false;
        const uint32_t tch = dq.use | dq.def;
        if (tch & bS) {
            if (q.op != cop || q.r1 != S || q.r2 != A || (q.flags & 0x30u)) return false;
            // The save can go when S gets its value in between (the first op that names A writes it without
            // reading it), or when nothing in between names A and the restore goes (S is dead then).
            const bool del = any ? top_pure : (kind == 0);
            if (!del && kind != 0) return false;   // nothing gained
            if (apply) {
                if (del) ops[k].op = IR_NOP;
                if (kind == 0) ops[i].op = IR_NOP;
                else if (kind == 2) {
                    IrOp u = ops[i];
                    if (u.r1 == A) u.r1 = S; else if (u.r1 == S) u.r1 = A;
                    if (u.r2 == A) u.r2 = S; else if (u.r2 == S) u.r2 = A;
                    ops[i] = u;
                }
            }
            return true;
        }
        if (!(tch & bA)) continue;
        if (q.flags & 0x30u) return false;
        IrOp t;
        if (!o2k_ren(q, dq, A, S, xm, t)) return false;
        if (apply) ops[k] = t;
        any = true; top_pure = (dq.def & bA) && !(dq.use & bA);
    }
    return false;
}

// What `q` may write in memory: 0 = nothing, 1 = something unknown, 2 = the frame bytes [d, d + sz).
__host__ __device__ __forceinline__ int o2k_mem_write(const IrOp& q, const O2Du& dq, int32_t& d, int32_t& sz) {
    switch (q.op) {
        case IR_MOV_MR64: case IR_MOVSD_MX: sz = 8; break;
        case IR_MOV_MR32: case IR_MOVSS_MX: sz = 4; break;
        case IR_MOV_MR16: sz = 2; break;
        case IR_MOV_MR8:  sz = 1; break;
        case IR_MOV_MI64: sz = 8; break;
        case IR_MOV_MI32: sz = 4; break;
        case IR_MOV_MI16: sz = 2; break;
        case IR_MOV_MI8:  sz = 1; break;
        case IR_REP_MOVSB: case IR_REP_STOSB: case IR_PUSH: case IR_PROF_INC: case IR_VEX:
            return 1;
        default:
            return (dq.prop & (O2P_BAIL | O2P_CALL)) ? 1 : 0;
    }
    const uint8_t base = ir_is_k(q.op) ? q.r2 : q.r1;
    if (base != RBP || ir_has_idx(q) || (q.flags & 0x30u)) return 1;
    d = (int32_t)(uint32_t)q.imm;
    return 2;
}

// The load of register S (general, or XMM when xm) that op i can take as its memory operand: the op
// in front of i that defines S, reached without a label, branch or call, with S unread in between,
// the registers of its address unchanged and no store in between that might hit what it reads.
// `want` = the load opcode asked for (0 with *any = true: whatever defines S, for the caller to judge).
// Returns its index or 0xFFFFFFFF.
__host__ __device__ inline uint32_t o2k_find_load(const IrOp* ops, uint32_t c_s, uint32_t i, uint8_t S, bool xm,
                                                  uint8_t want, uint8_t want2) {
    const uint32_t bS = o2k_bit(xm, S);
    uint32_t dmask = 0u;
    bool wr_any = false; int32_t wlo = 0, whi = 0; bool wr_frame = false;   // frame bytes written in between: [wlo, whi)
    uint32_t k = i;
    for (int steps = 0; k > c_s && steps < 16; steps++) {
        if (ops[k].flags & 1u) return 0xFFFFFFFFu;
        k--;
        const IrOp q = ops[k];
        if (q.op == IR_NOP || q.op == IR_FRAME_KILL) continue;
        if (q.op == IR_CLABEL) return 0xFFFFFFFFu;
        const O2Du dq = o2_du(q);
        if (dq.prop & (O2P_BAIL | O2P_STOP | O2P_BRANCH | O2P_CALL)) return 0xFFFFFFFFu;
        if (dq.def & bS) {
            if (q.op != want && q.op != want2) return 0xFFFFFFFFu;
            if (q.r1 != S) return 0xFFFFFFFFu;
            const bool idx = ir_has_idx(q);
            uint32_t am = O2_G(q.r2) | (idx ? O2_G(ir_idx_reg(q)) : 0u);
            if (!xm) am &= ~bS;   // (`mov S,[S + d]`: with the load gone S still holds the address)
            if (dmask & am) return 0xFFFFFFFFu;
            if (wr_any) return 0xFFFFFFFFu;
            if (wr_frame) {
                if (q.r2 != RBP || idx || (q.flags & 0x30u)) return 0xFFFFFFFFu;
                const int32_t d = (int32_t)(uint32_t)q.imm;
                if (d < whi && wlo < d + 8) return 0xFFFFFFFFu;   // (8: the widest load there is)
            }
            return k;
        }
        if (dq.use & bS) return 0xFFFFFFFFu;
        dmask |= dq.def;
        int32_t d = 0, sz = 0;
        const int w = o2k_mem_write(q, dq, d, sz);
        if (w == 1) wr_any = true;
        else if (w == 2) {
            if (!wr_frame) { wlo = d; whi = d + sz; wr_frame = true; }
            else { if (d < wlo) wlo = d; if (d + sz > whi) whi = d + sz; }
        }
    }
    return 0xFFFFFFFFu;
}

// The flags op i writes are read only through conditions in `ccmask` (bit cc), by readers found in
// the straight run behind it, and are dead wherever that run is left.
__host__ __device__ inline bool o2k_flag_readers(const IrOp* ops, const uint32_t* L, uint32_t n, uint32_t c_e,
                                                 uint32_t i, uint32_t ccmask) {
    uint32_t k = i + 1u;
    for (; k < c_e && k < i + 16u; k++) {
        const IrOp q = ops[k];
        if (!(L[k] & O2_FLAGS)) return true;
        if ((q.flags & 1u) || q.op == IR_CLABEL) return false;
        if (q.op == IR_NOP || q.op == IR_FRAME_KILL) continue;
        const O2Du dq = o2_du(q);
        if (dq.prop & (O2P_BAIL | O2P_MAYFLAGS)) return false;
        if (dq.use & O2_FLAGS) {
            const uint32_t cc = (q.op == IR_JCC || q.op == IR_SETCC) ? q.r1 : (q.op == IR_CMOV64) ? (uint32_t)q.imm : 0xFFu;
            if (cc > 15u || !((ccmask >> cc) & 1u)) return false;
            if (q.op == IR_JCC) { const uint32_t t = (uint32_t)q.imm; if (t >= n || (L[t] & O2_FLAGS)) return false; }
        }
        if (dq.def & O2_FLAGS) return true;
        if (dq.prop & O2P_STOP) {
            if (q.op == IR_JMP) { const uint32_t t = (uint32_t)q.imm; return t < n && !(L[t] & O2_FLAGS); }
            return q.op == IR_RET;
        }
    }
    return k < n && k == c_e && !(L[k] & O2_FLAGS);
}

#define O2K_CC_EQ   ((1u << 4) | (1u << 5))                                  // e, ne
#define O2K_CC_UNS  (O2K_CC_EQ | (1u << 2) | (1u << 3) | (1u << 6) | (1u << 7))   // + b, ae, be, a
#define O2K_CC_SGN  (O2K_CC_EQ | (1u << 12) | (1u << 13) | (1u << 14) | (1u << 15))   // + l, ge, le, g

// The memory-operand op that load D turns into (the address, index and segment prefix are D's).
__host__ __device__ __forceinline__ IrOp o2k_mk_mem(uint8_t op, uint8_t r1, const IrOp& D, uint8_t uflags, bool has_imm, int32_t imm) {
    const int32_t disp = (int32_t)(uint32_t)D.imm;
    return IrOp{op, r1, D.r2, (uint8_t)((uflags & ~0x30u) | (D.flags & 0x30u)), ir_has_idx(D) ? D.aux : 0u,
                has_imm ? ir_k_mk_imm(imm, disp) : (uint64_t)(int64_t)disp};
}

// ---- O2K_MEM / O2K_IMM at op i ----
__host__ __device__ inline bool o2k_fold(IrOp* ops, const uint32_t* L, uint32_t n, uint32_t c_s, uint32_t c_e,
                                         uint32_t i, uint32_t passes2) {
    const IrOp o = ops[i];
    if (o.flags & 0x30u) return false;
    const uint32_t lo = (i + 1u < n) ? L[i + 1u] : O2_ALL;   // live behind op i (no op handled here branches)
    uint8_t kop = 0u, lop = 0u; bool xm = false;
    switch (o.op) {
        // ---- op r1,S: the load of S becomes the second operand ----
        case IR_ADD_RR64: kop = IR_ADD_RM64; lop = IR_MOV_RM64; break;
        case IR_OR_RR64:  kop = IR_OR_RM64;  lop = IR_MOV_RM64; break;
        case IR_AND_RR64: kop = IR_AND_RM64; lop = IR_MOV_RM64; break;
        case IR_SUB_RR64: kop = IR_SUB_RM64; lop = IR_MOV_RM64; break;
        case IR_XOR_RR64: kop = IR_XOR_RM64; lop = IR_MOV_RM64; break;
        case IR_CMP_RR64: kop = IR_CMP_RM64; lop = IR_MOV_RM64; break;
        case IR_TEST_RR64: kop = IR_TEST_RM64; lop = IR_MOV_RM64; break;
        case IR_IMUL_RR64: kop = IR_IMUL_RM64; lop = IR_MOV_RM64; break;
        case IR_ADD_RR32: kop = IR_ADD_RM32; lop = IR_MOV_RM32; break;
        case IR_OR_RR32:  kop = IR_OR_RM32;  lop = IR_MOV_RM32; break;
        case IR_AND_RR32: kop = IR_AND_RM32; lop = IR_MOV_RM32; break;
        case IR_SUB_RR32: kop = IR_SUB_RM32; lop = IR_MOV_RM32; break;
        case IR_XOR_RR32: kop = IR_XOR_RM32; lop = IR_MOV_RM32; break;
        case IR_CMP_RR32: kop = IR_CMP_RM32; lop = IR_MOV_RM32; break;
        case IR_TEST_RR32: kop = IR_TEST_RM32; lop = IR_MOV_RM32; break;
        case IR_IMUL_RR32: kop = IR_IMUL_RM32; lop = IR_MOV_RM32; break;
        case IR_ADDSD: kop = IR_ADDSD_XM; lop = IR_MOVSD_XM; xm = true; break;
        case IR_MULSD: kop = IR_MULSD_XM; lop = IR_MOVSD_XM; xm = true; break;
        case IR_SUBSD: kop = IR_SUBSD_XM; lop = IR_MOVSD_XM; xm = true; break;
        case IR_DIVSD: kop = IR_DIVSD_XM; lop = IR_MOVSD_XM; xm = true; break;
        case IR_ADDSS: kop = IR_ADDSS_XM; lop = IR_MOVSS_XM; xm = true; break;
        case IR_MULSS: kop = IR_MULSS_XM; lop = IR_MOVSS_XM; xm = true; break;
        case IR_SUBSS: kop = IR_SUBSS_XM; lop = IR_MOVSS_XM; xm = true; break;
        case IR_DIVSS: kop = IR_DIVSS_XM; lop = IR_MOVSS_XM; xm = true; break;
        case IR_UCOMISD: kop = IR_UCOMISD_XM; lop = IR_MOVSD_XM; xm = true; break;
        case IR_UCOMISS: kop = IR_UCOMISS_XM; lop = IR_MOVSS_XM; xm = true; break;
        default: break;
    }
    if (kop && (passes2 & O2K_MEM)) {
        const bool is_test = (o.op == IR_TEST_RR64 || o.op == IR_TEST_RR32);
        const bool is_cmp = (o.op == IR_CMP_RR64 || o.op == IR_CMP_RR32);
        if (o.r1 != o.r2 && o.r1 < 16u && o.r2 < 16u && (xm ? (o.r1 < 14u && o.r2 < 14u) : (o.r1 != RSP && o.r1 != RBP))) {
            if (!(lo & o2k_bit(xm, o.r2))) {
                const uint32_t j = o2k_find_load(ops, c_s, i, o.r2, xm, lop, lop);
                if (j != 0xFFFFFFFFu) {
                    ops[i] = o2k_mk_mem(kop, o.r1, ops[j], o.flags, false, 0);
                    ops[j].op = IR_NOP;
                    return true;
                }
            }
            // the first operand of a compare or test comes from memory: `cmp [m],r2`, `test [m],r2`
            if ((is_test || is_cmp) && !(lo & O2_G(o.r1)) && o.r2 != RSP && o.r2 != RBP) {
                const uint32_t j = o2k_find_load(ops, c_s, i, o.r1, false, lop, lop);
                if (j != 0xFFFFFFFFu) {
                    const uint8_t mop = is_test ? kop : (uint8_t)(o.op == IR_CMP_RR64 ? IR_CMP_MR64 : IR_CMP_MR32);
                    ops[i] = o2k_mk_mem(mop, o.r2, ops[j], o.flags, false, 0);
                    ops[j].op = IR_NOP;
                    return true;
                }
            }
        }
    }
    // ---- a loaded value against an immediate: `cmp R,imm`, `test R,R`, `and R,imm` for its flags ----
    if ((passes2 & O2K_MEM) && (o.op == IR_CMP_RI64 || o.op == IR_CMP_RI32 || o.op == IR_AND_RI32 ||
                                ((o.op == IR_TEST_RR64 || o.op == IR_TEST_RR32) && o.r1 == o.r2))) {
        const uint8_t R = o.r1;
        if (R >= 16u || R == RSP || R == RBP || (lo & O2_G(R))) return false;
        const bool w64 = (o.op == IR_CMP_RI64 || o.op == IR_TEST_RR64);
        const bool is_and = (o.op == IR_AND_RI32);
        const bool is_test = (o.op == IR_TEST_RR64 || o.op == IR_TEST_RR32);
        const int64_t v = is_test ? 0 : (w64 ? (int64_t)o.imm : (int64_t)(int32_t)(uint32_t)o.imm);
        if (w64 && !o2_fits32(v)) return false;
        // the definition of R, whatever it is
        uint32_t j = 0xFFFFFFFFu;
        {
            uint32_t k = i;
            for (int steps = 0; k > c_s && steps < 16; steps++) {
                if (ops[k].flags & 1u) break;
                k--;
                if (ops[k].op == IR_NOP || ops[k].op == IR_FRAME_KILL) continue;
                const O2Du dq = o2_du(ops[k]);
                if (dq.def & O2_G(R)) { j = k; break; }
                if ((dq.use & O2_G(R)) || (dq.prop & (O2P_BAIL | O2P_STOP | O2P_BRANCH | O2P_CALL)) || ops[k].op == IR_CLABEL) break;
            }
        }
        if (j == 0xFFFFFFFFu) return false;
        const uint8_t dop = ops[j].op;
        uint8_t mop = 0u; uint32_t ccm = 0xFFFFu;
        if (dop == IR_MOV_RM64 && w64 && !is_and) mop = IR_CMP_MI64;
        else if (dop == IR_MOV_RM32 && !w64) mop = is_and ? IR_TEST_MI32 : IR_CMP_MI32;
        else if (dop == IR_MOVZX_RM8 && !w64) {
            // a zero-extended byte: equal / unsigned conditions agree between the 32-bit and the 8-bit form
            if (v < 0 || v > 255) return false;
            mop = is_and ? IR_TEST_MI8 : IR_CMP_MI8; ccm = (is_and || is_test) ? O2K_CC_EQ : O2K_CC_UNS;
        } else if (dop == IR_MOVZX_RM16 && !w64 && !is_and) {
            if (v < 0 || v > 65535) return false;
            mop = IR_CMP_MI16; ccm = is_test ? O2K_CC_EQ : O2K_CC_UNS;
        } else if ((dop == IR_MOVSX_RM8 || dop == IR_MOVSX_RM16 || dop == IR_MOVSXD_RM) && !is_and) {
            // a sign-extended value: equal / signed conditions agree (the 64-bit compare of a sign-extended
            // value and the narrow compare see the same sign, zero and overflow)
            const int64_t lim = (dop == IR_MOVSX_RM8) ? 128 : (dop == IR_MOVSX_RM16) ? 32768 : 2147483648LL;
            if (v < -lim || v >= lim) return false;
            mop = (dop == IR_MOVSX_RM8) ? IR_CMP_MI8 : (dop == IR_MOVSX_RM16) ? IR_CMP_MI16 : IR_CMP_MI32; ccm = O2K_CC_SGN;
        } else return false;
        if (o2k_find_load(ops, c_s, i, R, false, dop, dop) != j) return false;
        if (ccm != 0xFFFFu && !o2k_flag_readers(ops, L, n, c_e, i, ccm)) return false;
        ops[i] = o2k_mk_mem(mop, 0u, ops[j], o.flags, true, (int32_t)v);
        ops[j].op = IR_NOP;
        return true;
    }
    // ---- `mov R,imm; mov [m],R` ----
    if ((passes2 & O2K_IMM) && (o.op == IR_MOV_MR64 || o.op == IR_MOV_MR32 || o.op == IR_MOV_MR16 || o.op == IR_MOV_MR8)) {
        const uint8_t R = o.r2;
        if (R >= 16u || R == RSP || R == RBP || R == o.r1 || (ir_has_idx(o) && ir_idx_reg(o) == R) || (lo & O2_G(R))) return false;
        uint32_t k = i; uint32_t j = 0xFFFFFFFFu;
        for (int steps = 0; k > c_s && steps < 12; steps++) {
            if (ops[k].flags & 1u) break;
            k--;
            if (ops[k].op == IR_NOP || ops[k].op == IR_FRAME_KILL) continue;
            const O2Du dq = o2_du(ops[k]);
            if (dq.def & O2_G(R)) { j = k; break; }
            if ((dq.use & O2_G(R)) || (dq.prop & (O2P_BAIL | O2P_STOP | O2P_BRANCH | O2P_CALL)) || ops[k].op == IR_CLABEL) break;
        }
        if (j == 0xFFFFFFFFu) return false;
        const IrOp d = ops[j];
        if ((d.op != IR_MOV_RI32 && d.op != IR_MOV_RI64) || d.r1 != R || (d.flags & 0x30u)) return false;
        const uint64_t c = (d.op == IR_MOV_RI32) ? (uint64_t)(uint32_t)d.imm : d.imm;
        if (o.op == IR_MOV_MR64 && !o2_fits32((int64_t)c)) return false;
        // (a zero is loaded with `xor`, which rewrites EFLAGS: nobody may be reading those)
        if ((o2_du(d).def & O2_FLAGS) && (j + 1u >= n || (L[j + 1u] & O2_FLAGS))) return false;
        const uint8_t mop = (o.op == IR_MOV_MR64) ? IR_MOV_MI64 : (o.op == IR_MOV_MR32) ? IR_MOV_MI32 :
                            (o.op == IR_MOV_MR16) ? IR_MOV_MI16 : IR_MOV_MI8;
        const int32_t disp = (int32_t)(uint32_t)o.imm;
        ops[i] = IrOp{mop, 0u, o.r1, o.flags, ir_has_idx(o) ? o.aux : 0u, ir_k_mk_imm((int32_t)(uint32_t)c, disp)};
        ops[j].op = IR_NOP;
        return true;
    }
    return false;
}

// One chunk, forward. L = live-in sets, or supersets of them (see the head of this file for why they
// stay usable). Not inlined: one call per function, and the kernel that hosts opt2_run is compiled
// faster and no worse without this body in it.
__host__ __device__ __attribute__((noinline)) uint32_t o2k_chunk(IrOp* ops, const uint32_t* L, uint32_t n, uint32_t c_s, uint32_t c_e,
                                              uint32_t passes2) {
    uint32_t nchg = 0u;
    for (uint32_t i = c_s; i < c_e; i++) {
        const IrOp o = ops[i];
        if (o.op == IR_NOP) continue;
        const uint32_t lo = (i + 1u < n) ? L[i + 1u] : O2_ALL;
        if (o.op == IR_MOV_RR64 || o.op == IR_MOV_RR32 || o.op == IR_MOVAPS_XX) {
            if ((passes2 & O2K_COPY) && o2k_copy(ops, L, n, c_s, c_e, i, false)) { o2k_copy(ops, L, n, c_s, c_e, i, true); nchg++; continue; }
            // the restore of a saved value
            if ((passes2 & O2K_SWAP) && o.op != IR_MOV_RR32 && !(o.flags & 0x31u)) {
                const bool xm = (o.op == IR_MOVAPS_XX);
                if (o.r1 < 16u && o.r2 < 16u && !(lo & o2k_bit(xm, o.r2)) && o2k_swap(ops, c_s, i, o.r1, o.r2, xm, 0, false)) {
                    o2k_swap(ops, c_s, i, o.r1, o.r2, xm, 0, true); nchg++;
                }
            }
            continue;
        }
        if (passes2 & O2K_SWAP) {
            const bool cg = o2k_commut(o.op), cx = o2k_commut_x(o.op);
            const bool rd2 = (o.op == IR_CMP_RR64 || o.op == IR_CMP_RR32 || o.op == IR_TEST_RR64 || o.op == IR_TEST_RR32 ||
                              o.op == IR_UCOMISD || o.op == IR_UCOMISS ||
                              ((o.op == IR_MOV_MR64 || o.op == IR_MOV_MR32 || o.op == IR_MOV_MR16 || o.op == IR_MOV_MR8) && !ir_has_idx(o)));
            if ((cg || cx || rd2) && o.r1 != o.r2 && o.r1 < 16u && o.r2 < 16u && !(o.flags & 0x31u)) {
                const bool xm = cx || o.op == IR_UCOMISD || o.op == IR_UCOMISS;
                const uint32_t b1 = o2k_bit(xm, o.r1), b2 = o2k_bit(xm, o.r2);
                const int kind = rd2 ? 2 : 1;
                if (!(lo & b2) && (kind == 1 || !(lo & b1))) {
                    if (o2k_swap(ops, c_s, i, o.r1, o.r2, xm, kind, false)) { o2k_swap(ops, c_s, i, o.r1, o.r2, xm, kind, true); nchg++; }
                    else if (o2k_swap(ops, c_s, i, o.r2, o.r1, xm, kind, false)) { o2k_swap(ops, c_s, i, o.r2, o.r1, xm, kind, true); nchg++; }
                }
            }
        }
        if ((passes2 & (O2K_MEM | O2K_IMM)) && o2k_fold(ops, L, n, c_s, c_e, i, passes2)) nchg++;
    }
    return nchg;
}

// Liveness for the sweep. Every question the sweep asks of L is "is this register dead here", so any
// superset of the true live-in sets will do. What L holds on entry is the liveness of an earlier state
// of the function (every stage before this one leaves a liveness there, nearly the final one), so the
// iteration starts from it and only adds what is missing: it ends at a fixed point above the true
// liveness after one or two sweeps, where a start from nothing needs about one sweep per chunk that
// a long-lived register crosses.
template <class SY>
__device__ inline bool o2k_liveness(SY& sy, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ L,
                                    O2Pre* __restrict__ P, uint32_t c_s, uint32_t c_e) {
    for (uint32_t i = c_s; i < c_e; i++) P[i] = o2_pre(ops[i], o2_du(ops[i]), n);
    sy.sync();
    bool again = true;
    uint32_t iters = 0u;
    while (again && iters < 200u) {
        uint32_t my_ch = 0u;
        uint32_t nxt = (c_e < n) ? L[c_e] : O2_ALL;
        for (uint32_t i = c_e; i-- > c_s;) {
            const O2Pre p = P[i];
            uint32_t out = (p.nx & O2_NX_STOP) ? 0u : nxt;
            const uint32_t bt = p.nx & O2_NX_OUT;
            if (bt) out |= (bt == O2_NX_OUT) ? O2_ALL : L[bt - 1u];
            nxt = L[i] | p.use | (out & ~p.def);
            if (nxt != L[i]) { L[i] = nxt; my_ch = 1u; }
        }
        again = sy.any(my_ch != 0u);
        iters++;
    }
    return !again;
}

// The stage: liveness, one sweep. Called once from opt2_run, behind the loop stage. marks_ok: the
// branch-target marks are exact (the loop stage leaves them so).
template <class SY>
__device__ inline void o2k_stage(SY& sy, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ L,
                                 O2Pre* __restrict__ P, uint32_t passes2, uint32_t c_s, uint32_t c_e, bool marks_ok) {
    if (!(passes2 & O2K_ALL)) return;
    if (!marks_ok) o2l_marks(sy, ops, n, c_s, c_e);
    if (!o2k_liveness(sy, ops, n, L, P, c_s, c_e)) return;
    o2k_chunk(ops, L, n, c_s, c_e, passes2);
    sy.sync();
}
