#pragma once
// ============================================================
// opt2, combiner stage ("o2k"): roadmap step 2 of docs/gcc-gap-plan.md.
//
// The code generator evaluates every expression through RAX / RCX and shuffles the results to where
// they are wanted; the stages before this one put locals into registers but leave the shuffles and
// the one-instruction-per-operation shape. This stage runs once, behind the loop stage (a load that
// the loop stage could hoist must still be a load when it looks), as ONE forward sweep per chunk.
// L holds live-in sets or supersets of them (o2k_liveness): the sweep only ever asks "is this
// register dead here". Every rewrite is anchored at an op and, inside a straight run that no jump
// enters (no branch-target mark strictly inside),
//   - changes ops at or in front of the anchor, or
//   - behind the anchor only in one way, which L is told of (o2k_copy lets readers behind the copy
//     read the copy's destination, whose life may get longer by that),
// so L stays a superset of the liveness behind the anchor, at every label and at the start of every
// chunk, which is all the sweep (and the other lanes) read of it. In front of the anchor only its
// EFLAGS bit is read again, and no rewrite makes EFLAGS live anywhere.
// Nothing is inserted: ops are rewritten in place or become IR_NOP (the mark of a NOP stays).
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
//    7 O2K_FRAME_LD  ... but not the load of a frame slot into arithmetic when the target core renames
//                memory (a plain load of a slot stored shortly before is then free, an operand waits for
//                the store): SHA-256 5% fewer cycles with 7% more instructions. Compares and tests take
//                the slot all the same: nothing waits for a predicted branch, and an op less counts
//                (`cmpl $0,slot` in Lua's dispatch loop: 5% of its cycles).
//   11 O2K_IMM   `mov R,imm; mov [m],R` with R dead becomes `mov [m],imm`.
//   12 O2K_ADDR  address arithmetic whose only reader is a memory operand (or an `lea`) goes into it:
//                `add Y,X` / `lea Y,[W + X*s + d]` / `add Y,imm` / `mov Y,W` in front of `[Y + e]`, and
//                `shl X,k` / `mov X,W` / `add X,imm` in front of `[.. + X*s]`.
//   13 O2K_IFC   branch-free conditions beyond the one-op arms of pass 9 (o2k_ifc):
//                `cmp; jcc S; R = ...up to three pure ops...; S:` -> the ops on a scratch register, the
//                compare behind them, one cmov; and the second half of `if (a && b) R = x`, which pass
//                9 has left as `jcc S; ...; cmp; cmovcc R,T; S:` -> T is first made equal to R when the
//                jump would have been taken, the rest runs unconditionally.
//   14 O2K_EXT   extensions: one whose result is only stored narrower goes (`movzwl %r10w,%eax;
//                mov %ax,[m]`); a sign extension of a value that is sign-extended already goes; an
//                extension of a freshly loaded byte / word / dword becomes the load (`movsbq [m],%rax;
//                movzbl %al,%eax` -> `movzbl [m],%eax`).
// A load is never moved across a store, a call or an op this file does not know, except a frame
// load ([rbp + d], no index) across frame stores that do not overlap it. A load through a pointer
// keeps its width (it may be a device register). An access without IR_FL_PLAIN may be volatile: it is
// never run where the source would not run it, and two of them keep their order.
// ============================================================

#define O2K_COPY (1u << 8)
#define O2K_SWAP (1u << 9)
#define O2K_MEM  (1u << 10)
#define O2K_IMM  (1u << 11)
#define O2K_ADDR (1u << 12)
#define O2K_IFC  (1u << 13)
#define O2K_EXT  (1u << 14)
#define O2K_FRAME_LD (1u << 7)   // with a target whose field mem_renaming is set: O2K_MEM does not fold loads of frame slots into arithmetic
#define O2K_ALL  (O2K_COPY | O2K_SWAP | O2K_MEM | O2K_IMM | O2K_ADDR | O2K_IFC | O2K_EXT)
// Longest arm (in ops) that o2k_ifc can run unconditionally; the target table's cmov_max_ops lowers it.
#define O2K_IFC_MAX 4u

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
__host__ __device__ inline bool o2k_copy(IrOp* ops, uint32_t* L, uint32_t n, uint32_t c_s, uint32_t c_e,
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
        uint32_t k = i + 1u, lastu = i;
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
                lastu = k;
            } else if (dq.def & bA) {
                // A gets a new value here without being read: what the copy read dies here. (L may still
                // call A live at this op: it is a superset, and loop inversion moves ops without updating it.)
                dead = true; break;
            } else if (dq.def & bB) b_gone = true;
            if (dq.prop & O2P_BRANCH) { const uint32_t t = (uint32_t)q.imm; if (t >= n || (L[t] & bA)) return false; }
            if (dq.prop & O2P_STOP) { dead = true; break; }
        }
        if (!dead && !(k == c_e && k < n && !(L[k] & bA))) return false;
        // B now lives from the copy to the last reader that was renamed, possibly further than L knows:
        // the sweep goes on trusting L behind this op, so L learns it. (These are ops of this chunk in
        // a straight run, none of them a label or the chunk's first op: no other lane reads the words.)
        if (apply) for (uint32_t x = i + 1u; x <= lastu; x++) L[x] |= bB;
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
    if (ir_is_k_rmw(q.op)) return 1;
    switch (q.op) {
        case IR_MOV_MR64: case IR_MOVSD_MX: sz = 8; break;
        case IR_MOV_MR32: case IR_MOVSS_MX: sz = 4; break;
        case IR_MOV_MR16: sz = 2; break;
        case IR_MOV_MR8:  sz = 1; break;
        case IR_MOV_MI64: sz = 8; break;
        case IR_MOV_MI32: sz = 4; break;
        case IR_MOV_MI16: sz = 2; break;
        case IR_MOV_MI8:  sz = 1; break;
        // known not to write memory although not "pure": loads (a load through a pointer is never
        // removable), the memory-operand ops other than the stores above, divisions (they may trap)
        case IR_MOV_RM64: case IR_MOV_RM32: case IR_MOVSXD_RM: case IR_MOVSX_RM8: case IR_MOVZX_RM8: case IR_MOVSX_RM16: case IR_MOVZX_RM16:
        case IR_MOVSD_XM: case IR_MOVSS_XM: case IR_IDIV64: case IR_DIV64: case IR_IDIV32: case IR_DIV32:
        case IR_NOP: case IR_FRAME_KILL: case IR_CLABEL: case IR_POP:
            return 0;
        default:
            // anything else: nothing if it has no effect besides its register results, else unknown (an
            // op this file has not heard of may be a store)
            return ((dq.prop & O2P_PURE) || (ir_is_k(q.op) && !(dq.prop & O2P_BAIL))) ? 0 : 1;
    }
    const uint8_t base = ir_is_k(q.op) ? q.r2 : q.r1;
    if (base != RBP || ir_has_idx(q) || (q.flags & 0x30u)) return 1;
    d = (int32_t)(uint32_t)q.imm;
    return 2;
}

// Op q reads memory in a way whose order with other such reads counts: through a pointer, and not
// known to be an ordinary access (IR_FL_PLAIN).
__host__ __device__ __forceinline__ bool o2k_ordered_read(const IrOp& q) {
    if ((q.flags & IR_FL_PLAIN) || !ir_is_mem_op(q.op) || q.op == IR_LEA_IDX) return false;
    return q.r2 != RBP || (q.flags & 0x30u) != 0u;
}

// The load of register S (general, or XMM when xm) that op i can take as its memory operand: the op
// in front of i that defines S, reached without a label, branch or call, with S unread in between,
// the registers of its address unchanged and no store in between that might hit what it reads. Two
// reads that may both be volatile do not change places.
// `want` = the load opcode asked for (0 with *any = true: whatever defines S, for the caller to judge).
// Returns its index or 0xFFFFFFFF.
__host__ __device__ inline uint32_t o2k_find_load(const IrOp* ops, uint32_t c_s, uint32_t i, uint8_t S, bool xm,
                                                  uint8_t want, uint8_t want2) {
    const uint32_t bS = o2k_bit(xm, S);
    uint32_t dmask = 0u;
    bool rd_ord = false;                             // an ordered read in between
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
            if (wr_any || (rd_ord && o2k_ordered_read(q))) return 0xFFFFFFFFu;
            if (wr_frame) {
                if (q.r2 != RBP || idx || (q.flags & 0x30u)) return 0xFFFFFFFFu;
                const int32_t d = (int32_t)(uint32_t)q.imm;
                if (d < whi && wlo < d + 8) return 0xFFFFFFFFu;   // (8: the widest load there is)
            }
            return k;
        }
        if (dq.use & bS) return 0xFFFFFFFFu;
        dmask |= dq.def;
        if (o2k_ordered_read(q)) rd_ord = true;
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
    return IrOp{op, r1, D.r2, (uint8_t)((uflags & ~(0x30u | IR_FL_PLAIN)) | (D.flags & (0x30u | IR_FL_PLAIN))), ir_has_idx(D) ? D.aux : 0u,
                has_imm ? ir_k_mk_imm(imm, disp) : (uint64_t)(int64_t)disp};
}

// The op in front of i that defines general register R, reached without a label, branch, call or
// unknown op and with R unread in between; dmask = what the ops in between write. 0xFFFFFFFF: none.
__host__ __device__ inline uint32_t o2k_find_def(const IrOp* ops, uint32_t c_s, uint32_t i, uint8_t R, uint32_t& dmask) {
    const uint32_t bR = O2_G(R);
    dmask = 0u;
    uint32_t k = i;
    for (int steps = 0; k > c_s && steps < 16; steps++) {
        if (ops[k].flags & 1u) return 0xFFFFFFFFu;
        k--;
        const IrOp q = ops[k];
        if (q.op == IR_NOP || q.op == IR_FRAME_KILL) continue;
        if (q.op == IR_CLABEL) return 0xFFFFFFFFu;
        const O2Du dq = o2_du(q);
        if (dq.prop & (O2P_BAIL | O2P_STOP | O2P_BRANCH | O2P_CALL)) return 0xFFFFFFFFu;
        if (dq.def & bR) return k;
        if (dq.use & bR) return 0xFFFFFFFFu;
        dmask |= dq.def;
    }
    return 0xFFFFFFFFu;
}

// ---- O2K_ADDR at op i: a memory op or an `lea` ----
// The op that computes the base (index) register is folded into the operand and removed when op i is
// the only reader of what it computed: nothing reads the register in between, and behind op i it is
// dead or op i has rewritten it. An `add` or `shl` that goes had to leave EFLAGS dead.
__host__ __device__ inline bool o2k_addr(IrOp* ops, const uint32_t* L, uint32_t n, uint32_t c_s, uint32_t i) {
    const IrOp o = ops[i];
    const bool is_lea = (o.op == IR_LEA);
    const bool st_g = (o.op == IR_MOV_MR64 || o.op == IR_MOV_MR32 || o.op == IR_MOV_MR16 || o.op == IR_MOV_MR8);
    const bool st = st_g || o.op == IR_MOVSD_MX || o.op == IR_MOVSS_MX;
    // (only the memory ops whose operand layout this file knows: base in r1 for the stores, in r2 otherwise)
    switch (o.op) {
        case IR_LEA: case IR_LEA_IDX:
        case IR_MOV_RM64: case IR_MOV_RM32: case IR_MOVSXD_RM: case IR_MOVSX_RM8: case IR_MOVZX_RM8: case IR_MOVSX_RM16: case IR_MOVZX_RM16:
        case IR_MOV_MR64: case IR_MOV_MR32: case IR_MOV_MR16: case IR_MOV_MR8:
        case IR_MOVSD_XM: case IR_MOVSD_MX: case IR_MOVSS_XM: case IR_MOVSS_MX:
            break;
        default:
            if (!ir_is_k(o.op)) return false;
            break;
    }
    // the general register op i names besides its address (0xFF: none)
    const uint8_t other = st_g ? o.r2 : (ir_k_r1_gpr(o.op) ? o.r1 : (uint8_t)0xFFu);
    uint8_t base = st ? o.r1 : o.r2;
    bool idx = !is_lea && ir_has_idx(o);
    uint8_t X = idx ? ir_idx_reg(o) : (uint8_t)0xFFu, sc = idx ? ir_idx_scale(o) : (uint8_t)0u;
    int64_t disp = (int64_t)(int32_t)(uint32_t)o.imm;
    const uint32_t lo = (i + 1u < n) ? L[i + 1u] : O2_ALL;
    const uint32_t udef = o2_du(o).def;
    bool chg = false;
    for (int rep = 0; rep < 4; rep++) {
        bool step = false;
        if (base < 16u && base != RSP && base != RBP && base != other && !(idx && X == base) &&
            (!(lo & O2_G(base)) || (udef & O2_G(base)))) {
            uint32_t dm = 0u;
            const uint32_t j = o2k_find_def(ops, c_s, i, base, dm);
            if (j != 0xFFFFFFFFu && !(ops[j].flags & 0x30u) && ops[j].r1 == base) {
                const IrOp d = ops[j];
                const bool fl_dead = (j + 1u < n) && !(L[j + 1u] & O2_FLAGS);
                const int64_t dd = (int64_t)(int32_t)(uint32_t)d.imm;
                if (d.op == IR_ADD_RR64 && d.r2 != base && d.r2 != RSP && d.r2 < 16u && !idx && fl_dead && !(dm & O2_G(d.r2))) {
                    X = d.r2; sc = 0u; idx = true; step = true;
                } else if (d.op == IR_LEA && d.r2 < 16u && !(dm & O2_G(d.r2)) && o2_fits32(disp + dd)) {
                    base = d.r2; disp += dd; step = true;
                } else if (d.op == IR_LEA_IDX && ir_has_idx(d) && !idx && d.r2 < 16u &&
                           !(dm & (O2_G(d.r2) | O2_G(ir_idx_reg(d)))) && o2_fits32(disp + dd)) {
                    base = d.r2; X = ir_idx_reg(d); sc = ir_idx_scale(d); idx = true; disp += dd; step = true;
                } else if ((d.op == IR_ADD_RI64 || d.op == IR_SUB_RI64) && fl_dead) {
                    const int64_t v = (int64_t)d.imm, nd = (d.op == IR_ADD_RI64) ? disp + v : disp - v;
                    if (o2_fits32(v) && o2_fits32(nd)) { disp = nd; step = true; }
                } else if (d.op == IR_MOV_RR64 && d.r2 < 16u && d.r2 != base && !(dm & O2_G(d.r2))) {
                    base = d.r2; step = true;
                }
                if (step) ops[j].op = IR_NOP;
            }
        }
        if (!step && idx && X < 16u && X != base && X != other && (!(lo & O2_G(X)) || (udef & O2_G(X)))) {
            uint32_t dm = 0u;
            const uint32_t j = o2k_find_def(ops, c_s, i, X, dm);
            if (j != 0xFFFFFFFFu && !(ops[j].flags & 0x30u) && ops[j].r1 == X) {
                const IrOp d = ops[j];
                const bool fl_dead = (j + 1u < n) && !(L[j + 1u] & O2_FLAGS);
                const int64_t dd = (int64_t)(int32_t)(uint32_t)d.imm;
                if (d.op == IR_SHL_I64 && (d.r2 & 63u) != 0u && (uint32_t)(d.r2 & 63u) + sc <= 3u && fl_dead) {
                    sc = (uint8_t)(sc + (d.r2 & 63u)); step = true;
                } else if (d.op == IR_MOV_RR64 && d.r2 < 16u && d.r2 != RSP && d.r2 != X && !(dm & O2_G(d.r2))) {
                    X = d.r2; step = true;
                } else if (d.op == IR_LEA && d.r2 < 16u && d.r2 != RSP && !(dm & O2_G(d.r2)) && o2_fits32(disp + dd * (1ll << sc))) {
                    X = d.r2; disp += dd * (1ll << sc); step = true;
                } else if ((d.op == IR_ADD_RI64 || d.op == IR_SUB_RI64) && fl_dead && o2_fits32((int64_t)d.imm)) {
                    const int64_t v = (int64_t)d.imm * (1ll << sc), nd = (d.op == IR_ADD_RI64) ? disp + v : disp - v;
                    if (o2_fits32(nd)) { disp = nd; step = true; }
                }
                if (step) ops[j].op = IR_NOP;
            }
        }
        if (!step) break;
        chg = true;
    }
    if (!chg) return false;
    IrOp u = o;
    if (st) u.r1 = base; else u.r2 = base;
    if (is_lea) {
        // (the note about the frame object in an lea's aux described the old operand)
        if (idx) { u.op = IR_LEA_IDX; u.aux = ir_mk_idx(X, sc); } else u.aux = 0u;
    } else if (idx) u.aux = ir_mk_idx(X, sc);
    u.imm = ir_set_disp(u, disp);
    ops[i] = u;
    return true;
}

// Width in bytes that a register-to-register extension (or move) keeps of its source; 0: not one.
__host__ __device__ __forceinline__ uint32_t o2k_ext_w(uint8_t op) {
    switch (op) {
        case IR_MOVZX_RR8: case IR_MOVSX_RR8: return 1u;
        case IR_MOVZX_RR16: case IR_MOVSX_RR16: return 2u;
        case IR_MOV_RR32: case IR_MOVSXD_RR: return 4u;
        case IR_MOV_RR64: return 8u;
        default: return 0u;
    }
}
// ---- O2K_EXT at op i ----
__host__ __device__ inline bool o2k_ext(IrOp* ops, const uint32_t* L, uint32_t n, uint32_t c_s, uint32_t i) {
    const IrOp o = ops[i];
    if (o.flags & 0x30u) return false;
    const uint32_t lo = (i + 1u < n) ? L[i + 1u] : O2_ALL;
    // -- a narrow store of an extended value --
    const uint32_t sw = (o.op == IR_MOV_MR8) ? 1u : (o.op == IR_MOV_MR16) ? 2u : (o.op == IR_MOV_MR32) ? 4u : (o.op == IR_MOV_MR64) ? 8u : 0u;
    if (sw) {
        const uint8_t V = o.r2;
        if (V >= 16u || V == RSP || V == RBP || V == o.r1 || (ir_has_idx(o) && ir_idx_reg(o) == V) || (lo & O2_G(V))) return false;
        uint32_t dm = 0u;
        const uint32_t j = o2k_find_def(ops, c_s, i, V, dm);
        if (j == 0xFFFFFFFFu) return false;
        const IrOp d = ops[j];
        const uint32_t w = o2k_ext_w(d.op);
        if (w < sw || d.r1 != V || d.r2 >= 16u || d.r2 == RSP || (d.flags & 0x30u) || (dm & O2_G(d.r2))) return false;
        ops[i].r2 = d.r2;
        ops[j].op = IR_NOP;
        return true;
    }
    const uint32_t uw = o2k_ext_w(o.op);
    if (!uw || uw == 8u || o.r1 >= 16u || o.r2 >= 16u || o.r1 == RSP || o.r2 == RSP) return false;
    const bool usx = (o.op == IR_MOVSX_RR8 || o.op == IR_MOVSX_RR16 || o.op == IR_MOVSXD_RR);
    const uint8_t S = o.r2;
    // the op that last wrote S (S may have been read since: rd; dm = what was written in between)
    uint32_t j = 0xFFFFFFFFu, dm = 0u;
    bool rd = false;
    {
        uint32_t k = i;
        for (int steps = 0; k > c_s && steps < 12; steps++) {
            if (ops[k].flags & 1u) break;
            k--;
            if (ops[k].op == IR_NOP || ops[k].op == IR_FRAME_KILL) continue;
            if (ops[k].op == IR_CLABEL) break;
            const O2Du dq = o2_du(ops[k]);
            if (dq.prop & (O2P_BAIL | O2P_STOP | O2P_BRANCH | O2P_CALL)) break;
            if (dq.def & O2_G(S)) { j = k; break; }
            if (dq.use & O2_G(S)) rd = true;
            dm |= dq.def;
        }
    }
    if (j == 0xFFFFFFFFu) return false;
    const IrOp d = ops[j];
    if (d.r1 != S && d.op != IR_SETCC) return false;
    // -- in place, and S is extended that way already --
    if (o.r1 == S) {
        // dsx / dzx: S is the sign / zero extension of its low dw bytes (a zero-extended value narrower
        // than the sign extension asked for is non-negative: sign-extended as well)
        uint32_t dw = 0u; bool dsx = false, dzx = false;
        switch (d.op) {
            case IR_MOVSX_RM8: case IR_MOVSX_RR8: dw = 1u; dsx = true; break;
            case IR_MOVSX_RM16: case IR_MOVSX_RR16: dw = 2u; dsx = true; break;
            case IR_MOVSXD_RM: case IR_MOVSXD_RR: dw = 4u; dsx = true; break;
            case IR_MOVZX_RM8: case IR_MOVZX_RR8: dw = 1u; dzx = true; break;
            case IR_MOVZX_RM16: case IR_MOVZX_RR16: dw = 2u; dzx = true; break;
            default: break;
        }
        if (d.op == IR_SETCC && d.r2 == S) { dw = 1u; dzx = true; }
        if (dw && ((usx && ((dsx && dw <= uw) || (dzx && dw < uw))) || (!usx && dzx && dw <= uw))) { ops[i].op = IR_NOP; return true; }
    }
    // -- S was loaded just for this: the load extends the way op i asks --
    if ((o.r1 == S || !(lo & O2_G(S))) && d.r1 == S) {
        uint8_t nl = 0u;
        const bool l8 = (d.op == IR_MOVSX_RM8 || d.op == IR_MOVZX_RM8), l16 = (d.op == IR_MOVSX_RM16 || d.op == IR_MOVZX_RM16);
        const bool l32 = (d.op == IR_MOVSXD_RM || d.op == IR_MOV_RM32);
        if (uw == 1u && l8) nl = usx ? IR_MOVSX_RM8 : IR_MOVZX_RM8;
        else if (uw == 2u && l16) nl = usx ? IR_MOVSX_RM16 : IR_MOVZX_RM16;
        else if (uw == 4u && l32) nl = usx ? IR_MOVSXD_RM : IR_MOV_RM32;
        else if (uw == 2u && l8) nl = (d.op == IR_MOVZX_RM8) ? IR_MOVZX_RM8 : (usx ? IR_MOVSX_RM8 : (uint8_t)0u);   // (zero-extending a sign-extended byte to 16 bits is neither)
        else if (uw == 4u && (l8 || l16)) nl = (d.op == IR_MOVZX_RM8 || d.op == IR_MOVZX_RM16) ? d.op : (usx ? d.op : (uint8_t)0u);
        if (nl && o2k_find_load(ops, c_s, i, S, false, d.op, d.op) == j) {
            IrOp u = d; u.op = nl; u.r1 = o.r1; u.flags = (uint8_t)((o.flags & ~(0x30u | IR_FL_PLAIN)) | (d.flags & (0x30u | IR_FL_PLAIN)));
            ops[i] = u;
            ops[j].op = IR_NOP;
            return true;
        }
    }
    // -- S is itself an extension (or copy) of W that keeps the bytes op i looks at: op i reads W --
    if (d.r1 == S && o2k_ext_w(d.op) >= uw && d.r2 < 16u && d.r2 != RSP && d.r2 != S && !(d.flags & 0x30u) && !(dm & O2_G(d.r2))) {
        ops[i].r2 = d.r2;
        if (!rd && (o.r1 == S || !(lo & O2_G(S)))) ops[j].op = IR_NOP;   // and nothing else wanted S
        return true;
    }
    return false;
}

// A load of a frame slot by a fixed displacement (what the core's memory renaming covers).
__host__ __device__ __forceinline__ bool o2k_frame_load(const IrOp& d) { return d.r2 == RBP && !ir_has_idx(d) && (d.flags & 0x30u) == 0u; }

// ---- O2K_MEM / O2K_IMM at op i ----
__host__ __device__ inline bool o2k_fold(IrOp* ops, const uint32_t* L, uint32_t n, uint32_t c_s, uint32_t c_e,
                                         uint32_t i, uint32_t passes2, bool frame_ren) {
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
                if (j != 0xFFFFFFFFu && !(frame_ren && !is_test && !is_cmp && o2k_frame_load(ops[j]))) {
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
    // ---- `mov R,[m]; op R,x; mov [m],R` and `op R,[m]; mov [m],R` -> `op [m],x` / `op [m],R` ----
    // R and EFLAGS dead behind the store, both accesses ordinary ones (IR_FL_PLAIN), nothing in between.
    // (Not for frame slots: those are forwarded at rename as separate loads and stores.) A counter in
    // memory (`hist[x]++`): 4 cycles a step instead of 6.5 on Zen 4.
    if ((passes2 & O2K_MEM) && (o.op == IR_MOV_MR64 || o.op == IR_MOV_MR32) && o.r1 != RBP && o.r1 != RSP && (o.flags & 0x33u) == IR_FL_PLAIN &&
        o.r2 < 16u && o.r2 != RSP && o.r2 != RBP && o.r2 != o.r1 && !(ir_has_idx(o) && ir_idx_reg(o) == o.r2) && !(lo & (O2_G(o.r2) | O2_FLAGS))) {
        const uint8_t R = o.r2;
        const bool w64 = (o.op == IR_MOV_MR64);
        auto prev = [&](uint32_t k) -> uint32_t {
            while (k > c_s) {
                if (ops[k].flags & 1u) return 0xFFFFFFFFu;
                k--;
                if (ops[k].op != IR_NOP && ops[k].op != IR_FRAME_KILL) return k;
            }
            return 0xFFFFFFFFu;
        };
        auto same = [&](const IrOp& q) {
            return q.r1 == R && q.r2 == o.r1 && (q.flags & 0x32u) == IR_FL_PLAIN && (int32_t)(uint32_t)q.imm == (int32_t)(uint32_t)o.imm &&
                   ir_has_idx(q) == ir_has_idx(o) && (!ir_has_idx(o) || q.aux == o.aux);
        };
        const uint32_t a = prev(i);
        if (a != 0xFFFFFFFFu && ops[a].r1 == R) {
            const IrOp q = ops[a];
            int which = -1; bool ri = false, rm = false, q64 = false;   // which: add or and sub xor, as in the enumeration
            switch (q.op) {
                case IR_ADD_RR64: q64 = true; which = 0; break;  case IR_ADD_RR32: which = 0; break;
                case IR_OR_RR64:  q64 = true; which = 1; break;  case IR_OR_RR32:  which = 1; break;
                case IR_AND_RR64: q64 = true; which = 2; break;  case IR_AND_RR32: which = 2; break;
                case IR_SUB_RR64: q64 = true; which = 3; break;  case IR_SUB_RR32: which = 3; break;
                case IR_XOR_RR64: q64 = true; which = 4; break;  case IR_XOR_RR32: which = 4; break;
                case IR_ADD_RI64: q64 = true; ri = true; which = 0; break;  case IR_ADD_RI32: ri = true; which = 0; break;
                case IR_OR_RI64:  q64 = true; ri = true; which = 1; break;  case IR_OR_RI32:  ri = true; which = 1; break;
                case IR_AND_RI64: q64 = true; ri = true; which = 2; break;  case IR_AND_RI32: ri = true; which = 2; break;
                case IR_SUB_RI64: q64 = true; ri = true; which = 3; break;  case IR_SUB_RI32: ri = true; which = 3; break;
                case IR_XOR_RI64: q64 = true; ri = true; which = 4; break;  case IR_XOR_RI32: ri = true; which = 4; break;
                case IR_ADD_RM64: q64 = true; rm = true; which = 0; break;  case IR_ADD_RM32: rm = true; which = 0; break;
                case IR_OR_RM64:  q64 = true; rm = true; which = 1; break;  case IR_OR_RM32:  rm = true; which = 1; break;
                case IR_AND_RM64: q64 = true; rm = true; which = 2; break;  case IR_AND_RM32: rm = true; which = 2; break;
                case IR_XOR_RM64: q64 = true; rm = true; which = 4; break;  case IR_XOR_RM32: rm = true; which = 4; break;
                default: break;
            }
            // `mov Q,[m]; lea R,[Q + imm]; mov [m],R`, Q dead behind the store as well
            if (w64 && q.op == IR_LEA && !(q.flags & 0x30u) && q.r2 < 16u && q.r2 != R && q.r2 != RSP && q.r2 != RBP && !(lo & O2_G(q.r2))) {
                const uint32_t b = prev(a);
                IrOp ld = (b != 0xFFFFFFFFu) ? ops[b] : o;
                const bool okq = ld.op == IR_MOV_RM64 && ld.r1 == q.r2;
                ld.r1 = R;
                if (okq && same(ld) && o.r1 != q.r2 && !(ir_has_idx(o) && ir_idx_reg(o) == q.r2)) {
                    ops[i] = IrOp{IR_ADD_MI64, 0u, o.r1, o.flags, ir_has_idx(o) ? o.aux : 0u, ir_k_mk_imm((int32_t)(uint32_t)q.imm, (int32_t)(uint32_t)o.imm)};
                    ops[a].op = IR_NOP; ops[b].op = IR_NOP;
                    return true;
                }
            }
            // (a 64-bit operation in front of a 32-bit store: the low half is the same)
            const uint8_t mr = (uint8_t)((w64 ? IR_ADD_MR64 : IR_ADD_MR32) + which), mi = (uint8_t)((w64 ? IR_ADD_MI64 : IR_ADD_MI32) + which);
            if (which >= 0 && rm && q64 == w64 && same(q)) {
                ops[i] = IrOp{mr, R, o.r1, o.flags, ir_has_idx(o) ? o.aux : 0u, (uint64_t)(int64_t)(int32_t)(uint32_t)o.imm};
                ops[a].op = IR_NOP;
                return true;
            }
            if (which >= 0 && !rm && (q64 || !w64) && !(q.flags & 0x30u) && (ri || (q.r2 != R && q.r2 != RSP && q.r2 != RBP))) {
                const uint32_t b = prev(a);
                if (b != 0xFFFFFFFFu && ops[b].op == (w64 ? IR_MOV_RM64 : IR_MOV_RM32) && same(ops[b]) && (!ri || !w64 || o2_fits32((int64_t)q.imm))) {
                    if (ri) ops[i] = IrOp{mi, 0u, o.r1, o.flags, ir_has_idx(o) ? o.aux : 0u, ir_k_mk_imm((int32_t)(uint32_t)q.imm, (int32_t)(uint32_t)o.imm)};
                    else    ops[i] = IrOp{mr, q.r2, o.r1, o.flags, ir_has_idx(o) ? o.aux : 0u, (uint64_t)(int64_t)(int32_t)(uint32_t)o.imm};
                    ops[a].op = IR_NOP; ops[b].op = IR_NOP;
                    return true;
                }
            }
        }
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

// A compare: writes EFLAGS and nothing else, reads registers and possibly memory.
__host__ __device__ __forceinline__ bool o2k_is_cmp(uint8_t op) {
    switch (op) {
        case IR_CMP_RR64: case IR_CMP_RR32: case IR_CMP_RI64: case IR_CMP_RI32: case IR_TEST_RR64: case IR_TEST_RR32:
        case IR_UCOMISD: case IR_UCOMISS:
        case IR_CMP_RM64: case IR_CMP_RM32: case IR_TEST_RM64: case IR_TEST_RM32: case IR_CMP_MR64: case IR_CMP_MR32:
        case IR_UCOMISD_XM: case IR_UCOMISS_XM:
        case IR_CMP_MI64: case IR_CMP_MI32: case IR_CMP_MI16: case IR_CMP_MI8: case IR_TEST_MI32: case IR_TEST_MI8:
            return true;
        default: return false;
    }
}
// The address and width (bytes) op q reads from memory, as (base, index aux, displacement); false: reads none
// this file knows about.
__host__ __device__ __forceinline__ bool o2k_mem_read(const IrOp& q, uint8_t& base, uint32_t& ix, int32_t& disp, int32_t& w) {
    switch (q.op) {
        case IR_MOV_RM64: case IR_MOVSD_XM: case IR_ADD_RM64: case IR_OR_RM64: case IR_AND_RM64: case IR_SUB_RM64: case IR_XOR_RM64:
        case IR_CMP_RM64: case IR_TEST_RM64: case IR_IMUL_RM64: case IR_CMP_MR64: case IR_CMP_MI64:
        case IR_ADDSD_XM: case IR_MULSD_XM: case IR_SUBSD_XM: case IR_DIVSD_XM: case IR_UCOMISD_XM:
            w = 8; break;
        case IR_MOV_RM32: case IR_MOVSXD_RM: case IR_MOVSS_XM: case IR_ADD_RM32: case IR_OR_RM32: case IR_AND_RM32: case IR_SUB_RM32:
        case IR_XOR_RM32: case IR_CMP_RM32: case IR_TEST_RM32: case IR_IMUL_RM32: case IR_CMP_MR32: case IR_CMP_MI32: case IR_TEST_MI32:
        case IR_ADDSS_XM: case IR_MULSS_XM: case IR_SUBSS_XM: case IR_DIVSS_XM: case IR_UCOMISS_XM:
            w = 4; break;
        case IR_MOVSX_RM16: case IR_MOVZX_RM16: case IR_CMP_MI16: w = 2; break;
        case IR_MOVSX_RM8: case IR_MOVZX_RM8: case IR_CMP_MI8: case IR_TEST_MI8: w = 1; break;
        default: return false;
    }
    if (q.flags & 0x30u) return false;
    base = q.r2; ix = ir_has_idx(q) ? q.aux : 0u; disp = (int32_t)(uint32_t)q.imm;
    return true;
}
// Op q (a memory read that the caller wants to run unconditionally at `at`) cannot fault there: an op
// in the straight run in front of `at` reads the same address at least as wide, with no write to
// the address registers in between. (A frame load needs no such witness: the caller knows.)
__host__ __device__ inline bool o2k_read_before(const IrOp* ops, uint32_t c_s, uint32_t at, const IrOp& q) {
    uint8_t b = 0, b2 = 0; uint32_t ix = 0, ix2 = 0; int32_t d = 0, d2 = 0, w = 0, w2 = 0;
    if (!o2k_mem_read(q, b, ix, d, w)) return false;
    const uint32_t am = O2_G(b) | (ix ? O2_G((uint8_t)(ix & 15u)) : 0u);
    uint32_t k = at;
    for (int steps = 0; k > c_s && steps < 8; steps++) {
        if (ops[k].flags & 1u) return false;
        k--;
        const IrOp p = ops[k];
        if (p.op == IR_NOP || p.op == IR_FRAME_KILL) continue;
        if (p.op == IR_CLABEL) return false;
        const O2Du dp = o2_du(p);
        if (dp.prop & (O2P_BAIL | O2P_STOP | O2P_BRANCH | O2P_CALL)) return false;
        if (o2k_mem_read(p, b2, ix2, d2, w2) && b2 == b && ix2 == ix && d2 == d && w2 >= w) return true;
        if (dp.def & am) return false;
    }
    return false;
}

// ---- O2K_IFC at op i, a conditional jump forward over a short arm ----
// Returns the index of the last op of the rewritten region, or 0 when nothing was done.
__host__ __device__ inline uint32_t o2k_ifc(IrOp* ops, const uint32_t* L, uint32_t n, uint32_t c_s, uint32_t c_e, uint32_t i, uint32_t kmax) {
    const IrOp jc = ops[i];
    if (jc.r1 > 15u || (jc.flags & 0x70u)) return 0u;   // (0x40: measured to go one way nearly always)
    const uint32_t tA = (uint32_t)jc.imm;
    if (tA <= i + 1u || tA > c_e || tA >= n || tA - i > 14u) return 0u;
    const uint32_t lt = L[tA];
    // the arm
    uint32_t ai[O2K_IFC_MAX + 1u]; uint32_t k = 0u, nslots = 0u;
    uint32_t defs = 0u, uses = 0u;
    bool fl_def = false, fl_use_last = false;
    for (uint32_t x = i + 1u; x < tA; x++) {
        const IrOp q = ops[x];
        if ((q.flags & 1u) || q.op == IR_CLABEL) return 0u;
        if (q.op == IR_FRAME_KILL) continue;
        nslots++;
        if (q.op == IR_NOP) continue;
        if (k > O2K_IFC_MAX || (q.flags & 0x30u)) return 0u;
        const O2Du dq = o2_du(q);
        if (dq.prop & (O2P_BAIL | O2P_STOP | O2P_BRANCH | O2P_CALL | O2P_STACK | O2P_MAYFLAGS)) return 0u;
        fl_use_last = (dq.use & O2_FLAGS) != 0u;
        if (fl_use_last && !fl_def) return 0u;           // reads the flags the jump reads
        if (dq.def & O2_FLAGS) fl_def = true;
        defs |= dq.def; uses |= dq.use;
        ai[k++] = x;
    }
    if (k == 0u || k > kmax) return 0u;
    if (defs & O2_XMM_ALL & lt) return 0u;
    if (lt & O2_FLAGS) return 0u;                         // (the flags behind the arm differ by path)
    const IrOp last = ops[ai[k - 1u]];
    IrOp nw[O2K_IFC_MAX + 3u]; uint32_t m = 0u;
    uint32_t first = i;                                   // first slot of the region
    // ---- the second half of an `&&`: the arm ends in a cmov on a compare of its own ----
    if (last.op == IR_CMOV64 && fl_use_last && k >= 2u) {
        const uint8_t R = last.r1, T = last.r2;
        if (R >= 16u || T >= 16u || R == T || R == RSP || R == RBP || T == RSP || T == RBP) return 0u;
        if ((defs & 0xFFFFu & ~O2_G(R) & lt) != 0u) return 0u;   // everything but R dies with the arm
        // the ops in front of the cmov: at most one writes T, flag-neutral and movable to the front; none writes R
        uint32_t bt = 0xFFFFFFFFu, before = 0u;
        for (uint32_t a = 0; a + 1u < k; a++) {
            const IrOp q = ops[ai[a]];
            const O2Du dq = o2_du(q);
            if (dq.def & O2_G(R)) return 0u;
            if (dq.use & O2_FLAGS) return 0u;
            if (dq.def & O2_G(T)) {
                if (bt != 0xFFFFFFFFu || dq.def != O2_G(T) || !(dq.prop & O2P_PURE) || (dq.use & (before | O2_G(T)))) return 0u;
                bt = a;
            } else {
                if (bt != 0xFFFFFFFFu && (dq.use & O2_G(T))) return 0u;
                if (bt == 0xFFFFFFFFu && (dq.use & O2_G(T))) { /* reads the old T: fine, T is only rewritten behind it if bt comes later */ }
                // must be safe to run when the jump would have skipped it
                if (!(dq.prop & O2P_PURE) && !(o2k_is_cmp(q.op) || q.op == IR_MOV_RM64 || q.op == IR_MOV_RM32 || q.op == IR_MOVSXD_RM ||
                                               q.op == IR_MOVZX_RM8 || q.op == IR_MOVSX_RM8 || q.op == IR_MOVZX_RM16 || q.op == IR_MOVSX_RM16)) return 0u;
                if (!(dq.prop & O2P_PURE)) {
                    uint8_t b = 0; uint32_t ix = 0; int32_t d = 0, w = 0;
                    const bool rd = o2k_mem_read(q, b, ix, d, w);
                    // (one read more than the source has when the first condition fails: not of something volatile)
                    if (rd && o2k_ordered_read(q)) return 0u;
                    if (rd && !o2k_read_before(ops, c_s, i, q)) return 0u;
                    if (!rd && !o2k_is_cmp(q.op)) return 0u;
                    if (rd && (before & (O2_G(b) | (ix ? O2_G((uint8_t)(ix & 15u)) : 0u)))) return 0u;   // (its address is made in the arm)
                }
            }
            before |= dq.def;
        }
        // an op in front of bt that reads T reads the value T had before the arm: it must stay in front of nothing
        if (bt != 0xFFFFFFFFu) for (uint32_t a = 0; a < bt; a++) if (o2_du(ops[ai[a]]).use & O2_G(T)) return 0u;
        uint8_t T2 = T;
        if (bt == 0xFFFFFFFFu) {
            // T is made in front of the jump and may be wanted afterwards: a scratch register takes its part
            if (nslots < k + 1u) return 0u;                  // (one op more than the jump and the arm had: needs a dead slot)
            const uint8_t cand[9] = {R11, R10, R9, R8, RDI, RSI, RDX, RCX, RAX};
            T2 = 0xFFu;
            for (int c = 0; c < 9; c++) if (!((lt | defs | uses | O2_G(R) | O2_G(T)) & O2_G(cand[c]))) { T2 = cand[c]; break; }
            if (T2 == 0xFFu) return 0u;
            nw[m++] = IrOp{IR_MOV_RR64, T2, T, 0, 0u, 0ull};
        } else {
            nw[m++] = ops[ai[bt]];
        }
        nw[m++] = IrOp{IR_CMOV64, T2, R, 0, 0u, (uint64_t)jc.r1};
        for (uint32_t a = 0; a + 1u < k; a++) if (a != bt) nw[m++] = ops[ai[a]];
        nw[m++] = IrOp{IR_CMOV64, R, T2, 0, 0u, last.imm};
    } else {
        // ---- `cmp; jcc S; R = <pure ops>; S:` ----
        if (k > kmax - 1u || (jc.flags & 1u)) return 0u;
        uint32_t ci = i; bool okc = false;
        while (ci > c_s) {
            ci--;
            if (ops[ci].op == IR_NOP || ops[ci].op == IR_FRAME_KILL) { if (ops[ci].flags & 1u) break; continue; }
            okc = o2k_is_cmp(ops[ci].op) && !(ops[ci].flags & 0x30u);
            break;
        }
        if (!okc) return 0u;
        const IrOp cmp = ops[ci];
        const O2Du dc = o2_du(cmp);
        const uint32_t live = defs & 0xFFFFu & lt;
        if (live == 0u || (live & (live - 1u)) != 0u) return 0u;   // exactly one result
        uint8_t R = 0; while (!((live >> R) & 1u)) R++;
        if (R == RSP || R == RBP) return 0u;
        if (dc.use & defs) return 0u;                     // the compare moves behind the arm
        const uint8_t cand[9] = {R11, R10, R9, R8, RDI, RSI, RDX, RCX, RAX};
        uint8_t T = 0xFFu;
        for (int c = 0; c < 9; c++) if (!((lt | defs | uses | dc.use) & O2_G(cand[c]))) { T = cand[c]; break; }
        if (T == 0xFFu) return 0u;
        bool started = false;
        for (uint32_t a = 0; a < k; a++) {
            const IrOp q = ops[ai[a]];
            const O2Du dq = o2_du(q);
            if (!(dq.prop & O2P_PURE)) return 0u;
            IrOp t = q;
            if ((dq.use | dq.def) & O2_G(R)) {
                if (!started && ((dq.use & O2_G(R)) || !(dq.def & O2_G(R)))) return 0u;   // R's old value is read
                started = true;
                if (!o2k_ren(q, dq, R, T, false, t)) return 0u;
            }
            nw[m++] = t;
        }
        if (!started) return 0u;
        nw[m++] = cmp;
        nw[m++] = IrOp{IR_CMOV64, R, T, 0, 0u, (uint64_t)(jc.r1 ^ 1u)};
        first = ci;
    }
    // write the new ops into the slots of the region, in order; what is left over becomes NOP
    // (the jump's slot, the arm's slots without the frame markers, and for the first form the
    //  compare's slot: one more than the jump and the arm together, which is what both forms need
    //  at most - the scratch copy of the second form was checked above)
    uint32_t w = 0u;
    for (uint32_t x = first; x < tA; x++) {
        const uint8_t keep = (uint8_t)(ops[x].flags & ((x == first) ? 0xC9u : 0x09u));
        if (ops[x].op == IR_FRAME_KILL) continue;
        if (w < m) { IrOp q = nw[w++]; q.flags = (uint8_t)((q.flags & (0x30u | IR_FL_PLAIN)) | keep); ops[x] = q; }
        else { ops[x].op = IR_NOP; }
    }
    return tA - 1u;
}

// One chunk, forward. L = live-in sets, or supersets of them (see the head of this file for why they
// stay usable). Not inlined: one call per function, and the kernel that hosts opt2_run is compiled
// faster and no worse without this body in it.
__host__ __device__ __attribute__((noinline)) uint32_t o2k_chunk(IrOp* ops, uint32_t* L, uint32_t n, uint32_t c_s, uint32_t c_e,
                                              uint32_t passes2, uint32_t tgt) {
    uint32_t nchg = 0u;
    // (the core forwards a store to a plain load of the same frame slot at rename: O2K_FRAME_LD)
    const bool frame_ren = (tgt & O2_TGT_MEM_RENAME) != 0u && (passes2 & O2K_FRAME_LD) != 0u;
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
        if ((passes2 & O2K_EXT) && o2k_ext(ops, L, n, c_s, i)) nchg++;
        if ((passes2 & O2K_ADDR) && o2k_addr(ops, L, n, c_s, i)) nchg++;
        if ((passes2 & (O2K_MEM | O2K_IMM)) && o2k_fold(ops, L, n, c_s, c_e, i, passes2, frame_ren)) {
            nchg++;
            // (the address had two readers, the load and the store: now it has one)
            if ((passes2 & O2K_ADDR) && ir_is_k_rmw(ops[i].op) && o2k_addr(ops, L, n, c_s, i)) nchg++;
        }
    }
    // Short arms without a branch, once the arms have their final shape. (It reads L only at the
    // jump's target, a label, where the sweep above has left it a superset of the liveness.)
    // (cmov_max_ops of the target table: ops of an arm worth a conditional move; 0 and 1 leave only the
    //  one-op arms of pass 9)
    const uint32_t cmov_max = O2_TGT_CMOV(tgt), kmax = (cmov_max < O2K_IFC_MAX) ? cmov_max : O2K_IFC_MAX;
    if ((passes2 & O2K_IFC) && kmax >= 2u) {
        for (uint32_t i = c_s; i < c_e; i++) {
            if (ops[i].op != IR_JCC) continue;
            const uint32_t e = o2k_ifc(ops, L, n, c_s, c_e, i, kmax);
            if (e) { nchg++; i = e; }
        }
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
                                 O2Pre* __restrict__ P, uint32_t passes2, uint32_t c_s, uint32_t c_e, bool marks_ok, uint32_t tgt) {
    if (!(passes2 & O2K_ALL)) return;
    if (!marks_ok) o2l_marks(sy, ops, n, c_s, c_e);
    if (!o2k_liveness(sy, ops, n, L, P, c_s, c_e)) return;
    o2k_chunk(ops, L, n, c_s, c_e, passes2, tgt);
    sy.sync();
}
