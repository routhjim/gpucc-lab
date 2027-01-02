#pragma once
// ============================================================
// opt2, late folding ("o2f"): what the combiner (gpu_ir_opt2k.cuh) leaves of extensions, constants,
// address arithmetic and register copies. Included behind it by gpu_ir_opt2.cuh. docs/latefold.md.
//
// Three parts:
//   o2f_facts_stage   in front of it. Which registers hold a value that already is zero-extended (from
//                     8, 16 or 32 bits) or sign-extended (from 32)? A forward dataflow problem over the
//                     whole function; an extension of such a register becomes a plain copy, which the
//                     combiner folds into addresses and operands like any other copy.
//   o2f_op            inside its sweep, at every op behind the combiner's own rewrites: the forms below.
//   o2f_stage         behind it: the same sweep once more, on chunk boundaries that lie half a chunk further
//                     up (what straddled a boundary the first time, and what the first sweep uncovered).
//
// The rules of the combiner hold here too: a rewrite is anchored at op i, stays inside a straight run
// that no jump enters, changes only ops at or in front of i (o2f_acc goes through o2k_copy for the
// rest), inserts nothing, and L is a superset of the liveness behind the anchor. In front of the anchor L
// is only good for EFLAGS (a rename there may have lengthened a life): whether a register read further up
// dies in between is found by looking at the ops (O2FSpan) and at L behind i.
//
// Switches: GPUCC_OPT2C, one bit each (upper half of the `tgt` word); all but bit 10 are on.
// ============================================================
#define O2F_FACTS     (1u << 0)    // extensions of values that are extended already
#define O2F_AGAIN     (1u << 1)    // the combiner a second time, on shifted chunk boundaries
#define O2F_RMW       (1u << 2)    // mov R,[m]; op R,x; mov [m],R   ->  op [m],x
#define O2F_LEA       (1u << 3)    // mov D,S; add D,x               ->  lea D,[S + x]    (64 and 32 bits)
#define O2F_ACC       (1u << 4)    // mov D,S; op D,X with X dead    ->  op X,S, and D's readers read X
#define O2F_IMM       (1u << 5)    // a register that holds a constant becomes an immediate; 0 op x; x * 2^k
#define O2F_BZHI      (1u << 6)    // x & ((1 << n) - 1)             ->  bzhi             (BMI2)
#define O2F_CMP8      (1u << 7)    // byte / word loaded for a comparison: cmp [m],r8 / r16
#define O2F_SETJ      (1u << 8)    // setcc R; test R,R; jne         ->  jcc
#define O2F_CNT       (1u << 9)    // the mask of a shift count that the shift applies itself
#define O2F_RMW_FRAME (1u << 10)   // O2F_RMW on frame slots although the core renames them (off)
#define O2F_FWD       (1u << 11)   // mov S,W with W living on          ->  the readers of S read W
#define O2F_EXACT     (1u << 12)   // the second sweep on exact liveness (see o2k_liveness)
#define O2F_FIRST     (1u << 13)   // o2f_op in the first sweep too, not only in the second
#define O2F_FPAGAIN   (1u << 14)   // a floating-point value computed a moment ago: a copy
#define O2F_STFWD     (1u << 15)   // a value read from where it was stored a moment ago: the register
#define O2F_DEFAULT   0xFBFFu
#define O2_TGT_BMI2   0x200u
#define O2_TGT_FOLD(t) ((t) >> 16)

// ---- extended values ----
// The state in front of an op: 4 bits per general register.
//   lo: bits 0-15  upper 32 bits are zero          hi: bits 0-15  only the low 16 bits may be set
//       bits 16-31 bits 63..31 are all equal           bits 16-31 only the low 8 bits may be set
// Transfer function of an op, one word: registers written | r1 << 16 | r2 << 20 | bits r1 gets << 24
// | bits r1 takes over from r2 << 28; O2F_NX_BOTH in the second word: only those r1 had as well.
// O2F_NX_SUM: a 32-bit sum, below 2^31 when its register operands are below 2^16.
// O2F_NX_EDGE: a jump on `cmp r1,imm`. What the comparison says about r1 where the jump is taken (<< 24) and
// where it is not (<< 28); a comparison of low halves, so only for a zero-extended r1, and with
// O2F_NX_SGN (a signed condition) only for one below 2^31. That is what bounds the counter of
// `for (i = 0; i < 64; i++)` in the body, where i + 1 then is no sum that could wrap.
#define O2F_NX_BOTH 0x40000000u
#define O2F_NX_STOP 0x80000000u
#define O2F_NX_EDGE 0x20000000u
#define O2F_NX_SGN  0x10000000u
#define O2F_NX_SUM  0x08000000u
#define O2F_NX_MASK 0x07FFFFFFu     // branch target + 1, or 0
#define O2F_LO(i) S[O2S_W * (i)]
#define O2F_HI(i) S[O2S_W * (i) + 1u]
#define O2F_XF(i) S[O2S_W * (i) + 2u]
#define O2F_NX(i) S[O2S_W * (i) + 3u]
__host__ __device__ __forceinline__ uint32_t o2f_cst(uint64_t v) {
    return v < 256u ? 8u : v < 65536u ? 4u : v < 0x80000000ull ? 3u : v <= 0xFFFFFFFFull ? 1u : v >= 0xFFFFFFFF80000000ull ? 2u : 0u;
}
__host__ __device__ inline uint32_t o2f_xfer(const IrOp& o, uint32_t def, uint32_t& nx) {
    uint32_t r1 = o.r1 & 15u, r2 = o.r2 & 15u, gen = 0u, cp = 0u;
    switch (o.op) {
        case IR_MOV_RR64: cp = 15u; break;
        case IR_MOV_RR32: gen = 1u; cp = 12u; break;
        case IR_MOVSXD_RR: gen = 2u; cp = 12u; break;
        case IR_MOVZX_RR8: case IR_MOVZX_RM8: gen = 8u; break;
        case IR_MOVZX_RR16: gen = 4u; cp = 8u; break;
        case IR_MOVZX_RM16: gen = 4u; break;
        case IR_MOVSX_RR8: case IR_MOVSX_RR16: case IR_MOVSX_RM8: case IR_MOVSX_RM16: case IR_MOVSXD_RM: gen = 2u; break;
        case IR_MOV_RI32: gen = o2f_cst((uint32_t)o.imm); break;
        case IR_MOV_RI64: gen = o2f_cst(o.imm); break;
        case IR_SETCC: r1 = r2; gen = 8u; break;
        case IR_POPCNT32: case IR_POPCNT64: gen = 8u; break;
        case IR_CMOV64: case IR_AND_RR64: case IR_OR_RR64: cp = 15u; nx |= O2F_NX_BOTH; break;
        case IR_XOR_RR64: if (r1 == r2) gen = 8u; else { cp = 15u; nx |= O2F_NX_BOTH; } break;
        case IR_SUB_RR64: if (r1 == r2) gen = 8u; break;
        case IR_SUB_RR32: gen = (r1 == r2) ? 8u : 1u; break;
        case IR_OR_RR32: gen = 1u; cp = 12u; nx |= O2F_NX_BOTH; break;
        case IR_XOR_RR32: if (r1 == r2) gen = 8u; else { gen = 1u; cp = 12u; nx |= O2F_NX_BOTH; } break;
        case IR_AND_RI32: gen = o2f_cst((uint32_t)o.imm); cp = 12u; r2 = r1; break;
        case IR_AND_RI64: if ((int64_t)o.imm >= 0) { gen = o2f_cst(o.imm); cp = 12u; r2 = r1; } break;
        case IR_ADD_RI32: case IR_ADD_RI64: gen = (o.op == IR_ADD_RI32) ? 1u : 0u; r2 = r1; if ((uint64_t)o.imm < 0x40000000ull) nx |= O2F_NX_SUM; break;
        case IR_LEA: if (o.r2 != RBP && o.r2 != RSP && (uint64_t)o.imm < 0x40000000ull) nx |= O2F_NX_SUM; break;
        case IR_ADD_RR32: case IR_ADD_RR64: gen = (o.op == IR_ADD_RR32) ? 1u : 0u; nx |= O2F_NX_SUM | O2F_NX_BOTH; break;
        case IR_SHR_I64: {
            const uint32_t k = o.r2 & 63u;
            r2 = r1; cp = k ? 13u : 15u; gen = k >= 56u ? 8u : k >= 48u ? 4u : k >= 33u ? 3u : k == 32u ? 1u : 0u; break;
        }
        case IR_VEX: if (vec_zx32(o.aux)) { const uint32_t k = VX_AUX_INSN(o.aux); gen = (k == VI_VPMOVMSKB && !VX_AUX_L(o.aux)) || k == VI_VPEXTRW ? 4u : k == VI_VMOVMSKPS || k == VI_VMOVMSKPD || k == VI_VPEXTRB ? 8u : 1u; } break;
        default: if (o2k_zx32_def(o)) gen = 1u; break;
    }
    return (def & 0xFFFFu) | (r1 << 16) | (r2 << 20) | (gen << 24) | (cp << 28);
}
__host__ __device__ __forceinline__ uint32_t o2f_get(uint32_t lo, uint32_t hi, uint32_t r) {
    return ((lo >> r) & 1u) | (((lo >> (16u + r)) & 1u) << 1) | (((hi >> r) & 1u) << 2) | (((hi >> (16u + r)) & 1u) << 3);
}
__host__ __device__ __forceinline__ void o2f_step(uint32_t& lo, uint32_t& hi, uint32_t xf, uint32_t nx) {
    const uint32_t r1 = (xf >> 16) & 15u, d = xf & 0xFFFFu, keep = ~(d | (d << 16));
    uint32_t b = o2f_get(lo, hi, (xf >> 20) & 15u);
    if (nx & O2F_NX_BOTH) b &= o2f_get(lo, hi, r1);
    uint32_t f = ((xf >> 24) & 15u) | (b & (xf >> 28));
    if ((nx & O2F_NX_SUM) && (b & 4u)) f |= 3u;
    if (f & 8u) f |= 4u;
    if (f & 4u) f |= 3u;
    lo &= keep; hi &= keep;
    if ((xf >> 24) || (nx & O2F_NX_SUM)) {
        lo |= ((f & 1u) << r1) | (((f >> 1) & 1u) << (16u + r1));
        hi |= (((f >> 2) & 1u) << r1) | (((f >> 3) & 1u) << (16u + r1));
    }
}
// The transfer function of the conditional jump at i.
__host__ __device__ inline uint32_t o2f_edge(const IrOp* ops, uint32_t i, uint32_t& nx) {
    const IrOp o = ops[i];
    if (o.flags & 1u) return 0u;
    uint32_t k = i;
    for (int steps = 0; k > 0u && steps < 8; steps++) { k--; if (ops[k].op != IR_NOP) break; if (ops[k].flags & 1u) return 0u; }
    const IrOp c = ops[k];
    if (c.op != IR_CMP_RI32 || c.r1 >= 16u) return 0u;
    const uint64_t v = (uint32_t)c.imm;
    if (v == 0u || v >= 0x80000000u) return 0u;
    uint32_t t = 0u, f = 0u;
    switch (o.r1) {
        case 2u: t = o2f_cst(v - 1u); break;                       // b
        case 3u: f = o2f_cst(v - 1u); break;                       // ae
        case 6u: t = o2f_cst(v); break;                            // be
        case 7u: f = o2f_cst(v); break;                            // a
        case 4u: t = o2f_cst(v); break;                            // e
        case 5u: f = o2f_cst(v); break;                            // ne
        case 12u: t = o2f_cst(v - 1u); nx |= O2F_NX_SGN; break;    // l
        case 13u: f = o2f_cst(v - 1u); nx |= O2F_NX_SGN; break;    // ge
        case 14u: t = o2f_cst(v); nx |= O2F_NX_SGN; break;         // le
        case 15u: f = o2f_cst(v); nx |= O2F_NX_SGN; break;         // g
        default: return 0u;
    }
    nx |= O2F_NX_EDGE;
    return ((uint32_t)c.r1 << 16) | (t << 24) | (f << 28);
}
// The state on one way out of that jump.
__host__ __device__ __forceinline__ void o2f_out(uint32_t& lo, uint32_t& hi, uint32_t xf, uint32_t nx, bool taken) {
    const uint32_t r = (xf >> 16) & 15u, b = o2f_get(lo, hi, r), need = (nx & O2F_NX_SGN) ? 3u : 1u;
    if (!(nx & O2F_NX_EDGE) || (b & need) != need) return;
    uint32_t f = (taken ? (xf >> 24) : (xf >> 28)) & 15u;
    if (f & 8u) f |= 4u;
    if (f & 4u) f |= 3u;
    lo |= ((f & 1u) << r) | (((f >> 1) & 1u) << (16u + r));
    hi |= (((f >> 2) & 1u) << r) | (((f >> 3) & 1u) << (16u + r));
}
__host__ __device__ __forceinline__ bool o2f_is_ext(uint8_t op) {
    return op == IR_MOV_RR32 || op == IR_MOVSXD_RR || op == IR_MOVZX_RR8 || op == IR_MOVZX_RR16;
}
// The state at a label, or at the start of a chunk, is lowered by whoever arrives there; true = it was.
__device__ __forceinline__ bool o2f_push(uint32_t* S, uint32_t t, uint32_t lo, uint32_t hi) {
    bool ch = false;
    if (*(volatile uint32_t*)&O2F_LO(t) & ~lo) ch |= (atomicAnd(&O2F_LO(t), lo) & ~lo) != 0u;
    if (*(volatile uint32_t*)&O2F_HI(t) & ~hi) ch |= (atomicAnd(&O2F_HI(t), hi) & ~hi) != 0u;
    return ch;
}
// The fixed point: the state in front of every op in O2F_LO, O2F_HI. false: none within 64 rounds.
template <class SY>
__device__ __noinline__ bool o2f_flow(SY& sy, const IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ S, uint32_t c_s, uint32_t c_e) {
    for (uint32_t i = c_s; i < c_e; i++) {
        const IrOp o = ops[i];
        const O2Du d = o2_du(o);
        uint32_t nx = (d.prop & O2P_STOP) ? O2F_NX_STOP : 0u;
        if ((d.prop & O2P_BRANCH) && (uint32_t)o.imm < n) nx |= (uint32_t)o.imm + 1u;
        const uint32_t xf = (o.op == IR_JCC) ? o2f_edge(ops, i, nx) : o2f_xfer(o, d.def, nx);
        const uint32_t top = (i == 0u || o.op == IR_CLABEL) ? 0u : 0xFFFFFFFFu;
        O2F_LO(i) = top; O2F_HI(i) = top; O2F_XF(i) = xf; O2F_NX(i) = nx;
    }
    sy.sync();
    bool again = true;
    for (uint32_t it = 0u; again; it++) {
        if (it >= 64u) return false;
        bool ch = false;
        uint32_t lo = 0xFFFFFFFFu, hi = 0xFFFFFFFFu;
        for (uint32_t i = c_s; i < c_e; i++) {
            lo &= *(volatile uint32_t*)&O2F_LO(i); hi &= *(volatile uint32_t*)&O2F_HI(i);
            const uint32_t nx = O2F_NX(i), t = nx & O2F_NX_MASK, xf = O2F_XF(i);
            if (!(nx & O2F_NX_EDGE)) o2f_step(lo, hi, xf, nx);
            if (t) {
                uint32_t tl = lo, th = hi;
                o2f_out(tl, th, xf, nx, true);
                ch |= o2f_push(S, t - 1u, tl, th);
                o2f_out(lo, hi, xf, nx, false);
            }
            if (nx & O2F_NX_STOP) { lo = 0xFFFFFFFFu; hi = 0xFFFFFFFFu; }
        }
        if (c_s < c_e && c_e < n) ch |= o2f_push(S, c_e, lo, hi);
        again = sy.any(ch);
    }
    return true;
}
template <class SY>
__device__ __noinline__ void o2f_facts_stage(SY& sy, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ S, uint32_t c_s, uint32_t c_e) {
    bool cand = false;
    for (uint32_t i = c_s; i < c_e; i++) if (o2f_is_ext(ops[i].op)) { cand = true; break; }
    if (!sy.any(cand)) return;
    if (!o2f_flow(sy, ops, n, S, c_s, c_e)) return;
    uint32_t lo = 0xFFFFFFFFu, hi = 0xFFFFFFFFu;
    for (uint32_t i = c_s; i < c_e; i++) {
        lo &= *(volatile uint32_t*)&O2F_LO(i); hi &= *(volatile uint32_t*)&O2F_HI(i);
        const IrOp o = ops[i];
        if (o2f_is_ext(o.op) && !(o.flags & 0x30u) && o.r1 < 16u && o.r2 < 16u) {
            const uint32_t f = o2f_get(lo, hi, o.r2);
            const uint32_t want = (o.op == IR_MOV_RR32) ? 1u : (o.op == IR_MOVSXD_RR) ? 2u : (o.op == IR_MOVZX_RR16) ? 4u : 8u;
            if (f & want) ops[i].op = (o.r1 == o.r2) ? (uint8_t)IR_NOP : (uint8_t)IR_MOV_RR64;
        } else if (o.op == IR_CMP_RR32) {
            // a note for o2f_cmp8, which comes when copies have replaced the extensions: both operands are
            // zero-extended bytes (bit 0), words (bit 1). It holds for whatever registers the operands move to.
            const uint32_t f = o2f_get(lo, hi, o.r1 & 15u) & o2f_get(lo, hi, o.r2 & 15u);
            ops[i].aux = ((f >> 3) & 1u) | ((f >> 1) & 2u);
        }
        else if ((o.op == IR_ADD_RI32 && (o.imm >> 30) == 0ull && (o2f_get(lo, hi, o.r1 & 15u) & 4u)) ||
                 (o.op == IR_ADD_RR32 && (o2f_get(lo, hi, o.r1 & 15u) & o2f_get(lo, hi, o.r2 & 15u) & 4u)))
            ops[i].op = (o.op == IR_ADD_RI32) ? IR_ADD_RI64 : IR_ADD_RR64;   // cannot wrap: the 64-bit sum (and its flags) is the same, and it can go into an address
        if (O2F_NX(i) & O2F_NX_EDGE) o2f_out(lo, hi, O2F_XF(i), O2F_NX(i), false);
        else o2f_step(lo, hi, O2F_XF(i), O2F_NX(i));
        if (O2F_NX(i) & O2F_NX_STOP) { lo = 0xFFFFFFFFu; hi = 0xFFFFFFFFu; }
    }
    sy.sync();
}

// ---- the sweep behind the combiner ----
// What lies between op i and the op in front of it that defines general register R.
struct O2FSpan {
    uint32_t def, use;      // registers (and EFLAGS) written / read in between
    bool     mayfl;         // ... an op that may write EFLAGS
    bool     wr;            // ... an op that may write memory
};
// The op in front of i that defines R, without a label, branch, call or unknown op on the way; reads of
// R in between are in s.use. 0xFFFFFFFF: none within `lim` ops.
__host__ __device__ inline uint32_t o2f_def(const IrOp* ops, uint32_t c_s, uint32_t i, uint8_t R, O2FSpan& s, int lim) {
    s = O2FSpan{0u, 0u, false, false};
    uint32_t k = i;
    for (int steps = 0; k > c_s && steps < lim; steps++) {
        if (ops[k].flags & 1u) return 0xFFFFFFFFu;
        k--;
        const IrOp q = ops[k];
        if (q.op == IR_NOP || q.op == IR_FRAME_KILL) { steps--; continue; }
        if (q.op == IR_CLABEL) return 0xFFFFFFFFu;
        const O2Du d = o2_du(q);
        if (d.prop & (O2P_BAIL | O2P_STOP | O2P_BRANCH | O2P_CALL)) return 0xFFFFFFFFu;
        if (d.def & O2_G(R)) return k;
        s.def |= d.def; s.use |= d.use;
        if (d.prop & O2P_MAYFLAGS) s.mayfl = true;
        int32_t a = 0, b = 0;
        if (o2k_mem_write(q, d, a, b) != 0) s.wr = true;
    }
    return 0xFFFFFFFFu;
}
// r, read at the far end of span s, is not wanted afterwards: not in the span and not behind op i (lo = live behind i).
// The caller makes sure that op i itself does not read it.
__host__ __device__ __forceinline__ bool o2f_dies(uint8_t r, const O2FSpan& s, uint32_t lo) {
    return !(s.use & O2_G(r)) && ((s.def & O2_G(r)) || !(lo & O2_G(r)));
}
__host__ __device__ __forceinline__ bool o2f_gpr(uint8_t r) { return r < 16u && r != RSP && r != RBP; }

// R (at op i) holds a constant: its value, and the op(s) that made it when R dies at i and nothing else reads them.
__host__ __device__ inline bool o2f_const(const IrOp* ops, const uint32_t* L, uint32_t n, uint32_t c_s, uint32_t i, uint8_t R,
                                          uint64_t& v, uint32_t& j1, uint32_t& j2) {
    O2FSpan s;
    j2 = 0xFFFFFFFFu;
    j1 = o2f_def(ops, c_s, i, R, s, 12);
    if (j1 == 0xFFFFFFFFu || (s.use & O2_G(R)) || (ops[j1].flags & 0x30u) || ops[j1].r1 != R) return false;
    IrOp d = ops[j1];
    if ((d.op == IR_MOV_RR64 || d.op == IR_MOV_RR32) && o2f_gpr(d.r2) && d.r2 != R) {
        const uint8_t C = d.r2;
        const bool z = d.op == IR_MOV_RR32;
        if ((o2_du(ops[i]).use & O2_G(C)) || !o2f_dies(C, s, (i + 1u < n) ? L[i + 1u] : O2_ALL)) return false;
        O2FSpan t;
        j2 = o2f_def(ops, c_s, j1, C, t, 12);
        if (j2 == 0xFFFFFFFFu || (t.use & O2_G(C)) || (ops[j2].flags & 0x30u) || ops[j2].r1 != C) return false;
        d = ops[j2];
        if (z) d.imm = (uint32_t)d.imm;
    }
    if (d.op == IR_MOV_RI32) v = (uint32_t)d.imm; else if (d.op == IR_MOV_RI64) v = d.imm; else return false;
    return true;
}

__host__ __device__ __forceinline__ uint32_t o2f_rmw_ext(uint8_t op, bool& w64, bool& ri) {   // 0xFF: not one of them
    w64 = false; ri = false;
    switch (op) {
        case IR_ADD_RR64: w64 = true; case IR_ADD_RR32: return 0u;
        case IR_OR_RR64:  w64 = true; case IR_OR_RR32:  return 1u;
        case IR_AND_RR64: w64 = true; case IR_AND_RR32: return 4u;
        case IR_SUB_RR64: w64 = true; case IR_SUB_RR32: return 5u;
        case IR_XOR_RR64: w64 = true; case IR_XOR_RR32: return 6u;
        case IR_ADD_RI64: w64 = true; case IR_ADD_RI32: ri = true; return 0u;
        case IR_OR_RI64:  w64 = true; case IR_OR_RI32:  ri = true; return 1u;
        case IR_AND_RI64: w64 = true; case IR_AND_RI32: ri = true; return 4u;
        case IR_SUB_RI64: w64 = true; case IR_SUB_RI32: ri = true; return 5u;
        case IR_XOR_RI64: w64 = true; case IR_XOR_RI32: ri = true; return 6u;
        default: return 0xFFu;
    }
}
// Load q leaves the `w` bytes at [base + disp (+ index)] in the low bytes of its register.
__host__ __device__ __forceinline__ bool o2f_loads(const IrOp& q, uint32_t w, uint8_t base, uint32_t ix, int32_t disp) {
    uint32_t lw;
    switch (q.op) {
        case IR_MOV_RM64: lw = 8u; break;
        case IR_MOV_RM32: case IR_MOVSXD_RM: lw = 4u; break;
        case IR_MOVZX_RM16: case IR_MOVSX_RM16: lw = 2u; break;
        case IR_MOVZX_RM8: case IR_MOVSX_RM8: lw = 1u; break;
        default: return false;
    }
    return lw == w && q.r2 == base && (ir_has_idx(q) ? q.aux : 0u) == ix && (int32_t)(uint32_t)q.imm == disp &&
           (q.flags & 0x30u) == 0u && (q.flags & IR_FL_PLAIN);
}

// ---- O2F_RMW at the store op i ----
// `mov R,[m]; ...; op R,x; ...; mov [m],R` with R dead behind the store and everything in between
// leaving the address, x and memory alone. Also the commutative form where the loaded value is the
// second operand, and `lea D,[S + x]` in the place of an `add`.
__host__ __device__ inline bool o2f_rmw(IrOp* ops, const uint32_t* L, uint32_t n, uint32_t c_s, uint32_t i, bool frame_ren) {
    const IrOp o = ops[i];
    const uint32_t wl = (o.op == IR_MOV_MR8) ? 0u : (o.op == IR_MOV_MR16) ? 1u : (o.op == IR_MOV_MR32) ? 2u : 3u;
    const uint8_t R = o.r2, base = o.r1;
    const uint32_t ix = ir_has_idx(o) ? o.aux : 0u;
    const int32_t disp = (int32_t)(uint32_t)o.imm;
    if ((o.flags & 0x30u) || !(o.flags & IR_FL_PLAIN && base != RBP) && !(base == RBP && !frame_ren && (o.flags & IR_FL_PLAIN))) return false;
    const uint32_t lo = (i + 1u < n) ? L[i + 1u] : O2_ALL;
    if (!o2f_gpr(R) || R == base || (ix && (ix & 15u) == R) || (lo & O2_G(R))) return false;
    const uint32_t am = O2_G(base) | (ix ? O2_G((uint8_t)(ix & 15u)) : 0u);
    O2FSpan s;
    const uint32_t a = o2f_def(ops, c_s, i, R, s, 12);
    if (a == 0xFFFFFFFFu || (s.use & O2_G(R)) || s.wr || (s.def & am)) return false;
    const IrOp A = ops[a];
    if ((A.flags & 0x30u) || A.r1 != R) return false;
    const bool fl_out = (lo & O2_FLAGS) != 0u;       // somebody behind the store reads the flags of `op`
    // `op R,[m]; mov [m],R`, the load already folded
    if ((A.op >= IR_ADD_RM64 && A.op <= IR_XOR_RM64) || (A.op >= IR_ADD_RM32 && A.op <= IR_XOR_RM32)) {
        static const uint8_t EXT[5] = {0u, 1u, 4u, 5u, 6u};
        const bool a64 = A.op <= IR_XOR_RM64;
        const uint32_t k = EXT[A.op - (a64 ? IR_ADD_RM64 : IR_ADD_RM32)];
        if (k == 5u || a64 != (wl == 3u) || wl < 2u || A.r2 != base || (ir_has_idx(A) ? A.aux : 0u) != ix || (int32_t)(uint32_t)A.imm != disp ||
            !(A.flags & IR_FL_PLAIN) || (s.use & O2_FLAGS) || (fl_out && ((s.def & O2_FLAGS) || s.mayfl))) return false;
        ops[i] = IrOp{IR_RMW_MR, R, base, o.flags, ix, ((uint64_t)ir_rmw_kind(k, wl) << 32) | (uint64_t)(uint32_t)disp};
        ops[a].op = IR_NOP;
        return true;
    }
    bool w64 = false, ri = false;
    uint32_t ext = o2f_rmw_ext(A.op, w64, ri);
    uint8_t P = R, X = 0xFFu; int64_t v = 0;         // R's old value (P) op X, or op v
    bool sym = false, wfl = true;
    if (ext != 0xFFu) {
        if (ri) v = (int64_t)(int32_t)(uint32_t)A.imm; else { X = A.r2; sym = ext != 5u; }
        if (X == R) return false;
    } else if (A.op == IR_LEA || A.op == IR_LEA_IDX || A.op == IR_LEA32) {
        w64 = A.op != IR_LEA32; ext = 0u; wfl = false; P = A.r2;
        if (ir_has_idx(A)) { if (ir_idx_scale(A) || (uint32_t)A.imm) return false; X = ir_idx_reg(A); sym = true; if (X == P) return false; }
        else { v = (int64_t)(int32_t)(uint32_t)A.imm; ri = true; }
    } else return false;
    if (wl == 3u && !w64) return false;
    if (fl_out && (!wfl || (wl == 3u) != w64 || wl < 2u || (s.def & O2_FLAGS) || s.mayfl)) return false;
    if (s.use & O2_FLAGS) return false;
    if (ri && wl == 1u && (int64_t)(int16_t)v != v) v = (int16_t)v;
    if (ri && wl == 1u && (v < -128 || v > 127)) return false;   // (a 16-bit immediate stalls the decoder)
    for (int t = 0; t < (sym ? 2 : 1); t++) {
        const uint8_t M = t ? X : P, V = t ? P : X;  // M: the loaded value, V: the other operand
        if (!o2f_gpr(M) || (V != 0xFFu && (V >= 16u || V == RSP))) continue;
        // M must die with `op`: it is R itself, or dead behind it
        if ((O2_G(M) & am) || (M != R && !o2f_dies(M, s, lo))) continue;
        // V keeps its value up to the store (when V is R, `op` has gone and R holds the old value there)
        if (V != 0xFFu && V != R && (s.def & O2_G(V))) continue;
        O2FSpan u;
        const uint32_t j = o2f_def(ops, c_s, a, M, u, 12);
        if (j == 0xFFFFFFFFu || (u.use & O2_G(M)) || u.wr || (u.def & am) || ops[j].r1 != M) continue;
        if (!o2f_loads(ops[j], 1u << wl, base, ix, disp)) continue;
        IrOp q = o;
        if (V == 0xFFu) q = IrOp{IR_RMW_MI, (uint8_t)ir_rmw_kind(ext, wl), base, o.flags, ix, ir_k_mk_imm((int32_t)v, disp)};
        else q = IrOp{IR_RMW_MR, V, base, o.flags, ix, ((uint64_t)ir_rmw_kind(ext, wl) << 32) | (uint64_t)(uint32_t)disp};
        ops[i] = q; ops[a].op = IR_NOP; ops[j].op = IR_NOP;
        return true;
    }
    return false;
}

// ---- O2F_FWD at op i, `mov S,W` with W living on ----
// Every reader of S reads W instead, when W keeps its value for as long as S is wanted. (The other way
// round, W dying at the copy, is o2k_copy's.) A 32-bit copy will do for readers of the low half.
__host__ __device__ inline bool o2f_fwd(IrOp* ops, uint32_t* L, uint32_t n, uint32_t c_e, uint32_t i, bool apply) {
    const IrOp o = ops[i];
    const uint8_t S = o.r1, W = o.r2;
    if (S == W || !o2f_gpr(S) || !o2f_gpr(W) || (o.flags & 0x30u)) return false;
    const uint32_t bS = O2_G(S), bW = O2_G(W);
    bool dead = false;
    uint32_t k = i + 1u, last = i;
    for (; k < c_e && k < i + 40u; k++) {
        if (!(L[k] & bS)) { dead = true; break; }
        const IrOp q = ops[k];
        if ((q.flags & 1u) || q.op == IR_CLABEL) return false;
        if (q.op == IR_NOP || q.op == IR_FRAME_KILL) continue;
        const O2Du d = o2_du(q);
        if (d.prop & (O2P_BAIL | O2P_CALL)) return false;
        if (d.use & bS) {
            IrOp t;
            if ((d.use & bW) || (o.op == IR_MOV_RR32 && (o2_upper_use(q, 0xFFFFu, true) & bS))) return false;
            if (d.def & bS) {                          // q reads S and writes it (a load over its own address): only the read changes
                t = q;
                if (q.r2 == S) t.r2 = W;
                if (ir_has_idx(q) && ir_idx_reg(q) == S) t.aux = ir_mk_idx(W, ir_idx_scale(q));
                const O2Du e = o2_du(t);
                if (e.use != ((d.use & ~bS) | bW) || e.def != d.def || e.prop != d.prop) return false;
            } else if (!o2k_ren(q, d, S, W, false, t)) return false;
            if (apply) ops[k] = t;
            last = k;
        }
        if (d.prop & O2P_BRANCH) { const uint32_t t = (uint32_t)q.imm; if (t >= n || (L[t] & bS)) return false; }
        if ((d.def & bS) || (d.prop & O2P_STOP)) { dead = true; break; }
        if (d.def & bW) {                              // W changes: S must not be wanted any more
            if (k + 1u < n && !(L[k + 1u] & bS)) { dead = true; break; }
            return false;
        }
    }
    if (!dead && !(k == c_e && k < n && !(L[k] & bS))) return false;
    if (apply) { for (uint32_t x = i + 1u; x <= last; x++) L[x] |= bW; ops[i].op = IR_NOP; }
    return true;
}

// ---- O2F_LEA / O2F_ACC at op i: `op D,X` where D is a copy of S made a little further up ----
__host__ __device__ inline bool o2f_three(IrOp* ops, uint32_t* L, uint32_t n, uint32_t c_s, uint32_t c_e, uint32_t i, uint32_t sw) {
    const IrOp o = ops[i];
    const uint8_t D = o.r1;
    if (!o2f_gpr(D) || (o.flags & 0x30u)) return false;
    bool rr = false, w64 = false, add = false; int64_t v = 0;
    if ((o.op == IR_IMUL_RRI32 || o.op == IR_IMUL_RRI64) && (sw & O2F_LEA)) {
        // x * 3, 5, 9: `lea` with x as base and index; any other factor: read x where it was copied from
        const uint32_t lo = (i + 1u < n) ? L[i + 1u] : O2_ALL;
        const bool w = o.op == IR_IMUL_RRI64;
        const uint32_t c = (uint32_t)o.imm;
        uint8_t src = o.r2;
        if (src == D) {
            O2FSpan s;
            const uint32_t j = o2f_def(ops, c_s, i, D, s, 14);
            if (j != 0xFFFFFFFFu && !(s.use & O2_G(D)) && (ops[j].op == IR_MOV_RR64 || (ops[j].op == IR_MOV_RR32 && !w)) && !(ops[j].flags & 0x30u) &&
                ops[j].r1 == D && o2f_gpr(ops[j].r2) && !(s.def & O2_G(ops[j].r2))) { src = ops[j].r2; ops[j].op = IR_NOP; }
        }
        ops[i].r2 = src;
        if ((c == 3u || c == 5u || c == 9u) && !(lo & O2_FLAGS) && o2f_gpr(src))
            ops[i] = IrOp{(uint8_t)(w ? IR_LEA_IDX : IR_LEA32), D, src, o.flags, ir_mk_idx(src, c == 3u ? 1u : c == 5u ? 2u : 3u), 0ull};
        return true;
    }
    bool dbl = false;
    switch (o.op) {
        case IR_SHL_I64: w64 = true; case IR_SHL_I32: if (o.r2 != 1u) return false; dbl = add = true; break;
        case IR_ADD_RR64: w64 = true; case IR_ADD_RR32: rr = add = true; break;
        case IR_AND_RR64: case IR_OR_RR64: case IR_XOR_RR64: case IR_IMUL_RR64: w64 = true;
        case IR_AND_RR32: case IR_OR_RR32: case IR_XOR_RR32: case IR_IMUL_RR32: rr = true; break;
        case IR_ADD_RI64: w64 = true; case IR_ADD_RI32: add = true; v = (int64_t)(int32_t)(uint32_t)o.imm; break;
        case IR_SUB_RI64: w64 = true; case IR_SUB_RI32: add = true; v = -(int64_t)(int32_t)(uint32_t)o.imm; break;
        default: return false;
    }
    if (rr && (o.r2 == D || o.r2 >= 16u || o.r2 == RSP)) return false;
    if (!o2_fits32(v)) return false;
    const uint32_t lo = (i + 1u < n) ? L[i + 1u] : O2_ALL;
    if (lo & O2_FLAGS) return false;
    O2FSpan s;
    // `lea X,[W + d]; add D,X` with X dead: `lea D,[W + D + d]`
    if (o.op == IR_ADD_RR64 && (sw & O2F_LEA) && o2f_gpr(o.r2) && !(lo & O2_G(o.r2))) {
        const uint32_t x = o2f_def(ops, c_s, i, o.r2, s, 14);
        if (x != 0xFFFFFFFFu && ops[x].op == IR_LEA && ops[x].r1 == o.r2 && !(ops[x].flags & 0x30u) && ops[x].r2 < 16u && ops[x].r2 != RSP &&
            ops[x].r2 != D && !((s.use | s.def) & O2_G(o.r2)) && !(s.def & O2_G(ops[x].r2))) {
            ops[i] = IrOp{IR_LEA_IDX, D, ops[x].r2, o.flags, ir_mk_idx(D, 0u), (uint64_t)(int64_t)(int32_t)(uint32_t)ops[x].imm};
            ops[x].op = IR_NOP;
            return true;
        }
    }
    const uint32_t j = o2f_def(ops, c_s, i, D, s, 14);
    if (j == 0xFFFFFFFFu || (s.use & O2_G(D))) return false;
    const IrOp m = ops[j];
    if (!(m.op == IR_MOV_RR64 || (m.op == IR_MOV_RR32 && !w64)) || (m.flags & 0x30u) || m.r1 != D || m.r2 >= 16u || m.r2 == RSP ||
        m.r2 == D || m.r2 == RBP || (s.def & O2_G(m.r2))) return false;
    const uint8_t S = m.r2;
    if (add && (sw & O2F_LEA)) {
        IrOp q{(uint8_t)(!w64 ? IR_LEA32 : (rr || dbl) ? IR_LEA_IDX : IR_LEA), D, S, o.flags, 0u, (uint64_t)v};
        if (rr || dbl) q.aux = ir_mk_idx(dbl ? S : o.r2, 0u);
        ops[i] = q; ops[j].op = IR_NOP;
        return true;
    }
    if (rr && (sw & O2F_ACC) && o2f_gpr(o.r2) && o.r2 != S && !(lo & O2_G(o.r2)) && !((s.def | s.use) & (O2_G(o.r2) | O2_FLAGS)) && !s.mayfl) {
        // `op X,S` in the place of the copy, `mov D,X` in the place of the op: a copy the combiner can remove
        const uint8_t X = o.r2;
        IrOp q = o; q.r1 = X; q.r2 = S; q.flags = m.flags;
        ops[j] = q; ops[i] = IrOp{IR_MOV_RR64, D, X, o.flags, 0u, 0ull};
        if (o2k_copy(ops, L, n, c_s, c_e, i, false)) { o2k_copy(ops, L, n, c_s, c_e, i, true); return true; }
        ops[j] = m; ops[i] = o;
    }
    return false;
}

// ---- O2F_IMM at op i ----
__host__ __device__ inline bool o2f_imm(IrOp* ops, const uint32_t* L, uint32_t n, uint32_t c_s, uint32_t i) {
    const IrOp o = ops[i];
    uint8_t ri; bool w64 = false, mul = false, zid = false;   // zid: 0 op x == x
    switch (o.op) {
        case IR_ADD_RR64: ri = IR_ADD_RI64; w64 = true; zid = true; break;
        case IR_OR_RR64:  ri = IR_OR_RI64;  w64 = true; zid = true; break;
        case IR_XOR_RR64: ri = IR_XOR_RI64; w64 = true; zid = true; break;
        case IR_AND_RR64: ri = IR_AND_RI64; w64 = true; break;
        case IR_SUB_RR64: ri = IR_SUB_RI64; w64 = true; break;
        case IR_CMP_RR64: ri = IR_CMP_RI64; w64 = true; break;
        case IR_ADD_RR32: ri = IR_ADD_RI32; zid = true; break;
        case IR_OR_RR32:  ri = IR_OR_RI32;  zid = true; break;
        case IR_XOR_RR32: ri = IR_XOR_RI32; zid = true; break;
        case IR_AND_RR32: ri = IR_AND_RI32; break;
        case IR_SUB_RR32: ri = IR_SUB_RI32; break;
        case IR_CMP_RR32: ri = IR_CMP_RI32; break;
        case IR_IMUL_RR64: ri = IR_IMUL_RRI64; w64 = true; mul = true; break;
        case IR_IMUL_RR32: ri = IR_IMUL_RRI32; mul = true; break;
        default: return false;
    }
    if ((o.flags & 0x30u) || o.r1 == o.r2 || o.r1 >= 16u || o.r2 >= 16u) return false;
    const uint32_t lo = (i + 1u < n) ? L[i + 1u] : O2_ALL;
    uint64_t v = 0; uint32_t j1, j2;
    IrOp q = o;
    if (o2f_gpr(o.r2) && !(lo & O2_G(o.r2)) && o2f_const(ops, L, n, c_s, i, o.r2, v, j1, j2)) {
        if (w64 && !o2_fits32((int64_t)v)) return false;
        q.op = ri; q.imm = w64 ? v : (uint64_t)(int64_t)(int32_t)(uint32_t)v;
        if (mul) {
            const uint32_t c = (uint32_t)v;
            q.r2 = q.r1;
            if (!(lo & O2_FLAGS) && c != 0u && (int64_t)q.imm > 0 && (c & (c - 1u)) == 0u) {
                uint32_t k = 0u; while (!((c >> k) & 1u)) k++;
                if (k == 0u) return false;
                q = IrOp{(uint8_t)(w64 ? IR_SHL_I64 : IR_SHL_I32), o.r1, (uint8_t)k, o.flags, 0u, 0ull};
            }
        } else q.r2 = 0u;
    } else if (zid && !(lo & O2_FLAGS) && o2f_gpr(o.r1) && o2f_const(ops, L, n, c_s, i, o.r1, v, j1, j2) && (w64 ? v : (uint64_t)(uint32_t)v) == 0ull) {
        q.op = w64 ? IR_MOV_RR64 : IR_MOV_RR32;
    } else if (mul && !w64 && o2f_gpr(o.r1) && o2f_const(ops, L, n, c_s, i, o.r1, v, j1, j2)) {      // c * x: the constant is where the product goes
        if (o.r2 == RSP) return false;
        q = (uint32_t)v == 2u && !(lo & O2_FLAGS) && o2f_gpr(o.r2) ? IrOp{IR_LEA32, o.r1, o.r2, o.flags, ir_mk_idx(o.r2, 0u), 0ull}
                                                                  : IrOp{IR_IMUL_RRI32, o.r1, o.r2, o.flags, 0u, (uint64_t)(int64_t)(int32_t)(uint32_t)v};
    } else return false;
    // (a zero is made with `xor`: without it EFLAGS keep what they held, which nobody reads: it was overwritten)
    ops[i] = q; ops[j1].op = IR_NOP; if (j2 != 0xFFFFFFFFu) ops[j2].op = IR_NOP;
    return true;
}

// ---- O2F_BZHI at op i: `and T,V` (either way round) with T = (1 << n) - 1 ----
// The generator's `mov rcx,N; mov T,1; shl T,cl; sub T,1; and T,V`. A shift by the width of the type
// or more has no defined value in C, so what bzhi does with such a count does not matter.
__host__ __device__ inline bool o2f_bzhi(IrOp* ops, const uint32_t* L, uint32_t n, uint32_t c_s, uint32_t i) {
    const IrOp o = ops[i];
    const bool w64 = o.op == IR_AND_RR64;
    const uint32_t lo = (i + 1u < n) ? L[i + 1u] : O2_ALL;
    if ((lo & O2_FLAGS) || (o.flags & 0x30u) || o.r1 == o.r2) return false;
    for (int t = 0; t < 2; t++) {
        const uint8_t T = t ? o.r2 : o.r1, V = t ? o.r1 : o.r2;
        if (!o2f_gpr(T) || !o2f_gpr(V) || T == RCX || (t && (lo & O2_G(T)))) continue;
        O2FSpan s, u, w;
        const uint32_t a = o2f_def(ops, c_s, i, T, s, 10);
        if (a == 0xFFFFFFFFu || (s.use & (O2_G(T) | O2_FLAGS)) || (ops[a].flags & 0x30u) || ops[a].r1 != T) continue;
        const IrOp A = ops[a];
        const int64_t av = (int64_t)(int32_t)(uint32_t)A.imm;
        if (!(((A.op == IR_SUB_RI64 || A.op == IR_SUB_RI32) && av == 1) || ((A.op == IR_ADD_RI64 || A.op == IR_ADD_RI32) && av == -1) ||
              (A.op == IR_LEA && A.r2 == T && av == -1))) continue;
        const uint32_t b = o2f_def(ops, c_s, a, T, u, 10);
        if (b == 0xFFFFFFFFu || (u.use & (O2_G(T) | O2_FLAGS)) || (ops[b].flags & 0x30u)) continue;
        const bool sh64 = ops[b].op == IR_SHL_CL64;
        if ((!sh64 && ops[b].op != IR_SHL_CL32) || ops[b].r1 != T) continue;
        const bool a64 = A.op == IR_SUB_RI64 || A.op == IR_ADD_RI64 || A.op == IR_LEA;
        if (sh64 != w64 || a64 != w64) continue;
        const uint32_t c = o2f_def(ops, c_s, b, T, w, 10);
        if (c == 0xFFFFFFFFu || (w.use & O2_G(T)) || ops[c].r1 != T || (ops[c].flags & 0x30u)) continue;
        if (!((ops[c].op == IR_MOV_RI32 || ops[c].op == IR_MOV_RI64) && ops[c].imm == 1ull)) continue;
        // the count: RCX, or what RCX was copied from
        const uint32_t behind = s.def | u.def;       // written between the shift and op i
        uint8_t C = RCX;
        O2FSpan z;
        const uint32_t d = o2f_def(ops, c_s, b, RCX, z, 10);
        if (d != 0xFFFFFFFFu && !(ops[d].flags & 0x30u) && ops[d].r1 == RCX && (ops[d].op == IR_MOV_RR64 || ops[d].op == IR_MOV_RR32) &&
            o2f_gpr(ops[d].r2) && !((behind | z.def) & O2_G(ops[d].r2)) && ops[d].r2 != T) {
            C = ops[d].r2;
            if (V != RCX && !((z.use | u.use | s.use) & O2_G(RCX)) && ((behind | z.def) & O2_G(RCX) || !(lo & O2_G(RCX)))) ops[d].op = IR_NOP;
        } else if (behind & O2_G(RCX)) continue;
        ops[i] = IrOp{(uint8_t)(w64 ? IR_BZHI64 : IR_BZHI32), o.r1, V, o.flags, C, 0ull};
        ops[a].op = IR_NOP; ops[b].op = IR_NOP; ops[c].op = IR_NOP;
        return true;
    }
    return false;
}

// ---- O2F_CMP8 at op i: `cmp A,B` (32 bits) of two zero-extended bytes / words ----
__host__ __device__ inline bool o2f_cmp8(IrOp* ops, const uint32_t* L, uint32_t n, uint32_t c_s, uint32_t c_e, uint32_t i) {
    const IrOp o = ops[i];
    const uint32_t lo = (i + 1u < n) ? L[i + 1u] : O2_ALL;
    if ((o.flags & 0x30u) || o.r1 == o.r2 || !o2f_gpr(o.r1) || !o2f_gpr(o.r2)) return false;
    for (int t = 0; t < 2; t++) {
        const uint8_t A = t ? o.r2 : o.r1, B = t ? o.r1 : o.r2;   // A comes from memory
        if (lo & O2_G(A)) continue;
        // B is zero-extended from the same width; read what it was extended from if the extension can go
        O2FSpan s;
        const uint32_t k = o2f_def(ops, c_s, i, B, s, 16);
        const bool kd = k != 0xFFFFFFFFu && !(ops[k].flags & 0x30u) && ops[k].r1 == B;
        const uint8_t bop = kd ? ops[k].op : (uint8_t)IR_NOP;
        const uint8_t w = kd ? ops[k].r2 : (uint8_t)0xFFu;
        const bool ext = bop == IR_MOVZX_RR8 || bop == IR_MOVZX_RR16;
        if (!ext && bop != IR_MOVZX_RM8 && bop != IR_MOVZX_RM16 && !(o.aux & 3u)) continue;
        const bool gone = ext && o2f_gpr(w) && w != A && !(s.def & O2_G(w)) && !(s.use & O2_G(B)) && !(lo & O2_G(B));
        // (with the extension out of the way: it may have reused a register of the load's address)
        if (gone) ops[k].op = IR_NOP;
        const uint32_t j = o2k_find_load(ops, c_s, i, A, false, IR_MOVZX_RM8, IR_MOVZX_RM16);
        const bool b8 = j != 0xFFFFFFFFu && ops[j].op == IR_MOVZX_RM8;
        // what B is known to be extended from: a byte, a word (with the extension gone only its own width will do)
        const bool k8 = bop == IR_MOVZX_RR8 || bop == IR_MOVZX_RM8 || (!gone && (o.aux & 1u));
        const bool k16 = gone ? (bop == IR_MOVZX_RR16) : (k8 || ext || bop == IR_MOVZX_RM16 || (o.aux & 2u));
        if (j == 0xFFFFFFFFu || (ops[j].flags & 0x30u) || !(b8 ? k8 : k16) ||
            !o2k_flag_readers(ops, L, n, c_e, i, t ? O2K_CC_EQ : O2K_CC_UNS)) {
            if (gone) ops[k].op = bop;
            continue;
        }
        ops[i] = o2k_mk_mem(b8 ? IR_CMP_MR8 : IR_CMP_MR16, gone ? w : B, ops[j], o.flags, false, 0);
        ops[j].op = IR_NOP;
        return true;
    }
    return false;
}

// ---- O2F_SETJ at op i: jump on R != 0 / R == 0 with R = setcc and the flags setcc read still there ----
__host__ __device__ inline bool o2f_setj(IrOp* ops, const uint32_t* L, uint32_t n, uint32_t c_s, uint32_t i) {
    const IrOp o = ops[i];
    if ((o.r1 != CC_E && o.r1 != CC_NE) || (o.flags & 0x31u)) return false;
    const uint32_t t = (uint32_t)o.imm;
    if (t >= n || i + 1u >= n || ((L[t] | L[i + 1u]) & O2_FLAGS)) return false;
    uint32_t k = i;
    while (k > c_s) {
        k--;
        if (ops[k].flags & 1u) return false;
        if (ops[k].op != IR_NOP && ops[k].op != IR_FRAME_KILL) break;
    }
    const IrOp q = ops[k];
    if (!((q.op == IR_TEST_RR64 || q.op == IR_TEST_RR32) && q.r1 == q.r2) || (q.flags & 0x30u) || !o2f_gpr(q.r1)) return false;
    O2FSpan s;
    const uint32_t j = o2f_def(ops, c_s, k, q.r1, s, 8);
    if (j == 0xFFFFFFFFu || ops[j].op != IR_SETCC || ops[j].r2 != q.r1 || (s.def & O2_FLAGS) || s.mayfl) return false;
    ops[i].r1 = (uint8_t)((o.r1 == CC_NE) ? ops[j].r1 : (ops[j].r1 ^ 1u));
    ops[k].op = IR_NOP;
    if (!((L[t] | L[i + 1u] | s.use) & O2_G(q.r1))) ops[j].op = IR_NOP;
    return true;
}

// ---- O2F_CNT at op i, a shift by CL: `and C,63` (31) on the way to CL goes ----
__host__ __device__ inline bool o2f_cnt(IrOp* ops, const uint32_t* L, uint32_t n, uint32_t c_s, uint32_t i, uint32_t mask) {
    const uint32_t lo = (i + 1u < n) ? L[i + 1u] : O2_ALL;
    if ((lo & (O2_G(RCX) | O2_FLAGS)) || ops[i].r1 == RCX) return false;
    if (ops[i].op == IR_SHL_CL64 || ops[i].op == IR_SHL_CL32) {
        // `(1 << (n & 63)) - 1`: o2f_bzhi takes the count as it is, and bzhi does not reduce it
        O2FSpan z;
        const uint32_t c = o2f_def(ops, c_s, i, ops[i].r1, z, 10);
        if (c == 0xFFFFFFFFu || ops[c].op == IR_MOV_RI32 || ops[c].op == IR_MOV_RI64) return false;
    }
    uint8_t C = RCX;
    uint32_t at = i;
    for (int hop = 0; hop < 2; hop++) {
        O2FSpan s;
        const uint32_t j = o2f_def(ops, c_s, at, C, s, 8);
        if (j == 0xFFFFFFFFu || (s.use & O2_G(C)) || (ops[j].flags & 0x30u) || ops[j].r1 != C) return false;
        const IrOp d = ops[j];
        if (o2k_ext_w(d.op) && d.r2 == C) { ops[j].op = IR_NOP; hop--; continue; }   // (an extension in place: the shift looks at the low bits only)
        if ((d.op == IR_AND_RI32 || d.op == IR_AND_RI64) && ((uint32_t)d.imm & mask) == mask) {
            if (L[j + 1u] & O2_FLAGS) return false;
            ops[j].op = IR_NOP;
            return true;
        }
        if (hop == 0 && (d.op == IR_MOV_RR64 || d.op == IR_MOV_RR32) && o2f_gpr(d.r2) && d.r2 != ops[i].r1 && o2f_dies(d.r2, s, lo)) { C = d.r2; at = j; continue; }
        return false;
    }
    return false;
}

#include "gpu_ir_shiftimm.cuh"   // 32-bit shifts by a known count (o2f_shift_imm)

#include "gpu_ir_fpagain.cuh"
#include "gpu_ir_stfwd.cuh"   // a value read from where it was just stored (O2F_STFWD)

// An extension of an extension, or of an extending load: `movsx R,cl; movzx D,R8` reads the same low bits as `movzx D,cl`. The first one goes when nobody
// else reads what it made: it worked in place, or its source is still as it was and alive; an extending load takes the form that is wanted.
__host__ __device__ inline bool o2f_ext2(IrOp* ops, const uint32_t* L, uint32_t n, uint32_t c_s, uint32_t i) {
    const IrOp o = ops[i];
    uint32_t w = 0u;
    switch (o.op) {
        case IR_MOVZX_RR8: case IR_MOVSX_RR8: w = 1u; break;
        case IR_MOVZX_RR16: case IR_MOVSX_RR16: w = 2u; break;
        case IR_MOV_RR32: case IR_MOVSXD_RR: w = 4u; break;
        default: return false;
    }
    const uint8_t R = o.r2;
    if (R > 15u || o.r1 > 15u || R == RSP || R == RBP || (o.flags & 0x30u)) return false;
    const uint32_t lo = i + 1u < n ? L[i + 1u] : O2_ALL;
    if (o.r1 != R && (lo & O2_G(R))) return false;
    uint32_t dm;
    const uint32_t j = o2k_find_def(ops, c_s, i, R, dm);
    if (j == 0xFFFFFFFFu) return false;
    const IrOp q = ops[j];
    if (q.r1 != R || (q.flags & 0x30u)) return false;
    uint32_t v = 0u;
    switch (q.op) {
        case IR_MOVZX_RR8: case IR_MOVSX_RR8: v = 1u; break;
        case IR_MOVZX_RR16: case IR_MOVSX_RR16: v = 2u; break;
        case IR_MOV_RR32: case IR_MOVSXD_RR: v = 4u; break;
        case IR_MOVZX_RM8: case IR_MOVSX_RM8: if (w == 1u) { ops[j].op = o.op == IR_MOVZX_RR8 ? IR_MOVZX_RM8 : IR_MOVSX_RM8; ops[i].op = o.r1 == R ? IR_NOP : IR_MOV_RR64; return true; } return false;
        case IR_MOVZX_RM16: case IR_MOVSX_RM16: if (w == 2u) { ops[j].op = o.op == IR_MOVZX_RR16 ? IR_MOVZX_RM16 : IR_MOVSX_RM16; ops[i].op = o.r1 == R ? IR_NOP : IR_MOV_RR64; return true; } return false;
        default: return false;
    }
    if (v < w || q.r2 > 15u) return false;
    if (q.r2 != R) {                                         // (its life must not get longer: L is not told)
        if ((dm & O2_G(q.r2)) || o.r1 == q.r2 || !(lo & O2_G(q.r2))) return false;
        ops[i].r2 = q.r2;
    }
    ops[j].op = IR_NOP;
    return true;
}

#include "gpu_ir_latefold2.cuh"

__host__ __device__ inline void o2f_op(IrOp* ops, uint32_t* L, uint32_t n, uint32_t c_s, uint32_t c_e, uint32_t i, uint32_t tgt) {
    const uint32_t sw = O2_TGT_FOLD(tgt);
    if (sw & O2F_FACTS) o2f_ext2(ops, L, n, c_s, i);
    if (sw & O2F_STFWD) o2f_stfwd(ops, L, c_s, i);
    if (tgt & O2H_ALL) o2h_op(ops, L, n, c_s, c_e, i, tgt);
    const uint8_t op = ops[i].op;
    switch (op) {
        case IR_MOV_RR64: case IR_MOV_RR32:
            if ((sw & O2F_FWD) && o2f_fwd(ops, L, n, c_e, i, false)) o2f_fwd(ops, L, n, c_e, i, true);
            break;
        case IR_MOV_MR64: case IR_MOV_MR32: case IR_MOV_MR16: case IR_MOV_MR8:
            if (sw & O2F_RMW) o2f_rmw(ops, L, n, c_s, i, (tgt & O2_TGT_MEM_RENAME) != 0u && !(sw & O2F_RMW_FRAME));
            break;
        case IR_AND_RR64: case IR_AND_RR32:
            if ((sw & O2F_BZHI) && (tgt & O2_TGT_BMI2) && o2f_bzhi(ops, L, n, c_s, i)) break;
            // fall through
        case IR_ADD_RR64: case IR_ADD_RR32: case IR_OR_RR64: case IR_OR_RR32: case IR_XOR_RR64: case IR_XOR_RR32:
        case IR_IMUL_RR64: case IR_IMUL_RR32: case IR_SUB_RR64: case IR_SUB_RR32:
        case IR_ADD_RI64: case IR_ADD_RI32: case IR_SUB_RI64: case IR_SUB_RI32: case IR_SHL_I64: case IR_IMUL_RRI64:
            if (sw & O2F_IMM) o2f_imm(ops, L, n, c_s, i);
            if (sw & (O2F_LEA | O2F_ACC)) o2f_three(ops, L, n, c_s, c_e, i, sw);
            break;
        case IR_CMP_RR64: case IR_CMP_RR32:
            if ((sw & O2F_IMM) && o2f_imm(ops, L, n, c_s, i)) break;
            if ((sw & O2F_CMP8) && op == IR_CMP_RR32) o2f_cmp8(ops, L, n, c_s, c_e, i);
            break;
        case IR_SHL_CL64: case IR_SHR_CL64: case IR_SAR_CL64: if (sw & O2F_CNT) o2f_cnt(ops, L, n, c_s, i, 63u); break;
        case IR_SHL_CL32: case IR_SHR_CL32: case IR_SAR_CL32:
            if ((sw & O2F_IMM) && o2f_shift_imm(ops, L, n, c_s, i)) break;
            if (sw & O2F_CNT) o2f_cnt(ops, L, n, c_s, i, 31u); break;
        case IR_ADDSS_XM: case IR_SUBSS_XM: case IR_MULSS_XM: case IR_DIVSS_XM: case IR_ADDSD_XM: case IR_SUBSD_XM: case IR_MULSD_XM: case IR_DIVSD_XM:
        case IR_ADDSS: case IR_SUBSS: case IR_MULSS: case IR_DIVSS: case IR_ADDSD: case IR_SUBSD: case IR_MULSD: case IR_DIVSD:
            if (sw & O2F_FPAGAIN) o2f_fp_again(ops, L, n, c_s, i);
            break;
        case IR_JCC: if (sw & O2F_SETJ) o2f_setj(ops, L, n, c_s, i); break;
        default: break;
    }
}

// The combiner's sweep a second time. (It needs a liveness of its own: a rename leaves L short of the
// truth in front of its anchor, which a second sweep comes past again.)
template <class SY>
__device__ inline void o2f_stage(SY& sy, uint32_t lane, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ L,
                                 O2Pre* __restrict__ P, uint32_t passes2, uint32_t c_s, uint32_t c_e, uint32_t tgt) {
    if (!(O2_TGT_FOLD(tgt) & O2F_AGAIN) || !(passes2 & O2K_ALL)) return;
    if (O2_TGT_FOLD(tgt) & O2F_EXACT) { for (uint32_t i = c_s; i < c_e; i++) L[i] = 0u; sy.sync(); }
    if (!o2k_liveness(sy, ops, n, L, P, c_s, c_e)) return;
    // the boundaries half a chunk further up (the last lane takes what is left)
    const uint32_t chunk = (((n + 31u) >> 5) < 192u) ? 192u : ((n + 31u) >> 5);
    if (n > chunk) {
        const uint32_t h = chunk >> 1;
        c_s = lane ? (lane * chunk - h) : 0u;
        c_e = (lane == 31u) ? n : ((lane + 1u) * chunk - h);
        if (c_s > n) c_s = n;
        if (c_e > n) c_e = n;
    }
    o2k_chunk(ops, L, n, c_s, c_e, passes2, tgt, true);
    sy.sync();
}
