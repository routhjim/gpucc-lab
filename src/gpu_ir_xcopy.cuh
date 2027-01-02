#pragma once
// ============================================================
// opt2, behind everything that makes or folds ops: register copies whose two sides can share a register.
//
// Most copies that are left are there because an operation overwrites its first operand:
//     movaps D,S; addsd D,T     (T is not needed behind it)        ->   addsd T,S, and T for D from there on
//     movsd D,[m]; mulsd D,T                                       ->   mulsd T,[m]
//     movaps D,S                (S is not needed behind it)        ->   one register for both, whichever is free for as long as the two live
//     movaps D,S                (neither is written while D lives) ->   the readers of D read S
// The allocators choose registers for XMM values by the order in which the code generator made them, and for general registers they weigh copies but never
// turn an operation round. Here a copy is looked at in its run of code: from a label to the next label or jump that is always taken; conditional jumps out of the run
// are passed if what changes is dead where they go. A new name is only given to ops of which o2_du says that they read and write exactly the renamed register.
// Liveness (L) is kept up to date for the run, so each step sees the effect of the one before. A run belongs to the lane in whose chunk it begins.
// O2_SW_XCOPY (GPUCC_XCOPY: 1 XMM registers, 2 general registers, 3 both). Test: tests/hip/xcopy.c.
// ============================================================
#define OXC_SPAN 160u      // ops looked at from a copy
#define OXC_NO   0xFFFFFFFFu
__host__ __device__ __forceinline__ uint32_t oxc_bit(uint8_t r, bool x) { return x ? o2_x(r) : O2_G(r); }
__host__ __device__ __forceinline__ bool oxc_none(const IrOp& o) { return o.op == IR_NOP || o.op == IR_FRAME_KILL; }
// What an op reads and writes here: of an XMM register only the scalar counts, so what merely keeps the upper bits of its target does not read it.
__host__ __device__ inline O2Du oxc_du(const IrOp& o) {
    O2Du d = o2_du(o);
    switch (o.op) {
        case IR_CVTSI2SD64: case IR_CVTSI2SS64: d.use &= ~o2_x(o.r1); break;
        case IR_CVTSS2SD: case IR_CVTSD2SS: case IR_SQRTSD: case IR_SQRTSS: if (o.r1 != o.r2) d.use &= ~o2_x(o.r1); break;
        default: break;
    }
    return d;
}
// Op q with register B in the place of A, or false.
__host__ __device__ inline bool oxc_rename(const IrOp& q, uint8_t A, uint8_t B, bool x, IrOp& out) {
    if (q.op == IR_P32_ENC || q.op == IR_P32_DEC) return false;      // (the two forms of a small pointer keep two registers, or its test has none left)
    const uint32_t a = oxc_bit(A, x), b = oxc_bit(B, x);
    const O2Du d = oxc_du(q);
    if (!((d.use | d.def) & a)) { out = q; return true; }
    if ((d.prop & (O2P_BAIL | O2P_CALL | O2P_STOP)) || ((d.def & a) && (d.def & b)) || ((d.use & a) && (d.use & b))) return false;
    const uint32_t wu = (d.use & a) ? (d.use & ~a) | b : d.use, wd = (d.def & a) ? (d.def & ~a) | b : d.def;
    const bool idx = !x && ir_has_idx(q);
    // (the fewest fields that do it: another one may hold a shift count or a condition of the same number)
    for (uint32_t m = 1u; m < 8u; m++) {
        if (((m & 1u) && q.r1 != A) || ((m & 2u) && q.r2 != A) || ((m & 4u) && !(idx && ir_idx_reg(q) == A))) continue;
        IrOp t = q;
        if (m & 1u) t.r1 = B;
        if (m & 2u) t.r2 = B;
        if (m & 4u) t.aux = (q.aux & ~15u) | B;
        const O2Du e = oxc_du(t);
        if (e.use == wu && e.def == wd && e.prop == d.prop) { out = t; return true; }
    }
    return false;
}
struct OxcRun { IrOp* ops; uint32_t* L; uint32_t n, b, e; bool x;
    __host__ __device__ __forceinline__ uint32_t live(uint32_t i) const { return i < n ? L[i] : O2_ALL; }
    __host__ __device__ __forceinline__ uint32_t out(uint32_t i) const {      // live behind op i, on every way
        const uint32_t p = oxc_du(ops[i]).prop;
        return ((p & O2P_STOP) ? 0u : live(i + 1u)) | ((p & O2P_BRANCH) ? live((uint32_t)ops[i].imm) : 0u);
    }
    // Is register bit r free from behind op i to in front of op j (not live, not written in between)? Flags of a jump's target included.
    __host__ __device__ bool free(uint32_t r, uint32_t i, uint32_t j) const {
        for (uint32_t k = i + 1u; k <= j; k++) { if (live(k) & r) return false; if (k < j && !oxc_none(ops[k]) && (oxc_du(ops[k]).def & r)) return false; }
        return true;
    }
    // Is r wanted where a jump between op i and op j goes?
    __host__ __device__ bool leaves(uint32_t r, uint32_t i, uint32_t j) const {
        for (uint32_t k = i + 1u; k < j; k++) if (ops[k].op == IR_JCC && (live((uint32_t)ops[k].imm) & r)) return true;
        return false;
    }
    // The last op of the run that touches the value register r has behind op c: OXC_NO if it leaves the run. wr: it is written again on the way
    // (an op that reads and writes it goes on with the same value's register).
    __host__ __device__ uint32_t last(uint32_t r, uint32_t c, bool& wr) const {
        uint32_t z = c; wr = false;
        for (uint32_t k = c + 1u; k < e && k <= c + OXC_SPAN; k++) {
            if (!(live(k) & r)) return z;
            if (oxc_none(ops[k])) continue;
            const IrOp& o = ops[k];
            if (o.op == IR_JCC && (live((uint32_t)o.imm) & r)) return OXC_NO;
            const O2Du d = oxc_du(o);
            if (d.use & r) z = k;
            if (d.def & r) { if (!(d.use & r)) return z; wr = true; if (!(live(k + 1u) & r)) return k; }
        }
        return (c + OXC_SPAN >= e && !(out(e - 1u) & r)) ? z : OXC_NO;
    }
    // The op that begins the value register r has in front of op c: OXC_NO if it is not in the run, or is another copy's business.
    __host__ __device__ uint32_t first(uint32_t r, uint32_t c) const {
        for (uint32_t k = c; k > b && k + OXC_SPAN > c; ) {
            k--;
            if (oxc_none(ops[k])) continue;
            const O2Du d = oxc_du(ops[k]);
            if (d.def & r) { if (!(d.use & r)) return k; }
        }
        return OXC_NO;
    }
    // A -> B in ops i .. j (only asked, or done)
    __host__ __device__ bool rename(uint8_t A, uint8_t B, uint32_t i, uint32_t j, bool doit) {
        for (uint32_t k = i; k <= j; k++) {
            if (oxc_none(ops[k])) continue;
            IrOp t;
            if (!oxc_rename(ops[k], A, B, x, t)) return false;
            if (doit) ops[k] = t;
        }
        return true;
    }
    __host__ __device__ void relive(uint32_t i, uint32_t j) {       // L anew for ops j .. i
        const uint32_t m = x ? O2_XMM_ALL : 0xFFFFu;
        for (uint32_t k = j + 1u; k-- > i; ) {
            uint32_t v = out(k);
            if (!oxc_none(ops[k])) { const O2Du d = oxc_du(ops[k]); v = (v & ~d.def) | d.use; }
            L[k] = (L[k] & ~m) | (v & m);
        }
    }
    __host__ __device__ __forceinline__ void kill(uint32_t i) { ops[i] = IrOp{IR_NOP, 0, 0, (uint8_t)(ops[i].flags & 0xC1u), 0u, 0ull}; }
};
// a + b = b + a. mem: the form with its second operand in memory (IR_NOP: none); con: with a constant
__host__ __device__ inline bool oxc_comm(const IrOp& o, bool x, uint8_t& mem, uint8_t& con) {
    mem = IR_NOP; con = 0u;
    if (x) switch (o.op) {
        case IR_ADDSD: mem = IR_ADDSD_XM; con = FPC_ADDSD; return true;
        case IR_MULSD: mem = IR_MULSD_XM; con = FPC_MULSD; return true;
        case IR_ADDSS: mem = IR_ADDSS_XM; con = FPC_ADDSS; return true;
        case IR_MULSS: mem = IR_MULSS_XM; con = FPC_MULSS; return true;
        default: return false;
    }
    switch (o.op) {
        case IR_ADD_RR64: case IR_AND_RR64: case IR_OR_RR64: case IR_XOR_RR64: case IR_IMUL_RR64:
        case IR_ADD_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_XOR_RR32: case IR_IMUL_RR32: return true;
        default: return false;
    }
}
__host__ __device__ __forceinline__ bool oxc_reg(uint8_t r, bool x) { return x ? r < 14u : (r < 16u && r != RSP && r != RBP); }
// Op c begins a value in D: a copy of S, or a load (S = 0xFF). True if it is gone.
__host__ __device__ __noinline__ bool oxc_try(OxcRun& R, uint32_t c) {
    const IrOp o = R.ops[c]; const bool x = R.x;
    if (o.flags & 0x30u) return false;
    bool copy = x ? (o.op == IR_MOVAPS_XX && o.aux == 0u) : o.op == IR_MOV_RR64;
    const bool con = x && o.op == IR_FPC && (o.r2 == FPC_MOVSD || o.r2 == FPC_MOVSS), load = x && ((o.op == IR_MOVSD_XM || o.op == IR_MOVSS_XM) || con);
    if (!copy && !load) return false;
    const uint8_t D = o.r1, S = copy ? o.r2 : 0xFFu;
    if (!oxc_reg(D, x) || (copy && !oxc_reg(S, x))) return false;
    if (copy && D == S) { R.kill(c); return true; }
    const uint32_t d = oxc_bit(D, x), s = copy ? oxc_bit(S, x) : 0u;
    if (!(R.live(c + 1u) & d)) return false;
    bool wr; const uint32_t z = R.last(d, c, wr);                    // the last op of D's value
    if (copy) {
        const bool dies = !(R.out(c) & s);
        if (z != OXC_NO && z > c) {
            // nothing writes S while D lives, and D is not written, or S is not needed any more
            bool ok = dies ? R.free(s, c, z) : !wr;
            if (ok && !dies) for (uint32_t k = c + 1u; k < z && ok; k++) if (!oxc_none(R.ops[k]) && (oxc_du(R.ops[k]).def & s)) ok = false;
            if (ok && !dies) {      // (S and D in one op)
                for (uint32_t k = c + 1u; k <= z && ok; k++) {
                    if (oxc_none(R.ops[k])) continue;
                    const O2Du q = oxc_du(R.ops[k]);
                    if ((q.use & d) && (q.use & s)) ok = false;
                }
            }
            if (ok && R.rename(D, S, c + 1u, z, false)) { R.rename(D, S, c + 1u, z, true); R.kill(c); R.relive(c, z); return true; }
        }
        if (dies) {
            const uint32_t a = R.first(s, c);
            if (a != OXC_NO && !R.leaves(s, a, c) && !(R.out(a) & d) && R.free(d, a, c) && R.rename(S, D, a + 1u, c - 1u, false)) {
                // (op a itself writes S only; what it reads may be D)
                IrOp t = R.ops[a]; const O2Du q = oxc_du(t);
                if (!(q.use & s) && !(q.prop & (O2P_BAIL | O2P_CALL | O2P_STOP | O2P_BRANCH)) && !(q.def & d)) {
                    bool good = false;
                    for (uint32_t f = 0u; f < 2u && !good; f++) {
                        t = R.ops[a];
                        if ((f ? t.r2 : t.r1) != S) continue;
                        if (f) t.r2 = D; else t.r1 = D;
                        const O2Du p = oxc_du(t);
                        good = p.use == q.use && p.def == ((q.def & ~s) | d) && p.prop == q.prop;
                    }
                    if (good) { R.ops[a] = t; R.rename(S, D, a + 1u, c - 1u, true); R.kill(c); R.relive(a, c); return true; }
                }
            }
        }
    }
    // the first op that touches D turns round
    uint32_t k = c + 1u; bool mem = false, adr = false;
    const uint32_t ar = (load && !con) ? O2_G(o.r2) | (ir_has_idx(o) ? O2_G(ir_idx_reg(o)) : 0u) : 0u;
    for (; k < R.e && k <= c + OXC_SPAN; k++) {
        if (oxc_none(R.ops[k])) continue;
        const O2Du q = oxc_du(R.ops[k]);
        if ((q.use | q.def) & d) break;
        if (R.ops[k].op == IR_JCC && (R.live((uint32_t)R.ops[k].imm) & d)) return false;
        if (q.prop & (O2P_BAIL | O2P_CALL)) return false;
        int32_t u = 0, v = 0;
        if (q.def & (s | ar)) adr = true;
        if (load && !con && o2k_mem_write(R.ops[k], q, u, v) != 0) mem = true;
    }
    if (k >= R.e || k > c + OXC_SPAN || adr || mem) return false;
    const IrOp q = R.ops[k]; uint8_t m, f;
    if (!oxc_comm(q, x, m, f) || (q.flags & 0x30u) || q.r1 != D || q.r2 == D || !oxc_reg(q.r2, x) || q.r2 == S) return false;
    const uint8_t T = q.r2; const uint32_t t = oxc_bit(T, x);
    if (R.out(k) & t) return false;
    IrOp w = q; w.r1 = T; w.r2 = S;
    if (load) {
        const bool dbl = con ? o.r2 == FPC_MOVSD : o.op == IR_MOVSD_XM;
        if (dbl != (q.op == IR_ADDSD || q.op == IR_MULSD) || (!con && !(o.flags & IR_FL_PLAIN))) return false;
        w = o; w.r1 = T; w.flags = (uint8_t)((o.flags & ~0xC1u) | (q.flags & 0xC1u));
        if (con) w.r2 = f; else w.op = m;
    }
    const auto fin = [&](uint32_t a, uint32_t b) { R.kill(c); R.relive(a < c ? a : c, b); return true; };
    // T goes on with the result
    if (z != OXC_NO && R.free(t, k, z) && R.rename(D, T, k + 1u, z, false)) { R.rename(D, T, k + 1u, z, true); R.ops[k] = w; return fin(c, z); }
    // or T's value is made in D from its beginning
    const uint32_t a = R.first(t, k);
    if (a == OXC_NO || (R.out(a) & d & (a < c ? ~0u : 0u))) return false;
    if (a < c ? !R.free(d, a, c) : false) return false;
    if (!R.rename(T, D, a + 1u, k - 1u, false)) return false;
    if (R.leaves(t | d, a, k)) return false;
    IrOp y = R.ops[a]; const O2Du p = oxc_du(y);
    if ((p.use & (t | (a > c ? d : 0u))) || (p.def & d) || (p.prop & (O2P_BAIL | O2P_CALL | O2P_STOP | O2P_BRANCH))) return false;
    bool good = false;
    for (uint32_t h = 0u; h < 2u && !good; h++) {
        y = R.ops[a];
        if ((h ? y.r2 : y.r1) != T) continue;
        if (h) y.r2 = D; else y.r1 = D;
        const O2Du e = oxc_du(y);
        good = e.use == p.use && e.def == ((p.def & ~t) | d) && e.prop == p.prop;
    }
    if (!good) return false;
    R.ops[a] = y;
    for (uint32_t j = a + 1u; j < k; j++) if (j != c && !oxc_none(R.ops[j])) { IrOp r; oxc_rename(R.ops[j], T, D, x, r); R.ops[j] = r; }
    w.r1 = D;
    R.ops[k] = w;
    return fin(a, k);
}
__host__ __device__ inline bool oxc_stops(const IrOp& o) { return o.op == IR_JMP || o.op == IR_JTAB || o.op == IR_RET || (o.op == IR_JCC && o.r1 == IR_CC_JTAB); }
__host__ __device__ __noinline__ void oxc_chunk(IrOp* ops, uint32_t* L, uint32_t n, uint32_t c_s, uint32_t c_e, uint32_t which) {
    uint32_t b = c_s;
    while (b < c_e) {
        if (b && !(ops[b].flags & 1u) && !oxc_stops(ops[b - 1u])) { b++; continue; }       // (the run of the lane in front)
        uint32_t e = b; uint32_t any = 0u;
        do { if (ops[e].op == IR_MOVAPS_XX || ops[e].op == IR_MOVSD_XM || ops[e].op == IR_MOVSS_XM || ops[e].op == IR_FPC) any |= 1u; else if (ops[e].op == IR_MOV_RR64) any |= 2u; e++; }
        while (e < n && !(ops[e].flags & 1u) && !oxc_stops(ops[e - 1u]));
        for (uint32_t v = 1u; v <= 2u; v++) {
            if (!(any & which & v)) continue;
            OxcRun R{ops, L, n, b, e, v == 1u};
            for (uint32_t pass = 0u; pass < 3u; pass++) {
                bool ch = false;
                for (uint32_t i = b; i < e; i++) if (oxc_try(R, i)) ch = true;
                if (!ch) break;
            }
        }
        b = e;
    }
}
template <class SY>
__device__ __noinline__ void oxc_stage(SY& sy, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ L, O2Pre* __restrict__ P, uint32_t c_s, uint32_t c_e, uint32_t which) {
    uint32_t my_any = 0u, my_asm = 0u;
    for (uint32_t i = c_s; i < c_e; i++) {
        if (ops[i].op == IR_MOVAPS_XX || ops[i].op == IR_MOV_RR64) my_any = 1u;
        if (ir_is_asm(ops[i].op) && !ir_asm_known(ops[i])) my_asm = 1u;
    }
    if (!sy.any(my_any != 0u) || sy.any(my_asm != 0u)) return;
    o2l_marks(sy, ops, n, c_s, c_e);
    for (uint32_t i = c_s; i < c_e; i++) { P[i] = o2_pre(ops[i], oxc_du(ops[i]), n); L[i] = 0u; }
    sy.sync();
    if (!o2k_livefix(sy, n, L, P, c_s, c_e)) return;
    oxc_chunk(ops, L, n, c_s, c_e, which);
    sy.sync();
}
