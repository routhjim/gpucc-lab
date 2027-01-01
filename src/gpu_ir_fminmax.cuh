#pragma once
// ============================================================
// Smallest / largest value with its place, without a branch (O2_SW_FMIN; GPUCC_FMIN=0 switches it off). docs/gaps.md.
// Included by gpu_ir_opt2.cuh; opt2_tail calls o2n_stage first.
//
//     if (x < best) { best = x; place = p; }            ucomisd best,x ; jbe S ; mov place,p ; movsd best,x ; S:
//                                                  ->   ucomisd best,x ; cmova place,p ; minsd x,best ; movsd best,x
//
// A search loop takes that branch at random places; each wrong guess costs more than a dozen cycles.
//
// The value is the source's in every case. `ucomisd A,B ; jbe` runs the arm exactly when A > B, and not when one is a NaN. minsd D,S is
// D < S ? D : S, that is S when they are equal (0.0 and -0.0 are) or one is a NaN; maxsd the same with >. So with D = the new value
// and S = the best one so far, the best one stays whenever the arm would not have run. `<=` has no such instruction (with a
// NaN it would take the wrong one): those arms stay.
//
// Done only
//   - in a loop, when the arm is one floating-point copy, into a register or a frame slot, and up to three copies between general
//     registers, and what it copies is one side of the compare and what it overwrites the other;
//   - when nothing else in the loop writes the best value: `t = a / b; if (t > limit) t = limit;` is no search. That branch is mostly
//     guessed right, and without it everything behind waits for both values (power: 6% slower);
//   - when nothing else in the loop reads the general registers it writes. A conditional move makes its result wait for the
//     compare; were it the address of the next load, every iteration would wait, where a guessed branch does not (seen in xz).
// Decisions first, by every lane on the unchanged code, then the rewriting.
// ============================================================
#define O2N_MAX  8u     // rewritten per chunk
#define O2N_SPAN 1024u  // longest way to the end of the loop, in IR ops
struct O2NFix { uint32_t i, ta, m; IrOp nw[7]; };

// Do XMM registers a and b hold the same scalar in front of op `at`, by a copy in the straight code before it?
__device__ __noinline__ bool o2n_same(const IrOp* ops, uint32_t c_s, uint32_t at, uint8_t a, uint8_t b) {
    if (a == b) return true;
    for (uint32_t k = at, c = 0u; k > c_s && c < 12u;) {
        if (ops[k].flags & 1u) return false;
        k--;
        const IrOp o = ops[k];
        if (o.op == IR_NOP || o.op == IR_FRAME_KILL) continue;
        c++;
        if (o.op == IR_MOVAPS_XX && ((o.r1 == a && o.r2 == b) || (o.r1 == b && o.r2 == a))) return true;
        const O2Du du = o2_du(o);
        if (o.op == IR_CLABEL || (du.prop & (O2P_BAIL | O2P_STOP | O2P_BRANCH | O2P_CALL)) || (du.def & (o2_x(a) | o2_x(b)))) return false;
    }
    return false;
}
// Was register a loaded from frame slot d in the straight code in front of op `at`, with nothing stored since?
__device__ __noinline__ bool o2n_from_slot(const IrOp* ops, uint32_t c_s, uint32_t at, uint8_t a, uint64_t d, uint8_t ld) {
    for (uint32_t k = at, c = 0u; k > c_s && c < 12u;) {
        if (ops[k].flags & 1u) return false;
        k--;
        const IrOp o = ops[k];
        if (o.op == IR_NOP || o.op == IR_FRAME_KILL) continue;
        c++;
        if (o.op == ld && o.r1 == a && o.r2 == RBP && !ir_has_idx(o) && !(o.flags & 0x30u) && (uint32_t)o.imm == (uint32_t)d) return true;
        const O2Du du = o2_du(o);
        if (o.op == IR_CLABEL || (du.prop & (O2P_BAIL | O2P_STOP | O2P_BRANCH | O2P_CALL)) || (du.def & o2_x(a)) || o2l_is_store(o.op) || o.op == IR_VEX) return false;
    }
    return false;
}
// Is op x one of the loads directly behind a call that bring back what was stored in front of it (gpu_ir_xslot.cuh)? That makes no new value.
__device__ __noinline__ bool o2n_reload(const IrOp* ops, uint32_t lo, uint32_t x) {
    for (uint32_t k = x + 1u, c = 0u; k-- > lo && c < 40u; c++) {
        const IrOp o = ops[k];
        if (k != x && o.op == IR_NOP) continue;
        const bool fp = o.op == IR_MOVSD_XM || o.op == IR_MOVSS_XM;
        if ((fp || (k != x && (o.op == IR_MOV_RM64 || o.op == IR_MOV_RM32 || o.op == IR_MOVSXD_RM))) && o.r2 == RBP && !ir_has_idx(o)) continue;   // (general registers come back there too)
        return k != x && (o.op == IR_CALL_SYM || o.op == IR_CALL_R64);
    }
    return false;
}
__device__ __noinline__ bool o2n_match(const IrOp* ops, const uint32_t* L, uint32_t n, uint32_t c_s, uint32_t c_e, uint32_t i, O2NFix& fx) {
    const IrOp jc = ops[i];
    const uint32_t ta = (uint32_t)jc.imm;
    if (jc.op != IR_JCC || jc.r1 != 6u /* BE */ || (jc.flags & 0x71u) || ta <= i + 1u || ta > c_e || ta >= n || ta - i > 24u) return false;
    uint32_t ci = i;
    do { if (ci == c_s || ((ops[ci].flags & 1u) && ci != i)) return false; ci--; } while (ops[ci].op == IR_NOP || ops[ci].op == IR_FRAME_KILL);
    const IrOp cmp = ops[ci];
    if ((cmp.op != IR_UCOMISD && cmp.op != IR_UCOMISS) || (cmp.flags & 0x30u) || cmp.r1 == cmp.r2 || cmp.r1 > 13u || cmp.r2 > 13u) return false;
    const bool sd = cmp.op == IR_UCOMISD;
    // ---- the arm ----
    uint32_t slots = 1u, ng = 0u, nf = 0u, gdef = 0u, guse = 0u;
    IrOp g[3], f{};
    for (uint32_t x = i + 1u; x < ta; x++) {
        const IrOp q = ops[x];
        if (q.flags & 1u) return false;
        if (q.op == IR_FRAME_KILL) continue;
        slots++;
        if (q.op == IR_NOP) continue;
        if (q.flags & 0x30u) return false;
        if (q.op == IR_MOV_RR64 && q.r1 < 16u && q.r1 != RSP && q.r1 != RBP && q.r2 != RSP) {
            if (ng == 3u) return false;
            g[ng++] = q; gdef |= O2_G(q.r1); guse |= O2_G(q.r2);
        } else if (q.op == IR_MOVAPS_XX || (q.op == (sd ? IR_MOVSD_MX : IR_MOVSS_MX) && q.r1 == RBP && !ir_has_idx(q))) {
            if (nf++ != 0u) return false;
            f = q;
        } else return false;
    }
    if (nf != 1u) return false;
    const uint32_t lt = L[ta];
    if (lt & O2_FLAGS) return false;
    const uint8_t Y = f.r2;
    if (Y > 13u || (f.op == IR_MOVAPS_XX && f.r1 > 13u)) return false;
    // which side is new, which is the best so far
    bool lo;
    if (o2n_same(ops, c_s, ci, Y, cmp.r2)) lo = true; else if (o2n_same(ops, c_s, ci, Y, cmp.r1)) lo = false; else return false;
    const uint8_t best = lo ? cmp.r1 : cmp.r2;
    if (best == Y) return false;
    if (!(f.op == IR_MOVAPS_XX ? o2n_same(ops, c_s, ci, f.r1, best) : o2n_from_slot(ops, c_s, ci, best, f.imm, (uint8_t)(sd ? IR_MOVSD_XM : IR_MOVSS_XM)))) return false;
    // ---- the loop around it: the first jump back over the arm; nothing else in there reads what the arm writes ----
    uint32_t e = ta, h = n;
    for (; e < n && e - ta < O2N_SPAN; e++)
        if ((ops[e].op == IR_JMP || ops[e].op == IR_JCC) && (uint32_t)ops[e].imm <= ci) { h = (uint32_t)ops[e].imm; break; }
    if (h == n || e - h > 2u * O2N_SPAN) return false;
    for (uint32_t x = h; x <= e; x++) {
        if ((x > i && x < ta) || ops[x].op == IR_NOP) continue;
        const O2Du dx = o2_du(ops[x]);
        if (dx.use & gdef) return false;
        // the best so far is made anew in the loop: no search, but a limit put on one value
        if (f.op == IR_MOVAPS_XX ? (dx.def & o2_x(f.r1)) != 0u && x != ci && !(dx.prop & O2P_CALL) && !o2n_reload(ops, h, x)
                                 : o2l_is_store(ops[x].op) && ops[x].r1 == RBP && !ir_has_idx(ops[x]) && (uint32_t)ops[x].imm == (uint32_t)f.imm) return false;
    }
    // ---- the new code ----
    uint32_t m = 0u;
    for (uint32_t k = 0u; k < ng; k++) fx.nw[m++] = IrOp{IR_CMOV64, g[k].r1, g[k].r2, 0, 0u, 7ull /* A */};
    uint8_t T = Y;
    if (lt & o2_x(Y)) {
        const uint32_t busy = lt | o2_x(Y) | o2_x(cmp.r1) | o2_x(cmp.r2) | (f.op == IR_MOVAPS_XX ? o2_x(f.r1) : 0u);
        T = 0xFFu;
        for (uint8_t r = 0u; r < 14u; r++) if (!(busy & o2_x(r))) { T = r; break; }
        if (T == 0xFFu) return false;
        fx.nw[m++] = IrOp{IR_MOVAPS_XX, T, Y, 0, 0u, 0ull};
    }
    fx.nw[m++] = IrOp{(uint8_t)(lo ? (sd ? IR_MINSD : IR_MINSS) : (sd ? IR_MAXSD : IR_MAXSS)), T, best, 0, 0u, 0ull};
    f.r2 = T; f.flags &= (uint8_t)IR_FL_PLAIN;
    fx.nw[m++] = f;
    if (m > slots) return false;
    fx.i = i; fx.ta = ta; fx.m = m;
    return true;
}
template <class SY>
__device__ __noinline__ void o2n_stage(SY& sy, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ L, O2Pre* __restrict__ P, uint32_t c_s, uint32_t c_e, bool marks_ok) {
    uint32_t my_any = 0u;
    for (uint32_t i = c_s; i < c_e; i++) if ((ops[i].op == IR_UCOMISD || ops[i].op == IR_UCOMISS) && ops[i].r1 != ops[i].r2) my_any = 1u;
    if (!sy.any(my_any != 0u)) return;
    if (!marks_ok) o2l_marks(sy, ops, n, c_s, c_e);
    if (!o2k_liveness(sy, ops, n, L, P, c_s, c_e)) return;
    O2NFix fx[O2N_MAX]; uint32_t nf = 0u;
    for (uint32_t i = c_s; i < c_e && nf < O2N_MAX; i++)
        if (ops[i].op == IR_JCC && o2n_match(ops, L, n, c_s, c_e, i, fx[nf])) { i = fx[nf].ta - 1u; nf++; }
    sy.sync();
    for (uint32_t k = 0u; k < nf; k++) {
        uint32_t w = 0u;
        for (uint32_t x = fx[k].i; x < fx[k].ta; x++) {
            if (ops[x].op == IR_FRAME_KILL) continue;
            const uint8_t keep = (uint8_t)(ops[x].flags & 9u);
            if (w < fx[k].m) { ops[x] = fx[k].nw[w++]; ops[x].flags |= keep; }
            else { ops[x] = IrOp{IR_NOP, 0, 0, keep, 0u, 0ull}; }
        }
    }
    sy.sync();
}
