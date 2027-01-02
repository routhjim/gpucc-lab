#pragma once
// ============================================================
// A choice made by one bit of data, without a branch (O2_SW_BITSEL; GPUCC_BITSEL=0 switches it off). docs/combiner.md, "Choices by a bit".
// Included by gpu_ir_opt2.cuh; opt2_tail calls obs_stage behind the late folding.
//
//     i = 2 * i + 1; if (code & mask) ++i;             and c,m ; je S ; lea 1(i),i ; S:    ->   and c,m ; lea 1(i),t ; cmovne t,i
//     if (crc & 1) crc = crc >> 1 ^ P; else crc >>= 1;  test ; je A ; <arm> ; jmp B ; A: <arm> ; B:   ->   both arms, test, cmov
//
// The bits of codes, hashes and checksums are random to the branch predictor: every second guess is wrong, 15 cycles each. The
// conditional move costs one cycle and makes the result wait for the bit, which a guessed branch does not: a loss wherever the guess
// is mostly right. The compiler does not see the data, so only conditions that look like data are taken:
//   - a test of one bit: `and` / `test` of two different values, or of a value and a power of two, read by == 0 or != 0 only;
//   - the value tested was loaded from memory just before (not a scalar of the frame), or it is the value that the arms change (crc);
//     or the arm does nothing but set one bit (`if (carry) x |= 1;`);
//     a bit of a loop counter (`if (i & 1)`), a null test, a limit, an error code keep their branch.
// The arms: up to OBS_ARM ops without effects, in one result register; no load but of a scalar in the frame, nothing slow.
// Decisions first, by every lane on the unchanged code, then the rewriting.
// ============================================================
#define OBS_MAX 8u      // rewritten per chunk
#define OBS_ARM 4u      // ops per arm
#define OBS_NW  (2u * OBS_ARM + 5u)
struct OBSFix { uint32_t from, first, to, m; IrOp nw[OBS_NW]; };   // ops from+1..first-1 move one down when from < first; nw goes to first(-1)..to-1

// The op in front of `at` in the straight code, or n when there is none. (Code behind a conditional jump is straight code too with past_jcc.)
__device__ __forceinline__ uint32_t obs_prev(const IrOp* ops, uint32_t c_s, uint32_t at, uint32_t none, bool past_jcc) {
    while (at > c_s) {
        if (ops[at].flags & 1u) return none;
        at--;
        const uint8_t p = ops[at].op;
        if (p == IR_NOP || p == IR_FRAME_KILL) continue;
        if (p == IR_CLABEL || (!past_jcc && p == IR_JCC)) return none;
        return at;
    }
    return none;
}
// May op q run where the source would not run it, cheaply? (EFLAGS may be written, not read.)
__device__ __noinline__ bool obs_arm_op(const IrOp& q, const O2Du& d) {
    if (!(d.prop & O2P_PURE) || (d.prop & (O2P_BAIL | O2P_STOP | O2P_BRANCH | O2P_CALL | O2P_STACK | O2P_MAYFLAGS)) || (q.flags & 0x31u)) return false;
    if ((d.use & O2_FLAGS) || ((d.use | d.def) & O2_XMM_ALL) || (d.def & (O2_G(RBP) | O2_G(RSP)))) return false;
    switch (q.op) {
        case IR_MOV_RR64: case IR_MOV_RR32: case IR_MOVSX_RR8: case IR_MOVZX_RR8: case IR_MOVSX_RR16: case IR_MOVZX_RR16: case IR_MOVSXD_RR:
        case IR_MOV_RI64: case IR_MOV_RI32: case IR_LEA: case IR_LEA_IDX: case IR_LEA32:
        case IR_ADD_RR64: case IR_AND_RR64: case IR_OR_RR64: case IR_SUB_RR64: case IR_XOR_RR64:
        case IR_ADD_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_SUB_RR32: case IR_XOR_RR32:
        case IR_ADD_RI64: case IR_OR_RI64: case IR_AND_RI64: case IR_SUB_RI64: case IR_XOR_RI64:
        case IR_ADD_RI32: case IR_OR_RI32: case IR_AND_RI32: case IR_SUB_RI32: case IR_XOR_RI32:
        case IR_NEG64: case IR_NEG32: case IR_NOT64: case IR_NOT32:
        case IR_SHL_I64: case IR_SHR_I64: case IR_SAR_I64: case IR_SHL_I32: case IR_SHR_I32: case IR_SAR_I32:
            return true;
        // a scalar in the frame (an index could lead anywhere)
        case IR_MOV_RM64: case IR_MOV_RM32: case IR_MOVSXD_RM: case IR_MOVZX_RM8: case IR_MOVSX_RM8: case IR_MOVZX_RM16: case IR_MOVSX_RM16:
            return q.r2 == RBP && !ir_has_idx(q);
        default: return false;
    }
}
// Collects the ops of the arm in [a, b), what it writes, and what it reads of the values in front of it; false: not an arm
__device__ __noinline__ bool obs_arm(const IrOp* ops, uint32_t a, uint32_t b, bool lab, IrOp* out, uint32_t& k, uint32_t& def, uint32_t& use) {
    k = 0u; def = use = 0u;
    for (uint32_t x = a; x < b; x++) {
        IrOp q = ops[x];
        if ((q.flags & 1u) && !(lab && x == a)) return false;
        if (q.op == IR_NOP || q.op == IR_FRAME_KILL) continue;
        q.flags &= (uint8_t)~9u;
        if (lab && x == a) q.flags &= (uint8_t)~0xC0u;
        const O2Du d = o2_du(q);
        if (k == OBS_ARM || !obs_arm_op(q, d)) return false;
        use |= d.use & ~def; def |= d.def; out[k++] = q;
    }
    return k != 0u;
}
// The arm again with its result in T instead of R, appended to nw. What it reads of R in front of its first write is the old value.
__device__ __noinline__ bool obs_rename(const IrOp* arm, uint32_t k, uint8_t R, uint8_t T, IrOp* nw, uint32_t& m) {
    bool started = false;
    for (uint32_t a = 0u; a < k; a++) {
        const IrOp q = arm[a];
        const O2Du d = o2_du(q);
        IrOp t = q;
        if (!((d.use | d.def) & O2_G(R))) { nw[m++] = t; continue; }
        if (started) { if (!o2k_ren(q, d, R, T, false, t)) return false; nw[m++] = t; continue; }
        if (!(d.def & O2_G(R))) { nw[m++] = t; continue; }
        started = true;
        if (!(d.use & O2_G(R))) { if (!o2k_ren(q, d, R, T, false, t)) return false; nw[m++] = t; continue; }
        // reads and writes R: into T at once where an instruction can
        const int64_t v = (int64_t)(int32_t)(uint32_t)q.imm;
        if (q.op == IR_ADD_RI64 || q.op == IR_ADD_RI32) { nw[m++] = IrOp{(uint8_t)(q.op == IR_ADD_RI64 ? IR_LEA : IR_LEA32), T, R, 0, 0u, (uint64_t)v}; continue; }
        if ((q.op == IR_SUB_RI64 || q.op == IR_SUB_RI32) && v != -2147483648ll) { nw[m++] = IrOp{(uint8_t)(q.op == IR_SUB_RI64 ? IR_LEA : IR_LEA32), T, R, 0, 0u, (uint64_t)-v}; continue; }
        if ((q.op == IR_ADD_RR64 || q.op == IR_ADD_RR32) && q.r2 != RSP && q.r2 != R) { nw[m++] = IrOp{(uint8_t)(q.op == IR_ADD_RR64 ? IR_LEA_IDX : IR_LEA32), T, R, 0, ir_mk_idx(q.r2, 0u), 0ull}; continue; }
        t.r1 = T;
        const O2Du dt = o2_du(t);
        if (dt.use == d.use && dt.prop == d.prop && dt.def == ((d.def & ~O2_G(R)) | O2_G(T))) { nw[m++] = t; continue; }
        nw[m++] = IrOp{IR_MOV_RR64, T, R, 0, 0u, 0ull};
        if (!o2k_ren(q, d, R, T, false, t)) return false;
        nw[m++] = t;
    }
    return started;
}
// The op in front of `at` in the text, whatever jumps in between: only to guess what kind of value is tested, never to prove anything.
__device__ __forceinline__ uint32_t obs_before(const IrOp* ops, uint32_t c_s, uint32_t at, uint32_t none) {
    while (at > c_s) {
        at--;
        const uint8_t p = ops[at].op;
        if (p != IR_NOP && p != IR_FRAME_KILL && p != IR_CLABEL) return at;
    }
    return none;
}
// Is the condition of the jump at i one bit of a value that looks like data? fi = the op that sets the flags.
__device__ __noinline__ bool obs_bit(const IrOp* ops, uint32_t n, uint32_t c_s, uint32_t i, uint32_t result, bool far, uint32_t& fi) {
    fi = obs_prev(ops, c_s, i, n, false);
    if (fi == n || (ops[fi].flags & 0x30u)) return false;
    uint32_t at = fi;
    IrOp f = ops[fi];
    if ((f.op == IR_TEST_RR64 || f.op == IR_TEST_RR32) && f.r1 == f.r2) {      // the `and` may stand further up
        const uint8_t r = f.r1;
        for (uint32_t c = 0u;; c++) {
            at = far ? obs_before(ops, c_s, at, n) : obs_prev(ops, c_s, at, n, true);
            if (at == n || c == (far ? 24u : 4u)) return false;
            f = ops[at];
            const O2Du d = o2_du(f);
            if (d.prop & (O2P_BAIL | O2P_STOP | O2P_CALL)) return false;
            if (d.def & O2_G(r)) break;
        }
        if (f.r1 != r) return false;
    }
    uint32_t w;
    bool mem = false;
    switch (f.op) {
        case IR_AND_RR64: case IR_AND_RR32: case IR_TEST_RR64: case IR_TEST_RR32:
            if (f.r1 == f.r2) return false;
            w = O2_G(f.r1) | O2_G(f.r2); break;
        case IR_AND_RM64: case IR_AND_RM32: case IR_TEST_RM64: case IR_TEST_RM32:
            w = O2_G(f.r1); mem = true; break;
        case IR_AND_RI64: case IR_AND_RI32: case IR_TEST_MI32: case IR_TEST_MI8: {
            uint64_t v = f.imm;
            if (f.op == IR_TEST_MI32 || f.op == IR_TEST_MI8) v >>= 32;
            if (f.op != IR_AND_RI64) v &= 0xFFFFFFFFull;
            if (f.op == IR_TEST_MI8) v &= 0xFFull;
            if (v == 0ull || (v & (v - 1ull)) != 0ull) return false;
            mem = f.op == IR_TEST_MI32 || f.op == IR_TEST_MI8; w = mem ? 0u : O2_G(f.r1); break;
        }
        default: return false;
    }
    if (mem && (f.r2 != RBP || ir_has_idx(f))) return true;
    // where the value comes from
    for (uint32_t c = 0u; c < (far ? 40u : 16u) && w != 0u; c++) {
        at = far ? obs_before(ops, c_s, at, n) : obs_prev(ops, c_s, at, n, true);
        if (at == n) break;
        const IrOp q = ops[at];
        const O2Du d = o2_du(q);
        if (d.prop & (O2P_BAIL | O2P_STOP | O2P_CALL)) break;
        if (!(d.def & w)) continue;
        uint8_t b = 0; uint32_t ix = 0u; int32_t disp = 0, wd = 0;
        if (o2k_mem_read(q, b, ix, disp, wd)) { if (b != RBP || ix != 0u) return true; w &= ~d.def; continue; }
        if (d.use & result) return true;
        w = (w & ~d.def) | (d.use & 0xFFFFu);
    }
    return (w & result) != 0u;
}
// `if (carry) x |= 1;`: an arm that only sets one bit of its result. What decides it is data, whatever it is compared with.
__device__ __noinline__ bool obs_setbit(const IrOp* arm, uint32_t k) {
    uint32_t sets = 0u;
    for (uint32_t a = 0u; a < k; a++) switch (arm[a].op) {
        case IR_OR_RI64: case IR_OR_RI32: {
            const uint64_t v = arm[a].op == IR_OR_RI32 ? (uint64_t)(uint32_t)arm[a].imm : arm[a].imm;
            if (v == 0ull || (v & (v - 1ull)) != 0ull) return false;
            sets++; break;
        }
        case IR_MOV_RR64: case IR_MOV_RR32: case IR_MOVSX_RR8: case IR_MOVZX_RR8: case IR_MOVSX_RR16: case IR_MOVZX_RR16: case IR_MOVSXD_RR: break;
        default: return false;
    }
    return sets == 1u;
}
// `if (x * x + y * y < 1.0) n++;`: a count of how often two floating-point numbers compare so. Only when R is no part of an address nearby: there the branch lets
// the next load start before the comparison is done.
__device__ __noinline__ bool obs_counts(const IrOp* ops, uint32_t n, uint32_t c_s, uint32_t i, const IrOp* arm, uint32_t k, uint8_t R) {
    const uint32_t fi = obs_prev(ops, c_s, i, n, false);
    if (fi == n || (ops[fi].op != IR_UCOMISD && ops[fi].op != IR_UCOMISS && ops[fi].op != IR_UCOMISD_XM && ops[fi].op != IR_UCOMISS_XM)) return false;
    uint32_t steps = 0u;
    for (uint32_t a = 0u; a < k; a++) {
        const int64_t v = (int64_t)(int32_t)(uint32_t)arm[a].imm;
        switch (arm[a].op) {
            case IR_ADD_RI64: case IR_ADD_RI32: case IR_SUB_RI64: case IR_SUB_RI32: if (v != 1 && v != -1) return false; steps++; break;
            case IR_LEA: case IR_LEA32: if (ir_has_idx(arm[a]) || (v != 1 && v != -1)) return false; steps++; break;
            case IR_MOV_RR64: case IR_MOV_RR32: case IR_MOVSXD_RR: break;
            default: return false;
        }
    }
    if (steps != 1u) return false;
    for (uint32_t x = i > 200u ? i - 200u : 0u; x < n && x < i + 200u; x++) {
        const IrOp q = ops[x];
        if (ir_is_mem_op(q.op) && ((o2m_kind(q.op) >= 3u ? q.r1 : q.r2) == R || (ir_has_idx(q) && ir_idx_reg(q) == R))) return false;
    }
    return true;
}
__device__ __noinline__ bool obs_match(const IrOp* ops, const uint32_t* L, uint32_t n, uint32_t c_s, uint32_t c_e, uint32_t i, uint32_t lo, bool far, uint32_t saved, OBSFix& fx) {
    const IrOp jc = ops[i];
    const uint32_t ta = (uint32_t)jc.imm;
    if (jc.r1 > 15u || (jc.r1 & 14u) == 10u || (jc.flags & 0x71u) || ta <= i + 1u || ta > c_e || ta >= n || ta - i > 24u) return false;
    // ---- the arms: X behind the jump, Y at its target ----
    uint32_t jx = ta;                                       // the jump that ends X, when there is a Y
    do jx--; while (jx > i && (ops[jx].op == IR_NOP || ops[jx].op == IR_FRAME_KILL) && !(ops[jx].flags & 1u));
    const bool two = jx > i && ops[jx].op == IR_JMP;
    uint32_t to = ta;
    if (two) {
        to = (uint32_t)ops[jx].imm;
        if ((ops[jx].flags & 0x31u) || to <= ta || to > c_e || to >= n || to - ta > 16u) return false;
    }
    IrOp X[OBS_ARM], Y[OBS_ARM];
    uint32_t kx = 0u, ky = 0u, dx = 0u, ux = 0u, dy = 0u, uy = 0u;
    if (!obs_arm(ops, i + 1u, two ? jx : ta, false, X, kx, dx, ux)) return false;
    if (two && !obs_arm(ops, ta, to, true, Y, ky, dy, uy)) return false;
    const uint32_t lt = L[to];
    if (lt & O2_FLAGS) return false;
    const uint32_t live = (dx | dy) & 0xFFFFu & lt;
    if (live == 0u || (live & (live - 1u)) != 0u) return false;
    if (two && (!(dx & live) || !(dy & live))) return false;
    uint8_t R = 0u; while (!((live >> R) & 1u)) R++;
    // (the value tested is also the one the arms change, when they read it: crc)
    uint32_t fi = n;
    const bool eq = (jc.r1 & 14u) == 4u;
    if (!eq || !obs_bit(ops, n, c_s, i, ((ux | uy) & live), far, fi)) {
        if (two || !(obs_setbit(X, kx) || obs_counts(ops, n, c_s, i, X, kx, R))) return false;
        fi = obs_prev(ops, c_s, i, n, false);
        if (fi == n || (ops[fi].flags & 0x30u) || !(o2_du(ops[fi]).def & O2_FLAGS) || (o2_du(ops[fi]).def & 0xFFFFu) || (o2_du(ops[fi]).prop & (O2P_BAIL | O2P_STOP | O2P_BRANCH | O2P_CALL | O2P_STACK))) return false;
    }
    if (fi < lo) return false;
    if (two) {                                              // nobody else may come to Y
        for (uint32_t x = 0u; x < n; x++)
            if (x != i && (ops[x].op == IR_JMP || ops[x].op == IR_JCC) && (uint32_t)ops[x].imm > i && (uint32_t)ops[x].imm < to) return false;
    }
    const IrOp f = ops[fi];
    const O2Du df = o2_du(f);
    // ---- a register for the second value, and one for the value tested ----
    // (saved: registers the function has to restore anyway, since they are in its mask)
    const uint8_t cand[14] = {R11, R10, R9, R8, RDI, RSI, RDX, RCX, RAX, RBX, R12, R13, R14, R15};
    const uint32_t pi = obs_prev(ops, c_s, fi, n, false);
    const IrOp p = (pi != n && pi >= lo) ? ops[pi] : IrOp{IR_NOP, 0, 0, 0, 0u, 0ull};
    const O2Du dp = o2_du(p);
    uint8_t T = 0xFFu, T2 = 0xFFu;
    if (far && !two) {                                      // `.. ; add a, R` with a dead behind it: the sum may stand in a
        const IrOp q = X[kx - 1u];
        bool ok = (q.op == IR_ADD_RR64 || q.op == IR_ADD_RR32) && q.r1 == R && q.r2 != R && q.r2 < 16u && q.r2 != RSP && q.r2 != RBP && !(lt & O2_G(q.r2)) && (dx & O2_G(q.r2));
        for (uint32_t a = 0u; a + 1u < kx && ok; a++) if (o2_du(X[a]).def & O2_G(R)) ok = false;
        if (ok) T = q.r2;
    }
    for (int c = 0; c < 14; c++) if ((c < 9 || (saved & O2_G(cand[c]))) && !((lt | dx | dy | ux | uy | df.use | df.def | dp.use | dp.def) & O2_G(cand[c]))) { if (T == 0xFFu) T = cand[c]; else { T2 = cand[c]; break; } }
    // none left: the one the test itself spoils (`mov c,a ; and m,a`, read by the jump alone), behind the test or with the test on c
    if (T == 0xFFu && f.r1 < 16u && (df.def & O2_G(f.r1)) && !((lt | dx | dy | ux | uy) & O2_G(f.r1)) && p.op == IR_MOV_RR64 && p.r1 == f.r1) T = f.r1;
    // or one the arm works in and is through with when it makes the result (`movsbq dil,rax ; or 1,eax ; movsbq al,rdi`: the last into rax)
    for (uint32_t d = (T == 0xFFu && !two) ? dx & 0xFFFFu & ~(lt | O2_G(R) | O2_G(RBP) | O2_G(RSP)) : 0u; d != 0u; d &= d - 1u) {
        const uint8_t c = (uint8_t)__builtin_ctz(d);
        if ((df.use & O2_G(c)) && c != f.r1) continue;
        uint32_t s = 0u;
        while (s < kx && !(o2_du(X[s]).def & O2_G(R))) s++;
        bool ok = s < kx && !(o2_du(X[s]).use & O2_G(R)) && !(o2_du(X[s]).def & O2_G(c));
        for (uint32_t a = s + 1u; a < kx && ok; a++) if ((o2_du(X[a]).use | o2_du(X[a]).def) & O2_G(c)) ok = false;
        if (ok) { T = c; break; }
    }
    bool tight = false;                                     // T is a register of the test itself: only while the test stays in front
    if (T == 0xFFu && far)
        for (int c = 0; c < 9; c++) if (!((lt | dx | dy | ux | uy) & O2_G(cand[c]))) { T = cand[c]; tight = true; break; }
    if (T == 0xFFu) return false;
    // ---- the new code: the renamed arm, the other one, the test if they spoil the flags, the move ----
    IrOp* const nw = fx.nw + 1;                             // (the first place: for the value tested, see below)
    uint32_t m = 0u;
    if (!obs_rename(two ? Y : X, two ? ky : kx, R, T, nw, m)) return false;
    uint32_t dn = 0u, un = 0u;
    for (uint32_t a = 0u; a < m; a++) { const O2Du d = o2_du(nw[a]); un |= d.use & ~dn; dn |= d.def; }
    if (two) {
        if (dn & 0xFFFFu & ux) return false;
        for (uint32_t a = 0u; a < kx; a++) nw[m++] = X[a];
        dn |= dx; un |= ux;
    }
    uint32_t first = i;
    bool front = false;
    if ((dn & O2_FLAGS) && tight) return false;
    if (dn & O2_FLAGS) {
        IrOp t = f;
        first = fi;
        if (df.def & 0xFFFFu & un) return false;
        if (df.use & dn & 0xFFFFu) {
            // the arms write a register of the test. `mov c,a ; and m,a` with a dead: `test m,c` behind the arms, or the same in another register
            const uint8_t a = f.r1;
            const bool rr = f.op == IR_AND_RR64 || f.op == IR_AND_RR32, rm = f.op == IR_AND_RM64 || f.op == IR_AND_RM32;
            if (!rr && !rm && f.op != IR_AND_RI64 && f.op != IR_AND_RI32) return false;
            if (!(O2_G(a) & dn) || (ops[fi].flags & 1u) || (dp.prop & (O2P_BAIL | O2P_STOP | O2P_BRANCH | O2P_CALL | O2P_STACK | O2P_MAYFLAGS)) || (p.flags & 0x30u)) return false;
            if (dp.def != O2_G(a) || (dp.use & O2_G(a)) || (un & O2_G(a)) || ((lt & O2_G(a)) && !(two && a == R))) return false;
            if (df.use & ~O2_G(a) & dn) return false;
            if (rm ? (f.r2 == a || (ir_has_idx(f) && ir_idx_reg(f) == a)) : (rr && f.r2 == a)) return false;
            if (p.op == IR_MOV_RR64 && (rr || rm) && !(dn & O2_G(p.r2))) {
                t.r1 = p.r2;
                t.op = (uint8_t)(f.op == IR_AND_RR64 ? IR_TEST_RR64 : f.op == IR_AND_RR32 ? IR_TEST_RR32 : f.op == IR_AND_RM64 ? IR_TEST_RM64 : IR_TEST_RM32);
            } else {
                if (T2 == 0xFFu || !o2k_ren(p, dp, a, T2, false, fx.nw[0])) return false;
                t.r1 = T2; front = true;
                fx.nw[0].flags &= (uint8_t)~0xC9u;
            }
            first = pi;
        }
        nw[m] = t; nw[m++].flags &= (uint8_t)~0xC9u;
    }
    nw[m++] = IrOp{IR_CMOV64, R, T, 0, 0u, (uint64_t)(two ? jc.r1 : (uint8_t)(jc.r1 ^ 1u))};
    if (front) m++;
    else for (uint32_t a = 0u; a < m; a++) fx.nw[a] = nw[a];
    uint32_t slots = 0u;
    for (uint32_t x = first; x < to; x++) if (ops[x].op != IR_FRAME_KILL) slots++;
    fx.from = fx.first = first; fx.to = to; fx.m = m;
    if (m > slots + 1u) return false;
    if (m == slots + 1u) {                                  // one short: an empty place a little further up
        uint32_t z = first;
        for (uint32_t c = 0u;; c++) {
            if (z <= lo || z <= c_s || c == 12u || (ops[z].flags & 1u)) return false;
            z--;
            if (ops[z].op == IR_NOP) break;
            if (ops[z].op == IR_FRAME_KILL || ops[z].op == IR_CLABEL || (o2_du(ops[z]).prop & (O2P_BAIL | O2P_STOP | O2P_BRANCH | O2P_CALL | O2P_STACK))) return false;
        }
        fx.from = z;
    }
    return true;
}
template <class SY>
__device__ __noinline__ void obs_stage(SY& sy, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ L, O2Pre* __restrict__ P, uint32_t c_s, uint32_t c_e, bool far, const IrFuncMeta* fm) {
    uint32_t my_any = 0u;
    for (uint32_t i = c_s; i < c_e; i++) if (ops[i].op == IR_JCC && ops[i].r1 <= 15u && (uint32_t)ops[i].imm > i && (uint32_t)ops[i].imm - i <= 24u) my_any = 1u;
    if (!sy.any(my_any != 0u)) return;
    o2l_marks(sy, ops, n, c_s, c_e);
    if (!o2k_liveness(sy, ops, n, L, P, c_s, c_e)) return;
    const uint32_t cm = far && fm ? (uint32_t)fm->used_callee_mask : 0u;      // (what the function restores at its end anyway)
    const uint32_t saved = ((cm & 1u) ? O2_G(RBX) : 0u) | ((cm & 2u) ? O2_G(R12) : 0u) | ((cm & 4u) ? O2_G(R13) : 0u) | ((cm & 8u) ? O2_G(R14) : 0u) | ((cm & 16u) ? O2_G(R15) : 0u);
    OBSFix fx[OBS_MAX]; uint32_t nf = 0u, lo = c_s;
    for (uint32_t i = c_s; i < c_e && nf < OBS_MAX; i++)
        if (ops[i].op == IR_JCC && obs_match(ops, L, n, c_s, c_e, i, lo, far, saved, fx[nf])) { lo = fx[nf].to; i = lo - 1u; nf++; }
    sy.sync();
    for (uint32_t k = 0u; k < nf; k++) {
        const OBSFix& q = fx[k];
        uint32_t x = q.from;
        for (; x + 1u < q.first; x++) { const IrOp o = ops[x + 1u]; const uint8_t keep = (uint8_t)(ops[x].flags & 0xC9u); ops[x] = o; ops[x].flags = (uint8_t)((o.flags & ~0xC9u) | keep); }
        for (uint32_t w = 0u; x < q.to; x++) {
            if (ops[x].op == IR_FRAME_KILL) continue;
            const uint8_t keep = (uint8_t)(ops[x].flags & (x <= q.first ? (ops[x].op == IR_JCC ? 9u : 0xC9u) : 9u));
            if (w < q.m) { ops[x] = q.nw[w++]; ops[x].flags |= keep; }
            else ops[x] = IrOp{IR_NOP, 0, 0, keep, 0u, 0ull};
        }
    }
    sy.sync();
}
