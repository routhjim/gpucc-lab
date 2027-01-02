#pragma once
// ============================================================
// A value computed again behind a branch or a join is kept (O2_SW_GVN; GPUCC_GVN=0 switches it off). docs/gaps.md.
// Included by gpu_ir_opt2.cuh; o2u_stage (gpu_ir_blockcse.cuh) calls o2g_func for functions of up to O2G_MAXN ops and does its own work on longer ones.
//
//     if (q[i * w + j] == 0) return 1;  if (q[i * w + j + 1] == 3) return 2;  q[i * w + j] = 5;
//
// gpu_ir_blockcse.cuh numbers the values of one straight run and forgets them at the next label. Here a run begins with what is known at the place all ways
// into it come from. For a run t let R be the smallest stretch of code that holds every way into t since some run d in front of it, closed under jumps: no
// op outside R and d jumps into R. Then d dominates t, every way from the first exit of d into R (the cut) to t stays in R, and a register that nothing in R
// writes still has the value it had at the cut. For the head of a loop R holds the loop. Registers that R writes get a new number at t.
//
// A number names what one op computed when it ran last. Two ops with the same operation on the same numbers compute the same, so the second one can take the
// result of the first where that one lies on the way: in the same run in front of it, in d in front of the cut, in the run in front of d, and so on.
// The value goes into a frame slot of its own behind the op that computes it first, and the later ones become loads; k_vreg gives slots registers.
// A value is not kept for a place that runs less often (by loop depth) than the one that computes it.
// ============================================================
#define O2G_MAXN   12000u    // longest function, in IR ops: one lane does the work
#define O2G_SPAN   500u     // longest R
#define O2G_SHARED O2U_SLOTS
#define O2G_SLOTS  48u      // the first O2G_SHARED for values used only in their own run, the others for one value each
#define O2G_HEADS  256u     // W: heads of the hash chains, then registers at the start of O2G_STATES runs with the run's index
#define O2G_STATES 44u
#define O2G_NONE   0xFFFFFFFFu
#define O2G_CROSS  0x800000u
#define O2G_RES(i) P[i].use     // the number r1 holds behind the op (0: see o2g_fresh)
#define O2G_RS(i)  P[i].def     // the first op of its run; at a first op: the cut + 1, 0 if nothing is known at its start
#define O2G_SRC(i) P[i].nx      // at a first op: distance back to the first op that leads here << 16 | distance ahead to the last one (0xFFFF: farther)
__device__ __forceinline__ uint32_t o2g_fresh(uint32_t i, uint32_t r) { return 0x80000000u | (i << 4) | r; }
__device__ __forceinline__ bool o2g_first(const IrOp* ops, uint32_t i) { return i == 0u || (ops[i].flags & 1u) || ops[i].op == IR_CLABEL; }
__device__ __forceinline__ uint32_t o2g_run(const IrOp* ops, const O2Pre* P, uint32_t i) { return o2g_first(ops, i) ? i : O2G_RS(i); }
__device__ __noinline__ uint32_t o2g_end(const IrOp* ops, uint32_t n, uint32_t t) {
    uint32_t e = t + 1u;
    if (!o2u_end(ops[t])) while (e < n && e - t < O2U_SPAN && !o2g_first(ops, e)) { e++; if (o2u_end(ops[e - 1u])) break; }
    return e;
}
// Finds d, the cut and the end of R for run t. Returns false if there is none near enough.
__device__ __noinline__ bool o2g_region(const IrOp* __restrict__ ops, const O2Pre* __restrict__ P, uint32_t n, uint32_t t, uint32_t& d, uint32_t& cut, uint32_t& hi) {
    if (t == 0u || ops[t].op == IR_CLABEL) return false;
    uint32_t lo = t; hi = t; d = t;
    for (uint32_t guard = 0u; guard < 12u; guard++) {
        uint32_t nlo = lo;
        for (uint32_t u = guard == 0u ? t : d + 1u; u <= hi && u < n; u++) {
            if (!o2g_first(ops, u)) continue;
            if (ops[u].op == IR_CLABEL) return false;
            const uint32_t b = O2G_SRC(u) >> 16, a = O2G_SRC(u) & 0xFFFFu;
            if (b == 0xFFFFu || a == 0xFFFFu) return false;
            if (b != 0u && u - b < nlo) nlo = u - b;
            if (a != 0u && u + a > hi) { hi = u + a; if (hi - t > O2G_SPAN) return false; }
        }
        if (nlo >= t) return false;                    // (only from behind: never reached)
        const uint32_t nd = o2g_run(ops, P, nlo);
        if (nd == O2G_NONE || t - nd > O2G_SPAN) return false;
        if (guard != 0u && nd == d) break;
        d = nd; lo = nlo;
        if (guard == 11u) return false;
    }
    const uint32_t e = o2g_end(ops, n, d);
    cut = e - 1u;
    for (uint32_t i = d; i < e; i++) if (ops[i].op == IR_JCC || ops[i].op == IR_JMP) { const uint32_t x = (uint32_t)ops[i].imm; if (x > d && x <= hi) { cut = i; break; } }
    return true;
}
// The registers behind op `to` of run d, from those at its start.
__device__ __noinline__ void o2g_replay(const IrOp* __restrict__ ops, const O2Pre* __restrict__ P, uint32_t d, uint32_t to, uint32_t* __restrict__ vn) {
    for (uint32_t i = d; i <= to; i++) {
        const IrOp o = ops[i];
        if (o.op == IR_NOP || o.op == IR_FRAME_KILL) continue;
        for (uint32_t m = o2_du(o).def & 0xFFFFu; m; m &= m - 1u) { const uint32_t r = (uint32_t)__builtin_ctz(m); vn[r] = o2g_fresh(i, r); }
        if (O2G_RES(i) != 0u && o.r1 < 16u) vn[o.r1] = O2G_RES(i);
    }
}
// As o2u_form, and 9 r1 = r2 * constant, 10 r1 = f(r1), 11 r1 = f(r1, CL), 12 the address of a named object, 13 a constant
__device__ __forceinline__ uint32_t o2g_form(const IrOp& o) {
    switch (o.op) {
        case IR_XOR_RR64: case IR_XOR_RR32: return 3u;
        case IR_XOR_RI64: case IR_XOR_RI32: return 4u;
        case IR_IMUL_RRI64: case IR_IMUL_RRI32: return 9u;
        case IR_NEG64: case IR_NOT64: case IR_NEG32: case IR_NOT32: return 10u;
        case IR_SHL_CL64: case IR_SHR_CL64: case IR_SAR_CL64: case IR_SHL_CL32: case IR_SHR_CL32: case IR_SAR_CL32: return o.r1 != RCX ? 11u : 0u;
        case IR_LEA_RIP_RELOC: case IR_MOV_RIP_GOT: return 12u;
        case IR_MOV_RI64: case IR_MOV_RI32: return 13u;
        default: return o2u_form(o);
    }
}
// 32-bit operations read the low halves only, which an extension from 32 bits leaves as they are; and they clear the upper half themselves.
__device__ __forceinline__ uint32_t o2g_low(const uint32_t* S, uint32_t v) {
    while (v != 0u && v < O2U_SEEN && ((O2U_KEY(v - 1u) & 0xFFu) == IR_MOV_RR32 || (O2U_KEY(v - 1u) & 0xFFu) == IR_MOVSXD_RR)) v = O2U_V1(v - 1u);
    return v;
}
__device__ __forceinline__ bool o2g_op32(uint32_t op) {
    switch (op) {
        case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_IMUL_RR32: case IR_ADD_RI32: case IR_SUB_RI32: case IR_AND_RI32: case IR_OR_RI32: case IR_XOR_RR32: case IR_XOR_RI32: case IR_NEG32: case IR_NOT32: case IR_SHL_I32: case IR_SHR_I32: case IR_SAR_I32: case IR_IMUL_RRI32: case IR_SHL_CL32: case IR_SHR_CL32: case IR_SAR_CL32: case IR_MOV_RR32: case IR_MOVZX_RR8: case IR_MOVZX_RR16: return true;
        default: return false;
    }
}
// What is known of the upper half of value v: 1 it is zero, 2 it repeats bit 31
__device__ __noinline__ uint32_t o2g_ext(const IrOp* ops, uint32_t v) {
    if (v == 0u || (v & 0xC0000000u) == 0xC0000000u || (v & 0xC0000000u) == O2U_SEEN) return 0u;
    const bool fresh = (v >> 31) != 0u; const IrOp p = ops[fresh ? (v & 0x3FFFFFFFu) >> 4 : v - 1u];
    if (fresh && p.r1 != (v & 15u)) return 0u;
    switch (p.op) {
        case IR_MOVZX_RR8: case IR_MOVZX_RR16: case IR_MOVZX_RM8: case IR_MOVZX_RM16: return 3u;
        case IR_AND_RI32: return (int32_t)(int64_t)p.imm >= 0 ? 3u : 1u;
        case IR_MOVSXD_RR: case IR_MOVSXD_RM: case IR_MOVSX_RR8: case IR_MOVSX_RR16: case IR_MOVSX_RM8: case IR_MOVSX_RM16: return 2u;
        case IR_SHR_I64: return p.r2 > 32u ? 3u : p.r2 == 32u ? 1u : 0u;
        case IR_SAR_I64: return p.r2 >= 32u ? 2u : 0u;
        case IR_MOV_RM32: case IR_MOV_RI32: return 1u;
        default: return o2g_op32(p.op) ? 1u : 0u;
    }
}
// Does op k lie on every way to op i, and is it the run of it that i would see?
__device__ __noinline__ bool o2g_on_way(const IrOp* ops, const O2Pre* P, uint32_t k, uint32_t i, uint32_t t) {
    uint32_t ub = i;
    for (uint32_t steps = 0u; steps < 40u; steps++) {
        if (k >= t) return k < ub;
        const uint32_t c = O2G_RS(t);
        if (c == 0u) return false;
        ub = c; t = o2g_run(ops, P, c - 1u);
    }
    return false;
}
__device__ __noinline__ bool o2g_number(IrOp* __restrict__ ops, uint32_t* __restrict__ S, O2Pre* __restrict__ P, const uint32_t* __restrict__ F, uint32_t* __restrict__ W, uint32_t n, uint32_t frame0, const O2MCtx& cx, bool eager, bool absm) {
    uint32_t vn[16], rl[16], ver = 0u, ring = 0u; bool twice = false;
    uint32_t* const st = W + O2G_HEADS;
    for (uint32_t h = 0u; h < O2G_HEADS; h++) W[h] = 0u;
    for (uint32_t k = 0u; k < O2G_STATES; k++) st[17u * k + 16u] = O2G_NONE;
    for (uint32_t i = 0u; i < n; i++) { P[i] = O2Pre{0u, o2g_first(ops, i) ? 0u : O2G_NONE, 0u}; O2U_VN(i) = 0u; O2U_INF(i) = 0u; }
    for (uint32_t i = 0u; i < n; i++) {
        const IrOp o = ops[i];
        if (i + 1u < n && o2g_first(ops, i + 1u) && !(o2_du(o).prop & O2P_STOP)) { uint32_t& x = O2G_SRC(i + 1u); if ((x >> 16) < 1u) x |= 1u << 16; }
        if ((o.op != IR_JCC && o.op != IR_JMP) || (uint32_t)o.imm >= n) continue;
        const uint32_t t = (uint32_t)o.imm; uint32_t& x = O2G_SRC(t);
        const uint32_t dist = t > i ? t - i : i - t, dc = dist > 0xFFFFu ? 0xFFFFu : dist;
        if (t > i) { if (dc > (x >> 16)) x = (x & 0xFFFFu) | (dc << 16); } else { const uint32_t a = dc == 0u ? 1u : dc; if (a > (x & 0xFFFFu)) x = (x & 0xFFFF0000u) | a; }
    }
    for (uint32_t t = 0u; t < n; t++) {
        if (!o2g_first(ops, t)) continue;
        const uint32_t e = o2g_end(ops, n, t);
        for (uint32_t r = 0u; r < 16u; r++) { vn[r] = 0xC0000000u | (t << 4) | r; rl[r] = 0u; }
        uint32_t d, cut, hi, q = 0u;
        if (o2g_region(ops, P, n, t, d, cut, hi)) {
            while (q < O2G_STATES && st[17u * q + 16u] != d) q++;
            if (q < O2G_STATES) {
                uint32_t w[16], kill = 0u;
                for (uint32_t r = 0u; r < 16u; r++) w[r] = st[17u * q + r];
                o2g_replay(ops, P, d, cut, w);
                const uint32_t end = hi > t ? hi + 1u : t;
                for (uint32_t i = cut + 1u; i < end && i < n; i++) if (ops[i].op != IR_NOP) kill |= o2_du(ops[i]).def;
                for (uint32_t r = 0u; r < 16u; r++) if (!((kill >> r) & 1u)) vn[r] = w[r];
                O2G_RS(t) = cut + 1u;
            }
        }
        for (uint32_t r = 0u; r < 16u; r++) st[17u * ring + r] = vn[r];
        st[17u * ring + 16u] = t; ring = ring + 1u == O2G_STATES ? 0u : ring + 1u;
        uint32_t hver = ++ver, mver = ++ver, sv[8], ns = 0u; int32_t sd[8];
        for (uint32_t i = t; i < e; i++) {
            const IrOp o = ops[i];
            if (i != t) O2G_RS(i) = t;
            if (o.op == IR_NOP || o.op == IR_FRAME_KILL) continue;
            uint32_t f = (o.flags & 0x30u) ? 0u : o2g_form(o), key = o.op, a = 0u, b = 0u, c = 0u, len = 1u;
            const int64_t im = (int64_t)o.imm;
            if (im == 0 && o.r1 < 16u && (o.op == IR_ADD_RI64 || o.op == IR_SUB_RI64) && f == 4u) { O2G_RES(i) = vn[o.r1]; continue; }      // (the op stays: somebody may read its flags)
            if (f == 1u && o.r1 < 16u && o.r2 < 16u) { vn[o.r1] = vn[o.r2]; rl[o.r1] = rl[o.r2]; O2G_RES(i) = vn[o.r1]; continue; }
            if (f == 2u) { a = vn[o.r2 & 15u]; len = (o.op == IR_MOV_RR32 ? 0u : 1u) + rl[o.r2 & 15u]; }
            else if (f == 3u) { a = vn[o.r1 & 15u]; b = vn[o.r2 & 15u]; len += rl[o.r1 & 15u] + rl[o.r2 & 15u]; }
            else if (f == 4u) { a = vn[o.r1 & 15u]; c = (o.op == IR_SHL_I64 || o.op == IR_SHR_I64 || o.op == IR_SAR_I64 || o.op == IR_SHL_I32 || o.op == IR_SHR_I32 || o.op == IR_SAR_I32) ? o.r2 : (uint32_t)im; len += rl[o.r1 & 15u]; }
            else if (f == 5u) { a = vn[o.r2 & 15u]; b = vn[ir_idx_reg(o)]; c = (uint32_t)im; key |= (uint32_t)ir_idx_scale(o) << 8; len += rl[o.r2 & 15u] + rl[ir_idx_reg(o)]; }
            else if (f == 6u) { a = vn[o.r2 & 15u]; c = (uint32_t)im; len += rl[o.r2 & 15u]; }
            else if (f == 9u) { a = vn[o.r2 & 15u]; c = (uint32_t)im; len += rl[o.r2 & 15u] + 1u; }      // (a multiplication counts as two)
            else if (f == 10u) { a = vn[o.r1 & 15u]; len += rl[o.r1 & 15u]; }
            else if (f == 11u) { a = vn[o.r1 & 15u]; b = o2g_low(S, vn[RCX]); len += rl[o.r1 & 15u] + rl[RCX]; }
            else if (f == 12u) { a = (uint32_t)o.imm; b = o.r2; c = o.aux; len = absm ? 0u : 1u; }      // (beside an index the address costs nothing in a program at a fixed place)
            else if (f == 13u) { a = (uint32_t)im; b = (uint32_t)(im >> 32); len = 0u; }
            if (f == 2u || (f != 0u && f < 12u && f != 5u && f != 6u && o2g_op32(o.op))) { a = o2g_low(S, a); if (f == 3u) b = o2g_low(S, b); }
            if (f == 2u && o.r2 < 16u && o.r1 < 16u && ((o.op == IR_MOV_RR32 && (o2g_ext(ops, vn[o.r2]) & 1u)) || (o.op == IR_MOVSXD_RR && (o2g_ext(ops, vn[o.r2]) & 2u)))) {   // extended already: a copy
                const uint32_t v = vn[o.r2];
                if (o.r1 == o.r2) ops[i] = IrOp{IR_NOP, 0, 0, (uint8_t)(o.flags & 9u), 0u, 0ull}; else ops[i].op = IR_MOV_RR64;
                vn[o.r1] = v; rl[o.r1] = rl[o.r2]; O2G_RES(i) = o.r1 == o.r2 ? 0u : v; continue;
            }
            if (f == 3u && a > b && o.op != IR_SUB_RR64 && o.op != IR_SUB_RR32) { const uint32_t y = a; a = b; b = y; }
            if (o.op == IR_MOV_RM64 && o.r2 == RBP && !ir_has_idx(o) && im < -(int64_t)frame0 && (o.flags & 0x30u) == 0u) { f = 7u; a = hver; c = (uint32_t)im; }
            else if ((o.op == IR_MOV_RM64 || o.op == IR_MOV_RM32 || o.op == IR_MOVSXD_RM) && o.r2 == RBP && !ir_has_idx(o) && !(o.flags & 0x30u) && !cx.esc_all && !((uint32_t)(int32_t)im + 0x80000000u < cx.esc_hi && cx.esc_lo < (uint32_t)(int32_t)im + 0x80000008u)) { f = 8u; a = mver; c = (uint32_t)im; len = 0u; }
            if (f == 7u) {
                uint32_t k = 0u;
                while (k < ns && sd[k] != (int32_t)im) k++;
                if (k < ns && sv[k] != 0u && o.r1 < 16u) { vn[o.r1] = sv[k]; rl[o.r1] = 0u; O2G_RES(i) = sv[k]; continue; }
            }
            if (f == 0u || o.r1 > 15u) {
                const uint32_t mk = o2m_kind(o.op);
                if (o.op != IR_MOV_MR64 && o.r1 == RBP && mk != 1u && mk != 2u && ir_is_mem_op(o.op) && im < -(int64_t)frame0) { mver = ++ver; hver = ++ver; for (uint32_t k = 0u; k < ns; k++) sv[k] = 0u; }
                if (!(mk == 1u || mk == 2u || o.op == IR_JCC || (o2_du(o).prop & (O2P_PURE | O2P_CALL)) || (mk >= 3u && (o.r1 != RBP || (!ir_has_idx(o) && im < -(int64_t)frame0))))) mver = ++ver;
                if (o.op == IR_MOV_MR64 && o.r1 == RBP && im < -(int64_t)frame0) {
                    hver = ++ver;
                    uint32_t k = 0u;
                    while (k < ns && sd[k] != (int32_t)im) k++;
                    if (k == ns && ns < 8u) sd[ns++] = (int32_t)im;
                    if (k < 8u) sv[k] = o.r2 < 16u && !ir_has_idx(o) ? vn[o.r2] : 0u;
                }
                for (uint32_t m = o2_du(o).def & 0xFFFFu; m; m &= m - 1u) { const uint32_t r = (uint32_t)__builtin_ctz(m); vn[r] = o2g_fresh(i, r); rl[r] = 0u; }
                continue;
            }
            if (len > 200u) len = 200u;
            const uint32_t h = (((key * 31u + a) * 31u + b * 7u + c) * 2654435761u) >> 24;
            uint32_t k = W[h], steps = 0u;
            while (k != 0u && steps++ < 48u && !(O2U_KEY(k - 1u) == key && O2U_V1(k - 1u) == a && O2U_V2(k - 1u) == b && O2U_IMM(k - 1u) == c && o2g_on_way(ops, P, k - 1u, i, t))) k = O2U_PREV(k - 1u);
            if (k != 0u && steps <= 48u) {
                // (from the slot of a hoisted value: nothing to keep, but the same number)
                const bool ok = k - 1u >= t || (F != nullptr && (F[k - 1u] & IRF_DEPTH_MASK) <= (F[i] & IRF_DEPTH_MASK) && (!(F[i] & IRF_COLD) || (F[k - 1u] & IRF_COLD)));
                O2U_VN(i) = k; vn[o.r1] = k; rl[o.r1] = ok ? len : 0u; O2U_INF(i) = ok ? len : 0u; O2G_RES(i) = k;
                if (ok && len >= (eager ? 1u : 2u)) twice = true;
                continue;
            }
            O2U_KEY(i) = key; O2U_V1(i) = a; O2U_V2(i) = b; O2U_IMM(i) = c; O2U_VN(i) = i + 1u; O2U_PREV(i) = W[h];
            W[h] = i + 1u; vn[o.r1] = i + 1u; rl[o.r1] = 0u; O2G_RES(i) = i + 1u;
        }
    }
    return twice;
}
// As o2u_back, for a run of o2g_number; the runs must come from the last to the first. act: what becomes of an op goes into O2U_V1.
#define O2G_ACT(i) O2U_V1(i)
__device__ __noinline__ uint32_t o2g_back(const IrOp* __restrict__ ops, const uint32_t* __restrict__ L, uint32_t* __restrict__ S, const O2Pre* __restrict__ P, uint32_t n, uint32_t t, uint32_t e, bool final, bool eager) {
    uint32_t live = (e < n && !(o2_du(ops[e - 1u]).prop & O2P_STOP)) ? L[e] : 0u, cnt = 0u;
    for (uint32_t i = e; i-- > t;) {
        const IrOp o = ops[i];
        O2G_ACT(i) = O2U_A_DEAD;
        if (o.op == IR_NOP) continue;
        const O2Du du = o2_du(o);
        const O2Pre p = o2_pre(o, du, n);
        const uint32_t bt = p.nx & O2_NX_OUT;
        if (p.nx & O2_NX_STOP) live = 0u;
        if (bt) live |= bt == O2_NX_OUT ? O2_ALL : L[bt - 1u];
        const bool plain = (o.flags & 0x30u) == 0u && o.r1 < 16u && o2g_form(o) != 0u && !((du.def & O2_FLAGS) && (live & O2_FLAGS));
        const uint32_t v = O2U_VN(i);
        if (v == i + 1u && final && (O2U_INF(i) >> 24) != 0u && ((O2U_INF(i) >> 8) & 0x7FFFu) != 0u) {
            O2G_ACT(i) = O2U_A_STORE | (((O2U_INF(i) >> 24) - 1u) << 4); cnt += 2u;
            live = p.use | (live & ~p.def);
            continue;
        }
        if (plain && (!(live & O2_G(o.r1)) || (o.imm == 0ull && (o.op == IR_ADD_RI64 || o.op == IR_SUB_RI64)))) continue;
        if (plain && v != 0u && v != i + 1u) {
            const uint32_t inf = O2U_INF(v - 1u), again = O2U_INF(i);
            if (again >= (eager ? 1u : 2u) && (!final || (inf >> 24) != 0u)) {
                const uint32_t g = eager ? 2u * again - 1u : 2u * again - 2u;
                O2U_INF(v - 1u) = (inf + (((inf >> 8) & 0x7FFFu) < 0x7000u ? g << 8 : 0u)) | (v - 1u < t ? O2G_CROSS : 0u);
                O2G_ACT(i) = O2U_A_LOAD | (((inf >> 24) - 1u) << 4); cnt++;
                live &= ~du.def;
                continue;
            }
        }
        O2G_ACT(i) = O2U_A_KEEP; cnt++;
        live = p.use | (live & ~p.def);
    }
    return cnt;
}
// The whole function, by one lane. Returns the number of slots used.
__device__ __noinline__ uint32_t o2g_func(IrOp* __restrict__ ops, const uint32_t* __restrict__ L, O2Pre* __restrict__ P, uint32_t* __restrict__ S, uint32_t* __restrict__ F, uint32_t* __restrict__ W,
                                          uint32_t n, uint32_t frame0, uint32_t frame1, const O2MCtx& cx, uint32_t mode, bool absm) {
    const bool eager = mode >= 2u; const uint32_t need = mode == 3u ? 1u : mode == 2u ? 2u : 4u;
    if (!o2g_number(ops, S, P, F, W, n, frame0, cx, eager, absm)) return 0u;
    for (uint32_t t = n; t-- > 0u;) if (o2g_first(ops, t)) o2g_back(ops, L, S, P, n, t, o2g_end(ops, n, t), false, eager);
    uint32_t ns = O2G_SHARED, top = 0u, own = 0u, run = O2G_NONE;
    for (uint32_t i = 0u; i < n; i++) {
        if (o2g_first(ops, i)) { run = i; own = 0u; }
        if (O2U_VN(i) != i + 1u) continue;
        const uint32_t inf = O2U_INF(i); uint32_t s = 0u;
        if (((inf >> 8) & 0x7FFFu) >= need) {
            if (inf & O2G_CROSS) s = ns < O2G_SLOTS ? ++ns : 0u;
            else s = own < O2G_SHARED ? ++own : 0u;
        }
        O2U_INF(i) = s << 24;
        if (s > top) top = s;
    }
    if (top == 0u) return 0u;
    for (uint32_t tries = 0u;; tries++) {
        bool fits = true;
        for (uint32_t t = n; t-- > 0u;) {
            if (!o2g_first(ops, t)) continue;
            const uint32_t e = o2g_end(ops, n, t);
            if (o2g_back(ops, L, S, P, n, t, e, true, eager) <= e - t) continue;
            fits = false;                                  // no room for the stores: what this run computes first is not kept
            for (uint32_t i = t; i < e; i++) if (O2U_VN(i) == i + 1u) O2U_INF(i) = 0u;
        }
        if (fits) break;
        if (tries == 4u) return 0u;
        for (uint32_t i = 0u; i < n; i++) if (O2U_VN(i) == i + 1u) O2U_INF(i) &= 0xFF000000u;
    }
    for (uint32_t t = 0u; t < n; t++) {
        if (!o2g_first(ops, t)) continue;
        const uint32_t e = o2g_end(ops, n, t);
        uint32_t w = e; bool any = false;
        for (uint32_t i = t; i < e && !any; i++) { const uint32_t x = O2G_ACT(i) & 15u; any = x == O2U_A_LOAD || x == O2U_A_STORE; }
        if (!any) continue;
        const uint8_t mark = ops[t].flags & 9u;
        for (uint32_t i = e; i-- > t;) {
            const uint32_t x = O2G_ACT(i) & 15u, k = O2G_ACT(i) >> 4;
            if (x == O2U_A_DEAD) continue;
            IrOp o = ops[i];
            if (x == O2U_A_LOAD) o = IrOp{IR_MOV_RM64, o.r1, RBP, (uint8_t)(o.flags & 9u), 0u, (uint64_t)-(int64_t)(frame1 + 8u * (k + 1u))};
            w--;
            ops[w] = o; if (F != nullptr) F[w] = F[i];
            O2G_ACT(w) = x == O2U_A_STORE ? k + 1u : 0u;
        }
        uint32_t q = t;
        for (uint32_t i = w; i < e; i++) {
            const uint32_t k = O2G_ACT(i), f = F != nullptr ? F[i] : 0u; const IrOp o = ops[i];
            ops[q] = o; if (q != t) ops[q].flags &= (uint8_t)~9u;
            if (F != nullptr) F[q] = f; q++;
            if (k != 0u) { ops[q] = IrOp{IR_MOV_MR64, RBP, o.r1, 0, 0u, (uint64_t)-(int64_t)(frame1 + 8u * k)}; if (F != nullptr) F[q] = f & ~(IRF_SWITCH); q++; }
        }
        while (q < e) { ops[q] = IrOp{IR_NOP, 0, 0, 0, 0u, 0ull}; q++; }
        ops[t].flags |= mark;
        t = e - 1u;
    }
    return top;
}
