#pragma once
// ============================================================
// A value computed again in the same straight run of code is kept (O2_SW_BCSE; GPUCC_BLOCKCSE=0 switches it off). docs/gaps.md.
// Included by gpu_ir_opt2.cuh; opt2_run calls o2u_stage behind the loop stage, when the register redesign (k_vreg) comes next.
//
//     r = a[i].v + b[j].v - (a[i].x * b[j].x + a[i].y * b[j].y);      with structs of 32 bytes: i << 5 three times, j << 5 three times
//
// The value pass finds a repeated value only while a register still holds it, and the code generator makes every address in the same register. Here the
// value goes into a frame slot of its own behind the op that computes it first, and the later computations become loads of that slot. k_vreg, which comes next,
// gives slots registers; where it has none left, a load takes the place of two or more operations.
//
// Two steps:
//   o2u_same    the loop stage hoists &a[i].x, &a[i].y, ... one by one, each into its slot. Of slots that are written once, in the same run, with values that
//               differ by a constant, one stays; the constant goes into the accesses.
//   (a multiplication by a constant counts as two operations)
//   o2u_region  a run, from a label to the next (jumps out are allowed, calls too: a slot survives them): numbers every value computed by plain
//               operations on general registers, finds from the end backwards where a value that is there already is needed, and keeps it when that
//               saves enough: two operations at two places, or three at one. Only operations that are repeated count, not what a register still holds.
// Every value is used only inside the run that computes it, so all runs of a function share the same few slots.
// ============================================================
#define O2U_SPAN   1500u   // longest run, in IR ops
#define O2U_SLOTS  8u      // values kept in a run
#define O2U_VN(i)   S[O2S_W * (i)]        // value of the result: index of the op that computed it first, + 1;  0: not computed by a plain op;  O2U_SEEN: loaded from the slot it was just stored in
#define O2U_PREV(i) S[O2S_W * (i) + 1u]   // while numbering: the op before it in its hash chain, + 1;  then: what becomes of the op (O2U_A_*, slot << 4)
#define O2U_KEY(i)  S[O2S_W * (i) + 2u]   // op, scale
#define O2U_V1(i)   S[O2S_W * (i) + 3u]
#define O2U_V2(i)   S[O2S_W * (i) + 4u]
#define O2U_IMM(i)  S[O2S_W * (i) + 5u]
#define O2U_INF(i)  S[O2S_W * (i) + 6u]   // at the op that computes a value first: what keeping it would save << 8 | slot + 1 << 24;  at one that computes it again: how many operations are repeated up to here
#define O2U_SEEN 0x40000000u
enum : uint32_t { O2U_A_KEEP = 0u, O2U_A_DEAD, O2U_A_LOAD, O2U_A_STORE };

// The plain operations: 0 no, 1 a copy, 2 r1 = f(r2), 3 r1 = f(r1, r2), 4 r1 = f(r1, constant), 5 address with index, 6 address without (and r1 = r2 * constant),
// 7 is taken below, 8 r1 = f(r1, cl), 9 r1 = constant
__device__ __forceinline__ uint32_t o2u_form(const IrOp& o) {
    switch (o.op) {
        case IR_MOV_RR64: return 1u;
        case IR_MOVSXD_RR: case IR_MOV_RR32: case IR_MOVSX_RR8: case IR_MOVZX_RR8: case IR_MOVSX_RR16: case IR_MOVZX_RR16: return 2u;
        case IR_ADD_RR64: case IR_SUB_RR64: case IR_AND_RR64: case IR_OR_RR64: case IR_IMUL_RR64: case IR_XOR_RR64: case IR_XOR_RR32: case IR_SHLX64: case IR_SHRX64: case IR_SARX64: case IR_SHLX32: case IR_SHRX32: case IR_SARX32:
        case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_IMUL_RR32: return 3u;
        case IR_ADD_RI64: case IR_SUB_RI64: case IR_AND_RI64: case IR_OR_RI64: case IR_ADD_RI32: case IR_SUB_RI32: case IR_AND_RI32: case IR_OR_RI32:
        case IR_XOR_RI64: case IR_XOR_RI32: case IR_SHL_I32: case IR_SHR_I32: case IR_SAR_I32:
        case IR_SHL_I64: case IR_SHR_I64: case IR_SAR_I64: return 4u;
        case IR_IMUL_RRI64: case IR_IMUL_RRI32: return 6u;       // (x / 10000 and x % 10000: the quotient once)
        case IR_SHL_CL64: case IR_SHR_CL64: case IR_SAR_CL64: case IR_SHL_CL32: case IR_SHR_CL32: case IR_SAR_CL32: return 8u;
        case IR_LEA_IDX: return ir_has_idx(o) && o.r2 != RBP && o.r2 != RSP && ir_idx_reg(o) != RBP ? 5u : 0u;
        case IR_LEA: return !ir_has_idx(o) && o.r2 != RBP && o.r2 != RSP ? 6u : 0u;
        case IR_MOV_RI64: case IR_MOV_RI32: return o.imm != 0ull && (uint32_t)o.imm != 0u ? 9u : 0u;      // (a 0 is made with `xor`, which writes EFLAGS)
        default: return 0u;
    }
}
__device__ __forceinline__ bool o2u_end(const IrOp& o) { return (o2_du(o).prop & O2P_STOP) || o.op == IR_JTAB; }
// Numbers the values of the run [t, e). Returns whether one is computed twice.
__device__ __noinline__ bool o2u_number(const IrOp* ops, uint32_t* __restrict__ S, uint32_t t, uint32_t e, uint32_t frame0, const O2MCtx& cx) {
    uint32_t vn[16], rl[16], fresh = 0x80000000u, hver = 0u, mver = 0u, head[32], sv[8], ns = 0u; int32_t sd[8]; bool twice = false;     // sd, sv: hoisted slots written in the run, and with what
    for (uint32_t r = 0u; r < 16u; r++) { vn[r] = fresh++; rl[r] = 0u; }      // rl: operations repeated for what the register holds
    for (uint32_t h = 0u; h < 32u; h++) head[h] = 0u;
    for (uint32_t i = t; i < e; i++) {
        const IrOp o = ops[i];
        O2U_VN(i) = 0u; O2U_INF(i) = 0u;
        if (o.op == IR_NOP || o.op == IR_FRAME_KILL) continue;
        uint32_t f = (o.flags & 0x30u) ? 0u : o2u_form(o), key = o.op, a = 0u, b = 0u, c = 0u, len = 1u;
        const int64_t im = (int64_t)o.imm;
        if (f == 1u && o.r1 < 16u && o.r2 < 16u) { vn[o.r1] = vn[o.r2]; rl[o.r1] = rl[o.r2]; continue; }
        if (f == 2u) { a = vn[o.r2 & 15u]; len = (o.op == IR_MOV_RR32 ? 0u : 1u) + rl[o.r2 & 15u]; }   // (a copy costs nothing: `mov; add` is one lea)
        else if (f == 3u) { a = vn[o.r1 & 15u]; b = vn[o.r2 & 15u]; len += rl[o.r1 & 15u] + rl[o.r2 & 15u]; }
        else if (f == 4u) { a = vn[o.r1 & 15u]; c = (o.op == IR_SHL_I64 || o.op == IR_SHR_I64 || o.op == IR_SAR_I64 || o.op == IR_SHL_I32 || o.op == IR_SHR_I32 || o.op == IR_SAR_I32) ? o.r2 : (uint32_t)im; len += rl[o.r1 & 15u]; }
        else if (f == 5u) { a = vn[o.r2 & 15u]; b = vn[ir_idx_reg(o)]; c = (uint32_t)im; key |= (uint32_t)ir_idx_scale(o) << 8; len += rl[o.r2 & 15u] + rl[ir_idx_reg(o)]; }
        else if (f == 8u) { a = vn[o.r1 & 15u]; b = vn[RCX]; len += rl[o.r1 & 15u] + rl[RCX]; }
        else if (f == 9u) { key = IR_MOV_RI64; c = (uint32_t)im; b = o.op == IR_MOV_RI32 ? 0u : (uint32_t)((uint64_t)im >> 32); }     // (`64 - n` is two operations)
        else if (f == 6u) { a = vn[o.r2 & 15u]; c = (uint32_t)im; len += rl[o.r2 & 15u] + (o.op == IR_IMUL_RRI64 ? 1u : 0u); }   // (a multiplication counts as two: `a[i].x` with structs of 28 bytes)
        else if ((o.op == IR_LEA_RIP_RELOC || o.op == IR_MOV_RIP_GOT) && !(o.flags & 0x30u)) { f = 12u; a = (uint32_t)o.imm; b = o.r2; c = o.aux; len = 0u; }   // (for o2u_same: the same object, the same number)
        else if (o.op == IR_MOV_RM64 && o.r2 == RBP && !ir_has_idx(o) && im < -(int64_t)frame0 && (o.flags & 0x30u) == 0u) { f = 7u; a = hver; c = (uint32_t)im; }   // a hoisted value: no address leads there
        // a local read again that nothing wrote in between (not a volatile one, nor one whose address is taken). The load itself stays: dead-code removal sees to it.
        else if ((o.op == IR_MOV_RM64 || o.op == IR_MOV_RM32 || o.op == IR_MOVSXD_RM) && o.r2 == RBP && !ir_has_idx(o) && !(o.flags & 0x30u) && !cx.esc_all && !((uint32_t)(int32_t)im + 0x80000000u < cx.esc_hi && cx.esc_lo < (uint32_t)(int32_t)im + 0x80000008u)) { f = 8u; a = mver; c = (uint32_t)im; len = 0u; }
        if (f == 7u) {
            uint32_t k = 0u;
            while (k < ns && sd[k] != (int32_t)im) k++;
            if (k < ns && sv[k] != 0u && o.r1 < 16u) { vn[o.r1] = sv[k]; rl[o.r1] = 0u; O2U_VN(i) = sv[k] < 0x80000000u ? sv[k] | O2U_SEEN : 0u; continue; }
        }
        if (f == 0u || o.r1 > 15u) {
            const uint32_t mk = o2m_kind(o.op);
            if (o.op != IR_MOV_MR64 && o.r1 == RBP && mk != 1u && mk != 2u && ir_is_mem_op(o.op) && im < -(int64_t)frame0) { mver++; hver++; for (uint32_t k = 0u; k < ns; k++) sv[k] = 0u; }   // (gpu_ir_globslot.cuh: narrow ones)
            if (!(mk == 1u || mk == 2u || o.op == IR_JCC || (o2_du(o).prop & (O2P_PURE | O2P_CALL)) || (mk >= 3u && (o.r1 != RBP || (!ir_has_idx(o) && im < -(int64_t)frame0))))) mver++;
            if (o.op == IR_MOV_MR64 && o.r1 == RBP && im < -(int64_t)frame0) {
                hver++;
                uint32_t k = 0u;
                while (k < ns && sd[k] != (int32_t)im) k++;
                if (k == ns && ns < 8u) sd[ns++] = (int32_t)im;
                if (k < 8u) sv[k] = o.r2 < 16u && !ir_has_idx(o) ? vn[o.r2] : 0u;
            }
            for (uint32_t d = o2_du(o).def & 0xFFFFu; d; d &= d - 1u) { const uint32_t r = (uint32_t)__builtin_ctz(d); vn[r] = fresh++; rl[r] = 0u; }
            continue;
        }
        if (len > 200u) len = 200u;                          // (repeated, if the op itself turns out to be)
        const uint32_t h = ((key * 31u + a) * 31u + b * 7u + c) * 2654435761u >> 27;
        uint32_t k = head[h], steps = 0u;
        while (k != 0u && steps++ < 64u && !(O2U_KEY(k - 1u) == key && O2U_V1(k - 1u) == a && O2U_V2(k - 1u) == b && O2U_IMM(k - 1u) == c)) k = O2U_PREV(k - 1u);
        if (k != 0u && steps <= 64u) { O2U_VN(i) = k; vn[o.r1] = k; rl[o.r1] = len; O2U_INF(i) = len; if (len >= 2u) twice = true; continue; }
        O2U_KEY(i) = key; O2U_V1(i) = a; O2U_V2(i) = b; O2U_IMM(i) = c; O2U_VN(i) = i + 1u; O2U_PREV(i) = head[h];
        head[h] = i + 1u; vn[o.r1] = i + 1u; rl[o.r1] = 0u;
    }
    return twice;
}
// From the end of the run back. final: with the slots given out; else every value counts as kept, and what that saves is added up.
// Sets what becomes of every op; returns how many ops the run has then.
__device__ __noinline__ uint32_t o2u_back(const IrOp* ops, const uint32_t* __restrict__ L, uint32_t* __restrict__ S, uint32_t n, uint32_t t, uint32_t e, bool final) {
    uint32_t live = (e < n && !(o2_du(ops[e - 1u]).prop & O2P_STOP)) ? L[e] : 0u, cnt = 0u;      // (behind a jump table's IR_JTAB stand its entries, which lead on)
    for (uint32_t i = e; i-- > t;) {
        const IrOp o = ops[i];
        O2U_PREV(i) = O2U_A_DEAD;
        if (o.op == IR_NOP) continue;
        const O2Du du = o2_du(o);
        const O2Pre p = o2_pre(o, du, n);
        const uint32_t bt = p.nx & O2_NX_OUT;
        if (p.nx & O2_NX_STOP) live = 0u;
        if (bt) live |= bt == O2_NX_OUT ? O2_ALL : L[bt - 1u];
        const bool plain = (o.flags & 0x30u) == 0u && o.r1 < 16u && o2u_form(o) != 0u && !((du.def & O2_FLAGS) && (live & O2_FLAGS));
        const uint32_t v = (O2U_VN(i) & O2U_SEEN) ? 0u : O2U_VN(i);
        if (v == i + 1u && final && (O2U_INF(i) >> 24) != 0u && ((O2U_INF(i) >> 8) & 0xFFFFu) != 0u) {   // computed first, and kept (what is counted lies behind it)
            O2U_PREV(i) = O2U_A_STORE | (((O2U_INF(i) >> 24) - 1u) << 4); cnt += 2u;
            live = p.use | (live & ~p.def);
            continue;
        }
        if (plain && !(live & O2_G(o.r1))) continue;
        if (plain && v != 0u && v != i + 1u) {
            const uint32_t inf = O2U_INF(v - 1u), again = O2U_INF(i);
            if (again >= 2u && (!final || (inf >> 24) != 0u)) {
                O2U_INF(v - 1u) = inf + (((inf >> 8) & 0xFFFFu) < 0xFF00u ? (again - 1u) << 8 : 0u);
                O2U_PREV(i) = O2U_A_LOAD | (((inf >> 24) - 1u) << 4); cnt++;
                live &= ~du.def;
                continue;
            }
        }
        O2U_PREV(i) = O2U_A_KEEP; cnt++;
        live = p.use | (live & ~p.def);
    }
    return cnt;
}
// One run. Returns the number of slots used.
__device__ __noinline__ uint32_t o2u_region(IrOp* __restrict__ ops, const uint32_t* __restrict__ L, uint32_t* __restrict__ S, uint32_t* __restrict__ F, uint32_t n,
                                            uint32_t t, uint32_t e, uint32_t frame0, uint32_t frame1, const O2MCtx& cx) {
    if (!o2u_number(ops, S, t, e, frame0, cx)) return 0u;
    o2u_back(ops, L, S, n, t, e, false);
    uint32_t ns = 0u;
    for (uint32_t i = t; i < e; i++) {
        if (O2U_VN(i) != i + 1u) continue;
        const uint32_t saved = (O2U_INF(i) >> 8) & 0xFFFFu;
        O2U_INF(i) = ns < O2U_SLOTS && saved >= 2u ? ++ns << 24 : 0u;
    }
    if (ns == 0u) return 0u;
    if (o2u_back(ops, L, S, n, t, e, true) > e - t) return 0u;
    // what stays to the end of the run, then back to its start with the stores in between
    uint32_t w = e;
    for (uint32_t i = e; i-- > t;) {
        const uint32_t x = O2U_PREV(i) & 15u, k = O2U_PREV(i) >> 4;
        if (x == O2U_A_DEAD) continue;
        IrOp o = ops[i];
        if (x == O2U_A_LOAD) o = IrOp{IR_MOV_RM64, o.r1, RBP, (uint8_t)(o.flags & 9u), 0u, (uint64_t)-(int64_t)(frame1 + 8u * (k + 1u))};
        w--;
        ops[w] = o; if (F != nullptr) F[w] = F[i];
        O2U_PREV(w) = x == O2U_A_STORE ? k + 1u : 0u;
    }
    uint32_t q = t;
    const uint8_t mark = ops[t].flags & 9u;                  // (the run's first place may be a target)
    for (uint32_t i = w; i < e; i++) {
        const uint32_t k = O2U_PREV(i), f = F != nullptr ? F[i] : 0u; const IrOp o = ops[i];
        ops[q] = o; if (F != nullptr) F[q] = f; q++;
        if (k != 0u) { ops[q] = IrOp{IR_MOV_MR64, RBP, o.r1, 0, 0u, (uint64_t)-(int64_t)(frame1 + 8u * k)}; if (F != nullptr) F[q] = f & ~(IRF_SWITCH); q++; }
    }
    while (q < e) { ops[q] = IrOp{IR_NOP, 0, 0, 0, 0u, 0ull}; q++; }
    ops[t].flags |= mark;
    return ns;
}
// T, loaded at op i, is only the base of memory operands until it is written again. apply: d is added to them.
__device__ __noinline__ bool o2u_base_only(IrOp* ops, const uint32_t* __restrict__ L, uint32_t n, uint32_t i, int32_t d, bool apply) {
    const uint8_t T = ops[i].r1;
    for (uint32_t k = i + 1u; k < n && k < i + 200u; k++) {
        IrOp o = ops[k];
        if (!apply && (o.flags & 1u)) return !(L[k] & O2_G(T));
        if (apply && (o.flags & 1u)) return true;
        if (o.op == IR_NOP || o.op == IR_FRAME_KILL) continue;
        const O2Du du = o2_du(o);
        if (du.prop & (O2P_BRANCH | O2P_STOP)) { if (apply) return true; return !(du.use & O2_G(T)) && ((du.prop & O2P_BRANCH) ? !((uint32_t)o.imm < n ? L[(uint32_t)o.imm] & O2_G(T) : O2_G(T)) : true) && ((du.prop & O2P_STOP) || k + 1u >= n || !(L[k + 1u] & O2_G(T))); }
        if (du.use & O2_G(T)) {
            const uint32_t mk = o2m_kind(o.op);
            const bool st = mk >= 3u, ok = (mk != 0u || (o.op == IR_LEA)) && (st ? o.r1 : o.r2) == T && !(mk == 3u && o.r2 == T) && !(ir_has_idx(o) && ir_idx_reg(o) == T) && !(o.flags & 0x30u);
            const int64_t nd = (int64_t)o.imm + d;
            if (!apply && (!ok || !o2_fits32(nd))) return false;
            if (apply) { o.imm = (uint64_t)nd; ops[k] = o; }
        }
        if (du.def & O2_G(T)) return true;
    }
    return false;
}
// A value as b + (x << sc) + off. b is never 0; x is 0 when there is one part.
struct O2USum { uint32_t b, x, sc; int32_t off; };
__device__ __noinline__ O2USum o2u_split(const uint32_t* __restrict__ S, uint32_t v) {
    O2USum r{v, 0u, 0u, 0};
    int64_t off = 0;
    for (uint32_t steps = 0u; steps < 4u && r.b < O2U_SEEN && r.b != 0u; steps++) {
        const uint32_t x = r.b - 1u, kop = O2U_KEY(x) & 0xFFu;
        if (kop == IR_LEA || kop == IR_ADD_RI64) { off += (int32_t)O2U_IMM(x); r.b = O2U_V1(x); continue; }
        if (kop == IR_ADD_RR64 || kop == IR_LEA_IDX) {
            if (kop == IR_LEA_IDX) { off += (int32_t)O2U_IMM(x); r.sc = O2U_KEY(x) >> 8; }
            r.x = O2U_V2(x); r.b = O2U_V1(x);
            if (r.sc == 0u && r.x > r.b) { const uint32_t y = r.x; r.x = r.b; r.b = y; }
        }
        break;
    }
    if (!o2_fits32(off)) return O2USum{v, 0u, 0u, 0};
    r.off = (int32_t)off;
    return r;
}
// Hoisted values that differ by a constant share a slot.
template <class SY>
__device__ __noinline__ void o2u_same(SY& sy, IrOp* __restrict__ ops, uint32_t n, const uint32_t* __restrict__ L, uint32_t* __restrict__ S, uint32_t c_s, uint32_t c_e, uint32_t frame0, const O2MCtx& cx) {
    struct Pair { uint32_t i1, i2; int32_t d1, d2, off; } pr[12]; uint32_t np = 0u;
    for (uint32_t t = c_s; t < c_e; t++) {
        if (t != 0u && !(ops[t].flags & 1u) && ops[t].op != IR_CLABEL) continue;
        uint32_t e = t + 1u;
        if (!o2u_end(ops[t])) while (e < n && e - t < O2U_SPAN && !(ops[e].flags & 1u) && ops[e].op != IR_CLABEL) { e++; if (o2u_end(ops[e - 1u])) break; }
        struct Val { O2USum s; uint32_t i; int32_t d; } sl[12]; uint32_t ns = 0u;
        for (uint32_t i = t; i < e; i++) if (ops[i].op == IR_MOV_MR64 && ops[i].r1 == RBP && !ir_has_idx(ops[i]) && (int64_t)ops[i].imm < -(int64_t)frame0) ns++;
        if (ns < 2u) continue;
        ns = 0u;
        o2u_number(ops, S, t, e, frame0, cx);
        // the value of every register again, by the numbers
        uint32_t vn[16]; for (uint32_t r = 0u; r < 16u; r++) vn[r] = 0u;
        for (uint32_t i = t; i < e; i++) {
            const IrOp o = ops[i];
            if (o.op == IR_NOP || o.op == IR_FRAME_KILL) continue;
            if (o.op == IR_MOV_MR64 && o.r1 == RBP && !ir_has_idx(o) && (int64_t)o.imm < -(int64_t)frame0 && o.r2 < 16u && vn[o.r2] != 0u && ns < 12u) {
                const Val s{o2u_split(S, vn[o.r2]), i, (int32_t)(int64_t)o.imm};
                uint32_t k = 0u;
                while (k < ns && !(sl[k].s.b == s.s.b && sl[k].s.x == s.s.x && sl[k].s.sc == s.s.sc)) k++;
                if (k == ns) sl[ns++] = s;
                else if (np < 12u && sl[k].d != s.d) pr[np++] = Pair{sl[k].i, i, sl[k].d, s.d, s.s.off - sl[k].s.off};
            }
            if (o.op == IR_MOV_RR64 && o.r1 < 16u && o.r2 < 16u && !(o.flags & 0x30u)) { vn[o.r1] = vn[o.r2]; continue; }
            for (uint32_t d = o2_du(o).def & 0xFFFFu; d; d &= d - 1u) vn[__ffs((int)d) - 1] = 0u;
            if (O2U_VN(i) != 0u && o.r1 < 16u) vn[o.r1] = O2U_VN(i) & ~O2U_SEEN;
        }
    }
    for (uint32_t guard = 0u; guard < 64u; guard++) {
        const uint32_t i2 = sy.max_all(np ? pr[np - 1u].i2 : 0u);
        if (i2 == 0u) break;
        const bool mine = np != 0u && pr[np - 1u].i2 == i2;
        if (mine) np--;
        const uint32_t i1 = sy.or_all(mine ? pr[np].i1 : 0u);
        const int32_t d1 = (int32_t)sy.or_all(mine ? (uint32_t)pr[np].d1 : 0u), d2 = (int32_t)sy.or_all(mine ? (uint32_t)pr[np].d2 : 0u), off = (int32_t)sy.or_all(mine ? (uint32_t)pr[np].off : 0u);
        uint32_t bad = 0u;
        for (uint32_t i = c_s; i < c_e && !bad; i++) {
            const IrOp o = ops[i];
            if (!ir_is_mem_op(o.op) && o.op != IR_LEA) continue;
            const int32_t d = (int32_t)(int64_t)o.imm;
            const bool b1 = o.r1 == RBP && (o2m_kind(o.op) >= 3u || ir_is_k(o.op)), b2 = o.r2 == RBP && o2m_kind(o.op) < 3u;
            if (!(b1 || b2) || !((d > d1 - 8 && d < d1 + 8) || (d > d2 - 8 && d < d2 + 8))) continue;
            if (b1) { if (i != i1 && i != i2) bad = 1u; }
            else if (o.op != IR_MOV_RM64 || ir_has_idx(o) || (d != d1 && d != d2)) bad = 1u;
            else if (d == d2 && off != 0 && !o2u_base_only(ops, L, n, i, off, false)) bad = 1u;
        }
        if (sy.any(bad != 0u)) continue;
        for (uint32_t i = c_s; i < c_e; i++)
            if (ops[i].op == IR_MOV_RM64 && ops[i].r2 == RBP && !ir_has_idx(ops[i]) && (int32_t)(int64_t)ops[i].imm == d2) { if (off != 0) o2u_base_only(ops, L, n, i, off, true); ops[i].imm = (uint64_t)(int64_t)d1; }
        if (mine) { const uint8_t k = ops[i2].flags & 9u; ops[i2] = IrOp{IR_NOP, 0, 0, k, 0u, 0ull}; }
        sy.sync();
    }
}
#include "gpu_ir_gvn.cuh"   // the same over labels (o2g_func)
template <class SY>
__device__ __noinline__ void o2u_stage(SY& sy, uint32_t lane, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ L, O2Pre* __restrict__ P, uint32_t* __restrict__ S,
                                       uint32_t* __restrict__ F, uint32_t* __restrict__ W, IrFuncMeta* fm, uint32_t c_s, uint32_t c_e, uint32_t gvn, bool absm) {
    uint32_t my_f = 0u;
    if (lane == 0u && c_e >= 8u && ops[0].op == IR_PUSH && ops[0].r1 == RBP && ops[1].op == IR_MOV_RR64 && ops[1].r1 == RBP && ops[1].r2 == RSP)
        for (uint32_t i = 2u; i < 8u; i++) if (ops[i].op == IR_PROLOGUE_SUB_RSP && ops[i].imm < 0x10000000ull && (ops[i].imm & 15ull) == 0ull) { my_f = (uint32_t)ops[i].imm + 1u; break; }
    const uint32_t f1 = sy.max_all(my_f), frame0 = fm->frame0;
    if (f1 == 0u) return;
    o2l_marks(sy, ops, n, c_s, c_e);
    if (!o2l_liveness(sy, ops, n, L, P, c_s, c_e)) return;
    sy.sync();
    O2MCtx cx;
    for (uint32_t i = c_s; i < c_e; i++) { O2M_JMIN(i) = 0xFFFFFFFFu; O2M_JMAX(i) = 0u; }
    sy.sync();
    o2m_escapes(sy, ops, n, S, c_s, c_e, cx, fm);
    sy.sync();
    if (f1 - 1u > frame0) { o2u_same(sy, ops, n, L, S, c_s, c_e, frame0, cx); sy.sync(); }
    // (a run belongs to the lane that holds its first op; the ends are found before anything moves, and moving keeps labels where they are)
    uint32_t my_ns = 0u;
    const bool whole = gvn != 0u && n <= O2G_MAXN && W != nullptr;
    if (whole && lane == 0u) my_ns = o2g_func(ops, L, P, S, F, W, n, frame0, f1 - 1u, cx, gvn, absm);
    for (uint32_t t = c_s; t < c_e && !whole; t++) {
        if (t != 0u && !(ops[t].flags & 1u) && ops[t].op != IR_CLABEL) continue;
        uint32_t e = t + 1u;
        if (o2u_end(ops[t])) continue;
        while (e < n && e - t < O2U_SPAN && !(ops[e].flags & 1u) && ops[e].op != IR_CLABEL) { e++; if (o2u_end(ops[e - 1u])) break; }
        if (e - t < 4u) continue;
        const uint32_t k = o2u_region(ops, L, S, F, n, t, e, frame0, f1 - 1u, cx);
        if (k > my_ns) my_ns = k;
    }
    const uint32_t ns = sy.max_all(my_ns);
    if (ns != 0u && lane == 0u)
        for (uint32_t i = 2u; i < 8u && i < c_e; i++) if (ops[i].op == IR_PROLOGUE_SUB_RSP) { ops[i].imm = (uint64_t)(f1 - 1u) + (uint64_t)((8u * ns + 15u) & ~15u); break; }
    sy.sync();
}
