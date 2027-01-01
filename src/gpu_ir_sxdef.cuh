#pragma once
// ============================================================
// The sign extension of an `int` at its definition instead of at every use (O2_SW_SXDEF; GPUCC_SXDEF=0 switches it off). docs/latefold.md.
// Included by gpu_ir_opt2.cuh; opt2_tail calls osx_stage in front of o2f_facts_stage.
//
//     add $4,%esi ; ... movslq %esi,%rax ; movsbq (%rbx,%rax),.. ; movslq %esi,%rax ; movsbq 1(%rbx,%rax),.. ; ...
//  -> add $4,%esi ; movslq %esi,%rsi ; ... movsbq (%rbx,%rsi),.. ; movsbq 1(%rbx,%rsi),.. ; ...
//
// This stage only adds `movslq R,R` behind a definition (or makes a load or a copy an extending one). It may do so wherever nobody
// behind the definition looks at the upper half of R: that is the whole proof, it needs no promise about overflow. That the extensions at the
// uses are needless then is found by o2f_facts_stage, and the copies they become are folded by the combiner.
//
//   1. o2f_flow: which values are sign-extended already. A seed is a `movslq R,X` whose R is not.
//   2. backward: D, registers whose upper half somebody reads; M, registers that reach a seed.
//   3. what each definition of such an R would cost: nothing (a load), one op (a copy, or an op put behind it: osx_lay), or
//      it cannot be done ("bad"). An argument that reaches a seed gets its extension in the straight code at the start.
//   4. where it pays: in a loop with no loop inside, R has more seeds than definitions that cost (code that may be jumped over counts half); elsewhere, two seeds of one value in
//      a straight run. A definition in an innermost loop where it does not pay is bad.
//   5. forward: B, registers a bad definition reaches. Seeds of those are dropped, the others decide which definitions are changed.
// ============================================================
#define OSX_SPAN  1536u     // longest loop, in IR ops
#define OSX_ENTRY 64u       // the extension of an argument stands at most this far behind the start of the function
#define OSX_A(i)  S[O2S_W * (i)]
#define OSX_B(i)  S[O2S_W * (i) + 1u]
#define OSX_C(i)  S[O2S_W * (i) + 2u]
#define OSX_N(i)  S[O2S_W * (i) + 3u]
// the note of an op, OSX_N: bits 0-15 registers it defines without extending them, that is later: that reach a seed; then
#define OSX_SEED  (1u << 16)
#define OSX_KEEP  (1u << 17)            // a seed that counts in the end
#define OSX_LOOP  (1u << 18)            // in an innermost loop
#define OSX_KIND(x) (((x) >> 19) & 3u)  // 0: cannot be done   1: in place, no cost   2: in place of a copy   3: an op more (an argument: behind op i)

// Registers whose bits 32..63 op o needs. up: the upper half of what it defines is wanted, or its flags are.
__host__ __device__ inline uint32_t osx_upper(const IrOp& o, const O2Du& d, uint32_t dout, bool fl) {
    const uint32_t all = d.use & 0xFFFFu;
    if (all == 0u) return 0u;
    if ((o.flags & 0x30u) || (d.prop & (O2P_BAIL | O2P_CALL))) return all;
    const uint32_t ix = ir_has_idx(o) ? O2_G(ir_idx_reg(o)) : 0u;
    switch (o.op) {
        // the low half of the result depends on the low halves only
        case IR_ADD_RR64: case IR_SUB_RR64: case IR_AND_RR64: case IR_OR_RR64: case IR_XOR_RR64: case IR_IMUL_RR64:
        case IR_ADD_RI64: case IR_SUB_RI64: case IR_OR_RI64: case IR_XOR_RI64: case IR_IMUL_RRI64: case IR_SHL_I64: case IR_NEG64:
            return (fl || (dout & O2_G(o.r1))) ? all : 0u;
        case IR_AND_RI64:
            return ((o.imm >> 32) != 0ull && (fl || (dout & O2_G(o.r1)))) ? all : 0u;
        case IR_MOV_RR64: case IR_NOT64: case IR_CMOV64: case IR_LEA: case IR_LEA_IDX:
            return (dout & O2_G(o.r1)) ? all : 0u;
        // 32-bit operations
        case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_XOR_RR32: case IR_IMUL_RR32:
        case IR_ADD_RI32: case IR_OR_RI32: case IR_AND_RI32: case IR_SUB_RI32: case IR_XOR_RI32:
        case IR_NEG32: case IR_NOT32: case IR_SHL_CL32: case IR_SHR_CL32: case IR_SAR_CL32: case IR_SHL_I32: case IR_SHR_I32: case IR_SAR_I32:
        case IR_MOV_RR32: case IR_CMP_RR32: case IR_TEST_RR32: case IR_CMP_RI32: case IR_IMUL_RRI32: case IR_LEA32:
        case IR_MOVSXD_RR: case IR_MOVSX_RR8: case IR_MOVZX_RR8: case IR_MOVSX_RR16: case IR_MOVZX_RR16:
        case IR_CDQ: case IR_IDIV32: case IR_DIV32: case IR_MOVD_XR:
            return 0u;
        // narrow stores, and 32-bit operations with a memory operand: the address
        case IR_MOV_MR32: case IR_MOV_MR16: case IR_MOV_MR8: return (O2_G(o.r1) & all) | ix;
        case IR_ADD_RM32: case IR_OR_RM32: case IR_AND_RM32: case IR_SUB_RM32: case IR_XOR_RM32: case IR_IMUL_RM32: case IR_CMP_RM32: case IR_TEST_RM32:
            return (O2_G(o.r2) & all) | ix;
        default: return all;
    }
}
// M backward over the seeds with note bit `sd`; with_d: D and the flags too. OSX_A: M << 16 | D in front of the op, OSX_B: flags wanted there.
template <class SY>
__device__ __noinline__ bool osx_back(SY& sy, const IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ S, const O2Pre* __restrict__ P, uint32_t c_s, uint32_t c_e,
                                      uint32_t sd, bool with_d) {
    for (uint32_t i = c_s; i < c_e; i++) { OSX_A(i) = 0u; if (with_d) OSX_B(i) = 0u; }
    sy.sync();
    const uint32_t end = with_d ? 0xFFFFu : 0u;
    bool again = true;
    for (uint32_t it = 0u; again; it++) {
        if (it >= 64u) return false;
        bool ch = false;
        uint32_t nx = (c_e < n) ? *(volatile uint32_t*)&OSX_A(c_e) : end, nf = (c_e < n && with_d) ? *(volatile uint32_t*)&OSX_B(c_e) : 1u;
        for (uint32_t i = c_e; i-- > c_s;) {
            const O2Pre p = P[i];
            uint32_t out = (p.nx & O2_NX_STOP) ? 0u : nx, f = (p.nx & O2_NX_STOP) ? 0u : nf;
            const uint32_t bt = p.nx & O2_NX_OUT;
            if (bt == O2_NX_OUT) { out |= end; f = 1u; }
            else if (bt) { out |= *(volatile uint32_t*)&OSX_A(bt - 1u); if (with_d) f |= *(volatile uint32_t*)&OSX_B(bt - 1u); }
            const uint32_t def = p.def & 0xFFFFu;
            uint32_t in = out & ~(def | (def << 16));
            if (OSX_N(i) & sd) in |= O2_G(ops[i].r2) << 16;
            if (with_d) {
                const O2Du d = o2_du(ops[i]);
                if (d.prop & O2P_BAIL) { in |= 0xFFFFu; f = 1u; }
                else { in |= osx_upper(ops[i], d, out & 0xFFFFu, (d.def & O2_FLAGS) && f); f = (f && !(d.def & O2_FLAGS)) || (d.use & O2_FLAGS); }
                if (f && !OSX_B(i)) { OSX_B(i) = 1u; ch = true; }
                f |= OSX_B(i);
            }
            in |= OSX_A(i);
            if (in != OSX_A(i)) { OSX_A(i) = in; ch = true; }
            nx = in; nf = f;
        }
        again = sy.any(ch);
    }
    return true;
}
// What holds behind op i (after osx_back)
__device__ __forceinline__ uint32_t osx_out(uint32_t n, const uint32_t* S, const O2Pre* P, uint32_t i) {
    const uint32_t nx = P[i].nx, bt = nx & O2_NX_OUT;
    uint32_t out = ((nx & O2_NX_STOP) || i + 1u >= n) ? 0u : OSX_A(i + 1u);
    if (bt == O2_NX_OUT) out |= 0xFFFFu; else if (bt) out |= OSX_A(bt - 1u);
    return out;
}
// Loop t..e: the registers for which it pays go into OSX_A of its ops.
__device__ __noinline__ void osx_loop(const IrOp* __restrict__ ops, uint32_t* __restrict__ S, uint32_t t, uint32_t e) {
    uint16_t use[16], cost[16]; uint32_t bad = 0u, pay = 0u;
    for (uint32_t r = 0u; r < 16u; r++) use[r] = cost[r] = 0u;
    uint32_t skip = t;
    for (uint32_t i = t; i <= e; i++) {
        if (i > t && OSX_B(i) != 0u) return;                // a loop inside
        const uint32_t x = OSX_N(i), m = x & 0xFFFFu, w = (i < skip) ? 1u : 2u;    // (jumped over by some iterations: half)
        if ((ops[i].op == IR_JCC || ops[i].op == IR_JMP) && (uint32_t)ops[i].imm <= e && (uint32_t)ops[i].imm > skip) skip = (uint32_t)ops[i].imm;
        if (x & OSX_SEED) use[ops[i].r2 & 15u] += w;
        if (m == 0u) continue;
        if (OSX_KIND(x) == 0u) bad |= m;
        else if (OSX_KIND(x) >= 2u) for (uint32_t r = 0u; r < 16u; r++) if ((m >> r) & 1u) cost[r] += w;
    }
    for (uint32_t r = 0u; r < 16u; r++) if (use[r] > cost[r] && !((bad >> r) & 1u)) pay |= 1u << r;
    for (uint32_t i = t; i <= e; i++) atomicOr(&OSX_A(i), pay | OSX_LOOP);
}
// Another seed of the same value in the straight code around seed i
__device__ __forceinline__ bool osx_twice(const IrOp* ops, const uint32_t* S, uint32_t i, uint32_t c_s, uint32_t c_e) {
    const uint32_t r = O2_G(ops[i].r2);
    if (o2_du(ops[i]).def & r) return false;
    for (uint32_t k = i + 1u; k < c_e && k - i <= 32u; k++) {
        if (ops[k].flags & 1u) break;
        if ((OSX_N(k) & OSX_SEED) && O2_G(ops[k].r2) == r) return true;
        const O2Du d = o2_du(ops[k]);
        if ((d.def & r) || (d.prop & (O2P_STOP | O2P_BAIL))) break;
    }
    for (uint32_t k = i; k > c_s && i - k < 32u;) {
        if (ops[k].flags & 1u) break;
        k--;
        const O2Du d = o2_du(ops[k]);
        if ((d.def & r) || (d.prop & (O2P_STOP | O2P_BAIL))) break;
        if ((OSX_N(k) & OSX_SEED) && O2_G(ops[k].r2) == r) return true;
    }
    return false;
}
// Every chunk lays its ops out again, with the extensions of the registers in OSX_C(i) behind op i, each op as close to its old place as they allow.
template <class SY>
__device__ __noinline__ void osx_lay(SY& sy, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ L, uint32_t* __restrict__ S, uint32_t c_s, uint32_t c_e) {
    uint32_t rem = (c_e == n && c_s < n && ops[n - 1u].op == IR_NOP) ? 1u : 0u;
    for (uint32_t i = c_s; i < c_e; i++) rem += (ops[i].op != IR_NOP ? 1u : 0u) + (uint32_t)__popc(OSX_C(i));
    uint32_t q = c_s;
    for (uint32_t i = c_s; i < c_e; i++) {                  // OSX_A: the new place of op i and of its label
        const uint32_t sz = (ops[i].op != IR_NOP ? 1u : 0u) + (uint32_t)__popc(OSX_C(i));
        uint32_t at = q;
        if (sz) {
            if (at < i) at = i;
            if (at > c_e - rem) at = c_e - rem;
            q = at + sz; rem -= sz;
        }
        OSX_A(i) = at;
    }
    sy.sync();
    for (uint32_t i = c_s; i < c_e; i++) {
        if ((ops[i].op == IR_JMP || ops[i].op == IR_JCC) && (uint32_t)ops[i].imm < n) {
            const uint32_t t = (uint32_t)ops[i].imm, nt = OSX_A(t);
            // (the mark of an unlikely arm is the target itself, see ir_cold_mark)
            if (!(ops[i].op == IR_JCC && ops[i].r1 == IR_CC_JTAB) && ops[i].aux == (IR_COLD_MAGIC | t)) ops[i].aux = IR_COLD_MAGIC | nt;
            ops[i].imm = (uint64_t)nt;
        }
        OSX_B(i) = (ops[i].op != IR_NOP) ? 1u : 0u;
    }
    for (uint32_t i = c_e; i-- > c_s;) {
        const uint32_t t = OSX_A(i);
        if (OSX_B(i) && t > i) { ops[t] = ops[i]; L[t] = L[i]; ops[i] = IrOp{IR_NOP, 0, 0, 0, 0u, 0ull}; }
    }
    for (uint32_t i = c_s; i < c_e; i++) {
        const uint32_t t = OSX_A(i);
        if (OSX_B(i) && t < i) { ops[t] = ops[i]; L[t] = L[i]; ops[i] = IrOp{IR_NOP, 0, 0, 0, 0u, 0ull}; }
    }
    for (uint32_t i = c_s; i < c_e; i++) {
        uint32_t w = OSX_A(i) + 1u;
        for (uint32_t m = OSX_C(i); m; m &= m - 1u) {
            uint8_t R = 0u; while (!((m >> R) & 1u)) R++;
            ops[w++] = IrOp{IR_MOVSXD_RR, R, R, 0, 0u, 0ull};
        }
    }
    sy.sync();
    o2l_marks(sy, ops, n, c_s, c_e);
}
template <class SY>
__device__ __noinline__ void osx_stage(SY& sy, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ L, O2Pre* __restrict__ P, uint32_t* __restrict__ S, uint32_t c_s, uint32_t c_e) {
    uint32_t my_n = 0u;
    for (uint32_t i = c_s; i < c_e; i++) if (ops[i].op == IR_MOVSXD_RR && ops[i].r1 != ops[i].r2) my_n = 1u;
    if (!sy.any(my_n != 0u)) return;
    o2l_marks(sy, ops, n, c_s, c_e);
    if (!o2f_flow(sy, ops, n, S, c_s, c_e)) return;
    // ---- 1. notes: definitions that do not extend, seeds ----
    {
        uint32_t lo = 0xFFFFFFFFu, hi = 0xFFFFFFFFu;
        my_n = 0u;
        for (uint32_t i = c_s; i < c_e; i++) {
            lo &= *(volatile uint32_t*)&O2F_LO(i); hi &= *(volatile uint32_t*)&O2F_HI(i);
            const IrOp o = ops[i];
            const O2Du d = o2_du(o);
            const uint32_t nx = O2F_NX(i);
            uint32_t note = 0u;
            if (o.op == IR_MOVSXD_RR && !(o.flags & 0x30u) && o.r1 != RSP && o.r2 != RSP && o.r2 != RBP && !((lo >> (16u + (o.r2 & 15u))) & 1u)) { note = OSX_SEED; my_n = 1u; }
            if (nx & O2F_NX_EDGE) o2f_out(lo, hi, O2F_XF(i), nx, false); else o2f_step(lo, hi, O2F_XF(i), nx);
            note |= d.def & ~(lo >> 16) & 0xFFFFu;
            if (nx & O2F_NX_STOP) { lo = 0xFFFFFFFFu; hi = 0xFFFFFFFFu; }
            OSX_C(i) = note;                                // (OSX_N still is the transfer function)
            P[i] = o2_pre(o, d, n);
        }
        sy.sync();
        for (uint32_t i = c_s; i < c_e; i++) OSX_N(i) = OSX_C(i);
        if (!sy.any(my_n != 0u)) return;
    }
    // ---- 2. who wants the upper half, who reaches a seed ----
    if (!osx_back(sy, ops, n, S, P, c_s, c_e, OSX_SEED, true)) return;
    // ---- 3. the definitions ----
    for (uint32_t i = c_s; i < c_e; i++) {
        uint32_t x = OSX_N(i);
        const uint32_t out = osx_out(n, S, P, i), m = x & 0xFFFFu & (out >> 16);
        x = (x & OSX_SEED) | m;
        if (m != 0u && !(m & out) && (m & (m - 1u)) == 0u && !(m & (O2_G(RSP) | O2_G(RBP)))) {
            const IrOp o = ops[i];
            const uint32_t pr = o2_du(o).prop;
            if (o.flags & 0x30u) ;
            else if (o.op == IR_MOV_RM32 && o.r2 != RSP) x |= 1u << 19;
            else if ((o.op == IR_MOV_RR64 || o.op == IR_MOV_RR32) && o.r2 != RSP && o.r2 != RBP) x |= 2u << 19;
            else if (!(pr & (O2P_BAIL | O2P_STOP | O2P_BRANCH)) && o.op != IR_JTAB) x |= 3u << 19;
        }
        OSX_C(i) = x;
#ifdef OSX_DIAG
        if (m != 0u && OSX_KIND(x) == 0u) printf("OSX bad def n=%u i=%u chunk %u..%u op=%u r1=%u regs %x upper %x\n", n, i, c_s, c_e, (unsigned)ops[i].op, (unsigned)ops[i].r1, m, out & 0xFFFFu);
#endif
    }
    sy.sync();
    for (uint32_t i = c_s; i < c_e; i++) OSX_N(i) = OSX_C(i);
    sy.sync();
    // ---- arguments: an op in the straight code at the start, behind the prologue, takes them along ----
    if (c_s == 0u && c_e > 0u) {
        uint32_t defd = 0u; bool pro = false;
        for (uint32_t z = 0u; z < n && z < OSX_ENTRY && !(z > 0u && (ops[z].flags & 1u)); z++) {
            const IrOp q = ops[z];
            const O2Du d = o2_du(q);
            if (q.op == IR_CLABEL || q.op == IR_JTAB || (d.prop & (O2P_BAIL | O2P_STOP | O2P_BRANCH | O2P_CALL))) break;
            defd |= d.def;
            if (q.op == IR_PROLOGUE_SUB_RSP) { pro = true; continue; }
            if (!pro || q.op == IR_NOP || OSX_N(z) != 0u || (d.prop & O2P_STACK)) continue;
            const uint32_t out = osx_out(n, S, P, z), m = (out >> 16) & ~out & ~defd & O2_ARG_REGS;
            if (m != 0u) OSX_N(z) = m | (3u << 19);
            break;
        }
    }
    sy.sync();
    // ---- 4. where it pays ----
    for (uint32_t i = c_s; i < c_e; i++) { OSX_A(i) = 0u; OSX_B(i) = 0u; OSX_C(i) = 0u; }
    sy.sync();
    for (uint32_t i = c_s; i < c_e; i++)
        if ((ops[i].op == IR_JCC || ops[i].op == IR_JMP) && (uint32_t)ops[i].imm <= i) atomicMax(&OSX_B((uint32_t)ops[i].imm), i + 1u);
    sy.sync();
    for (uint32_t i = c_s; i < c_e; i++) if (OSX_B(i) != 0u && OSX_B(i) - 1u - i <= OSX_SPAN) osx_loop(ops, S, i, OSX_B(i) - 1u);
    sy.sync();
    // ---- 5. what a bad definition reaches (OSX_C) ----
    for (uint32_t i = c_s; i < c_e; i++) {
        uint32_t x = OSX_N(i);
        const uint32_t a = OSX_A(i), m = x & 0xFFFFu;
#ifdef OSX_DIAG
        if (m != 0u && OSX_KIND(x) != 0u && (a & OSX_LOOP) && !(a & m)) printf("OSX def not worth n=%u i=%u op=%u regs %x kind %u pays %x\n", n, i, (unsigned)ops[i].op, m, OSX_KIND(x), a & 0xFFFFu);
#endif
        if (m != 0u && OSX_KIND(x) != 0u && (a & OSX_LOOP) && !(a & m)) x &= ~(3u << 19);
        if ((x & OSX_SEED) && ((a & OSX_LOOP) ? (a & O2_G(ops[i].r2)) != 0u : osx_twice(ops, S, i, c_s, c_e))) x |= OSX_KEEP;
#ifdef OSX_DIAG
        if ((x & OSX_SEED) && !(x & OSX_KEEP)) printf("OSX seed not worth n=%u i=%u r=%u loop=%u\n", n, i, (unsigned)ops[i].r2, (a >> 18) & 1u);
#endif
        OSX_B(i) = x;                                       // (osx_twice reads the seeds of its own chunk only, but leave them be)
        OSX_C(i) = (i == 0u) ? 0xFFFFu : 0u;
    }
    sy.sync();
    for (uint32_t i = c_s; i < c_e; i++) OSX_N(i) = OSX_B(i);
    sy.sync();
    bool again = true;
    for (uint32_t it = 0u; again; it++) {
        if (it >= 64u) return;
        bool ch = false;
        uint32_t b = 0u;
        for (uint32_t i = c_s; i < c_e; i++) {
            b |= *(volatile uint32_t*)&OSX_C(i);
            const uint32_t x = OSX_N(i), nx = P[i].nx, bt = nx & O2_NX_OUT;
            b &= ~P[i].def;
            if (OSX_KIND(x) == 0u) b |= x & 0xFFFFu; else b &= ~(x & 0xFFFFu);
            if (bt && bt != O2_NX_OUT && (b & ~*(volatile uint32_t*)&OSX_C(bt - 1u))) ch |= (b & ~atomicOr(&OSX_C(bt - 1u), b)) != 0u;
            if (nx & O2_NX_STOP) b = 0u;
        }
        if (c_s < c_e && c_e < n && (b & ~*(volatile uint32_t*)&OSX_C(c_e))) ch |= (b & ~atomicOr(&OSX_C(c_e), b)) != 0u;
        again = sy.any(ch);
    }
    {
        uint32_t b = 0u;
        my_n = 0u;
        for (uint32_t i = c_s; i < c_e; i++) {
            b |= OSX_C(i);
            uint32_t x = OSX_N(i);
#ifdef OSX_DIAG
            if ((x & OSX_KEEP) && (b & O2_G(ops[i].r2))) printf("OSX seed reached by bad n=%u i=%u r=%u\n", n, i, (unsigned)ops[i].r2);
#endif
            if ((x & OSX_KEEP) && (b & O2_G(ops[i].r2))) OSX_N(i) = x & ~OSX_KEEP; else if (x & OSX_KEEP) my_n = 1u;
            b &= ~P[i].def;
            if (OSX_KIND(x) == 0u) b |= x & 0xFFFFu; else b &= ~(x & 0xFFFFu);
            if (P[i].nx & O2_NX_STOP) b = 0u;
        }
        if (!sy.any(my_n != 0u)) return;
    }
    // ---- the definitions that reach a seed that counts ----
    if (!osx_back(sy, ops, n, S, P, c_s, c_e, OSX_KEEP, false)) return;
    for (uint32_t i = c_s; i < c_e; i++) OSX_C(i) = (osx_out(n, S, P, i) >> 16) & OSX_N(i) & 0xFFFFu;
    sy.sync();
    uint32_t add = 0u, room = 0u;
    for (uint32_t i = c_s; i < c_e; i++) {
        const uint32_t k = OSX_KIND(OSX_N(i));
        if (ops[i].op == IR_NOP) room++;
        if (!OSX_C(i) || k != 3u) { if (OSX_C(i) && k) ops[i].op = (k == 1u) ? IR_MOVSXD_RM : IR_MOVSXD_RR; OSX_C(i) = 0u; }
        else add += (uint32_t)__popc(OSX_C(i));
    }
    if (c_e == n && room != 0u) room--;                     // (no label moves to the end of the array)
    for (uint32_t i = c_s; i < c_e && add > room; i++) { add -= (uint32_t)__popc(OSX_C(i)); OSX_C(i) = 0u; }   // (wasted, not wrong: every extension may be left out)
    if (sy.any(add != 0u)) osx_lay(sy, ops, n, L, S, c_s, c_e);
}
