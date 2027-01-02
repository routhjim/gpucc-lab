#pragma once
// ============================================================
// Named objects in registers across the whole function (O2_SW_GSLOT; GPUCC_GLOBSLOT=0 switches it off). docs/facts.md, "Named objects".
// Included by gpu_ir_opt2.cuh; opt2_run calls ogs_stage once, behind loop inversion and in front of o2p_stage, when k_vreg comes next.
//
//     ax = x; if (x != 0) ax = x * bx;  tmp = ax;      with ax, tmp global
//
// Remembered memory (o2m_stage) knows what a global holds along straight code and into the arms of an `if`, but a store in an arm ends that at the join,
// and with it the chance to see that the earlier store is overwritten. Here a place (an object and an offset, one width) gets a frame slot of its own beside
// its memory; k_vreg gives the slot a register. Two questions, both asked over the whole flow of control:
//
//   forward   A: the slot holds what the place holds, on every way that leads here. A load there reads the slot. Every other load of the place, and every
//             store to it, also writes the slot if somebody reads it later (V, backward). Where only the way into a loop lacks the value, the place is
//             loaded in front of the loop (not into the register of anything: one that is free there).
//   backward  D: on every way from here the place is stored again before anything can read it. A store there goes.
//
// No store is added or moved, so no other thread can see one that the source does not make. What ends A or needs the memory (D):
//   - another access that may overlap: the same object by its bytes (an index: anywhere in it), a pointer by irf_may_alias(). Two names are two objects,
//     unless one may share its storage (IR_SYM_SHARED): such a name is treated like a pointer;
//   - an access of class 0 (it may be volatile or atomic), a call (one that is known to write nothing still reads), and every op not named in ogs_effect;
//   - D alone: the function's end, and a loop without a way out (whoever looks at the object then must find it).
// setjmp and signal handlers need nothing more: both are calls or volatile, by the rules of C.
//
// Scratch: S (O2S_W words per op), by phase; L and P.
// ============================================================
#define OGS_K     32u      // places per function
#define OGS_ROUND 64u      // proposals looked at
#define OGS_WARM  256u     // a chunk looks this far back for the address of an object
#define OGS_AHEAD 5u       // a loop that would load more places than this in front leaves it to the loops inside (they would be spilled: fourinarow)
#define OGS_LOOP  3000u    // longest loop that gets a load in front, in IR ops
#define OGS_O(i) S[O2S_W * (i)]          // own access: place + 1 | OGS_LD / OGS_ST; later what becomes of it
#define OGS_X(i) S[O2S_W * (i) + 1u]     // places whose content may change here        (first: lowest jump to the op)
#define OGS_R(i) S[O2S_W * (i) + 2u]     // places that may be read here               (first: highest jump to the op)
#define OGS_A(i) S[O2S_W * (i) + 3u]
#define OGS_J(i) S[O2S_W * (i) + 4u]     // A over the jumps to the op; then D
#define OGS_V(i) S[O2S_W * (i) + 5u]     // first: the op that made the address of the object + 1
#define OGS_H(i) S[O2S_W * (i) + 6u]     // first: the offset in the object;  places loaded in front of the loop that starts here
#define OGS_LD   0x100u
#define OGS_ST   0x200u
#define OGS_SLOT 0x400u    // a load: from the slot
#define OGS_DEF  0x800u    // the slot is written behind it
#define OGS_DEAD 0x1000u   // a store that nobody reads
#define OGS_CST  0x2000u   // a store of the place's constant, C[].c; a load that gives it
#define OGS_SOME 0x80000000u   // in OGS_V: an address somewhere in the object
struct OgsPlace { uint64_t sym, c; int32_t d; uint32_t w, fact; bool got; };   // got: the object's address comes from the GOT

// The addresses of named objects that registers hold, along straight code.
struct OgsRegs { uint32_t at[16]; int32_t off[16]; uint32_t known, some; };   // some: an address in the object, nobody knows where
__device__ __forceinline__ void ogs_regs_step(OgsRegs& g, const IrOp& o, uint32_t i) {
    const uint32_t dg = o2_du(o).def & 0xFFFFu;
    if (dg == 0u) return;
    const uint32_t k0 = g.known, s0 = g.some;
    g.known &= ~dg; g.some &= ~dg;
    if ((o.flags & 0x30u) || o.r1 > 15u) return;
    if ((o.op == IR_LEA_RIP_RELOC && o.r2 == REL_SYM) || (o.op == IR_MOV_RIP_GOT && o.r2 == 0u)) {
        g.at[o.r1] = i + 1u; g.off[o.r1] = (o.op == IR_LEA_RIP_RELOC) ? (int32_t)o.aux : 0; g.known |= 1u << o.r1;
        return;
    }
    if ((o.op == IR_ADD_RR64 || o.op == IR_LEA_IDX) && o.r2 < 16u) {           // object + index, either way round
        const uint8_t a = o.op == IR_ADD_RR64 ? o.r1 : o.r2, b = o.op == IR_ADD_RR64 ? o.r2 : (uint8_t)ir_idx_reg(o);
        const bool ka = ((k0 | s0) >> a) & 1u, kb = b < 16u && (((k0 | s0) >> b) & 1u);
        if (ka != kb && (ka || o.op == IR_ADD_RR64 || ir_idx_scale(o) == 0u)) { g.at[o.r1] = g.at[ka ? a : b]; g.some |= 1u << o.r1; }
        return;
    }
    uint8_t y = 0u; int64_t c = 0;
    if (o.op == IR_ADD_RI64) { y = o.r1; c = (int64_t)o.imm; }
    else if (o.op == IR_SUB_RI64) { y = o.r1; c = -(int64_t)o.imm; }
    else if (o.op == IR_LEA && o.r2 < 16u) { y = o.r2; c = (int64_t)(int32_t)(int64_t)o.imm; }
    else if (o.op == IR_MOV_RR64 && o.r2 < 16u) y = o.r2;
    else return;
    if ((s0 >> y) & 1u) { g.at[o.r1] = g.at[y]; g.some |= 1u << o.r1; return; }
    if (!((k0 >> y) & 1u)) return;
    const int64_t t = (int64_t)g.off[y] + c;
    if (t <= -0x20000000LL || t >= 0x20000000LL) return;
    g.at[o.r1] = g.at[y]; g.off[o.r1] = (int32_t)t; g.known |= 1u << o.r1;
}

// What op i does to the places: x = their content may change, r = they may be read. false: nothing is known of the op, the function is left alone.
__device__ __noinline__ bool ogs_effect(const IrOp* __restrict__ ops, const uint32_t* __restrict__ S, const uint32_t* __restrict__ F, uint32_t i,
                                        const OgsPlace* C, uint32_t nc, uint32_t& x, uint32_t& r) {
    const IrOp o = ops[i];
    const uint32_t all = nc >= 32u ? 0xFFFFFFFFu : (1u << nc) - 1u;
    x = 0u; r = 0u;
    if (o.op == IR_NOP || o.op == IR_FRAME_KILL || o.op == IR_CLABEL || o.op == IR_LEA || o.op == IR_LEA_IDX || o.op == IR_JTAB) return true;
    if (o.op == IR_VEX) return false;
    const O2Du du = o2_du(o);
    if (du.prop & O2P_BAIL) return false;
    if (o.op == IR_RET || o.op == IR_UD2) { r = all; return true; }
    if (du.prop & O2P_CALL) { r = all; x = (o.op == IR_CALL_SYM && (F[i] & IRF_CALL_NOWRITE)) ? 0u : all; return true; }
    if (o.flags & 0x30u) { x = r = all; return true; }
    if (o.op == IR_JMP || o.op == IR_JCC || o.op == IR_PUSH || o.op == IR_POP || o.op == IR_LEAVE || o.op == IR_PROLOGUE_SUB_RSP) return true;
    const uint32_t mk = o2m_kind(o.op);
    if (mk == 0u) {
        if (!ir_is_mem_op(o.op) && ((du.prop & O2P_PURE) || o.op == IR_IDIV64 || o.op == IR_DIV64 || o.op == IR_IDIV32 || o.op == IR_DIV32)) return true;
        x = r = all;
        return true;
    }
    const uint8_t b = (mk >= 3u) ? o.r1 : o.r2;
    if (b == RBP || b == RSP) return true;                           // the frame: none of it has a name
    const uint32_t f = o2p_fact(o, F[i]), own = OGS_O(i) & 0xFFu;
    if (f == 0u) { x = r = all; return true; }
    const uint32_t at = OGS_V(i) & ~OGS_SOME;
    const bool named = at != 0u && !(ops[at - 1u].imm & IR_SYM_SHARED), idx = ir_has_idx(o) || (OGS_V(i) & OGS_SOME);
    const int64_t d = (int64_t)(int32_t)OGS_H(i), w = (int64_t)o2m_width(o.op);
    uint32_t m = 0u;
    for (uint32_t k = 0u; k < nc; k++) {
        if (own == k + 1u) continue;
        if (named) {
            if (ops[at - 1u].imm != C[k].sym) continue;
            if (!idx) { if (d < (int64_t)C[k].d + (int64_t)C[k].w && (int64_t)C[k].d < d + w) m |= 1u << k; continue; }
        }
        if (irf_may_alias(C[k].fact, f, false)) m |= 1u << k;
    }
    if (mk >= 3u) x = m; else r = m;
    return true;
}
// A loop without a way out ends at the jump i.
__device__ __noinline__ bool ogs_endless(const IrOp* ops, uint32_t t, uint32_t i) {
    if (i - t > OGS_LOOP) return true;
    for (uint32_t k = t; k < i; k++) {
        if (ops[k].op == IR_RET) return false;
        if ((ops[k].op == IR_JMP || ops[k].op == IR_JCC) && ((uint32_t)ops[k].imm < t || (uint32_t)ops[k].imm > i)) return false;
    }
    return true;
}
// What a load leaves in its register when memory holds c
__device__ __forceinline__ uint64_t ogs_loaded(uint8_t op, uint64_t c) {
    return op == IR_MOVSXD_RM ? (uint64_t)(int64_t)(int32_t)(uint32_t)c : op == IR_MOVSX_RM16 ? (uint64_t)(int64_t)(int16_t)(uint16_t)c : op == IR_MOVSX_RM8 ? (uint64_t)(int64_t)(int8_t)(uint8_t)c : c;
}
// What a copy or an extension from register to register leaves of x. false: another op.
__device__ __forceinline__ bool ogs_copied(uint8_t op, uint64_t& x) {
    switch (op) {
        case IR_MOV_RR64: return true;
        case IR_MOV_RR32: x = (uint64_t)(uint32_t)x; return true;
        case IR_MOVSXD_RR: x = (uint64_t)(int64_t)(int32_t)(uint32_t)x; return true;
        case IR_MOVZX_RR16: x &= 0xFFFFull; return true;
        case IR_MOVSX_RR16: x = (uint64_t)(int64_t)(int16_t)(uint16_t)x; return true;
        case IR_MOVZX_RR8: x &= 0xFFull; return true;
        case IR_MOVSX_RR8: x = (uint64_t)(int64_t)(int8_t)(uint8_t)x; return true;
        default: return false;
    }
}
// The constant that store i writes, or a copy i gives: made by an op further up, or loaded from a place that holds one. Nothing between that op and i writes the register, and
// every label between them is reached from between them only (OGS_A, OGS_J: lowest and highest jump to the op). Behind a copy `v = u` the register u may get another
// value, which a jump back to a label in front of the copy brings to it (`while (n--)`): from there on, the labels are asked as seen from the copy.
__device__ __noinline__ bool ogs_const(const IrOp* __restrict__ ops, const uint32_t* __restrict__ S, const OgsPlace* C, uint32_t i, uint64_t& c) {
    uint8_t v = ops[i].r2, by[4]; uint32_t nb = 0u, lo = 0xFFFFFFFFu, at = i;
    const uint32_t w = o2m_width(ops[i].op);                 // (0: a copy)
    if (w == 0u) by[nb++] = ops[i].op;
    for (uint32_t j = i, steps = 0u; j > 0u && steps < 400u; steps++) {
        if (OGS_A(j) != 0xFFFFFFFFu) { if (OGS_J(j) >= at) return false; if (OGS_A(j) < lo) lo = OGS_A(j); }
        const IrOp q = ops[--j];
        if (q.op == IR_NOP || q.op == IR_FRAME_KILL) continue;
        if (q.op == IR_CLABEL) return false;
        if (!(o2_du(q).def & O2_G(v))) continue;
        if ((q.flags & 0x30u) || lo <= j) return false;
        uint64_t x = 0ull;
        if (q.r2 < 16u && ogs_copied(q.op, x)) { if (nb == 4u) return false; by[nb++] = q.op; v = q.r2; at = j; lo = 0xFFFFFFFFu; continue; }
        if ((OGS_O(j) & (OGS_LD | OGS_CST)) == (OGS_LD | OGS_CST)) x = ogs_loaded(q.op, C[(OGS_O(j) & 0xFFu) - 1u].c);
        else if (q.op == IR_MOV_RI64) x = (uint64_t)q.imm;
        else if (q.op == IR_MOV_RI32) x = (uint64_t)(uint32_t)q.imm;
        else return false;
        while (nb != 0u) ogs_copied(by[--nb], x);
        c = (w == 0u || w == 8u) ? x : x & ((1ull << (8u * w)) - 1ull);
        return true;
    }
    return false;
}
// A zero is made with `xor`, which writes the flags: not where somebody behind op i still reads them
#define OGS_ZERO_OK(v, i) ((v) != 0ull || ((i) + 1u < n && !(L[(i) + 1u] & O2_FLAGS)))
#define OGS_FALLS(i) (!(P[i].nx & O2_NX_STOP) && (i) + 1u < n)

// The places, the same in every chunk. Returns their number.
template <class SY>
__device__ __noinline__ uint32_t ogs_places(SY& sy, const IrOp* __restrict__ ops, uint32_t* __restrict__ S, const uint32_t* __restrict__ F, uint32_t c_s, uint32_t c_e, OgsPlace* C) {
    uint32_t nc = 0u;
    for (uint32_t round = 0u; round < OGS_ROUND && nc < OGS_K; round++) {
        uint32_t best = 0u;
        for (uint32_t i = c_s; i < c_e; i++) {
            if (!(OGS_O(i) & (OGS_LD | OGS_ST)) || (OGS_O(i) & 0xFFu)) continue;
            const uint32_t key = ((F[i] & IRF_COLD) ? 0u : (F[i] & IRF_DEPTH_MASK) << 28) | (0x0FFFFFFFu - i);
            if (key > best) best = key;
        }
        best = sy.max_all(best);
        if (best == 0u) break;
        const uint32_t r = 0x0FFFFFFFu - (best & 0x0FFFFFFFu);
        const OgsPlace p{ops[OGS_V(r) - 1u].imm, 0ull, (int32_t)OGS_H(r), o2m_width(ops[r].op), F[r] & IRF_ACC_MASK, ops[OGS_V(r) - 1u].op == IR_MOV_RIP_GOT};
        uint32_t cnt = 0u;
        for (uint32_t step = 0u; step < 2u; step++) {
            for (uint32_t i = c_s; i < c_e; i++) {
                if (!(OGS_O(i) & (OGS_LD | OGS_ST)) || (OGS_O(i) & 0xFFu)) continue;
                if (ops[OGS_V(i) - 1u].imm != p.sym || (int32_t)OGS_H(i) != p.d || o2m_width(ops[i].op) != p.w || (F[i] & IRF_ACC_MASK) != p.fact) continue;
                if (step == 0u) { cnt++; continue; }
                if (cnt >= 2u) OGS_O(i) |= nc + 1u; else OGS_O(i) = 0u;      // (a place with a single access gains nothing)
            }
            if (step == 0u) {                                                   // two accesses, in one chunk or in two
                const uint32_t hi = sy.max_all(cnt ? c_s + 1u : 0u), lo = ~sy.max_all(cnt ? ~(c_s + 1u) : 0u);
                cnt = (sy.max_all(cnt) >= 2u || hi != lo) ? 2u : 1u;
            }
        }
        sy.sync();
        if (cnt >= 2u) C[nc++] = p;
    }
    return nc;
}
// A of every op, or (cst) the places whose content is their constant there, into P[].use
template <class SY>
__device__ __noinline__ bool ogs_forward(SY& sy, const IrOp* __restrict__ ops, O2Pre* __restrict__ P, uint32_t* __restrict__ S, uint32_t n, uint32_t c_s, uint32_t c_e, bool cst) {
    #define OGS_IN(i) (*(cst ? &P[i].use : &OGS_A(i)))
    #define OGS_JP(i) (*(cst ? &P[i].def : &OGS_J(i)))
    const auto gone = [&](uint32_t a, uint32_t i) -> uint32_t {       // behind op i
        const uint32_t q = OGS_O(i), b = (q & 0xFFu) ? 1u << ((q & 0xFFu) - 1u) : 0u;
        a &= ~OGS_X(i);
        return !cst ? a | b : !(q & OGS_ST) ? a : (q & OGS_CST) ? a | b : a & ~b;
    };
    for (uint32_t i = c_s; i < c_e; i++) { OGS_IN(i) = 0xFFFFFFFFu; OGS_JP(i) = 0xFFFFFFFFu; }
    sy.sync();
    bool again = true;
    for (uint32_t it = 0u; again && it < 200u; it++) {
        uint32_t ch = 0u, fall = 0xFFFFFFFFu;
        if (c_s < c_e && c_s > 0u && OGS_FALLS(c_s - 1u)) fall = gone(OGS_IN(c_s - 1u), c_s - 1u);
        for (uint32_t i = c_s; i < c_e; i++) {
            const uint32_t a = (i == 0u || ops[i].op == IR_CLABEL) ? 0u : (fall | (cst ? 0u : OGS_H(i))) & OGS_JP(i);
            if (a != OGS_IN(i)) { OGS_IN(i) = a; ch = 1u; }
            const uint32_t out = gone(a, i), bt = P[i].nx & O2_NX_OUT;
            if (bt && bt != O2_NX_OUT && (OGS_JP(bt - 1u) & ~out)) { atomicAnd(&OGS_JP(bt - 1u), out); ch = 1u; }
            fall = OGS_FALLS(i) ? out : 0xFFFFFFFFu;
        }
        again = sy.any(ch != 0u);
    }
    return !again;
    #undef OGS_IN
    #undef OGS_JP
}
// V (dead = false) or D (true) of every op, from behind
template <class SY>
__device__ __noinline__ bool ogs_backward(SY& sy, const O2Pre* __restrict__ P, uint32_t* __restrict__ S, uint32_t n, uint32_t c_s, uint32_t c_e, bool dead) {
    #define OGS_W(i) S[O2S_W * (i) + (dead ? 4u : 5u)]
    for (uint32_t i = c_s; i < c_e; i++) OGS_W(i) = dead ? 0xFFFFFFFFu : 0u;
    sy.sync();
    bool again = true;
    for (uint32_t it = 0u; again && it < 200u; it++) {
        uint32_t ch = 0u;
        for (uint32_t i = c_e; i-- > c_s;) {
            const uint32_t bt = P[i].nx & O2_NX_OUT, q = OGS_O(i), b = (q & 0xFFu) ? 1u << ((q & 0xFFu) - 1u) : 0u;
            uint32_t v;
            if (dead) {
                v = 0xFFFFFFFFu;
                if (!(P[i].nx & O2_NX_STOP)) v = i + 1u < n ? OGS_W(i + 1u) & ~OGS_H(i + 1u) : 0u;      // (the load in front of a loop reads)
                if (bt) v &= bt == O2_NX_OUT ? 0u : OGS_W(bt - 1u);
                v &= ~OGS_R(i);
                if (b) { if (q & OGS_ST) v |= b; else if (!(q & (OGS_SLOT | OGS_CST))) v &= ~b; }
            } else {
                v = OGS_FALLS(i) ? OGS_W(i + 1u) & ~OGS_H(i + 1u) : 0u;
                if (bt && bt != O2_NX_OUT) v |= OGS_W(bt - 1u);
                if (b) { if (q & OGS_SLOT) v |= b; else if (!(q & OGS_LD) || !(q & OGS_CST)) v &= ~b; }
            }
            if (v != OGS_W(i)) { OGS_W(i) = v; ch = 1u; }
        }
        again = sy.any(ch != 0u);
    }
    return !again;
    #undef OGS_W
}

// Returns true (in every chunk alike) when it changed the function; the marks, L and P are right then.
template <class SY>
__device__ __noinline__ bool ogs_stage(SY& sy, uint32_t lane, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ L, O2Pre* __restrict__ P,
                                       uint32_t* __restrict__ S, uint32_t* __restrict__ F, IrFuncMeta* fm, uint32_t passes, uint32_t c_s, uint32_t c_e) {
    uint32_t my_f = 0u;
    if (lane == 0u && c_e >= 8u && ops[0].op == IR_PUSH && ops[0].r1 == RBP && ops[1].op == IR_MOV_RR64 && ops[1].r1 == RBP && ops[1].r2 == RSP)
        for (uint32_t i = 2u; i < 8u; i++) if (ops[i].op == IR_PROLOGUE_SUB_RSP && ops[i].imm < 0x10000000ull && (ops[i].imm & 15ull) == 0ull) { my_f = (uint32_t)ops[i].imm + 1u; break; }
    const uint32_t f1 = sy.max_all(my_f);
    if (f1 == 0u) return false;
    const uint32_t frame = f1 - 1u;
    // ---- the jumps to every op, and the accesses whose object has a name ----
    for (uint32_t i = c_s; i < c_e; i++) { OGS_O(i) = 0u; OGS_X(i) = 0xFFFFFFFFu; OGS_R(i) = 0u; OGS_V(i) = 0u; OGS_H(i) = 0u; }
    sy.sync();
    for (uint32_t i = c_s; i < c_e; i++)
        if ((ops[i].op == IR_JMP || ops[i].op == IR_JCC) && (uint32_t)ops[i].imm < n) { atomicMin(&OGS_X((uint32_t)ops[i].imm), i); atomicMax(&OGS_R((uint32_t)ops[i].imm), i); }
    sy.sync();
    uint32_t my_n = 0u;
    {
        OgsRegs g; g.known = g.some = 0u;
        for (uint32_t i = c_s > OGS_WARM ? c_s - OGS_WARM : 0u; i < c_e; i++) {
            const IrOp o = ops[i];
            if (OGS_X(i) != 0xFFFFFFFFu || o.op == IR_CLABEL) g.known = g.some = 0u;
            if (o.op == IR_NOP || o.op == IR_FRAME_KILL) continue;
            const uint32_t mk = o2m_kind(o.op);
            if (i >= c_s && mk != 0u && !(o.flags & 0x30u)) {
                const uint8_t b = (mk >= 3u) ? o.r1 : o.r2, v = (mk >= 3u) ? o.r2 : o.r1;
                if (b < 16u && ((g.known >> b) & 1u)) {
                    const int64_t d = (int64_t)g.off[b] + (int64_t)(int32_t)(int64_t)o.imm;
                    if (d > -0x40000000LL && d < 0x40000000LL) {
                        OGS_V(i) = g.at[b]; OGS_H(i) = (uint32_t)(int32_t)d;
                        if ((mk & 1u) && !ir_has_idx(o) && v < 16u && v != RSP && v != RBP && o2p_fact(o, F[i]) != 0u && !(ops[g.at[b] - 1u].imm & IR_SYM_SHARED)) { OGS_O(i) |= mk == 1u ? OGS_LD : OGS_ST; my_n++; }
                    }
                } else if (b < 16u) {
                    const uint32_t ks = g.known | g.some;
                    const uint8_t x = ir_has_idx(o) ? (uint8_t)ir_idx_reg(o) : 0xFFu;
                    const bool kb = (ks >> b) & 1u, kx = x < 16u && ir_idx_scale(o) == 0u && ((ks >> x) & 1u);
                    if (kb != kx) OGS_V(i) = g.at[kb ? b : x] | OGS_SOME;
                }
            }
            ogs_regs_step(g, o, i);
        }
    }
    if (!sy.any(my_n != 0u)) return false;
    OgsPlace C[OGS_K];
    const uint32_t nc = ogs_places(sy, ops, S, F, c_s, c_e, C);
    if (nc == 0u) return false;
    if (!o2l_liveness(sy, ops, n, L, P, c_s, c_e)) return false;
    sy.sync();
    // ---- what every op does to them. (A holds the lowest jump, J the highest until the loops are known) ----
    uint32_t my_bad = 0u;
    for (uint32_t i = c_s; i < c_e; i++) {
        uint32_t x, r;
        if (!ogs_effect(ops, S, F, i, C, nc, x, r)) { my_bad = 1u; break; }
        OGS_A(i) = OGS_X(i); OGS_J(i) = OGS_R(i);
        OGS_X(i) = x; OGS_R(i) = r;
        if (ops[i].op == IR_JMP && (uint32_t)ops[i].imm <= i && ogs_endless(ops, (uint32_t)ops[i].imm, i)) OGS_R(i) = 0xFFFFFFFFu;
    }
    if (sy.any(my_bad != 0u)) return false;
    // ---- places that hold a constant; what is loaded from one may be the constant of the next ----
    uint32_t havec = 0u;
    for (uint32_t round = 0u; round < 4u; round++) {
        uint32_t my_new = 0u;
        for (uint32_t k = 0u; k < nc; k++) {
            if ((havec >> k) & 1u) continue;
            uint32_t first = 0u; uint64_t c = 0ull;
            for (uint32_t i = c_s; i < c_e && first == 0u; i++) if ((OGS_O(i) & 0xFFu) == k + 1u && (OGS_O(i) & OGS_ST) && ogs_const(ops, S, C, i, c)) first = 0xFFFFFFFFu - i;
            first = sy.max_all(first);
            if (first != 0u && ogs_const(ops, S, C, 0xFFFFFFFFu - first, C[k].c)) havec |= 1u << k;
        }
        sy.sync();
        // (found first, noted then: the answer must not depend on which chunk is ahead)
        for (uint32_t i = c_s; i < c_e; i++) {
            const uint32_t q = OGS_O(i) & 0xFFu; uint64_t c = 0ull;
            OGS_H(i) = (q && (OGS_O(i) & (OGS_ST | OGS_CST)) == OGS_ST && ((havec >> (q - 1u)) & 1u) && ogs_const(ops, S, C, i, c) && c == C[q - 1u].c) ? 1u : 0u;
        }
        sy.sync();
        for (uint32_t i = c_s; i < c_e; i++) { if (OGS_H(i)) { OGS_O(i) |= OGS_CST; my_new = 1u; } OGS_H(i) = 0u; }
        if (!sy.any(my_new != 0u)) break;
        if (!ogs_forward(sy, ops, P, S, n, c_s, c_e, true)) return false;
        for (uint32_t i = c_s; i < c_e; i++) { const uint32_t q = OGS_O(i) & 0xFFu; if (q && (OGS_O(i) & OGS_LD) && (((havec & P[i].use) >> (q - 1u)) & 1u) && OGS_ZERO_OK(ogs_loaded(ops[i].op, C[q - 1u].c), i)) OGS_O(i) |= OGS_CST; }
        sy.sync();
    }
    // ---- a copy of a register that holds a constant since before a join (the value pass forgets there) ----
    uint32_t my_any = 0u;
    for (uint32_t i = c_s; i < c_e; i++) {
        uint64_t c = 0ull, x = 0ull;
        OGS_H(i) = (ogs_copied(ops[i].op, x) && !(ops[i].flags & 0x30u) && ops[i].r1 < 16u && ops[i].r1 != RSP && ops[i].r1 != RBP && ops[i].r2 < 16u && ops[i].r2 != RSP && ops[i].r2 != RBP &&
                    ogs_const(ops, S, C, i, c) && c < 0x80000000ull && OGS_ZERO_OK(c, i)) ? 1u : 0u;
        OGS_V(i) = (uint32_t)c;
    }
    sy.sync();
    for (uint32_t i = c_s; i < c_e; i++) {
        if (OGS_H(i)) { ops[i].op = IR_MOV_RI64; ops[i].r2 = 0u; ops[i].aux = 0u; ops[i].imm = OGS_V(i); my_any = 1u; }
        OGS_V(i) = OGS_H(i) = 0u;
    }
    sy.sync();
    const bool consts = havec != 0u || sy.any(my_any != 0u);
    // ---- loads in front of loops: asked for here, kept where they give something ----
    for (uint32_t i = c_s; i < c_e; i++) OGS_V(i) = OGS_H(i) = 0u;
    sy.sync();
    for (uint32_t t = c_s; t < c_e; t++) {
        const uint32_t lo = OGS_A(t), e = OGS_J(t);
        if (t < 8u || lo == 0xFFFFFFFFu || lo < t || e - t > OGS_LOOP || (F[t] & IRF_COLD) || !OGS_FALLS(t - 1u) || (O2_CALLER_SAVED & 0xFFFFu & ~O2_G(RSP) & ~L[t]) == 0u) continue;
        uint32_t ld = 0u, x = 0u;
        for (uint32_t i = t; i <= e; i++) { x |= OGS_X(i); if ((OGS_O(i) & OGS_LD) && (OGS_O(i) & 0xFFu) && !(F[i] & IRF_COLD)) ld |= 1u << ((OGS_O(i) & 0xFFu) - 1u); }
        ld &= ~x;
        for (uint32_t k = 0u; k < nc; k++) if (((ld >> k) & 1u) && !(C[k].d >= 0 && C[k].d < 64)) ld &= ~(1u << k);      // (an object may be shorter than its declaration says nothing of)
        OGS_H(t) = (uint32_t)__popc(ld) > OGS_AHEAD ? 0u : ld;
    }
    sy.sync();
    if (!ogs_forward(sy, ops, P, S, n, c_s, c_e, false)) return false;
    uint32_t my_ld = 0u;
    for (uint32_t i = c_s; i < c_e; i++) {
        const uint32_t q = OGS_O(i) & 0xFFu;
        if (q && (OGS_O(i) & OGS_LD) && (OGS_O(i) & OGS_CST)) my_any = 1u;
        else if (q && (OGS_O(i) & OGS_LD) && ((OGS_A(i) >> (q - 1u)) & 1u)) { OGS_O(i) |= OGS_SLOT; if (!(F[i] & IRF_COLD)) my_ld |= 1u << (q - 1u); }
    }
    const uint32_t used = sy.or_all(my_ld);
    for (uint32_t i = c_s; i < c_e; i++) { const uint32_t q = OGS_O(i) & 0xFFu; if (q && !((used >> (q - 1u)) & 1u)) OGS_O(i) &= ~OGS_SLOT; }
    sy.sync();
    // A load in front of an inner loop whose value the loop around it brings along is none; then (V, which looks past those) whether anybody reads it.
    for (uint32_t t = c_s; t < c_e; t++) {
        const uint32_t h = OGS_H(t);
        if (h == 0u) continue;
        const uint32_t q = OGS_O(t - 1u) & 0xFFu;
        OGS_J(t) = h & OGS_A(t) & ~((OGS_A(t - 1u) & ~OGS_X(t - 1u)) | (q ? 1u << (q - 1u) : 0u));
    }
    sy.sync();
    for (uint32_t t = c_s; t < c_e; t++) if (OGS_H(t) != 0u) OGS_H(t) = OGS_J(t);
    sy.sync();
    if (!ogs_backward(sy, P, S, n, c_s, c_e, false)) return false;
    for (uint32_t t = c_s; t < c_e; t++) OGS_H(t) &= OGS_V(t);
    sy.sync();
    for (uint32_t i = c_s; i < c_e; i++) {
        const uint32_t q = OGS_O(i) & 0xFFu;
        if (q == 0u || (OGS_O(i) & OGS_SLOT) || (OGS_O(i) & (OGS_LD | OGS_CST)) == (OGS_LD | OGS_CST)) continue;
        if (OGS_FALLS(i) && ((OGS_V(i + 1u) & ~OGS_H(i + 1u)) >> (q - 1u)) & 1u) OGS_O(i) |= OGS_DEF;
    }
    sy.sync();
    if (!ogs_backward(sy, P, S, n, c_s, c_e, true)) return false;
    for (uint32_t i = c_s; i < c_e; i++) {
        const uint32_t q = OGS_O(i) & 0xFFu;
        if (q == 0u) continue;
        if ((OGS_O(i) & OGS_ST) && i + 1u < n && (((OGS_J(i + 1u) & ~OGS_H(i + 1u)) >> (q - 1u)) & 1u)) OGS_O(i) |= OGS_DEAD;
        if (OGS_O(i) & (OGS_DEAD | OGS_SLOT)) my_any = 1u;
    }
    if (!sy.any(my_any != 0u)) return false;
    // ---- room: every chunk lays its ops out again, each as close to its old place as the new ones allow ----
    uint32_t rem = (c_e == n && c_s < n && ops[n - 1u].op == IR_NOP) ? 1u : 0u;      // (no label moves to the end of the array)
    #define OGS_PRE(i)  (3u * (uint32_t)__popc(OGS_H(i)))
    #define OGS_BODY(i) ((ops[i].op != IR_NOP && (OGS_O(i) & (OGS_DEAD | OGS_DEF)) != OGS_DEAD) ? 1u : 0u)     // (a dead store with a slot to write becomes that)
    #define OGS_POST(i) ((OGS_O(i) & (OGS_DEAD | OGS_DEF)) == OGS_DEF ? 1u : 0u)
    for (uint32_t i = c_s; i < c_e; i++) rem += OGS_PRE(i) + OGS_BODY(i) + OGS_POST(i);
    if (sy.any(rem > c_e - c_s)) return false;
    uint32_t at0 = c_s;
    for (uint32_t i = c_s; i < c_e; i++) {
        const uint32_t pre = OGS_PRE(i), sz = pre + OGS_BODY(i) + OGS_POST(i);
        if (sz == 0u) { OGS_A(i) = at0; continue; }
        uint32_t at = (i + 1u > sz) ? (i + 1u - sz) : 0u;
        if (at < at0) at = at0;
        if (at > c_e - rem) at = c_e - rem;
        OGS_A(i) = at + pre; at0 = at + sz; rem -= sz;
    }
    for (uint32_t i = c_s; i < c_e; i++) OGS_R(i) = L[i];      // (registers that are free in front of a loop)
    sy.sync();
    for (uint32_t i = c_s; i < c_e; i++) {
        if ((ops[i].op == IR_JMP || ops[i].op == IR_JCC) && (uint32_t)ops[i].imm < n) {
            const uint32_t t = (uint32_t)ops[i].imm, nt = OGS_A(t);
            if (!(ops[i].op == IR_JCC && ops[i].r1 == IR_CC_JTAB) && ops[i].aux == (IR_COLD_MAGIC | t)) ops[i].aux = IR_COLD_MAGIC | nt;
            ops[i].imm = (uint64_t)nt;
        }
        ops[i].flags &= (uint8_t)~9u;
    }
    #define OGS_AT(k) ((uint64_t)-(int64_t)(frame + 8u * ((uint32_t)__popc(used & ((1u << (k)) - 1u)) + 1u)))
    // the accesses change where they stand; OGS_X: the op behind, packed: register | place << 8
    for (uint32_t i = c_s; i < c_e; i++) {
        const uint32_t q = OGS_O(i);
        uint32_t body = OGS_BODY(i), post = OGS_POST(i);
        if (q & 0xFFu) {
            const uint32_t k = (q & 0xFFu) - 1u;
            IrOp o = ops[i];
            if ((q & (OGS_LD | OGS_CST)) == (OGS_LD | OGS_CST)) {
                ops[i] = IrOp{IR_MOV_RI64, o.r1, 0, 0, 0u, ogs_loaded(o.op, C[k].c)}; F[i] &= IRF_PLACE_MASK;
            }
            else if (q & OGS_SLOT) { ops[i] = IrOp{o.op, o.r1, RBP, 0, 0u, OGS_AT(k)}; F[i] = (F[i] & IRF_PLACE_MASK) | (IRF_C_ANY << IRF_CLS_SHIFT); }
            else if ((q & (OGS_DEAD | OGS_DEF)) == (OGS_DEAD | OGS_DEF)) { ops[i] = IrOp{o.op, RBP, o.r2, 0, 0u, OGS_AT(k)}; F[i] = (F[i] & IRF_PLACE_MASK) | (IRF_C_ANY << IRF_CLS_SHIFT); body = 1u; }
            else if (q & OGS_DEAD) ops[i] = IrOp{IR_NOP, 0, 0, 0, 0u, 0ull};
            OGS_X(i) = post ? (((q & OGS_ST) ? o.r2 : o.r1) | (k << 8) | 0x10000u) : 0u;
        } else OGS_X(i) = 0u;
        OGS_J(i) = (ops[i].op != IR_NOP) ? 1u : 0u;
    }
    for (uint32_t i = c_e; i-- > c_s;) {
        const uint32_t t = OGS_A(i);
        if (OGS_J(i) && t > i) { ops[t] = ops[i]; F[t] = F[i]; ops[i] = IrOp{IR_NOP, 0, 0, 0, 0u, 0ull}; }
    }
    for (uint32_t i = c_s; i < c_e; i++) {
        const uint32_t t = OGS_A(i);
        if (OGS_J(i) && t < i) { ops[t] = ops[i]; F[t] = F[i]; ops[i] = IrOp{IR_NOP, 0, 0, 0, 0u, 0ull}; }
    }
    sy.sync();
    for (uint32_t i = c_s; i < c_e; i++) {
        const uint32_t t = OGS_A(i), place = OGS_J(i) ? F[t] & IRF_PLACE_MASK : 0u;
        if (OGS_X(i) & 0x10000u) {
            const uint32_t k = (OGS_X(i) >> 8) & 0xFFu;
            ops[t + 1u] = IrOp{(uint8_t)(C[k].w == 8u ? IR_MOV_MR64 : C[k].w == 4u ? IR_MOV_MR32 : C[k].w == 2u ? IR_MOV_MR16 : IR_MOV_MR8), RBP, (uint8_t)OGS_X(i), 0, 0u, OGS_AT(k)};
            F[t + 1u] = place | (IRF_C_ANY << IRF_CLS_SHIFT);
        }
        uint32_t w = t - OGS_PRE(i);
        for (uint32_t h = OGS_H(i); h != 0u; h &= h - 1u) {
            const uint32_t k = (uint32_t)__popc((h & (0u - h)) - 1u), m = O2_CALLER_SAVED & 0xFFFFu & ~O2_G(RSP) & ~OGS_R(i);
            const uint8_t r = (uint8_t)__popc((m & (0u - m)) - 1u);
            ops[w] = IrOp{(uint8_t)(C[k].got ? IR_MOV_RIP_GOT : IR_LEA_RIP_RELOC), r, (uint8_t)(C[k].got ? 0u : REL_SYM), 0, 0u, C[k].sym}; F[w] = place; w++;
            ops[w] = IrOp{(uint8_t)(C[k].w == 8u ? IR_MOV_RM64 : C[k].w == 4u ? IR_MOV_RM32 : C[k].w == 2u ? IR_MOVZX_RM16 : IR_MOVZX_RM8), r, r, IR_FL_PLAIN, 0u, (uint64_t)(int64_t)C[k].d}; F[w] = place | C[k].fact; w++;
            ops[w] = IrOp{(uint8_t)(C[k].w == 8u ? IR_MOV_MR64 : C[k].w == 4u ? IR_MOV_MR32 : C[k].w == 2u ? IR_MOV_MR16 : IR_MOV_MR8), RBP, r, 0, 0u, OGS_AT(k)}; F[w] = place | (IRF_C_ANY << IRF_CLS_SHIFT); w++;
        }
    }
    #undef OGS_PRE
    #undef OGS_BODY
    #undef OGS_POST
    #undef OGS_AT
    sy.sync();
    if (lane == 0u) {
        fm->frame0 = frame;
        for (uint32_t i = 2u; i < n && i < 64u; i++) if (ops[i].op == IR_PROLOGUE_SUB_RSP) { ops[i].imm = (uint64_t)frame + (uint64_t)((8u * (uint32_t)__popc(used) + 15u) & ~15u); break; }
    }
    o2l_marks(sy, ops, n, c_s, c_e);
    // what made the addresses goes away. Constants go into their readers first (only then: one more value pass rewrites copies in a way that hides sign extensions)
    bool lv = o2l_liveness(sy, ops, n, L, P, c_s, c_e);
    if (lv && consts) {
        o2_values_chunk(ops, L, n, c_s, c_e, passes);
        sy.sync();
        lv = o2l_liveness(sy, ops, n, L, P, c_s, c_e);
    }
    if (lv) { o2_dce_chunk(ops, L, n, c_s, c_e); sy.sync(); if ((passes & O2T_COAL) && consts) o2t_coalesce_chunk(ops, L, n, c_s, c_e); }
    sy.sync();
    o2l_liveness(sy, ops, n, L, P, c_s, c_e);
    sy.sync();
    return true;
}
