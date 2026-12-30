#pragma once
// ============================================================
// Kernel D2b: dataflow optimizer over the x86-level IR ("opt2")
//
// Runs after the pattern peepholes and callee-saved promotion of opt_regalloc_warp().
// All 32 lanes of a warp work on one function, each on its own contiguous chunk of ops:
//   1. global register liveness (chunk-parallel Jacobi iteration to a fixed point)
//   2. PUSH/POP pair -> register move (expression temporaries leave the stack)
//   3. block-local copy propagation
//   4. dead instruction elimination (needs fresh liveness)
//   5. jump-to-next removal
// Every transformation only rewrites ops in place or turns them into IR_NOP, so IR
// indices (branch targets) stay valid.
//
// Register set bits: 0..15 = GPRs, 16 = EFLAGS, 17..31 = XMM0..XMM14 (XMM15 shares bit 31).
// ============================================================

#define O2_G(r)      (1u << ((r) & 15u))
#define O2_FLAGS     (1u << 16)
#define O2_ALL       0xFFFFFFFFu
#define O2_XMM_ALL   0xFFFE0000u
#define O2_CALLER_SAVED (O2_G(RAX) | O2_G(RCX) | O2_G(RDX) | O2_G(RSI) | O2_G(RDI) | \
                         O2_G(R8) | O2_G(R9) | O2_G(R10) | O2_G(R11))
#define O2_CALLEE_SAVED (O2_G(RBX) | O2_G(R12) | O2_G(R13) | O2_G(R14) | O2_G(R15))
#define O2_ARG_REGS  (O2_G(RDI) | O2_G(RSI) | O2_G(RDX) | O2_G(RCX) | O2_G(R8) | O2_G(R9))

// op properties
#define O2P_PURE   1u   // no effect besides its register defs: removable when all defs are dead
#define O2P_BAIL   2u   // unknown / opaque op: do not optimize this function
#define O2P_STOP   4u   // control leaves here unconditionally (JMP / RET / UD2)
#define O2P_BRANCH 8u   // has a branch target in imm (JMP / JCC)
#define O2P_CALL   16u
#define O2P_STACK  32u  // touches RSP or control flow: a PUSH..POP region containing it is not convertible

__host__ __device__ __forceinline__ uint32_t o2_x(uint8_t x) {
    uint32_t b = 17u + (uint32_t)(x & 15u);
    return 1u << (b > 31u ? 31u : b);
}

struct O2Du { uint32_t def, use, prop; };

__host__ __device__ inline O2Du o2_du(const IrOp& o) {
    O2Du d{0u, 0u, 0u};
    const uint32_t g1 = O2_G(o.r1), g2 = O2_G(o.r2);
    switch (o.op) {
        case IR_NOP: d.prop = O2P_PURE; break;
        case IR_UD2: d.prop = O2P_STOP | O2P_STACK; break;
        case IR_RET:
            d.use = O2_G(RAX) | O2_G(RDX) | O2_G(RSP) | O2_G(RBP) | O2_CALLEE_SAVED | o2_x(XMM0) | o2_x(XMM1);
            d.prop = O2P_STOP | O2P_STACK; break;
        case IR_LEAVE:
            d.use = O2_G(RBP); d.def = O2_G(RSP) | O2_G(RBP) | O2_CALLEE_SAVED; d.prop = O2P_STACK; break;
        case IR_PROLOGUE_SUB_RSP:
            d.use = O2_G(RSP) | O2_G(RBP) | O2_CALLEE_SAVED; d.def = O2_G(RSP) | O2_FLAGS; d.prop = O2P_STACK; break;
        case IR_PUSH: d.use = g1 | O2_G(RSP); d.def = O2_G(RSP); break;
        case IR_POP:  d.use = O2_G(RSP); d.def = g1 | O2_G(RSP); break;

        case IR_MOV_RR64: case IR_MOV_RR32:
        case IR_MOVSX_RR8: case IR_MOVZX_RR8: case IR_MOVSX_RR16: case IR_MOVZX_RR16: case IR_MOVSXD_RR:
            d.def = g1; d.use = g2; d.prop = O2P_PURE; break;
        case IR_MOV_RI64: case IR_MOV_RI32:
            // The encoder emits `xor r32, r32` for a zero immediate, which overwrites EFLAGS.
            d.def = g1; d.prop = O2P_PURE;
            if ((o.op == IR_MOV_RI64) ? (o.imm == 0) : ((uint32_t)o.imm == 0)) d.def |= O2_FLAGS;
            break;
        case IR_LEA_RIP_RELOC: case IR_MOV_RIP_GOT: case IR_MOV_SYM_32S:
            d.def = g1; d.prop = O2P_PURE; break;
        case IR_MOV_RM64: case IR_MOV_RM32: case IR_MOVSXD_RM:
        case IR_MOVSX_RM8: case IR_MOVZX_RM8: case IR_MOVSX_RM16: case IR_MOVZX_RM16:
            // Only frame loads are removable: a load through a pointer may be a volatile / MMIO read.
            d.def = g1; d.use = g2;
            d.prop = (o.r2 == RBP && (o.flags & 0x30u) == 0) ? O2P_PURE : 0u; break;
        case IR_MOV_MR64: case IR_MOV_MR32: case IR_MOV_MR16: case IR_MOV_MR8:
            d.use = g1 | g2; break;
        case IR_LEA: d.def = g1; d.use = g2; d.prop = O2P_PURE; break;
        case IR_LEA_IDX: d.def = g1; d.use = g2; d.prop = O2P_PURE; break;   // + index, added below

        case IR_ADD_RR64: case IR_AND_RR64: case IR_OR_RR64:
        case IR_ADD_RR32: case IR_AND_RR32: case IR_OR_RR32:
        case IR_IMUL_RR64: case IR_IMUL_RR32:
            d.def = g1 | O2_FLAGS; d.use = g1 | g2; d.prop = O2P_PURE; break;
        case IR_SUB_RR64: case IR_XOR_RR64: case IR_SUB_RR32: case IR_XOR_RR32:
            d.def = g1 | O2_FLAGS; d.use = (o.r1 == o.r2) ? 0u : (g1 | g2); d.prop = O2P_PURE; break;
        case IR_CMP_RR64: case IR_TEST_RR64: case IR_CMP_RR32: case IR_TEST_RR32:
            d.def = O2_FLAGS; d.use = g1 | g2; d.prop = O2P_PURE; break;
        case IR_ADD_RI64: case IR_OR_RI64: case IR_AND_RI64: case IR_SUB_RI64: case IR_XOR_RI64:
        case IR_ADD_RI32: case IR_OR_RI32: case IR_AND_RI32: case IR_SUB_RI32: case IR_XOR_RI32:
            d.def = g1 | O2_FLAGS; d.use = g1; d.prop = O2P_PURE; break;
        case IR_CMP_RI64: case IR_CMP_RI32:
            d.def = O2_FLAGS; d.use = g1; d.prop = O2P_PURE; break;
        case IR_IMUL_RRI64: d.def = g1 | O2_FLAGS; d.use = g2; d.prop = O2P_PURE; break;
        case IR_CQO: case IR_CDQ: d.def = O2_G(RDX); d.use = O2_G(RAX); d.prop = O2P_PURE; break;
        case IR_IDIV64: case IR_DIV64: case IR_IDIV32: case IR_DIV32:
            d.def = O2_G(RAX) | O2_G(RDX) | O2_FLAGS; d.use = O2_G(RAX) | O2_G(RDX) | g1; break;
        case IR_MUL64:
            d.def = O2_G(RAX) | O2_G(RDX) | O2_FLAGS; d.use = O2_G(RAX) | g1; d.prop = O2P_PURE; break;
        case IR_NEG64: case IR_NEG32: d.def = g1 | O2_FLAGS; d.use = g1; d.prop = O2P_PURE; break;
        case IR_NOT64: case IR_NOT32: d.def = g1; d.use = g1; d.prop = O2P_PURE; break;
        case IR_SHL_CL64: case IR_SHR_CL64: case IR_SAR_CL64:
        case IR_SHL_CL32: case IR_SHR_CL32: case IR_SAR_CL32:
            // A zero count leaves EFLAGS untouched, so the old flags stay (conservatively) in use.
            d.def = g1 | O2_FLAGS; d.use = g1 | O2_G(RCX) | O2_FLAGS; d.prop = O2P_PURE; break;
        case IR_SHL_I64: case IR_SHR_I64: case IR_SAR_I64:
            // r2 is the constant count: a non-zero count always rewrites EFLAGS, a zero count never does.
            d.def = g1 | ((o.r2 & 63u) ? O2_FLAGS : 0u); d.use = g1; d.prop = O2P_PURE; break;
        case IR_SETCC: d.def = g2; d.use = O2_FLAGS; d.prop = O2P_PURE; break;
        case IR_JMP: d.prop = O2P_STOP | O2P_BRANCH | O2P_STACK; break;
        case IR_JCC: d.use = O2_FLAGS; d.prop = O2P_BRANCH | O2P_STACK; break;
        case IR_CALL_SYM: case IR_CALL_R64:
            // opt2 records the registers a call reads in `aux` (bit 16 = recorded) before rewriting anything.
            if (o.aux & O2_FLAGS) d.use = (o.aux & ~O2_FLAGS) | O2_G(RSP) | O2_G(RBP);
            else d.use = O2_ARG_REGS | O2_G(RAX) | O2_G(RSP) | O2_G(RBP) | (0xFFu << 17);
            if (o.op == IR_CALL_R64) d.use |= g1;
            d.def = O2_CALLER_SAVED | O2_FLAGS | O2_XMM_ALL;
            d.prop = O2P_CALL | O2P_STACK; break;
        case IR_REP_MOVSB:
            d.use = O2_G(RDI) | O2_G(RSI) | O2_G(RCX); d.def = O2_G(RDI) | O2_G(RSI) | O2_G(RCX); break;
        case IR_REP_STOSB:
            d.use = O2_G(RDI) | O2_G(RCX) | O2_G(RAX); d.def = O2_G(RDI) | O2_G(RCX); break;
        case IR_BSWAP32: case IR_BSWAP64: d.def = g1; d.use = g1; d.prop = O2P_PURE; break;
        case IR_BSR32: case IR_BSR64: case IR_BSF32: case IR_BSF64:
            d.def = g1 | O2_FLAGS; d.use = g1 | g2; d.prop = O2P_PURE; break; // dst unchanged when src == 0
        case IR_POPCNT32: case IR_POPCNT64: d.def = g1 | O2_FLAGS; d.use = g2; d.prop = O2P_PURE; break;

        case IR_MOVSD_RR: case IR_MOVSS_RR:   // merges into the upper bits of dst
        case IR_ADDSD: case IR_SUBSD: case IR_MULSD: case IR_DIVSD:
        case IR_ADDSS: case IR_SUBSS: case IR_MULSS: case IR_DIVSS:
        case IR_CVTSS2SD: case IR_CVTSD2SS:
            d.def = o2_x(o.r1); d.use = o2_x(o.r1) | o2_x(o.r2); d.prop = O2P_PURE; break;
        case IR_MOVAPS_XX: d.def = o2_x(o.r1); d.use = o2_x(o.r2); d.prop = O2P_PURE; break;
        case IR_PXOR_XX:
            d.def = o2_x(o.r1); d.use = (o.r1 == o.r2) ? 0u : (o2_x(o.r1) | o2_x(o.r2)); d.prop = O2P_PURE; break;
        case IR_UCOMISD: case IR_UCOMISS:
            d.def = O2_FLAGS; d.use = o2_x(o.r1) | o2_x(o.r2); d.prop = O2P_PURE; break;
        case IR_MOVSD_XM: case IR_MOVSS_XM:
            d.def = o2_x(o.r1); d.use = g2;
            d.prop = (o.r2 == RBP && (o.flags & 0x30u) == 0) ? O2P_PURE : 0u; break;
        case IR_MOVSD_MX: case IR_MOVSS_MX: d.use = g1 | o2_x(o.r2); break;
        case IR_MOVQ_XR: case IR_MOVD_XR: d.def = o2_x(o.r1); d.use = g2; d.prop = O2P_PURE; break;
        case IR_MOVQ_RX: case IR_MOVD_RX: d.def = g1; d.use = o2_x(o.r2); d.prop = O2P_PURE; break;
        case IR_CVTSI2SD64: case IR_CVTSI2SS64:
            d.def = o2_x(o.r1); d.use = o2_x(o.r1) | g2; d.prop = O2P_PURE; break;
        case IR_CVTTSD2SI64: case IR_CVTTSS2SI64:
            d.def = g1; d.use = o2_x(o.r2); d.prop = O2P_PURE; break;

        case IR_CLABEL:   // a C label marker: no code. gpucc has no indirect jump, so plain gotos are IR_JMPs.
            break;
        default: // IR_ASM_BARRIER, IR_INLINE_ASM, IR_RAW_BYTES, anything new
            d.prop = O2P_BAIL; break;
    }
    if (ir_has_idx(o)) d.use |= O2_G(ir_idx_reg(o));
    if ((d.use | d.def) & O2_G(RSP)) d.prop |= O2P_STACK;
    return d;
}

// The registers a call reads, found from the untouched generator output.
// Every call emitter in gpucc loads the argument registers (plus AL for variadic callees and the
// function-pointer register) from temporaries in one straight run directly before the CALL, after
// the stack-alignment store. So the registers a call really reads are the ones defined in that run;
// treating all six argument registers as read would keep unrelated registers alive across the
// whole function.
// Must run before any pass rewrites the function: later passes may delete or change those loads.
__host__ __device__ inline uint32_t o2_call_arg_regs(const IrOp* ops, uint32_t i) {
    const uint32_t ARGSET = O2_ARG_REGS | O2_G(RAX) | O2_G(R10) | O2_G(R11) | (0xFFu << 17);
    uint32_t use = 0u;
    uint32_t seen = 0u;
    for (uint32_t j = i; j-- > 0u && seen < 48u;) {
        if (ops[j].op == IR_NOP) continue;
        const O2Du p = o2_du(ops[j]);
        const uint32_t pd = p.def & ~O2_FLAGS;
        if (!(p.prop & O2P_PURE) || pd == 0u || (pd & ~ARGSET) != 0u) break;
        use |= pd;
        seen++;
    }
    return use;
}

// live-out of op i given the converged/in-progress live-in array L
__host__ __device__ __forceinline__ uint32_t o2_live_out(const IrOp* ops, const uint32_t* L, uint32_t n,
                                                         uint32_t i, uint32_t prop) {
    uint32_t out = 0u;
    if (!(prop & O2P_STOP)) out |= (i + 1u < n) ? L[i + 1u] : O2_ALL;
    if (prop & O2P_BRANCH) {
        uint32_t t = (uint32_t)ops[i].imm;
        out |= (t < n) ? L[t] : O2_ALL;
    }
    return out;
}

// ---- pass 2: PUSH/POP pair -> register move (one chunk) ----
__host__ __device__ inline void o2_pushpop_chunk(IrOp* ops, const uint32_t* L, uint32_t n,
                                                 uint32_t c_s, uint32_t c_e) {
    const uint32_t MAXD = 8u;
    uint32_t st_idx[MAXD];
    uint32_t st_mask[MAXD];
    uint32_t dirty = 0u;   // bit d: open region d is not convertible
    uint32_t depth = 0u, lost = 0u;
    for (uint32_t i = c_s; i < c_e; i++) {
        const IrOp o = ops[i];
        // A deleted op keeps its branch-target mark, so test the mark before skipping NOPs.
        if ((o.flags & 1u) || o.op == IR_CLABEL) dirty = 0xFFu;   // a label inside every open region
        if (o.op == IR_NOP || o.op == IR_CLABEL) continue;
        if ((o.flags & 0x30u) != 0u) dirty = 0xFFu;
        if (o.op == IR_PUSH) {
            if (depth < MAXD) {
                st_idx[depth] = i; st_mask[depth] = 0u;
                dirty &= ~(1u << depth);
                depth++;
            } else { lost++; dirty = 0xFFu; }
            continue;
        }
        if (o.op == IR_POP) {
            if (lost > 0u) { lost--; dirty = 0xFFu; continue; }
            if (depth == 0u) continue;   // matches a PUSH from before this chunk
            depth--;
            const uint32_t pi = st_idx[depth];
            const uint8_t A = ops[pi].r1, B = o.r1;
            uint32_t m = st_mask[depth];
            uint8_t T = 0xFFu;
            if (!(dirty & (1u << depth)) && A != RSP && B != RSP) {
                if (!(m & O2_G(B))) {
                    T = B;
                } else {
                    const uint32_t after = (i + 1u < n) ? L[i + 1u] : O2_ALL;
                    const uint8_t cand[7] = {R11, R10, R9, R8, RSI, RDI, RDX};
                    for (int c = 0; c < 7; c++) {
                        uint8_t r = cand[c];
                        if (!(m & O2_G(r)) && !(after & O2_G(r)) && r != A) { T = r; break; }
                    }
                }
            }
            if (T != 0xFFu) {
                ops[pi] = {IR_MOV_RR64, T, A, ops[pi].flags, 0u, 0ull};
                if (T == B) ops[i].op = IR_NOP;
                else ops[i] = {IR_MOV_RR64, B, T, o.flags, 0u, 0ull};
                m |= O2_G(T);
            }
            m |= O2_G(A) | O2_G(B);
            if (depth > 0u) st_mask[depth - 1u] |= m;
            continue;
        }
        const O2Du du = o2_du(o);
        if (du.prop & (O2P_STACK | O2P_BAIL)) dirty = 0xFFu;
        const uint32_t touched = du.def | du.use;
        for (uint32_t d = 0; d < depth; d++) st_mask[d] |= touched;
    }
}

// ---- pass 3: block-local value tracking (one chunk) ----
// Per register it knows one of:
//   constant c
//   root + off, exact in 64 bits   (a copy when off == 0; root == RBP gives frame addresses)
//   low 32 bits equal to root's    (after a 32-bit move or sign extension)
// and uses that to: read the original register instead of a copy, fold address arithmetic into
// [root + disp] operands and LEAs, fold constant arithmetic, turn reg-reg ALU ops with a constant
// source into immediates, and resolve branches whose flags come from constants.
struct O2Vals {
    uint8_t  root[16];
    int32_t  off[16];
    uint64_t cval[16];
    uint16_t full;       // bit r: relation to root[r] is exact in 64 bits (else: low 32 bits, off == 0)
    uint16_t cst;        // bit r: register holds the constant cval[r]
    uint16_t deps[16];   // deps[s]: registers whose root is s
    uint8_t  fl_known;   // EFLAGS known: bit0 ZF, bit1 SF, bit2 CF, bit3 OF, bit7 = valid
    uint16_t zx;         // bit r: the upper 32 bits of r are zero
    // frame slots whose current content is also in a register: low mbytes[k] bytes of mreg[k] == [rbp + mdisp[k]]
    int32_t  mdisp[12];
    uint8_t  mbytes[12]; // 0 = free
    uint8_t  mreg[12];
    uint8_t  mnext;

    __host__ __device__ __forceinline__ void mem_clear() { for (int k = 0; k < 12; k++) mbytes[k] = 0; }
    __host__ __device__ __forceinline__ void mem_kill_range(int32_t d, int32_t bytes) {
        for (int k = 0; k < 12; k++)
            if (mbytes[k] && d < mdisp[k] + (int32_t)mbytes[k] && mdisp[k] < d + bytes) mbytes[k] = 0;
    }
    __host__ __device__ __forceinline__ void mem_add(int32_t d, uint8_t bytes, uint8_t reg) {
        if (reg >= 16 || reg == RSP) return;
        int slot = -1;
        for (int k = 0; k < 12; k++) if (!mbytes[k]) { slot = k; break; }
        if (slot < 0) { slot = mnext; mnext = (uint8_t)((mnext + 1u) % 12u); }
        mdisp[slot] = d; mbytes[slot] = bytes; mreg[slot] = reg;
    }
    __host__ __device__ __forceinline__ int mem_find(int32_t d, uint8_t bytes) const {
        for (int k = 0; k < 12; k++) if (mbytes[k] >= bytes && mdisp[k] == d) return k;
        return -1;
    }
    __host__ __device__ __forceinline__ void reset() {
        for (int r = 0; r < 16; r++) { root[r] = (uint8_t)r; off[r] = 0; deps[r] = 0; }
        full = 0; cst = 0; fl_known = 0; zx = 0; mnext = 0;
        mem_clear();
    }
    __host__ __device__ __forceinline__ bool is_const(uint8_t r) const { return r < 16 && ((cst >> r) & 1u); }
    __host__ __device__ __forceinline__ bool has_full(uint8_t r) const {
        return r < 16 && root[r] != r && ((full >> r) & 1u);
    }
    __host__ __device__ __forceinline__ void unlink(uint8_t x) {
        if (root[x] != x) deps[root[x]] &= (uint16_t)~(1u << x);
        root[x] = x; off[x] = 0; full &= (uint16_t)~(1u << x);
    }
    __host__ __device__ __forceinline__ void link(uint8_t d, uint8_t s, int32_t o, bool is_full) {
        if (d == s || d >= 16 || s >= 16) return;
        root[d] = s; off[d] = o; deps[s] |= (uint16_t)(1u << d);
        if (is_full) full |= (uint16_t)(1u << d); else full &= (uint16_t)~(1u << d);
    }
    // r is about to be redefined
    __host__ __device__ inline void kill(uint8_t r) {
        uint16_t dm = deps[r];
        const uint8_t q = root[r];
        const bool rq = (q != r), rq_full = rq && ((full >> r) & 1u);
        const int32_t oq = off[r];
        deps[r] = 0;
        while (dm) {
            int x = 0; while (!((dm >> x) & 1u)) x++;
            dm &= (uint16_t)~(1u << x);
            const bool xf = ((full >> x) & 1u) != 0;
            const int32_t ox = off[x];
            root[x] = (uint8_t)x; off[x] = 0; full &= (uint16_t)~(1u << x);
            if (!rq || q == (uint8_t)x) continue;
            if (xf && rq_full) {
                const int64_t so = (int64_t)ox + (int64_t)oq;
                if (so >= -2147483647LL && so <= 2147483647LL) link((uint8_t)x, q, (int32_t)so, true);
            } else if (ox == 0 && oq == 0) {
                link((uint8_t)x, q, 0, false);   // at least the low 32 bits still agree
            }
        }
        unlink(r);
        cst &= (uint16_t)~(1u << r);
        zx  &= (uint16_t)~(1u << r);
        for (int k = 0; k < 12; k++) if (mbytes[k] && mreg[k] == r) mbytes[k] = 0;
    }
    __host__ __device__ __forceinline__ bool is_zx(uint8_t r) const {
        return r < 16 && (((zx >> r) & 1u) || (((cst >> r) & 1u) && cval[r] <= 0xFFFFFFFFull));
    }
    __host__ __device__ __forceinline__ uint8_t r64(uint8_t r) const {
        return (has_full(r) && off[r] == 0) ? root[r] : r;
    }
    __host__ __device__ __forceinline__ uint8_t r32(uint8_t r) const {
        return (r < 16 && root[r] != r && off[r] == 0) ? root[r] : r;
    }
};

__host__ __device__ __forceinline__ bool o2_fits32(int64_t v) { return v >= -2147483648LL && v <= 2147483647LL; }

__host__ __device__ __forceinline__ uint8_t o2_flags_sub(uint64_t a, uint64_t b, bool w64) {
    uint8_t f = 0x80u;
    if (w64) {
        const uint64_t r = a - b;
        if (r == 0) f |= 1u;
        if (r >> 63) f |= 2u;
        if (a < b) f |= 4u;
        if (((a ^ b) & (a ^ r)) >> 63) f |= 8u;
    } else {
        const uint32_t x = (uint32_t)a, y = (uint32_t)b, r = x - y;
        if (r == 0) f |= 1u;
        if (r >> 31) f |= 2u;
        if (x < y) f |= 4u;
        if (((x ^ y) & (x ^ r)) >> 31) f |= 8u;
    }
    return f;
}
__host__ __device__ __forceinline__ uint8_t o2_flags_and(uint64_t a, uint64_t b, bool w64) {
    uint8_t f = 0x80u;
    const uint64_t r = w64 ? (a & b) : (uint64_t)(uint32_t)(a & b);
    if (r == 0) f |= 1u;
    if (w64 ? (r >> 63) : (r >> 31)) f |= 2u;
    return f;
}
// 1 = condition true, 0 = false, -1 = cannot tell
__host__ __device__ __forceinline__ int o2_eval_cc(uint8_t f, uint8_t cc) {
    if (!(f & 0x80u)) return -1;
    const bool zf = f & 1u, sf = (f & 2u) != 0, cf = (f & 4u) != 0, of = (f & 8u) != 0;
    bool v;
    switch (cc & 0xEu) {
        case 0x0: v = of; break;
        case 0x2: v = cf; break;
        case 0x4: v = zf; break;
        case 0x6: v = cf || zf; break;
        case 0x8: v = sf; break;
        case 0xC: v = (sf != of); break;
        case 0xE: v = zf || (sf != of); break;
        default: return -1;   // parity
    }
    return ((cc & 1u) ? !v : v) ? 1 : 0;
}

__host__ __device__ __forceinline__ IrOp o2_mk_movi(uint8_t d, uint64_t c, uint8_t fl) {
    if (c <= 0xFFFFFFFFull) return IrOp{IR_MOV_RI32, d, 0, fl, 0u, c};
    return IrOp{IR_MOV_RI64, d, 0, fl, 0u, c};
}

__host__ __device__ inline void o2_values_chunk(IrOp* ops, const uint32_t* L, uint32_t n,
                                                uint32_t c_s, uint32_t c_e) {
    O2Vals V; V.reset();
    for (uint32_t i = c_s; i < c_e; i++) {
        IrOp o = ops[i];
        if ((o.flags & 1u) || o.op == IR_CLABEL) V.reset();   // branch target (the mark survives on deleted ops)
        if (o.op == IR_NOP || o.op == IR_CLABEL) continue;
        if ((o.flags & 0x30u) != 0u) {   // segment-prefixed op: leave it alone, just apply its defs
            const O2Du du0 = o2_du(o);
            uint32_t dm0 = du0.def & 0xFFFFu;
            while (dm0) { int r = 0; while (!((dm0 >> r) & 1u)) r++; dm0 &= ~(1u << r); V.kill((uint8_t)r); }
            if (du0.def & O2_FLAGS) V.fl_known = 0;
            continue;
        }
        if (ir_has_idx(o)) {   // indexed operand (made by the narrowing pass): only apply its effects
            const O2Du du0 = o2_du(o);
            uint32_t dm0 = du0.def & 0xFFFFu;
            while (dm0) { int r = 0; while (!((dm0 >> r) & 1u)) r++; dm0 &= ~(1u << r); V.kill((uint8_t)r); }
            if (du0.def == 0u) V.mem_clear();   // a store through a computed address
            continue;
        }
        const uint8_t fl = o.flags;
        const bool flags_dead = !(((i + 1u < n) ? L[i + 1u] : O2_ALL) & O2_FLAGS);
        bool changed = false;

        // result of this op for its destination register
        int      res = 0;          // 0 unknown, 1 constant, 2 relation
        uint64_t res_c = 0;
        uint8_t  res_root = 0; int32_t res_off = 0; bool res_full = false;
        uint8_t  new_fl = 0xFFu;   // 0xFF: derive from du (unknown if flags are written)
        int32_t  rec_disp = 0; uint8_t rec_bytes = 0, rec_reg = 0xFFu;   // frame slot <-> register equality to record
        bool     res_zx = false;

        for (int redo = 0; redo < 4; redo++) {
            bool again = false;
            switch (o.op) {
            // ---- memory operands: fold a known base ----
            case IR_MOV_RM64: case IR_MOV_RM32: case IR_MOVSXD_RM:
            case IR_MOVSX_RM8: case IR_MOVZX_RM8: case IR_MOVSX_RM16: case IR_MOVZX_RM16:
            case IR_MOVSD_XM: case IR_MOVSS_XM: case IR_LEA: {
                if (V.has_full(o.r2)) {
                    const int64_t nd = (int64_t)(int32_t)(int64_t)o.imm + (int64_t)V.off[o.r2];
                    if (o2_fits32(nd)) { o.r2 = V.root[o.r2]; o.imm = (uint64_t)nd; changed = true; }
                }
                if (o.op != IR_LEA && o.op != IR_MOVSD_XM && o.op != IR_MOVSS_XM && o.r2 == RBP) {
                    const int32_t d = (int32_t)(int64_t)o.imm;
                    const uint8_t w = (o.op == IR_MOV_RM64) ? 8 : (o.op == IR_MOV_RM32 || o.op == IR_MOVSXD_RM) ? 4 :
                                      (o.op == IR_MOVSX_RM16 || o.op == IR_MOVZX_RM16) ? 2 : 1;
                    const int k = V.mem_find(d, w);
                    if (k >= 0) {
                        // the slot's value is already in a register: turn the load into a register op
                        const uint8_t rop = (o.op == IR_MOV_RM64) ? IR_MOV_RR64 : (o.op == IR_MOV_RM32) ? IR_MOV_RR32 :
                                            (o.op == IR_MOVSXD_RM) ? IR_MOVSXD_RR : (o.op == IR_MOVSX_RM16) ? IR_MOVSX_RR16 :
                                            (o.op == IR_MOVZX_RM16) ? IR_MOVZX_RR16 : (o.op == IR_MOVSX_RM8) ? IR_MOVSX_RR8 :
                                            IR_MOVZX_RR8;
                        o = IrOp{rop, o.r1, V.mreg[k], fl, 0u, 0ull}; changed = true; again = true;
                        break;
                    }
                    rec_disp = d; rec_bytes = w; rec_reg = o.r1;
                }
                if (o.op == IR_MOV_RM32 || o.op == IR_MOVZX_RM8 || o.op == IR_MOVZX_RM16) res_zx = true;
                if (o.op == IR_LEA) {
                    const int64_t disp = (int64_t)(int32_t)(int64_t)o.imm;
                    if (V.is_const(o.r2)) {
                        res = 1; res_c = V.cval[o.r2] + (uint64_t)disp;
                        if (res_c != 0 || flags_dead) { o = o2_mk_movi(o.r1, res_c, fl); changed = true; }
                    } else if (o.r2 != RSP && o.r2 != o.r1) {
                        res = 2; res_root = o.r2; res_off = (int32_t)disp; res_full = true;
                        if (o.aux) { o.aux = 0; changed = true; }
                    }
                }
                break;
            }
            case IR_MOV_MR64: case IR_MOV_MR32: case IR_MOV_MR16: case IR_MOV_MR8:
            case IR_MOVSD_MX: case IR_MOVSS_MX: {
                if (V.has_full(o.r1)) {
                    const int64_t nd = (int64_t)(int32_t)(int64_t)o.imm + (int64_t)V.off[o.r1];
                    if (o2_fits32(nd)) { o.r1 = V.root[o.r1]; o.imm = (uint64_t)nd; changed = true; }
                }
                if (o.op == IR_MOV_MR64) { uint8_t s = V.r64(o.r2); if (s != o.r2) { o.r2 = s; changed = true; } }
                else if (o.op == IR_MOV_MR32 || o.op == IR_MOV_MR16 || o.op == IR_MOV_MR8) {
                    uint8_t s = V.r32(o.r2); if (s != o.r2) { o.r2 = s; changed = true; }
                }
                {
                    const bool is_x = (o.op == IR_MOVSD_MX || o.op == IR_MOVSS_MX);
                    const uint8_t w = (o.op == IR_MOV_MR64 || o.op == IR_MOVSD_MX) ? 8 :
                                      (o.op == IR_MOV_MR32 || o.op == IR_MOVSS_MX) ? 4 : (o.op == IR_MOV_MR16) ? 2 : 1;
                    if (o.r1 == RBP) {
                        V.mem_kill_range((int32_t)(int64_t)o.imm, w);
                        if (!is_x) { rec_disp = (int32_t)(int64_t)o.imm; rec_bytes = w; rec_reg = o.r2; }
                    } else if (o.r1 != RSP) {
                        V.mem_clear();   // a store through a pointer may hit any address-taken local
                    }
                }
                break;
            }
            // ---- moves ----
            case IR_MOV_RI64: res = 1; res_c = o.imm; break;
            case IR_MOV_RI32: res = 1; res_c = (uint64_t)(uint32_t)o.imm; break;
            case IR_MOV_RR64: {
                if (V.is_const(o.r2)) { res = 1; res_c = V.cval[o.r2]; if (res_c != 0 || flags_dead) { o = o2_mk_movi(o.r1, res_c, fl); changed = true; } break; }
                if (V.has_full(o.r2) && V.root[o.r2] != RSP) {
                    res = 2; res_root = V.root[o.r2]; res_off = V.off[o.r2]; res_full = true;
                    if (res_off == 0) { o.r2 = res_root; changed = true; }
                    else if (res_root != o.r1 && res_root != RSP) {
                        o = IrOp{IR_LEA, o.r1, res_root, fl, 0u, (uint64_t)(int64_t)res_off}; changed = true;
                    }
                } else if (o.r2 != RSP) { res = 2; res_root = o.r2; res_off = 0; res_full = true; }
                if (res == 2 && res_off == 0 && V.is_zx(res_root)) res_zx = true;
                break;
            }
            case IR_MOV_RR32: {
                if (V.is_const(o.r2)) { res = 1; res_c = (uint64_t)(uint32_t)V.cval[o.r2]; if (res_c != 0 || flags_dead) { o = o2_mk_movi(o.r1, res_c, fl); changed = true; } break; }
                if (V.is_zx(o.r2)) {
                    // source already zero-extended: a 32-bit move is an exact 64-bit copy
                    if (o.r1 == o.r2) { o.op = IR_NOP; changed = true; break; }
                    o.op = IR_MOV_RR64; changed = true; again = true; break;
                }
                uint8_t s = V.r32(o.r2); if (s != o.r2) { o.r2 = s; changed = true; }
                if (o.r2 != RSP) { res = 2; res_root = o.r2; res_off = 0; res_full = false; }
                res_zx = true;
                break;
            }
            case IR_MOVSXD_RR: {
                if (V.is_const(o.r2)) {
                    res = 1; res_c = (uint64_t)(int64_t)(int32_t)V.cval[o.r2];
                    if (res_c != 0 || flags_dead) { o = o2_mk_movi(o.r1, res_c, fl); changed = true; } break;
                }
                uint8_t s = V.r32(o.r2); if (s != o.r2) { o.r2 = s; changed = true; }
                if (o.r2 != RSP) { res = 2; res_root = o.r2; res_off = 0; res_full = false; }
                break;
            }
            case IR_MOVZX_RR8: case IR_MOVZX_RR16: case IR_MOVSX_RR8: case IR_MOVSX_RR16: {
                if (V.is_const(o.r2)) {
                    const uint64_t c = V.cval[o.r2];
                    res = 1;
                    res_c = (o.op == IR_MOVZX_RR8) ? (c & 0xFFull) : (o.op == IR_MOVZX_RR16) ? (c & 0xFFFFull) :
                            (o.op == IR_MOVSX_RR8) ? (uint64_t)(int64_t)(int8_t)c : (uint64_t)(int64_t)(int16_t)c;
                    if (res_c != 0 || flags_dead) { o = o2_mk_movi(o.r1, res_c, fl); changed = true; } break;
                }
                uint8_t s = V.r32(o.r2); if (s != o.r2) { o.r2 = s; changed = true; }
                if (o.op == IR_MOVZX_RR8 || o.op == IR_MOVZX_RR16) res_zx = true;
                break;
            }
            // ---- 64-bit ALU with immediate ----
            case IR_ADD_RI64: case IR_SUB_RI64: {
                const int64_t c = (o.op == IR_ADD_RI64) ? (int64_t)o.imm : -(int64_t)o.imm;
                if (V.is_const(o.r1)) {
                    res = 1; res_c = V.cval[o.r1] + (uint64_t)c;
                    if (flags_dead) { if (res_c != 0 || flags_dead) { o = o2_mk_movi(o.r1, res_c, fl); changed = true; } }
                } else if (V.has_full(o.r1)) {
                    const int64_t so = (int64_t)V.off[o.r1] + c;
                    if (o2_fits32(so) && so != -2147483648LL) {
                        res = 2; res_root = V.root[o.r1]; res_off = (int32_t)so; res_full = true;
                        if (flags_dead && res_root != RSP) {
                            o = IrOp{IR_LEA, o.r1, res_root, fl, 0u, (uint64_t)so}; changed = true;
                        }
                    }
                }
                break;
            }
            case IR_AND_RI64: case IR_OR_RI64: case IR_XOR_RI64: {
                if (V.is_const(o.r1)) {
                    const uint64_t a = V.cval[o.r1], b = o.imm;
                    res = 1; res_c = (o.op == IR_AND_RI64) ? (a & b) : (o.op == IR_OR_RI64) ? (a | b) : (a ^ b);
                    if (flags_dead) { if (res_c != 0 || flags_dead) { o = o2_mk_movi(o.r1, res_c, fl); changed = true; } }
                }
                break;
            }
            case IR_ADD_RI32: case IR_SUB_RI32: case IR_AND_RI32: case IR_OR_RI32: case IR_XOR_RI32: {
                res_zx = true;
                if (flags_dead && V.is_zx(o.r1) && !V.is_const(o.r1) &&
                    ((o.op == IR_AND_RI32) ? ((uint32_t)o.imm == 0xFFFFFFFFu) : ((uint32_t)o.imm == 0u))) {
                    o.op = IR_NOP; changed = true; break;   // identity on an already zero-extended value
                }
                if (V.is_const(o.r1)) {
                    const uint32_t a = (uint32_t)V.cval[o.r1], b = (uint32_t)o.imm;
                    const uint32_t r = (o.op == IR_ADD_RI32) ? (a + b) : (o.op == IR_SUB_RI32) ? (a - b) :
                                       (o.op == IR_AND_RI32) ? (a & b) : (o.op == IR_OR_RI32) ? (a | b) : (a ^ b);
                    res = 1; res_c = (uint64_t)r;
                    if (flags_dead) { if (res_c != 0 || flags_dead) { o = o2_mk_movi(o.r1, res_c, fl); changed = true; } }
                }
                break;
            }
            case IR_IMUL_RRI64: {
                if (V.is_const(o.r2)) {
                    res = 1; res_c = V.cval[o.r2] * (uint64_t)(int64_t)o.imm;
                    if (flags_dead) { if (res_c != 0 || flags_dead) { o = o2_mk_movi(o.r1, res_c, fl); changed = true; } }
                } else { uint8_t s = V.r64(o.r2); if (s != o.r2) { o.r2 = s; changed = true; } }
                break;
            }
            case IR_SHL_I64: case IR_SHR_I64: case IR_SAR_I64: {
                if (V.is_const(o.r1)) {
                    const uint64_t a = V.cval[o.r1]; const uint32_t k = (uint32_t)o.r2 & 63u;
                    res = 1; res_c = (o.op == IR_SHL_I64) ? (a << k) : (o.op == IR_SHR_I64) ? (a >> k) :
                                     (uint64_t)((int64_t)a >> k);
                    if (flags_dead) { if (res_c != 0 || flags_dead) { o = o2_mk_movi(o.r1, res_c, fl); changed = true; } }
                }
                break;
            }
            // ---- 64-bit ALU reg,reg ----
            case IR_ADD_RR64: {
                const bool cd = V.is_const(o.r1), cs = V.is_const(o.r2);
                if (cs && o2_fits32((int64_t)V.cval[o.r2])) {
                    o = IrOp{IR_ADD_RI64, o.r1, 0, fl, 0u, V.cval[o.r2]}; changed = true; again = true;
                } else if (cd && !cs && flags_dead && o.r2 != RSP && o2_fits32((int64_t)V.cval[o.r1])) {
                    // constant + register: an address computation
                    uint8_t b = o.r2; int64_t so = (int64_t)V.cval[o.r1];
                    if (V.has_full(b) && o2_fits32(so + (int64_t)V.off[b])) { so += (int64_t)V.off[b]; b = V.root[b]; }
                    if (b != RSP && b != o.r1 && so != -2147483648LL) {
                        res = 2; res_root = b; res_off = (int32_t)so; res_full = true;
                        o = IrOp{IR_LEA, o.r1, b, fl, 0u, (uint64_t)so}; changed = true;
                    }
                } else { uint8_t s = V.r64(o.r2); if (s != o.r2) { o.r2 = s; changed = true; } }
                break;
            }
            case IR_SUB_RR64: case IR_AND_RR64: case IR_OR_RR64: case IR_XOR_RR64: case IR_CMP_RR64: {
                if (o.r1 == o.r2 && (o.op == IR_SUB_RR64 || o.op == IR_XOR_RR64)) { res = 1; res_c = 0; break; }
                if (o.op == IR_CMP_RR64) { uint8_t a = V.r64(o.r1); if (a != o.r1 && !V.is_const(o.r1)) { o.r1 = a; changed = true; } }
                if (V.is_const(o.r2) && o2_fits32((int64_t)V.cval[o.r2])) {
                    const uint8_t nop = (o.op == IR_SUB_RR64) ? IR_SUB_RI64 : (o.op == IR_AND_RR64) ? IR_AND_RI64 :
                                        (o.op == IR_OR_RR64) ? IR_OR_RI64 : (o.op == IR_XOR_RR64) ? IR_XOR_RI64 : IR_CMP_RI64;
                    o = IrOp{nop, o.r1, 0, fl, 0u, V.cval[o.r2]}; changed = true; again = true;
                } else { uint8_t s = V.r64(o.r2); if (s != o.r2) { o.r2 = s; changed = true; } }
                break;
            }
            case IR_IMUL_RR64: {
                if (V.is_const(o.r2) && o2_fits32((int64_t)V.cval[o.r2])) {
                    o = IrOp{IR_IMUL_RRI64, o.r1, o.r1, fl, 0u, V.cval[o.r2]}; changed = true; again = true;
                } else { uint8_t s = V.r64(o.r2); if (s != o.r2) { o.r2 = s; changed = true; } }
                break;
            }
            case IR_TEST_RR64: case IR_TEST_RR32: {
                const bool w = (o.op == IR_TEST_RR64);
                if (V.is_const(o.r1) && V.is_const(o.r2)) { new_fl = o2_flags_and(V.cval[o.r1], V.cval[o.r2], w); break; }
                uint8_t a = w ? V.r64(o.r1) : V.r32(o.r1), b = w ? V.r64(o.r2) : V.r32(o.r2);
                if (a != o.r1 || b != o.r2) { o.r1 = a; o.r2 = b; changed = true; }
                break;
            }
            // ---- 32-bit ALU reg,reg ----
            case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_XOR_RR32: case IR_CMP_RR32: {
                if (o.r1 == o.r2 && (o.op == IR_SUB_RR32 || o.op == IR_XOR_RR32)) { res = 1; res_c = 0; break; }
                if (o.op == IR_CMP_RR32) { uint8_t a = V.r32(o.r1); if (a != o.r1 && !V.is_const(o.r1)) { o.r1 = a; changed = true; } }
                if (V.is_const(o.r2)) {
                    const uint8_t nop = (o.op == IR_ADD_RR32) ? IR_ADD_RI32 : (o.op == IR_SUB_RR32) ? IR_SUB_RI32 :
                                        (o.op == IR_AND_RR32) ? IR_AND_RI32 : (o.op == IR_OR_RR32) ? IR_OR_RI32 :
                                        (o.op == IR_XOR_RR32) ? IR_XOR_RI32 : IR_CMP_RI32;
                    o = IrOp{nop, o.r1, 0, fl, 0u, (uint64_t)(int64_t)(int32_t)V.cval[o.r2]}; changed = true; again = true;
                } else { uint8_t s = V.r32(o.r2); if (s != o.r2) { o.r2 = s; changed = true; } }
                if (o.op != IR_CMP_RR32 && o.op != IR_CMP_RI32) res_zx = true;
                break;
            }
            case IR_IMUL_RR32: { uint8_t s = V.r32(o.r2); if (s != o.r2) { o.r2 = s; changed = true; } res_zx = true; break; }
            case IR_NEG32: case IR_NOT32: case IR_SHL_CL32: case IR_SHR_CL32: case IR_SAR_CL32:
            case IR_BSWAP32: case IR_POPCNT32:
                res_zx = true; break;
            case IR_CALL_SYM: case IR_REP_MOVSB: case IR_REP_STOSB:
                V.mem_clear(); break;
            // ---- compares against an immediate: constant flags ----
            case IR_CMP_RI64: if (V.is_const(o.r1)) new_fl = o2_flags_sub(V.cval[o.r1], o.imm, true); break;
            case IR_CMP_RI32: if (V.is_const(o.r1)) new_fl = o2_flags_sub(V.cval[o.r1], o.imm, false); break;
            case IR_JCC: {
                const int t = o2_eval_cc(V.fl_known, o.r1);
                if (t == 1) { o.op = IR_JMP; o.r1 = 0; changed = true; }
                else if (t == 0) { o.op = IR_NOP; changed = true; }
                break;
            }
            case IR_SETCC: {
                const int t = o2_eval_cc(V.fl_known, o.r1);
                if (t >= 0) { res = 1; res_c = (uint64_t)t; if (res_c != 0 || flags_dead) { o = o2_mk_movi(o.r2, res_c, fl); changed = true; } }
                res_zx = true;
                break;
            }
            // ---- other plain register reads ----
            case IR_PUSH: case IR_CALL_R64: {
                uint8_t s = V.r64(o.r1); if (s != o.r1) { o.r1 = s; changed = true; }
                if (o.op == IR_CALL_R64) V.mem_clear();
                break;
            }
            case IR_MOVQ_XR: case IR_CVTSI2SD64: case IR_CVTSI2SS64: {
                uint8_t s = V.r64(o.r2); if (s != o.r2) { o.r2 = s; changed = true; } break;
            }
            case IR_MOVD_XR: { uint8_t s = V.r32(o.r2); if (s != o.r2) { o.r2 = s; changed = true; } break; }
            default: break;
            }
            if (!again) break;
        }

        if (o.op == IR_MOV_RR64 && o.r1 == o.r2) { o.op = IR_NOP; changed = true; }
        if (changed) ops[i] = o;
        if (o.op == IR_NOP) continue;

        const O2Du du = o2_du(o);
        uint32_t dm = du.def & 0xFFFFu;
        while (dm) {
            int r = 0; while (!((dm >> r) & 1u)) r++;
            dm &= ~(1u << r);
            V.kill((uint8_t)r);
        }
        if (new_fl != 0xFFu) V.fl_known = new_fl;
        else if (du.def & O2_FLAGS) V.fl_known = 0;

        // the destination register of every op that produced a result
        const uint8_t dst = (o.op == IR_SETCC) ? o.r2 : o.r1;
        if (res == 1 && (du.def & O2_G(dst)) && dst < 16) {
            V.cst |= (uint16_t)(1u << dst); V.cval[dst] = res_c;
        } else if (res == 2 && (du.def & O2_G(dst)) && dst < 16 && res_root != dst && res_root < 16) {
            if (res_full || res_off == 0) V.link(dst, res_root, res_off, res_full);
        }
        if (res_zx && dst < 16 && (du.def & O2_G(dst))) V.zx |= (uint16_t)(1u << dst);
        if (rec_bytes && rec_reg < 16) V.mem_add(rec_disp, rec_bytes, rec_reg);
    }
}

// ---- pass 4: dead instruction elimination (one chunk, backward) ----
__host__ __device__ inline uint32_t o2_dce_chunk(IrOp* ops, const uint32_t* L, uint32_t n,
                                                 uint32_t c_s, uint32_t c_e) {
    uint32_t removed = 0u;
    uint32_t live_next = (c_e < n) ? L[c_e] : O2_ALL;   // live-in of op c_e (converged, an over-approximation)
    for (uint32_t i = c_e; i-- > c_s;) {
        const IrOp o = ops[i];
        if (o.op == IR_NOP) continue;   // live_next passes through
        const O2Du du = o2_du(o);
        uint32_t out = 0u;
        if (!(du.prop & O2P_STOP)) out |= live_next;
        if (du.prop & O2P_BRANCH) {
            uint32_t t = (uint32_t)o.imm;
            out |= (t < n) ? L[t] : O2_ALL;
        }
        if ((du.prop & O2P_PURE) && du.def != 0u && (du.def & out) == 0u && (o.flags & 0x30u) == 0u) {
            ops[i].op = IR_NOP;
            removed++;
            continue;                  // live_next unchanged: the op is gone
        }
        live_next = du.use | (out & ~du.def);
    }
    return removed;
}


// ---- upper-half demand ----
// The GPRs whose upper 32 bits `o` reads, given the registers whose upper half is still wanted
// after it (`up_out`) and whether its EFLAGS result is read (`flags_live`).
// A 64-bit add/sub/logic/multiply/left-shift whose own upper half and flags are unwanted needs only
// the low halves of its inputs.
__host__ __device__ inline uint32_t o2_upper_use(const IrOp& o, uint32_t up_out, bool flags_live) {
    const uint32_t g1 = O2_G(o.r1), g2 = O2_G(o.r2);
    const bool low_only = !(up_out & g1) && !flags_live;
    switch (o.op) {
        case IR_NOP: case IR_CLABEL:
        case IR_MOV_RR32: case IR_MOVSXD_RR:
        case IR_MOVSX_RR8: case IR_MOVZX_RR8: case IR_MOVSX_RR16: case IR_MOVZX_RR16:
        case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_XOR_RR32:
        case IR_CMP_RR32: case IR_TEST_RR32: case IR_IMUL_RR32:
        case IR_ADD_RI32: case IR_OR_RI32: case IR_AND_RI32: case IR_SUB_RI32: case IR_XOR_RI32: case IR_CMP_RI32:
        case IR_NEG32: case IR_NOT32: case IR_SHL_CL32: case IR_SHR_CL32: case IR_SAR_CL32:
        case IR_BSWAP32: case IR_MOVD_XR: case IR_CDQ: case IR_IDIV32: case IR_DIV32:
        case IR_MOV_RI64: case IR_MOV_RI32: case IR_SETCC:
            return 0u;
        case IR_MOV_MR32: case IR_MOV_MR16: case IR_MOV_MR8:
            return g1 | (ir_has_idx(o) ? O2_G(ir_idx_reg(o)) : 0u);   // the address is 64-bit, the stored value is not
        case IR_MOV_RR64: return (up_out & g1) ? g2 : 0u;
        case IR_LEA:      return (up_out & g1) ? g2 : 0u;
        case IR_ADD_RR64: case IR_SUB_RR64: case IR_AND_RR64: case IR_OR_RR64: case IR_XOR_RR64: case IR_IMUL_RR64:
            return low_only ? 0u : (g1 | g2);
        case IR_ADD_RI64: case IR_OR_RI64: case IR_AND_RI64: case IR_SUB_RI64: case IR_XOR_RI64:
        case IR_NEG64: case IR_NOT64:
            return low_only ? 0u : g1;
        case IR_IMUL_RRI64: return low_only ? 0u : g2;
        case IR_SHL_I64:    return low_only ? 0u : g1;
        default: return o2_du(o).use & 0xFFFFu;
    }
}

// Reads only the low 32 bits of its register inputs and zero-extends its result.
__host__ __device__ __forceinline__ bool o2_is_op32(uint8_t op) {
    switch (op) {
        case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_XOR_RR32: case IR_IMUL_RR32:
        case IR_ADD_RI32: case IR_OR_RI32: case IR_AND_RI32: case IR_SUB_RI32: case IR_XOR_RI32:
        case IR_NEG32: case IR_NOT32: case IR_SHL_CL32: case IR_SHR_CL32: case IR_SAR_CL32:
        case IR_MOV_RR32:
            return true;
        default: return false;
    }
}
// An op of the form `T = f(T [, other registers])` that the in-place update may rename T in.
// Returns 0 = no, 1 = yes (64-bit), 2 = yes (32-bit op).
__host__ __device__ inline int o2_chain_op(const IrOp& o, uint8_t T, uint8_t P) {
    if ((o.flags & 0x30u) != 0u || o.r1 != T) return 0;
    switch (o.op) {
        case IR_ADD_RR64: case IR_SUB_RR64: case IR_AND_RR64: case IR_OR_RR64: case IR_XOR_RR64: case IR_IMUL_RR64:
            return (o.r2 != T && o.r2 != P && o.r2 != RSP) ? 1 : 0;
        case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_XOR_RR32: case IR_IMUL_RR32:
            return (o.r2 != T && o.r2 != P && o.r2 != RSP) ? 2 : 0;
        case IR_ADD_RI64: case IR_OR_RI64: case IR_AND_RI64: case IR_SUB_RI64: case IR_XOR_RI64:
        case IR_NEG64: case IR_NOT64: case IR_SHL_I64: case IR_SHR_I64: case IR_SAR_I64:
            return 1;
        case IR_ADD_RI32: case IR_OR_RI32: case IR_AND_RI32: case IR_SUB_RI32: case IR_XOR_RI32:
        case IR_NEG32: case IR_NOT32:
            return 2;
        case IR_SHL_CL64: case IR_SHR_CL64: case IR_SAR_CL64: return (T != RCX && P != RCX) ? 1 : 0;
        case IR_SHL_CL32: case IR_SHR_CL32: case IR_SAR_CL32: return (T != RCX && P != RCX) ? 2 : 0;
        case IR_IMUL_RRI64: return (o.r2 == T) ? 1 : 0;
        case IR_MOV_RR32:   return (o.r2 == T) ? 2 : 0;
        default: return 0;
    }
}

// ---- pass 6: narrowing and in-place update (one chunk, backward) ----
// Carries exact liveness and upper-half demand backward through the chunk (L supplies them at
// branch targets and at the chunk end; `nup` = registers whose upper half no op in the function reads).
//   * a sign extension whose upper half nobody reads becomes a 32-bit move (or disappears),
//     64-bit arithmetic whose upper half and flags nobody reads becomes 32-bit arithmetic;
//   * `mov T,P; op T,..; mov P,T` with T dead afterwards becomes `op P,..`.
__host__ __device__ inline void o2_narrow_chunk(IrOp* ops, const uint32_t* L, uint32_t n,
                                                uint32_t c_s, uint32_t c_e, uint32_t nup, uint32_t passes) {
    uint32_t live_next = (c_e < n) ? L[c_e] : O2_ALL;
    uint32_t up_next = live_next & 0xFFFFu & ~nup;
    for (uint32_t i = c_e; i-- > c_s;) {
        IrOp o = ops[i];
        if (o.op == IR_NOP || o.op == IR_CLABEL) continue;
        O2Du du = o2_du(o);
        uint32_t out = 0u, up_out = 0u;
        if (!(du.prop & O2P_STOP)) { out |= live_next; up_out |= up_next; }
        if (du.prop & O2P_BRANCH) {
            const uint32_t t = (uint32_t)o.imm;
            const uint32_t lt = (t < n) ? L[t] : O2_ALL;
            out |= lt; up_out |= lt & 0xFFFFu & ~nup;
        }
        const bool seg = (o.flags & 0x30u) != 0u;
        const bool fdead = !(out & O2_FLAGS);

        // in-place update: this op is the copy back `mov P,T`
        if (!seg && (o.op == IR_MOV_RR64 || o.op == IR_MOV_RR32 || o.op == IR_MOVSXD_RR) &&
            o.r1 != o.r2 && !(out & O2_G(o.r2)) && o.r1 != RSP && o.r2 != RSP && !(o.flags & 1u)) {
            const uint8_t P = o.r1, T = o.r2;
            uint32_t idx[4]; int cn = 0; bool all32 = true, ok = true, last32 = false;
            uint32_t j = i; int head = -1;
            while (ok && j-- > c_s) {
                const IrOp q = ops[j];
                if (q.op == IR_NOP) { if (q.flags & 1u) ok = false; continue; }
                if ((q.flags & 0x30u) == 0u && q.r1 == T && q.r2 == P &&
                    (q.op == IR_MOV_RR64 || q.op == IR_MOV_RR32 || q.op == IR_MOVSXD_RR)) { head = (int)j; break; }
                const int k = o2_chain_op(q, T, P);
                if (k == 0 || cn >= 4 || (q.flags & 1u)) { ok = false; break; }
                if (cn == 0) last32 = (k == 2);
                if (k != 2) all32 = false;
                idx[cn++] = j;
            }
            // commutative form: `op T,P; mov P,T` -> `op P,T`
            if (cn == 0 && !ok && j < i && j >= c_s) {
                const IrOp q = ops[j];
                const bool c64 = (q.op == IR_ADD_RR64 || q.op == IR_AND_RR64 || q.op == IR_OR_RR64 ||
                                  q.op == IR_XOR_RR64 || q.op == IR_IMUL_RR64);
                const bool c32 = (q.op == IR_ADD_RR32 || q.op == IR_AND_RR32 || q.op == IR_OR_RR32 ||
                                  q.op == IR_XOR_RR32 || q.op == IR_IMUL_RR32);
                if ((c64 || c32) && (q.flags & 0x31u) == 0u && q.r1 == T && q.r2 == P &&
                    ((c64 && o.op == IR_MOV_RR64) || (c32 && o.op != IR_MOVSXD_RR) || (c32 && o.op == IR_MOVSXD_RR))) {
                    ops[j].r1 = P; ops[j].r2 = T;
                    if (o.op == IR_MOVSXD_RR) ops[i].r2 = P; else ops[i].op = IR_NOP;
                    o = ops[i];
                    if (o.op == IR_NOP) continue;
                    du = o2_du(o);
                }
            }
            if (ok && head >= 0 && cn > 0) {
                const bool head64 = (ops[head].op == IR_MOV_RR64);
                if (head64 || all32) {
                    ops[head].op = IR_NOP;
                    for (int c = 0; c < cn; c++) {
                        IrOp q = ops[idx[c]];
                        q.r1 = P; if (q.r2 == T && (q.op == IR_IMUL_RRI64 || q.op == IR_MOV_RR32)) q.r2 = P;
                        ops[idx[c]] = q;
                    }
                    if (o.op == IR_MOVSXD_RR) { ops[i].r2 = P; }
                    else if (o.op == IR_MOV_RR32 && !last32) { ops[i].r2 = P; }
                    else { ops[i].op = IR_NOP; }
                    o = ops[i];
                    if (o.op == IR_NOP) continue;
                    du = o2_du(o);
                }
            }
        }

        // indexed addressing
        if (!seg && (passes & 64u)) {
            // previous real op, provided no branch lands between it and this op
            auto prev_op = [&](uint32_t from, bool& okp) -> uint32_t {
                okp = false;
                if (ops[from].flags & 1u) return 0u;
                uint32_t j = from;
                while (j-- > c_s) {
                    if (ops[j].op == IR_NOP) { if (ops[j].flags & 1u) return 0u; continue; }
                    if (ops[j].op == IR_CLABEL || (ops[j].flags & 0x30u)) return 0u;
                    okp = true; return j;
                }
                return 0u;
            };
            // `shl A,k` (k = 1..3) or `imul A,A,2^k`
            auto scale_of = [&](const IrOp& q, uint8_t A) -> int {
                if (q.op == IR_SHL_I64 && q.r1 == A && q.r2 >= 1u && q.r2 <= 3u) return (int)q.r2;
                if (q.op == IR_IMUL_RRI64 && q.r1 == A && q.r2 == A) {
                    if (q.imm == 2ull) return 1; if (q.imm == 4ull) return 2; if (q.imm == 8ull) return 3;
                }
                return -1;
            };
            const bool is_load = (o.op == IR_MOV_RM64 || o.op == IR_MOV_RM32 || o.op == IR_MOVSXD_RM ||
                                  o.op == IR_MOVSX_RM8 || o.op == IR_MOVZX_RM8 || o.op == IR_MOVSX_RM16 ||
                                  o.op == IR_MOVZX_RM16 || o.op == IR_MOVSD_XM || o.op == IR_MOVSS_XM);
            const bool is_gstore = (o.op == IR_MOV_MR64 || o.op == IR_MOV_MR32 || o.op == IR_MOV_MR16 || o.op == IR_MOV_MR8);
            const bool is_xstore = (o.op == IR_MOVSD_MX || o.op == IR_MOVSS_MX);
            if ((is_load || is_gstore || is_xstore) && !ir_has_idx(o)) {
                // fold the address computation into the operand when the address register dies here
                const uint8_t A = is_load ? o.r2 : o.r1;
                const bool a_dies = !(out & O2_G(A)) || ((du.def & O2_G(A)) != 0u);
                bool okp; const uint32_t j = prev_op(i, okp);
                if (okp && A != RSP && A != RBP && a_dies && !(is_gstore && o.r2 == A)) {
                    const IrOp q = ops[j];
                    const int64_t d0 = (int64_t)(int32_t)(int64_t)o.imm;
                    uint8_t nb = 0xFFu; uint32_t naux = 0u; int64_t nd = d0; uint32_t kill2 = 0xFFFFFFFFu;
                    if (q.op == IR_LEA_IDX && q.r1 == A && q.r2 != RSP && q.r2 != RBP) {
                        nb = q.r2; naux = q.aux; nd = d0 + (int64_t)(int32_t)(int64_t)q.imm;
                    } else if (q.op == IR_ADD_RR64 && q.r1 == A && q.r2 != A && q.r2 != RSP && q.r2 != RBP && fdead) {
                        nb = q.r2; naux = ir_mk_idx(A, 0);
                        bool okq; const uint32_t j2 = prev_op(j, okq);
                        if (okq) { const int sc = scale_of(ops[j2], A); if (sc > 0) { naux = ir_mk_idx(A, (uint8_t)sc); kill2 = j2; } }
                    }
                    if (nb != 0xFFu && o2_fits32(nd)) {
                        ops[j].op = IR_NOP;
                        if (kill2 != 0xFFFFFFFFu) ops[kill2].op = IR_NOP;
                        if (is_load) o.r2 = nb; else o.r1 = nb;
                        o.aux = naux; o.imm = (uint64_t)nd;
                        ops[i] = o; du = o2_du(o);
                    }
                }
            } else if (o.op == IR_ADD_RR64 && fdead && o.r1 != o.r2 && o.r1 != RSP && o.r1 != RBP &&
                       o.r2 != RSP && o.r2 != RBP) {
                // `shl A,k; add A,B` -> `lea A,[B + A*2^k]`
                bool okp; const uint32_t j = prev_op(i, okp);
                if (okp) {
                    const int sc = scale_of(ops[j], o.r1);
                    if (sc > 0) {
                        ops[j].op = IR_NOP;
                        o = IrOp{IR_LEA_IDX, o.r1, o.r2, o.flags, ir_mk_idx(o.r1, (uint8_t)sc), 0ull};
                        ops[i] = o; du = o2_du(o);
                    }
                }
            }
        }

        // narrowing
        if (!seg && o.r1 < 16 && !(up_out & O2_G(o.r1))) {
            uint8_t nop = o.op;
            switch (o.op) {
                case IR_MOVSXD_RR: nop = (o.r1 == o.r2) ? IR_NOP : IR_MOV_RR32; break;
                case IR_MOV_RR32:  if (o.r1 == o.r2) nop = IR_NOP; break;
                case IR_MOVSXD_RM: nop = IR_MOV_RM32; break;
                case IR_NOT64:     nop = IR_NOT32; break;
                default: break;
            }
            if (fdead) {
                switch (o.op) {
                    case IR_ADD_RR64: nop = IR_ADD_RR32; break;
                    case IR_SUB_RR64: nop = IR_SUB_RR32; break;
                    case IR_AND_RR64: nop = IR_AND_RR32; break;
                    case IR_OR_RR64:  nop = IR_OR_RR32;  break;
                    case IR_XOR_RR64: nop = IR_XOR_RR32; break;
                    case IR_IMUL_RR64: nop = IR_IMUL_RR32; break;
                    case IR_ADD_RI64: nop = IR_ADD_RI32; break;
                    case IR_SUB_RI64: nop = IR_SUB_RI32; break;
                    case IR_AND_RI64: nop = IR_AND_RI32; break;
                    case IR_OR_RI64:  nop = IR_OR_RI32;  break;
                    case IR_XOR_RI64: nop = IR_XOR_RI32; break;
                    case IR_NEG64:    nop = IR_NEG32;    break;
                    default: break;
                }
            }
            if (nop != o.op) {
                o.op = nop; ops[i].op = nop;
                if (nop == IR_NOP) continue;
                du = o2_du(o);
            }
        }
        const uint32_t uu = o2_upper_use(o, up_out, !fdead);
        live_next = du.use | (out & ~du.def);
        up_next = (uu | (up_out & ~du.def)) & 0xFFFFu & ~nup;
    }
}

// ---- driver: 32 lanes, one function ----
// L: n words of scratch. Returns nothing; leaves ops untouched when the function is not eligible.
// passes: bit 0 push/pop, bit 1 copy propagation, bit 2 dead code, bit 3 jump-to-next,
//         bit 4 narrowing and in-place update, bit 5 loop inversion, bit 6 indexed addressing
__device__ inline void opt2_warp(uint32_t lane, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ L, uint32_t passes) {
    if (n < 8u || L == nullptr) return;
    // Small functions stay on few lanes: PUSH..POP regions and basic blocks must not straddle chunks.
    const uint32_t chunk = (((n + 31u) >> 5) < 192u) ? 192u : ((n + 31u) >> 5);
    const uint32_t c_s = (lane * chunk < n) ? lane * chunk : n;
    const uint32_t c_e = (c_s + chunk < n) ? (c_s + chunk) : n;

    // 0. eligibility + clear
    uint32_t my_bail = 0u;
    for (uint32_t i = c_s; i < c_e; i++) {
        const uint32_t pr = o2_du(ops[i]).prop;
        if (pr & O2P_BAIL) my_bail = 1u;
        if (pr & O2P_CALL) ops[i].aux = o2_call_arg_regs(ops, i) | O2_FLAGS;
        L[i] = 0u;
    }
    __syncwarp();
    if (__any_sync(0xFFFFFFFFu, my_bail)) return;

    for (int round = 0; round < 4; round++) {
        // 1. liveness: Jacobi over chunks. L only grows, so racy reads of other chunks are safe;
        //    the result is exact once a whole sweep changes nothing.
        if (round > 0) {
            for (uint32_t i = c_s; i < c_e; i++) L[i] = 0u;
            __syncwarp();
        }
        bool again = true;
        uint32_t iters = 0u;
        while (again && iters < 200u) {
            uint32_t my_ch = 0u;
            for (uint32_t i = c_e; i-- > c_s;) {
                const O2Du du = o2_du(ops[i]);
                const uint32_t in = du.use | (o2_live_out(ops, L, n, i, du.prop) & ~du.def);
                if (in != L[i]) { L[i] = in; my_ch = 1u; }
            }
            __syncwarp();
            again = (__any_sync(0xFFFFFFFFu, my_ch) != 0);
            iters++;
        }
        if (again) return;   // did not converge: leave the function as it is (everything so far is sound)

        if (round <= 1) {
            if (passes & 1u) o2_pushpop_chunk(ops, L, n, c_s, c_e);
            __syncwarp();
            if (passes & 2u) o2_values_chunk(ops, L, n, c_s, c_e);
            __syncwarp();
        }
        if (round == 0) {
            if (passes & 2u) {
                // Constant-folded branches leave stale branch-target marks: rebuild them and run the
                // value pass again so knowledge is no longer dropped at labels nobody jumps to.
                for (uint32_t i = c_s; i < c_e; i++) ops[i].flags &= (uint8_t)~1u;
                __syncwarp();
                for (uint32_t i = c_s; i < c_e; i++) {
                    if (ops[i].op == IR_JMP || ops[i].op == IR_JCC) {
                        const uint32_t t = (uint32_t)ops[i].imm;
                        if (t < n) ops[t].flags |= 1u;
                    }
                }
                __syncwarp();
                o2_values_chunk(ops, L, n, c_s, c_e);
                __syncwarp();
            }
            continue;        // liveness is stale now: recompute before the next step
        }
        const uint32_t rem = (passes & 4u) ? o2_dce_chunk(ops, L, n, c_s, c_e) : 0u;
        __syncwarp();
        // (after dead code is gone, so that related ops are adjacent)
        if (passes & 16u) {
            // Registers whose upper half no op reads (flow-insensitive; only callee-saved ones matter:
            // a promoted 32-bit local is only ever read through 32-bit moves and extensions).
            uint32_t my_up = 0u;
            for (uint32_t i = c_s; i < c_e; i++) {
                const uint8_t op = ops[i].op;
                if (op == IR_NOP || op == IR_RET || op == IR_LEAVE || op == IR_PROLOGUE_SUB_RSP) continue;
                my_up |= o2_upper_use(ops[i], 0xFFFFu, true);
            }
            for (int off = 16; off > 0; off >>= 1) my_up |= __shfl_xor_sync(0xFFFFFFFFu, my_up, off);
            const uint32_t nup = O2_CALLEE_SAVED & ~my_up;
            o2_narrow_chunk(ops, L, n, c_s, c_e, nup, passes);
            __syncwarp();
        }
        if (round >= 2 && !__any_sync(0xFFFFFFFFu, rem != 0u)) break;
    }

    // 7. loop inversion: `top: <h1..hk>; jcc exit; body...; jmp top; exit:` gets the test at the bottom.
    //    The header (at most 3 ops and the JCC) is copied over the JMP and the dead slots before it:
    //    `...; <h1..hk>; j!cc body; exit:`. Headers are never written here (a header holds no JMP, so
    //    none of its NOPs is one of the slots in front of a JMP), which makes the copies race-free.
    if (passes & 32u) {
        uint32_t my_inv = 0u;
        for (uint32_t i = c_s; i < c_e; i++) {
            if (ops[i].op != IR_JMP || (ops[i].flags & 0x31u) != 0u) continue;
            const uint32_t t = (uint32_t)ops[i].imm;
            if (t >= i) continue;
            // header
            IrOp h[4]; int k = 0; uint32_t hj = t; bool ok = false;
            for (; hj < i && hj < t + 12u; hj++) {
                const IrOp q = ops[hj];
                if (q.op == IR_NOP) continue;
                if (q.op == IR_JCC) { ok = true; break; }
                const uint32_t pr = o2_du(q).prop;
                if (k >= 3 || q.op == IR_CLABEL || (pr & (O2P_STOP | O2P_BRANCH | O2P_BAIL | O2P_CALL))) break;
                h[k++] = q;
            }
            if (!ok) continue;
            // the conditional exit must be the code right after the JMP
            const uint32_t ex = (uint32_t)ops[hj].imm;
            if (ex <= i || ex > n) continue;
            bool gap = true;
            for (uint32_t x = i + 1u; x < ex; x++) if (ops[x].op != IR_NOP) { gap = false; break; }
            if (!gap) continue;
            // k dead slots directly before the JMP; only the first may be a branch target
            if (i < c_s + (uint32_t)k || i - (uint32_t)k <= hj) continue;
            const uint32_t s0 = i - (uint32_t)k;
            bool free_slots = true;
            for (uint32_t x = s0; x < i; x++)
                if (ops[x].op != IR_NOP || (x > s0 && (ops[x].flags & 1u))) { free_slots = false; break; }
            if (!free_slots) continue;
            for (int c = 0; c < k; c++) {
                IrOp q = h[c];
                q.flags = (uint8_t)((q.flags & 0x30u) | (ops[s0 + (uint32_t)c].flags & 1u));
                ops[s0 + (uint32_t)c] = q;
            }
            ops[i] = IrOp{IR_JCC, (uint8_t)(ops[hj].r1 ^ 1u), 0, (uint8_t)(ops[i].flags & 1u), 0u, (uint64_t)(hj + 1u)};
            my_inv = 1u;
        }
        __syncwarp();
        if (__any_sync(0xFFFFFFFFu, my_inv)) {
            // the new branches need their target marks (the host assembler path prints labels from them)
            for (uint32_t i = c_s; i < c_e; i++) ops[i].flags &= (uint8_t)~1u;
            __syncwarp();
            for (uint32_t i = c_s; i < c_e; i++) {
                if (ops[i].op == IR_JMP || ops[i].op == IR_JCC) {
                    const uint32_t t = (uint32_t)ops[i].imm;
                    if (t < n) ops[t].flags |= 1u;
                }
            }
            __syncwarp();
        }
    }

    // 5. JMP to the next real op
    for (uint32_t i = c_s; i < c_e; i++) {
        if ((passes & 8u) && ops[i].op == IR_JMP && (ops[i].flags & 0x30u) == 0u) {
            uint32_t t = (uint32_t)ops[i].imm;
            if (t > i && t <= n && t - i <= 16u) {
                bool only_nops = true;
                for (uint32_t k = i + 1u; k < t; k++) if (ops[k].op != IR_NOP) { only_nops = false; break; }
                if (only_nops) ops[i].op = IR_NOP;
            }
        }
    }
    __syncwarp();
}
