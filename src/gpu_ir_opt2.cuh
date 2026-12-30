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
//
// XMM registers: every op of this IR reads or writes only the scalar in the low 32 / 64 bits of an
// XMM register (there are no packed operations). The optimizer relies on that: it replaces loads and
// merging moves by whole-register copies (IR_MOVAPS_XX), which changes only the upper bits.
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
            // opt2 records the registers that carry the return value in `aux` (bit 16 = recorded)
            // when the function's return type is known to be void, an integer / pointer, or float / double.
            if (o.aux & O2_FLAGS) d.use = (o.aux & ~O2_FLAGS) | O2_G(RSP) | O2_G(RBP) | O2_CALLEE_SAVED;
            else d.use = O2_G(RAX) | O2_G(RDX) | O2_G(RSP) | O2_G(RBP) | O2_CALLEE_SAVED | o2_x(XMM0) | o2_x(XMM1);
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
        case IR_ROL32_I: case IR_ROL64_I:
            // A rotate rewrites only CF and OF. opt2 creates one only where EFLAGS are dead after it
            // (in place of a shift, which had overwritten them all), so it counts as a full redefinition.
            d.def = g1 | O2_FLAGS; d.use = g1; d.prop = O2P_PURE; break;
        case IR_SETCC: d.def = g2; d.use = O2_FLAGS; d.prop = O2P_PURE; break;
        case IR_CMOV64: d.def = g1; d.use = g1 | g2 | O2_FLAGS; d.prop = O2P_PURE; break;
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
    uint32_t isx = 0u;     // bit d: open region d holds an XMM register (`sub rsp,8; movsd [rsp],x`)
    uint32_t pk_idx[MAXD][2];   // `mov X,[rsp]` inside region d: reads the pushed value back
    uint32_t pk_n[MAXD];
    uint32_t depth = 0u, lost = 0u;
    for (uint32_t i = c_s; i < c_e; i++) {
        const IrOp o = ops[i];
        // A deleted op keeps its branch-target mark, so test the mark before skipping NOPs.
        if ((o.flags & 1u) || o.op == IR_CLABEL) dirty = 0xFFu;   // a label inside every open region
        if (o.op == IR_NOP || o.op == IR_CLABEL) continue;
        if ((o.flags & 0x30u) != 0u) dirty = 0xFFu;
        // XMM temporary on the stack: `sub rsp,8; movsd [rsp],A` ... `movsd B,[rsp]; add rsp,8`
        if (o.op == IR_SUB_RI64 && o.r1 == RSP && o.imm == 8ull && i + 1u < c_e &&
            ops[i + 1u].op == IR_MOVSD_MX && ops[i + 1u].r1 == RSP && ops[i + 1u].imm == 0ull &&
            (ops[i + 1u].flags & 0x31u) == 0u && !ir_has_idx(ops[i + 1u])) {
            if (depth < MAXD) {
                st_idx[depth] = i; st_mask[depth] = 0u; pk_n[depth] = 0u;
                dirty &= ~(1u << depth); isx |= (1u << depth);
                depth++;
            } else { lost++; dirty = 0xFFu; }
            i++;
            continue;
        }
        if (o.op == IR_MOVSD_XM && o.r2 == RSP && o.imm == 0ull && !ir_has_idx(o) && i + 1u < c_e &&
            ops[i + 1u].op == IR_ADD_RI64 && ops[i + 1u].r1 == RSP && ops[i + 1u].imm == 8ull &&
            (ops[i + 1u].flags & 0x31u) == 0u) {
            if (lost > 0u) { lost--; dirty = 0xFFu; i++; continue; }
            if (depth == 0u) { i++; continue; }   // matches a push from before this chunk
            depth--;
            const uint32_t pi = st_idx[depth];
            uint32_t m = st_mask[depth];
            if (!((isx >> depth) & 1u)) {
                dirty = 0xFFu;   // pairs with a GPR push: leave everything around it alone
            } else {
                const uint8_t A = ops[pi + 1u].r2, B = o.r1;
                const uint32_t after = (i + 2u < n) ? L[i + 2u] : O2_ALL;
                uint8_t T = 0xFFu;
                // The removed `sub`/`add` wrote EFLAGS: nothing may read those flags.
                if (!(dirty & (1u << depth)) && !(L[pi + 1u] & O2_FLAGS) && !(after & O2_FLAGS)) {
                    if (!(m & o2_x(B))) {
                        T = B;
                    } else {
                        for (uint8_t r = 13u; r >= 3u; r--) {
                            if (!(m & o2_x(r)) && !(after & o2_x(r)) && r != A) { T = r; break; }
                        }
                    }
                }
                if (T != 0xFFu) {
                    ops[pi].op = IR_NOP;
                    if (T == A) ops[pi + 1u].op = IR_NOP;
                    else ops[pi + 1u] = IrOp{IR_MOVAPS_XX, T, A, ops[pi + 1u].flags, 0u, 0ull};
                    if (T == B) ops[i].op = IR_NOP;
                    else ops[i] = IrOp{IR_MOVAPS_XX, B, T, o.flags, 0u, 0ull};
                    ops[i + 1u].op = IR_NOP;
                    m |= o2_x(T);
                }
                m |= o2_x(A) | o2_x(B);
            }
            if (depth > 0u) st_mask[depth - 1u] |= m;
            i++;
            continue;
        }
        if (o.op == IR_MOV_RM64 && o.r2 == RSP && o.imm == 0ull && !ir_has_idx(o) && o.r1 != RSP &&
            depth > 0u && lost == 0u && !((isx >> (depth - 1u)) & 1u) && pk_n[depth - 1u] < 2u) {
            pk_idx[depth - 1u][pk_n[depth - 1u]++] = i;
            for (uint32_t d = 0; d < depth; d++) st_mask[d] |= O2_G(o.r1);
            continue;
        }
        if (o.op == IR_PUSH) {
            if (depth < MAXD) {
                st_idx[depth] = i; st_mask[depth] = 0u; pk_n[depth] = 0u;
                dirty &= ~(1u << depth); isx &= ~(1u << depth);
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
            if ((isx >> depth) & 1u) dirty = 0xFFu;   // pairs with an XMM push: not a register pair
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
                for (uint32_t k = 0; k < pk_n[depth]; k++) {
                    const uint32_t x = pk_idx[depth][k];
                    ops[x] = IrOp{IR_MOV_RR64, ops[x].r1, T, ops[x].flags, 0u, 0ull};
                }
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
    // Shifted values, for rotate recognition: register r holds `v << k` or `v >> k` (logical), where v is
    // the current value of register sh_src[r], or of the 32-bit frame slot [rbp + sh_src[r]] (sh_slot).
    //   sh_32: holds for the low 32 bits of r, with v the low 32 bits of the source, zero-extended
    //   sh_64: holds in all 64 bits (register sources only)
    uint16_t sh_32, sh_64, sh_right, sh_slot;
    uint8_t  sh_k[16];
    int32_t  sh_src[16];
    uint32_t sh_idx[16];   // IR index of the shift op
    int32_t  sh_vnext;     // sources 16.. name values no register holds any more (see sh_name_shift)
    uint16_t sh_own;       // bit r: r is the register that op sh_idx[r] shifted (not a copy of it) and no op
                           // other than `mov r32,r32` has read r, or any flag, since

    __host__ __device__ __forceinline__ void sh_drop(int x) { sh_32 &= (uint16_t)~(1u << x); sh_64 &= (uint16_t)~(1u << x); }
    __host__ __device__ __forceinline__ void mem_clear() {
        for (int k = 0; k < 12; k++) mbytes[k] = 0;
        sh_32 &= (uint16_t)~sh_slot; sh_64 &= (uint16_t)~sh_slot;
    }
    __host__ __device__ __forceinline__ void mem_kill_range(int32_t d, int32_t bytes) {
        for (int k = 0; k < 12; k++)
            if (mbytes[k] && d < mdisp[k] + (int32_t)mbytes[k] && mdisp[k] < d + bytes) mbytes[k] = 0;
        uint16_t m = (uint16_t)((sh_32 | sh_64) & sh_slot);
        while (m) {
            int x = 0; while (!((m >> x) & 1u)) x++;
            m &= (uint16_t)~(1u << x);
            if (d < sh_src[x] + 4 && sh_src[x] < d + bytes) sh_drop(x);
        }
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
        sh_32 = 0; sh_64 = 0; sh_right = 0; sh_slot = 0; sh_own = 0; sh_vnext = 16;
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
        sh_drop(r);
        uint16_t sm = (uint16_t)((sh_32 | sh_64) & ~sh_slot);
        while (sm) {
            int x = 0; while (!((sm >> x) & 1u)) x++;
            sm &= (uint16_t)~(1u << x);
            if (sh_src[x] == (int32_t)r) sh_drop(x);
        }
    }
    // Names the value register r holds right now: returns 0 = cannot, 1 = the low 32 bits of r equal those
    // of the source, 2 = r equals the source register in all 64 bits.
    __host__ __device__ inline int sh_name(uint8_t r, bool& is_slot, int32_t& src) const {
        if (r >= 16) return 0;
        if (root[r] != r && off[r] == 0 && root[r] != RSP) { is_slot = false; src = (int32_t)root[r]; return ((full >> r) & 1u) ? 2 : 1; }
        for (int k = 0; k < 12; k++) if (mbytes[k] == 4 && mreg[k] == r) { is_slot = true; src = mdisp[k]; return 1; }
        return 0;
    }
    // The same for a register that is about to be shifted in place. Besides sh_name's cases: another
    // register may hold a copy of r (the copy then names the value), or r may itself be the source of
    // existing relations - those are moved to a fresh name for "the value r had before this shift".
    __host__ __device__ inline int sh_name_shift(uint8_t r, bool& is_slot, int32_t& src) {
        const int nm = sh_name(r, is_slot, src);
        if (nm != 0 || r >= 16) return nm;
        uint16_t dm = deps[r];
        while (dm) {
            int x = 0; while (!((dm >> x) & 1u)) x++;
            dm &= (uint16_t)~(1u << x);
            if (off[x] == 0 && x != RSP) { is_slot = false; src = x; return ((full >> x) & 1u) ? 2 : 1; }
        }
        uint16_t sm = (uint16_t)((sh_32 | sh_64) & ~sh_slot);
        bool any = false;
        const int32_t vid = sh_vnext;
        while (sm) {
            int x = 0; while (!((sm >> x) & 1u)) x++;
            sm &= (uint16_t)~(1u << x);
            if (sh_src[x] == (int32_t)r && x != (int)r) { sh_src[x] = vid; any = true; }
        }
        if (!any) return 0;
        sh_vnext++;
        is_slot = false; src = vid;
        return 2;
    }
    __host__ __device__ __forceinline__ void sh_set(uint8_t r, bool right, bool is_slot, bool r32, bool r64,
                                                    int32_t src, uint8_t k, uint32_t idx) {
        const uint16_t b = (uint16_t)(1u << r);
        sh_32    = r32     ? (uint16_t)(sh_32 | b)    : (uint16_t)(sh_32 & ~b);
        sh_64    = r64     ? (uint16_t)(sh_64 | b)    : (uint16_t)(sh_64 & ~b);
        sh_right = right   ? (uint16_t)(sh_right | b) : (uint16_t)(sh_right & ~b);
        sh_slot  = is_slot ? (uint16_t)(sh_slot | b)  : (uint16_t)(sh_slot & ~b);
        sh_k[r] = k; sh_src[r] = src; sh_idx[r] = idx; sh_own &= (uint16_t)~b;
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
                                                uint32_t c_s, uint32_t c_e, uint32_t passes = 0u) {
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
            V.sh_own = (du0.use & O2_FLAGS) ? (uint16_t)0 : (uint16_t)(V.sh_own & ~du0.use);
            continue;
        }
        if (ir_has_idx(o)) {   // indexed operand (made by the narrowing pass): only apply its effects
            const O2Du du0 = o2_du(o);
            uint32_t dm0 = du0.def & 0xFFFFu;
            while (dm0) { int r = 0; while (!((dm0 >> r) & 1u)) r++; dm0 &= ~(1u << r); V.kill((uint8_t)r); }
            if (du0.def == 0u) V.mem_clear();   // a store through a computed address
            V.sh_own = (uint16_t)(V.sh_own & ~du0.use);
            continue;
        }
        const uint8_t fl = o.flags;
        // Flags are dead after this op if liveness says so AND no op further down this straight run
        // reads them before they are rewritten. The second test matters because earlier passes of the
        // same round (if-conversion) add flag readers after L was computed; L alone would be stale.
        bool flags_dead = !(((i + 1u < n) ? L[i + 1u] : O2_ALL) & O2_FLAGS);
        if (flags_dead) {
            for (uint32_t k = i + 1u; k < c_e && k < i + 24u; k++) {
                if (ops[k].op == IR_NOP) continue;
                const O2Du fd = o2_du(ops[k]);
                if (fd.use & O2_FLAGS) { flags_dead = false; break; }
                if ((fd.def & O2_FLAGS) || (fd.prop & (O2P_STOP | O2P_BRANCH | O2P_CALL))) break;
            }
        }
        bool changed = false;

        // ---- rotates: `(v << k) | (v >> (w - k))` with the second shift directly in front of the OR ----
        // The shift becomes the rotate and the OR disappears; the other half is left for dead code removal.
        if ((passes & 2048u) && flags_dead && o.r1 < 16 && o.r2 < 16 && o.r1 != o.r2 &&
            (o.op == IR_OR_RR32 || o.op == IR_XOR_RR32 || o.op == IR_ADD_RR32 ||
             o.op == IR_OR_RR64 || o.op == IR_XOR_RR64 || o.op == IR_ADD_RR64)) {
            const uint8_t D = o.r1, E = o.r2;
            const uint16_t bd = (uint16_t)(1u << D), be = (uint16_t)(1u << E);
            const bool w64 = (o.op == IR_OR_RR64 || o.op == IR_XOR_RR64 || o.op == IR_ADD_RR64);
            const uint16_t rel = w64 ? V.sh_64 : V.sh_32;
            if ((rel & bd) && (rel & be) && (V.sh_own & bd) &&
                ((V.sh_slot & bd) != 0) == ((V.sh_slot & be) != 0) && V.sh_src[D] == V.sh_src[E] &&
                ((V.sh_right & bd) != 0) != ((V.sh_right & be) != 0) &&
                (uint32_t)V.sh_k[D] + (uint32_t)V.sh_k[E] == (w64 ? 64u : 32u)) {
                const uint8_t kl = (V.sh_right & bd) ? V.sh_k[E] : V.sh_k[D];
                const uint32_t si = V.sh_idx[D];
                ops[si] = IrOp{(uint8_t)(w64 ? IR_ROL64_I : IR_ROL32_I), D, kl, ops[si].flags, 0u, 0ull};
                ops[i].op = IR_NOP;
                V.kill(D);
                if (!w64) V.zx |= bd;
                V.fl_known = 0;
                continue;
            }
        }
        // a shift by a constant: note what is shifted, before the op's effects are applied
        bool sh_a32 = false, sh_a64 = false, sh_is_slot = false; int32_t sh_from = 0;
        if ((passes & 2048u) && (o.op == IR_SHL_I64 || o.op == IR_SHR_I64) && o.r1 < 16 && (o.r2 & 63u) != 0u) {
            const int nm = V.sh_name_shift(o.r1, sh_is_slot, sh_from);
            // low-32 relation: a left shift needs equal low halves, a right shift a zero-extended value
            sh_a32 = (nm >= 1) && (o.r2 & 63u) < 32u && (o.op == IR_SHL_I64 || V.is_zx(o.r1));
            sh_a64 = (nm == 2);
        }
        // a copy of a shifted value carries the relation along
        int cp_from = -1;
        // (`mov r32,r32` on the shifted register itself keeps the low-32 relation)
        if ((passes & 2048u) && (o.op == IR_MOV_RR64 || o.op == IR_MOV_RR32) && o.r1 < 16 && o.r2 < 16 &&
            (o.r1 != o.r2 || o.op == IR_MOV_RR32) && (((V.sh_32 | V.sh_64) >> o.r2) & 1u)) cp_from = (int)o.r2;
        const bool cp_self = (cp_from >= 0 && o.r1 == o.r2);
        const bool cp_own = cp_self && ((V.sh_own >> o.r1) & 1u);
        bool cp_32 = false, cp_64 = false, cp_right = false, cp_slot = false; uint8_t cp_k = 0; int32_t cp_src = 0; uint32_t cp_idx = 0;
        if (cp_from >= 0) {
            const uint16_t bs = (uint16_t)(1u << cp_from);
            cp_right = (V.sh_right & bs) != 0; cp_slot = (V.sh_slot & bs) != 0;
            cp_k = V.sh_k[cp_from]; cp_src = V.sh_src[cp_from]; cp_idx = V.sh_idx[cp_from];
            if (o.op == IR_MOV_RR64) { cp_32 = (V.sh_32 & bs) != 0; cp_64 = (V.sh_64 & bs) != 0; }
            else cp_32 = ((V.sh_32 & bs) != 0) || (((V.sh_64 & bs) != 0) && !cp_right && cp_k < 32u);
        }
        const uint8_t sh_op = o.op, sh_reg = o.r1, sh_cnt = (uint8_t)(o.r2 & 63u);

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
        V.sh_own = (du.use & O2_FLAGS) ? (uint16_t)0 : (uint16_t)(V.sh_own & ~du.use);

        // the destination register of every op that produced a result
        const uint8_t dst = (o.op == IR_SETCC) ? o.r2 : o.r1;
        if (res == 1 && (du.def & O2_G(dst)) && dst < 16) {
            V.cst |= (uint16_t)(1u << dst); V.cval[dst] = res_c;
        } else if (res == 2 && (du.def & O2_G(dst)) && dst < 16 && res_root != dst && res_root < 16) {
            if (res_full || res_off == 0) V.link(dst, res_root, res_off, res_full);
        }
        if (res_zx && dst < 16 && (du.def & O2_G(dst))) V.zx |= (uint16_t)(1u << dst);
        if (rec_bytes && rec_reg < 16) V.mem_add(rec_disp, rec_bytes, rec_reg);

        // shift relations (set after the kills above; only when the op was left as it was)
        if ((sh_a32 || sh_a64) && o.op == sh_op && o.r1 == sh_reg && (sh_is_slot || sh_from != (int32_t)sh_reg)) {
            V.sh_set(sh_reg, sh_op == IR_SHR_I64, sh_is_slot, sh_a32, sh_a64, sh_from, sh_cnt, i);
            V.sh_own |= (uint16_t)(1u << sh_reg);
        } else if (cp_from >= 0 && (cp_32 || cp_64) && (o.op == IR_MOV_RR64 || o.op == IR_MOV_RR32) &&
                   o.r1 == sh_reg && (cp_slot || cp_src != (int32_t)sh_reg)) {
            // (the copy may have been redirected to the root of its source: the value copied is the same)
            V.sh_set(sh_reg, cp_right, cp_slot, cp_32, cp_64 && o.op == IR_MOV_RR64, cp_src, cp_k, cp_idx);
            if (cp_self && o.r2 == sh_reg && cp_own) V.sh_own |= (uint16_t)(1u << sh_reg);
        }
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
        case IR_BSWAP32: case IR_MOVD_XR: case IR_CDQ: case IR_IDIV32: case IR_DIV32: case IR_ROL32_I:
        case IR_MOV_RI64: case IR_MOV_RI32: case IR_SETCC:
            return 0u;
        case IR_MOV_MR32: case IR_MOV_MR16: case IR_MOV_MR8:
            return g1 | (ir_has_idx(o) ? O2_G(ir_idx_reg(o)) : 0u);   // the address is 64-bit, the stored value is not
        case IR_MOV_RR64: return (up_out & g1) ? g2 : 0u;
        case IR_CMOV64:   return (up_out & g1) ? (g1 | g2) : 0u;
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
// Returns 0 = no, 1 = yes (64-bit), 2 = yes (32-bit op), 3 = yes (64-bit op that has a 32-bit twin
// computing the same low half, see o2_twin32).
__host__ __device__ __forceinline__ uint8_t o2_twin32(uint8_t op) {
    switch (op) {
        case IR_ADD_RR64: return IR_ADD_RR32; case IR_SUB_RR64: return IR_SUB_RR32;
        case IR_AND_RR64: return IR_AND_RR32; case IR_OR_RR64:  return IR_OR_RR32;
        case IR_XOR_RR64: return IR_XOR_RR32; case IR_IMUL_RR64: return IR_IMUL_RR32;
        case IR_ADD_RI64: return IR_ADD_RI32; case IR_SUB_RI64: return IR_SUB_RI32;
        case IR_AND_RI64: return IR_AND_RI32; case IR_OR_RI64:  return IR_OR_RI32;
        case IR_XOR_RI64: return IR_XOR_RI32; case IR_NEG64:    return IR_NEG32;
        case IR_NOT64:    return IR_NOT32;
        default: return op;
    }
}
__host__ __device__ inline int o2_chain_op(const IrOp& o, uint8_t T, uint8_t P) {
    if ((o.flags & 0x30u) != 0u || o.r1 != T) return 0;
    switch (o.op) {
        case IR_ADD_RR64: case IR_SUB_RR64: case IR_AND_RR64: case IR_OR_RR64: case IR_XOR_RR64: case IR_IMUL_RR64:
            return (o.r2 != T && o.r2 != P && o.r2 != RSP) ? 3 : 0;
        case IR_ADD_RI64: case IR_OR_RI64: case IR_AND_RI64: case IR_SUB_RI64: case IR_XOR_RI64:
        case IR_NEG64: case IR_NOT64:
            return 3;
        case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_XOR_RR32: case IR_IMUL_RR32:
            return (o.r2 != T && o.r2 != P && o.r2 != RSP) ? 2 : 0;
        case IR_SHL_I64: case IR_SHR_I64: case IR_SAR_I64:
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
__host__ __device__ inline uint32_t o2_narrow_chunk(IrOp* ops, const uint32_t* L, uint32_t n,
                                                    uint32_t c_s, uint32_t c_e, uint32_t nup, uint32_t passes) {
    uint32_t nchg = 0u;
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
            // When the copy back reads only the low half and its flags are unused, 64-bit ops in the
            // chain may be replaced by their 32-bit twins.
            const bool narrow_ok = (o.op != IR_MOV_RR64) && fdead;
            uint32_t idx[4]; int cn = 0; bool all32 = true, ok = true, last32 = false;
            uint32_t j = i; int head = -1;
            while (ok && j-- > c_s) {
                const IrOp q = ops[j];
                if (q.op == IR_NOP) { if (q.flags & 1u) ok = false; continue; }
                if ((q.flags & 0x30u) == 0u && q.r1 == T && q.r2 == P &&
                    (q.op == IR_MOV_RR64 || q.op == IR_MOV_RR32 || q.op == IR_MOVSXD_RR)) { head = (int)j; break; }
                const int k = o2_chain_op(q, T, P);
                if (k == 0 || cn >= 4 || (q.flags & 1u)) { ok = false; break; }
                const bool is32 = (k == 2) || (k == 3 && narrow_ok);
                if (cn == 0) last32 = (k == 2);
                if (!is32) all32 = false;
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
                    nchg++;
                    ops[head].op = IR_NOP;
                    for (int c = 0; c < cn; c++) {
                        IrOp q = ops[idx[c]];
                        q.r1 = P; if (q.r2 == T && (q.op == IR_IMUL_RRI64 || q.op == IR_MOV_RR32)) q.r2 = P;
                        if (all32) q.op = o2_twin32(q.op);   // (all32 with a 64-bit op in it implies narrow_ok)
                        ops[idx[c]] = q;
                    }
                    if (o.op == IR_MOVSXD_RR) { ops[i].r2 = P; }
                    else if (o.op == IR_MOV_RR32 && !last32 && !all32) { ops[i].r2 = P; }
                    else { ops[i].op = IR_NOP; }
                    o = ops[i];
                    if (o.op == IR_NOP) continue;
                    du = o2_du(o);
                }
            }
        }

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

        // a repeated extension / copy: the register still holds exactly this value
        if (!seg && (o.op == IR_MOVSXD_RR || o.op == IR_MOV_RR32 || o.op == IR_MOV_RR64 ||
                     o.op == IR_MOVZX_RR8 || o.op == IR_MOVZX_RR16 || o.op == IR_MOVSX_RR8 || o.op == IR_MOVSX_RR16) &&
            o.r1 != o.r2 && o.r1 < 16 && o.r2 < 16) {
            const uint32_t both = O2_G(o.r1) | O2_G(o.r2);
            uint32_t j = i; bool okp = true, dup = false;
            for (int back = 0; back < 8 && okp; back++) {
                j = prev_op(j, okp);
                if (!okp) break;
                const IrOp q = ops[j];
                if (q.op == o.op && q.r1 == o.r1 && q.r2 == o.r2) { dup = true; break; }
                const O2Du qd = o2_du(q);
                if ((qd.def & both) || (qd.prop & (O2P_STOP | O2P_BRANCH | O2P_BAIL))) break;
            }
            if (dup) { ops[i].op = IR_NOP; nchg++; continue; }
        }

        // XMM copies
        if (!seg && (passes & 128u)) {
            const bool mrg = (o.op == IR_MOVSD_RR || o.op == IR_MOVSS_RR);
            // `op S,D; movs D,S` -> `op D,S` (+ `movaps S,D` while S is still wanted) for commutative op.
            // Only the scalar in the low bits of an XMM register is ever read (see the note at the top).
            if (mrg && o.r1 != o.r2) {
                bool okp; const uint32_t j = prev_op(i, okp);
                if (okp) {
                    const IrOp q = ops[j];
                    const bool cm = (o.op == IR_MOVSD_RR) ? (q.op == IR_ADDSD || q.op == IR_MULSD)
                                                          : (q.op == IR_ADDSS || q.op == IR_MULSS);
                    if (cm && q.r1 == o.r2 && q.r2 == o.r1) {
                        ops[j].r1 = o.r1; ops[j].r2 = o.r2;
                        if (!(out & o2_x(o.r2))) { ops[i].op = IR_NOP; continue; }
                        o = IrOp{IR_MOVAPS_XX, o.r2, o.r1, o.flags, 0u, 0ull};
                        ops[i] = o; du = o2_du(o);
                    }
                }
            }
            // `movaps S,T; <reads S>` (S dead) -> `<reads T>`
            const bool rd2 = (o.op == IR_ADDSD || o.op == IR_SUBSD || o.op == IR_MULSD || o.op == IR_DIVSD ||
                              o.op == IR_ADDSS || o.op == IR_SUBSS || o.op == IR_MULSS || o.op == IR_DIVSS ||
                              o.op == IR_UCOMISD || o.op == IR_UCOMISS || o.op == IR_CVTSS2SD || o.op == IR_CVTSD2SS ||
                              o.op == IR_MOVAPS_XX || mrg);
            const bool rdx = (o.op == IR_MOVSD_MX || o.op == IR_MOVSS_MX || o.op == IR_MOVQ_RX || o.op == IR_MOVD_RX ||
                              o.op == IR_CVTTSD2SI64 || o.op == IR_CVTTSS2SI64);
            // (a merging `movsd S,T` / `movss S,T` counts as a copy: only the scalar is read; the copy
            //  may sit up to three ops back when the ops in between leave S and T alone)
            if (((rd2 && o.r1 != o.r2) || rdx) && !(out & o2_x(o.r2))) {
                const uint8_t S = o.r2;
                uint32_t defd = 0u; uint32_t j = i; bool okp = true;
                for (int back = 0; back < 4 && okp; back++) {
                    j = prev_op(j, okp);
                    if (!okp) break;
                    const IrOp q = ops[j];
                    const O2Du qd = o2_du(q);
                    if ((q.op == IR_MOVAPS_XX || q.op == IR_MOVSD_RR || q.op == IR_MOVSS_RR) && q.r1 == S && q.r2 != S) {
                        if (!(defd & o2_x(q.r2)) && q.r2 < 14u && S < 14u) {
                            o.r2 = q.r2; ops[i] = o; ops[j].op = IR_NOP;
                            du = o2_du(o);
                        }
                        break;
                    }
                    if (((qd.use | qd.def) & o2_x(S)) || (qd.prop & (O2P_CALL | O2P_STOP | O2P_BRANCH | O2P_BAIL))) break;
                    defd |= qd.def;
                }
            }
            // `<def S>; movaps D,S` (S dead) -> `<def D>`
            if (o.op == IR_MOVAPS_XX && o.r1 != o.r2 && !(out & o2_x(o.r2))) {
                bool okp; const uint32_t j = prev_op(i, okp);
                if (okp) {
                    const IrOp q = ops[j];
                    if ((q.op == IR_MOVSD_XM || q.op == IR_MOVSS_XM || q.op == IR_MOVQ_XR || q.op == IR_MOVD_XR ||
                         q.op == IR_MOVAPS_XX) && q.r1 == o.r2) {
                        ops[j].r1 = o.r1;
                        ops[i].op = IR_NOP;
                        continue;
                    }
                }
            }
            if (o.op == IR_MOVAPS_XX && o.r1 == o.r2) { ops[i].op = IR_NOP; continue; }
        }

        // `<R = ...>; mov D,R` (R dead) -> `<D = ...>`
        if (!seg && (passes & 128u) && (o.op == IR_MOV_RR64 || o.op == IR_MOV_RR32) && o.r1 != o.r2 &&
            o.r1 != RSP && o.r2 != RSP && !(out & O2_G(o.r2))) {
            bool okp; const uint32_t j = prev_op(i, okp);
            if (okp && ops[j].r1 == o.r2) {
                const IrOp q = ops[j];
                bool z32 = false, full = false;   // q writes r1 only: zero-extended 32-bit result / any result
                switch (q.op) {
                    case IR_MOV_RM32: case IR_MOV_RR32: case IR_MOVZX_RM8: case IR_MOVZX_RM16:
                    case IR_MOVZX_RR8: case IR_MOVZX_RR16: case IR_MOV_RI32:
                        z32 = true; break;
                    case IR_MOV_RI64: z32 = (q.imm <= 0xFFFFFFFFull); full = true; break;
                    case IR_LEA: case IR_LEA_IDX: case IR_MOV_RM64: case IR_MOVSXD_RM: case IR_MOVSX_RM8: case IR_MOVSX_RM16:
                    case IR_MOVSXD_RR: case IR_MOVSX_RR8: case IR_MOVSX_RR16: case IR_MOV_RR64:
                    case IR_LEA_RIP_RELOC: case IR_MOV_RIP_GOT: case IR_MOV_SYM_32S: case IR_IMUL_RRI64:
                        full = true; break;
                    default: break;
                }
                if (z32 || (full && o.op == IR_MOV_RR64)) {
                    ops[j].r1 = o.r1;
                    ops[i].op = IR_NOP; nchg++;
                    continue;
                }
            }
        }

        // indexed addressing
        if (!seg && (passes & 64u)) {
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
                bool okp; uint32_t j = prev_op(i, okp);
                if (okp && A != RSP && A != RBP && a_dies && !(is_gstore && o.r2 == A)) {
                    int64_t d0 = (int64_t)(int32_t)(int64_t)o.imm;
                    // `add A,imm` in front (its flags die with ours): part of the displacement
                    uint32_t kadd[2]; int nadd = 0;
                    while (okp && nadd < 2 && fdead && (ops[j].op == IR_ADD_RI64 || ops[j].op == IR_SUB_RI64) && ops[j].r1 == A) {
                        const int64_t v = (int64_t)ops[j].imm;
                        d0 += (ops[j].op == IR_ADD_RI64) ? v : -v;
                        kadd[nadd++] = j;
                        j = prev_op(j, okp);
                    }
                    const IrOp q = okp ? ops[j] : IrOp{IR_NOP, 0, 0, 0, 0u, 0ull};
                    uint8_t nb = 0xFFu; uint32_t naux = 0u; int64_t nd = d0; uint32_t kill2 = 0xFFFFFFFFu;
                    if (nadd > 0 && o2_fits32(d0)) { nb = A; naux = o.aux; }   // at least the displacement
                    bool kill_j = false;
                    if (q.op == IR_LEA_IDX && q.r1 == A && q.r2 != RSP && q.r2 != RBP) {
                        kill_j = true;
                        nb = q.r2; naux = q.aux; nd = d0 + (int64_t)(int32_t)(int64_t)q.imm;
                    } else if (q.op == IR_ADD_RR64 && q.r1 == A && q.r2 != A && q.r2 != RSP && q.r2 != RBP && fdead) {
                        kill_j = true;
                        nb = q.r2; naux = ir_mk_idx(A, 0);
                        bool okq; const uint32_t j2 = prev_op(j, okq);
                        if (okq) { const int sc = scale_of(ops[j2], A); if (sc > 0) { naux = ir_mk_idx(A, (uint8_t)sc); kill2 = j2; } }
                    }
                    if (nb != 0xFFu && o2_fits32(nd)) {
                        if (kill_j) ops[j].op = IR_NOP;
                        for (int c = 0; c < nadd; c++) ops[kadd[c]].op = IR_NOP;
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
    return nchg;
}


// ---- pass 8: branch threading (one chunk) ----
// A jump whose target only tests a constant is sent straight to where that test leads:
//   jmp/jcc T          T: mov R,c; test R,R (or cmp R,imm); jcc X      -> X or the op after the jcc
//   mov R,c; jmp T     T: test R,R (or cmp R,imm); jcc X               -> likewise
// (how `a && b` and `!x` reach an `if` after a boolean was materialized). Skipping the target's ops
// is sound when what they would have written (R, EFLAGS) is dead at the new target.
// Only targets inside the chunk are looked at, so nothing another lane writes is read.
__host__ __device__ inline void o2_thread_chunk(IrOp* ops, const uint32_t* L, uint32_t n,
                                                uint32_t c_s, uint32_t c_e) {
    auto next_real = [&](uint32_t from) -> uint32_t {
        uint32_t j = from;
        while (j < c_e && ops[j].op == IR_NOP) j++;
        return j;
    };
    for (uint32_t i = c_s; i < c_e; i++) {
        if ((ops[i].op != IR_JMP && ops[i].op != IR_JCC) || (ops[i].flags & 0x30u)) continue;
        for (int rep = 0; rep < 3; rep++) {
            const uint32_t t = (uint32_t)ops[i].imm;
            if (t < c_s || t >= c_e) break;
            uint32_t a = next_real(t);
            if (a >= c_e) break;
            bool have_c = false; uint64_t c = 0; uint8_t R = 0xFFu; bool skip_mov = false;
            if ((ops[a].op == IR_MOV_RI64 || ops[a].op == IR_MOV_RI32) && !(ops[a].flags & 0x30u)) {
                have_c = true; skip_mov = true; R = ops[a].r1;
                c = (ops[a].op == IR_MOV_RI64) ? ops[a].imm : (uint64_t)(uint32_t)ops[a].imm;
                a = next_real(a + 1u);
                if (a >= c_e) break;
            } else if (ops[i].op == IR_JMP && !(ops[i].flags & 1u)) {
                // the constant comes from the op in front of the jump
                uint32_t pj = i; bool okp = false;
                while (pj-- > c_s) {
                    if (ops[pj].op == IR_NOP) { if (ops[pj].flags & 1u) break; continue; }
                    okp = true; break;
                }
                if (okp && (ops[pj].op == IR_MOV_RI64 || ops[pj].op == IR_MOV_RI32) && !(ops[pj].flags & 0x30u)) {
                    have_c = true; R = ops[pj].r1;
                    c = (ops[pj].op == IR_MOV_RI64) ? ops[pj].imm : (uint64_t)(uint32_t)ops[pj].imm;
                }
            }
            if (!have_c || R >= 16u) break;
            const IrOp tst = ops[a];
            if (tst.flags & 0x30u) break;
            uint8_t f;
            if ((tst.op == IR_TEST_RR64 || tst.op == IR_TEST_RR32) && tst.r1 == R && tst.r2 == R)
                f = o2_flags_and(c, c, tst.op == IR_TEST_RR64);
            else if ((tst.op == IR_CMP_RI64 || tst.op == IR_CMP_RI32) && tst.r1 == R)
                f = o2_flags_sub(c, tst.imm, tst.op == IR_CMP_RI64);
            else break;
            const uint32_t jc = next_real(a + 1u);
            if (jc >= c_e || ops[jc].op != IR_JCC || (ops[jc].flags & 0x30u)) break;
            const int tk = o2_eval_cc(f, ops[jc].r1);
            if (tk < 0) break;
            const uint32_t nt = tk ? (uint32_t)ops[jc].imm : (jc + 1u);
            if (nt >= n || nt == t) break;
            const uint32_t dead_need = O2_FLAGS | (skip_mov ? O2_G(R) : 0u);
            if (L[nt] & dead_need) break;
            ops[i].imm = (uint64_t)nt;
        }
    }
}

// ---- pass 9: unreachable code and if-conversion (one chunk; needs exact branch-target marks) ----
// Flag bit 3 on an op means: some jump reaches it from behind or from more than 8 ops before it.
//   * ops after an unconditional jump / return up to the next branch target can never run: removed;
//   * `jcc A; R=x; jmp B; A: R=y; B:`  ->  `T=y; R=x; cmovcc R,T`
//   * `jcc S; R=x; S:`                 ->  `T=x; cmov!cc R,T`   (also `add R,imm` through an LEA)
//     for register moves and non-zero constants, which neither fault nor touch EFLAGS.
// `nup` = registers whose upper half no op reads (a 32-bit add on one may leave garbage there).
__host__ __device__ inline uint32_t o2_ifconv_chunk(IrOp* ops, const uint32_t* L, uint32_t n,
                                                    uint32_t c_s, uint32_t c_e, uint32_t nup, uint32_t passes) {
    uint32_t nchg = 0u;
    bool reach = true;
    for (uint32_t i = c_s; i < c_e; i++) {
        const IrOp o = ops[i];
        if ((o.flags & 1u) || o.op == IR_CLABEL) reach = true;
        if (o.op == IR_NOP) continue;
        if (!reach) { ops[i].op = IR_NOP; continue; }
        if (o.op == IR_JMP && (o.flags & 0x30u) == 0u) {
            // a jump to the next real op does nothing
            const uint32_t t = (uint32_t)o.imm;
            if (t > i && t <= n && t - i <= 16u) {
                bool only_nops = true;
                for (uint32_t k = i + 1u; k < t; k++) if (ops[k].op != IR_NOP) { only_nops = false; break; }
                if (only_nops) { ops[i].op = IR_NOP; continue; }
            }
        }
        if (o2_du(o).prop & O2P_STOP) reach = false;
    }
    if (!(passes & 512u)) return 0u;
    auto next_real = [&](uint32_t from) -> uint32_t {
        uint32_t j = from;
        while (j < c_e && ops[j].op == IR_NOP) j++;
        return j;
    };
    // no jump lands on the dead slots strictly between a and b
    auto no_label = [&](uint32_t a, uint32_t b) -> bool {
        for (uint32_t k = a + 1u; k < b; k++) if (ops[k].flags & 1u) return false;
        return true;
    };
    // an arm: `R = value` without side effects on EFLAGS or memory; returns its source register (0xFF = none)
    auto arm_ok = [&](const IrOp& q, uint8_t& src) -> bool {
        if ((q.flags & 0x31u) != 0u || q.r1 >= 16u || q.r1 == RSP) return false;
        switch (q.op) {
            case IR_MOV_RR64: case IR_MOV_RR32: case IR_MOVSXD_RR:
            case IR_MOVZX_RR8: case IR_MOVZX_RR16: case IR_MOVSX_RR8: case IR_MOVSX_RR16:
                src = q.r2; return q.r2 != RSP;
            case IR_MOV_RI64: src = 0xFFu; return q.imm != 0ull;
            case IR_MOV_RI32: src = 0xFFu; return (uint32_t)q.imm != 0u;
            default: return false;
        }
    };
    auto pick_temp = [&](uint32_t dead_at, uint8_t x0, uint8_t x1, uint8_t x2) -> uint8_t {
        const uint8_t cand[8] = {R11, R10, R9, R8, RDI, RSI, RDX, RCX};
        const uint32_t lv = (dead_at < n) ? L[dead_at] : O2_ALL;
        for (int c = 0; c < 8; c++) {
            const uint8_t r = cand[c];
            if (!(lv & O2_G(r)) && r != x0 && r != x1 && r != x2) return r;
        }
        return 0xFFu;
    };
    for (uint32_t i = c_s; i < c_e; i++) {
        const IrOp jc = ops[i];
        if (jc.op != IR_JCC || (jc.flags & 0x30u)) continue;
        const uint32_t tA = (uint32_t)jc.imm;
        if (tA <= i || tA > c_e) continue;
        const uint32_t x1 = next_real(i + 1u);
        if (x1 >= c_e || x1 >= tA || !no_label(i, x1)) continue;
        const IrOp X = ops[x1];
        const uint32_t x2 = next_real(x1 + 1u);
        // ---- triangle: the arm is the only op before the branch target ----
        if (x2 >= tA) {
            if ((X.flags & 0x31u) != 0u) continue;
            uint8_t sx = 0xFFu;
            if (X.op == IR_MOV_RR64 && X.r1 < 16u && X.r1 != RSP && X.r2 != RSP) {
                ops[i].op = IR_NOP;
                ops[x1] = IrOp{IR_CMOV64, X.r1, X.r2, X.flags, 0u, (uint64_t)(jc.r1 ^ 1u)}; nchg++;
            } else if (arm_ok(X, sx)) {
                const uint8_t T = pick_temp(tA, X.r1, sx, 0xFFu);
                if (T == 0xFFu) continue;
                IrOp q = X; q.r1 = T; q.flags = (uint8_t)(jc.flags & 1u);
                ops[i] = q;
                ops[x1] = IrOp{IR_CMOV64, X.r1, T, 0, 0u, (uint64_t)(jc.r1 ^ 1u)}; nchg++;
            } else if ((X.op == IR_ADD_RI64 || X.op == IR_SUB_RI64 ||
                        ((X.op == IR_ADD_RI32 || X.op == IR_SUB_RI32) && (nup & O2_G(X.r1)))) &&
                       X.r1 != RSP && X.r1 != RBP && !(((tA < n) ? L[tA] : O2_ALL) & O2_FLAGS)) {
                const int64_t v = (int64_t)(int32_t)(int64_t)X.imm;
                const int64_t d = (X.op == IR_ADD_RI64 || X.op == IR_ADD_RI32) ? v : -v;
                const uint8_t T = pick_temp(tA, X.r1, 0xFFu, 0xFFu);
                if (T == 0xFFu || !o2_fits32(d)) continue;
                ops[i] = IrOp{IR_LEA, T, X.r1, (uint8_t)(jc.flags & 1u), 0u, (uint64_t)d};
                ops[x1] = IrOp{IR_CMOV64, X.r1, T, 0, 0u, (uint64_t)(jc.r1 ^ 1u)}; nchg++;
            }
            continue;
        }
        // ---- diamond ----
        if (x2 >= c_e || ops[x2].op != IR_JMP || (ops[x2].flags & 0x31u) != 0u || !no_label(x1, x2)) continue;
        const uint32_t a1 = next_real(x2 + 1u);
        if (a1 >= c_e || tA <= x2 || tA > a1) continue;
        const uint32_t tB = (uint32_t)ops[x2].imm;
        if (tB <= a1 || tB > c_e || next_real(a1 + 1u) < tB) continue;
        const IrOp A = ops[a1];
        uint8_t sx = 0xFFu, sa = 0xFFu;
        IrOp Aq = A; Aq.flags &= (uint8_t)~1u;   // A itself is the branch target
        if (!arm_ok(X, sx) || !arm_ok(Aq, sa) || X.r1 != A.r1) continue;
        // nothing else may jump to A: no far jump (bit 3), and no other near jump in the 8 ops before
        bool sole = (x2 >= c_s + 8u);
        for (uint32_t k = x2 + 1u; sole && k <= a1; k++) if (ops[k].flags & 8u) sole = false;
        for (uint32_t k = x2 - 8u; sole && k < a1; k++) {
            if (k == i || (ops[k].op != IR_JMP && ops[k].op != IR_JCC)) continue;
            const uint32_t tk = (uint32_t)ops[k].imm;
            if (tk > x2 && tk <= a1) sole = false;
        }
        if (!sole) continue;
        const uint8_t T = pick_temp(tB, X.r1, sx, sa);
        if (T == 0xFFu) continue;
        IrOp q = A; q.r1 = T; q.flags = (uint8_t)(jc.flags & 1u);
        ops[i] = q;                                  // T = value of the taken arm (reads the old R, if at all)
        ops[x2] = IrOp{IR_CMOV64, X.r1, T, 0, 0u, (uint64_t)jc.r1};
        ops[a1].op = IR_NOP; nchg++;
    }
    return nchg;
}

// Per-op liveness transfer function, cached once per round so the fixed-point sweeps do not
// re-run the o2_du() switch (32 lanes on 32 different op kinds take every arm of it one after
// the other). nx: bit 31 = control does not fall through; low 31 bits = 0 (no branch),
// target + 1, or O2_NX_OUT for a branch that leaves the function.
struct O2Pre { uint32_t use, def, nx; };
#define O2_NX_STOP 0x80000000u
#define O2_NX_OUT  0x7FFFFFFFu
__host__ __device__ __forceinline__ O2Pre o2_pre(const IrOp& o, const O2Du& du, uint32_t n) {
    uint32_t nx = (du.prop & O2P_STOP) ? O2_NX_STOP : 0u;
    if (du.prop & O2P_BRANCH) { const uint32_t t = (uint32_t)o.imm; nx |= (t < n) ? (t + 1u) : O2_NX_OUT; }
    return O2Pre{du.use, du.def, nx};
}

// ---- driver: 32 lanes, one function ----
// L: n words of scratch, P: n O2Pre records of scratch. Returns nothing; leaves ops untouched when the function is not eligible.
// passes: bit 0 push/pop, bit 1 copy propagation, bit 2 dead code, bit 3 jump-to-next,
//         bit 4 narrowing and in-place update, bit 5 loop inversion, bit 6 indexed addressing,
//         bit 7 XMM copy cleanup, bit 8 branch threading and unreachable code, bit 9 if-conversion,
//         bit 10 return-value registers from the function type, bit 11 rotates
// ret_use: registers a RET reads besides the preserved ones, with bit 16 set; 0 = unknown.
// The driver runs in two settings, selected by the sync policy SY:
//   O2SyncWarp  - the 32 lanes of one warp, lane = chunk number (opt2_warp)
//   O2SyncBlock - lane 0 of each of the 32 warps of one 1024-thread block, warp = chunk number
//                 (k_opt2_big). The passes branch on the op kind, so 32 lanes of one warp on 32
//                 different ops run one after the other; separate warps really run side by side.
// Both produce the same result: the chunk boundaries and the order of passes are identical.
struct O2SyncWarp {
    __device__ __forceinline__ void sync() { __syncwarp(); }
    // any() and or_all() are synchronisation points as well
    __device__ __forceinline__ bool any(bool x) { __syncwarp(); return __any_sync(0xFFFFFFFFu, x) != 0; }
    // OR of x over all chunks
    __device__ __forceinline__ uint32_t or_all(uint32_t x) {
        __syncwarp();
        for (int off = 16; off > 0; off >>= 1) x |= __shfl_xor_sync(0xFFFFFFFFu, x, off);
        return x;
    }
};
struct O2SyncBlock {
    uint32_t* f;      // six shared words, zero at entry: three flags for any(), three for or_all()
    uint32_t  k;      // number of any() calls so far (the same in every thread)
    bool      first;  // exactly one thread of the block has this set
    uint32_t  kg;     // number of or_all() calls so far (the same in every thread)
    __device__ __forceinline__ void sync() { __syncthreads(); }
    // Call k sets f[k % 3] before the barrier and reads it after; the flag for call k + 1 is cleared
    // before the barrier too, when nobody reads or sets it.
    __device__ __forceinline__ bool any(bool x) {
        const uint32_t a = k % 3u, b = (k + 1u) % 3u;
        if (first) f[b] = 0u;
        if (x) f[a] = 1u;
        __syncthreads();
        k++;
        return f[a] != 0u;
    }
    // The same scheme on its own three words (f[3..5]), with the values ORed together.
    __device__ __forceinline__ uint32_t or_all(uint32_t x) {
        uint32_t* g = f + 3;
        const uint32_t a = kg % 3u, b = (kg + 1u) % 3u;
        if (first) g[b] = 0u;
        if (x) atomicOr(g + a, x);
        __syncthreads();
        kg++;
        return g[a];
    }
};

// Marks op t as a branch target (flag bit 0; bit 3 as well when `far`). Jumps in different chunks
// may mark the same op with different bits in the same step, so the update of the flags byte
// (the top byte of the op's first word) has to be atomic. Nothing else writes ops during that step.
__device__ __forceinline__ void o2_mark_target(IrOp* ops, uint32_t t, bool far) {
    atomicOr((uint32_t*)(void*)&ops[t], (far ? 9u : 1u) << 24);
}

template <class SY>
__device__ inline void opt2_run(SY& sy, uint32_t lane, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ L,
                                O2Pre* __restrict__ P, uint32_t passes, uint32_t ret_use) {
    if (n < 8u || L == nullptr) return;
    // Small functions stay on few lanes: PUSH..POP regions and basic blocks must not straddle chunks.
    const uint32_t chunk = (((n + 31u) >> 5) < 192u) ? 192u : ((n + 31u) >> 5);
    const uint32_t c_s = (lane * chunk < n) ? lane * chunk : n;
    const uint32_t c_e = (c_s + chunk < n) ? (c_s + chunk) : n;

    // 0. eligibility + clear
    uint32_t my_bail = 0u;
    for (uint32_t i = c_s; i < c_e; i++) {
        if (ops[i].op == IR_RET && (ret_use & O2_FLAGS) && (passes & 1024u)) ops[i].aux = ret_use;
        O2Du du = o2_du(ops[i]);
        if (du.prop & O2P_BAIL) my_bail = 1u;
        if (du.prop & O2P_CALL) { ops[i].aux = o2_call_arg_regs(ops, i) | O2_FLAGS; du = o2_du(ops[i]); }
        // (after aux is final: the cached transfer function of a CALL / RET depends on it)
        P[i] = o2_pre(ops[i], du, n);
        L[i] = 0u;
    }
    if (sy.any(my_bail != 0u)) return;

    for (int round = 0; round < 4; round++) {
        // 1. liveness: Jacobi over chunks. L only grows, so racy reads of other chunks are safe;
        //    the result is exact once a whole sweep changes nothing.
        if (round > 0) {
            for (uint32_t i = c_s; i < c_e; i++) { P[i] = o2_pre(ops[i], o2_du(ops[i]), n); L[i] = 0u; }
            sy.sync();
        }
        bool again = true;
        uint32_t iters = 0u;
        while (again && iters < 200u) {
            uint32_t my_ch = 0u;
            uint32_t nxt = (c_e < n) ? L[c_e] : O2_ALL;   // live-in of the op after i
            for (uint32_t i = c_e; i-- > c_s;) {
                const O2Pre p = P[i];
                uint32_t out = (p.nx & O2_NX_STOP) ? 0u : nxt;
                const uint32_t bt = p.nx & O2_NX_OUT;
                if (bt) out |= (bt == O2_NX_OUT) ? O2_ALL : L[bt - 1u];
                nxt = p.use | (out & ~p.def);
                if (nxt != L[i]) { L[i] = nxt; my_ch = 1u; }
            }
            again = sy.any(my_ch != 0u);
            iters++;
        }
        if (again) return;   // did not converge: leave the function as it is (everything so far is sound)

        if (round <= 1) {
            if (passes & 1u) o2_pushpop_chunk(ops, L, n, c_s, c_e);
            sy.sync();
            if (passes & 2u) o2_values_chunk(ops, L, n, c_s, c_e, passes);
            sy.sync();
        }
        if (round == 0) {
            if (passes & 2u) {
                if (passes & 256u) { o2_thread_chunk(ops, L, n, c_s, c_e); sy.sync(); }
                // Constant-folded and threaded branches leave stale branch-target marks: rebuild them
                // (bit 0 = target, bit 3 = reached by a jump from behind or from more than 8 ops before)
                // and run the value pass again so knowledge is no longer dropped at labels nobody jumps to.
                for (uint32_t i = c_s; i < c_e; i++) ops[i].flags &= (uint8_t)~9u;
                sy.sync();
                for (uint32_t i = c_s; i < c_e; i++) {
                    if (ops[i].op == IR_JMP || ops[i].op == IR_JCC) {
                        const uint32_t t = (uint32_t)ops[i].imm;
                        if (t < n) o2_mark_target(ops, t, !(t > i && t - i <= 8u));
                    }
                }
                sy.sync();
                if (passes & 256u) {
                    uint32_t my_up = 0u;
                    for (uint32_t i = c_s; i < c_e; i++) {
                        const uint8_t op = ops[i].op;
                        if (op == IR_NOP || op == IR_RET || op == IR_LEAVE || op == IR_PROLOGUE_SUB_RSP) continue;
                        my_up |= o2_upper_use(ops[i], 0xFFFFu, true);
                    }
                    my_up = sy.or_all(my_up);
                    o2_ifconv_chunk(ops, L, n, c_s, c_e, O2_CALLEE_SAVED & ~my_up, passes);
                    sy.sync();
                }
                o2_values_chunk(ops, L, n, c_s, c_e, passes);
                sy.sync();
            }
            continue;        // liveness is stale now: recompute before the next step
        }
        uint32_t rem = (passes & 4u) ? o2_dce_chunk(ops, L, n, c_s, c_e) : 0u;
        sy.sync();
        // (after dead code is gone, so that related ops are adjacent)
        if (passes & (16u | 256u)) {
            // Registers whose upper half no op reads (flow-insensitive; only callee-saved ones matter:
            // a promoted 32-bit local is only ever read through 32-bit moves and extensions).
            uint32_t my_up = 0u;
            for (uint32_t i = c_s; i < c_e; i++) {
                const uint8_t op = ops[i].op;
                if (op == IR_NOP || op == IR_RET || op == IR_LEAVE || op == IR_PROLOGUE_SUB_RSP) continue;
                my_up |= o2_upper_use(ops[i], 0xFFFFu, true);
            }
            my_up = sy.or_all(my_up);
            const uint32_t nup = O2_CALLEE_SAVED & ~my_up;
            if (passes & 256u) {
                // Marks left behind by deleted jumps would hide most patterns: rebuild them first.
                for (uint32_t i = c_s; i < c_e; i++) ops[i].flags &= (uint8_t)~9u;
                sy.sync();
                for (uint32_t i = c_s; i < c_e; i++) {
                    if (ops[i].op == IR_JMP || ops[i].op == IR_JCC) {
                        const uint32_t t = (uint32_t)ops[i].imm;
                        if (t < n) o2_mark_target(ops, t, !(t > i && t - i <= 8u));
                    }
                }
                sy.sync();
                rem += o2_ifconv_chunk(ops, L, n, c_s, c_e, nup, passes);
            }
            if (passes & 16u) rem += o2_narrow_chunk(ops, L, n, c_s, c_e, nup, passes);
            sy.sync();
        }
        if (round >= 2 && !sy.any(rem != 0u)) break;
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
        if (sy.any(my_inv != 0u)) {
            // the new branches need their target marks (the host assembler path prints labels from them)
            for (uint32_t i = c_s; i < c_e; i++) ops[i].flags &= (uint8_t)~9u;
            sy.sync();
            for (uint32_t i = c_s; i < c_e; i++) {
                if (ops[i].op == IR_JMP || ops[i].op == IR_JCC) {
                    const uint32_t t = (uint32_t)ops[i].imm;
                    if (t < n) o2_mark_target(ops, t, false);
                }
            }
            sy.sync();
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
    sy.sync();
}

__device__ inline void opt2_warp(uint32_t lane, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ L,
                                 O2Pre* __restrict__ P, uint32_t passes, uint32_t ret_use = 0u) {
    O2SyncWarp sy;
    opt2_run(sy, lane, ops, n, L, P, passes, ret_use);
}

// Control words shared by the opt2 kernels (see k_opt2_measure and k_arch_d_opt_regalloc).
#define O2C_MAX_LEN  0u   // longest function of the batch, in IR ops
#define O2C_SUM_LEN  1u   // IR ops of all functions together: the size of the O2Pre buffer
#define O2C_PRE_BUMP 2u   // O2Pre records handed out so far
#define O2C_BIG_CNT  3u   // functions set aside for k_opt2_big (may exceed O2_BIG_CAP)
#define O2C_LIST     4u   // {ir_off, ir_len, pre_off, ret_use} of each function set aside
#define O2C_ENT      4u   // words per list entry

#define O2_BIG_THREADS 1024
#define O2_BIG_MIN 2048u         // never set aside a function shorter than this
#define O2_BIG_CAP 256u          // room in the list; functions beyond it stay in the main kernel
#define O2_BIG_BATCH_DIV 3480u   // set aside only if the longest function has >= (reserved IR ops) / this
// One block per function set aside as too long for one warp, one warp per chunk.
__global__ void k_opt2_big(const uint32_t* __restrict__ d_list, IrOp* __restrict__ d_ir_arena,
                           uint32_t* __restrict__ d_opt2_scratch, O2Pre* __restrict__ d_opt2_pre, uint32_t passes) {
    __shared__ uint32_t s_f[6];
    if (threadIdx.x & 31u) return;
    const uint32_t* e = d_list + O2C_ENT * blockIdx.x;
    const uint32_t off = e[0], len = e[1], pre_off = e[2], ret_use = e[3];
    if (threadIdx.x == 0u) { for (int i = 0; i < 6; i++) s_f[i] = 0u; }
    __syncthreads();
    O2SyncBlock sy{s_f, 0u, threadIdx.x == 0u, 0u};
    opt2_run(sy, threadIdx.x >> 5, d_ir_arena + off, len, d_opt2_scratch + off, d_opt2_pre + pre_off, passes, ret_use);
}
