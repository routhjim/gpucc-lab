#pragma once
// ============================================================
// Floating-point constants, signs and zero without general registers (O2_SW_FPCONST; GPUCC_FPCONST=0 switches it off). docs/common-gaps.md.
// Included by gpu_ir_opt2.cuh; opt2_tail calls o2w_stage behind late folding.
//
// The code generator makes a constant in a general register and moves it over:
//     movabs $c,G ; movq G,X                       ->   movsd c(%rip),X
//     xor G,G ; movq G,X                           ->   pxor X,X
//     movsd c(%rip),X ; mulsd X,D   (X dead)       ->   mulsd c(%rip),D            (add, sub, div, ucomis; both precisions)
//     ... ; pxor X,D   with c = the sign bit       ->   xorps c(%rip),D
//     movq S,G ; shl $1,G ; shr $1,G ; movq G,X    ->   movaps S,X ; andps c(%rip),X         (fabs; and $0x7fffffff for float)
// On Zen 4 `movq G,X` is two operations with a latency of 4, a load is one (Agner Fog's instruction tables).
//
// IR_FPC carries the constant; the lowering puts the constants behind the function (gpu_ir.cuh, fpc_pool).
//
// Everything happens in straight code within a chunk, on liveness computed here: between the two ops of a pattern there is no label, branch, call or op the
// optimizer does not know, and nothing that reads or writes the register in question. L stays an upper bound while the stage works: it only takes reads away, and
// where a register lives shorter afterwards nothing relies on it.
// Functions with inline assembly are left alone: an asm may name a register the ops do not.
// ============================================================
#define O2W_FAR 24u   // how many ops the two halves of a pattern may lie apart

__host__ __device__ __forceinline__ bool o2w_skip(const IrOp& o) { return o.op == IR_NOP || o.op == IR_FRAME_KILL; }
__host__ __device__ __forceinline__ bool o2w_wall(const IrOp& o, const O2Du& d) { return o.op == IR_CLABEL || (d.prop & (O2P_BAIL | O2P_STOP | O2P_BRANCH | O2P_CALL)) != 0u; }

// The op in front of `i` that touches the registers x (0xFFFFFFFF: none in reach).
__device__ __noinline__ uint32_t o2w_back(const IrOp* ops, uint32_t c_s, uint32_t i, uint32_t x) {
    for (uint32_t k = i, c = 0u; k > c_s && c < O2W_FAR;) {
        if (ops[k].flags & 1u) break;
        k--;
        if (o2w_skip(ops[k])) continue;
        c++;
        const O2Du d = o2_du(ops[k]);
        if (o2w_wall(ops[k], d)) break;
        if ((d.use | d.def) & x) return k;
    }
    return 0xFFFFFFFFu;
}
// The op behind `i` that touches them.
__device__ __noinline__ uint32_t o2w_next(const IrOp* ops, uint32_t c_e, uint32_t i, uint32_t x) {
    for (uint32_t k = i + 1u, c = 0u; k < c_e && c < O2W_FAR; k++) {
        if (ops[k].flags & 1u) break;
        if (o2w_skip(ops[k])) continue;
        c++;
        const O2Du d = o2_du(ops[k]);
        if ((d.use | d.def) & x) return o2w_wall(ops[k], d) ? 0xFFFFFFFFu : k;
        if (o2w_wall(ops[k], d)) break;
    }
    return 0xFFFFFFFFu;
}
__host__ __device__ __forceinline__ void o2w_set(IrOp& o, uint8_t op, uint8_t r1, uint8_t r2, uint64_t imm) { const uint8_t f = (uint8_t)(o.flags & 9u); o = IrOp{op, r1, r2, f, 0u, imm}; }

// A move from general register G to an XMM register, at op i.
__device__ __noinline__ void o2w_move(IrOp* ops, const uint32_t* L, uint32_t n, uint32_t c_s, uint32_t i) {
    const IrOp o = ops[i];
    const bool dbl = o.op == IR_MOVQ_XR;
    const uint8_t X = o.r1, G = o.r2;
    if (X >= 14u || G >= 16u || G == RSP || G == RBP) return;
    const uint32_t g = O2_G(G), after = (i + 1u < n) ? L[i + 1u] : O2_ALL;
    const bool dead = !(after & g);
    const uint32_t k = o2w_back(ops, c_s, i, g);
    if (k == 0xFFFFFFFFu) return;
    const IrOp q = ops[k];
    uint64_t v = 0ull;
    bool known = false;
    if (q.r1 == G && q.op == IR_MOV_RI64) { v = q.imm; known = true; }
    else if (q.r1 == G && q.op == IR_MOV_RI32) { v = (uint64_t)(uint32_t)q.imm; known = true; }
    else if (q.r1 == G && q.r2 == G && (q.op == IR_XOR_RR32 || q.op == IR_XOR_RR64)) known = true;
    if (known) {
        if (!dbl) v &= 0xFFFFFFFFull;
        if (v == 0ull) o2w_set(ops[i], IR_PXOR_XX, X, X, 0ull); else o2w_set(ops[i], IR_FPC, X, dbl ? FPC_MOVSD : FPC_MOVSS, v);
        // (`xor` also writes the flags: it stays if somebody reads them)
        if (dead && !((q.op == IR_XOR_RR32 || q.op == IR_XOR_RR64) && (L[k + 1u] & O2_FLAGS))) o2w_set(ops[k], IR_NOP, 0, 0, 0ull);
        return;
    }
    if (!dead) return;
    // ---- fabs ----
    uint32_t a = k, b = 0xFFFFFFFFu;
    if (dbl) {
        if (q.op != IR_SHR_I64 || q.r1 != G || q.r2 != 1u) return;
        b = o2w_back(ops, c_s, k, g);
        if (b == 0xFFFFFFFFu || ops[b].op != IR_SHL_I64 || ops[b].r1 != G || ops[b].r2 != 1u) return;
        a = o2w_back(ops, c_s, b, g);
        if (a == 0xFFFFFFFFu || ops[a].op != IR_MOVQ_RX || ops[a].r1 != G) return;
    } else {
        if (q.op != IR_AND_RI32 || q.r1 != G || (uint32_t)q.imm != 0x7FFFFFFFu) return;
        a = o2w_back(ops, c_s, k, g);
        if (a == 0xFFFFFFFFu || ops[a].op != IR_MOVD_RX || ops[a].r1 != G) return;
    }
    const uint8_t from = ops[a].r2;
    if (from >= 14u) return;
    if ((L[k + 1u] & O2_FLAGS) || (b != 0xFFFFFFFFu && (L[b + 1u] & O2_FLAGS))) return;       // (the shifts and the `and` write them)
    // the copy takes the place of the first move, so X must be free from there on
    if (from != X && o2w_back(ops, a, i, o2_x(X)) != 0xFFFFFFFFu) return;
    if (from != X && a + 1u < n && (L[a + 1u] & o2_x(X)) != 0u) return;
    if (from == X && o2w_back(ops, a + 1u, i, o2_x(X)) != 0xFFFFFFFFu) return;
    if (from == X) o2w_set(ops[a], IR_NOP, 0, 0, 0ull); else o2w_set(ops[a], IR_MOVAPS_XX, X, from, 0ull);
    if (b != 0xFFFFFFFFu) o2w_set(ops[b], IR_NOP, 0, 0, 0ull);
    o2w_set(ops[k], IR_NOP, 0, 0, 0ull);
    o2w_set(ops[i], IR_FPC, X, FPC_ANDPS, dbl ? 0x7FFFFFFFFFFFFFFFull : 0x7FFFFFFFull);
}
// A constant loaded at op i, whose only reader can take it from memory.
__device__ __noinline__ void o2w_fold(IrOp* ops, const uint32_t* L, uint32_t n, uint32_t c_e, uint32_t i) {
    const IrOp o = ops[i];
    const bool dbl = o.r2 == FPC_MOVSD;
    const uint32_t x = o2_x(o.r1), j = o2w_next(ops, c_e, i, x);
    if (j == 0xFFFFFFFFu) return;
    const IrOp q = ops[j];
    if (q.r2 != o.r1 || q.r1 == o.r1 || q.r1 >= 16u || ((j + 1u < n ? L[j + 1u] : O2_ALL) & x)) return;
    uint8_t k;
    switch (q.op) {
        case IR_ADDSD: k = FPC_ADDSD; break; case IR_SUBSD: k = FPC_SUBSD; break; case IR_MULSD: k = FPC_MULSD; break; case IR_DIVSD: k = FPC_DIVSD; break;
        case IR_ADDSS: k = FPC_ADDSS; break; case IR_SUBSS: k = FPC_SUBSS; break; case IR_MULSS: k = FPC_MULSS; break; case IR_DIVSS: k = FPC_DIVSS; break;
        case IR_UCOMISD: k = FPC_UCOMISD; break; case IR_UCOMISS: k = FPC_UCOMISS; break;
        case IR_PXOR_XX: k = FPC_XORPS; break;
        default: return;
    }
    if (k != FPC_XORPS && (k <= FPC_UCOMISD) != dbl) return;
    if (q.flags & 0x30u) return;
    o2w_set(ops[j], IR_FPC, q.r1, k, o.imm);
    o2w_set(ops[i], IR_NOP, 0, 0, 0ull);
}
template <class SY>
__device__ __noinline__ void o2w_stage(SY& sy, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ L, O2Pre* __restrict__ P, uint32_t c_s, uint32_t c_e) {
    uint32_t my_any = 0u, my_asm = 0u;
    for (uint32_t i = c_s; i < c_e; i++) {
        if (ops[i].op == IR_MOVQ_XR || ops[i].op == IR_MOVD_XR) my_any = 1u;
        if (ops[i].op == IR_INLINE_ASM || ops[i].op == IR_RAW_BYTES || ops[i].op == IR_ASM_BARRIER) my_asm = 1u;
    }
    if (!sy.any(my_any != 0u) || sy.any(my_asm != 0u)) return;
    o2l_marks(sy, ops, n, c_s, c_e);
    if (!o2k_liveness(sy, ops, n, L, P, c_s, c_e)) return;
    for (uint32_t i = c_s; i < c_e; i++) if (ops[i].op == IR_MOVQ_XR || ops[i].op == IR_MOVD_XR) o2w_move(ops, L, n, c_s, i);
    sy.sync();
    for (uint32_t i = c_s; i < c_e; i++) if (ops[i].op == IR_FPC && (ops[i].r2 == FPC_MOVSD || ops[i].r2 == FPC_MOVSS)) o2w_fold(ops, L, n, c_e, i);
    sy.sync();
}
