#pragma once
// ============================================================
// Fused multiply-add on double / float (O2_SW_FMA, O2_SW_CONTRACT). docs/target.md, "Fused multiply-add".
// Included by gpu_ir_opt2.cuh; opt2_tail calls o2y_stage behind the floating-point constants. Needs FMA in the target.
//
// 1. Always: the operands of an operation that is fused already (the code generator makes one of fma() and fmaf()).
//        xorps sign,X ; vfmadd231sd D,X,B     ->   vfnmadd231sd D,X,B       (either factor, or the sum's other operand)
//        movaps X,R   ; vfmadd231sd D,X,B     ->   vfmadd231sd D,R,B
//        movsd X,[m]  ; vfmadd231sd D,X,B     ->   vfmadd231sd D,B,[m]      (and a constant behind the function)
//        movaps X,D ; movaps D,C ; vfmadd231sd D,X,B   ->   vfmadd213sd D,B,C      (also with D loaded, or a constant)
//    The value is the same to the last bit: a negation only changes the sign of an operand.
// 2. With O2_SW_CONTRACT: a product used once, by an addition or a subtraction.
//        mulsd P,B ; addsd S,P   (P dead)     ->   vfmadd231sd S,P,B
//        mulsd P,B ; addsd P,C                ->   vfmadd213sd P,B,C        (subsd: vfnmadd231, vfmsub213)
//    One rounding instead of two: the last digits change, hence only when asked for.
//
// Latency on Zen 4, measured: add 3 cycles, fused 4, multiply and add one after the other 6. So fusing makes `s = s * x + c` faster
// by a third, and `s += a * b` slower by a third when the loop does little else, because there only the addition is in the chain.
// That one stays apart (o2y_chain).
//
// What is moved down to the second op of a pattern must mean the same there: no write to its registers in between, and to memory
// if it reads any. L is kept an upper bound: what is read later now is added to it.
// ============================================================
#define O2Y_MAX  12u    // fused per chunk and round
#define O2Y_SPAN 256u   // longest way to the end of the loop, in IR ops
struct O2YFix { uint32_t i, j, live; IrOp nw; };

__host__ __device__ __forceinline__ bool o2y_plain(const IrOp& q) { return (q.flags & IR_FL_PLAIN) != 0u && (q.flags & 0x30u) == 0u; }
// The memory operand of load (or combined op) q as one of a VEX op: the bits for aux.
__host__ __device__ __forceinline__ uint32_t o2y_mem(const IrOp& q) {
    return VX_MEM | (ir_has_idx(q) ? VX_IDX | ((uint32_t)ir_idx_reg(q) << 24) | ((uint32_t)ir_idx_scale(q) << 29) : 0u);
}
__host__ __device__ __forceinline__ uint32_t o2y_mregs(const IrOp& q) { return O2_G(q.r2) | (ir_has_idx(q) ? O2_G(ir_idx_reg(q)) : 0u); }
// Nothing between i and j writes the registers r, or (mem) memory.
__device__ __noinline__ bool o2y_still(const IrOp* ops, uint32_t i, uint32_t j, uint32_t r, bool mem) {
    for (uint32_t k = i + 1u; k < j; k++) {
        if (o2w_skip(ops[k])) continue;
        const O2Du d = o2_du(ops[k]);
        int32_t a = 0, b = 0;
        if ((d.def & r) || (mem && o2k_mem_write(ops[k], d, a, b) != 0)) return false;
    }
    return true;
}
// Is the addition at j, into register C, the chain that decides how long its loop takes? C comes round from the iteration before, and
// the loop has too few other ops to fill the cycles of the longer latency (about 5 ops a cycle). With `from`, C was read from that
// operand, and the chain goes through memory: the same place is written behind j (about 12 cycles a round, not 4).
__device__ __noinline__ bool o2y_chain(const IrOp* ops, uint32_t n, uint32_t j, uint8_t C, const IrOp* from) {
    uint32_t e = j + 1u, h = n;
    for (; e < n && e - j < O2Y_SPAN; e++) {
        if (ops[e].op == IR_RET) return false;
        if ((ops[e].op == IR_JMP || ops[e].op == IR_JCC) && (uint32_t)ops[e].imm <= j) { h = (uint32_t)ops[e].imm; break; }
    }
    if (h == n || j - h > O2Y_SPAN) return false;
    if (from != nullptr) {
        uint32_t m = 0u, def = 0u; bool back = false;
        for (uint32_t x = h; x <= e; x++) {
            if (o2w_skip(ops[x])) continue;
            const IrOp q = ops[x]; const O2Du d = o2_du(q);
            if (d.prop & O2P_CALL) return false;
            m++; def |= d.def;
            if (x > j && (q.op == IR_MOVSD_MX || q.op == IR_MOVSS_MX) && q.r1 == from->r2 && (uint32_t)q.imm == (uint32_t)from->imm &&
                ir_has_idx(q) == ir_has_idx(*from) && (!ir_has_idx(q) || q.aux == from->aux)) back = true;
        }
        return back && !(def & o2y_mregs(*from)) && m < 60u;
    }
    uint32_t m = 0u, adds = 0u; bool again = false;
    for (uint32_t x = h; x <= e; x++) {
        if (o2w_skip(ops[x])) continue;
        const O2Du d = o2_du(ops[x]);
        if (d.prop & O2P_CALL) return false;
        m++;
        if (!(d.def & o2_x(C))) continue;
        if (!(d.use & o2_x(C)) && ops[x].op != IR_MOVAPS_XX) { if (x < j) return false; continue; }     // a new sum in every iteration
        adds++; again = true;
    }
    return again && m < 20u * adds;
}
// The addition or subtraction at j: is one of its operands a product made for it alone?
__device__ __noinline__ bool o2y_match(const IrOp* ops, const uint32_t* L, uint32_t n, uint32_t c_s, uint32_t j, O2YFix& fx) {
    const IrOp o = ops[j];
    bool dbl, sub, cmem = false, ccon = false;
    switch (o.op) {
        case IR_ADDSD: dbl = true; sub = false; break;
        case IR_SUBSD: dbl = true; sub = true; break;
        case IR_ADDSS: dbl = false; sub = false; break;
        case IR_SUBSS: dbl = false; sub = true; break;
        case IR_ADDSD_XM: dbl = true; sub = false; cmem = true; break;
        case IR_SUBSD_XM: dbl = true; sub = true; cmem = true; break;
        case IR_ADDSS_XM: dbl = false; sub = false; cmem = true; break;
        case IR_SUBSS_XM: dbl = false; sub = true; cmem = true; break;
        case IR_FPC:
            if (o.r2 != FPC_ADDSD && o.r2 != FPC_SUBSD && o.r2 != FPC_ADDSS && o.r2 != FPC_SUBSS) return false;
            dbl = o.r2 <= FPC_UCOMISD; sub = o.r2 == FPC_SUBSD || o.r2 == FPC_SUBSS; ccon = true; break;
        default: return false;
    }
    if (o.r1 >= 14u || (o.flags & 0x30u) || (cmem && !o2y_plain(o)) || (!cmem && !ccon && (o.r2 >= 14u || o.r2 == o.r1))) return false;
    const bool creg = !cmem && !ccon;
    const uint32_t after = (j + 1u < n) ? L[j + 1u] : O2_ALL;
    for (uint32_t side = 0u; side < (creg ? 2u : 1u); side++) {
        const uint8_t P = side ? o.r1 : (creg ? o.r2 : o.r1), C = side ? o.r2 : o.r1;      // side 0 of two registers: S += P
        const bool into_c = creg && side == 0u;
        if (into_c && (after & o2_x(P))) continue;
        const uint32_t i = o2w_back(ops, c_s, j, o2_x(P));
        if (i == 0xFFFFFFFFu) continue;
        const IrOp q = ops[i];
        const bool bmem = q.op == (dbl ? IR_MULSD_XM : IR_MULSS_XM), bcon = q.op == IR_FPC && q.r2 == (dbl ? FPC_MULSD : FPC_MULSS);
        if (!(bmem || bcon || q.op == (dbl ? IR_MULSD : IR_MULSS)) || q.r1 != P || (q.flags & 0x30u) || (bmem && !o2y_plain(q))) continue;
        const bool breg = !bmem && !bcon;
        if (breg && q.r2 >= 14u) continue;
        if (!creg && !breg) continue;                                            // (one operand in memory, no more)
        const uint32_t rb = breg ? o2_x(q.r2) : bmem ? o2y_mregs(q) : 0u;
        if (!o2y_still(ops, i, j, rb, bmem)) continue;
        if (creg && o2y_chain(ops, n, j, C, nullptr)) continue;
        const uint32_t lc = creg ? o2w_back(ops, c_s, j, o2_x(C)) : 0xFFFFFFFFu;
        const IrOp* from = cmem ? &ops[j] : lc != 0xFFFFFFFFu && ops[lc].op == (dbl ? IR_MOVSD_XM : IR_MOVSS_XM) && ops[lc].r1 == C ? &ops[lc] : nullptr;
        if (from != nullptr && o2y_chain(ops, n, j, C, from)) continue;
        // ---- the new op ----
        uint32_t order; uint8_t d = P, s1, s2 = 0u; bool neg = false, sb = false;
        if (into_c) { order = 2u; d = C; s1 = P; if (breg) s2 = q.r2; neg = sub; }               // C +- P * B
        else if (!breg) { order = 0u; s1 = C; sb = sub; }                                         // P * mem +- C
        else { order = 1u; s1 = q.r2; if (creg) s2 = C; sb = sub; }                               // B * P +- C
        const uint32_t in = vec_fma(order, neg, sb, true, dbl), aux = vec_mk_aux(in, 0u, s1, s2, 0u, false);
        const uint8_t fl = (uint8_t)(o.flags & 9u);
        const IrOp& m = bmem ? q : o;
        if (bcon || ccon) fx.nw = IrOp{IR_FPC, d, (uint8_t)(dbl ? FPC_FMASD : FPC_FMASS), fl, aux, bcon ? q.imm : o.imm};
        else if (bmem || cmem) fx.nw = IrOp{IR_VEX, d, m.r2, fl, aux | o2y_mem(m), (uint64_t)(int64_t)(int32_t)(uint32_t)m.imm};
        else fx.nw = IrOp{IR_VEX, d, 0, fl, aux, 0ull};
        fx.i = i; fx.j = j; fx.live = rb | o2_x(P);
        return true;
    }
    return false;
}
// vfmadd231sd D,X,B at j where D was filled for it and X is a copy of what D held before: D stays as the factor.
__device__ __noinline__ bool o2y_turn(IrOp* ops, uint32_t* L, uint32_t n, uint32_t c_s, uint32_t j) {
    const IrOp o = ops[j];
    const bool mem = o.op == IR_FPC || (o.aux & VX_MEM) != 0u;
    const uint32_t kind = VX_AUX_INSN(o.aux) - (uint32_t)VI_VFMADD132PS;
    const uint8_t d = o.r1, s1 = (uint8_t)VX_AUX_S1(o.aux), s2 = mem ? s1 : (uint8_t)VX_AUX_S2(o.aux);
    if ((kind >> 4) != 2u || d >= 14u || s1 >= 14u || s2 >= 14u || s1 == d || s2 == d) return false;
    const bool neg = (kind & 8u) != 0u, sub = (kind & 4u) != 0u, dbl = (kind & 1u) != 0u;
    const uint32_t k = o2w_back(ops, c_s, j, o2_x(d)), after = (j + 1u < n) ? L[j + 1u] : O2_ALL;
    if (k == 0xFFFFFFFFu || ops[k].r1 != d) return false;
    const IrOp q = ops[k];
    const bool cp = q.op == IR_MOVAPS_XX && q.r2 < 14u && q.r2 != d;
    const bool ld = !mem && q.op == (dbl ? IR_MOVSD_XM : IR_MOVSS_XM) && o2y_plain(q), con = !mem && q.op == IR_FPC && q.r2 == (dbl ? FPC_MOVSD : FPC_MOVSS);
    const uint32_t rc = cp ? o2_x(q.r2) : ld ? o2y_mregs(q) : 0u;
    if (!(cp || ld || con) || !o2y_still(ops, k, j, rc, ld)) return false;
    for (uint32_t w = 0u; w < (s1 == s2 ? 1u : 2u); w++) {
        const uint8_t X = w ? s2 : s1; uint8_t B = w ? s1 : s2;
        if (after & o2_x(X)) continue;
        const uint32_t t0 = o2w_back(ops, c_s, j, o2_x(X));
        if (t0 == 0xFFFFFFFFu || t0 >= k || ops[t0].op != IR_MOVAPS_XX || ops[t0].r1 != X || ops[t0].r2 != d || o2w_back(ops, c_s, k, o2_x(d)) != t0) continue;
        if (B == X) B = d;
        const uint8_t fl = o.flags;
        if (mem) ops[j].aux = (o.aux & ~0xFFFu) | vec_fma(0u, neg, sub, true, dbl) | ((uint32_t)q.r2 << 8);                       // d * mem + C
        else {
            const uint32_t aux = vec_mk_aux(vec_fma(1u, neg, sub, true, dbl), 0u, B, cp ? q.r2 : 0u, 0u, false);                // B * d + C
            ops[j] = con ? IrOp{IR_FPC, d, (uint8_t)(dbl ? FPC_FMASD : FPC_FMASS), fl, aux, q.imm}
                   : ld ? IrOp{IR_VEX, d, q.r2, fl, aux | o2y_mem(q), (uint64_t)(int64_t)(int32_t)(uint32_t)q.imm} : IrOp{IR_VEX, d, 0, fl, aux, 0ull};
        }
        for (uint32_t t = t0 + 1u; t <= j; t++) L[t] |= o2_x(d) | (t > k ? rc : 0u);
        o2w_set(ops[t0], IR_NOP, 0, 0, 0ull); o2w_set(ops[k], IR_NOP, 0, 0, 0ull);
        return true;
    }
    return false;
}
// The operands of the fused operation at j.
__device__ __noinline__ void o2y_operands(IrOp* ops, uint32_t* L, uint32_t n, uint32_t c_s, uint32_t j) {
    for (uint32_t step = 0u; step < 8u; step++) {
        if (o2y_turn(ops, L, n, c_s, j)) continue;
        const IrOp o = ops[j];
        const bool con = o.op == IR_FPC, mem = con || (o.aux & VX_MEM) != 0u;
        const uint32_t k0 = VX_AUX_INSN(o.aux) - (uint32_t)VI_VFMADD132PS;
        uint32_t order = k0 >> 4; bool neg = (k0 & 8u) != 0u, sub = (k0 & 4u) != 0u; const bool dbl = (k0 & 1u) != 0u;
        const uint8_t d = o.r1; uint8_t s1 = (uint8_t)VX_AUX_S1(o.aux), s2 = (uint8_t)VX_AUX_S2(o.aux);
        if (d >= 14u || s1 >= 14u || (!mem && s2 >= 14u)) return;
        const uint32_t after = (j + 1u < n) ? L[j + 1u] : O2_ALL;
        bool done = false;
        for (uint32_t w = 0u; w < (mem ? 2u : 3u) && !done; w++) {
            const uint8_t X = w == 0u ? s1 : w == 1u ? d : s2;
            const uint32_t x = o2_x(X);
            if ((w != 1u && (after & x) && X != d) || (w == 0u ? (X == d || (!mem && X == s2)) : w == 1u ? (X == s1 || (!mem && X == s2)) : (X == d || X == s1))) continue;
            const uint32_t k = o2w_back(ops, c_s, j, x);
            if (k == 0xFFFFFFFFu || ops[k].r1 != X) continue;
            const IrOp q = ops[k];
            const bool addend = order == 0u ? w == 0u : order == 1u ? w == 2u : w == 1u;
            auto put = [&](uint32_t aux) { ops[j].aux = aux; };
            if (q.op == IR_FPC && q.r2 == FPC_XORPS && q.imm == (dbl ? 0x8000000000000000ull : 0x80000000ull)) {     // ---- a sign
                if (addend) sub = !sub; else neg = !neg;
                put((o.aux & ~0xFFu) | vec_fma(order, neg, sub, true, dbl));
                o2w_set(ops[k], IR_NOP, 0, 0, 0ull); done = true;
            } else if (w != 1u && q.op == IR_MOVAPS_XX && q.r2 < 14u && q.r2 != X && o2y_still(ops, k, j, o2_x(q.r2), false)) {       // ---- a copy
                put(w == 0u ? (o.aux & ~0xF00u) | ((uint32_t)q.r2 << 8) : (o.aux & ~(15u << 24)) | ((uint32_t)q.r2 << 24));
                for (uint32_t t = k + 1u; t <= j; t++) L[t] |= o2_x(q.r2);
                o2w_set(ops[k], IR_NOP, 0, 0, 0ull); done = true;
            } else if (w != 1u && !mem) {                                                              // ---- a load or a constant
                const bool ld = q.op == (dbl ? IR_MOVSD_XM : IR_MOVSS_XM) && o2y_plain(q), c = q.op == IR_FPC && q.r2 == (dbl ? FPC_MOVSD : FPC_MOVSS);
                if (!ld && !c) continue;
                const uint32_t rb = ld ? o2y_mregs(q) : 0u;
                if (ld && !o2y_still(ops, k, j, rb, true)) continue;
                // X has to be the operand that may lie in memory
                if (w == 0u) { s1 = s2; if (order != 2u) order ^= 1u; }          // 231: the factors change places; 132 and 213: each other's form
                const uint32_t aux = vec_mk_aux(vec_fma(order, neg, sub, true, dbl), 0u, s1, 0u, 0u, false);
                const uint8_t fl = o.flags;
                ops[j] = c ? IrOp{IR_FPC, d, (uint8_t)(dbl ? FPC_FMASD : FPC_FMASS), fl, aux, q.imm}
                           : IrOp{IR_VEX, d, q.r2, fl, aux | o2y_mem(q), (uint64_t)(int64_t)(int32_t)(uint32_t)q.imm};
                for (uint32_t t = k + 1u; t <= j; t++) L[t] |= rb;
                o2w_set(ops[k], IR_NOP, 0, 0, 0ull); done = true;
            }
        }
        if (!done) return;
    }
}
template <class SY>
__device__ __noinline__ void o2y_stage(SY& sy, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ L, O2Pre* __restrict__ P, uint32_t c_s, uint32_t c_e, bool contract) {
    auto fused = [](const IrOp& o) { return (o.op == IR_VEX && vec_is_fma_scalar(VX_AUX_INSN(o.aux))) || (o.op == IR_FPC && o.r2 >= FPC_FMASD); };
    uint32_t my_any = 0u, my_asm = 0u;
    for (uint32_t i = c_s; i < c_e; i++) {
        const IrOp o = ops[i];
        if (fused(o) || (contract && (o.op == IR_MULSD || o.op == IR_MULSS || o.op == IR_MULSD_XM || o.op == IR_MULSS_XM || (o.op == IR_FPC && (o.r2 == FPC_MULSD || o.r2 == FPC_MULSS))))) my_any = 1u;
        if (o.op == IR_INLINE_ASM || o.op == IR_RAW_BYTES || o.op == IR_ASM_BARRIER) my_asm = 1u;
    }
    if (!sy.any(my_any != 0u) || sy.any(my_asm != 0u)) return;
    o2l_marks(sy, ops, n, c_s, c_e);
    if (!o2k_liveness(sy, ops, n, L, P, c_s, c_e)) return;
    if (contract) {
        // Every lane decides on the unchanged code (o2y_chain reads the whole loop), then all rewrite. Two patterns of one round do not
        // disturb each other: no register is written at a new place, and a value read at a later place is one that lived there.
        O2YFix fx[O2Y_MAX]; uint32_t from = c_s; bool more = true;
        while (more) {
            uint32_t nf = 0u, j = from;
            for (; j < c_e && nf < O2Y_MAX; j++) if (o2y_match(ops, L, n, c_s, j, fx[nf])) nf++;
            from = j;
            sy.sync();
            for (uint32_t k = 0u; k < nf; k++) {
                for (uint32_t t = fx[k].i + 1u; t <= fx[k].j; t++) L[t] |= fx[k].live;
                ops[fx[k].j] = fx[k].nw;
                o2w_set(ops[fx[k].i], IR_NOP, 0, 0, 0ull);
            }
            more = sy.any(from < c_e);
        }
    }
    for (uint32_t j = c_s; j < c_e; j++) if (fused(ops[j])) o2y_operands(ops, L, n, c_s, j);
    sy.sync();
}
