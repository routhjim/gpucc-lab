#pragma once
// ============================================================
// Compares and the jumps behind them, in the finished code (O2_SW_CMPJMP; GPUCC_CMPJMP=0 switches it off). Included by gpu_ir_opt2.cuh; opt2_tail calls
// ocj_stage when operands have been folded into the compares. scripts/gccstudy/jumpforms.py counts the forms over many programs. Test: tests/hip/cmpjmp.c.
//
//   1. `x != y` and `x == y` of floating-point values as a condition are a value of two parts (an unordered result sets the same flags as an equal one):
//          ucomisd;  setne a;  setp b;  or a, b;  jne T      ->      ucomisd;  jp T;  jne T
//      and with `je T`, or as `sete; setnp; and`:  jp on;  je T;  on:
//   2. A compare of the same operands again, when the flags of the first are still there (the arms of `if (a < p->x) .. else if (a > p->x)`, the test of a
//      loop behind the one in front of it):      cmp A;  jg X;  cmp A;  jge Y      ->      cmp A;  jg X;  jge Y
//      Also at X, if nothing but the one jump leads there.
//
//   3. An 8-bit value that is extended for a compare alone:    movzx eax, cl;  cmp eax, 4;  jge T      ->      cmp cl, 4;  jae T
//      or loaded and extended for it:                          movsx ecx, [m];  cmp eax, ecx (eax = movsx of something)      ->      cmp al, [m]
//
// Each lane looks at its own part of the code only. The copies of short tests at the jumps that lead to them are made by the block order (obo_test).
// ============================================================
__device__ __forceinline__ uint32_t ocj_next(const IrOp* __restrict__ ops, uint32_t i, uint32_t e) {      // the next op that is code and that nothing jumps to, or e
    for (i++; i < e; i++) { if (ops[i].flags & 1u) return e; if (ops[i].op != IR_NOP && ops[i].op != IR_FRAME_KILL) return i; }
    return e;
}
__device__ __noinline__ void ocj_fpcond(IrOp* __restrict__ ops, const uint32_t* __restrict__ L, uint32_t n, uint32_t e, uint32_t i) {
    const uint8_t c1 = ops[i].r1, c2 = c1 == CC_NE ? CC_P : c1 == CC_P ? CC_NE : c1 == CC_E ? CC_NP : c1 == CC_NP ? CC_E : 0xFFu;
    if (c2 == 0xFFu) return;
    const uint8_t a = ops[i].r2; uint32_t at[8], m = 0u;
    at[m++] = i;
    auto wide = [&](uint32_t x, uint8_t r) { return x < e && ops[x].op == IR_MOVZX_RR8 && ops[x].r1 == r && ops[x].r2 == r; };
    uint32_t x = ocj_next(ops, i, e);
    if (wide(x, a)) { at[m++] = x; x = ocj_next(ops, x, e); }
    if (x >= e || ops[x].op != IR_SETCC || ops[x].r1 != c2 || ops[x].r2 == a) return;
    const uint8_t b = ops[x].r2; at[m++] = x; x = ocj_next(ops, x, e);
    if (wide(x, b)) { at[m++] = x; x = ocj_next(ops, x, e); }
    if (x >= e) return;
    const bool ne = c1 == CC_NE || c1 == CC_P; const IrOp q = ops[x];
    if (!(ne ? (q.op == IR_OR_RR64 || q.op == IR_OR_RR32) : (q.op == IR_AND_RR64 || q.op == IR_AND_RR32)) || !((q.r1 == a && q.r2 == b) || (q.r1 == b && q.r2 == a))) return;
    const uint8_t r = q.r1; at[m++] = x; x = ocj_next(ops, x, e);
    if (wide(x, r)) { at[m++] = x; x = ocj_next(ops, x, e); }
    if (x < e && (ops[x].op == IR_TEST_RR64 || ops[x].op == IR_TEST_RR32) && ops[x].r1 == r && ops[x].r2 == r) { at[m++] = x; x = ocj_next(ops, x, e); }
    if (x >= e || ops[x].op != IR_JCC || (ops[x].r1 != CC_E && ops[x].r1 != CC_NE) || (ops[x].flags & 0x30u)) return;
    const uint32_t t = (uint32_t)ops[x].imm, dead = O2_G(a) | O2_G(b) | O2_FLAGS;
    if (t >= n || x + 1u >= n || ((L[t] | L[x + 1u]) & dead)) return;
    // (the sets in front of the last one are upper halves the loads of 8 bits left: nobody reads them, a and b are dead)
    const bool on = ne == (ops[x].r1 == CC_NE);             // the jump is taken when the values are not equal
    for (uint32_t k = 0u; k < m; k++) { const uint8_t f = ops[at[k]].flags & 1u; ops[at[k]] = IrOp{IR_NOP, 0, 0, f, 0u, 0ull}; }
    const uint32_t p = at[m - 1u], to = on ? t : x + 1u;
    ops[p] = IrOp{IR_JCC, CC_P, 0, (uint8_t)(ops[p].flags & 1u), 0u, (uint64_t)to};
    ops[x].r1 = on ? CC_NE : CC_E;
    o2_mark_target(ops, to, !(to > p && to - p <= 8u));
}
__host__ __device__ __forceinline__ bool ocj_cmp(uint8_t op) {
    switch (op) {
        case IR_CMP_RR64: case IR_CMP_RR32: case IR_CMP_RI64: case IR_CMP_RI32: case IR_TEST_RR64: case IR_TEST_RR32: case IR_UCOMISD: case IR_UCOMISS: case IR_CMP8_RI: case IR_CMP8_RR:
        case IR_CMP_RM64: case IR_CMP_RM32: case IR_CMP_MR64: case IR_CMP_MR32: case IR_CMP_MR16: case IR_CMP_MR8: case IR_TEST_RM64: case IR_TEST_RM32:
        case IR_CMP_MI64: case IR_CMP_MI32: case IR_CMP_MI16: case IR_CMP_MI8: case IR_TEST_MI32: case IR_TEST_MI8: return true;
        default: return false;
    }
}
// W[x]: the one jump that leads to op x + 1, 0: none, ~0: several. The way back goes through an op that only one jump leads to and nothing falls into.
__device__ __noinline__ bool ocj_again(const IrOp* __restrict__ ops, const uint32_t* __restrict__ W, uint32_t i) {
    const IrOp o = ops[i]; const O2Du d = o2_du(o);
    const bool mem = ir_is_k(o.op);
    if ((o.flags & 0x30u) || (mem && !(o.flags & IR_FL_PLAIN))) return false;
    uint32_t k = i, hops = 0u;
    for (uint32_t c = 0u; c < 24u;) {
        if ((ops[k].flags & 1u) || W[k]) {
            uint32_t j = k;
            while (j > 0u && (ops[j - 1u].op == IR_NOP || ops[j - 1u].op == IR_FRAME_KILL) && !(ops[j - 1u].flags & 1u)) j--;
            const uint32_t w = W[k];
            if (w == 0u || w == ~0u || w > k || ++hops > 3u || j == 0u || !(o2_du(ops[j - 1u]).prop & O2P_STOP)) return false;
            k = w - 1u;                                  // (from further up only: no loop)
            if (ops[k].op != IR_JMP && ops[k].op != IR_JCC || ops[k].r1 > 15u || (ops[k].flags & 0x30u)) return false;
            c++; continue;
        }
        if (k-- == 0u) return false;
        const IrOp q = ops[k];
        if (q.op == IR_NOP || q.op == IR_FRAME_KILL) continue;
        if (q.op == o.op && q.r1 == o.r1 && q.r2 == o.r2 && q.imm == o.imm && (!mem || q.aux == o.aux) && !(q.flags & 0x30u) && (!mem || (q.flags & IR_FL_PLAIN))) return true;
        c++;
        if (q.op != IR_JCC) {
            const O2Du e = o2_du(q); int32_t a, b;
            if (!(e.prop & O2P_PURE) && !ir_is_mem_op(q.op)) return false;
            if (o2_fl_wr(e) || (e.def & d.use) || (e.prop & (O2P_STOP | O2P_BRANCH | O2P_CALL | O2P_BAIL)) || (mem && o2k_mem_write(q, e, a, b) != 0)) return false;
        } else if (q.r1 > 15u) return false;
    }
    return false;
}
// Who reads the flags of compare i? All of them conditional jumps, in the straight run behind it, and then the flags are dead: false otherwise. d: registers that
// must be dead behind the compare too. sgn: a signed condition is turned into the unsigned one. s0: compared with 0, the sign is the same in 8 bits
// (of a sign-extended value). swap: the operands have changed places. Checks with go = false, changes with go = true.
__device__ __noinline__ bool ocj_readers(IrOp* __restrict__ ops, const uint32_t* __restrict__ L, uint32_t n, uint32_t e, uint32_t i, uint32_t d, bool sgn, bool s0, bool swap, bool go) {
    for (uint32_t x = i + 1u, c = 0u; x < e && c < 8u; x++) {
        const IrOp o = ops[x];
        if (o.op == IR_NOP || o.op == IR_FRAME_KILL) { if (o.flags & 1u) return false; continue; }
        if (o.flags & 1u) return false;
        c++;
        if (o.op != IR_JCC) { const O2Du u = o2_du(o); if (!(u.prop & O2P_PURE) || (u.use & (O2_FLAGS | d)) || o2_fl_wr(u)) return false; if ((d &= ~u.def) == 0u && !(L[x + 1u < n ? x + 1u : x] & O2_FLAGS)) return false; continue; }
        uint8_t cc = o.r1;
        if (swap) cc = cc == CC_B ? CC_A : cc == CC_A ? CC_B : cc == CC_AE ? CC_BE : cc == CC_BE ? CC_AE : cc == CC_L ? CC_G : cc == CC_G ? CC_L : cc == CC_GE ? CC_LE : cc == CC_LE ? CC_GE : cc == CC_E || cc == CC_NE ? cc : 0xFFu;
        if (sgn) cc = cc == CC_L ? CC_B : cc == CC_G ? CC_A : cc == CC_GE ? CC_AE : cc == CC_LE ? CC_BE : cc;
        const bool known = cc == CC_E || cc == CC_NE || cc == CC_B || cc == CC_A || cc == CC_AE || cc == CC_BE || cc == CC_L || cc == CC_G || cc == CC_GE || cc == CC_LE || (s0 && (cc == CC_S || cc == CC_NS));
        const uint32_t t = (uint32_t)o.imm;
        if (!known || t >= n || x + 1u >= n || (L[t] & (O2_FLAGS | d))) return false;
        if (go) ops[x].r1 = cc;
        if (!(L[x + 1u] & O2_FLAGS)) return !(L[x + 1u] & d);
    }
    return false;
}
__device__ __forceinline__ void ocj_drop(IrOp& o) { o = IrOp{IR_NOP, 0, 0, (uint8_t)(o.flags & 1u), 0u, 0ull}; }
// The op that makes register r for the compare i: an extension of 8 bits, or a load of them that is the last access to memory. ~0: something else
__device__ __noinline__ uint32_t ocj_maker(const IrOp* __restrict__ ops, uint32_t lo, uint32_t i, uint8_t r, uint32_t& src) {
    uint32_t wr = 0u; bool w = false;
    for (uint32_t k = i, c = 0u; k-- > lo && c < 10u;) {
        const IrOp q = ops[k];
        if (q.op != IR_NOP && q.op != IR_FRAME_KILL) {
            c++;
            const O2Du u = o2_du(q); int32_t a, b;
            if (u.def & O2_G(r)) {
                src = 0u;
                if ((q.op == IR_MOVSX_RR8 || q.op == IR_MOVZX_RR8) && q.r1 == r && !(q.flags & 0x31u)) return (wr & O2_G(q.r2)) ? ~0u : k;
                if ((q.op == IR_MOVSX_RM8 || q.op == IR_MOVZX_RM8) && q.r1 == r && !(q.flags & 0x31u) && (q.flags & IR_FL_PLAIN) && !w && !(u.use & (wr | O2_G(r)))) { src = 1u; return k; }
                return ~0u;
            }
            if ((u.use & O2_G(r)) || (u.prop & (O2P_BAIL | O2P_STOP | O2P_BRANCH | O2P_CALL | O2P_STACK))) return ~0u;
            wr |= u.def; if (o2k_mem_write(q, u, a, b) != 0) w = true;
        }
        if (q.flags & 1u) return ~0u;
    }
    return ~0u;
}
__device__ __noinline__ void ocj_narrow(IrOp* __restrict__ ops, const uint32_t* __restrict__ L, uint32_t n, uint32_t lo, uint32_t e, uint32_t i) {
    const IrOp o = ops[i]; uint32_t ma, mb = 0u;
    if ((o.flags & 0x30u) || (o.flags & 1u) || o.r1 > 15u) return;
    const bool test = (o.op == IR_TEST_RR64 || o.op == IR_TEST_RR32) && o.r1 == o.r2, im = test || o.op == IR_CMP_RI32 || o.op == IR_CMP_RI64;
    if (!im && (o.op != IR_CMP_RR32 && o.op != IR_CMP_RR64 || o.r1 == o.r2)) return;
    const uint32_t ka = ocj_maker(ops, lo, i, o.r1, ma);
    if (ka == ~0u) return;
    const IrOp A = ops[ka]; const bool z = A.op == IR_MOVZX_RR8 || A.op == IR_MOVZX_RM8;
    if (im) {
        const int64_t v = test ? 0 : o.op == IR_CMP_RI32 ? (int64_t)(int32_t)(uint32_t)o.imm : (int64_t)o.imm;
        if (ma || (z ? v < 0 || v > 255 : v < -128 || v > 127) || !ocj_readers(ops, L, n, e, i, O2_G(o.r1), z, !z && v == 0, false, false)) return;      // (a load and a constant: the combiner has done that)
        ocj_readers(ops, L, n, e, i, O2_G(o.r1), z, !z && v == 0, false, true);
        ops[i] = IrOp{IR_CMP8_RI, A.r2, 0, 0, 0u, (uint64_t)(uint8_t)v}; ocj_drop(ops[ka]);
        return;
    }
    const uint32_t kb = ocj_maker(ops, lo, i, o.r2, mb);
    if (kb == ~0u) return;
    const IrOp B = ops[kb];
    if (z != (B.op == IR_MOVZX_RR8 || B.op == IR_MOVZX_RM8)) return;
    if (ma && mb) {                                     // the later load goes into the compare; the other value is still extended as before
        const bool a = ka > kb; const IrOp M = a ? A : B; const uint8_t r = a ? o.r2 : o.r1;
        if (!ocj_readers(ops, L, n, e, i, O2_G(M.r1), z, false, !a, false)) return;
        ocj_readers(ops, L, n, e, i, O2_G(M.r1), z, false, !a, true);
        ops[i] = IrOp{IR_CMP_MR8, r, M.r2, (uint8_t)(M.flags & IR_FL_PLAIN), M.aux, M.imm}; ocj_drop(ops[a ? ka : kb]);
        return;
    }
    const uint8_t ra = ma ? o.r1 : A.r2, rb = mb ? o.r2 : B.r2;      // (a loaded value stays as it is: one extension less is enough)
    const uint32_t d = (ma ? 0u : O2_G(o.r1)) | (mb ? 0u : O2_G(o.r2));
    if ((!ma && !mb && (ra == o.r2 || rb == o.r1)) || !ocj_readers(ops, L, n, e, i, d, z, false, false, false)) return;
    ocj_readers(ops, L, n, e, i, d, z, false, false, true);
    ops[i] = IrOp{IR_CMP8_RR, ra, rb, 0, 0u, 0ull};
    if (!ma) ocj_drop(ops[ka]);
    if (!mb) ocj_drop(ops[kb]);
}
template <class SY>
__device__ __noinline__ void ocj_stage(SY& sy, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ L, O2Pre* __restrict__ P, uint32_t c_s, uint32_t c_e) {
    uint32_t my_fp = 0u, my_x = 0u;
    o2_remark(sy, ops, n, c_s, c_e);                    // (jumps have gone since the marks were set)
    for (uint32_t i = c_s; i < c_e; i++) {
        const uint8_t op = ops[i].op;
        if (op == IR_SETCC && (ops[i].r1 == CC_P || ops[i].r1 == CC_NP)) my_fp = 1u;
        else if (op == IR_MOVSX_RR8 || op == IR_MOVZX_RR8 || op == IR_MOVSX_RM8 || op == IR_MOVZX_RM8) my_x = 1u;
    }
    if (sy.any((my_fp | my_x) != 0u) && o2k_liveness(sy, ops, n, L, P, c_s, c_e)) {
        // (a condition may begin in one lane's part and end in the next one: two of them never share an op, and the other changes wait)
        if (my_fp) for (uint32_t i = c_s; i < c_e; i++) if (ops[i].op == IR_SETCC) ocj_fpcond(ops, L, n, i + 24u < n ? i + 24u : n, i);
        if (sy.any(my_fp != 0u)) o2_remark(sy, ops, n, c_s, c_e);
        if (my_x) for (uint32_t i = c_s; i < c_e; i++) if (ocj_cmp(ops[i].op)) ocj_narrow(ops, L, n, c_s, c_e, i);
    }
    sy.sync();
    // (liveness is not needed any more: L is W of ocj_again, and P holds what it found until every lane has read the code)
    for (uint32_t i = c_s; i < c_e; i++) { L[i] = 0u; P[i].nx = 0u; }
    sy.sync();
    for (uint32_t i = c_s; i < c_e; i++) if ((ops[i].op == IR_JMP || ops[i].op == IR_JCC) && ops[i].imm < (uint64_t)n) { uint32_t* const w = &L[(uint32_t)ops[i].imm]; if (atomicCAS(w, 0u, i + 1u) != 0u) atomicOr(w, ~0u); }
    sy.sync();
    uint32_t my_a = 0u;
    for (uint32_t i = c_s; i < c_e; i++) if (ocj_cmp(ops[i].op) && ocj_again(ops, L, i)) { P[i].nx = 1u; my_a = 1u; }
    if (sy.any(my_a != 0u)) for (uint32_t i = c_s; i < c_e; i++) if (P[i].nx) ops[i] = IrOp{IR_NOP, 0, 0, (uint8_t)(ops[i].flags & 1u), 0u, 0ull};
    sy.sync();
}
