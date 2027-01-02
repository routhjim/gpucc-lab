#pragma once
// ============================================================
// Vectors in registers, the last steps (O2_SW_XVEC; GPUCC_XVEC=0 switches it off). docs/intrinsics.md.
// Included by gpu_ir_opt2.cuh; opt2_tail calls o2vx_stage in front of the combiner, in functions with vector instructions.
//
// The code generator makes every result in XMM0 and loads the operands into XMM0 to XMM2; o2_xslot_stage has given the variables registers, which
// leaves `movaps xmm1,xmm9; vpaddd xmm0,xmm1,xmm0; movaps xmm9,xmm0`. Here, in each straight run of code:
//   1. whoever reads a copy reads the original (XMM registers; general registers in the address or as the source of a vector instruction);
//   2. copies that nobody reads any more go;
//   3. a load whose value only the next operation wants becomes the operand of that one. With AVX such an operand needs no alignment, and
//      vec_encode_sse loads it into XMM15 by itself. The same for the arithmetic that only makes its address.
// The combiner behind it (o2k_copy) lets an operation write the register its result is copied to.
// ============================================================
#define O2VX_SPAN 24u    // ops looked at between a load and its reader

// Step 1, one chunk, forward
__device__ __noinline__ uint32_t o2vx_copies(IrOp* ops, uint32_t c_s, uint32_t c_e) {
    uint8_t cx[16], cg[16]; uint32_t ax = 0u, ag = 0u, chg = 0u;     // the original of each register; those that have one
    for (uint32_t i = c_s; i < c_e; i++) {
        IrOp o = ops[i];
        if ((o.flags & 1u) || o.op == IR_CLABEL) ax = ag = 0u;
        if (o.op == IR_NOP || o.op == IR_FRAME_KILL || o.op == IR_CLABEL) continue;
        if (o.op == IR_VEX && !(o.flags & 0x30u) && (ax | ag)) {
            const IrOp q = o;
            const VecDu v = vec_du(o.r1, o.r2, o.aux);
            // (what the op writes is another field. None that is renamed to may be renamed again)
            uint32_t ux = v.xuse & ax, ug = v.guse & ag, tx = 0u, tg = 0u;
            for (uint32_t m = ux; m; m &= m - 1u) { const uint32_t r = (uint32_t)__ffs((int)m) - 1u; if (ux & (1u << cx[r])) tx = 1u; }
            for (uint32_t m = ug; m; m &= m - 1u) { const uint32_t r = (uint32_t)__ffs((int)m) - 1u; if (ug & (1u << cg[r])) tg = 1u; }
            if (!tx) for (uint32_t m = ux; m; m &= m - 1u) { const uint32_t r = (uint32_t)__ffs((int)m) - 1u; vec_rename(o.r1, o.r2, o.aux, r, cx[r], true, true); }
            if (!tg) for (uint32_t m = ug; m; m &= m - 1u) { const uint32_t r = (uint32_t)__ffs((int)m) - 1u; vec_rename(o.r1, o.r2, o.aux, r, cg[r], false, true); }
            if (o.aux != q.aux || o.r2 != q.r2) { ops[i] = o; chg++; }
        } else if (o.op == IR_MOVAPS_XX && o.r1 < 14u && o.r2 < 14u && ((ax >> o.r2) & 1u)) {
            o.r2 = cx[o.r2]; chg++;
            if (o.r1 == o.r2) { ops[i].op = IR_NOP; continue; }        // (the register has this value already)
            ops[i] = o;
        }
        const O2Du du = o2_du(o);
        if (du.prop & (O2P_BAIL | O2P_CALL)) { ax = ag = 0u; continue; }
        const uint32_t dx = (du.def >> 17) & 0x7FFFu, dg = du.def & 0xFFFFu;
        if (dx) { ax &= ~dx; for (uint32_t r = 0u; r < 14u; r++) if (((ax >> r) & 1u) && ((dx >> cx[r]) & 1u)) ax &= ~(1u << r); }
        if (dg) { ag &= ~dg; for (uint32_t r = 0u; r < 16u; r++) if (((ag >> r) & 1u) && ((dg >> cg[r]) & 1u)) ag &= ~(1u << r); }
        if (o.op == IR_MOVAPS_XX && o.r1 < 14u && o.r2 < 14u && o.r1 != o.r2) { cx[o.r1] = o.r2; ax |= 1u << o.r1; }
        if (o.op == IR_MOV_RR64 && o.r1 != o.r2 && o.r1 != RSP && o.r1 != RBP && o.r2 != RSP && o.r2 != RBP) { cg[o.r1] = o.r2; ag |= 1u << o.r1; }
    }
    return chg;
}

// Step 3 for op i: the load of its second source (or of the first, if they may change places). L: live-in sets, kept as supersets.
__device__ __noinline__ bool o2vx_load(IrOp* ops, uint32_t* L, uint32_t n, uint32_t c_s, uint32_t i, bool keep) {
    const IrOp o = ops[i];
    bool comm;
    if ((o.flags & 0x30u) || i + 1u >= n || !vec_takes_mem(o.aux, comm)) return false;
    if (keep && vec_is_fp_arith(VX_AUX_INSN(o.aux))) comm = false;
    const VecDu v = vec_du(o.r1, o.r2, o.aux);
    const uint32_t form = VX_FORM(vec_insn_info(VX_AUX_INSN(o.aux))), s1 = VX_AUX_S1(o.aux), s2 = VX_AUX_S2(o.aux);
    if (form == VF_RVM && s1 == s2) return false;
    for (uint32_t side = 0u; side < (comm ? 2u : 1u); side++) {
        uint32_t X = side ? s1 : s2; const uint32_t Y = side ? s2 : s1;
        if (X >= 14u) continue;
        uint32_t bX = o2_x((uint8_t)X), cp = 0xFFFFFFFFu;
        if ((L[i + 1u] & bX) && !(v.xdef & (1u << X))) continue;
        IrOp t = o;
        t.aux = (o.aux & ~((15u << 24) | (15u << 8))) | (form == VF_RVM ? Y << 8 : 0u);
        // the fields that read X besides the one that goes (d of an fma, the mask of a blend)
        if (vec_du(t.r1, RBP, t.aux | VX_MEM).xuse & (1u << X)) continue;
        uint32_t k = i, dm = 0u; bool wr = false, fw = false; int32_t lo = 0, hi = 0;
        for (uint32_t steps = 0u; k > c_s && steps < O2VX_SPAN; steps++) {
            if (ops[k].flags & 1u) break;
            k--;
            const IrOp q = ops[k];
            if (q.op == IR_NOP || q.op == IR_FRAME_KILL) continue;
            if (q.op == IR_CLABEL) break;
            const O2Du dq = o2_du(q);
            if (dq.prop & (O2P_BAIL | O2P_STOP | O2P_BRANCH | O2P_CALL)) break;
            if (q.op == IR_MOVAPS_XX && q.r1 == X && q.r2 < 14u && q.r2 != X && cp == 0xFFFFFFFFu && !(L[k + 1u] & o2_x(q.r2))) {
                cp = k; X = q.r2; bX = o2_x(q.r2);          // (a copy of what was loaded, and its last reader)
                continue;
            }
            if (dq.def & bX) {
                if (q.op != IR_VEX || !vec_is_plain_move(q.aux) || (q.aux & (VX_MEM | VX_STORE)) != VX_MEM || (16u << VX_AUX_L(q.aux)) < vec_src_bytes(o.aux) || q.r1 != X || (q.flags & 0x30u)) break;
                const bool idx = (q.aux & VX_IDX) != 0u;
                const uint32_t am = O2_G(q.r2) | (idx ? O2_G(VX_AUX_S2(q.aux)) : 0u);
                if ((dm & am) || wr) break;
                if (fw) {
                    const int32_t d = (int32_t)(int64_t)q.imm, w = (int32_t)vec_mem_bytes(q.aux);
                    if (q.r2 != RBP || idx || (d < hi && lo < d + w)) break;
                }
                t.r2 = q.r2; t.imm = q.imm;
                t.aux |= VX_MEM | (q.aux & (VX_IDX | (3u << 29) | (15u << 24)));
                for (uint32_t x = k + 1u; x <= i; x++) L[x] |= am;
                ops[i] = t; ops[k].op = IR_NOP;
                if (cp != 0xFFFFFFFFu) ops[cp].op = IR_NOP;
                return true;
            }
            if (dq.use & bX) break;
            dm |= dq.def;
            if (q.op == IR_VEX) {
                if (q.aux & VX_STORE) {
                    const int32_t d = (int32_t)(int64_t)q.imm, w = (int32_t)vec_mem_bytes(q.aux);
                    if (q.r2 != RBP || (q.aux & VX_IDX)) wr = true;
                    else if (!fw) { fw = true; lo = d; hi = d + w; } else { if (d < lo) lo = d; if (d + w > hi) hi = d + w; }
                }
            } else {
                int32_t d = 0, w = 8;
                const int kd = o2k_mem_write(q, dq, d, w);
                if (kd == 1) wr = true;
                else if (kd == 2) { if (!fw) { fw = true; lo = d; hi = d + w; } else { if (d < lo) lo = d; if (d + w > hi) hi = d + w; } }
            }
            if (wr) break;
        }
    }
    return false;
}

// Packed fused operations come from the code generator as d = d * s1 + s2 (213), the result in the register of the first factor. Two cases save a copy:
//   - the sum: `C = d * s1 + C` ends as `213 d,s1,C; movaps C,d`, and d is dead then: C = s1 * d + C (231);
//   - `movaps d,A; 213 d,s1,s2` where A lives on and s1 was made for this op alone: s1 is made in d, and d = d * A + s2.
__device__ __noinline__ void o2vx_fma(IrOp* ops, uint32_t* L, uint32_t n, uint32_t c_s, uint32_t c_e, uint32_t i) {
    const IrOp o = ops[i];
    const uint32_t k213 = VX_AUX_INSN(o.aux);
    if (!vec_is_fma(k213) || vec_is_fma_scalar(k213) || k213 < VI_VFMADD213PS || k213 >= VI_VFMADD231PS || (o.aux & VX_MEM) || (o.flags & 0x30u)) return;
    const uint32_t d = o.r1, s1 = VX_AUX_S1(o.aux), C = VX_AUX_S2(o.aux);
    if (d >= 14u || s1 >= 14u || C >= 14u || s1 == d || C == d) return;
    const uint32_t bd = o2_x((uint8_t)d), bC = o2_x((uint8_t)C), b1 = o2_x((uint8_t)s1);
    for (uint32_t j = i + 1u, st = 0u; j < c_e && st < O2VX_SPAN; j++, st++) {
        const IrOp q = ops[j];
        if ((q.flags & 1u) || q.op == IR_CLABEL) break;
        if (q.op == IR_NOP || q.op == IR_FRAME_KILL) continue;
        if (q.op == IR_MOVAPS_XX && q.r1 == C && q.r2 == d) {
            if (j + 1u >= n || (L[j + 1u] & bd)) break;
            ops[i].r1 = (uint8_t)C;
            ops[i].aux = vec_mk_aux(k213 + 16u, VX_AUX_L(o.aux), s1, d, 0u, false) | (o.aux & VX_YMM);
            ops[j].op = IR_NOP;
            for (uint32_t x = i + 1u; x <= j; x++) L[x] = (L[x] & ~bd) | bC;
            return;
        }
        const O2Du dq = o2_du(q);
        if ((dq.prop & (O2P_BAIL | O2P_STOP | O2P_BRANCH | O2P_CALL)) || ((dq.use | dq.def) & (bd | bC))) break;
    }
    if (i + 1u >= n || (L[i + 1u] & b1) || s1 == C) return;
    uint32_t cp = 0xFFFFFFFFu, A = 0u, dm = 0u;
    for (uint32_t k = i, st = 0u; k > c_s && st < O2VX_SPAN; st++) {
        if (ops[k].flags & 1u) return;
        k--;
        const IrOp q = ops[k];
        if (q.op == IR_NOP || q.op == IR_FRAME_KILL) continue;
        if (q.op == IR_CLABEL) return;
        const O2Du dq = o2_du(q);
        if (dq.prop & (O2P_BAIL | O2P_STOP | O2P_BRANCH | O2P_CALL)) return;
        if (cp == 0xFFFFFFFFu && q.op == IR_MOVAPS_XX && q.r1 == d) {
            if (q.r2 >= 14u || q.r2 == s1 || q.r2 == d || (dm & o2_x(q.r2))) return;
            cp = k; A = q.r2; continue;
        }
        if (dq.def & b1) {
            if (cp == 0xFFFFFFFFu || q.r1 != s1 || (q.flags & 0x30u) || (dq.use & (b1 | bd))) return;
            if (q.op == IR_MOVAPS_XX) { ops[k].r1 = (uint8_t)d; goto done; }
            if (q.op != IR_VEX || !vec_names_d(q.aux) || (VX_FLAGS(vec_insn_info(VX_AUX_INSN(q.aux))) & VXF_FMA) || vec_du(q.r1, q.r2, q.aux).xdef != (1u << s1)) return;
            ops[k].r1 = (uint8_t)d;
            if (vec_du(ops[k].r1, q.r2, q.aux).xdef != (1u << d)) { ops[k] = q; return; }
            done:
            ops[cp].op = IR_NOP;
            ops[i].aux = (o.aux & ~(15u << 8)) | (A << 8);
            for (uint32_t x = k + 1u; x <= i; x++) L[x] |= bd | o2_x((uint8_t)A);
            return;
        }
        if ((dq.use | dq.def) & (b1 | bd)) return;
        dm |= dq.def;
    }
}

// The address of op i: `lea A,[B + X*s + d]` (and `add A,imm` behind it) further up in the same run, when op i is the last reader of A and nothing in
// between reads it, goes into the operand. (o2_vex_fold_chunk does this for neighbours.)
__device__ __noinline__ bool o2vx_addr(IrOp* ops, uint32_t* L, uint32_t n, uint32_t c_s, uint32_t i) {
    IrOp t = ops[i];
    if (!(t.aux & VX_MEM) || (t.aux & VX_IDX) || (t.flags & 0x30u) || i + 1u >= n) return false;
    const uint8_t A = t.r2;
    if (A == RSP || A == RBP || (L[i + 1u] & O2_G(A))) return false;
    uint32_t k = i, dm = 0u, del[4], nd = 0u;
    int64_t d = (int64_t)(int32_t)(int64_t)t.imm;
    for (uint32_t steps = 0u; k > c_s && steps < O2VX_SPAN; steps++) {
        if (ops[k].flags & 1u) return false;
        k--;
        const IrOp q = ops[k];
        if (q.op == IR_NOP || q.op == IR_FRAME_KILL) continue;
        if (q.op == IR_CLABEL) return false;
        const O2Du dq = o2_du(q);
        if (dq.prop & (O2P_BAIL | O2P_STOP | O2P_BRANCH | O2P_CALL)) return false;
        if (!((dq.def | dq.use) & O2_G(A))) { dm |= dq.def; continue; }
        if (!(dq.def & O2_G(A)) || (q.flags & 0x30u) || nd == 4u) return false;
        if ((q.op == IR_ADD_RI64 || q.op == IR_SUB_RI64) && !(L[k + 1u] & O2_FLAGS)) {
            d += q.op == IR_ADD_RI64 ? (int64_t)q.imm : -(int64_t)q.imm;
            del[nd++] = k;
            continue;
        }
        const bool ix = q.op == IR_LEA_IDX && ir_has_idx(q);
        if (!ix && q.op != IR_LEA && q.op != IR_MOV_RR64) return false;
        if (q.r2 == RSP || q.r2 == RBP || (ix && (ir_idx_reg(q) == RSP || ir_idx_reg(q) == RBP))) return false;
        const uint32_t am = O2_G(q.r2) | (ix ? O2_G(ir_idx_reg(q)) : 0u);
        if (am & (dm | (nd ? O2_G(A) : 0u))) return false;
        if (q.op != IR_MOV_RR64) d += (int64_t)(int32_t)(int64_t)q.imm;
        if (!o2_fits32(d)) return false;
        t.r2 = q.r2; t.imm = (uint64_t)d;
        if (ix) t.aux = (t.aux & ~((15u << 24) | (3u << 29))) | VX_IDX | ((uint32_t)ir_idx_reg(q) << 24) | ((uint32_t)ir_idx_scale(q) << 29);
        for (uint32_t x = k + 1u; x <= i; x++) L[x] |= am;
        ops[i] = t; ops[k].op = IR_NOP;
        while (nd) ops[del[--nd]].op = IR_NOP;
        return true;
    }
    return false;
}

// The end of it, in functions with marked ops of 32 bytes (VX_YMM; no vzeroupper stands in them):
//   - every copy of a vector register copies 32 bytes (the stages in front of this one make and change copies without asking how much of them is read);
//   - calls and returns that a path with such an op leads to get a vzeroupper, unless a YMM register is an argument or the result.
// Word 0 of S: the upper halves may be in use in front of the op.
template <class SY>
__device__ __noinline__ void o2vz_stage(SY& sy, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ S, uint32_t c_s, uint32_t c_e) {
    auto ymm = [](const IrOp& o) { return o.op == IR_VEX && VX_AUX_L(o.aux) && (o.aux & VX_YMM); };
    uint32_t my_any = 0u;
    for (uint32_t i = c_s; i < c_e; i++) if (ymm(ops[i])) { my_any = 1u; break; }
    if (!sy.any(my_any != 0u)) return;
    for (uint32_t i = c_s; i < c_e; i++) { S[O2S_W * i] = 0u; if (ops[i].op == IR_MOVAPS_XX) ops[i].aux = 1u; }
    sy.sync();
    bool again = true;
    for (uint32_t it = 0u; again && it < 200u; it++) {
        uint32_t my_ch = 0u;
        for (uint32_t i = c_s; i < c_e; i++) {
            const IrOp o = ops[i];
            const bool call = o.op == IR_CALL_SYM || o.op == IR_CALL_R64;
            if (call || !(S[O2S_W * i] || ymm(o))) continue;
            if (o.op != IR_JMP && o.op != IR_RET && o.op != IR_UD2 && o.op != IR_UD2_P32 && i + 1u < n && !S[O2S_W * (i + 1u)]) { S[O2S_W * (i + 1u)] = 1u; my_ch = 1u; }
            if ((o.op == IR_JMP || o.op == IR_JCC) && (uint32_t)o.imm < n && !S[O2S_W * (uint32_t)o.imm]) { S[O2S_W * (uint32_t)o.imm] = 1u; my_ch = 1u; }
        }
        again = sy.any(my_ch != 0u);
    }
    for (uint32_t i = c_s; i < c_e; i++) if ((ops[i].op == IR_CALL_SYM || ops[i].op == IR_CALL_R64 || ops[i].op == IR_RET) && S[O2S_W * i] && ops[i].r2 == 0u) ops[i].r2 = IR_YMM_CLEAR;
    sy.sync();
}

template <class SY>
__device__ __noinline__ void o2vx_stage(SY& sy, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ L, O2Pre* __restrict__ P, uint32_t c_s, uint32_t c_e, bool marks_ok, bool keep) {
    uint32_t my_any = 0u;
    for (uint32_t i = c_s; i < c_e; i++) if (ops[i].op == IR_VEX) { my_any = 1u; break; }
    if (!sy.any(my_any != 0u)) return;
    if (!marks_ok) o2l_marks(sy, ops, n, c_s, c_e);
    o2vx_copies(ops, c_s, c_e);
    sy.sync();
    if (!o2l_liveness(sy, ops, n, L, P, c_s, c_e)) return;
    o2_dce_chunk(ops, L, n, c_s, c_e);
    sy.sync();
    if (sy.any(o2_vex_fold_chunk(ops, L, n, c_s, c_e) != 0u) && !o2l_liveness(sy, ops, n, L, P, c_s, c_e)) return;     // (addresses live longer now)
    if (!keep) for (uint32_t i = c_s; i < c_e; i++) if (ops[i].op == IR_VEX) o2vx_fma(ops, L, n, c_s, c_e, i);
    sy.sync();
    for (uint32_t i = c_s; i < c_e; i++) if (ops[i].op == IR_VEX) { o2vx_addr(ops, L, n, c_s, i); o2vx_load(ops, L, n, c_s, i, keep); }
    sy.sync();
}
