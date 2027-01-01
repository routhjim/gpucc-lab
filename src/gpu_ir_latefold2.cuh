#pragma once
// ============================================================
// opt2, late folding, part two ("o2h"): forms that inlined helpers with constant arguments leave behind (zstd's row
// matcher, hash functions, bit loops). Same rules of the game as gpu_ir_latefold.cuh: anchored at op i, inside a straight
// run, changes at or in front of i only, nothing inserted, L behind the anchor stays a superset.
//
//   O2H_SWAP    shl X,k; mov [X + B],V             ->  mov [B + X*2^k],V   (the shift stood in the base, not in the index; in o2k_addr)
//   O2H_WIDTH   an extension or a mask of a value that is that narrow already: x >> 8 << 4 needs no cut to 32 bits;
//               `x & 255` in front of a byte store; `mov S32,D; mov D,S` with only the low half of D wanted;
//               x * 1, and x * 2^k in place
//   O2H_BLSR    x & (x - 1)                        ->  blsr                (BMI1);  x > 0u  ->  x != 0
//   O2H_MULSH   (x << c) * K                       ->  x * (K << c)
//
// Switch: GPUCC_LATE2, one bit each (1, 2, 4, 8). Test: tests/hip/latefold2.c, tests/hip/fuzz_latefold2.py.
// ============================================================

// An upper bound for the number of low bits of R that can be set in front of op i (64: nothing known), from the straight run above.
__host__ __device__ inline uint32_t o2h_bits(const IrOp* ops, uint32_t c_s, uint32_t i, uint8_t R) {
    int32_t up = 0; uint32_t cap = 64u;              // the answer is min(cap, bits found + up)
    for (int hop = 0; hop < 6; hop++) {
        O2FSpan s;
        const uint32_t j = o2f_def(ops, c_s, i, R, s, 12);
        if (j == 0xFFFFFFFFu) return cap;
        const IrOp d = ops[j];
        if ((d.op == IR_SETCC ? d.r2 : d.r1) != R) return cap;
        uint32_t own = 64u; uint8_t from = 0xFFu;     // what d itself promises; the register to follow
        int32_t step = 0;
        switch (d.op) {
            case IR_MOV_RR64: from = d.r2; break;
            case IR_MOV_RR32: own = 32u; from = d.r2; break;
            case IR_MOVZX_RR16: own = 16u; from = d.r2; break;
            case IR_MOVZX_RR8: own = 8u; from = d.r2; break;
            case IR_MOVZX_RM16: own = 16u; break;
            case IR_MOVZX_RM8: case IR_SETCC: own = 8u; break;
            case IR_MOV_RM32: case IR_LEA32: case IR_ADD_RR32: case IR_SUB_RR32: case IR_ADD_RI32: case IR_SUB_RI32: case IR_IMUL_RR32: case IR_IMUL_RRI32:
            case IR_OR_RR32: case IR_XOR_RR32: case IR_OR_RI32: case IR_XOR_RI32: case IR_AND_RR32: own = 32u; break;
            case IR_AND_RI32: case IR_AND_RI64: {
                const uint64_t m = d.op == IR_AND_RI32 ? (uint64_t)(uint32_t)d.imm : (uint64_t)(int64_t)(int32_t)(uint32_t)d.imm;
                own = 0u; while (own < 64u && (m >> own)) own++;
                from = R; break;
            }
            case IR_MOV_RI32: case IR_MOV_RI64: {
                const uint64_t m = d.op == IR_MOV_RI32 ? (uint64_t)(uint32_t)d.imm : d.imm;
                own = 0u; while (own < 64u && (m >> own)) own++;
                break;
            }
            case IR_SHL_I64: from = R; step = (int32_t)(d.r2 & 63u); break;
            case IR_SHR_I64: own = 64u - (d.r2 & 63u); from = R; step = -(int32_t)(d.r2 & 63u); break;
            case IR_SHL_I32: own = 32u; break;
            case IR_SHR_I32: own = 32u - (d.r2 & 31u); break;
            default: break;
        }
        // own and cap are bounds of the value behind d; seen from the start they count with `up` on top
        const int32_t c = (int32_t)own + up;
        if (own < 64u && c < (int32_t)cap) cap = c < 0 ? 0u : (uint32_t)c;
        if (from >= 16u || from == RSP || from == RBP) return cap;
        // (bits pushed out at the top only make the value smaller than the sum says; one shifted away to the right is 0 and stays it)
        up += step;
        R = from; i = j;
    }
    return cap;
}

// ---- O2H_WIDTH at op i ----
__host__ __device__ inline bool o2h_width(IrOp* ops, uint32_t* L, uint32_t n, uint32_t c_s, uint32_t c_e, uint32_t i) {
    const IrOp o = ops[i];
    if (o.flags & 0x30u) return false;
    const uint32_t lo = (i + 1u < n) ? L[i + 1u] : O2_ALL;
    switch (o.op) {
        case IR_MOV_MR8: case IR_MOV_MR16: case IR_MOV_MR32: {
            const uint8_t V = o.r2;
            if (!o2f_gpr(V) || V == o.r1 || (ir_has_idx(o) && ir_idx_reg(o) == V) || (lo & O2_G(V))) return false;
            uint32_t dm;
            const uint32_t j = o2k_find_def(ops, c_s, i, V, dm);
            if (j == 0xFFFFFFFFu || (ops[j].op != IR_AND_RI32 && ops[j].op != IR_AND_RI64) || ops[j].r1 != V || (L[j + 1u] & O2_FLAGS)) return false;
            const uint32_t m = o.op == IR_MOV_MR8 ? 0xFFu : o.op == IR_MOV_MR16 ? 0xFFFFu : 0xFFFFFFFFu;
            if (((uint32_t)ops[j].imm & m) != m) return false;
            ops[j].op = IR_NOP;
            return true;
        }
        case IR_IMUL_RRI64: case IR_IMUL_RRI32: {
            const bool w = o.op == IR_IMUL_RRI64;
            const uint32_t c = (uint32_t)o.imm;
            if ((lo & O2_FLAGS) || !o2f_gpr(o.r1) || !o2f_gpr(o.r2) || (int32_t)c <= 0 || (c & (c - 1u))) return false;
            if (c == 1u) { ops[i] = IrOp{(uint8_t)(w ? IR_MOV_RR64 : IR_MOV_RR32), o.r1, o.r2, o.flags, 0u, 0ull}; return true; }
            if (o.r1 != o.r2) return false;
            uint32_t k = 0u; while (!((c >> k) & 1u)) k++;
            ops[i] = IrOp{(uint8_t)(w ? IR_SHL_I64 : IR_SHL_I32), o.r1, (uint8_t)k, o.flags, 0u, 0ull};
            return true;
        }
        case IR_AND_RI32: case IR_AND_RI64: {
            const uint64_t m = o.op == IR_AND_RI32 ? (uint64_t)(uint32_t)o.imm : (uint64_t)(int64_t)(int32_t)(uint32_t)o.imm;
            if (m == 0ull || (m & (m + 1ull)) || (lo & O2_FLAGS) || !o2f_gpr(o.r1)) return false;
            uint32_t b = 0u; while (b < 64u && (m >> b)) b++;
            if (b == 64u || o2h_bits(ops, c_s, i, o.r1) > b) return false;
            ops[i].op = IR_NOP;
            return true;
        }
        case IR_MOV_RR32: case IR_MOVZX_RR16: case IR_MOVZX_RR8: {
            if (!o2f_gpr(o.r1) || !o2f_gpr(o.r2) || o2h_bits(ops, c_s, i, o.r2) > (o.op == IR_MOV_RR32 ? 32u : o.op == IR_MOVZX_RR16 ? 16u : 8u)) return false;
            if (o.r1 == o.r2) ops[i].op = IR_NOP; else ops[i].op = IR_MOV_RR64;
            return true;
        }
        case IR_MOV_RR64: {
            // `mov S32,D; ...; mov D,S` with both unchanged in between: D holds the low half already
            const uint8_t D = o.r1, S = o.r2;
            if (D == S || !o2f_gpr(D) || !o2f_gpr(S)) return false;
            O2FSpan s;
            const uint32_t j = o2f_def(ops, c_s, i, S, s, 8);
            if (j == 0xFFFFFFFFu || ops[j].op != IR_MOV_RR32 || ops[j].r1 != S || ops[j].r2 != D || (s.def & O2_G(D))) return false;
            uint32_t k = i + 1u;
            bool ok = false;
            for (; k < c_e && k < i + 40u; k++) {
                if (!(L[k] & O2_G(D))) { ok = true; break; }
                const IrOp q = ops[k];
                if ((q.flags & 1u) || q.op == IR_CLABEL) return false;
                if (q.op == IR_NOP || q.op == IR_FRAME_KILL) continue;
                const O2Du d = o2_du(q);
                if ((d.prop & (O2P_BAIL | O2P_CALL | O2P_STOP)) || ((d.use & O2_G(D)) && (o2_upper_use(q, 0xFFFFu, true) & O2_G(D)))) return false;
                if (d.prop & O2P_BRANCH) { const uint32_t t = (uint32_t)q.imm; if (t >= n || (L[t] & O2_G(D))) return false; }
                if (d.def & O2_G(D)) { ok = true; break; }
            }
            if (!ok && !(k == c_e && k < n && !(L[k] & O2_G(D)))) return false;
            for (uint32_t x = j + 1u; x <= i; x++) L[x] |= O2_G(D);
            ops[i].op = IR_NOP;
            return true;
        }
        default: return false;
    }
}

// ---- O2H_BLSR at op i: `and D,T` (either way round) with T = X - 1 ----
__host__ __device__ inline bool o2h_blsr(IrOp* ops, const uint32_t* L, uint32_t n, uint32_t c_s, uint32_t c_e, uint32_t i) {
    const IrOp o = ops[i];
    const bool w64 = o.op == IR_AND_RR64;
    if ((o.flags & 0x30u) || o.r1 == o.r2 || !o2f_gpr(o.r1) || !o2f_gpr(o.r2)) return false;
    const uint32_t lo = (i + 1u < n) ? L[i + 1u] : O2_ALL;
    for (int t = 0; t < 2; t++) {
        const uint8_t T = t ? o.r1 : o.r2, X = t ? o.r2 : o.r1;
        if (!t && (lo & O2_G(T))) continue;
        O2FSpan s;
        const uint32_t j = o2f_def(ops, c_s, i, T, s, 10);
        if (j == 0xFFFFFFFFu || (s.use & O2_G(T)) || (s.def & O2_G(X)) || (ops[j].flags & 0x30u)) continue;
        const IrOp d = ops[j];
        if (d.r1 != T || d.r2 != X || (int32_t)(uint32_t)d.imm != -1 || ir_has_idx(d) || !(d.op == IR_LEA || (d.op == IR_LEA32 && !w64))) continue;
        // (blsr leaves another carry than `and`; ZF and SF are those of the result)
        if (!o2k_flag_readers(ops, L, n, c_e, i, O2K_CC_EQ | (1u << 8) | (1u << 9))) continue;
        ops[i] = IrOp{(uint8_t)(w64 ? IR_BLSR64 : IR_BLSR32), o.r1, X, o.flags, 0u, 0ull};
        ops[j].op = IR_NOP;
        return true;
    }
    return false;
}
// `cmp x,0` read by one jump on above / below-or-equal: a test, and not-equal / equal. If the op in front has just made x, its flags do.
__host__ __device__ inline bool o2h_cmp0(IrOp* ops, uint32_t* L, uint32_t n, uint32_t c_s, uint32_t c_e, uint32_t i) {
    const IrOp o = ops[i];
    const bool cmp = o.op == IR_CMP_RI64 || o.op == IR_CMP_RI32, w64 = o.op == IR_CMP_RI64 || o.op == IR_TEST_RR64;
    if (!o2f_gpr(o.r1) || (o.flags & 0x31u)) return false;
    if (cmp ? (uint32_t)o.imm != 0u : o.r1 != o.r2) return false;
    bool chg = false;
    if (!o2k_flag_readers(ops, L, n, c_e, i, O2K_CC_EQ)) {
        uint32_t k = i + 1u;
        while (k < c_e && ops[k].op == IR_NOP && !(ops[k].flags & 1u)) k++;
        if (k >= c_e || k + 1u >= n || ops[k].op != IR_JCC || (ops[k].flags & 1u) || (ops[k].r1 != 6u && ops[k].r1 != 7u)) return false;
        const uint32_t t = (uint32_t)ops[k].imm;
        if (t >= n || ((L[t] | L[k + 1u]) & O2_FLAGS)) return false;
        ops[k].r1 = ops[k].r1 == 7u ? CC_NE : CC_E;
        chg = true;
    }
    if (cmp) { ops[i] = IrOp{(uint8_t)(w64 ? IR_TEST_RR64 : IR_TEST_RR32), o.r1, o.r1, o.flags, 0u, 0ull}; chg = true; }
    O2FSpan s;
    const uint32_t j = o2f_def(ops, c_s, i, o.r1, s, 8);
    if (j == 0xFFFFFFFFu || (s.def & O2_FLAGS) || s.mayfl || ops[j].r1 != o.r1) return chg;
    bool d64;
    switch (ops[j].op) {
        case IR_AND_RR64: case IR_AND_RI64: case IR_OR_RR64: case IR_OR_RI64: case IR_XOR_RR64: case IR_XOR_RI64: case IR_ADD_RR64: case IR_ADD_RI64:
        case IR_SUB_RR64: case IR_SUB_RI64: case IR_BLSR64: d64 = true; break;
        case IR_AND_RR32: case IR_AND_RI32: case IR_OR_RR32: case IR_OR_RI32: case IR_XOR_RR32: case IR_XOR_RI32: case IR_ADD_RR32: case IR_ADD_RI32:
        case IR_SUB_RR32: case IR_SUB_RI32: case IR_BLSR32: d64 = false; break;
        default: return chg;
    }
    // (a 32-bit result is zero-extended: both widths of the test see the same zero; a 64-bit one only the wide test)
    if (d64 && !w64) return chg;
    for (uint32_t x = j + 1u; x <= i; x++) L[x] |= O2_FLAGS;
    ops[i].op = IR_NOP;
    return true;
}

// ---- O2H_MULSH at op i: `imul A,B` with one a constant and the other just shifted left ----
__host__ __device__ inline bool o2h_mulsh(IrOp* ops, const uint32_t* L, uint32_t n, uint32_t c_s, uint32_t i) {
    const IrOp o = ops[i];
    const bool w64 = o.op == IR_IMUL_RR64 || o.op == IR_IMUL_RRI64, ri = o.op == IR_IMUL_RRI64 || o.op == IR_IMUL_RRI32;
    if ((o.flags & 0x30u) || !o2f_gpr(o.r1) || !o2f_gpr(o.r2)) return false;
    const uint32_t lo = (i + 1u < n) ? L[i + 1u] : O2_ALL;
    if (lo & O2_FLAGS) return false;
    for (int t = 0; t < (ri ? 1 : 2); t++) {
        const uint8_t X = ri ? o.r2 : t ? o.r2 : o.r1, K = t ? o.r1 : o.r2;      // x shifted; the constant
        if (X != o.r1 && (lo & O2_G(X))) continue;
        uint64_t v = (uint64_t)(int64_t)(int32_t)(uint32_t)o.imm; uint32_t j1 = 0xFFFFFFFFu, j2 = 0xFFFFFFFFu;
        if (!ri) {
            if (o.r1 == o.r2 || (K != o.r1 && (lo & O2_G(K))) || !o2f_const(ops, L, n, c_s, i, K, v, j1, j2) || j2 != 0xFFFFFFFFu) continue;
        }
        O2FSpan s;
        const uint32_t j = o2f_def(ops, c_s, i, X, s, 10);
        if (j == 0xFFFFFFFFu || (s.use & (O2_G(X) | O2_FLAGS)) || ops[j].r1 != X) continue;
        uint32_t c = ops[j].r2;
        if (ops[j].op == IR_SHL_I64) c &= 63u; else if (ops[j].op == IR_SHL_I32 && !w64) c &= 31u; else continue;
        if (c == 0u || (!w64 && c > 31u)) continue;
        v <<= c;
        if (!w64) v = (uint64_t)(int64_t)(int32_t)(uint32_t)v;
        if (v == 0ull) continue;                     // (a 0 is made with `xor`, which writes EFLAGS)
        if (ri) { if (!o2_fits32((int64_t)v)) continue; ops[i].imm = v; }
        else { ops[j1].op = w64 ? IR_MOV_RI64 : IR_MOV_RI32; ops[j1].imm = w64 ? v : (uint64_t)(uint32_t)v; }
        ops[j].op = IR_NOP;
        return true;
    }
    return false;
}

__host__ __device__ inline void o2h_op(IrOp* ops, uint32_t* L, uint32_t n, uint32_t c_s, uint32_t c_e, uint32_t i, uint32_t tgt) {
    switch (ops[i].op) {
        case IR_IMUL_RR64: case IR_IMUL_RR32: if (tgt & O2H_MULSH) o2h_mulsh(ops, L, n, c_s, i); break;
        case IR_IMUL_RRI64: case IR_IMUL_RRI32:
            if (tgt & O2H_MULSH) o2h_mulsh(ops, L, n, c_s, i);
            if (tgt & O2H_WIDTH) o2h_width(ops, L, n, c_s, c_e, i);
            break;
        case IR_MOV_MR8: case IR_MOV_MR16: case IR_MOV_MR32: case IR_AND_RI32: case IR_AND_RI64: case IR_MOV_RR32: case IR_MOVZX_RR16: case IR_MOVZX_RR8: case IR_MOV_RR64:
            if (tgt & O2H_WIDTH) o2h_width(ops, L, n, c_s, c_e, i);
            break;
        case IR_AND_RR64: case IR_AND_RR32:
            if ((tgt & O2H_BLSR) && (tgt & O2_TGT_BMI2)) o2h_blsr(ops, L, n, c_s, c_e, i);
            break;
        case IR_CMP_RI64: case IR_CMP_RI32: case IR_TEST_RR64: case IR_TEST_RR32:
            if (tgt & O2H_BLSR) o2h_cmp0(ops, L, n, c_s, c_e, i);
            break;
        default: break;
    }
}
