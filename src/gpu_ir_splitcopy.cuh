#pragma once
// ============================================================
// A copy of 8 bytes into a local of which only parts are read is made in two halves (O2_SW_SPLIT; GPUCC_SPLITCOPY=0 switches it off). docs/gaps.md.
// Included by gpu_ir_opt2.cuh; opt2_run calls o2sc_stage while the fact words of the accesses are still there.
//
//     struct { int find; unsigned bits; } const t = table[symbol];      mov r,[table + symbol * 8]; mov [t],r;   then  mov e,[t + 4]  and  movsxd f,[t]
//
// Small structures are copied 8 bytes at a time. The stages that give frame slots a register want one width for a slot, so such a local stayed in memory, and
// on Zen 4 a load of the upper half waits until the store has left the store buffer. With two loads and two stores of 4 bytes each half is a slot of its own.
//
// The same bytes are written, so this is right whatever else touches the local; what the rest of this file decides is whether it pays:
//   - from the copy on, as the code is laid out, to the end of the local's scope or the next store into it, it is read in parts only, its upper half
//     among them, and its address is not taken (places in the frame are used again by other locals, so the rest of the function says nothing);
//   - the copy is a load and a store next to each other, and nothing volatile was named in the statement (IRF_NONVOL: the number of accesses changes);
//   - two IR_NOP in the same straight run make room for the two ops.
// ============================================================
#define O2SC_REACH 400u      // how far away the room may be, in IR ops
#define O2SC_LOOK  1000u     // how far the reads are looked for, in IR ops

// What is read of the 8 bytes at [rbp + d], written by op j
__device__ __noinline__ bool o2sc_parts(const IrOp* ops, uint32_t n, uint32_t j, int64_t d) {
    bool upper = false;
    for (uint32_t x = j + 1u; x < n && x - j <= O2SC_LOOK; x++) {
        const IrOp o = ops[x];
        const int64_t m = (int64_t)(int32_t)(int64_t)o.imm;
        if (o.op == IR_FRAME_KILL) { if (o.r1 == 0u && d < m) return upper; continue; }
        if (o.op == IR_LEA) {
            if (o.r2 != RBP) continue;
            int32_t cd; uint32_t cs; o2_lea_cover(o, cd, cs);
            if (cs == 0u || (cd < d + 8 && d < (int64_t)cd + (int64_t)cs)) return false;
            continue;
        }
        if (!ir_is_mem_op(o.op)) continue;
        const uint32_t mk = o2m_kind(o.op), w = mk ? o2m_width(o.op) : 32u;
        if (mk ? (mk >= 3u ? o.r1 : o.r2) != RBP : (o.r1 != RBP && o.r2 != RBP)) continue;
        if (!(m < d + 8 && d < m + (int64_t)w) && !ir_has_idx(o)) continue;
        if (mk == 3u && w == 8u && m == d && !ir_has_idx(o)) return upper;
        if (mk == 0u || ir_has_idx(o) || ((m & 3ll) + w) > 4ll) return false;
        if (mk <= 2u && m >= d + 4) upper = true;
    }
    return upper;
}
// The op that loads what the store at op j writes, or n: in front of it, with nothing in between.
__device__ __forceinline__ uint32_t o2sc_load(const IrOp* ops, const uint32_t* F, uint32_t n, uint32_t j) {
    const IrOp s = ops[j];
    if (s.op != IR_MOV_MR64 || s.r1 != RBP || s.r2 > 15u || ir_has_idx(s) || (s.flags & 0x31u) || ((int64_t)s.imm & 3ll) || (int64_t)s.imm > -8ll || !irf_nonvol(F[j])) return n;
    uint32_t i = j;
    while (i != 0u && j - i < 8u) {
        i--;
        if (ops[i].op == IR_NOP && !(ops[i].flags & 1u)) continue;
        const IrOp l = ops[i];
        return l.op == IR_MOV_RM64 && l.r1 == s.r2 && !(l.flags & 0x30u) && irf_nonvol(F[i]) && l.r1 != RBP && l.r1 != RSP && o2_fits32((int64_t)l.imm + 4) ? i : n;
    }
    return n;
}
// Makes room for two ops right behind op j; the ops between it and the room move.
__device__ __noinline__ bool o2sc_room(IrOp* __restrict__ ops, uint32_t* __restrict__ F, uint32_t n, uint32_t j) {
    uint32_t at[2], k = 0u;
    for (uint32_t x = j + 1u; x < n && x - j < O2SC_REACH && k < 2u; x++) {
        if ((ops[x].flags & 1u) || ops[x].op == IR_CLABEL || (x + 1u < n && o2u_end(ops[x]))) break;
        if (ops[x].op == IR_NOP) at[k++] = x;
    }
    if (k < 2u) return false;
    uint32_t w = at[1];
    for (uint32_t x = at[1]; x-- > j + 1u;) {
        if (x == at[0]) continue;
        ops[w] = ops[x]; F[w] = F[x]; w--;
    }
    return true;
}
// Returns whether the function changed. L and P are made anew then.
template <class SY>
__device__ __noinline__ bool o2sc_stage(SY& sy, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ L, O2Pre* __restrict__ P, uint32_t* __restrict__ S,
                                       uint32_t* __restrict__ F, uint32_t c_s, uint32_t c_e) {
    uint32_t my = 0u;
    for (uint32_t i = c_s; i < c_e; i++) S[O2S_W * i] = 0u;      // 1: a copy to be split (an op that moves was looked at before)
    for (uint32_t i = c_s; i < c_e; i++) if (ops[i].op == IR_MOV_MR64 && o2sc_load(ops, F, n, i) != n && o2sc_parts(ops, n, i, (int64_t)ops[i].imm)) { my = 1u; S[O2S_W * i] = 1u; }
    if (!sy.any(my != 0u)) return false;
    // (liveness is looked at in front of the first change; a run belongs to the lane that holds its first op)
    o2l_marks(sy, ops, n, c_s, c_e);
    if (!o2l_liveness(sy, ops, n, L, P, c_s, c_e)) { for (uint32_t i = c_s; i < c_e; i++) L[i] = O2_ALL; sy.sync(); return false; }
    sy.sync();
    uint32_t my_chg = 0u;
    for (uint32_t t = c_s; t < c_e; t++) {
        if (t != 0u && !(ops[t].flags & 1u) && ops[t].op != IR_CLABEL && !o2u_end(ops[t - 1u])) continue;
        uint32_t e = t + 1u;
        if (!o2u_end(ops[t])) while (e < n && !(ops[e].flags & 1u) && ops[e].op != IR_CLABEL) { e++; if (o2u_end(ops[e - 1u])) break; }
        // from the end back: what has moved lies behind, and L fits what is in front
        for (uint32_t j = e; j-- > t;) {
            if (!S[O2S_W * j]) continue;
            const uint32_t i = o2sc_load(ops, F, n, j);
            if (i == n || i < t || j + 1u >= e) continue;
            const IrOp l = ops[i], s = ops[j];
            // the upper half first, in the same register if the address does not need it; then the lower one, or all 8 bytes again if somebody reads the register
            const uint32_t out = L[j + 1u], adr = O2_G(l.r2 & 15u) | (ir_has_idx(l) ? O2_G(ir_idx_reg(l)) : 0u);
            uint8_t T = l.r1;
            if (adr & O2_G(T)) {
                static const uint8_t FREE[9] = {RAX, RCX, RDX, RSI, RDI, R8, R9, R10, R11};
                uint32_t k = 0u;
                while (k < 9u && ((out | L[i] | adr) & O2_G(FREE[k]))) k++;
                if (k == 9u) continue;
                T = FREE[k];
            }
            if (!o2sc_room(ops, F, n, j)) continue;
            IrOp a = l, b = s;
            const uint32_t fl = F[i], fs = F[j];
            a.op = IR_MOV_RM32; a.r1 = T; a.imm = (uint64_t)((int64_t)l.imm + 4); ops[i] = a;
            b.op = IR_MOV_MR32; b.r2 = T; b.imm = (uint64_t)((int64_t)s.imm + 4); b.flags = 0u; ops[i + 1u] = b; F[i + 1u] = fs;
            a = l; b = s; b.op = IR_MOV_MR32; a.flags = l.flags & (uint8_t)~9u;
            if (!(out & O2_G(l.r1))) a.op = IR_MOV_RM32;
            // (between i and j there are only NOPs)
            for (uint32_t x = i + 2u; x < j; x++) ops[x] = IrOp{IR_NOP, 0, 0, 0, 0u, 0ull};
            uint32_t q = j - i >= 2u ? j : j + 1u;
            ops[q] = a; F[q] = fl; q++;
            ops[q] = b; F[q] = fs; q++;
            while (q < j + 3u) { ops[q] = IrOp{IR_NOP, 0, 0, 0, 0u, 0ull}; q++; }
            my_chg = 1u;
        }
    }
    if (!sy.any(my_chg != 0u)) return false;
    o2l_marks(sy, ops, n, c_s, c_e);
    if (!o2l_liveness(sy, ops, n, L, P, c_s, c_e)) for (uint32_t i = c_s; i < c_e; i++) L[i] = O2_ALL;
    sy.sync();
    return true;
}
