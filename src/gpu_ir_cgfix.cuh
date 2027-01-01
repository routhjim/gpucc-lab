#pragma once
// ============================================================
// cgfix: late, chunk-local clean-ups of what the code generator emits for pointer steps and counted
// loops. Included by gpu_ir_opt2.cuh in front of opt2_run; each pass has its own bit in GPUCC_OPT2B
// (24 and up). None needs liveness: each looks at one straight run of ops, that is a run without a
// branch target inside and without a branch, and changes it in place (IR indices are branch targets).
// ============================================================
#define O2B_CG_BUMP   (1u << 24)   // passes2: several steps of one pointer in a straight run become one

// ---- pointer steps ----
// `*d++ = *s++; *d++ = *s++;` with d and s in registers arrives here as
//     lea d,[d+1]; lea s,[s+1]; movzx eax,[s-1]; mov [d-1],al; lea d,[d+1]; lea s,[s+1]; ...
// one step per access. When nothing between two steps of a register R reads or writes R except as the
// base of memory operands (and of other `lea`s), the first step is dropped, the displacements in
// between take it up and the second step does both: `movzx eax,[s]; mov [d],al; movzx eax,[s+1]; ...;
// lea d,[d+2]; lea s,[s+2]`. `lea` leaves EFLAGS alone, so nothing else changes. The run must not
// contain a branch target after the first step (a path that joins there has taken no step) and no
// branch between the steps (a path that leaves there must see the first step).
__host__ __device__ __forceinline__ bool cgf_is_step(const IrOp& o) {
    return o.op == IR_LEA && o.r1 == o.r2 && o.r1 != RSP && o.r1 != RBP && (o.flags & 0x30u) == 0u;
}
// `add r,1` and `sub r,1` are steps as well if nobody reads the flags they set: then some op behind them in the same straight run writes all flags
// before any reads them. They become the `lea` that says the same.
__device__ __noinline__ bool cgf_add_step(const IrOp* __restrict__ ops, uint32_t i, uint32_t c_e, IrOp& as) {
    const IrOp o = ops[i];
    if ((o.op != IR_ADD_RI64 && o.op != IR_SUB_RI64) || o.r1 == RSP || o.r1 == RBP || (o.flags & 0x30u)) return false;
    const int64_t k = (int64_t)(int32_t)(int64_t)o.imm;
    if (o.op == IR_SUB_RI64 && !o2_fits32(-k)) return false;
    for (uint32_t j = i + 1u; j < c_e && j < i + 64u; j++) {
        const IrOp q = ops[j];
        if (q.flags & 1u) return false;
        if (q.op == IR_NOP || q.op == IR_FRAME_KILL) continue;
        if (q.op == IR_CLABEL || q.op == IR_JTAB) return false;
        const O2Du du = o2_du(q);
        if ((du.use & O2_FLAGS) || (du.prop & (O2P_BRANCH | O2P_STOP | O2P_BAIL))) return false;
        if (!(du.def & O2_FLAGS)) continue;
        as = IrOp{IR_LEA, o.r1, o.r1, o.flags, 0u, (uint64_t)(o.op == IR_SUB_RI64 ? -k : k)};
        return true;
    }
    return false;
}
__device__ inline void cgf_bump_chunk(IrOp* __restrict__ ops, uint32_t c_s, uint32_t c_e) {
    for (uint32_t i = c_s; i < c_e; i++) {
        IrOp o = ops[i];
        if (!cgf_is_step(o) && !cgf_add_step(ops, i, c_e, o)) continue;
        const uint8_t R = o.r1;
        const uint32_t rb = O2_G(R);
        const int64_t K = (int64_t)(int32_t)(int64_t)o.imm;
        uint32_t use[12]; uint32_t nu = 0u; uint32_t second = UINT32_MAX; IrOp sec{};
        for (uint32_t j = i + 1u; j < c_e && j < i + 64u; j++) {
            const IrOp q = ops[j];
            if (q.flags & 1u) break;                       // reached from elsewhere
            if (q.op == IR_NOP || q.op == IR_FRAME_KILL) continue;
            if (q.op == IR_CLABEL || q.op == IR_JTAB || q.op == IR_VEX) break;
            const O2Du du = o2_du(q);
            if (du.prop & (O2P_BRANCH | O2P_STOP | O2P_BAIL)) break;
            if (!((du.use | du.def) & rb)) continue;
            if (cgf_is_step(q) && q.r1 == R) { second = j; sec = q; break; }
            if (q.r1 == R && cgf_add_step(ops, j, c_e, sec)) { second = j; break; }
            if ((du.def & rb) || (q.flags & 0x30u) || nu >= 12u) break;
            const bool st = (q.op == IR_MOV_MR64 || q.op == IR_MOV_MR32 || q.op == IR_MOV_MR16 || q.op == IR_MOV_MR8 ||
                             q.op == IR_MOVSD_MX || q.op == IR_MOVSS_MX);
            const bool ld = !st && (ir_is_mem_op(q.op) || q.op == IR_LEA);
            if (!st && !ld) break;
            if (ir_k_r1_gpr(q.op) && q.r1 == R) break;     // combiner op that also reads R as its register operand
            if ((st ? q.r1 : q.r2) != R || (st && (q.op == IR_MOV_MR64 || q.op == IR_MOV_MR32 || q.op == IR_MOV_MR16 || q.op == IR_MOV_MR8) && q.r2 == R)) break;
            if (ir_has_idx(q) && ir_idx_reg(q) == R) break;
            if (!o2_fits32(K + (int64_t)(int32_t)(int64_t)q.imm)) break;
            use[nu++] = j;
        }
        if (second == UINT32_MAX) continue;
        const int64_t K2 = K + (int64_t)(int32_t)(int64_t)sec.imm;
        if (!o2_fits32(K2)) continue;
        for (uint32_t u = 0; u < nu; u++) {
            IrOp& q = ops[use[u]];
            q.imm = ir_set_disp(q, K + (int64_t)(int32_t)(int64_t)q.imm);   // (a memory-immediate op keeps its immediate)
        }
        sec.imm = (uint64_t)K2;
        if (K2 == 0) sec.op = IR_NOP;
        ops[second] = sec;
        ops[i].op = IR_NOP;
    }
}
