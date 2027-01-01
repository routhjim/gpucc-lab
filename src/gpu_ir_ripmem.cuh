#pragma once
// ============================================================
// The address of a named object in the operand (O2_SW_RIPMEM; GPUCC_RIPMEM=0 switches it off). docs/latefold.md.
// Included by gpu_ir_opt2.cuh; opt2_tail calls o2n_stage as the very last step.
//
//     lea g(%rip),R ; movzwl (%rcx..R),D  (R dead)       ->   movzwl g(%rip),D
//
// IR_LEA_RIP_RELOC of a symbol, and every access through R until R is dead: plain loads and stores, and the combiner's operations with a
// memory operand. They must all lie behind it in the same straight run, without an index or a segment, and nothing else may read R. The access
// becomes IR_RIPMEM, which names the symbol itself. The lea stays, with IR_SYM_FOLDED: the GPU's encoder emits nothing for it, and whoever
// collects the symbols of a function still finds this one. The host's assemblers, which get the symbol by name, emit the lea and ir_ripmem_plain().
// Addresses from the GOT stay: the operand would need a second load.
// ============================================================
#define O2N_USES 4u     // accesses folded at most per address
#define O2N_SPAN 40u    // ops looked at behind it

__device__ __forceinline__ bool o2n_cand(const IrOp& o) { return o.op == IR_LEA_RIP_RELOC && o.r2 == REL_SYM && o.r1 < 16u && o.aux == 0u && !(o.imm & IR_SYM_FOLDED); }

template <class SY>
__device__ __noinline__ void o2n_stage(SY& sy, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ L, O2Pre* __restrict__ P, uint32_t c_s, uint32_t c_e) {
    uint32_t my_any = 0u;
    for (uint32_t i = c_s; i < c_e; i++) if (o2n_cand(ops[i])) { my_any = 1u; break; }
    if (!sy.any(my_any != 0u)) return;
    if (!o2l_liveness(sy, ops, n, L, P, c_s, c_e)) return;
    sy.sync();
    for (uint32_t i = c_s; i < c_e; i++) {
        const IrOp a = ops[i];
        if (!o2n_cand(a)) continue;
        const uint8_t r = a.r1;
        uint32_t at[O2N_USES], nu = 0u; bool ok = false;
        for (uint32_t y = i + 1u; y < c_e && y < i + O2N_SPAN; y++) {       // (another lane's ops may be changing)
            if (!(L[y] & O2_G(r))) { ok = nu != 0u; break; }
            const IrOp o = ops[y];
            if ((o.flags & 1u) || o.op == IR_CLABEL) break;
            if (o.op == IR_NOP || o.op == IR_FRAME_KILL) continue;
            const IrOp q = ir_ripmem_plain(o);
            const O2Du du = o2_du(q);
            if (du.prop & (O2P_BAIL | O2P_STOP | O2P_BRANCH | O2P_CALL)) break;
            if (!(du.use & O2_G(r))) continue;
            if (o.op == IR_RIPMEM) {                                       // (one that was folded does not read its base any more, but it may store r: `p = &x;`)
                if (o.r1 == r && (o2m_kind(q.op) == 3u || ir_k_r1_gpr(q.op))) break;
                continue;
            }
            const uint32_t mk = o2m_kind(o.op);
            const bool st = mk >= 3u, k = ir_is_k(o.op);
            if ((mk == 0u && !k) || (o.flags & 0xF0u) || o.aux != 0u || (st ? o.r1 : o.r2) != r) break;
            // the register operand must be another one, unless the access only writes it
            if (st ? (mk == 3u && o.r2 == r) : (k && !ir_is_k_mi(o.op) && o.r1 == r && (du.use & ~du.def & O2_G(r)) != 0u)) break;
            if (k && !ir_is_k_mi(o.op) && o.r1 == r && !(o.op >= IR_ADDSD_XM && o.op <= IR_UCOMISS_XM)) break;
            const int32_t d = (int32_t)(int64_t)o.imm;
            if (d < -0x7000000 || d > 0x7000000 || nu == O2N_USES) break;
            at[nu++] = y;
            if (du.def & O2_G(r)) { ok = true; break; }                    // mov (%rax),%rax
        }
        if (!ok) continue;
        for (uint32_t u = 0u; u < nu; u++) {
            const IrOp o = ops[at[u]];
            const bool st = o2m_kind(o.op) >= 3u;
            ops[at[u]] = IrOp{IR_RIPMEM, st ? o.r2 : o.r1, o.op, o.flags, ((uint32_t)o.imm & 0x0FFFFFFFu) | ((uint32_t)r << 28),
                              (o.imm & 0xFFFFFFFF00000000ull) | (uint32_t)a.imm};
        }
        ops[i].imm = a.imm | IR_SYM_FOLDED;
    }
    sy.sync();
}
