#pragma once
// ============================================================
// Early exits in front of the prologue. Included by gpu_ir_opt2.cuh; opt2_run calls o2e_stage once, as its very last step
// (hosted code only; GPUCC_EARLY_EXIT=0 switches it off).
//
// `if (p == NULL) return 0;` at the top of a function that needs a frame and saved registers costs the whole prologue and
// epilogue on a path that uses neither. Recursive functions over trees take that path in half of their calls. The ops of
//     P  push rbp; mov rbp,rsp; sub rsp,N + saves  (or the pushes of a frameless function)
//     C  moves of the parameters to their registers or slots
//     F  the compare                      jcc T
//     X  the return value; jmp exit       T: ...
// are put into the order  F; jcc P'; X; ret; P'; C  and run on into T. The other form, `jcc exit` with the body behind it, needs
// a free slot for the `ret` (and for a copy of the exit's ops). Nothing is inserted: the ops are permuted inside the
// slots from the function's first op to T, or the function stays as it is.
//
// Conditions: no jump enters the slots; F reads registers as the caller passed them (nothing C writes) and memory only through
// them; X and the return read nothing C writes and X does not write; X touches no register the caller owns; C is plain (no call, no store outside the frame);
// the flags of F are not read behind T.
// ============================================================
#define O2E_WIN 64u
#define O2E_OPS 14

__device__ inline bool o2e_nop(const IrOp& o) { return o.op == IR_NOP || o.op == IR_FRAME_KILL; }

// Follows the straight path from op t to a RET. x[0..nx) = the ops in front of it, without IR_LEAVE. False: not such a path.
__device__ inline bool o2e_path(const IrOp* __restrict__ ops, uint32_t n, uint32_t t, uint32_t cdef, IrOp* x, uint32_t& nx, IrOp& ret, uint32_t& behind) {
    nx = 0u; behind = 0u;
    const uint32_t bad = O2_G(RSP) | O2_G(RBP) | O2_CALLEE_SAVED;
    bool left = false;
    uint32_t xdef = 0u;
    for (uint32_t steps = 0; steps < 40u && t < n; steps++) {
        const IrOp o = ops[t];
        if (o2e_nop(o)) { t++; continue; }
        if (o.op == IR_JMP) {
            if ((o.flags & 0x30u) || o.aux != 0u || (uint32_t)o.imm <= t) return false;
            if (!behind) behind = t + 1u;
            t = (uint32_t)o.imm; continue;
        }
        if (o.op == IR_LEAVE) { left = true; t++; continue; }
        if (o.op == IR_RET) {
            // (the return value may be one of the things C writes: `unsigned h = 5; for (...) ...; return h;` with h in RAX all along)
            if (o2_du(o).use & cdef & ~xdef & ~bad) return false;
            ret = o; ret.flags = 0; if (!behind) behind = t + 1u; return left;
        }
        const O2Du du = o2_du(o);
        if (left || nx >= 4u || o.op == IR_CLABEL || (du.prop & (O2P_BAIL | O2P_CALL | O2P_STOP | O2P_BRANCH)) || !(du.prop & O2P_PURE)) return false;
        if (((du.use | o2_wr(du)) & bad) || (du.use & cdef & ~xdef) || ((du.use & O2_FLAGS) && !(xdef & O2_FLAGS))) return false;
        xdef |= du.def;
        x[nx] = o; x[nx].flags &= (uint8_t)~9u; nx++;
        t++;
    }
    return false;
}

// The new order of the first `return value` ops, out[0..no); 0: the function stays as it is. (Functions of their own, and called
// by one lane: inlined into opt2_run they make the register allocator run into the defect of docs/amd-toolchain.md.)
__device__ __noinline__ uint32_t o2e_plan(const IrOp* __restrict__ ops, uint32_t n, IrOp* out, uint32_t& no) {
    uint32_t win = 0u;
    do {
        IrOp pc[O2E_OPS]; uint32_t np = 0u;            // P, then C
        uint32_t i = 0u, stage = 0u, cdef = 0u, fi = O2E_WIN;
        IrOp f{};
        bool ok = true;
        for (; i < n && i < O2E_WIN; i++) {
            const IrOp o = ops[i];
            if ((i != 0u && (o.flags & 1u)) || o.op == IR_CLABEL) { ok = false; break; }
            if (o2e_nop(o)) continue;
            if (o.op == IR_JCC) break;
            if (np >= (uint32_t)O2E_OPS - 1u) { ok = false; break; }
            if (stage == 0u) {
                if (o.op == IR_PROLOGUE_SUB_RSP) stage = 1u;
                else if (!((o.op == IR_PUSH && o.r1 == RBP && np == 0u) || (o.op == IR_MOV_RR64 && o.r1 == RBP && o.r2 == RSP && np == 1u))) { ok = false; break; }
                pc[np] = o; pc[np].flags = 0; np++;
                continue;
            }
            const O2Du du = o2_du(o);
            if (du.prop & (O2P_BAIL | O2P_CALL | O2P_STOP | O2P_BRANCH)) { ok = false; break; }
            if (o2_wr(du) & O2_FLAGS) {
                // the compare: the only op that writes flags
                if (f.op != IR_NOP || o2_wr(du) != O2_FLAGS || (du.prop & O2P_MAYFLAGS) || (du.use & (cdef | O2_FLAGS | O2_G(RSP) | O2_G(RBP)))) { ok = false; break; }
                f = o; f.flags &= (uint8_t)~9u; fi = i;
                continue;
            }
            if (!(du.prop & O2P_PURE)) {
                // a parameter stored to its slot (loads would have to stay behind it: only stores and register moves here)
                const bool st = (o.op == IR_MOV_MR64 || o.op == IR_MOV_MR32 || o.op == IR_MOV_MR16 || o.op == IR_MOV_MR8 || o.op == IR_MOVSD_MX || o.op == IR_MOVSS_MX);
                if (!st || o.r1 != RBP || ir_has_idx(o)) { ok = false; break; }
            }
            cdef |= du.def;
            pc[np] = o; pc[np].flags &= (uint8_t)~9u; np++;
        }
        if (!ok || stage == 0u || f.op == IR_NOP || i >= n || i >= O2E_WIN) break;
        const IrOp j = ops[i];
        if (j.r1 > 15u || (j.flags & 0x30u) || j.aux != 0u) break;
        const uint32_t tgt = (uint32_t)j.imm;
        IrOp x[4], ret{}; uint32_t nx = 0u, behind = 0u, cont = 0u; uint8_t cc = 0, odds = j.r2;
        if (tgt <= i || tgt >= n) break;
        bool form = false;
        if (o2e_path(ops, n, i + 1u, cdef, x, nx, ret, behind)) {
            // `jcc T; X; jmp exit; T:`   (nothing but dead ops between the jump and T, and no way into X)
            form = tgt >= behind && tgt <= O2E_WIN;
            for (uint32_t k = i + 1u; k < tgt && form; k++) if ((k >= behind && !o2e_nop(ops[k])) || (ops[k].flags & 1u)) form = false;
            if (form) { win = cont = tgt; cc = j.r1; }
        }
        if (!form && o2e_path(ops, n, tgt, cdef, x, nx, ret, behind)) {
            // `jcc exit`: the slots up to the next op of the body
            uint32_t k = i + 1u;
            while (k < n && k < O2E_WIN && o2e_nop(ops[k]) && !(ops[k].flags & 1u)) k++;
            form = true; win = cont = k; cc = (uint8_t)(j.r1 ^ 1u); odds = ir_odds_inv(odds);
        }
        if (!form) { win = 0u; break; }
        no = 0u;
        const uint32_t need = 3u + nx + np;
        if (need > win) { win = 0u; break; }
        // the flags must be dead at `cont`
        bool dead = false;
        for (uint32_t k = cont, c = 0u; k < n && k < cont + 256u && c < 40u; k++) {     // (c: ops that are code. A zero made by `pxor` writes no flags)
            if (o2e_nop(ops[k])) continue;
            c++;
            const O2Du du = o2_du(ops[k]);
            if ((du.use & O2_FLAGS) || (du.prop & (O2P_BRANCH | O2P_BAIL))) break;
            if ((o2_wr(du) & O2_FLAGS) && !(du.prop & O2P_MAYFLAGS)) { dead = true; break; }
            if (du.prop & (O2P_CALL | O2P_STOP)) { dead = true; break; }
        }
        if (!dead) { win = 0u; break; }
        (void)fi;
        out[no++] = f;
        out[no++] = IrOp{IR_JCC, cc, odds, 1u, 0u, 0ull};      // (target filled in below)
        for (uint32_t k = 0; k < nx; k++) out[no++] = x[k];
        out[no++] = ret;
        out[1].imm = (uint64_t)no; out[1].flags = 0u;
        for (uint32_t k = 0; k < np; k++) out[no++] = pc[k];
        out[no - np].flags |= 1u;
    } while (false);
    return win;
}

template <class SY>
__device__ __noinline__ void o2e_stage(SY& sy, uint32_t lane, IrOp* __restrict__ ops, uint32_t n, uint32_t c_s, uint32_t c_e) {
    IrOp out[O2E_OPS + 6]; uint32_t no = 0u, win = 0u;
    if (lane == 0u) win = o2e_plan(ops, n, out, no);
    win = sy.max_all(win);
    if (win == 0u) return;
    uint32_t my_in = 0u;
    for (uint32_t i = (c_s > win ? c_s : (c_e < win ? c_e : win)); i < c_e; i++)
        if ((ops[i].op == IR_JMP || ops[i].op == IR_JCC) && (uint32_t)ops[i].imm < win) { my_in = 1u; break; }
    if (sy.any(my_in != 0u)) return;
    if (lane == 0u) {
        const uint8_t f0 = ops[0].flags;
        for (uint32_t k = 0; k < win; k++) ops[k] = (k < no) ? out[k] : IrOp{IR_NOP, 0, 0, 0, 0u, 0ull};
        ops[0].flags |= (uint8_t)(f0 & 1u);
    }
    sy.sync();
}
