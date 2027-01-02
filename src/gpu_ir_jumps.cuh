#pragma once
// ============================================================
// A jump to a question whose answer the way there has settled goes straight to what the answer leads to (O2_SW_JUMPS; GPUCC_JUMPS=0 switches it off).
// docs/inlining.md, "Answers of small functions". Included by gpu_ir_opt2.cuh; opt2_run calls ojt_stage in every round behind the first.
//
//     static int p(m, n) { if (..) return 1; if (..) return 0; .. }      if (p(m, n) && ..)      inlined:      mov eax, 1;  jmp T;  ..  xor eax, eax;  T: test eax, eax;  je X
//
// o2_thread_chunk does this in the first round, inside one lane's chunk of the code, a thirty-second of the function, and for the plainest form. Here every lane reads
// all of the code and writes down where its own jumps should go; then, behind a barrier, each changes its own jumps.
//
// From the jump on, the ops are followed the way they run as long as they are copies, extensions and constants in registers, tests of registers whose value is known, and jumps.
// Known: what constants the ops right in front of the jump put into registers, and what is found on the way. Behind a conditional jump that is decided the way may end:
// if nothing the ops on the way wrote is read from there on (registers and flags), the jump goes there.
//
// A way through the top of a loop (an op that a jump further down leads to) is left alone: a second entry would end what the later stages know of loops.
// ============================================================
#define OJT_STEPS 24u
#define OJT_TOP(i) S[O2S_W * (i)]          // a jump from behind leads here
#define OJT_TO(i)  S[O2S_W * (i) + 1u]     // new target of jump i, + 1

struct OJTVals { uint64_t v[4]; uint8_t r[4]; uint32_t n; };
__device__ __forceinline__ int ojt_find(const OJTVals& k, uint8_t r) { for (uint32_t i = 0u; i < k.n; i++) if (k.r[i] == r) return (int)i; return -1; }
__device__ __forceinline__ void ojt_drop(OJTVals& k, uint8_t r) { const int i = ojt_find(k, r); if (i >= 0) { k.n--; k.r[i] = k.r[k.n]; k.v[i] = k.v[k.n]; } }
__device__ __forceinline__ void ojt_set(OJTVals& k, uint8_t r, uint64_t v) { ojt_drop(k, r); if (k.n < 4u) { k.r[k.n] = r; k.v[k.n++] = v; } }
// One plain op on registers, when its result is known: false if it is something else.
__device__ __noinline__ bool ojt_op(const IrOp& o, OJTVals& k) {
    if ((o.flags & 0x30u) || o.r1 > 15u || o.r1 == RSP || o.r1 == RBP) return false;
    if (o.op == IR_MOV_RI64) { ojt_set(k, o.r1, o.imm); return true; }
    if (o.op == IR_MOV_RI32) { ojt_set(k, o.r1, (uint64_t)(uint32_t)o.imm); return true; }
    if (o.op != IR_MOV_RR64 && o.op != IR_MOV_RR32 && o.op != IR_MOVSXD_RR && o.op != IR_MOVZX_RR8 && o.op != IR_MOVZX_RR16 && o.op != IR_MOVSX_RR8 && o.op != IR_MOVSX_RR16) return false;
    const int i = o.r2 < 16u ? ojt_find(k, o.r2) : -1;
    if (i < 0) return false;
    uint64_t v = k.v[i];
    switch (o.op) {
        case IR_MOV_RR32: v = (uint32_t)v; break;
        case IR_MOVSXD_RR: v = (uint64_t)(int64_t)(int32_t)(uint32_t)v; break;
        case IR_MOVZX_RR8: v = (uint8_t)v; break;
        case IR_MOVZX_RR16: v = (uint16_t)v; break;
        case IR_MOVSX_RR8: case IR_MOVSX_RR16: return false;      // (to 32 or 64 bits: not told apart here)
        default: break;
    }
    ojt_set(k, o.r1, v);
    return true;
}
__device__ __noinline__ uint32_t ojt_target(const IrOp* __restrict__ ops, const uint32_t* __restrict__ L, const uint32_t* __restrict__ S, uint32_t n, uint32_t i) {
    OJTVals k; k.n = 0u;
    if (ops[i].op == IR_JMP) {
        // constants in front of it, in the same straight run
        uint32_t a = i, seen = 0u;
        while (a > 0u && seen < 4u && i - a < 24u && !(ops[a].flags & 1u)) {
            const IrOp p = ops[a - 1u];
            if (p.op == IR_NOP || p.op == IR_FRAME_KILL) { a--; continue; }
            if (o2_du(p).prop & (O2P_STOP | O2P_BRANCH | O2P_BAIL | O2P_CALL) || p.op == IR_CLABEL) break;
            a--; seen++;
        }
        for (uint32_t x = a; x < i; x++) {
            const IrOp p = ops[x];
            if (p.op == IR_NOP || p.op == IR_FRAME_KILL || ojt_op(p, k)) continue;
            for (uint32_t d = o2_du(p).def & 0xFFFFu; d; d &= d - 1u) ojt_drop(k, (uint8_t)__builtin_ctz(d));
        }
    }
    uint32_t at = (uint32_t)ops[i].imm, wrote = 0u, best = 0u, f = 0u; bool fl = false;
    for (uint32_t s = 0u; s < OJT_STEPS; s++) {
        while (at < n && (ops[at].op == IR_NOP || ops[at].op == IR_FRAME_KILL)) { if (OJT_TOP(at)) return best; at++; }
        if (at >= n || OJT_TOP(at)) return best;
        const IrOp o = ops[at];
        if (o.flags & 0x30u) return best;
        if (o.op == IR_JMP) { at = (uint32_t)o.imm; continue; }
        if (o.op == IR_JCC) {
            if (!fl || o.r1 > 15u) return best;
            const int t = o2_eval_cc((uint8_t)f, o.r1);
            if (t < 0) return best;
            at = t ? (uint32_t)o.imm : at + 1u;
            if (at >= n) return best;
            if (!OJT_TOP(at) && !(L[at] & (wrote | O2_FLAGS))) best = at + 1u;
            continue;
        }
        if ((o.op == IR_TEST_RR64 || o.op == IR_TEST_RR32) && o.r1 == o.r2) { const int x = ojt_find(k, o.r1); if (x < 0) return best; f = o2_flags_and(k.v[x], k.v[x], o.op == IR_TEST_RR64); fl = true; at++; continue; }
        if (o.op == IR_CMP_RI64 || o.op == IR_CMP_RI32) { const int x = ojt_find(k, o.r1); if (x < 0) return best; f = o2_flags_sub(k.v[x], o.imm, o.op == IR_CMP_RI64); fl = true; at++; continue; }
        if (!ojt_op(o, k)) return best;
        if (o2_du(o).def & O2_FLAGS) fl = false;
        wrote |= O2_G(o.r1); at++;
    }
    return best;
}
template <class SY>
__device__ __noinline__ bool ojt_stage(SY& sy, IrOp* __restrict__ ops, const uint32_t* __restrict__ L, uint32_t* __restrict__ S, uint32_t n, uint32_t c_s, uint32_t c_e) {
    for (uint32_t i = c_s; i < c_e; i++) { OJT_TOP(i) = 0u; OJT_TO(i) = 0u; }
    sy.sync();
    for (uint32_t i = c_s; i < c_e; i++) if ((ops[i].op == IR_JMP || ops[i].op == IR_JCC) && (uint32_t)ops[i].imm <= i) OJT_TOP((uint32_t)ops[i].imm) = 1u;
    sy.sync();
    bool mine = false;
    for (uint32_t i = c_s; i < c_e; i++) if ((ops[i].op == IR_JMP || ops[i].op == IR_JCC) && !(ops[i].flags & 0x30u) && (uint32_t)ops[i].imm > i && (uint32_t)ops[i].imm < n) { const uint32_t t = ojt_target(ops, L, S, n, i); OJT_TO(i) = t; mine |= t != 0u; }
    const bool any = sy.any(mine);          // (a barrier: everybody has read)
    if (any) { for (uint32_t i = c_s; i < c_e; i++) if (OJT_TO(i) != 0u) { const uint32_t t = OJT_TO(i) - 1u; ops[i].imm = (uint64_t)t; o2_mark_target(ops, t, !(t > i && t - i <= 8u)); } sy.sync(); }
    return any;
}
