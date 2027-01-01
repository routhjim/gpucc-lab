#pragma once
// ============================================================
// Small pointers compared in their stored form (O2_SW_P32CMP; GPUCC_P32CMP=0 switches it off). docs/gaps.md.
// Included by gpu_ir_opt2.cuh; opt2_run calls o2j_stage in front of the loop stage.
//
//     for (k = 0; k < n; k++) if (x == a[k]) break;
//
// With 4-byte elements every a[k] is decoded, only to be compared. An address has one stored form (docs/ptr32.md), so
//     mov r32,[a + 4k];  IR_P32_DEC r;  cmp x,r      is the same as      mov r32,[a + 4k];  IR_P32_ENC t,x;  cmp32 t,r
// and the encoding of an x that does not change in the loop is moved in front of it by the loop stage: what is left is
// `cmp t32,[a + 4k]`, one op less than with 8-byte pointers and half the memory.
//
// Done where
//   - the three ops follow each other, no jump leads between them, only `je` / `jne` read the result, and r is dead behind it;
//   - they are in a loop without calls in which x has no definition, or is loaded just in front from a place in the frame that the loop
//     does not write, or copied from a register without one (at this stage most locals still live there): that load then gets a register of its own, so that it can move too;
//   - the registers this needs are neither used in that loop nor live at its top.
// Encoding is not free of effects for an address that has neither short form (the stack, memory past the window): it gets its number in
// the table. That is why only an x that stays the same is taken: one entry at most for each time the loop is entered.
// ============================================================
#define O2J_SPAN 512u      // longest loop, in IR ops
#define O2J_MAX  8u        // comparisons changed by one lane

struct O2JHit { uint32_t d, c, q; uint8_t t, x, r; };      // q: the load of x, or UINT32_MAX
__device__ __forceinline__ uint32_t o2j_next(const IrOp* __restrict__ ops, uint32_t n, uint32_t i) { do i++; while (i < n && ops[i].op == IR_NOP); return i; }
__device__ __noinline__ bool o2j_look(const IrOp* __restrict__ ops, const uint32_t* __restrict__ L, uint32_t n, uint32_t d, O2JHit& h) {
    const IrOp dec = ops[d];
    const uint8_t r = dec.r1;
    if (dec.flags & 1u) return false;
    uint32_t p = d;
    do { if (p == 0u) return false; p--; } while (ops[p].op == IR_NOP);
    if (ops[p].op != IR_MOV_RM32 || ops[p].r1 != r) return false;
    const uint32_t c = o2j_next(ops, n, d);
    if (c >= n || ops[c].op != IR_CMP_RR64 || (ops[c].flags & 1u) || ops[c].r1 == ops[c].r2) return false;
    if (ops[c].r1 != r && ops[c].r2 != r) return false;
    uint8_t x = (ops[c].r1 == r) ? ops[c].r2 : ops[c].r1;
    const uint32_t j = o2j_next(ops, n, c);
    if (j + 1u >= n || ops[j].op != IR_JCC || (ops[j].flags & 1u) || (ops[j].r1 != CC_E && ops[j].r1 != CC_NE) || ops[j].imm >= n) return false;
    if ((L[j] & O2_G(r)) || ((L[j + 1u] | L[(uint32_t)ops[j].imm]) & O2_FLAGS)) return false;
    // the smallest loop around: the first jump from behind to a place in front
    uint32_t e = d, t = 0u;
    for (;; e++) {
        if (e >= n || e - d > O2J_SPAN) return false;
        if ((ops[e].op == IR_JCC || ops[e].op == IR_JMP) && ops[e].imm <= p) { t = (uint32_t)ops[e].imm; break; }
    }
    if (e - t > O2J_SPAN) return false;
    // x: loaded between here and the jump in front?
    uint32_t q = UINT32_MAX; bool again = false;      // again: x is read by something else too, or under a second name
    for (uint32_t i = c; i-- > t;) {
        const IrOp o = ops[i];
        if (o.op != IR_NOP && i != d && !(i == p && x != r)) {
            const O2Du du = o2_du(o);
            if (du.prop & (O2P_CALL | O2P_BAIL | O2P_BRANCH | O2P_STOP)) break;
            if (du.def & O2_G(x)) {
                if (o.op == IR_MOV_RR64 && o.r1 == x && o.r2 != RSP && o.r2 != RBP) { x = o.r2; again = true; if (o.flags & 1u) break; continue; }      // a copy: on with what it was made of
                if (o.op != IR_MOV_RM64 || o.r1 != x || o.r2 != RBP || ir_has_idx(o) || (o.flags & 0x30u) || again) return false;
                q = i; break;
            }
            if (du.use & O2_G(x)) again = true;
        }
        if (o.flags & 1u) break;
    }
    if (x == r) return false;
    if (q != UINT32_MAX && ((L[j] | o2_du(ops[p]).use) & O2_G(x))) return false;      // (x[k] == x: the element's address needs it under its name)
    const int64_t at = (q != UINT32_MAX) ? (int64_t)(int32_t)(int64_t)ops[q].imm : 0;
    uint32_t used = L[t] | L[c] | O2_G(x) | O2_G(r);
    for (uint32_t i = t; i <= e; i++) {
        const IrOp o = ops[i];
        if (o.op == IR_NOP) continue;
        const O2Du du = o2_du(o);
        if (du.prop & (O2P_CALL | O2P_BAIL)) return false;
        if (q == UINT32_MAX ? (du.def & O2_G(x)) != 0u : false) return false;
        if (q != UINT32_MAX && o2m_kind(o.op) >= 3u && o.r1 == RBP) {
            const int64_t a = (int64_t)(int32_t)(int64_t)o.imm;
            if (ir_has_idx(o) || (a < at + 8 && at < a + (int64_t)o2m_width(o.op))) return false;
        }
        used |= du.def | du.use;
    }
    static const uint8_t FREE[9] = {RSI, RDI, R8, R9, R10, R11, RDX, RCX, RAX};    // (those a function may change without saving them)
    uint8_t f[2]; uint32_t nf = 0u; const uint32_t want = (q != UINT32_MAX) ? 2u : 1u;
    for (uint32_t k = 0u; k < 9u && nf < want; k++) if (!((used | O2L_NEVER) & O2_G(FREE[k]))) f[nf++] = FREE[k];
    if (nf < want) return false;
    h = {d, c, q, f[0], (q != UINT32_MAX) ? f[1] : x, r};
    return true;
}
template <class SY>
__device__ __noinline__ void o2j_stage(SY& sy, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ L, O2Pre* __restrict__ P, uint32_t c_s, uint32_t c_e) {
    uint32_t mine = 0u;
    for (uint32_t i = c_s; i < c_e; i++) if (ops[i].op == IR_P32_DEC) { const uint32_t c = o2j_next(ops, n, i); if (c < n && ops[c].op == IR_CMP_RR64) mine = 1u; }
    if (!sy.any(mine != 0u)) return;
    if (!o2l_liveness(sy, ops, n, L, P, c_s, c_e)) return;
    sy.sync();
    O2JHit h[O2J_MAX]; uint32_t nh = 0u;
    for (uint32_t i = c_s; i < c_e && nh < O2J_MAX; i++) if (ops[i].op == IR_P32_DEC && o2j_look(ops, L, n, i, h[nh])) nh++;
    sy.sync();      // all have looked before anybody writes
    // (Two comparisons of one loop may have found the same register: right all the same, for each encodes directly in front of its compare.)
    for (uint32_t k = 0u; k < nh; k++) {
        if (h[k].q != UINT32_MAX) ops[h[k].q].r1 = h[k].x;
        ops[h[k].d] = IrOp{IR_P32_ENC, h[k].t, h[k].x, ops[h[k].d].flags, 0u, ops[h[k].d].imm};
        ops[h[k].c] = IrOp{IR_CMP_RR32, h[k].t, h[k].r, ops[h[k].c].flags, 0u, 0ull};
    }
    sy.sync();
}
