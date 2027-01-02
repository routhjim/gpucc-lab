#pragma once
#include "gpu_ir_atom.cuh"
// ============================================================
// The order of the blocks (GPUCC_BLOCKORDER=0 switches it off). Included by gpu_ir_opt2.cuh; opt2_tail calls obo_stage last of all
// (hosted code only). docs/gaps.md, "The order of the blocks".
//
// The code generator writes the arms of an `if` where the source has them, and most arms of a large program never run: the code that does
// run lies in pieces, every piece begins behind a taken jump, and the instruction cache holds the rest as well. This stage guesses how often
// each block runs and lays the likely way through a function in one line, the unlikely blocks behind it:
//   1. Every conditional jump gets a probability from what can be seen of it: what is compared with what, and what the two arms do. Each
//      observation adds its weight to the logarithm of the odds (fitted to single-stepped runs of 41 programs, not SQLite, Lua, zlib; docs/gaps.md).
//   2. One pass in the old order turns probabilities into frequencies: 1 at the entry, a factor of 8 per loop.
//   3. Edges, most frequent first, join two blocks into a chain where the one is still an end and the other a beginning. A jump counts more than
//      a conditional jump of the same frequency, as it goes away altogether: a loop that is tested at its top gets its test to the bottom.
//   4. Chains in the order of their first blocks; those that run less than OBO_COLD times per call go behind all others.
// A jump that remains and leads to a few ops that return (OBO_DUP) is replaced by a copy of them. So is one that leads to a short test (obo_test), such as
// the one at the top or at the end of a loop: the copy ends in a conditional jump to the likely side and, if neither side follows, a jump to the other one.
// Never more ops run than before; where the likely side is taken, one less.
// A block keeps its ops. Its jump is inverted, dropped or added as the new neighbour asks; any order is correct, so a wrong guess costs time only.
//
// A jump that goes backward only because its block has moved has IR_NO_HEAD in `aux`: its target is no loop head to be aligned. (The head of a loop whose
// test has gone to the bottom is the block behind the test, and is aligned if no block falls into it.)
// ============================================================

#define OBO_LOOP   8.0f       // rounds of a loop
#define OBO_COLD   0.1f       // less often than this per call: behind the function
#define OBO_COLD_P 0.02f      // the same where the frequencies were measured (-fprofile-use)
#define OBO_DUP    4u         // ops of a return that is copied
// what a block does (FT[b])
#define OBO_CALL   0x1u
#define OBO_STR    0x2u       // the address of read-only data, mostly a message
#define OBO_RET    0x4u
#define OBO_STORE  0x8u       // writes memory outside the frame
#define OBO_KONST  0x10u      // a constant into the register of the result
#define OBO_NEG    0x20u      // ... a negative one
#define OBO_JCC    0x40u      // how it ends: a conditional jump,
#define OBO_JMP    0x80u      // a jump,
#define OBO_STOP   0x100u     // control does not go on,
#define OBO_TAB    0x200u     // or a jump table; none of them: it falls into the next block
#define OBO_FIX    0x800u     // has an op that is not copied
#define OBO_HOT    0x1000u    // runs at least OBO_COLD times per call
#define OBO_ONE    0x2000u    // one way leads here from the same loop or one further in,
#define OBO_MANY   0x4000u    // or several
#define OBO_TEST   5u         // ops of a test that is copied, in a loop
#define OBO_UNLIK  0x400u     // __builtin_expect says that it is unlikely

// Weights, in 1/32 of a unit of ln(p / (1 - p)).
enum { OBK_TQ, OBK_TL, OBK_BIT, OBK_OP, OBK_NONE, OBK_CL, OBK_CQ = OBK_CL + 4, OBK_ML = OBK_CQ + 4, OBK_MQ = OBK_ML + 4, OBK_MB = OBK_MQ + 4, OBK_N = OBK_MB + 4 };   // the last five: with 0, a negative constant, another one, a register
__host__ __device__ __forceinline__ int obo_kind_w(uint32_t k, bool eq) {
    //                                 test q,  l, bits,  op, none | cmp 32: 0, neg, K, r | 64 bits         | memory, 32    | memory, 64     | memory, 8 or 16
    static const int8_t E[OBK_N] = {  -2,   5,   1,  18,   0,    -11, -22,  -7, -15,   -27, -24,  -2, -47,    9,  -7, -21,  -9,    2,   8,  12, -16,    0,  -5,  -1,   0};
    static const int8_t T[OBK_N] = {  -9,   0,   0,  21, -10,    -19, -28,  21,  20,   -19,  -9,  25,  26,   -9,   0,  11,  25,  -20,  -1,  10,  15,   -2,   0,   3,   0};
    return eq ? E[k] : T[k];
}
__host__ __device__ __forceinline__ uint32_t obo_imm(int64_t v) { return v == 0 ? 0u : v < 0 ? 1u : 2u; }
__host__ __device__ __forceinline__ IrOp obo_op(const IrOp& o) { return o.op == IR_RIPMEM ? ir_ripmem_plain(o) : o; }      // (an IR_ABSMEM is an op like any other here: the weights were tried so)
// What the flags at the end of a block are made from: the last op in front of op i that is no move.
__host__ __device__ __noinline__ uint32_t obo_kind(const IrOp* __restrict__ ops, uint32_t from, uint32_t i) {
    for (uint32_t c = 0u; i > from && c < 24u; c++) {
        const IrOp o = obo_op(ops[--i]);
        switch (o.op) {
            case IR_TEST_RR64: return o.r1 == o.r2 ? OBK_TQ : OBK_BIT;
            case IR_TEST_RR32: return o.r1 == o.r2 ? OBK_TL : OBK_BIT;
            case IR_TEST_RM64: case IR_TEST_RM32: case IR_TEST_MI32: case IR_TEST_MI8: return OBK_BIT;
            case IR_P32_DEC: return OBK_TQ;
            case IR_CMP_RR64: return OBK_CQ + 3u;
            case IR_CMP8_RR: case IR_CMP_RR32: return OBK_CL + 3u;
            case IR_CMP_RI64: return OBK_CQ + obo_imm((int64_t)(int32_t)o.imm);
            case IR_CMP8_RI: case IR_CMP_RI32: return OBK_CL + obo_imm((int64_t)(int32_t)o.imm);
            case IR_CMP_RM64: case IR_CMP_MR64: return OBK_MQ + 3u;
            case IR_CMP_RM32: case IR_CMP_MR32: return OBK_ML + 3u;
            case IR_CMP_MR16: case IR_CMP_MR8: return OBK_MB + 3u;
            case IR_CMP_MI64: return OBK_MQ + obo_imm((int64_t)(int32_t)(o.imm >> 32));
            case IR_CMP_MI32: return OBK_ML + obo_imm((int64_t)(int32_t)(o.imm >> 32));
            case IR_CMP_MI16: case IR_CMP_MI8: return OBK_MB + obo_imm((int64_t)(int32_t)(o.imm >> 32));
            case IR_NOP: case IR_FRAME_KILL: case IR_LEA: case IR_LEA_IDX: case IR_LEA32: case IR_LEA_RIP_RELOC: continue;
            default: break;
        }
        if (o.op <= IR_MOVSXD_RR || (o.op >= IR_MOV_MI64 && o.op <= IR_MOV_MI8) || o.op == IR_RESTORE64) continue;
        return OBK_OP;
    }
    return OBK_NONE;
}
__host__ __device__ __forceinline__ uint32_t obo_bits(const IrOp& o) {
    switch (o.op) {
        case IR_CALL_SYM: case IR_CALL_R64: return OBO_CALL;
        case IR_LEA_RIP_RELOC: return o.r2 == REL_RODATA ? OBO_STR : 0u;
        case IR_RET: return OBO_RET | OBO_STOP;
        case IR_LEAVE: return OBO_RET;
        case IR_MOV_MR64: case IR_MOV_MR32: case IR_MOV_MR16: case IR_MOV_MR8: return o.r1 != RBP && o.r1 != RSP ? OBO_STORE : 0u;
        case IR_MOV_MI64: case IR_MOV_MI32: case IR_MOV_MI16: case IR_MOV_MI8: return o.r2 != RBP && o.r2 != RSP ? OBO_STORE : 0u;
        case IR_MOV_RI64: case IR_MOV_RI32: return o.r1 != RAX ? 0u : (int32_t)o.imm < 0 ? OBO_KONST | OBO_NEG : OBO_KONST;
        case IR_XOR_RR32: case IR_XOR_RR64: return o.r1 == RAX && o.r2 == RAX ? OBO_KONST : 0u;
        default: return 0u;
    }
}
__host__ __device__ __forceinline__ bool obo_entry(const IrOp& o) { return o.op == IR_JCC && o.r1 == IR_CC_JTAB; }
__host__ __device__ __forceinline__ bool obo_none(const IrOp& o) { return o.op == IR_NOP || o.op == IR_FRAME_KILL; }

// The ways out of a jump table, block b with frequency x: go(block, frequency). Weights that were measured (-fprofile-use, in r2 of the entries)
// belong to the target: several entries with one target share it. T: a word per block, 0 before and after.
template <class GO>
__device__ __forceinline__ void obo_table(const IrOp* __restrict__ ops, const uint32_t* __restrict__ BN, uint32_t n, uint32_t j, float* __restrict__ T, float x, GO go) {
    uint32_t c = 0u; float sum = 0.0f;
    while (j + c < n && obo_entry(ops[j + c])) {
        const IrOp o = ops[j + c]; c++;
        if (!T || !o.r2 || o.imm >= (uint64_t)n) continue;
        const float w = o.r2 == 1u ? 0.001f : exp2f((float)o.r2 * 0.25f - 0.5f); float& t = T[BN[(uint32_t)o.imm]];
        if (w > t) { sum += w - t; t = w; }
    }
    for (uint32_t k = 0u; k < c; k++) {
        if (ops[j + k].imm >= (uint64_t)n) continue;
        const uint32_t s = BN[(uint32_t)ops[j + k].imm];
        if (sum == 0.0f) go(s, x / (float)c);
        else if (T[s] > 0.0f) { go(s, x * (T[s] / sum)); T[s] = 0.0f; }
    }
}
// Arrays of h words each, one word per block. EN: where its ops end.
struct OboA { uint32_t nb, n, moved, tests, meas, *EN, *ST, *TO, *TG, *ORD, *NX, *CN, *MP, *NP, *FT, *DP, *LE, *UF, *PV, *LK, *HD; const uint32_t* BN; float *PR, *FR, *TW;
    __host__ __device__ __forceinline__ uint32_t next(uint32_t b) const { return EN[b] < n ? BN[EN[b]] : nb; }      // the block that b falls into
};

// Evidence against the arm that begins at block x, o: where the other way goes (positive: it is likely).
__host__ __device__ __forceinline__ int obo_arm(const OboA& a, uint32_t x, uint32_t o) {
    const uint32_t f = a.FT[x]; int z = (f & OBO_UNLIK) ? -400 : 0;
    if (a.NP[x] != 1u) {
        if (f & OBO_RET) z -= 18;
        if (a.NP[x] >= 4u) z -= 18;
        if (f & OBO_CALL) z -= 16;
        return z;
    }
    uint32_t e = x, any = 0u, str = 0u, len = 0u, jcc = 0u;     // the blocks that only this arm leads to, as far as they stand together
    do {
        const uint32_t g = a.FT[e];
        any |= g; if (e < x + 3u) str |= g; len += a.CN[e]; jcc += (g & OBO_JCC) ? 1u : 0u; e++;
    } while (e < a.nb && e < x + 32u && a.MP[e] >= x && a.MP[e] < e);
    z -= 9;
    if (any & OBO_CALL) z -= 11;
    if (str & OBO_STR) z -= 25;
    if (f & OBO_STORE) z += 18;
    if (f & OBO_KONST) z -= 17;
    if (f & OBO_NEG) z -= 17;
    if (len - jcc > 25u) z += 14;
    if (jcc) z += jcc <= 2u ? 27 : 25;
    if (e == o) z -= 5;
    const uint32_t l = e - 1u, lf = a.FT[l];
    if (!(lf & (OBO_JCC | OBO_STOP | OBO_TAB))) {
        const uint32_t q = (lf & OBO_JMP) ? a.TG[l] : a.next(l);
        if (q < a.nb) { if (a.NP[q] >= 4u) z -= 6; if (a.FT[q] & OBO_RET) z -= 8; }
    }
    return z;
}
#define OBO_BACK   10000       // a jump to a block in front: 0.85
// The logarithm of the odds that the jump at the end of block b is taken, in 1/32.
__host__ __device__ __forceinline__ int obo_odds(const IrOp* __restrict__ ops, const OboA& a, uint32_t b) {
    const uint32_t t = a.TG[b], s = a.next(b);
    if (const int r = ops[a.TO[b]].r2) return r == 1 ? -1000 : r == 255 ? 1000 : (r - 128) * 16 / 5;      // measured (-fprofile-use); never, always
    if (t >= a.nb || s >= a.nb) return 0;
    if (t <= b) return OBO_BACK;
    int z = 1 + obo_arm(a, t, s) - obo_arm(a, s, t);
    const bool xt = a.DP[t] < a.DP[b], xs = a.DP[s] < a.DP[b];
    if (xt != xs) z += xt ? -12 : 12;
    const uint32_t cc = ops[a.TO[b]].r1, k = obo_kind(ops, a.ST[b], a.TO[b]);
    if (cc == 4u || cc == 5u) { const int w = obo_kind_w(k, true); z += cc == 4u ? w : -w; }
    else if (cc != 10u && cc != 11u && cc > 1u) {                    // b be l le s, and ae a ge g ns
        const bool less = cc == 2u || cc == 6u || cc == 8u || cc == 12u || cc == 14u; const int w = obo_kind_w(k, false);
        z += less ? w : -w;
    }
    return z;
}
__device__ __forceinline__ float obo_prob(const IrOp* __restrict__ ops, const OboA& a, uint32_t b) {
    const int z = obo_odds(ops, a, b);
    return z == OBO_BACK ? 0.85f : 1.0f / (1.0f + expf((float)z * (-1.0f / 32.0f)));
}
// The same probability in 1/4096, without floating point.
__host__ __device__ __forceinline__ uint32_t obo_p12(int z) {
    static const uint16_t T[21] = {2048, 2303, 2550, 2782, 2994, 3184, 3349, 3490, 3608, 3705, 3785, 3850, 3902, 3943, 3976, 4002, 4022, 4038, 4051, 4061, 4069};   // z = 0, 8, 16 ..
    if (z == OBO_BACK) return 3482u;
    const uint32_t x = (uint32_t)(z < 0 ? -z : z); uint32_t p = 4092u;
    if (x < 160u) { const uint32_t k = x >> 3; p = T[k] + (((uint32_t)T[k + 1u] - T[k]) * (x & 7u) >> 3); }
    return z < 0 ? 4096u - p : p;
}
__device__ __forceinline__ uint32_t obo_root(uint32_t* UF, uint32_t x) {
    while (UF[x] != x) { const uint32_t p = UF[UF[x]]; UF[x] = p; x = p; }
    return x;
}
// Block t is a short return: copied to where a jump to it would be.
__device__ __forceinline__ bool obo_ret(const OboA& a, uint32_t t) {
    return t < a.nb && (a.FT[t] & (OBO_RET | OBO_STOP)) == (OBO_RET | OBO_STOP) && !(a.FT[t] & (OBO_CALL | OBO_JCC | OBO_JMP | OBO_TAB)) && a.CN[t] <= OBO_DUP;
}
// Block t is a short test: copied to where block b would jump to it.
__device__ __forceinline__ bool obo_test(const OboA& a, uint32_t b, uint32_t t) {
    return a.tests && t < a.nb && t != b && (a.FT[t] & (OBO_JCC | OBO_JMP | OBO_TAB | OBO_RET | OBO_STOP | OBO_CALL | OBO_FIX)) == OBO_JCC && a.CN[t] <= (a.DP[b] ? OBO_TEST : 2u) && (a.FT[b] & OBO_HOT);
}
// The places that a jump from b to t takes; nx: the block that follows.
__device__ __forceinline__ uint32_t obo_jump(const OboA& a, uint32_t b, uint32_t t, uint32_t nx, bool dup) {
    if (!dup) return 1u;
    if (obo_ret(a, t)) return a.CN[t];
    if (!obo_test(a, b, t)) return 1u;
    const uint32_t x = a.TG[t], y = a.next(t);
    if (nx < a.nb && (x == nx || y == nx)) return a.CN[t];
    const uint32_t z = a.PR[t] >= 0.5f ? y : x;
    return a.CN[t] + (obo_ret(a, z) ? a.CN[z] : 1u);
}
// With measured odds: how often each loop goes round, M[head] = 1 / (1 - what comes back to the head of one round). Inner loops first: their heads have
// the higher numbers. One lane.
__device__ __noinline__ void obo_rounds(const IrOp* __restrict__ ops, const uint32_t* __restrict__ BN, uint32_t n, const OboA& a, float* __restrict__ M) {
    const uint32_t nb = a.nb; uint32_t room = 64u * nb;
    for (uint32_t h = nb; h-- != 0u;) {
        M[h] = 1.0f; const uint32_t e = a.LE[h] < nb ? a.LE[h] : nb;
        if (!a.LE[h] || e <= h) continue;
        if (e - h > room) { M[h] = OBO_LOOP; continue; }
        room -= e - h;
        for (uint32_t b = h; b < e; b++) a.FR[b] = 0.0f;
        a.FR[h] = 1.0f; float back = 0.0f;
        for (uint32_t b = h; b < e; b++) {
            const uint32_t f = a.FT[b]; float x = a.FR[b];
            if (x == 0.0f) continue;
            if (b != h && a.LE[b]) x *= M[b];
            auto go = [&](uint32_t s, float w) { if (s == h) back += w; else if (s > b && s < e) a.FR[s] += w; };
            if (f & OBO_JCC) { const float p = a.PR[b]; go(a.TG[b], x * p); go(a.next(b), x * (1.0f - p)); }
            else if (f & OBO_JMP) go(a.TG[b], x);
            else if (f & OBO_TAB) {
                obo_table(ops, BN, n, a.TO[b], a.TW, x, go);
            } else if (!(f & OBO_STOP)) go(a.next(b), x);
        }
        M[h] = 1.0f / (back < 0.999999f ? 1.0f - back : 0.000001f);
    }
}
// Neither way out of b follows it, so there is a jump behind the conditional one. True: that one goes to the target, as it is the less likely way (measured).
__device__ __forceinline__ bool obo_second(const OboA& a, uint32_t b) { return a.meas && a.PR[b] < 0.5f; }
#define OBO_M_DUP 0x40000000u      // in the result: returns are copied
// One lane: frequencies, chains, the order and the new places. Returns the new length, 0: nothing changes.
__device__ __noinline__ uint32_t obo_plan(const IrOp* __restrict__ ops, const uint32_t* __restrict__ BN, uint32_t n, uint32_t cap, const OboA& a) {
    const uint32_t nb = a.nb;
    float* const M = (float*)a.LK;
    if (a.meas) for (uint32_t b = 0u; b < nb; b++) a.TW[b] = 0.0f;
    if (a.meas) obo_rounds(ops, BN, n, a, M);
    for (uint32_t b = 0u; b < nb; b++) { a.FR[b] = b ? 0.0f : 1.0f; a.UF[b] = b; a.PV[b] = 0u; a.NX[b] = 0u; }
    for (uint32_t b = 0u; b < nb; b++) {
        float x = a.FR[b]; const uint32_t f = a.FT[b], d = a.DP[b];
        if (a.LE[b]) { x *= a.meas ? M[b] : OBO_LOOP; a.FR[b] = x; }
        auto go = [&](uint32_t s, float w) {
            if (s <= b || s >= nb) return;
            if (a.meas) { a.FR[s] += w; return; }
            const uint32_t ds = a.DP[s] - (a.LE[s] ? 1u : 0u);
            for (uint32_t k = ds; k < d && k < ds + 6u; k++) w *= 1.0f / OBO_LOOP;
            a.FR[s] += w;
        };
        if (f & OBO_JCC) { const float p = a.PR[b]; go(a.TG[b], x * p); go(a.next(b), x * (1.0f - p)); }
        else if (f & OBO_JMP) go(a.TG[b], x);
        else if (f & OBO_TAB) {
            obo_table(ops, BN, n, a.TO[b], a.meas ? a.TW : nullptr, x, go);
        } else if (!(f & OBO_STOP)) go(a.next(b), x);
    }
    float top = 1.0f;                                           // (measured frequencies: the highest one gets the highest step)
    if (a.meas) { top = 0.0f; for (uint32_t b = 0u; b < nb; b++) if (a.FR[b] > top) top = a.FR[b]; top = top > 0.0f ? 65536.0f / top : 1.0f; }
    // edges by frequency, in steps of a factor of sqrt(2) or so; within a step those that exist already first, then in the old order
    for (uint32_t k = 0u; k < 64u; k++) a.HD[k] = 0u;
    for (uint32_t side = 0u; side < 2u; side++)
        for (uint32_t b = nb; b-- != 0u;) {
            const uint32_t f = a.FT[b]; float w = a.FR[b];
            if (side == 0u ? !(f & (OBO_JCC | OBO_JMP)) : (f & (OBO_JMP | OBO_STOP | OBO_TAB)) != 0u) continue;
            if (f & OBO_JCC) w *= side == 0u ? a.PR[b] : 1.0f - a.PR[b];
            const int q = (int)(__float_as_uint(w * top) >> 22) - 2 * (127 - 14) + ((f & OBO_JMP) ? (a.TG[b] <= b ? 2 : 1) : 0); const uint32_t k = q < 0 ? 0u : q > 63 ? 63u : (uint32_t)q;
            a.LK[2u * b + side] = a.HD[k]; a.HD[k] = 2u * b + side + 1u;
        }
    for (uint32_t k = 64u; k-- != 0u;)
        for (uint32_t e = a.HD[k]; e != 0u; e = a.LK[e - 1u]) {
            const uint32_t b = (e - 1u) >> 1, c = ((e - 1u) & 1u) ? a.next(b) : a.TG[b];
            if (c == 0u || c >= nb || a.NX[b] || a.PV[c]) continue;
            if (a.meas && (a.FR[b] >= OBO_COLD_P) != (a.FR[c] >= OBO_COLD_P)) continue;      // (measured: what does not run stands by itself)
            const uint32_t rb = obo_root(a.UF, b), rc = obo_root(a.UF, c);
            if (rb == rc) continue;
            a.UF[rc] = rb; a.NX[b] = c + 1u; a.PV[c] = b + 1u;
        }
    uint32_t m = 0u, no = 0u; bool same = !a.moved;
    for (uint32_t side = 0u; side < 2u; side++)
        for (uint32_t h = 0u; h < nb; h++) {
            if (a.PV[h]) continue;
            bool hot = h == 0u;
            for (uint32_t x = h + 1u; x != 0u && !hot; x = a.NX[x - 1u]) hot = a.FR[x - 1u] >= (a.meas ? OBO_COLD_P : OBO_COLD);
            if (hot != (side == 0u)) continue;
            for (uint32_t x = h + 1u; x != 0u; x = a.NX[x - 1u]) { if (no != x - 1u) same = false; a.ORD[no++] = x - 1u; }
        }
    if (no != nb) return 0u;
    for (uint32_t b = 0u; b < nb; b++) {
        auto way = [&](uint32_t s) { if (s < nb && a.DP[b] >= a.DP[s]) a.FT[s] |= (a.FT[s] & OBO_ONE) ? OBO_MANY : OBO_ONE; };
        if (a.FT[b] & (OBO_JCC | OBO_JMP)) way(a.TG[b]);
        if (!(a.FT[b] & (OBO_JMP | OBO_STOP | OBO_TAB))) way(a.next(b));
    }
    for (uint32_t b = 0u; b < nb; b++) if (a.FR[b] >= (a.meas ? OBO_COLD_P : OBO_COLD)) a.FT[b] |= OBO_HOT;      // (FR is gone when the code is written)
    if (same) {                                                  // (nothing moves: is there a test to copy?)
        bool any = false;
        for (uint32_t b = 0u; b < nb && !any; b++) any = (a.FT[b] & OBO_JMP) && a.TG[b] != b + 1u && obo_test(a, b, a.TG[b]);
        if (!any) return 0u;
    }
    for (uint32_t dup = 2u; dup-- != 0u;) {                     // (without copies if there is no place for them)
        m = 0u;
        for (uint32_t k = 0u; k < nb; k++) {
            const uint32_t b = a.ORD[k], nx = k + 1u < nb ? a.ORD[k + 1u] : nb, f = a.FT[b];
            a.UF[b] = m; m += a.CN[b];
            if (f & OBO_JCC) { if (nx != a.next(b) && nx != a.TG[b]) m += obo_jump(a, b, obo_second(a, b) ? a.TG[b] : a.next(b), nx, dup != 0u); }
            else if (f & OBO_JMP) m += (nx == a.TG[b] ? 0u : obo_jump(a, b, a.TG[b], nx, dup != 0u)) - 1u;
            else if (!(f & (OBO_STOP | OBO_TAB)) && nx != a.next(b)) m += obo_jump(a, b, a.next(b), nx, dup != 0u);
        }
        if (m <= cap) return m | (dup ? OBO_M_DUP : 0u);
    }
    return 0u;
}

// The dispatch of a `switch` stands behind its cases and is reached by one jump over them, so its jumps into the cases go backward: every case would
// count as a loop, and no frequency would reach it. This gives the blocks another numbering (PV), in which a piece of code behind such a jump that only
// the jump leads to, and from which control goes back in between, follows the jump at once. Only the analysis sees it; the code stays where it is.
// One lane. False: nothing of the kind.
__host__ __device__ __noinline__ bool obo_perm(const IrOp* __restrict__ ops, const uint32_t* __restrict__ L, uint32_t n, const OboA& a) {
    const uint32_t nb = a.nb; bool any = false;
    uint32_t* const nx = a.NX, *const pv = a.ORD; uint32_t room = 8u * nb;
    for (uint32_t b = 0u; b < nb; b++) { nx[b] = b + 1u; pv[b] = b - 1u; }
    for (uint32_t x = 0u; x + 2u < nb; x++) {
        const uint32_t d = a.TG[x];
        if (!(a.FT[x] & OBO_JMP) || d >= nb || d < x + 2u || a.NP[d] != 1u || nx[x] != x + 1u || pv[d] != d - 1u) continue;
        uint32_t e = d; bool back = false, whole = true;
        do {
            const uint32_t f = a.FT[e], t = a.TG[e];
            if ((f & (OBO_JCC | OBO_JMP)) && t > x && t < d) back = true;
            if ((f & OBO_TAB) && ops[a.TO[e]].imm < (uint64_t)n) { const uint32_t c = L[(uint32_t)ops[a.TO[e]].imm]; if (c > x && c < d) back = true; }
            if (e != d && pv[e] != e - 1u) whole = false;
            e++; if (room) room--;
        } while (e < nb && room && a.MP[e] >= d && a.MP[e] < e);
        if (!back || !whole || nx[e - 1u] != e) continue;
        const uint32_t c = nx[x];                                // x, [d .. e), c ... d - 1, e
        nx[d - 1u] = e; if (e < nb) pv[e] = d - 1u;
        nx[x] = d; pv[d] = x; nx[e - 1u] = c; pv[c] = e - 1u;
        any = true;
    }
    if (any) for (uint32_t b = 0u, k = 0u; k < nb; b = nx[b]) a.PV[b] = k++;
    return any;
}

// The graph of the blocks: L[i] = block of op i (a.BN), a.nb blocks; fills the arrays of `a` up to the nesting of the loops (DP). All lanes.
template <class SY>
__host__ __device__ __noinline__ void obo_graph(SY& sy, uint32_t lane, const IrOp* __restrict__ ops, uint32_t n, uint32_t c_s, uint32_t c_e, uint32_t* __restrict__ L, OboA& a, bool sw) {
    const uint32_t nb = a.nb, lanes = sy.max_all(lane + 1u);
    for (bool again = false;; again = true) {
        for (uint32_t b = lane; b <= nb; b += lanes) { a.MP[b] = ~0u; a.NP[b] = 0u; a.FT[b] = 0u; a.DP[b] = 0u; a.LE[b] = 0u; a.CN[b] = 0u; a.TG[b] = nb; a.TO[b] = 0u; }
        sy.sync();
        auto edge = [&](uint32_t b, uint32_t s) { if (s < nb) { vr_min(&a.MP[s], b); vr_add(&a.NP[s], 1u); if (s <= b) vr_max(&a.LE[s], b + 1u); } };
        for (uint32_t i = c_s; i < c_e; i++) {
            const IrOp o = ops[i]; const uint32_t b = L[i];
            if (i == 0u || L[i - 1u] != b) a.ST[b] = i;
            if (i + 1u >= n || L[i + 1u] != b) a.EN[b] = i + 1u;
            if (obo_none(o)) continue;
            vr_add(&a.CN[b], 1u);
            uint32_t f = obo_bits(obo_op(o)) | (ir_is_asm(o.op) ? OBO_FIX : 0u);
            if (o.op == IR_JMP || o.op == IR_JCC) {
                const uint32_t s = o.imm < (uint64_t)n ? L[(uint32_t)o.imm] : nb;
                if (obo_entry(o)) { if (ops[i - 1u].op == IR_JTAB) { f = OBO_TAB; a.TO[b] = i; } }
                else {
                    f = o.op == IR_JMP ? OBO_JMP : OBO_JCC; a.TO[b] = i; a.TG[b] = s;
                    if (o.aux && o.aux == (IR_COLD_MAGIC | (uint32_t)o.imm) && i + 1u < n && L[i + 1u] != s && s > b) vr_or(&a.FT[L[i + 1u]], OBO_UNLIK);
                }
                edge(b, s);
            } else if (o2_du(o).prop & O2P_STOP) f |= OBO_STOP;
            if (f) vr_or(&a.FT[b], f);
        }
        sy.sync();
        for (uint32_t b = lane; b < nb; b += lanes) if (!(a.FT[b] & (OBO_JMP | OBO_STOP | OBO_TAB))) edge(b, a.next(b));
        sy.sync();
        if (again || !sw) break;
        // The dispatch of a `switch` stands behind its cases. For all that follows it is counted in front of them (obo_perm).
        uint32_t mv = 0u;
        if (lane == 0u) mv = obo_perm(ops, L, n, a) ? 1u : 0u;
        mv = sy.max_all(mv);
        if (!mv) break;
        a.moved = 1u;
        for (uint32_t i = c_s; i < c_e; i++) L[i] = a.PV[L[i]];
        sy.sync();
    }
    for (uint32_t b = lane; b < nb; b += lanes) if (a.LE[b]) { vr_add(&a.DP[b], 1u); vr_add(&a.DP[a.LE[b]], ~0u); }
    sy.sync();
    if (lane == 0u) { uint32_t d = 0u; for (uint32_t b = 0u; b < nb; b++) { d += a.DP[b]; a.DP[b] = d; } }
    sy.sync();
}
// How often each block runs, in integers: X[b], 65536 at the entry (at most 64 K times that). a.UF: probabilities of the conditional jumps (obo_p12). W: two words
// per block, what leaves it by its jump (each entry of a table) and by falling into the next. One lane.
// Unlike obo_plan, nothing is lost at the end of a loop: what goes in comes out. The rounds of a loop follow from its ways out.
//   rule 0: at most 8 rounds; 1: at most 16; 2: always 8; 3: always 4; 4: the odds were measured: what they say
#define OBO_FNEST 24u
__host__ __device__ __noinline__ void obo_freq(const IrOp* __restrict__ ops, const OboA& a, uint32_t* __restrict__ W, uint32_t* __restrict__ X, uint32_t rule, const uint32_t* SELF = nullptr) {
    const uint32_t nb = a.nb; uint32_t sh[OBO_FNEST], se[OBO_FNEST], sp = 0u;       // the loops around b: first block, block behind the last
    for (uint32_t b = 0u; b < nb; b++) { X[b] = b ? 0u : 65536u; W[2u * b] = 0u; W[2u * b + 1u] = 0u; }
    const uint32_t most = 0x10000000u;
    const auto put = [&](uint32_t t, uint32_t w) { if (t < nb) { const uint32_t y = X[t] + w; X[t] = y > most ? most : y; } };
    // every way out of block b: fn(target, its word of W)
    const auto ways = [&](uint32_t b, auto fn) {
        const uint32_t f = a.FT[b];
        if (f & OBO_TAB) { for (uint32_t j = a.TO[b]; j < a.n && obo_entry(ops[j]); j++) fn(ops[j].imm < (uint64_t)a.n ? a.BN[(uint32_t)ops[j].imm] : nb, W[2u * b]); }
        else if (f & OBO_STOP) fn(nb, W[2u * b]);
        else { if (f & (OBO_JCC | OBO_JMP)) fn(a.TG[b], W[2u * b]); if (!(f & OBO_JMP)) fn(a.next(b), W[2u * b + 1u]); }
    };
    for (uint32_t b = 0u; b < nb; b++) {
        if (a.LE[b] > b && sp < OBO_FNEST) { sh[sp] = b; se[sp] = sp && a.LE[b] > se[sp - 1u] ? se[sp - 1u] : a.LE[b]; sp++; }
        const uint32_t f = a.FT[b], x = X[b];
        if (f & OBO_TAB) { uint32_t c = 0u; for (uint32_t j = a.TO[b]; j < a.n && obo_entry(ops[j]); j++) c++; W[2u * b] = c ? x / c : 0u; }
        else if (f & OBO_JCC) { const uint32_t w = (uint32_t)(((uint64_t)x * a.UF[b]) >> 12); W[2u * b] = w; W[2u * b + 1u] = x - w; }
        else if (f & (OBO_JMP | OBO_STOP)) W[2u * b] = x;
        else W[2u * b + 1u] = x;
        const uint32_t e0 = sp ? se[sp - 1u] : nb + 1u;
        ways(b, [&](uint32_t t, uint32_t w) { if (t > b && t < e0) put(t, w); });       // (ways out of the loop wait until its rounds are known)
        while (sp && se[sp - 1u] <= b + 1u) {
            const uint32_t h = sh[sp - 1u], e = se[sp - 1u]; sp--;
            const uint64_t in = X[h]; uint64_t out = 0u;
            for (uint32_t c = h; c < e; c++) ways(c, [&](uint32_t t, uint32_t w) { if (t < h || t >= e) out += w; });
            const uint32_t up = rule == 4u ? 4096u : rule == 1u ? 16u : rule == 3u ? 4u : 8u;
            uint64_t k = out ? (in << 8) / out : (uint64_t)up << 8;                      // rounds, in 1/256
            if (rule == 2u || rule == 3u || k > ((uint64_t)up << 8)) k = (uint64_t)up << 8;
            if (k < 512u) k = rule == 4u ? (k < 256u ? 256u : k) : 512u;
            if (SELF) { uint32_t c = h; while (c < e && !SELF[c]) c++; if (c < e) k = 256u; }      // (the function calls itself there: one round each time, or it would never end)
            const uint64_t q = out ? (in << 16) / out : 0u;                              // what leaves, so that it is what came
            const uint32_t o0 = sp ? se[sp - 1u] : nb + 1u;
            for (uint32_t c = h; c < e; c++) {
                const uint32_t f2 = a.FT[c];
                const auto up_ = [&](uint32_t w) { const uint64_t y = ((uint64_t)w * k) >> 8; return y > most ? most : (uint32_t)y; };
                const auto down = [&](uint32_t w) { const uint64_t y = ((uint64_t)w * q) >> 16; return y > most ? most : (uint32_t)y; };
                X[c] = up_(X[c]);
                uint32_t w0 = W[2u * c], w1 = W[2u * c + 1u]; bool in0 = true;
                if (f2 & (OBO_JCC | OBO_JMP)) { const uint32_t t = a.TG[c]; in0 = t >= h && t < e; } else if (f2 & OBO_STOP) in0 = false;
                const uint32_t t1 = a.next(c); const bool in1 = t1 >= h && t1 < e;
                if (f2 & OBO_TAB) {                                                       // (one word for all entries: those that leave keep the scale of the loop's rounds apart)
                    for (uint32_t j = a.TO[c]; j < a.n && obo_entry(ops[j]); j++) { const uint32_t t = ops[j].imm < (uint64_t)a.n ? a.BN[(uint32_t)ops[j].imm] : nb; if (t >= e && t < o0) put(t, down(w0)); }
                    W[2u * c] = up_(w0);
                    continue;
                }
                w0 = in0 ? up_(w0) : down(w0); w1 = in1 ? up_(w1) : down(w1);
                W[2u * c] = w0; W[2u * c + 1u] = w1;
                if (!in0 && (f2 & (OBO_JCC | OBO_JMP)) && a.TG[c] >= e && a.TG[c] < o0) put(a.TG[c], w0);
                if (!in1 && !(f2 & (OBO_JMP | OBO_STOP)) && t1 >= e && t1 < o0) put(t1, w1);
            }
        }
    }
}
template <class SY>
__device__ __noinline__ void obo_stage(SY& sy, uint32_t lane, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ L, O2Pre* __restrict__ P, uint32_t* __restrict__ S, IrFuncMeta* fm, uint32_t cap, uint32_t c_s, uint32_t c_e, bool sw, bool tests) {
    if (S == nullptr || n < 48u || n >= 0x3FFFFFFFu) return;
    o2_remark(sy, ops, n, c_s, c_e);
    const uint32_t h = (uint32_t)(3ull * n / 7u) - 1u, lanes = sy.max_all(lane + 1u);
    
    // (cap >= n: k_vreg has moved the ops together, and new jumps may need a few places behind them; vr_span, gpu_ir_vreg_k.cuh)
    uint32_t* const A = S + 4u * (size_t)cap + 4u; uint32_t* const Q = (uint32_t*)P;
    OboA a; a.ST = A; a.TO = A + h; a.TG = A + 2u * h; a.ORD = A + 3u * h; a.NX = A + 4u * h; a.CN = A + 5u * h; a.EN = A + 6u * h; a.BN = L; a.n = n; a.moved = 0u; a.tests = tests ? 1u : 0u;
    a.MP = Q; a.NP = Q + h; a.FT = Q + 2u * h; a.PR = (float*)(Q + 3u * h); a.DP = Q + 4u * h; a.LE = Q + 5u * h;
    a.FR = (float*)S; a.UF = S + h; a.PV = S + 2u * h; a.LK = S + 3u * h; a.HD = S + 5u * h; a.TW = (float*)(S + 7u * h);       // (gone when the new code is written there)
    // block numbers
    uint32_t cnt = 0u; bool bad = false, jcc = false, meas = false, ripm = false;
    for (uint32_t i = c_s; i < c_e; i++) {
        const IrOp o = ops[i];
        bool lead = i == 0u || (o.flags & 1u);
        if (i != 0u && !lead) {
            const IrOp p = ops[i - 1u];
            lead = (p.op == IR_JCC && !(obo_entry(p) && obo_entry(o))) || (p.op != IR_JTAB && (o2_du(p).prop & O2P_STOP));
        }
        if (o.op == IR_JMP || o.op == IR_JCC) {
            if ((o.flags & 0x30u) || (o.op == IR_JCC && o.r1 > 15u && !obo_entry(o))) bad = true;
            if (!obo_entry(o)) { jcc |= o.op == IR_JCC; meas |= o.op == IR_JCC && o.r2 != 0u; }
            else if (lead || i == 0u || (!obo_entry(ops[i - 1u]) && ops[i - 1u].op != IR_JTAB)) bad = true;
        }
        // (A function with an IR_RIPMEM, an access to a global by name, is taken only with measured odds: with the guess it gained nothing in the mean and made TSVC Packing 1.8 times slower, docs/causes.md.)
        if (o.op == IR_RIPMEM) ripm = true;
        else if (((o2_du(o).prop & O2P_BAIL) && o.op != IR_ABSMEM) || o.op == IR_CLABEL) bad = true;
        if (o.op == IR_JTAB && (i + 1u >= n || !obo_entry(ops[i + 1u]))) bad = true;
        cnt += lead ? 1u : 0u; L[i] = cnt;
    }
    const uint32_t fl = sy.or_all((bad ? 1u : 0u) | (jcc ? 4u : 0u) | (meas ? 8u : 0u) | (ripm ? 16u : 0u));
    a.meas = fl & 8u;
    if ((fl & 16u) && !a.meas) return;
    if ((fl & 1u) || !(fl & 4u)) return;
    if (lane < n) S[lane] = cnt;
    sy.sync();
    uint32_t before = 0u;
    if (c_s < c_e) for (uint32_t k = 0u; k < lane; k++) before += S[k];
    for (uint32_t i = c_s; i < c_e; i++) L[i] += before - 1u;
    a.nb = sy.max_all(c_s < c_e ? before + cnt : 0u);
    const uint32_t nb = a.nb;
    if (nb < 4u || nb + 1u >= h) return;
    obo_graph(sy, lane, ops, n, c_s, c_e, L, a, sw);
    for (uint32_t b = lane; b < nb; b += lanes) if (a.FT[b] & OBO_JCC) a.PR[b] = obo_prob(ops, a, b);
    sy.sync();
    uint32_t m = 0u;
    if (lane == 0u) m = obo_plan(ops, L, n, cap, a);
    m = sy.max_all(m);
    if (m == 0u) return;
    const bool dup = (m & OBO_M_DUP) != 0u; m &= ~OBO_M_DUP;
    // The new code. Every block's place is known (UF; it moves out of the way of the code first).
    for (uint32_t b = lane; b < nb; b += lanes) { a.NP[b] = a.UF[b]; a.MP[b] = a.PV[b]; }
    sy.sync();
    IrOp* const B = (IrOp*)(((uintptr_t)S + 15u) & ~(uintptr_t)15u);
    const uint32_t* const at = a.NP; const uint32_t end = m > n ? m : n;
    for (uint32_t k = lane; k < nb; k += lanes) {
        const uint32_t b = a.ORD[k], nx = k + 1u < nb ? a.ORD[k + 1u] : nb, f = a.FT[b], e = a.EN[b], fa = a.next(b);
        uint32_t w = at[b];
        auto jump = [&](uint8_t op, uint8_t cc, uint8_t fb, uint32_t s) {       // fb: flag bits that stay (alignment from a profile)
            const uint32_t to = s < nb ? at[s] : end;
            B[w] = IrOp{op, cc, 0, fb, (s > b && to <= w && (s >= a.LE[b] || a.MP[s])) ? IR_NO_HEAD : 0u, (uint64_t)to}; w++;
        };
        auto go = [&](uint8_t fb, uint32_t s) {                                 // a jump, or the return that it leads to
            if (dup && !obo_ret(a, s) && obo_test(a, b, s)) {
                uint8_t cc = 0u;
                for (uint32_t i = a.ST[s], z = a.EN[s]; i < z; i++) { IrOp o = ops[i]; if (obo_none(o)) continue; o.flags &= (uint8_t)~9u; if (o.op == IR_JCC) cc = o.r1; else B[w++] = o; }
                uint32_t x = a.TG[s], y = a.next(s); const bool near = nx < nb && (x == nx || y == nx);
                if (near ? x == nx : a.PR[s] < 0.5f) { const uint32_t t = x; x = y; y = t; cc ^= 1u; }
                jump(IR_JCC, cc, 0u, x);
                // (the test itself still runs in the loop and falls into x: no room in between to align x, the empty ops there would run every time)
                if ((a.FT[s] & OBO_MANY) && B[w - 1u].imm <= (uint64_t)(w - 1u)) B[w - 1u].aux = IR_NO_HEAD;
                if (near) return;
                if (!obo_ret(a, y)) { jump(IR_JMP, 0, 0u, y); return; }
                s = y;
            } else if (!dup || !obo_ret(a, s)) { jump(IR_JMP, 0, fb, s); return; }
            for (uint32_t i = a.ST[s], z = a.EN[s]; i < z; i++) { IrOp o = ops[i]; if (obo_none(o)) continue; o.flags &= (uint8_t)~9u; B[w++] = o; }
        };
        for (uint32_t i = a.ST[b]; i < e; i++) {
            IrOp o = ops[i];
            if (obo_none(o)) continue;
            o.flags &= (uint8_t)~9u;
            if (o.op == IR_JMP || (o.op == IR_JCC && !obo_entry(o))) {
                const uint32_t t = a.TG[b]; const uint8_t fb = t <= b ? (uint8_t)(o.flags & 0xC0u) : (uint8_t)0;
                if (o.op == IR_JMP) { if (t != nx) go(fb, t); }
                else if (nx == t && nx != fa) jump(IR_JCC, (uint8_t)(o.r1 ^ 1u), 0u, fa);
                else if (nx != t && nx != fa && obo_second(a, b)) { jump(IR_JCC, (uint8_t)(o.r1 ^ 1u), 0u, fa); go(fb, t); }      // (the conditional jump goes the likely way)
                else { jump(IR_JCC, o.r1, fb, t); if (nx != fa) go(0u, fa); }
                continue;
            }
            if (obo_entry(o)) o.imm = (uint64_t)(o.imm < (uint64_t)n ? at[L[(uint32_t)o.imm]] : end);
            B[w++] = o;
        }
        if (!(f & (OBO_JCC | OBO_JMP | OBO_STOP | OBO_TAB)) && nx != fa) go(0u, fa);
    }
    sy.sync();
    for (uint32_t i = lane; i < end; i += lanes) ops[i] = (i < m) ? B[i] : IrOp{IR_NOP, 0, 0, 0, 0u, 0ull};
    if (lane == 0u && m > n) fm->ir_len = m;
    sy.sync();
    const uint32_t piece = (end + lanes - 1u) / lanes, r_s = lane * piece < end ? lane * piece : end;       // (the marks are still needed: ir_target_select)
    o2_remark(sy, ops, end, r_s, r_s + piece < end ? r_s + piece : end);
}
