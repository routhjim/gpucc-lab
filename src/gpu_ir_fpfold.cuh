#pragma once
// ============================================================
// Floating-point arithmetic on constants (O2_SW_FPFOLD; GPUCC_FPFOLD=0 or -frounding-math switches it off). docs/gaps.md.
// Included by gpu_ir_opt2.cuh; opt2_run calls o2q_stage behind the rounds, in front of the stages for loops.
//
// The code generator builds a floating-point constant in a general register: `mov rax,bits ; movq xmm0,rax`. Inside one piece of straight
// code this stage finds
//     a OP b, both constants           -> the constant of a becomes the result, the operation goes      (+ - * /, sign changes)
//     (float) a, (double) a, (double) i -> the same
//     x / b, b a power of two           -> x * (1 / b), which is exact: the same result, rounding and exceptions
// Constants are not followed through memory or from one piece of code to the next.
//
// The result is the one the processor would compute, rounded to nearest. Nothing is folded whose execution would raise a flag other than
// inexact: operands and result have to be normal numbers or zeros, a zero result only from zeros or from a - a.
// ============================================================
__device__ __forceinline__ bool o2q_ok64(uint64_t u) { const uint32_t e = (uint32_t)(u >> 52) & 0x7FFu; return (e != 0u && e != 0x7FFu) || (u << 1) == 0ull; }
__device__ __forceinline__ bool o2q_ok32(uint32_t u) { const uint32_t e = (u >> 23) & 0xFFu; return (e != 0u && e != 0xFFu) || (u << 1) == 0u; }
__device__ __forceinline__ uint64_t o2q_u(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }
__device__ __forceinline__ double o2q_d(uint64_t u) { double d; memcpy(&d, &u, 8); return d; }
__device__ __forceinline__ uint32_t o2q_uf(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
__device__ __forceinline__ float o2q_f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
// op: 0 + 1 - 2 * 3 /. (One operation per call, so that nothing is contracted.)
__device__ __noinline__ bool o2q_eval64(uint32_t op, uint64_t a, uint64_t b, uint64_t& r) {
    if (!o2q_ok64(a) || !o2q_ok64(b)) return false;
    const double x = o2q_d(a), y = o2q_d(b); double z;
    const bool az = (a << 1) == 0ull, bz = (b << 1) == 0ull;
    if (op == 0u) z = x + y; else if (op == 1u) z = x - y; else if (op == 2u) z = x * y;
    else {
        if (bz) return false;
        z = x / y;
        if (!az) {   // the nearest of the three candidates, by the exact remainder
            const uint64_t q = o2q_u(z);
            if (!o2q_ok64(q) || !o2q_ok64(q - 1u) || !o2q_ok64(q + 1u)) return false;
            uint64_t best = q; double e = __builtin_fabs(__builtin_fma(-z, y, x));
            for (int k = -1; k <= 1; k += 2) { const uint64_t c = q + (uint64_t)(int64_t)k; const double f = __builtin_fabs(__builtin_fma(-o2q_d(c), y, x)); if (f < e) { e = f; best = c; } }
            z = o2q_d(best);
        }
    }
    r = o2q_u(z);
    if (!o2q_ok64(r)) return false;
    return (r << 1) != 0ull || op <= 1u || az || bz;      // (a product or quotient of two numbers that vanishes has underflowed)
}
__device__ __noinline__ bool o2q_eval32(uint32_t op, uint32_t a, uint32_t b, uint32_t& r) {
    uint64_t w; const uint64_t x = o2q_u((double)o2q_f(a)), y = o2q_u((double)o2q_f(b));
    if (!o2q_ok32(a) || !o2q_ok32(b) || !o2q_eval64(op, x, y, w)) return false;   // (53 bits are enough to round twice)
    r = o2q_uf((float)o2q_d(w));
    return o2q_ok32(r) && ((r << 1) != 0u || (w << 1) == 0ull);
}
// A constant in an XMM register: its bits, the op that moved it there (0: it came as a copy) and the op that made it in a general register.
// clean: nothing has read the XMM register since.
struct O2QX { uint64_t v; uint32_t xi, gi; bool known, clean; };
struct O2QG { uint64_t v; uint32_t gi; bool known, clean; };

__device__ __noinline__ uint32_t o2q_chunk(IrOp* ops, const uint32_t* L, uint32_t n, uint32_t c_s, uint32_t c_e) {
    O2QX X[14]; O2QG G[16];
    uint32_t chg = 0u;
    auto reset = [&]() { for (uint32_t r = 0u; r < 14u; r++) X[r].known = false; for (uint32_t r = 0u; r < 16u; r++) G[r].known = false; };
    reset();
    // May the constant that register x holds be replaced by v where it is made? Only x gets it, and the general register is dead behind the move.
    auto can = [&](uint32_t x, uint64_t v) -> bool {
        const O2QX& k = X[x];
        if (!k.known || !k.clean || k.xi == 0u || k.xi + 1u >= n) return false;
        if (L[k.xi + 1u] & O2_G(ops[k.gi].r1)) return false;
        return v != 0ull || ops[k.gi].imm == 0ull;       // (`mov r,0` is encoded as an xor, which writes the flags)
    };
    auto set = [&](uint32_t x, uint64_t v) { O2QX& k = X[x]; ops[k.gi].op = IR_MOV_RI64; ops[k.gi].imm = v; k.v = v; chg++; };
    for (uint32_t i = c_s; i < c_e; i++) {
        const IrOp o = ops[i];
        if ((o.flags & 1u) || o.op == IR_CLABEL) reset();
        if (o.op == IR_NOP || o.op == IR_FRAME_KILL || o.op == IR_CLABEL) continue;
        const O2Du du = o2_du(o);
        if (du.prop & (O2P_BAIL | O2P_STOP | O2P_BRANCH | O2P_CALL)) { reset(); continue; }
        if (o.op == IR_MOV_RI64 || o.op == IR_MOV_RI32) { G[o.r1] = O2QG{o.op == IR_MOV_RI32 ? (uint64_t)(uint32_t)o.imm : o.imm, i, true, true}; continue; }
        if (o.op == IR_MOVQ_XR && o.r1 < 14u) {
            const O2QG g = G[o.r2];
            X[o.r1] = O2QX{g.v, i, g.gi, g.known, g.known && g.clean};
            G[o.r2].clean = false;
            continue;
        }
        if (o.op == IR_MOVAPS_XX && o.r1 < 14u && o.r2 < 14u) {
            // (a copy of a register that ends here is as good as the original: what made that one makes this one)
            const O2QX s = X[o.r2]; const bool moved = s.known && s.clean && o.r1 != o.r2 && i + 1u < n && !(L[i + 1u] & o2_x(o.r2));
            X[o.r2].clean = false;
            X[o.r1] = moved ? s : O2QX{s.v, 0u, 0u, s.known, false};
            continue;
        }
        if (o.op == IR_CVTSI2SD64 && o.r1 < 14u && G[o.r2].known && G[o.r2].clean && i + 1u < n && !(L[i + 1u] & O2_G(o.r2))) {
            const int64_t v = (int64_t)G[o.r2].v; const uint64_t d = o2q_u((double)v);
            if (v != 0) {
                ops[G[o.r2].gi].op = IR_MOV_RI64; ops[G[o.r2].gi].imm = d; ops[i].op = IR_MOVQ_XR; chg++;
                X[o.r1] = O2QX{d, i, G[o.r2].gi, true, true}; G[o.r2].known = false;
                continue;
            }
        }
        uint32_t k = 99u; bool sd = true;
        switch (o.op) {
            case IR_ADDSD: k = 0u; break; case IR_SUBSD: k = 1u; break; case IR_MULSD: k = 2u; break; case IR_DIVSD: k = 3u; break;
            case IR_ADDSS: k = 0u; sd = false; break; case IR_SUBSS: k = 1u; sd = false; break; case IR_MULSS: k = 2u; sd = false; break; case IR_DIVSS: k = 3u; sd = false; break;
            case IR_PXOR_XX: k = 4u; break; case IR_CVTSD2SS: k = 5u; break; case IR_CVTSS2SD: k = 6u; break;
            default: break;
        }
        if (k != 99u && o.r1 < 14u && o.r2 < 14u && !(o.flags & 0x30u)) {
            const O2QX a = X[o.r1], b = X[o.r2];
            uint64_t v = 0ull; uint32_t w = 0u; bool ok = false;
            if (k >= 5u) {          // a conversion: of b, into a
                if (o.r1 == o.r2 && b.known) {
                    if (k == 5u && o2q_ok64(b.v)) { w = o2q_uf((float)o2q_d(b.v)); ok = o2q_ok32(w) && ((w << 1) != 0u || (b.v << 1) == 0ull); v = w; }
                    if (k == 6u && o2q_ok32((uint32_t)b.v)) { v = o2q_u((double)o2q_f((uint32_t)b.v)); ok = true; }
                }
            } else if (a.known && b.known && o.r1 != o.r2) {
                if (k == 4u) { v = a.v ^ b.v; ok = true; }
                else if (sd) ok = o2q_eval64(k, a.v, b.v, v);
                else { ok = o2q_eval32(k, (uint32_t)a.v, (uint32_t)b.v, w); v = w; }
            }
            if (ok && can(o.r1, v)) {
                X[o.r2].clean = X[o.r2].clean && o.r1 == o.r2;
                set(o.r1, v); ops[i].op = IR_NOP;
                continue;
            }
            // (the constant of a came as a copy: then that of b becomes the result, if b ends here)
            if (ok && k <= 4u && i + 1u < n && !(L[i + 1u] & o2_x(o.r2)) && can(o.r2, v)) {
                set(o.r2, v); ops[i] = IrOp{IR_MOVAPS_XX, o.r1, o.r2, o.flags, 0u, 0ull};
                X[o.r1] = O2QX{v, 0u, 0u, true, false}; X[o.r2].clean = false;
                continue;
            }
            // division by a power of two
            if (k == 3u && b.known && !a.known && o.r1 != o.r2 && i + 1u < n && !(L[i + 1u] & o2_x(o.r2))) {
                const uint32_t ex = sd ? (uint32_t)(b.v >> 52) & 0x7FFu : ((uint32_t)b.v >> 23) & 0xFFu, top = sd ? 0x7FFu : 0xFFu, bias = sd ? 1023u : 127u;
                const bool p2 = sd ? (b.v << 12) == 0ull : ((uint32_t)b.v << 9) == 0u;
                if (p2 && ex > 1u && ex < top - 2u) {
                    const uint64_t rv = sd ? (b.v & (1ull << 63)) | ((uint64_t)(2u * bias - ex) << 52) : (uint64_t)(((uint32_t)b.v & 0x80000000u) | ((2u * bias - ex) << 23));
                    if (can(o.r2, rv)) { set(o.r2, rv); ops[i].op = (uint8_t)(sd ? IR_MULSD : IR_MULSS); }
                }
            }
        }
        for (uint32_t r = 0u; r < 14u; r++) { if (du.use & o2_x(r)) X[r].clean = false; if (du.def & o2_x(r)) X[r].known = false; }
        for (uint32_t r = 0u; r < 16u; r++) { if (du.use & O2_G(r)) G[r].clean = false; if (du.def & O2_G(r)) G[r].known = false; }
    }
    return chg;
}
template <class SY>
__device__ __noinline__ void o2q_stage(SY& sy, IrOp* __restrict__ ops, uint32_t n, uint32_t* __restrict__ L, O2Pre* __restrict__ P, uint32_t c_s, uint32_t c_e) {
    uint32_t my_any = 0u;
    for (uint32_t i = c_s; i < c_e; i++) if (ops[i].op == IR_MOVQ_XR || ops[i].op == IR_CVTSI2SD64) my_any = 1u;
    if (!sy.any(my_any != 0u)) return;
    if (!o2l_liveness(sy, ops, n, L, P, c_s, c_e)) return;
    const uint32_t my_chg = o2q_chunk(ops, L, n, c_s, c_e);
    if (!sy.any(my_chg != 0u)) return;
    if (o2l_liveness(sy, ops, n, L, P, c_s, c_e)) o2_dce_chunk(ops, L, n, c_s, c_e);
    sy.sync();
}
