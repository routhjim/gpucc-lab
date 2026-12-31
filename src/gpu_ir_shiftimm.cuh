#pragma once
// ============================================================
// opt2, late folding: a 32-bit shift whose count in CL is a known constant.
//
//     mov C,ecx; ...; shl cl,R      ->   ...; shl C,R          (shr, sar alike)
//
// The value pass does this for 64-bit shifts (IR_SHL_CL64 ...). The 32-bit immediate forms exist only from the
// combiner on (ir ops "created behind the combiner"), so 32-bit shifts are done here. They come from counts
// that the parser does not see as plain constants, `x << (8 * sizeof(t))`, and from `*p >>= 1`.
// The processor takes the count modulo 32. A count of 0 stays: `shl cl,R` then still clears the upper half of R.
// Part of O2F_IMM (GPUCC_OPT2C bit 5). Test: tests/hip/shiftimm.c.
// ============================================================
__host__ __device__ inline bool o2f_shift_imm(IrOp* ops, const uint32_t* L, uint32_t n, uint32_t c_s, uint32_t i) {
    const IrOp o = ops[i];
    if (o.r1 >= 16u || o.r1 == RCX || (o.flags & 0x30u)) return false;
    O2FSpan s;
    const uint32_t j = o2f_def(ops, c_s, i, RCX, s, 8);
    if (j == 0xFFFFFFFFu || (ops[j].op != IR_MOV_RI32 && ops[j].op != IR_MOV_RI64) || (ops[j].flags & 0x30u)) return false;
    const uint8_t k = (uint8_t)(ops[j].imm & 31u);
    if (k == 0u) return false;
    ops[i].op = (uint8_t)(o.op == IR_SHL_CL32 ? IR_SHL_I32 : o.op == IR_SHR_CL32 ? IR_SHR_I32 : IR_SAR_I32);
    ops[i].r2 = k;
    const uint32_t lo = (i + 1u < n) ? L[i + 1u] : O2_ALL;
    if (!((lo | s.use) & O2_G(RCX))) ops[j].op = IR_NOP;     // (L of the ops in between stays a superset)
    return true;
}
