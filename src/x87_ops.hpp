#pragma once
// The x87 operations of long double (docs/longdouble.md): what IR_X87 can do, the bytes of each, the registers it reads and writes (bits of
// regs: 1 = RAX, 2 = RCX, 4 = RDX, 8 = EFLAGS; written ones shifted by 4) and its assembly text. M: an operand in memory, S: the one in st(0).
#include <stdint.h>
enum X87Op : uint8_t {
    X87_ADD, X87_SUB, X87_MUL, X87_DIV,                // st(0) = [rcx] op [rax]
    X87_ADD_MS, X87_SUB_MS, X87_MUL_MS, X87_DIV_MS,    // st(0) = [rcx] op st(0)
    X87_ADD_SM, X87_SUB_SM, X87_MUL_SM, X87_DIV_SM,    // st(0) = st(0) op [rax]
    X87_ADD_SS, X87_SUB_SS, X87_MUL_SS, X87_DIV_SS,    // st(0) = st(1) op st(0), one value less
    X87_CHS, X87_ABS, X87_SQRT,                        // st(0) = op [rax]
    X87_CHS_S, X87_ABS_S, X87_SQRT_S,                  // st(0) = op st(0)
    X87_LOAD,                                          // st(0) = [rax]
    X87_FROM_F64, X87_FROM_F32, X87_FROM_I64,          // ... which has another type
    X87_ZERO, X87_ONE,                                 // st(0) = 0, 1
    X87_STORE,                                         // [rdx] = st(0), which is empty then
    X87_TO_F64, X87_TO_F32,
    X87_TAKE,                                          // X87_STORE behind a call (it also counts as reading rax: the call has a result)
    X87_CUT1, X87_CUT2, X87_CUT3,                      // together, in this order: the int64 at [rdx] = st(0), towards zero (rcx and [rdx + 8] are used)
    X87_CMP_EQ,                                        // EFLAGS = [rcx] ? [rax] as ucomisd sets them, no exception for a quiet NaN
    X87_CMP_GT, X87_CMP_LT,                            // ... with an exception for it; LT: [rax] ? [rcx]
    X87_CMP_Z,                                         // ... 0 ? [rax]
    // ---- and, in the same op, the atomic operations: a fixed piece of code that no pass may move, remove or look through (gpu_cg_atomic.cuh) ----
    ATOM_XCHG1, ATOM_XCHG2, ATOM_XCHG4, ATOM_XCHG8,    // rax <-> [rdx], 1, 2, 4, 8 bytes
    ATOM_XADD1, ATOM_XADD2, ATOM_XADD4, ATOM_XADD8,    // [rdx] += rax, rax = what it was
    ATOM_CAS1, ATOM_CAS2, ATOM_CAS4, ATOM_CAS8,        // if [rdx] == rax: [rdx] = rcx, ZF = 1; else rax = [rdx]
    ATOM_FENCE,                                        // for the processor and the optimizer
    ATOM_BARRIER,                                      // for the optimizer only: no code
    ATOM_PAUSE, ATOM_RDTSC,
    X87_N
};
struct X87Rec { uint8_t n, b[10], regs; const char* text; };
__host__ __device__ inline const X87Rec& x87_rec(uint32_t k) {
    static constexpr X87Rec T[X87_N] = {
        { 6, {0xDB,0x29, 0xDB,0x28, 0xDE,0xC1}, 3, "fldt (%rcx)\n\tfldt (%rax)\n\tfaddp" },
        { 6, {0xDB,0x29, 0xDB,0x28, 0xDE,0xE9}, 3, "fldt (%rcx)\n\tfldt (%rax)\n\t.byte 0xde,0xe9" },   // (fsubp, fdivp: assemblers do not agree on their names)
        { 6, {0xDB,0x29, 0xDB,0x28, 0xDE,0xC9}, 3, "fldt (%rcx)\n\tfldt (%rax)\n\tfmulp" },
        { 6, {0xDB,0x29, 0xDB,0x28, 0xDE,0xF9}, 3, "fldt (%rcx)\n\tfldt (%rax)\n\t.byte 0xde,0xf9" },
        { 4, {0xDB,0x29, 0xDE,0xC1}, 2, "fldt (%rcx)\n\tfaddp" },
        { 4, {0xDB,0x29, 0xDE,0xE1}, 2, "fldt (%rcx)\n\t.byte 0xde,0xe1" },
        { 4, {0xDB,0x29, 0xDE,0xC9}, 2, "fldt (%rcx)\n\tfmulp" },
        { 4, {0xDB,0x29, 0xDE,0xF1}, 2, "fldt (%rcx)\n\t.byte 0xde,0xf1" },
        { 4, {0xDB,0x28, 0xDE,0xC1}, 1, "fldt (%rax)\n\tfaddp" },
        { 4, {0xDB,0x28, 0xDE,0xE9}, 1, "fldt (%rax)\n\t.byte 0xde,0xe9" },
        { 4, {0xDB,0x28, 0xDE,0xC9}, 1, "fldt (%rax)\n\tfmulp" },
        { 4, {0xDB,0x28, 0xDE,0xF9}, 1, "fldt (%rax)\n\t.byte 0xde,0xf9" },
        { 2, {0xDE,0xC1}, 0, "faddp" },
        { 2, {0xDE,0xE9}, 0, ".byte 0xde,0xe9" },
        { 2, {0xDE,0xC9}, 0, "fmulp" },
        { 2, {0xDE,0xF9}, 0, ".byte 0xde,0xf9" },
        { 4, {0xDB,0x28, 0xD9,0xE0}, 1, "fldt (%rax)\n\tfchs" },
        { 4, {0xDB,0x28, 0xD9,0xE1}, 1, "fldt (%rax)\n\tfabs" },
        { 4, {0xDB,0x28, 0xD9,0xFA}, 1, "fldt (%rax)\n\tfsqrt" },
        { 2, {0xD9,0xE0}, 0, "fchs" },
        { 2, {0xD9,0xE1}, 0, "fabs" },
        { 2, {0xD9,0xFA}, 0, "fsqrt" },
        { 2, {0xDB,0x28}, 1, "fldt (%rax)" },
        { 2, {0xDD,0x00}, 1, "fldl (%rax)" },
        { 2, {0xD9,0x00}, 1, "flds (%rax)" },
        { 2, {0xDF,0x28}, 1, "fildll (%rax)" },
        { 2, {0xD9,0xEE}, 0, "fldz" },
        { 2, {0xD9,0xE8}, 0, "fld1" },
        { 2, {0xDB,0x3A}, 4, "fstpt (%rdx)" },
        { 2, {0xDD,0x1A}, 4, "fstpl (%rdx)" },
        { 2, {0xD9,0x1A}, 4, "fstps (%rdx)" },
        { 2, {0xDB,0x3A}, 5, "fstpt (%rdx)" },
        { 7, {0xD9,0x7A,0x08, 0x0F,0xB7,0x4A,0x08}, 4 | (2 << 4), "fnstcw 8(%rdx)\n\tmovzwl 8(%rdx), %ecx" },
        { 10, {0x80,0xCD,0x0C, 0x66,0x89,0x4A,0x0A, 0xD9,0x6A,0x0A}, 6 | ((2 | 8) << 4), "orb $12, %ch\n\tmovw %cx, 10(%rdx)\n\tfldcw 10(%rdx)" },
        { 5, {0xDF,0x3A, 0xD9,0x6A,0x08}, 4, "fistpll (%rdx)\n\tfldcw 8(%rdx)" },
        { 8, {0xDB,0x28, 0xDB,0x29, 0xDF,0xE9, 0xDD,0xD8}, 3 | (8 << 4), "fldt (%rax)\n\tfldt (%rcx)\n\tfucomip %st(1), %st\n\tfstp %st(0)" },
        { 8, {0xDB,0x28, 0xDB,0x29, 0xDF,0xF1, 0xDD,0xD8}, 3 | (8 << 4), "fldt (%rax)\n\tfldt (%rcx)\n\tfcomip %st(1), %st\n\tfstp %st(0)" },
        { 8, {0xDB,0x29, 0xDB,0x28, 0xDF,0xF1, 0xDD,0xD8}, 3 | (8 << 4), "fldt (%rcx)\n\tfldt (%rax)\n\tfcomip %st(1), %st\n\tfstp %st(0)" },
        { 8, {0xDB,0x28, 0xD9,0xEE, 0xDF,0xE9, 0xDD,0xD8}, 1 | (8 << 4), "fldt (%rax)\n\tfldz\n\tfucomip %st(1), %st\n\tfstp %st(0)" },
        { 2, {0x86,0x02}, 5 | (1 << 4), "xchgb %al, (%rdx)" },
        { 3, {0x66,0x87,0x02}, 5 | (1 << 4), "xchgw %ax, (%rdx)" },
        { 2, {0x87,0x02}, 5 | (1 << 4), "xchgl %eax, (%rdx)" },
        { 3, {0x48,0x87,0x02}, 5 | (1 << 4), "xchgq %rax, (%rdx)" },
        { 4, {0xF0,0x0F,0xC0,0x02}, 5 | (9 << 4), "lock xaddb %al, (%rdx)" },
        { 5, {0xF0,0x66,0x0F,0xC1,0x02}, 5 | (9 << 4), "lock xaddw %ax, (%rdx)" },
        { 4, {0xF0,0x0F,0xC1,0x02}, 5 | (9 << 4), "lock xaddl %eax, (%rdx)" },
        { 5, {0xF0,0x48,0x0F,0xC1,0x02}, 5 | (9 << 4), "lock xaddq %rax, (%rdx)" },
        { 4, {0xF0,0x0F,0xB0,0x0A}, 7 | (9 << 4), "lock cmpxchgb %cl, (%rdx)" },
        { 5, {0xF0,0x66,0x0F,0xB1,0x0A}, 7 | (9 << 4), "lock cmpxchgw %cx, (%rdx)" },
        { 4, {0xF0,0x0F,0xB1,0x0A}, 7 | (9 << 4), "lock cmpxchgl %ecx, (%rdx)" },
        { 5, {0xF0,0x48,0x0F,0xB1,0x0A}, 7 | (9 << 4), "lock cmpxchgq %rcx, (%rdx)" },
        { 3, {0x0F,0xAE,0xF0}, 0, "mfence" },
        { 0, {0}, 0, "" },
        { 2, {0xF3,0x90}, 0, "pause" },
        { 2, {0x0F,0x31}, (5 << 4), "rdtsc" },
    };
    return T[k < X87_N ? k : 0u];
}
template <class E>
__host__ __device__ inline void ir_emit_x87(E& e, uint8_t k) { const X87Rec& r = x87_rec(k); for (uint32_t i = 0; i < r.n; i++) e.emit8(r.b[i]); }
