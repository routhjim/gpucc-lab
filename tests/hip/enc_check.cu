// The machine code of every IR op with every general register in each of its fields (tests/hip/enc_check.py compares the disassembly).
// Host code only: the device's encoder, compiled for the host. Output: the code in argv[1]; on stdout one line per op:
//   <offset> <length> <op> <group> <r1> <r2> <index>      (-1: the field is no general register; the first of a group has the reference registers)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "cuda_runtime.h"
static inline int enc_popc(unsigned x) { return __builtin_popcount(x); }
#define __popc enc_popc
// device functions that optimiser stages in the included files name; never called here, but the host needs something of that name
__attribute__((host)) static inline unsigned atomicOr(unsigned* p, unsigned v) { const unsigned o = *p; *p |= v; return o; }
__attribute__((host)) static inline unsigned atomicAdd(unsigned* p, unsigned v) { const unsigned o = *p; *p += v; return o; }
__attribute__((host)) static inline unsigned atomicMin(unsigned* p, unsigned v) { const unsigned o = *p; if (v < o) *p = v; return o; }
__attribute__((host)) static inline unsigned atomicMax(unsigned* p, unsigned v) { const unsigned o = *p; if (v > o) *p = v; return o; }
__attribute__((host)) static inline int __ffs(int v) { return __builtin_ffs(v); }
__attribute__((host)) static inline int __ffs(unsigned v) { return __builtin_ffs((int)v); }
__attribute__((host)) static inline unsigned __float_as_uint(float f) { unsigned u; __builtin_memcpy(&u, &f, 4); return u; }
#undef __device__
#define __device__ __attribute__((host)) __attribute__((device))
#define GPUCC_PARTS 0x0010u
#include "../../src/gpu_ir.cuh"
#include "../../src/gpu_ir_opt2.cuh"
#include "enc_switch.inc"      // emit_one_ir_op(), cut out of gpu_ir.cuh by enc_check.sh
static std::vector<uint8_t> out; static int group;
static void one(IrOp o, int a, int b, int x, bool stub) {
    uint8_t buf[256]; X64Asm e{}; e.buf = buf; e.cap = sizeof buf; RelocRec rel[4]; e.relocs = rel; e.max_relocs = 4;
    if (a >= 0) o.r1 = (uint8_t)a;
    if (b >= 0) o.r2 = (uint8_t)b;
    if (x >= 0) o.aux = o.op == IR_VEX ? ((o.aux & ~(15u << 24)) | ((uint32_t)x << 24)) : ((o.aux & ~15u) | (uint32_t)x);
    uint32_t n;
    if (stub) { P32Stub t; ir_p32_stub(o, t); memcpy(buf, t.b, t.n); n = t.n; }
    else { IrFuncMeta fm{}; emit_one_ir_op(o, fm, e); n = e.pos; }
    printf("%zu %u %u %d %d %d %d\n", out.size(), n, o.op, group, a, b, x);
    out.insert(out.end(), buf, buf + n);
    if (o.op == IR_VEX) out.insert(out.end(), 15, 0x90);       // (some are no instruction at one of the widths: room for the disassembler to find back)
}
static const int R1 = 6, R2 = 7, RX = 3;      // rsi, rdi, rbx: nothing uses them without naming them, and their bytes need a prefix
static void all(const IrOp& o, bool g1, bool g2, bool gx, bool base1, bool base2, bool stub = false) {
    group++;
    one(o, g1 ? R1 : -1, g2 ? R2 : -1, gx ? RX : -1, stub);
    for (int a = 0; a < (g1 ? 16 : 1); a++) for (int b = 0; b < (g2 ? 16 : 1); b++) for (int x = 0; x < (gx ? 16 : 1); x++) {
        if (g1 && (a == 4 || a == 5) && !base1) continue;
        if (g2 && (b == 4 || b == 5) && !base2) continue;
        if (gx && (x == 4 || x == 5)) continue;
        one(o, g1 ? a : -1, g2 ? b : -1, gx ? x : -1, stub);
    }
}
int main(int argc, char** argv) {
    static const int32_t disp[] = {0, 8, -8, 0x1234};
    for (uint32_t op = 1; op <= IR_FPC; op++) {
        IrOp o{(uint8_t)op, 0, 0, 0, 0u, 0ull};
        switch (op) {
            case IR_PROLOGUE_SUB_RSP: case IR_LEAVE: case IR_RET: case IR_JMP: case IR_CALL_SYM: case IR_FRAME_KILL: case IR_CLABEL: case IR_FPC: case IR_INLINE_ASM: case IR_ASM_BARRIER: case IR_RAW_BYTES: case IR_UD2: case IR_UD2_P32: continue;
            case IR_CALL_R64: all(o, true, false, false, false, false); continue;
            case IR_JCC: continue;
            case IR_VEX: continue;      // (below)
            case IR_P32_DEC: for (int st = 0; st < 2; st++) { o.imm = 4; all(o, true, false, false, false, false, st); } continue;
            case IR_P32_ENC: for (int st = 0; st < 2; st++) { o.imm = 4; all(o, true, true, false, false, false, st); } continue;
            default: break;
        }
        const O2Dsc t = O2_DSC.e[op];
        const bool g1 = (t.w & (O2D_UG1 | O2D_DG1)) != 0u, g2 = (t.w & (O2D_UG2 | O2D_DG2)) != 0u;
        if (!g1 && !g2) continue;
        if (ir_is_mem_op((uint8_t)op) || op == IR_LEA) {
            const bool st = op == IR_MOV_MR64 || op == IR_MOV_MR32 || op == IR_MOV_MR16 || op == IR_MOV_MR8 || op == IR_MOVSD_MX || op == IR_MOVSS_MX;
            for (int32_t d : disp) {
                o.imm = (uint64_t)(int64_t)d; o.aux = 0u;
                if (op != IR_LEA_IDX) all(o, g1, g2, false, st, !st);
                if (op != IR_LEA && op != IR_RESTORE64) for (uint32_t sc = 0; sc < 4u; sc += 3u) { o.aux = IR_IDX_MAGIC | (sc << 8); all(o, g1, g2, true, st, !st); }
            }
            continue;
        }
        o.imm = 5;
        if (!g2) o.r2 = 3;
        if (!g1) o.r1 = 2;
        all(o, g1, g2, op == IR_BZHI64 || op == IR_BZHI32, false, false);
    }
    for (uint32_t in = 0; in < 256u; in++) {
        const uint32_t info = vec_insn_info(in);
        if (!info) continue;
        const uint32_t f = VX_FORM(info);
        IrOp o{IR_VEX, 1, 0, 0, 0u, 0ull};
        if (f == VF_GX) { o.aux = vec_mk_aux(in, 0, 2, 0, 0, false); all(o, false, false, true, false, false); continue; }
        if (f == VF_XG) { o.aux = vec_mk_aux(in, 0, 2, 0, 0, false); all(o, true, false, false, false, false); continue; }
        if (f == VF_NONE || f == VF_VMI) continue;      // (shifts by a constant: no memory operand before AVX-512, and so no general register)
        for (int32_t d : disp) for (uint32_t hi = 1; hi <= 9u; hi += 8u) for (uint32_t l = 0; l < 2u; l++) {
            o.imm = (uint64_t)(int64_t)d; o.r1 = (uint8_t)hi;
            o.aux = vec_mk_aux(in, l, 2, 0, 0, true); all(o, false, true, false, false, true);
            o.aux |= VX_IDX | (2u << 29); all(o, false, true, true, false, true);
        }
    }
    FILE* fo = fopen(argv[1], "wb"); fwrite(out.data(), 1, out.size(), fo); fclose(fo);
    return 0;
}
