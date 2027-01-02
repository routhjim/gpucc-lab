#pragma once
#include "x87_ops.hpp"
#include "common.cuh"
#include "gpu_vec_ops.hpp"

// ============================================================
// GPU x86-64 + SSE2 Machine Code Encoder (SysV AMD64 ABI)
// ============================================================
// Clean, exact, PIE-compatible x86-64 instruction encoder running in CUDA __device__ code.

enum X64Reg : uint8_t {
    RAX = 0, RCX = 1, RDX = 2, RBX = 3,
    RSP = 4, RBP = 5, RSI = 6, RDI = 7,
    R8  = 8, R9  = 9, R10 = 10, R11 = 11,
    R12 = 12, R13 = 13, R14 = 14, R15 = 15
};

enum X64Xmm : uint8_t {
    XMM0 = 0, XMM1 = 1, XMM2 = 2, XMM3 = 3,
    XMM4 = 4, XMM5 = 5, XMM6 = 6, XMM7 = 7,
    XMM8 = 8, XMM9 = 9, XMM10 = 10, XMM11 = 11,
    XMM12 = 12, XMM13 = 13, XMM14 = 14, XMM15 = 15
};

// x86-64 condition codes (for jcc / setcc)
enum X64CC : uint8_t {
    CC_O  = 0x0, CC_NO = 0x1,
    CC_B  = 0x2, CC_AE = 0x3, // unsigned <, >=
    CC_E  = 0x4, CC_NE = 0x5, // ==, !=
    CC_BE = 0x6, CC_A  = 0x7, // unsigned <=, >
    CC_S  = 0x8, CC_NS = 0x9,
    CC_P  = 0xA, CC_NP = 0xB,
    CC_L  = 0xC, CC_GE = 0xD, // signed <, >=
    CC_LE = 0xE, CC_G  = 0xF  // signed <=, >
};

// ELF64 x86-64 relocation types
enum ElfRelocType : uint8_t {
    R_X86_64_NONE      = 0,
    R_X86_64_64        = 1,
    R_X86_64_PC32      = 2,
    R_X86_64_PLT32     = 4,
    R_X86_64_GOTPCREL  = 9,
    R_X86_64_32        = 10,
    R_X86_64_32S       = 11,
    R_X86_64_GOTTPOFF  = 22,
    R_X86_64_REX_GOTPCRELX = 42
};

// Target kind for relocation (symbol vs rodata/data/bss section offset)
enum RelocTargetKind : uint8_t {
    REL_SYM    = 0, // sym_id is TU symbol index
    REL_RODATA = 1, // sym_id is byte offset inside TU's .rodata
    REL_DATA   = 2, // sym_id is byte offset inside TU's .data
    REL_BSS    = 3  // sym_id is byte offset inside TU's .bss
};

struct RelocRec {
    uint32_t offset;      // byte offset within function code (or .data / custom section)
    uint32_t target_id;   // sym_id or section offset
    int32_t  addend;
    uint8_t  type;        // ElfRelocType
    uint8_t  target_kind; // RelocTargetKind
    uint8_t  src_sec;     // 0/.data=default, >=5 = custom section index (section - 5)
    uint8_t  pad;
};

struct X64Asm {
    uint8_t*  buf;
    uint32_t  pos;
    uint32_t  cap;
    RelocRec* relocs;
    uint32_t  num_relocs;
    uint32_t  max_relocs;
    bool      overflow;
    uint8_t   idx_reg = 0xFFu;   // pending index register for the next memory operand (0xFF = none)
    uint8_t   idx_scale = 0;
    uint8_t   rip_on = 0;        // the next memory operand is 1 [rip + rip_sym + disp] (IR_RIPMEM), 2 [rip_sym + disp + base, or index if one is pending] (IR_ABSMEM)
    uint32_t  rip_sym = 0;

    __device__ __forceinline__ void emit8(uint8_t b) {
        if (pos < cap) buf[pos] = b;
        else overflow = true;
        pos++;
    }
    __device__ __forceinline__ void set_next_seg(uint8_t seg) {
        if (seg == 1) emit8(0x65);
        else if (seg == 2) emit8(0x64);
    }
    __device__ __forceinline__ void emit16(uint16_t v) {
        emit8((uint8_t)(v & 0xFF));
        emit8((uint8_t)((v >> 8) & 0xFF));
    }
    __device__ __forceinline__ void emit32(uint32_t v) {
        emit8((uint8_t)(v & 0xFF));
        emit8((uint8_t)((v >> 8) & 0xFF));
        emit8((uint8_t)((v >> 16) & 0xFF));
        emit8((uint8_t)((v >> 24) & 0xFF));
    }
    __device__ __forceinline__ void emit64(uint64_t v) {
        emit32((uint32_t)(v & 0xFFFFFFFFULL));
        emit32((uint32_t)(v >> 32));
    }
    __device__ __forceinline__ void patch32(uint32_t at, uint32_t v) {
        if (at + 4 <= cap) {
            buf[at]     = (uint8_t)(v & 0xFF);
            buf[at + 1] = (uint8_t)((v >> 8) & 0xFF);
            buf[at + 2] = (uint8_t)((v >> 16) & 0xFF);
            buf[at + 3] = (uint8_t)((v >> 24) & 0xFF);
        }
    }
    __device__ __forceinline__ bool try_get_single_imm(uint32_t, int64_t&) const { return false; }
    __device__ __forceinline__ bool x87_unstore(uint32_t, bool) { return false; }
    __device__ __forceinline__ bool take_frame_lea(int32_t&) { return false; }
    __device__ __forceinline__ bool drop_vec_store(int32_t) { return false; }
    __device__ __forceinline__ bool drop_pop_rcx() { return false; }
    __device__ __forceinline__ void vec_legacy() {}
    uint32_t vec_mark = 0u;
    __device__ __forceinline__ bool mov_ymm(uint8_t, uint8_t) { return false; }
    __device__ __forceinline__ void ymm_live() {}
    __device__ __forceinline__ bool x87_unstore_left(uint32_t) { return false; }
    __device__ __forceinline__ bool try_pop_rax_load(uint32_t) { return false; }
    __device__ __forceinline__ bool c1_frame_addr(uint32_t, int32_t&, uint32_t&) const { return false; }   // (IR recorder only)
    __device__ __forceinline__ bool cg_tail_push_imm_pop(int64_t&, uint32_t&) const { return false; }                  // (IR recorder only)
    __device__ __forceinline__ bool cg_pop_byte_load() { return false; }                                    // (IR recorder only)
    __device__ __forceinline__ bool c1_frame_load(uint32_t, int32_t&) const { return false; }
    // F (front-end facts): the IR recorder only
    __device__ __forceinline__ void f_acc(uint32_t) {}
    __device__ __forceinline__ void f_depth(int) {}
    __device__ __forceinline__ void f_nonvol(bool) const {}
    __device__ __forceinline__ void f_cold(bool) {}
    __device__ __forceinline__ bool f_is_cold() const { return false; }
    __device__ __forceinline__ void f_mark_cold(uint32_t, uint32_t) {}
    __device__ __forceinline__ void add_reloc(uint32_t off, uint32_t target_id, int32_t addend, uint8_t type, uint8_t tkind) {
        if (num_relocs < max_relocs) {
            relocs[num_relocs] = {off, target_id, addend, type, tkind};
        } else {
            overflow = true;
        }
        num_relocs++;
    }

    __device__ __forceinline__ void rex(bool w, uint8_t r, uint8_t x, uint8_t b) {
        if (idx_reg != 0xFFu) x = idx_reg;
        uint8_t v = 0x40 | (w ? 8 : 0) | ((r >> 3) << 2) | ((x >> 3) << 1) | (b >> 3);
        if (v != 0x40) emit8(v);
    }
    __device__ __forceinline__ void rex_force(bool w, uint8_t r, uint8_t x, uint8_t b) {
        if (idx_reg != 0xFFu) x = idx_reg;
        uint8_t v = 0x40 | (w ? 8 : 0) | ((r >> 3) << 2) | ((x >> 3) << 1) | (b >> 3);
        emit8(v);
    }
    // The next memory operand gets this index register (consumed by emit_mem_disp).
    __device__ __forceinline__ void set_next_index(uint8_t idx, uint8_t scale) { idx_reg = idx; idx_scale = scale; }
    __device__ __forceinline__ void movaps_xx(uint8_t d, uint8_t s) { rex(false, d, 0, s); emit8(0x0F); emit8(0x28); modrm(3, d, s); }
    __device__ __forceinline__ void cmov64(uint8_t cc, uint8_t d, uint8_t s) { rex(true, d, 0, s); emit8(0x0F); emit8(0x40 + (cc & 15)); modrm(3, d, s); }
    __device__ __forceinline__ void rol_i(bool w, uint8_t d, uint8_t imm) { rex(w, 0, 0, d); emit8(0xC1); modrm(3, 0, d); emit8(imm); }
    __device__ __forceinline__ void rol32_i(uint8_t d, uint8_t i) { rol_i(false, d, i); }
    __device__ __forceinline__ void rol64_i(uint8_t d, uint8_t i) { rol_i(true, d, i); }
    __device__ __forceinline__ void modrm(uint8_t mod, uint8_t reg, uint8_t rm) {
        emit8((uint8_t)((mod << 6) | ((reg & 7) << 3) | (rm & 7)));
    }
    __device__ __forceinline__ void sib(uint8_t scale, uint8_t idx, uint8_t base) {
        emit8((uint8_t)((scale << 6) | ((idx & 7) << 3) | (base & 7)));
    }

    // Emit ModR/M (+ SIB if RSP/R12) + disp for [base + disp]
    __device__ __forceinline__ void emit_mem_disp(uint8_t reg_field, uint8_t base, int32_t disp) {
        uint8_t b3 = base & 7;
        if (rip_on == 2u) {
            rip_on = 0;
            if (idx_reg != 0xFFu) { const uint8_t ix = idx_reg; idx_reg = 0xFFu; modrm(0, reg_field, 4); sib(idx_scale, ix, 5); }
            else { modrm(2, reg_field, base); if (b3 == 4) sib(0, 4, base); }
            add_reloc(pos, rip_sym, disp, R_X86_64_32S, REL_SYM); emit32(0); return;
        }
        if (rip_on) { rip_on = 0; modrm(0, reg_field, 5); add_reloc(pos, rip_sym, disp - 4, R_X86_64_PC32, REL_SYM); emit32(0); return; }
        if (idx_reg != 0xFFu) {   // [base + index * 2^scale + disp]: always a SIB byte
            const uint8_t ix = idx_reg, sc = idx_scale;
            idx_reg = 0xFFu;
            if (disp == 0 && b3 != 5) { modrm(0, reg_field, 4); sib(sc, ix, base); }
            else if (disp >= -128 && disp <= 127) { modrm(1, reg_field, 4); sib(sc, ix, base); emit8((uint8_t)(int8_t)disp); }
            else { modrm(2, reg_field, 4); sib(sc, ix, base); emit32((uint32_t)disp); }
            return;
        }
        if (disp == 0 && b3 != 5) { // RBP/R13 require disp8=0
            modrm(0, reg_field, base);
            if (b3 == 4) sib(0, 4, base);
        } else if (disp >= -128 && disp <= 127) {
            modrm(1, reg_field, base);
            if (b3 == 4) sib(0, 4, base);
            emit8((uint8_t)(int8_t)disp);
        } else {
            modrm(2, reg_field, base);
            if (b3 == 4) sib(0, 4, base);
            emit32((uint32_t)disp);
        }
    }

    // ---- Basic control / stack ----
    __device__ __forceinline__ void nop() { emit8(0x90); }
    __device__ __forceinline__ void ud2() { emit8(0x0F); emit8(0x0B); }
    __device__ __forceinline__ bool pop_p32_dec(uint32_t) { return false; }
    __device__ __forceinline__ void p32_dec(uint8_t, uint8_t) {}
    __device__ __forceinline__ void ud2_p32(uint8_t r) { ud2(); emit8('P'); emit8('3'); emit8('2'); emit8(r); }
    __device__ __forceinline__ void p32_enc(uint8_t, uint8_t, uint8_t) {}
    __device__ __forceinline__ uint32_t p32_addr_kind(uint32_t) const { return 0u; }
    __device__ __forceinline__ void asm_barrier() {}
    __device__ __forceinline__ void inline_asm(uint32_t, uint32_t) {}
    __device__ __forceinline__ void clabel(uint32_t, uint32_t, uint32_t = 0) {}
    __device__ __forceinline__ void frame_kill(int32_t, uint8_t = 0, uint32_t = 0u) {}
    __device__ __forceinline__ void frame_volatile(int32_t, uint32_t) {}
    __device__ __forceinline__ void ret(bool = false) { emit8(0xC3); }
    __device__ __forceinline__ void leave() { emit8(0xC9); }
    __device__ __forceinline__ void push(uint8_t r) { if (r >= 8) emit8(0x41); emit8(0x50 + (r & 7)); }
    __device__ __forceinline__ void pop(uint8_t r)  { if (r >= 8) emit8(0x41); emit8(0x58 + (r & 7)); }

    // ---- Data movement ----
    __device__ __forceinline__ void mov_rr64(uint8_t dst, uint8_t src) {
        rex(true, src, 0, dst); emit8(0x89); modrm(3, src, dst);
    }
    __device__ __forceinline__ void mov_rr32(uint8_t dst, uint8_t src) {
        rex(false, src, 0, dst); emit8(0x89); modrm(3, src, dst);
    }
    __device__ __forceinline__ void mov_ri64(uint8_t dst, uint64_t imm) {
        if (imm == 0) {
            // xor r32, r32 (zero-extends to 64-bit!)
            rex(false, dst, 0, dst); emit8(0x31); modrm(3, dst, dst);
        } else if (imm <= 0x7FFFFFFFULL) {
            // mov r32, imm32 (zero-extends!)
            rex(false, 0, 0, dst); emit8(0xB8 + (dst & 7)); emit32((uint32_t)imm);
        } else if ((int64_t)imm >= -2147483648LL && (int64_t)imm <= 2147483647LL) {
            // mov r/m64, sign-ext imm32
            rex(true, 0, 0, dst); emit8(0xC7); modrm(3, 0, dst); emit32((uint32_t)(int32_t)imm);
        } else {
            rex(true, 0, 0, dst); emit8(0xB8 + (dst & 7)); emit64(imm);
        }
    }
    __device__ __forceinline__ void mov_ri32(uint8_t dst, uint32_t imm) {
        if (imm == 0) { rex(false, dst, 0, dst); emit8(0x31); modrm(3, dst, dst); }
        else { rex(false, 0, 0, dst); emit8(0xB8 + (dst & 7)); emit32(imm); }
    }

    // Loads from [base + disp]
    __device__ __forceinline__ void mov_rm64(uint8_t dst, uint8_t base, int32_t disp) {
        rex(true, dst, 0, base); emit8(0x8B); emit_mem_disp(dst, base, disp);
    }
    __device__ __forceinline__ void mov_rm32(uint8_t dst, uint8_t base, int32_t disp) {
        rex(false, dst, 0, base); emit8(0x8B); emit_mem_disp(dst, base, disp);
    }
    __device__ __forceinline__ void movsxd_rm(uint8_t dst, uint8_t base, int32_t disp) {
        rex(true, dst, 0, base); emit8(0x63); emit_mem_disp(dst, base, disp);
    }
    __device__ __forceinline__ void movsx_rm8(uint8_t dst, uint8_t base, int32_t disp) {
        rex(true, dst, 0, base); emit8(0x0F); emit8(0xBE); emit_mem_disp(dst, base, disp);
    }
    __device__ __forceinline__ void movzx_rm8(uint8_t dst, uint8_t base, int32_t disp) {
        rex(false, dst, 0, base); emit8(0x0F); emit8(0xB6); emit_mem_disp(dst, base, disp);
    }
    __device__ __forceinline__ void movsx_rm16(uint8_t dst, uint8_t base, int32_t disp) {
        rex(true, dst, 0, base); emit8(0x0F); emit8(0xBF); emit_mem_disp(dst, base, disp);
    }
    __device__ __forceinline__ void movzx_rm16(uint8_t dst, uint8_t base, int32_t disp) {
        rex(false, dst, 0, base); emit8(0x0F); emit8(0xB7); emit_mem_disp(dst, base, disp);
    }

    // Stores to [base + disp]
    __device__ __forceinline__ void mov_mr64(uint8_t base, int32_t disp, uint8_t src) {
        rex(true, src, 0, base); emit8(0x89); emit_mem_disp(src, base, disp);
    }
    __device__ __forceinline__ void mov_mr32(uint8_t base, int32_t disp, uint8_t src) {
        rex(false, src, 0, base); emit8(0x89); emit_mem_disp(src, base, disp);
    }
    __device__ __forceinline__ void mov_mr16(uint8_t base, int32_t disp, uint8_t src) {
        emit8(0x66); rex(false, src, 0, base); emit8(0x89); emit_mem_disp(src, base, disp);
    }
    __device__ __forceinline__ void mov_mr8(uint8_t base, int32_t disp, uint8_t src) {
        if (src >= 4 || base >= 8 || idx_reg != 0xFFu) rex_force(false, src, 0, base);
        emit8(0x88); emit_mem_disp(src, base, disp);
    }

    // Register sign/zero extensions
    __device__ __forceinline__ void movsx_rr8(uint8_t dst, uint8_t src) {
        rex(true, dst, 0, src); emit8(0x0F); emit8(0xBE); modrm(3, dst, src);
    }
    __device__ __forceinline__ void movzx_rr8(uint8_t dst, uint8_t src) {
        if (src >= 4 || dst >= 8) rex_force(false, dst, 0, src);
        emit8(0x0F); emit8(0xB6); modrm(3, dst, src);
    }
    __device__ __forceinline__ void movsx_rr16(uint8_t dst, uint8_t src) {
        rex(true, dst, 0, src); emit8(0x0F); emit8(0xBF); modrm(3, dst, src);
    }
    __device__ __forceinline__ void movzx_rr16(uint8_t dst, uint8_t src) {
        rex(false, dst, 0, src); emit8(0x0F); emit8(0xB7); modrm(3, dst, src);
    }
    __device__ __forceinline__ void movsxd_rr(uint8_t dst, uint8_t src) {
        rex(true, dst, 0, src); emit8(0x63); modrm(3, dst, src);
    }

    // LEA
    __device__ __forceinline__ void lea(uint8_t dst, uint8_t base, int32_t disp, uint32_t = 0) {
        rex(true, dst, 0, base); emit8(0x8D); emit_mem_disp(dst, base, disp);
    }
    // RIP-relative LEA (for local symbols / .rodata / .data / .bss)
    __device__ __forceinline__ void lea_rip_reloc(uint8_t dst, uint32_t target_id, int32_t addend, uint8_t tkind) {
        rex(true, dst, 0, 0); emit8(0x8D); modrm(0, dst, 5);
        add_reloc(pos, target_id, addend - 4, R_X86_64_PC32, tkind);
        emit32(0);
    }
    __device__ __forceinline__ void mark_align(uint32_t, uint8_t) {}   // only the IR recorder keeps alignment requests
    __device__ __forceinline__ void mark_biased(uint32_t) {}
    __device__ __forceinline__ void mark_odds(uint32_t, uint32_t) {}
    __device__ __forceinline__ void mark_weight(uint32_t, uint32_t) {}
    __device__ __forceinline__ void mark_cold(uint32_t) {}     // cgfix (IR recorder only)
    // -fprofile counter: `add qword [rip + .data + data_off], 1` (IR_PROF_INC)
    __device__ __forceinline__ void prof_inc(uint32_t data_off) {
        emit8(0x48); emit8(0x83); emit8(0x05);
        add_reloc(pos, data_off, -5, R_X86_64_PC32, REL_DATA);
        emit32(0); emit8(0x01);
    }
    __device__ __forceinline__ void mark_shared() {}       // (IR recorder only)
    // RIP-relative GOT load (PIE-safe address of external symbol!)
    __device__ __forceinline__ void mov_rip_got(uint8_t dst, uint32_t sym_id, uint8_t tls = 0u) {
        rex(true, dst, 0, 0); emit8(0x8B); modrm(0, dst, 5);
        add_reloc(pos, sym_id, -4, tls ? R_X86_64_GOTTPOFF : R_X86_64_GOTPCREL, REL_SYM);
        emit32(0);
    }
    // -mcmodel=kernel absolute sign-extended 32-bit symbol address: `movq $sym, %dst` (R_X86_64_32S)
    __device__ __forceinline__ void mov_sym_32s(uint8_t dst, uint32_t sym_id) {
        rex(true, 0, 0, dst); emit8(0xC7); modrm(3, 0, dst);
        add_reloc(pos, sym_id, 0, R_X86_64_32S, REL_SYM);
        emit32(0);
    }

    // ---- Integer ALU (64-bit & 32-bit) ----
    __device__ __forceinline__ void alu_rr64(uint8_t op, uint8_t dst, uint8_t src) {
        rex(true, src, 0, dst); emit8(op); modrm(3, src, dst);
    }
    __device__ __forceinline__ void alu_rr32(uint8_t op, uint8_t dst, uint8_t src) {
        rex(false, src, 0, dst); emit8(op); modrm(3, src, dst);
    }
    __device__ __forceinline__ void alu_ri64(uint8_t ext, uint8_t dst, int32_t imm) {
        rex(true, 0, 0, dst);
        if (imm >= -128 && imm <= 127) { emit8(0x83); modrm(3, ext, dst); emit8((uint8_t)(int8_t)imm); }
        else { emit8(0x81); modrm(3, ext, dst); emit32((uint32_t)imm); }
    }
    __device__ __forceinline__ void alu_ri32(uint8_t ext, uint8_t dst, int32_t imm) {
        rex(false, 0, 0, dst);
        if (imm >= -128 && imm <= 127) { emit8(0x83); modrm(3, ext, dst); emit8((uint8_t)(int8_t)imm); }
        else { emit8(0x81); modrm(3, ext, dst); emit32((uint32_t)imm); }
    }

    __device__ __forceinline__ void add_rr64(uint8_t d, uint8_t s) { alu_rr64(0x01, d, s); }
    __device__ __forceinline__ void sub_rr64(uint8_t d, uint8_t s) { alu_rr64(0x29, d, s); }
    __device__ __forceinline__ void and_rr64(uint8_t d, uint8_t s) { alu_rr64(0x21, d, s); }
    __device__ __forceinline__ void or_rr64(uint8_t d, uint8_t s)  { alu_rr64(0x09, d, s); }
    __device__ __forceinline__ void xor_rr64(uint8_t d, uint8_t s) { alu_rr64(0x31, d, s); }
    __device__ __forceinline__ void cmp_rr64(uint8_t d, uint8_t s) { alu_rr64(0x39, d, s); }
    __device__ __forceinline__ void test_rr64(uint8_t d, uint8_t s){ alu_rr64(0x85, d, s); }

    __device__ __forceinline__ void add_rr32(uint8_t d, uint8_t s) { alu_rr32(0x01, d, s); }
    __device__ __forceinline__ void sub_rr32(uint8_t d, uint8_t s) { alu_rr32(0x29, d, s); }
    __device__ __forceinline__ void and_rr32(uint8_t d, uint8_t s) { alu_rr32(0x21, d, s); }
    __device__ __forceinline__ void or_rr32(uint8_t d, uint8_t s)  { alu_rr32(0x09, d, s); }
    __device__ __forceinline__ void xor_rr32(uint8_t d, uint8_t s) { alu_rr32(0x31, d, s); }
    __device__ __forceinline__ void cmp_rr32(uint8_t d, uint8_t s) { alu_rr32(0x39, d, s); }
    __device__ __forceinline__ void test_rr32(uint8_t d, uint8_t s){ alu_rr32(0x85, d, s); }

    __device__ __forceinline__ void add_ri64(uint8_t d, int32_t imm) { alu_ri64(0, d, imm); }
    __device__ __forceinline__ void or_ri64(uint8_t d, int32_t imm)  { alu_ri64(1, d, imm); }
    __device__ __forceinline__ void and_ri64(uint8_t d, int32_t imm) { alu_ri64(4, d, imm); }
    __device__ __forceinline__ void sub_ri64(uint8_t d, int32_t imm) { alu_ri64(5, d, imm); }
    __device__ __forceinline__ void xor_ri64(uint8_t d, int32_t imm) { alu_ri64(6, d, imm); }
    __device__ __forceinline__ void cmp_ri64(uint8_t d, int32_t imm) { alu_ri64(7, d, imm); }
    __device__ __forceinline__ void add_ri32(uint8_t d, int32_t imm) { alu_ri32(0, d, imm); }
    __device__ __forceinline__ void or_ri32(uint8_t d, int32_t imm)  { alu_ri32(1, d, imm); }
    __device__ __forceinline__ void and_ri32(uint8_t d, int32_t imm) { alu_ri32(4, d, imm); }
    __device__ __forceinline__ void sub_ri32(uint8_t d, int32_t imm) { alu_ri32(5, d, imm); }
    __device__ __forceinline__ void xor_ri32(uint8_t d, int32_t imm) { alu_ri32(6, d, imm); }
    __device__ __forceinline__ void cmp_ri32(uint8_t d, int32_t imm) { alu_ri32(7, d, imm); }

    __device__ __forceinline__ void imul_rr64(uint8_t dst, uint8_t src) {
        rex(true, dst, 0, src); emit8(0x0F); emit8(0xAF); modrm(3, dst, src);
    }
    __device__ __forceinline__ void imul_rr32(uint8_t dst, uint8_t src) {
        rex(false, dst, 0, src); emit8(0x0F); emit8(0xAF); modrm(3, dst, src);
    }
    __device__ __forceinline__ void imul_rri64(uint8_t dst, uint8_t src, int32_t imm) {
        rex(true, dst, 0, src);
        if (imm >= -128 && imm <= 127) { emit8(0x6B); modrm(3, dst, src); emit8((uint8_t)(int8_t)imm); }
        else { emit8(0x69); modrm(3, dst, src); emit32((uint32_t)imm); }
    }

    __device__ __forceinline__ void cqo() { emit8(0x48); emit8(0x99); }
    __device__ __forceinline__ void cdq() { emit8(0x99); }
    __device__ __forceinline__ void idiv64(uint8_t r) { rex(true, 0, 0, r); emit8(0xF7); modrm(3, 7, r); }
    __device__ __forceinline__ void div64(uint8_t r)  { rex(true, 0, 0, r); emit8(0xF7); modrm(3, 6, r); }
    __device__ __forceinline__ void mul64(uint8_t r)  { rex(true, 0, 0, r); emit8(0xF7); modrm(3, 4, r); }
    __device__ __forceinline__ void idiv32(uint8_t r) { rex(false, 0, 0, r); emit8(0xF7); modrm(3, 7, r); }
    __device__ __forceinline__ void div32(uint8_t r)  { rex(false, 0, 0, r); emit8(0xF7); modrm(3, 6, r); }
    __device__ __forceinline__ void neg64(uint8_t r)  { rex(true, 0, 0, r); emit8(0xF7); modrm(3, 3, r); }
    __device__ __forceinline__ void not64(uint8_t r)  { rex(true, 0, 0, r); emit8(0xF7); modrm(3, 2, r); }
    __device__ __forceinline__ void neg32(uint8_t r)  { rex(false, 0, 0, r); emit8(0xF7); modrm(3, 3, r); }
    __device__ __forceinline__ void not32(uint8_t r)  { rex(false, 0, 0, r); emit8(0xF7); modrm(3, 2, r); }

    // Shifts by CL or imm8
    __device__ __forceinline__ void shift_cl64(uint8_t ext, uint8_t d) { rex(true, 0, 0, d); emit8(0xD3); modrm(3, ext, d); }
    __device__ __forceinline__ void shift_cl32(uint8_t ext, uint8_t d) { rex(false, 0, 0, d); emit8(0xD3); modrm(3, ext, d); }
    __device__ __forceinline__ void shift_i64(uint8_t ext, uint8_t d, uint8_t imm) { rex(true, 0, 0, d); emit8(0xC1); modrm(3, ext, d); emit8(imm); }
    __device__ __forceinline__ void shift_i32(uint8_t ext, uint8_t d, uint8_t imm) { rex(false, 0, 0, d); emit8(0xC1); modrm(3, ext, d); emit8(imm); }
    __device__ __forceinline__ void shl_cl64(uint8_t d) { shift_cl64(4, d); }
    __device__ __forceinline__ void shr_cl64(uint8_t d) { shift_cl64(5, d); }
    __device__ __forceinline__ void sar_cl64(uint8_t d) { shift_cl64(7, d); }
    __device__ __forceinline__ void shl_cl32(uint8_t d) { shift_cl32(4, d); }
    __device__ __forceinline__ void shr_cl32(uint8_t d) { shift_cl32(5, d); }
    __device__ __forceinline__ void sar_cl32(uint8_t d) { shift_cl32(7, d); }
    __device__ __forceinline__ void shl_i64(uint8_t d, uint8_t i) { shift_i64(4, d, i); }
    __device__ __forceinline__ void shr_i64(uint8_t d, uint8_t i) { shift_i64(5, d, i); }
    __device__ __forceinline__ void sar_i64(uint8_t d, uint8_t i) { shift_i64(7, d, i); }

    // SetCC + zero extend to RAX/dst
    __device__ __forceinline__ void setcc(uint8_t cc, uint8_t dst) {
        if (dst >= 4) rex_force(false, 0, 0, dst);
        emit8(0x0F); emit8(0x90 + cc); modrm(3, 0, dst);
        movzx_rr8(dst, dst);
    }

    // ---- Branches & Calls ----
    // Returns patch offset of the 32-bit displacement
    __device__ __forceinline__ uint32_t jmp_rel32(int32_t disp = 0) {
        emit8(0xE9); uint32_t at = pos; emit32((uint32_t)disp); return at;
    }
    __device__ __forceinline__ uint32_t jcc_rel32(uint8_t cc, int32_t disp = 0) {
        emit8(0x0F); emit8(0x80 + cc); uint32_t at = pos; emit32((uint32_t)disp); return at;
    }
    __device__ __forceinline__ void patch_branch(uint32_t disp_at, uint32_t target_pos) {
        int32_t rel = (int32_t)target_pos - (int32_t)(disp_at + 4);
        patch32(disp_at, (uint32_t)rel);
    }
    __device__ __forceinline__ void call_sym(uint32_t sym_id, bool = false) {
        emit8(0xE8);
        add_reloc(pos, sym_id, -4, R_X86_64_PLT32, REL_SYM);
        emit32(0);
    }
    __device__ __forceinline__ void call_r64(uint8_t r) {
        rex(false, 0, 0, r); emit8(0xFF); modrm(3, 2, r);
    }

    // Block memory copy / fill (uses RDI, RSI, RCX)
    __device__ __forceinline__ void rep_movsb() { emit8(0xF3); emit8(0xA4); }
    __device__ __forceinline__ void rep_stosb() { emit8(0xF3); emit8(0xAA); }
    __device__ void x87(uint8_t k) { ir_emit_x87(*this, k); }

    // Bit builtins
    __device__ __forceinline__ void bswap32(uint8_t r) { rex(false, 0, 0, r); emit8(0x0F); emit8(0xC8 + (r & 7)); }
    __device__ __forceinline__ void bswap64(uint8_t r) { rex(true,  0, 0, r); emit8(0x0F); emit8(0xC8 + (r & 7)); }
    __device__ __forceinline__ void bsr32(uint8_t d, uint8_t s) { rex(false, d, 0, s); emit8(0x0F); emit8(0xBD); modrm(3, d, s); }
    __device__ __forceinline__ void bsr64(uint8_t d, uint8_t s) { rex(true,  d, 0, s); emit8(0x0F); emit8(0xBD); modrm(3, d, s); }
    __device__ __forceinline__ void bsf32(uint8_t d, uint8_t s) { rex(false, d, 0, s); emit8(0x0F); emit8(0xBC); modrm(3, d, s); }
    __device__ __forceinline__ void bsf64(uint8_t d, uint8_t s) { rex(true,  d, 0, s); emit8(0x0F); emit8(0xBC); modrm(3, d, s); }
    __device__ __forceinline__ void bsr32_nz(uint8_t d, uint8_t s) { bsr32(d, s); }   // (see X64IrRec)
    __device__ __forceinline__ void bsr64_nz(uint8_t d, uint8_t s) { bsr64(d, s); }
    __device__ __forceinline__ void bsf32_nz(uint8_t d, uint8_t s) { bsf32(d, s); }
    __device__ __forceinline__ void bsf64_nz(uint8_t d, uint8_t s) { bsf64(d, s); }
    __device__ __forceinline__ void popcnt32(uint8_t d, uint8_t s) { emit8(0xF3); rex(false, d, 0, s); emit8(0x0F); emit8(0xB8); modrm(3, d, s); }
    __device__ __forceinline__ void popcnt64(uint8_t d, uint8_t s) { emit8(0xF3); rex(true,  d, 0, s); emit8(0x0F); emit8(0xB8); modrm(3, d, s); }

    // ---- SSE2 Scalar Floating Point (float = 0xF3, double = 0xF2) ----
    __device__ __forceinline__ void sse_rr(uint8_t pfx, uint8_t op, uint8_t dst, uint8_t src) {
        if (pfx) emit8(pfx);
        rex(false, dst, 0, src); emit8(0x0F); emit8(op); modrm(3, dst, src);
    }
    __device__ __forceinline__ void movsd_rr(uint8_t d, uint8_t s) { sse_rr(0xF2, 0x10, d, s); }
    __device__ __forceinline__ void movss_rr(uint8_t d, uint8_t s) { sse_rr(0xF3, 0x10, d, s); }
    __device__ __forceinline__ void movsd_xm(uint8_t d, uint8_t base, int32_t disp) {
        emit8(0xF2); rex(false, d, 0, base); emit8(0x0F); emit8(0x10); emit_mem_disp(d, base, disp);
    }
    __device__ __forceinline__ void movsd_mx(uint8_t base, int32_t disp, uint8_t s) {
        emit8(0xF2); rex(false, s, 0, base); emit8(0x0F); emit8(0x11); emit_mem_disp(s, base, disp);
    }
    __device__ __forceinline__ void movss_xm(uint8_t d, uint8_t base, int32_t disp) {
        emit8(0xF3); rex(false, d, 0, base); emit8(0x0F); emit8(0x10); emit_mem_disp(d, base, disp);
    }
    __device__ __forceinline__ void movss_mx(uint8_t base, int32_t disp, uint8_t s) {
        emit8(0xF3); rex(false, s, 0, base); emit8(0x0F); emit8(0x11); emit_mem_disp(s, base, disp);
    }
    __device__ __forceinline__ void movq_xr(uint8_t xd, uint8_t rs) {
        emit8(0x66); rex(true, xd, 0, rs); emit8(0x0F); emit8(0x6E); modrm(3, xd, rs);
    }
    __device__ __forceinline__ void movq_rx(uint8_t rd, uint8_t xs) {
        emit8(0x66); rex(true, xs, 0, rd); emit8(0x0F); emit8(0x7E); modrm(3, xs, rd);
    }
    __device__ __forceinline__ void movd_xr(uint8_t xd, uint8_t rs) {
        emit8(0x66); rex(false, xd, 0, rs); emit8(0x0F); emit8(0x6E); modrm(3, xd, rs);
    }
    __device__ __forceinline__ void movd_rx(uint8_t rd, uint8_t xs) {
        emit8(0x66); rex(false, xs, 0, rd); emit8(0x0F); emit8(0x7E); modrm(3, xs, rd);
    }
    __device__ __forceinline__ void addsd(uint8_t d, uint8_t s) { sse_rr(0xF2, 0x58, d, s); }
    __device__ __forceinline__ void subsd(uint8_t d, uint8_t s) { sse_rr(0xF2, 0x5C, d, s); }
    __device__ __forceinline__ void mulsd(uint8_t d, uint8_t s) { sse_rr(0xF2, 0x59, d, s); }
    __device__ __forceinline__ void divsd(uint8_t d, uint8_t s) { sse_rr(0xF2, 0x5E, d, s); }
    __device__ __forceinline__ void addss(uint8_t d, uint8_t s) { sse_rr(0xF3, 0x58, d, s); }
    __device__ __forceinline__ void subss(uint8_t d, uint8_t s) { sse_rr(0xF3, 0x5C, d, s); }
    __device__ __forceinline__ void mulss(uint8_t d, uint8_t s) { sse_rr(0xF3, 0x59, d, s); }
    __device__ __forceinline__ void divss(uint8_t d, uint8_t s) { sse_rr(0xF3, 0x5E, d, s); }
    __device__ __forceinline__ void sqrtsd(uint8_t d, uint8_t s) { sse_rr(0xF2, 0x51, d, s); }
    __device__ __forceinline__ void minmax(bool sd, bool mx, uint8_t d, uint8_t s) { sse_rr(sd ? 0xF2 : 0xF3, mx ? 0x5F : 0x5D, d, s); }
    __device__ __forceinline__ void sqrtss(uint8_t d, uint8_t s) { sse_rr(0xF3, 0x51, d, s); }
    __device__ __forceinline__ void ucomisd(uint8_t d, uint8_t s) { sse_rr(0x66, 0x2E, d, s); }
    __device__ __forceinline__ void ucomiss(uint8_t d, uint8_t s) { sse_rr(0x00, 0x2E, d, s); }
    __device__ __forceinline__ void pxor_xx(uint8_t d, uint8_t s) { sse_rr(0x66, 0xEF, d, s); }
    __device__ __forceinline__ void cvtss2sd(uint8_t d, uint8_t s) { sse_rr(0xF3, 0x5A, d, s); }
    __device__ __forceinline__ void cvtsd2ss(uint8_t d, uint8_t s) { sse_rr(0xF2, 0x5A, d, s); }
    __device__ __forceinline__ void cvtsi2sd64(uint8_t xd, uint8_t rs) {
        emit8(0xF2); rex(true, xd, 0, rs); emit8(0x0F); emit8(0x2A); modrm(3, xd, rs);
    }
    __device__ __forceinline__ void cvtsi2ss64(uint8_t xd, uint8_t rs) {
        emit8(0xF3); rex(true, xd, 0, rs); emit8(0x0F); emit8(0x2A); modrm(3, xd, rs);
    }
    __device__ __forceinline__ void cvttsd2si64(uint8_t rd, uint8_t xs) {
        emit8(0xF2); rex(true, rd, 0, xs); emit8(0x0F); emit8(0x2C); modrm(3, rd, xs);
    }
    __device__ __forceinline__ void cvttss2si64(uint8_t rd, uint8_t xs) {
        emit8(0xF3); rex(true, rd, 0, xs); emit8(0x0F); emit8(0x2C); modrm(3, rd, xs);
    }
    __device__ __forceinline__ void raw_bytes(const uint8_t* b, uint8_t n) {
        for (uint8_t i = 0; i < n; i++) emit8(b[i]);
    }
    // ---- loop vectoriser: one VEX-encoded instruction (operands as in src/gpu_vec_ops.hpp) ----
    __device__ __forceinline__ void vec_insn(uint32_t insn, uint32_t l, uint8_t d, uint8_t s1, uint8_t s2, uint8_t imm8,
                                             bool mem, uint8_t base, int32_t disp) {
        vec_encode(*this, d, base, disp, vec_mk_aux(insn, l, s1, s2, imm8, mem));
    }
};
