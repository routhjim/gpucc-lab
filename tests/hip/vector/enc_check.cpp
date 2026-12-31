// Encoder check for the vector instruction table (src/gpu_vec_ops.hpp), host only.
//   enc_check defs            prints "#define VI_<NAME> <n>" for every instruction (and the pseudo ones)
//   enc_check bin <file>      writes every instruction in several operand combinations, each padded
//                             with NOPs to 16 bytes, and prints one line per slot: "<name> <length>"
// enc_check.py disassembles the file with objdump and compares mnemonic and length.
#include "../../../src/gpu_vec_ops.hpp"
#include <cstdio>
#include <cstring>
#include <vector>
struct Buf { std::vector<uint8_t> b; void emit8(uint8_t x) { b.push_back(x); } };
int main(int argc, char** argv) {
    if (argc >= 2 && !strcmp(argv[1], "defs")) {
        for (uint32_t k = 0; k < VI_COUNT; k++) printf("#define VI_%s %u\n", vec_insn_name(k), k);
        printf("#define VI_BCAST %u\n#define VI_OUT %u\n", (unsigned)VI_BCAST, (unsigned)VI_OUT);
        printf("#define VK_F32 %u\n#define VK_F64 %u\n#define VK_I8 %u\n#define VK_U8 %u\n#define VK_I16 %u\n#define VK_U16 %u\n"
               "#define VK_I32 %u\n#define VK_U32 %u\n#define VK_I64 %u\n#define VK_U64 %u\n",
               VK_F32, VK_F64, VK_I8, VK_U8, VK_I16, VK_U16, VK_I32, VK_U32, VK_I64, VK_U64);
        return 0;
    }
    if (argc < 3) return 2;
    FILE* f = fopen(argv[2], "wb");
    if (!f) return 1;
    static const uint8_t regs[][3] = {{0, 1, 2}, {9, 3, 4}, {5, 10, 6}, {7, 1, 11}, {15, 14, 13}, {8, 8, 8}};
    static const uint8_t bases[] = {0, 3, 4, 5, 12, 13, 9};
    static const int32_t disps[] = {0, 8, -128, 127, 128, -4096};
    unsigned slot = 0;
    for (uint32_t k = 0; k < VI_COUNT; k++) {
        const uint32_t in = vec_insn_info(k), form = VX_FORM(in);
        const char* nm = vec_insn_name(k);
        // widths and operand kinds that exist: scalar moves are 128-bit only, the 128-bit-lane
        // instructions 256-bit only; an immediate shift or vmovhlps has no memory form
        const bool only0 = !strncmp(nm, "VMOVD_", 6) || !strncmp(nm, "VMOVQ_", 6) || !strcmp(nm, "VMOVHLPS") || !strcmp(nm, "VMOVHPD_LD") || !strcmp(nm, "VINSERTPS") || !strcmp(nm, "VZEROUPPER");
        const bool only1 = !strcmp(nm, "VBROADCASTSD") || !strncmp(nm, "VEXTRACT", 8) || !strcmp(nm, "VINSERTF128") || !strncmp(nm, "VPERM", 5);
        const bool nomem = form == VF_VMI || !strcmp(nm, "VMOVHLPS");
        for (uint32_t l = 0; l < 2; l++) {
            if ((only0 && l == 1) || (only1 && l == 0)) continue;
            for (auto& r : regs) {
                for (int mem = 0; mem < 2; mem++) {
                    if (!mem && !strcmp(nm, "VMOVHPD_LD")) continue;   // (its register form is another instruction)
                    if (mem && (form == VF_GX || form == VF_XG || form == VF_NONE || nomem)) continue;
                    for (uint8_t base : bases) for (int32_t disp : disps) {
                        Buf b;
                        const uint32_t imm = (VX_FLAGS(in) & VXF_IS4) ? 0x30u : 1u;
                        uint32_t aux = vec_mk_aux(k, l, r[1], r[2], imm, mem != 0);
                        // every third memory operand also gets an index register (never RSP) and a scale
                        static const uint8_t idxs[] = {1, 9, 5, 13, 0, 15};
                        if (mem && (slot % 3) == 1) aux = (aux & ~(15u << 24)) | VX_IDX | ((uint32_t)idxs[(slot / 3) % 6] << 24) | ((uint32_t)(slot % 4) << 29);
                        slot++;
                        vec_encode(b, r[0], base, disp, aux);
                        const size_t n = b.b.size();
                        if (n > 15) { fprintf(stderr, "too long: %s\n", vec_insn_name(k)); return 1; }
                        while (b.b.size() < 16) b.b.push_back(0x90);
                        fwrite(b.b.data(), 1, 16, f);
                        printf("%s %zu %u\n", vec_insn_name(k), n, l);
                        if (!mem) goto next_reg;
                    }
                    next_reg:;
                }
                if (form == VF_NONE) break;
            }
            if (form == VF_NONE) break;
        }
    }
    fclose(f);
    return 0;
}
