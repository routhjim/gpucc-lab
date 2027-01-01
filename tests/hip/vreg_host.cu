// The whole-function register assignment (src/gpu_ir_vreg.cuh) on the host: one thread instead of 32 lanes.
//   vreg_host <dump directory> [mode] [-v] [function file part]
// The directory holds the dumps of GPUCC_DUMP_DIR with GPUCC_DUMP_STAGES=4head,4vreg and GPUCC_VREGS: the stage runs on every function of 4head
// and must produce what the GPU produced (4vreg), op by op: every decision is independent of the lanes. Without a 4vreg
// dump it only prints what the assignment did. Exit status 1 on a difference or a failed check.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <dirent.h>
#define GPUCC_PARTS 0x0010u   // (GPUCC_PART_CG: the IR without the kernels)
#include "../../src/gpu_ir.cuh"
#include "../../src/gpu_ir_opt2.cuh"
#include "../../src/gpu_ir_vreg.cuh"
static uint32_t vr_budget(uint32_t n) { return 4096u + (n > 4096u ? 56u : 24u) * n; }
template <class T> static std::vector<T> rd(const std::string& p) {
    std::vector<T> v; FILE* f = fopen(p.c_str(), "rb"); if (!f) return v;
    fseek(f, 0, SEEK_END); v.resize((size_t)ftell(f) / sizeof(T)); rewind(f);
    if (fread(v.data(), sizeof(T), v.size(), f) != v.size()) v.clear();
    fclose(f); return v;
}
int main(int argc, char** argv) {
    if (argc < 2) return 2;
    const std::string d = argv[1]; uint32_t mode = 0u; bool verb = false; std::string only;
    for (int i = 2; i < argc; i++) { if (!strcmp(argv[i], "-v")) verb = true; else if (argv[i][0] >= '0' && argv[i][0] <= '9') mode = (uint32_t)strtoul(argv[i], nullptr, 0); else only = argv[i]; }
    const auto meta = rd<IrFuncMeta>(d + "/be_4head_meta.bin"); const auto meta2 = rd<IrFuncMeta>(d + "/be_4vreg_meta.bin");
    std::vector<std::string> fs;
    DIR* D = opendir(d.c_str()); while (dirent* e = readdir(D)) { std::string s = e->d_name; if (s.find("be_4head_f") == 0 && s.find("_ir.bin") != std::string::npos && s.find(only) != std::string::npos) fs.push_back(s); }
    std::sort(fs.begin(), fs.end());
    uint64_t cnt[VR_NREASON] = {}, ops_by[VR_NREASON] = {}, mem0[2] = {}, mem1[2] = {}, mv0[2] = {}, mv1[2] = {}; int diffs = 0, maxw = 0;
    for (auto& f : fs) {
        const uint32_t j = (uint32_t)atoi(f.c_str() + 10);
        auto ops = rd<IrOp>(d + "/" + f); std::string g = f; g.replace(g.size() - 6, 6, "fx.bin"); auto F = rd<uint32_t>(d + "/" + g);
        IrFuncMeta fm = meta[j];
        if (fm.vr != 1u) continue;
        const uint32_t n = (uint32_t)ops.size(), cap = vr_budget(n);
        std::vector<uint32_t> L(n + 1, 0xA5A5A5A5u), A(cap + 8u, 0xA5A5A5A5u);
        uint32_t* a = (uint32_t*)(((uintptr_t)A.data() + 15) & ~(uintptr_t)15);
        uint32_t m = n; VrHostSync sy;
        auto before = ops; 
        const uint32_t r = vr_run(sy, 0u, ops.data(), n, F.empty() ? nullptr : F.data(), L.data(), a, cap, &fm, mode, m);
        cnt[r]++; ops_by[r] += n;
        if (r == VR_CHECK || r == VR_WALK) { printf("%s: outcome %u\n", f.c_str(), r); diffs++; }
        auto tally = [&](const std::vector<IrOp>& o, uint64_t* mem, uint64_t* mv) {
            for (auto& x : o) { bool st; if (vr_acc(x.op, st) && (st ? x.r1 : x.r2) == RBP) { mem[0]++; }
                if (x.op == IR_MOV_RR64 || x.op == IR_MOV_RR32 || x.op == IR_MOVSXD_RR) mv[0]++; } };
        tally(before, mem0, mv0); tally(ops, mem1, mv1);
        if (verb) printf("%s outcome %u n %u m %u\n", f.c_str(), r, n, m);
        std::string h = f; h.replace(0, 9, "be_4vreg_"); auto G = rd<IrOp>(d + "/" + h);
        if (!G.empty()) {
            uint32_t bad = (meta2[j].ir_len != m || meta2[j].used_callee_mask != fm.used_callee_mask || meta2[j].callee_save_base != fm.callee_save_base) ? 1u : 0u, at = 0u;
            for (uint32_t i = 0; i < m && i < G.size(); i++) if (memcmp(&G[i], &ops[i], 16)) { if (!bad) at = i; bad |= 2u; }
            if (bad) { printf("%s: differs from the GPU (%u) at op %u, m %u / %u\n", f.c_str(), bad, at, m, meta2[j].ir_len); diffs++; }
        }
    }
    printf("outcomes:"); for (int r = 0; r < VR_NREASON; r++) if (cnt[r]) printf(" %d: %llu (%llu ops)", r, (unsigned long long)cnt[r], (unsigned long long)ops_by[r]);
    printf("\nstatic frame accesses %llu -> %llu, register moves %llu -> %llu, differences %d\n", (unsigned long long)mem0[0], (unsigned long long)mem1[0], (unsigned long long)mv0[0], (unsigned long long)mv1[0], diffs);
    return diffs != 0;
}
