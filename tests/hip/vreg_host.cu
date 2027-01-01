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
static uint32_t vr_lazy_n[2];
#ifdef VR_WHY
static uint32_t vr_reason[1 << 20]; static double vr_rw[8]; static uint32_t vr_peak; static double *vr_tot, *vr_tt; struct VrS; static void vr_why_note(const VrS& s); static void vr_dump(const VrS& s); static void vr_stuck(const VrS& s, uint32_t w);
#endif
#include "../../src/gpu_ir_vreg.cuh"
#ifdef VR_WHY   // what is still in the frame, and why (weights: 4^frequency; the last column over all ops)
static const char* const vr_why_nm[8] = {"in a register now", "address taken / odd access", "unknown address", "crosses a call", "no register free", "above rbp", "floating point", "odd offset"};
static uint64_t vr_why[8]; static double vr_whyw[8], vr_whyt;
static void vr_stuck(const VrS& s, uint32_t w) {
    printf("stuck: web %u var %u nodes %u weight %u\n", w, s.WF[w] >> 16, s.LSB[w + 1u] - s.LSB[w], s.WT[w]);
    for (uint32_t r = 0; r < 16u; r++) { uint32_t pin = 0, loc = 0, reg = 0, slot = 0, hard = 0, last = 0;
        for (uint32_t x = s.LSB[w]; x < s.LSB[w + 1u]; x++) { const uint32_t p = s.NP[s.LST[x]]; for (uint32_t g = p & 0xFFFFu; g <= (p >> 16); g++) { if (s.BZ[g] >> 16 >> r & 1u) hard++; const uint32_t o = vr_own(s, r, g); if (o && o != last) { last = o; const uint32_t f = s.WF[o - 1u]; if (f & VR_PIN) pin++; else if ((f >> 16) >= 16u) slot++; else if (vr_is_local(s, o - 1u)) loc++; else reg++; } } }
        printf("  r%u clobbered %u pinned %u local %u reg %u slot %u\n", r, hard, pin, loc, reg, slot); }
}
static void vr_dump(const VrS& s) {
    for (uint32_t i = 0; i < s.m; i++) { const IrOp o = s.Q[i]; if (!i || s.BI[i] != s.BI[i - 1]) printf("B%u: -> %u %u\n", s.BI[i], s.S1[s.BI[i]], s.S2[s.BI[i]]);
        printf("  %3u op %3u r1 %2u r2 %2u aux %08x imm %lld  |", i, o.op, o.r1, o.r2, o.aux, (long long)o.imm); for (int h = 0; h < 4; h++) { const uint32_t q = s.REC[4u * i + h]; if (q) printf(" %d:w%u=%u%s", h, q - 1u, s.WF[q - 1u] & 0xFFu, (s.WF[q - 1u] & VR_PIN) ? "!" : ""); } printf("\n"); }
    for (uint32_t k = 0; k < s.NN; k++) printf("node %u var %u web %u gaps %u..%u\n", k, s.NV[k] & 0xFFFFu, s.WEB[k], s.NP[k] & 0xFFFFu, s.NP[k] >> 16);
}
static void vr_why_note(const VrS& s) {
    std::vector<uint32_t> rs(s.nweb, 0u); for (uint32_t k = 0; k < s.NN; k++) { rs[s.WEB[k]] |= vr_reason[k]; vr_reason[k] = 0u; }
    static const char* const rn[6] = {"?", "escaped", "overlap", "odd access", "read through pointer", "written through pointer"};
    double tot = 0, pw[6] = {}; for (uint32_t i = 0; i < s.m; i++) { const double w = VR_W(s.FQ[i]); tot += w; const uint32_t q = s.REC[4u * i + 3u]; if (q) for (int b = 0; b < 6; b++) if (rs[q - 1u] >> b & 1u) pw[b] += w; }
    { static double T[16]; static double tt; std::vector<uint32_t> none; for (uint32_t i = 0; i < s.m; i++) { const double w = VR_W(s.FQ[i]); tt += w; const uint32_t q = s.REC[4u * i + 3u]; if (q && (s.WF[q - 1u] & VR_PIN)) { const uint32_t r = rs[q - 1u]; T[r == 2u ? 0 : r == 4u ? 1 : r == 8u ? 2 : (r & 2u) ? 3 : 4] += w; } }
      vr_tot = T; vr_tt = &tt; }
    if (getenv("VR_PINS")) { double x = 0; for (int b = 0; b < 6; b++) x += pw[b]; if (x > 0.03 * tot && s.m > 300u) { printf("pins m %u:", s.m); for (int b = 0; b < 6; b++) if (pw[b] > 0) printf(" %s %.1f%%", rn[b], 100 * pw[b] / tot); printf("\n"); } }
    vr_peak = s.top; if (getenv("VR_SIZES")) { uint32_t loc = 0, glo = 0, glos = 0, gaps = 0, lg = 0; for (uint32_t w = 0; w < s.nweb; w++) { if (s.WF[w] & VR_PIN) continue;
            uint32_t g = 0; for (uint32_t x = s.LSB[w]; x < s.LSB[w + 1u]; x++) { const uint32_t p = s.NP[s.LST[x]]; g += (p >> 16) - (p & 0xFFFFu) + 1u; }
            if (s.LSB[w + 1u] - s.LSB[w] == 1u) { loc++; lg += g; } else { glo++; gaps += g; if ((s.WF[w] >> 16) >= 16u) glos++; } }
        printf("webs %u local %u (gaps %u) global %u slots %u (gaps %u) ", s.nweb, loc, lg, glo, glos, gaps); }
    if (getenv("VR_SIZES")) { printf("assign %u evict %u (must %u) displace %u coalesce %u mode %x ", vr_steps[0], vr_steps[1], vr_steps[2], vr_steps[3], vr_steps[4], s.mode); memset(vr_steps, 0, sizeof vr_steps); }
    if (getenv("VR_SIZES")) printf("m %u B %u NS %u NN %u adj %u\n", s.m, s.B, s.NS, s.NN, s.nadj);
    for (uint32_t i = 0; i < s.m; i++) {
        const IrOp o = s.Q[i]; const double w = (double)VR_W(s.FQ[i]); vr_whyt += w;
        bool st; const uint32_t a = vr_acc(o.op, st); int k = -1;
        const int32_t d = (int32_t)(int64_t)o.imm;
        if (a && (st ? o.r1 : o.r2) == RBP && !ir_has_idx(o)) {
            const uint32_t q = s.REC[4u * i + 3u];
            if (d >= 0) k = 5;
            else if (q) {
                const uint32_t web = q - 1u;
                if ((s.WF[web] & 0xFFu) < 16u) k = 0; else if (s.WF[web] & VR_PIN) k = 1;
                else { uint32_t t = 0u; for (uint32_t x = s.LSB[web]; x < s.LSB[web + 1u]; x++) { const uint32_t p = s.NP[s.LST[x]]; for (uint32_t g = p & 0xFFFFu; g <= (p >> 16); g++) t |= s.BZ[g] >> 16; }
                       k = ((t & 0xFFC) == 0xFC4 || (t & O2_G(R8))) ? 3 : 4; }
            } else { const uint32_t c = (uint32_t)(-(d & ~3) - 4) >> 2; k = s.ncell == 0u ? 2 : 7; }
        } else if ((o.op == IR_MOVSD_XM || o.op == IR_MOVSS_XM) && o.r2 == RBP) k = 6;
        else if ((o.op == IR_MOVSD_MX || o.op == IR_MOVSS_MX) && o.r1 == RBP) k = 6;
        if (k >= 0) { vr_why[k]++; vr_whyw[k] += w; }
    }
}
#endif
static uint32_t vr_budget(uint32_t n) { if (getenv("VR_BIG")) return 40000000u; return 5120u + (n >= 2048u ? 64u : 26u) * n; }

template <class T> static std::vector<T> rd(const std::string& p) {
    std::vector<T> v; FILE* f = fopen(p.c_str(), "rb"); if (!f) return v;
    fseek(f, 0, SEEK_END); v.resize((size_t)ftell(f) / sizeof(T)); rewind(f);
    if (fread(v.data(), sizeof(T), v.size(), f) != v.size()) v.clear();
    fclose(f); return v;
}
// The caller's values of the callee-saved registers the prologue does not save: on every way through the new code, a register is written only after it was
// stored, and holds the caller's value again at every return. Returns the op where that is broken, or -1.
static int saves_ok(const std::vector<IrOp>& q, uint32_t m, uint32_t mask) {
    static const uint8_t CSR[5] = {RBX, R12, R13, R14, R15};
    uint32_t cs = 0u; for (int r = 0; r < 5; r++) if (!((mask >> r) & 1u)) cs |= 1u << CSR[r];
    std::vector<uint32_t> in(m + 1, ~0u); std::vector<uint32_t> todo{0u}; std::vector<int64_t> home(16, 0); in[0] = 0u;       // in: registers that are the function's own here
    for (auto& o : q) if (o.op == IR_RESTORE64) home[o.r1] = (int64_t)o.imm;
    while (!todo.empty()) {
        const uint32_t i = todo.back(); todo.pop_back(); uint32_t own = in[i]; const IrOp& o = q[i]; const O2Du d = o2_du(o);
        if (o.op == IR_RET) { if (own & cs) return (int)i; continue; }
        if (o.op == IR_RESTORE64) { if (!(own >> o.r1 & 1u)) return (int)i; own &= ~(1u << o.r1); }
        else if (o.op == IR_MOV_MR64 && o.r1 == RBP && o.r2 < 16u && (cs >> o.r2 & 1u) && home[o.r2] && (int64_t)o.imm == home[o.r2]) { if (own >> o.r2 & 1u) return (int)i; own |= 1u << o.r2; }
        else if (o.op != IR_LEAVE && o.op != IR_PROLOGUE_SUB_RSP && (d.def & cs & ~own & 0xFFFFu)) return (int)i;
        auto go = [&](uint32_t t) { if (t >= m) return true; if (in[t] == ~0u) { in[t] = own; todo.push_back(t); return true; } return in[t] == own; };
        if (!(d.prop & O2P_STOP) && !go(i + 1u)) return (int)i;
        if ((d.prop & O2P_BRANCH) && !go((uint32_t)o.imm)) return (int)i;
    }
    return -1;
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
        std::vector<uint32_t> L(n + 1, 0xA5A5A5A5u);
        static std::vector<uint32_t> A; if (A.size() < cap + 8u) A.resize(cap + 8u, 0xA5A5A5A5u);
        uint32_t* a = (uint32_t*)(((uintptr_t)A.data() + 15) & ~(uintptr_t)15);
        uint32_t m = n; VrHostSync sy;
        auto before = ops; 
        const uint32_t r = vr_run(sy, 0u, ops.data(), n, F.empty() ? nullptr : F.data(), L.data(), a, cap, &fm, mode, m);
        cnt[r]++; ops_by[r] += n;
        { uint32_t k = 0u; for (auto& x : ops) if (x.op == IR_RESTORE64) k |= 1u << x.r1; if (k) { vr_lazy_n[0]++; vr_lazy_n[1] += vr_popc(k); } }
        if (r == VR_OK) { const int at = saves_ok(ops, m, fm.used_callee_mask); if (at >= 0) { printf("%s: a callee-saved register is lost at op %d\n", f.c_str(), at); diffs++; } }
        if (getenv("VR_OUT")) { FILE* o = fopen("vr_out.bin", "wb"); fwrite(ops.data(), 16, m, o); fclose(o); printf("mask %x\n", fm.used_callee_mask); }
        if (r == VR_CHECK || r == VR_WALK) { printf("%s: outcome %u\n", f.c_str(), r); diffs++; }
        auto tally = [&](const std::vector<IrOp>& o, uint64_t* mem, uint64_t* mv) {
            for (auto& x : o) { bool st; if (vr_acc(x.op, st) && (st ? x.r1 : x.r2) == RBP) { mem[0]++; }
                if (x.op == IR_MOV_RR64 || x.op == IR_MOV_RR32 || x.op == IR_MOVSXD_RR) mv[0]++; } };
        tally(before, mem0, mv0); tally(ops, mem1, mv1);
        if (verb) {
#ifdef VR_WHY
            printf("peak %.1f words per op, %u ", (double)vr_peak / n, vr_peak);
#endif
            printf("%s outcome %u n %u m %u\n", f.c_str(), r, n, m); }
        std::string h = f; h.replace(0, 9, "be_4vreg_"); auto G = rd<IrOp>(d + "/" + h);
        if (!G.empty()) {
            uint32_t bad = (meta2[j].ir_len != m || meta2[j].used_callee_mask != fm.used_callee_mask || meta2[j].callee_save_base != fm.callee_save_base) ? 1u : 0u, at = 0u;
            for (uint32_t i = 0; i < m && i < G.size(); i++) if (memcmp(&G[i], &ops[i], 16)) { if (!bad) at = i; bad |= 2u; }
            if (bad) { printf("%s: differs from the GPU (%u) at op %u, m %u / %u\n", f.c_str(), bad, at, m, meta2[j].ir_len); diffs++; }
        }
    }
#ifdef VR_WHY
    if (vr_tot) printf("pinned by: escape alone %.2f%%, overlap alone %.2f%%, odd alone %.2f%%, escape and more %.2f%%, rest %.2f%%\n", 100 * vr_tot[0] / *vr_tt, 100 * vr_tot[1] / *vr_tt, 100 * vr_tot[2] / *vr_tt, 100 * vr_tot[3] / *vr_tt, 100 * vr_tot[4] / *vr_tt);
    for (int k = 0; k < 8; k++) printf("why %-28s %8llu accesses, weight %6.3f%%\n", vr_why_nm[k], (unsigned long long)vr_why[k], 100.0 * vr_whyw[k] / vr_whyt);
#endif
    printf("saved where needed: %u functions, %u registers\n", vr_lazy_n[0], vr_lazy_n[1]);
    printf("outcomes:"); for (int r = 0; r < VR_NREASON; r++) if (cnt[r]) printf(" %d: %llu (%llu ops)", r, (unsigned long long)cnt[r], (unsigned long long)ops_by[r]);
    printf("\nstatic frame accesses %llu -> %llu, register moves %llu -> %llu, differences %d\n", (unsigned long long)mem0[0], (unsigned long long)mem1[0], (unsigned long long)mv0[0], (unsigned long long)mv1[0], diffs);
    return diffs != 0;
}
