// The whole-function register assignment (src/gpu_ir_vreg.cuh) on the host: one thread instead of 32 lanes.
//   vreg_host <dump directory> [mode] [-v] [function file part]
// The directory holds the dumps of GPUCC_DUMP_DIR with GPUCC_DUMP_STAGES=4head,4vreg and GPUCC_VREGS: the stage runs on every function of 4head
// and must produce what the GPU produced (4vreg), op by op: every decision is independent of the lanes. Without a 4vreg
// dump it only prints what the assignment did. Every function is also executed, old code and new code side by side, on made-up registers and memory along
// random ways through it (class Exec): what leaves the function must be the same. Exit status 1 on a difference or a failed check.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <dirent.h>
#include <unordered_map>
struct VrS; static void vr_hook(const VrS& s);
#define VR_HOOK(s) vr_hook(s)
#define GPUCC_PARTS 0x0010u   // (no part has this bit: the IR without the kernels)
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
    if (getenv("VR_SIZES")) { printf("assign %u evict %u (must %u) displace %u coalesce %u clear %u (owners %u) mode %x ", vr_steps[0], vr_steps[1], vr_steps[2], vr_steps[3], vr_steps[4], vr_steps[5], vr_steps[6], s.mode); memset(vr_steps, 0, sizeof vr_steps); }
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
static uint32_t vr_budget(uint32_t n) { if (getenv("VR_BIG")) return 40000000u; return 5120u + 64u * n; }

template <class T> static std::vector<T> rd(const std::string& p) {
    std::vector<T> v; FILE* f = fopen(p.c_str(), "rb"); if (!f) return v;
    fseek(f, 0, SEEK_END); v.resize((size_t)ftell(f) / sizeof(T)); rewind(f);
    if (fread(v.data(), sizeof(T), v.size(), f) != v.size()) v.clear();
    fclose(f); return v;
}
// ---- old code against new code, executed ----
// The stage renames registers, turns frame slots into registers and puts stores and loads between the ops; every op of the old code has its group of
// ops in the new one (vr_places). Both are run along the same random way, each with its own registers and frame, and what the outside sees must be
// equal: stores through pointers, the operands of calls and jumps, the return value, and the content of every local whose address has gone
// out, which every call reads and overwrites as a whole. Moves and address arithmetic are computed, any other op gives a value made from
// its inputs. A way ends where the old code leaves the local it has an address of. Contents nobody has written (and those of a scope that has ended) are "undefined" in the old code, and what depends on them is not compared.
struct Exec {
    const std::vector<IrOp>& A; const std::vector<IrOp>& B; const std::vector<uint32_t>& at; uint32_t n; uint32_t frame0;
    struct Val { uint64_t v; bool u; };
    struct Ev { uint32_t kind; uint64_t v; bool u; };
    struct St { Val r[16], x[16]; Val fl; std::unordered_map<uint64_t, std::pair<uint8_t, bool>> mem; std::vector<Ev> ev; };
    St s[2]; uint64_t seed = 1, heap = 0; std::vector<std::pair<int32_t, int32_t>> objs, gone;      // locals an address was taken of / of which it went out
    static constexpr uint64_t BP = 0x7FFD80000000ull;
    static uint64_t mix(uint64_t a, uint64_t b) { a ^= b + 0x9E3779B97F4A7C15ull + (a << 12) + (a >> 4); a *= 0xFF51AFD7ED558CCDull; return a ^ (a >> 32); }
    static bool fr(uint64_t a) { return a - (BP - 0x1000000u) < 0x1000000ull; }
    Val load(int k, uint64_t a, uint32_t w) {
        Val o{0, false};
        for (uint32_t i = 0; i < w; i++) {
            uint8_t b; auto it = s[k].mem.find(a + i);
            if (it != s[k].mem.end()) { b = it->second.first; o.u |= it->second.second; }
            else { b = (uint8_t)mix(a + i, fr(a + i) ? 5 + k : heap); if (fr(a + i)) o.u = true; }
            o.v |= (uint64_t)b << (8 * i);
        }
        return o;
    }
    void store(int k, uint64_t a, Val v, uint32_t w) { for (uint32_t i = 0; i < w; i++) s[k].mem[a + i] = {(uint8_t)(v.v >> (8 * i)), v.u}; }
    static std::pair<int32_t, int32_t>* find(std::vector<std::pair<int32_t, int32_t>>& o, uint64_t a) { const int64_t d = (int64_t)(a - BP); for (auto& x : o) if (d >= x.first && d < x.second) return &x; return nullptr; }
    void escape(uint64_t a) { if (!fr(a)) return; auto* o = find(objs, a); if (o && std::find(gone.begin(), gone.end(), *o) == gone.end()) gone.push_back(*o); }
    void kill(const IrOp& k) {        // the end of a scope
        const int32_t imm = (int32_t)(int64_t)k.imm, lo = k.r1 == 3u && k.aux < frame0 ? -(int32_t)k.aux : -(int32_t)frame0;
        for (int32_t d = imm - 1; d >= lo; d--) s[0].mem.erase(BP + (int64_t)d);
        auto dead = [&](const std::pair<int32_t, int32_t>& o) { return o.first < imm && o.second > lo; };      // (an object is over as a whole)
        gone.erase(std::remove_if(gone.begin(), gone.end(), dead), gone.end());
        objs.erase(std::remove_if(objs.begin(), objs.end(), dead), objs.end());      // (another scope has other objects in these bytes)
    }
    void step(int k, const IrOp& o, uint32_t callmask) {
        St& t = s[k]; const O2Du du = o2_du(o);
        auto R = [&](uint8_t r) { return t.r[r & 15u]; };
        auto W = [&](uint8_t r, uint64_t v, bool u) { t.r[r & 15u] = {v, u}; };
        auto ev = [&](uint32_t kind, Val v) { t.ev.push_back({kind, v.v, v.u}); };
        if (o.op == IR_NOP || o.op == IR_FRAME_KILL || o.op == IR_CLABEL || o.op == IR_JMP) return;
        if (o.op == IR_PUSH || o.op == IR_POP || o.op == IR_PROLOGUE_SUB_RSP || o.op == IR_LEAVE) { if (o.op == IR_PUSH && o.r1 != RBP) ev(1, R(o.r1)); if (o.op == IR_POP) W(o.r1, mix(heap, 99), false); return; }
        if (ir_is_mem_op(o.op) || o.op == IR_LEA) {
            bool st; const uint32_t wl = vr_acc(o.op, st); const bool sx = o.op == IR_MOVSD_MX || o.op == IR_MOVSS_MX;
            const uint8_t base = (st || sx) ? o.r1 : o.r2;
            Val a = base == RBP ? Val{BP, false} : base == RSP ? Val{BP - 0x800000u, false} : R(base);
            a.v += (uint64_t)(int64_t)(int32_t)(int64_t)o.imm;
            if (ir_has_idx(o)) { const Val i = R(ir_idx_reg(o)); a.v += i.v << ir_idx_scale(o); a.u |= i.u; }
            if (o.op == IR_LEA || o.op == IR_LEA_IDX) {
                if (o.op == IR_LEA && o.r2 == RBP && k == 0) { int32_t cd; uint32_t cs; o2_lea_cover(o, cd, cs); if (cs && cd < 0) { const std::pair<int32_t, int32_t> q{cd, std::min<int32_t>(0, cd + (int32_t)cs)}; if (std::find(objs.begin(), objs.end(), q) == objs.end()) objs.insert(objs.begin(), q); } }
                W(o.r1, a.v, a.u); return;
            }
            const uint32_t w = wl ? 1u << (wl - 1u) : (o.op == IR_MOVSS_XM || o.op == IR_MOVSS_MX) ? 4u : 8u;
            // a made-up index or pointer that runs past the local it belongs to: the program never does that, and it would hit a neighbour in the old frame only
            if (k == 0 && !a.u && fr(a.v) && base != RSP && (base != RBP || ir_has_idx(o))) { const auto* q = find(objs, a.v); if (!q || !find(objs, a.v + w - 1u)) out = true; }
            if (st || sx) {
                const Val v = sx ? t.x[o.r2 & 15u] : R(o.r2); const uint64_t m = w == 8u ? ~0ull : (1ull << (8 * w)) - 1;
                if (a.u && k == 0) { ev(2, {0, true}); return; }
                if (!fr(a.v)) { ev(2, {a.v, a.u}); ev(3, {v.v & m, v.u}); if (k == 0 && !v.u && !sx) escape(v.v); }
                store(k, a.v, v, w); return;
            }
            Val v = load(k, a.v, w); v.u |= a.u;
            if (!fr(a.v)) ev(4, a);
            if (!wl) { t.x[o.r1 & 15u] = v; return; }
            switch (o.op) { case IR_MOVSXD_RM: v.v = (uint64_t)(int64_t)(int32_t)v.v; break; case IR_MOVSX_RM16: v.v = (uint64_t)(int64_t)(int16_t)v.v; break; case IR_MOVSX_RM8: v.v = (uint64_t)(int64_t)(int8_t)v.v; break; default: break; }
            W(o.r1, v.v, v.u); return;
        }
        if (o.op == IR_VEX) {
            const VecDu v = vec_du(o.r1, o.r2, o.aux);
            Val h{mix(o.aux & 0xFFFFFFu & ~0xF00u, 77), false};
            for (uint32_t x = 0; x < 16u; x++) if ((v.xuse >> x) & 1u) { h.v = mix(h.v, t.x[x].v); h.u |= t.x[x].u; }
            if (o.aux & VX_MEM) {
                Val a = o.r2 == RBP ? Val{BP, false} : o.r2 == RSP ? Val{BP - 0x800000u, false} : R(o.r2);
                a.v += (uint64_t)(int64_t)(int32_t)(int64_t)o.imm;
                if (o.aux & VX_IDX) { const Val i = R((uint8_t)VX_AUX_S2(o.aux)); a.v += i.v << VX_AUX_SCALE(o.aux); a.u |= i.u; }
                if (k == 0 && !a.u && fr(a.v) && (o.r2 != RBP || (o.aux & VX_IDX))) { const auto* q = find(objs, a.v); if (!q || !find(objs, a.v + (VX_AUX_L(o.aux) ? 31u : 15u))) out = true; }
                if (v.store) { if (a.u && k == 0) { ev(2, {0, true}); return; } if (!fr(a.v)) { ev(2, a); ev(3, h); } for (uint32_t i = 0; i < (VX_AUX_L(o.aux) ? 4u : 2u); i++) store(k, a.v + 8u * i, {mix(h.v, i), h.u}, 8u); return; }
                if (!fr(a.v)) ev(4, a);
                for (uint32_t i = 0; i < (VX_AUX_L(o.aux) ? 4u : 2u); i++) { const Val m = load(k, a.v + 8u * i, 8u); h.v = mix(h.v, m.v); h.u |= m.u | a.u; }
            } else if (v.guse) { const Val g = R((uint8_t)VX_AUX_S2(o.aux)); h.v = mix(h.v, (uint32_t)g.v); h.u |= g.u; }
            if (v.gdef) W(o.r1, (uint32_t)h.v, h.u);
            for (uint32_t x = 0; x < 16u; x++) if ((v.xdef >> x) & 1u) t.x[x] = h;
            return;
        }
        const Val a = R(o.r1), b = R(o.r2);
        switch (o.op) {
            case IR_MOV_RR64: if (o.r2 == RSP) { W(o.r1, BP - 0x800000u, false); return; } W(o.r1, b.v, b.u); return;
            case IR_MOV_RR32: W(o.r1, (uint32_t)b.v, b.u); return;
            case IR_MOVSXD_RR: W(o.r1, (uint64_t)(int64_t)(int32_t)b.v, b.u); return;
            case IR_MOVZX_RR16: W(o.r1, (uint16_t)b.v, b.u); return; case IR_MOVZX_RR8: W(o.r1, (uint8_t)b.v, b.u); return;
            case IR_MOVSX_RR16: W(o.r1, (uint64_t)(int64_t)(int16_t)b.v, b.u); return; case IR_MOVSX_RR8: W(o.r1, (uint64_t)(int64_t)(int8_t)b.v, b.u); return;
            case IR_MOV_RI64: W(o.r1, o.imm, false); if (!o.imm) t.fl = {1, false}; return;
            case IR_MOV_RI32: W(o.r1, (uint32_t)o.imm, false); if (!(uint32_t)o.imm) t.fl = {1, false}; return;
            case IR_CALL_SYM: case IR_CALL_R64: {
                if (o.op == IR_CALL_R64) ev(5, a);
                for (uint32_t r = 0; r < 16u; r++) if ((callmask >> r) & 1u && r != RSP && r != RBP) { ev(6, t.r[r]); if (k == 0 && !t.r[r].u) escape(t.r[r].v); }
                for (uint32_t r = 0; r < 16u; r++) if (O2_CALLER_SAVED >> r & 1u) W((uint8_t)r, mix(mix(seed, r), 1000 + k), true);
                W(RAX, mix(mix(seed, heap), 7), false); W(RDX, mix(mix(seed, heap), 8), false);
                for (uint32_t r = 0; r < 16u; r++) t.x[r] = {mix(mix(seed, r), 2000 + k), true};
                t.x[0] = {mix(mix(seed, heap), 9), false}; t.x[1] = {mix(mix(seed, heap), 10), false}; t.fl = {mix(seed, 11 + k), true};
                return;       // (the locals that went out: see run)
            }
            case IR_RET: { const uint32_t u = du.use; if (u & O2_G(RAX)) ev(7, t.r[RAX]); if (u & O2_G(RDX)) ev(7, t.r[RDX]); return; }
            case IR_JCC: if (o.r1 != IR_CC_JTAB) ev(8, t.fl); return;
            default: break;
        }
        // the general case: a value made from everything the op reads
        Val h{mix(o.op, mix(o.imm, o.aux)), false};
        const O2Dsc d = O2_DSC.e[o.op]; const bool same = (d.w & O2D_EQZ) && o.r1 == o.r2;
        auto in = [&](Val v) { h.v = mix(h.v, v.v); h.u |= v.u; };
        const uint32_t up = o2_upper_any(o);      // (a register whose upper half the op does not read counts with its lower half)
        auto low = [&](uint8_t r, Val v) { if (!((up >> (r & 15u)) & 1u)) v.v = (uint32_t)v.v; return v; };
        if (!same) { if (d.w & O2D_UG1) in(low(o.r1, a)); if (d.w & O2D_UG2) in(low(o.r2, b)); if (d.w & O2D_UX1) in(t.x[o.r1 & 15u]); if (d.w & O2D_UX2) in(t.x[o.r2 & 15u]); }
        if (!(d.w & (O2D_UG2 | O2D_DG2 | O2D_UX2))) in({o.r2, false});
        if (o.op == IR_SETCC) in({o.r1, false});
        for (uint32_t f = d.fuse & 0xFFFFu & ~(O2_G(RSP) | O2_G(RBP)); f; f &= f - 1u) in(t.r[vr_low(f)]);
        if (d.fuse & O2_FLAGS) in(t.fl);
        uint64_t v = h.v; const uint64_t i = o.imm;
        switch (o.op) {
            case IR_ADD_RR64: v = a.v + b.v; break; case IR_ADD_RR32: v = (uint32_t)(a.v + b.v); break; case IR_ADD_RI64: v = a.v + (uint64_t)(int64_t)(int32_t)i; break; case IR_ADD_RI32: v = (uint32_t)(a.v + i); break;
            case IR_SUB_RR64: v = same ? 0 : a.v - b.v; break; case IR_SUB_RR32: v = same ? 0 : (uint32_t)(a.v - b.v); break; case IR_SUB_RI64: v = a.v - (uint64_t)(int64_t)(int32_t)i; break; case IR_SUB_RI32: v = (uint32_t)(a.v - i); break;
            case IR_AND_RI64: v = a.v & (uint64_t)(int64_t)(int32_t)i; break; case IR_AND_RI32: v = (uint32_t)(a.v & i); break; case IR_SHL_I64: v = a.v << (o.r2 & 63u); break; case IR_XOR_RR32: case IR_XOR_RR64: v = same ? 0 : h.v; break;
            default: break;
        }
        if (d.w & O2D_DG1) W(o.r1, v, h.u); if (d.w & O2D_DG2) W(o.r2, v, h.u);
        if (d.w & O2D_DX1) t.x[o.r1 & 15u] = {v, h.u}; if (d.w & O2D_DX2) t.x[o.r2 & 15u] = {v, h.u};
        for (uint32_t f = d.fdef & 0xFFFFu & ~(O2_G(RSP) | O2_G(RBP)); f; f &= f - 1u) W((uint8_t)vr_low(f), mix(h.v, vr_low(f)), h.u);
        if (du.def & O2_FLAGS) t.fl = {mix(h.v, 3), h.u}; else if (du.prop & O2P_MAYFLAGS) t.fl = {mix(h.v, t.fl.v), h.u || t.fl.u};
    }
    // One way through the function; the op at which the two part, or -1.
    int run(uint64_t sd, uint32_t len) {
        seed = sd; out = false; way.clear(); heap = mix(sd, 5); objs.clear(); gone.clear();
        for (int k = 0; k < 2; k++) { s[k] = St{}; for (uint32_t r = 0; r < 16u; r++) { s[k].r[r] = {mix(sd, r) & 0x0000FFFFFFFFFFF8ull, false}; s[k].x[r] = {mix(sd, 50 + r), false}; } s[k].fl = {0, false}; }
        uint32_t i = 0; uint64_t rnd = sd;
        for (uint32_t c = 0; c < len && i < n; c++) {
            if (seen.empty()) seen.assign(n, 0); seen[i] = 1;
            const IrOp& o = A[i]; const uint32_t mask = (o.aux & O2_FLAGS) ? o.aux & 0xFFFFu : O2_ARG_REGS | O2_G(RAX);
            s[0].ev.clear(); s[1].ev.clear();
            const bool call = o.op == IR_CALL_SYM || o.op == IR_CALL_R64;
            uint32_t q = at[i];
            if (call) while (q < at[i + 1] && B[q].op != o.op) step(1, B[q++], 0u);
            step(0, o, mask);
            if (out) { oob++; return -1; }
            if (o.op == IR_FRAME_KILL && VR_ENDS(o)) kill(o);
            if (call) {
                step(1, B[q++], mask);
                for (auto& g : gone) for (int32_t d = g.first; d < g.second; d++) {
                    const Val x = load(0, BP + (int64_t)d, 1), y = load(1, BP + (int64_t)d, 1);
                    if (!x.u && x.v != y.v) { if (getenv("VR_SHOW")) { printf("   local [%d, %d): byte %d is %llx, was %llx\n", g.first, g.second, d, (unsigned long long)y.v, (unsigned long long)x.v); for (auto& h : gone) printf("   out: [%d, %d)\n", h.first, h.second); } return (int)i; }
                    const Val z{mix(heap, (uint64_t)(int64_t)d) & 0xFF, false}; store(0, BP + (int64_t)d, z, 1); store(1, BP + (int64_t)d, z, 1);
                }
                heap = mix(heap, 21);
                for (int k = 0; k < 2; k++) for (auto it = s[k].mem.begin(); it != s[k].mem.end();) if (!fr(it->first)) it = s[k].mem.erase(it); else ++it;
            }
            for (; q < at[i + 1]; q++) step(1, B[q], mask);
            for (const Ev& e : s[0].ev) if (e.u && (e.kind == 2u || e.kind == 4u)) return -1;      // an access through an undefined address: nothing behind it means anything
            if (s[0].ev.size() != s[1].ev.size()) return (int)i;
            for (size_t e = 0; e < s[0].ev.size(); e++) { cmps++; if (s[0].ev[e].u) { undef++; if (s[0].ev[e].kind == 2 || s[0].ev[e].kind == 4) return -1; continue; } if (s[0].ev[e].kind != s[1].ev[e].kind || s[0].ev[e].v != s[1].ev[e].v) return (int)i; }
            const O2Du d = o2_du(o);
            uint32_t to = i + 1u; if (d.prop & O2P_BRANCH) way.push_back(i);
            rnd = mix(rnd, 31);
            if (o.op == IR_JMP || (o.op == IR_JCC && (rnd & 1u))) {
                to = (uint32_t)o.imm;
                const uint32_t lo = to > i ? i + 1u : to, hi = to > i ? to : i;      // leaving and entering scopes
                if (kills) for (uint32_t x = lo; x < hi; x++) if (A[x].op == IR_FRAME_KILL && VR_ENDS(A[x])) kill(A[x]);
            } else if (d.prop & O2P_STOP) return -1;
            i = to;
        }
        return -1;
    }
    bool out = false, kills = true; uint64_t cmps = 0, undef = 0, oob = 0; std::vector<uint8_t> seen; std::vector<uint32_t> way;
};
static uint64_t ex_cmps, ex_undef, ex_ops, ex_seen, mut_n, mut_hit; static std::vector<IrOp> ex_q; static std::vector<uint32_t> ex_at; static uint32_t ex_f0; static bool ex_kills;
static void vr_hook(const VrS& s) { ex_q.assign(s.Q, s.Q + s.m); ex_at.assign(s.BI, s.BI + s.m + 1); ex_f0 = s.frame0; ex_kills = s.kills; }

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
        if (r == VR_OK) {
            static const int ways = getenv("VR_WAYS") ? atoi(getenv("VR_WAYS")) : 100;
            Exec x{ex_q, ops, ex_at, (uint32_t)ex_q.size(), ex_f0}; x.kills = ex_kills;
            for (int w = 1; w <= ways; w++) { const int p = x.run(Exec::mix(w, n), 6000u); if (p >= 0) { printf("%s: old and new code part at op %d (way %d)\n", f.c_str(), p, w); diffs++;
                if (getenv("VR_SHOW")) { for (int k = 0; k < 2; k++) for (auto& e : x.s[k].ev) printf("   %s event %u %llx%s\n", k ? "new" : "old", e.kind, (unsigned long long)e.v, e.u ? " undefined" : "");
                    printf("   way:"); for (size_t i = x.way.size() > 60 ? x.way.size() - 60 : 0; i < x.way.size(); i++) printf(" %u", x.way[i]); printf("\n"); }
                break; } }
            ex_cmps += x.cmps; ex_undef += x.undef; ex_ops += ex_q.size(); for (uint8_t b : x.seen) ex_seen += b;
            // VR_MUTATE=<k>: how many of k wrong registers put into the new code would be noticed
            static const int mut = getenv("VR_MUTATE") ? atoi(getenv("VR_MUTATE")) : 0;
            for (int w = 0; w < mut; w++) {
                std::vector<IrOp> bad = ops; const uint64_t z = Exec::mix(w + 1, n); const uint32_t i = (uint32_t)(z % m); IrOp& o = bad[i]; const uint32_t d = O2_DSC.e[o.op].w;
                uint8_t& f = (d & (O2D_UG2 | O2D_DG2)) ? o.r2 : o.r1; if (o.op == IR_NOP || (d & O2D_SLOW) || !(d & (O2D_UG1 | O2D_UG2 | O2D_DG1 | O2D_DG2)) || f == RSP || f == RBP) continue;
                do f = (f + 1u + (z >> 40) % 3u) & 15u; while (f == RSP || f == RBP);
                Exec y{ex_q, bad, ex_at, (uint32_t)ex_q.size(), ex_f0}; y.kills = ex_kills; mut_n++;
                for (int v = 1; v <= ways; v++) if (y.run(Exec::mix(v, n), 6000u) >= 0) { mut_hit++; break; }
            }
        }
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
    printf("executed: %.0f%% of the ops, %llu comparisons, %.1f%% undefined", 100.0 * ex_seen / (ex_ops ? ex_ops : 1), (unsigned long long)ex_cmps, 100.0 * ex_undef / (ex_cmps ? ex_cmps : 1)); if (mut_n) printf("; %llu of %llu wrong registers noticed", (unsigned long long)mut_hit, (unsigned long long)mut_n); printf("\n");
    printf("saved where needed: %u functions, %u registers\n", vr_lazy_n[0], vr_lazy_n[1]);
    printf("outcomes:"); for (int r = 0; r < VR_NREASON; r++) if (cnt[r]) printf(" %d: %llu (%llu ops)", r, (unsigned long long)cnt[r], (unsigned long long)ops_by[r]);
    printf("\nstatic frame accesses %llu -> %llu, register moves %llu -> %llu, differences %d\n", (unsigned long long)mem0[0], (unsigned long long)mem1[0], (unsigned long long)mv0[0], (unsigned long long)mv1[0], diffs);
    return diffs != 0;
}
