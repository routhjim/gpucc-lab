#pragma once
// GPUCC_O2_CHECK=1, values: the code in front of the remembered-memory stage (o2m_stage) against the code behind it, both
// executed with the same made-up register and memory contents. The stage keeps every op at its index, so after every op each
// register the old code still needs must hold the same value in both, and at every way out memory must be the same.
//
// What the stage reasons about is computed: moves, extensions, addresses (also those of named objects), loads and stores. Every other op gives a value made
// from its inputs, which is enough: it is the same op in both. A byte of memory nobody has written is made from its address.
// The walk goes through the function once, in the order of the ops. Code that only jumps reach goes on with the state of the
// first jump to it (an unknown one if all of them come from further down), a loop is also entered with an unknown state, and
// every forward jump is followed for a while.
// An op with a float result leaves the upper bytes of its XMM register as they were, and nothing should read them; a 4-byte
// load clears them. Here both make them 0 and `junk` remembers where they mean nothing: a load replaced by the register is
// right as long as only the float is read, and an error where an op reads 8 bytes. A register whose upper bytes mean nothing
// in the new code only is compared, and goes into results, with its lower 4 bytes.
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

struct O2ValueCheck {
    const IrOp *A, *B; const uint32_t* F; uint32_t n;      // old code, new code, facts
    std::vector<uint32_t> live;                            // registers the old code reads later, in front of every op
    uint32_t bad_op = 0, bad_regs = 0;

    static uint64_t mix(uint64_t a, uint64_t b) { a ^= b + 0x9E3779B97F4A7C15ull + (a << 12) + (a >> 4); a *= 0xFF51AFD7ED558CCDull; return a ^ (a >> 32); }
    static bool is_frame(uint64_t at) { return (at >> 32) == 0x7FFDu; }
    // both states at once: [0] the old code's, [1] the new code's
    struct State {
        uint64_t r[2][32]; uint64_t epoch;
        uint32_t junk[2] = {0, 0};                            // XMM registers (bits as in live) whose upper bytes mean nothing
        typedef std::unordered_map<uint64_t, uint16_t> Map;   // written bytes: low half old code, upper half new code
        Map frame, heap;
        const State* base = nullptr; bool cut = false;        // a branch looks up what it has not written in the state it started from; cut: heap bytes no more
        int diff = 0;                                         // bytes that are not the same
        uint16_t at(uint64_t a) const {
            const bool f = is_frame(a);
            const Map& m = f ? frame : heap;
            const auto it = m.find(a);
            if (it != m.end()) return it->second;
            if (base && (f || !cut)) return base->at(a);
            const uint8_t d = (uint8_t)mix(a, f ? 1u : epoch);
            return (uint16_t)(d | (d << 8));
        }
        uint64_t rd(int s, uint64_t a, uint32_t w) const { uint64_t v = 0; for (uint32_t i = 0; i < w; i++) v |= (uint64_t)((at(a + i) >> (8 * s)) & 0xFFu) << (8 * i); return v; }
        void wr(int s, uint64_t a, uint64_t v, uint32_t w) {
            for (uint32_t i = 0; i < w; i++) {
                const uint16_t o = at(a + i), x = (uint16_t)((o & (s ? 0x00FFu : 0xFF00u)) | ((uint16_t)(uint8_t)(v >> (8 * i)) << (8 * s)));
                diff += ((x & 0xFF) != (x >> 8)) - ((o & 0xFF) != (o >> 8));
                (is_frame(a + i) ? frame : heap)[a + i] = x;
            }
        }
        void new_heap(uint64_t h) { epoch = mix(epoch, h); heap.clear(); cut = true; }
        explicit State(const State* b) : epoch(b->epoch), base(b), diff(b->diff) { memcpy(r, b->r, sizeof r); memcpy(junk, b->junk, sizeof junk); }
        explicit State(uint64_t seed) : epoch(mix(seed, 77)) {
            for (uint32_t i = 0; i < 32; i++) r[0][i] = mix(seed, i) & 0x0000FFFFFFFFFFF8ull;
            r[0][RBP] = 0x7FFD80000000ull; r[0][RSP] = 0x7FFD70000000ull;
            memcpy(r[1], r[0], sizeof r[0]);
        }
    };
    void liveness() {
        live.assign(n + 1, 0u);
        for (bool again = true; again;) {
            again = false;
            for (uint32_t i = n; i-- > 0;) {
                const O2Pre p = o2_pre(A[i], o2_du(A[i]), n);
                uint32_t out = (p.nx & O2_NX_STOP) ? 0u : live[i + 1];
                const uint32_t t = p.nx & O2_NX_OUT;
                if (t && t != O2_NX_OUT) out |= live[t - 1];
                const uint32_t v = p.use | (out & ~p.def);
                if (v != live[i]) { live[i] = v; again = true; }
            }
        }
    }
    static uint32_t xr(uint8_t x) { const uint32_t b = 17u + (x & 15u); return b > 31u ? 31u : b; }
    static bool float_result(uint8_t op) {
        switch (op) {
            case IR_ADDSS: case IR_SUBSS: case IR_MULSS: case IR_DIVSS: case IR_ADDSS_XM: case IR_SUBSS_XM: case IR_MULSS_XM: case IR_DIVSS_XM:
            case IR_SQRTSS: case IR_CVTSD2SS: case IR_CVTSI2SS64: case IR_MINSS: case IR_MAXSS: return true;
            default: return false;
        }
    }
    // Does this op read the upper bytes of XMM register r2 (and r1, if that is an operand)? Not known of calls, returns and
    // vector code, whose operands may be floats: they count as not reading them.
    static uint32_t reads_upper(const IrOp& o, const O2Du& d) {
        switch (o.op) {
            case IR_ADDSD: case IR_SUBSD: case IR_MULSD: case IR_DIVSD: case IR_ADDSD_XM: case IR_SUBSD_XM: case IR_MULSD_XM: case IR_DIVSD_XM:
            case IR_UCOMISD: case IR_UCOMISD_XM: case IR_MINSD: case IR_MAXSD: return d.use & 0x7FFE0000u;
            case IR_SQRTSD: case IR_CVTSD2SS: case IR_CVTTSD2SI64: case IR_MOVQ_RX: case IR_MOVSD_MX: return d.use & (1u << xr(o.r2)) & 0x7FFE0000u;
            default: return 0u;
        }
    }
    static void step_junk(State& st, int s, const IrOp& o, const O2Du& d) {
        uint32_t& j = st.junk[s];
        const uint32_t def = d.def & 0x7FFE0000u;
        if (float_result(o.op)) j |= def;
        else if (o.op == IR_MOVSS_RR) j |= def;                // (keeps the upper bytes of its target)
        else if (o.op == IR_MOVAPS_XX || o.op == IR_MOVSD_RR) { if ((j >> xr(o.r2)) & 1u) j |= def; else j &= ~def; }
        else if (o.op == IR_PXOR_XX && o.r1 != o.r2) { if ((j >> xr(o.r2)) & 1u) j |= def; }
        else j &= ~def;
    }
    static uint64_t ext(uint8_t op, uint64_t v) {
        switch (op) {
            case IR_MOV_RM32: case IR_MOV_RR32: return (uint32_t)v;
            case IR_MOVSXD_RM: case IR_MOVSXD_RR: return (uint64_t)(int64_t)(int32_t)v;
            case IR_MOVZX_RM16: case IR_MOVZX_RR16: return (uint16_t)v;
            case IR_MOVSX_RM16: case IR_MOVSX_RR16: return (uint64_t)(int64_t)(int16_t)v;
            case IR_MOVZX_RM8: case IR_MOVZX_RR8: return (uint8_t)v;
            case IR_MOVSX_RM8: case IR_MOVSX_RR8: return (uint64_t)(int64_t)(int8_t)v;
            default: return v;
        }
    }
    // op i of code s; returns what to make new heap contents from, or 0
    uint64_t step(State& st, int s, const IrOp& o, uint32_t i, uint32_t low) const {   // low: XMM registers to read 4 bytes of
        uint64_t* const r = st.r[s];
        const uint32_t k = o2m_kind(o.op), w = o2m_width(o.op);
        const bool seg = (o.flags & 0x30u) != 0u;
        if (k != 0u && !seg) {
            uint64_t at = r[(k >= 3u ? o.r1 : o.r2) & 15u] + (uint64_t)(int64_t)(int32_t)(int64_t)o.imm;
            if (ir_has_idx(o)) at += r[ir_idx_reg(o)] << ir_idx_scale(o);
            if (k >= 3u) { st.wr(s, at, r[k == 3u ? (o.r2 & 15u) : xr(o.r2)], w); return 0; }
            const uint64_t v = st.rd(s, at, w);
            if (k == 2u) r[xr(o.r1)] = v; else r[o.r1 & 15u] = ext(o.op, v);
            return 0;
        }
        switch (o.op) {
            case IR_NOP: case IR_CLABEL: case IR_FRAME_KILL: case IR_JMP: return 0;
            case IR_MOV_RR64: case IR_MOV_RR32: case IR_MOVSXD_RR: case IR_MOVZX_RR8: case IR_MOVSX_RR8: case IR_MOVZX_RR16: case IR_MOVSX_RR16:
                r[o.r1 & 15u] = ext(o.op, r[o.r2 & 15u]); return 0;
            case IR_MOVAPS_XX: case IR_MOVSD_RR: r[xr(o.r1)] = r[xr(o.r2)]; return 0;
            case IR_MOVSS_RR: r[xr(o.r1)] = (uint32_t)r[xr(o.r2)]; return 0;
            // (exact, so that a float from a register or a constant is the same as one stored and loaded: `movd` clears the rest)
            case IR_MOVD_XR: r[xr(o.r1)] = (uint32_t)r[o.r2 & 15u]; return 0;
            case IR_MOVQ_XR: r[xr(o.r1)] = r[o.r2 & 15u]; return 0;
            case IR_MOVD_RX: r[o.r1 & 15u] = (uint32_t)r[xr(o.r2)]; return 0;
            case IR_MOVQ_RX: r[o.r1 & 15u] = r[xr(o.r2)]; return 0;
            case IR_PXOR_XX: r[xr(o.r1)] = o.r1 == o.r2 ? 0u : r[xr(o.r1)] ^ r[xr(o.r2)]; return 0;
            case IR_PROLOGUE_SUB_RSP: r[RSP] -= o.imm; return 0;
            case IR_MOV_RI64: r[o.r1 & 15u] = o.imm; return 0;
            // the address of a named object is the same in whatever register and however often it is made (bit 32 of imm: IR_SYM_SHARED)
            case IR_LEA_RIP_RELOC: case IR_MOV_RIP_GOT: {
                const uint32_t kind = o.op == IR_LEA_RIP_RELOC ? o.r2 : o.r2 ? 255u : REL_SYM;
                r[o.r1 & 15u] = (mix(mix(0x5359u, kind), (uint32_t)o.imm) & 0x00003FFFFFFFFFC0ull) + (uint64_t)(int64_t)(int32_t)o.aux;
                return 0;
            }
            case IR_MOV_RI32: r[o.r1 & 15u] = (uint32_t)o.imm; return 0;
            case IR_ADD_RI64: case IR_SUB_RI64: {
                const uint64_t a = r[o.r1 & 15u];
                r[16] = mix(mix(a, o.imm), o.op);
                r[o.r1 & 15u] = o.op == IR_ADD_RI64 ? a + o.imm : a - o.imm;
                return 0;
            }
            case IR_LEA: if (!seg && !ir_has_idx(o)) { r[o.r1 & 15u] = r[o.r2 & 15u] + (uint64_t)(int64_t)(int32_t)(int64_t)o.imm; return 0; } break;
            default: break;
        }
        const O2Du d = o2_du(o);
        uint64_t h = mix(mix(o.op, o.imm), ((uint64_t)o.aux << 32) | ((uint32_t)o.r1 << 16) | ((uint32_t)o.r2 << 8) | o.flags);
        for (uint32_t x = 0; x < 31; x++) if ((d.use >> x) & 1u && x != RSP && x != RBP) h = mix(h, ((low >> x) & 1u) ? (uint32_t)r[x] : r[x]);
        for (uint32_t x = 0; x < 32; x++) if ((d.def >> x) & 1u && x != RSP && x != RBP) r[x] = (x >= 17u && float_result(o.op)) ? (uint32_t)mix(h, x + 100u) : mix(h, x + 100u);
        // what may write memory: everything outside the frame is new (the frame is only written by plain stores here)
        const bool call = (d.prop & O2P_CALL) != 0u;
        if (call && o.op == IR_CALL_SYM && F != nullptr && (F[i] & IRF_CALL_NOWRITE)) return 0;
        return (call || seg || o.op == IR_VEX || o.op == IR_REP_MOVSB || o.op == IR_REP_STOSB || o.op == IR_X87 || (ir_is_mem_op(o.op) && !(d.prop & O2P_PURE))) ? (h | 1u) : 0u;
    }
    bool same(const State& s, uint32_t need, uint32_t at) {
        uint32_t m = 0;
        for (uint32_t x = 0; x < 31; x++) if (((need >> x) & 1u) && ((((s.junk[1] & ~s.junk[0]) >> x) & 1u) ? (uint32_t)s.r[0][x] != (uint32_t)s.r[1][x] : s.r[0][x] != s.r[1][x])) m |= 1u << x;   // (bit 31 stands for two XMM registers)
        if (m) { bad_op = at; bad_regs = m; }
        return m == 0u;
    }
    // op i in both; false: a difference. go: where control may go on by a jump (n: nowhere)
    bool both(State& s, uint32_t i, uint32_t& go, bool& falls) {
        const O2Du d = o2_du(A[i]);
        const uint32_t nx = o2_pre(A[i], d, n).nx, t = nx & O2_NX_OUT;
        falls = !(nx & O2_NX_STOP) || A[i].op == IR_JTAB;      // (the entries of a jump table stand behind it, as jumps)
        go = (t && t != O2_NX_OUT) ? t - 1u : n;
        if ((nx || (d.prop & O2P_CALL)) && s.diff != 0) { bad_op = i; bad_regs = 0; return false; }
        const O2Du db = o2_du(B[i]);
        if (const uint32_t up = reads_upper(B[i], db) & s.junk[1] & ~s.junk[0]) { bad_op = i; bad_regs = up; return false; }
        const uint32_t low = s.junk[1] & ~s.junk[0];
        step_junk(s, 0, A[i], d); step_junk(s, 1, B[i], db);
        const uint64_t h = step(s, 0, A[i], i, low); step(s, 1, B[i], i, low);
        if (A[i].op == IR_MOVSS_XM && B[i].op != IR_MOVSS_XM) {      // a float loaded before, now taken from the register it was stored from (a call's result)
            const uint32_t x = xr(A[i].r1);
            if (s.r[0][x] != s.r[1][x]) { s.junk[1] |= 1u << x; s.junk[0] &= ~(1u << x); }
        }
        if (h) s.new_heap(h);
        if (go < n && !same(s, live[go], i)) return false;
        return !(falls && !(nx & O2_NX_STOP)) || same(s, live[i + 1], i);
    }
    // a side way: `steps` ops from op i on, every forward jump on it `deep` more times
    bool side(State& s, uint32_t i, uint32_t steps, uint32_t deep) {
        for (; i < n && steps > 0u; i++, steps--) {
            uint32_t go; bool falls;
            if (!both(s, i, go, falls)) return false;
            if (go < n && go > i && deep) { State b(&s); if (!side(b, go, steps, deep - 1)) return false; }
            if (!falls) return go < n && go > i ? side(s, go, steps - 1, deep) : true;
        }
        return true;
    }
    bool ok() {
        liveness();
        // back: a jump from further down leads here; fall: the op in front is reached and falls through to this one
        std::vector<uint8_t> back(n + 1, 0), fall(n + 1, 0), to(n + 1, 0);
        for (uint32_t i = 0; i < n; i++) { const uint32_t t = o2_pre(A[i], o2_du(A[i]), n).nx & O2_NX_OUT; if (t && t != O2_NX_OUT && t - 1 <= i) back[t - 1] = 1; }
        fall[0] = 1;
        for (uint32_t i = 0; i < n; i++) {
            if (!fall[i] && !to[i] && !back[i]) continue;      // (what removed code left behind)
            const uint32_t nx = o2_pre(A[i], o2_du(A[i]), n).nx, t = nx & O2_NX_OUT;
            if (!(nx & O2_NX_STOP) || A[i].op == IR_JTAB) fall[i + 1] = 1;
            if (t && t != O2_NX_OUT && t - 1 > i) to[t - 1] = 1;
        }
        std::vector<std::unique_ptr<State>> ctx(n + 1);
        std::unique_ptr<State> s(new State((uint64_t)1));
        for (uint32_t i = 0; i < n; i++) {
            if (!s) { if (ctx[i]) s = std::move(ctx[i]); else if (back[i]) s.reset(new State((uint64_t)i + 1)); else continue; }
            if (back[i]) { State f((uint64_t)i + 1000001); if (!side(f, i, 200u, 1u)) return false; }
            uint32_t go; bool falls;
            if (!both(*s, i, go, falls)) return false;
            if (go < n && go > i) {
                if (!fall[go] && !ctx[go]) ctx[go].reset(new State(*s));
                State b(s.get());
                if (!side(b, go, 100u, 0u)) return false;
            }
            if (!falls) s.reset();
        }
        return true;
    }
};
