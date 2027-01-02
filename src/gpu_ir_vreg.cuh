#pragma once
// ============================================================
// Registers for the whole function at once (GPUCC_VREGS, docs/vregs.md): the IR behind the loop stage is lifted into
// webs (definitions and uses connected by control flow) for the 16 general registers and for the frame slots alike,
// the webs are assigned to registers by looking at which registers are taken where, the result is checked, and only
// then written back. A function with something this stage does not know, or that needs more scratch than its share,
// or that fails the check, keeps the code it has.
//
// Everything here runs on SY::N "lanes" that divide the work (32 lanes of a warp, 32 warps of a block, or one host
// thread: tests/hip/vreg_host.cu). No result depends on the number or the speed of the lanes: union-find keeps the smallest
// node as representative, sums and ORs commute, and decisions are taken from reduced values by all lanes alike.
//
// Points: gap g lies in front of op g. A value written by op i and last read by op j occupies the gaps i+1 .. j.
//
// Variables: 0..15 the general registers (RSP and RBP are none), 16.. the frame slots.
//
// Frame slots. The code generator lets the locals of different scopes share bytes of the frame, so a variable is a place and
// a width, and variables may overlap. What has to stay in memory is decided web by web:
//   - Addresses are followed (vr_prov): RB = registers that may hold one made by an `lea`, AB = variables it may point to. An access through such a
//     register reads or writes the variables in AB there. When the address goes out of sight (into memory, to a call), they are
//     "escaped" from there to the IR_FRAME_KILL that ends their scope (EB): they count as read and written everywhere in between. Webs touched in
//     one of these ways stay in the frame. Blocks begin at scope ends, and AB and EB hold for whole blocks.
//   - An access of other bytes (floating point, odd offsets, a neighbour of another width): a store into bytes of a variable that is live behind it
//     keeps both in the frame, a load that is no variable's keeps what it reads there.
//   - A scope's code is contiguous and has a marker (IR_FRAME_KILL) at its entry and where its frame is given back. A jump across a marker, in
//     either direction, leaves or enters the scopes of the variables that marker covers: their content is indeterminate at the other end,
//     so neither the value nor the address is followed along that edge (K1, K2). Without this every `case` of an interpreter would meet all others
//     in the dispatch. (Jumps that were threaded cross what the jumps they replace crossed. Functions where a backward goto keeps an
//     object alive have a marker of their own that turns all this off.)
// Two variables that share bytes and are never live together do not notice each other.
//
// Node: one stretch of one variable inside one basic block. Web: the nodes connected by control flow, named by the smallest.
// ============================================================

#include "gpu_ir_atom.cuh"
__host__ __device__ __forceinline__ uint32_t vr_popc(uint32_t x) {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return (uint32_t)__popc(x);
#else
    return (uint32_t)__builtin_popcount(x);
#endif
}
__host__ __device__ __forceinline__ uint32_t vr_low(uint32_t x) { return vr_popc((x & (0u - x)) - 1u); }   // number of the lowest set bit

#define VR_RSORT    2048u      // words of the reduction scratch: one per lane, or 64 for each of 32 lanes that sort
#define VR_RAREA    64u        // and three areas that take turns (vr_area)
#define VR_RWORDS   (VR_RSORT + 3u * VR_RAREA)
#define VR_LONG     2048u      // functions from this length on may run in a block: room for VR_BLANES lanes, wherever they run
#define VR_BLANES   512u       // lanes of a block: 16 of each of its 32 warps (they mostly wait for memory)
template <class SY> struct VrLanes { static constexpr uint32_t N = 32u; };
// One lane: the same code on the host.
struct VrHostSync {
    __host__ __device__ void sync() {}
    __host__ __device__ bool any(bool x) { return x; }
    __host__ __device__ uint32_t or_all(uint32_t x) { return x; }
    __host__ __device__ uint32_t max_all(uint32_t x) { return x; }
};
template <> struct VrLanes<VrHostSync> { static constexpr uint32_t N = 1u; };
struct VrBlockSync : O2SyncBlock {};
template <> struct VrLanes<VrBlockSync> { static constexpr uint32_t N = VR_BLANES; };

#define VR_GP       (0xFFFFu & ~(O2_G(RSP) | O2_G(RBP)))
#define VR_MEM      0xFFu      // colour of a web that stays in its frame slot
#define VR_MAXSLOT  1000u
#define VR_MAXCELL  4096u
#define VR_BUCKETS  64u
// web flags (WF): bits 0-7 colour, 8 pinned to it (VR_MEM: has to stay in the frame), 16.. its variable
#if defined(VR_WHY)
static uint32_t vr_steps[8];
#define VR_COUNT_STEP(k) vr_steps[k]++
#else
#define VR_COUNT_STEP(k) ((void)0)
#endif
#define VR_PIN      0x100u
#define VR_FIRST    0x2000u  // found no register in the attempt before
#define VR_IDLE     0x1000u  // could not go where its copies want it, and none of their other webs has moved since
#define VR_EDGE     0x800u   // one node, but it reaches to the gap in front of the next block
#define VR_SAVE     0x200u   // its register is overwritten along the way: loaded again behind those ops, and stored in front of them ...
#define VR_STAYS    0x4000u  // a load of some slot reads its register (vr_near), so it keeps that one
#define VR_SHARED   0x8000u  // pinned by vr_share
#define VR_SAVEDEF  0x400u   // ... or stored where it is written, if that is less often
// How a function left the stage (statistics, GPUCC_VREGS_STAT)
enum { VR_OK = 0, VR_NOTHING, VR_BIGM, VR_OPS, VR_JUMP, VR_ROOM, VR_LIVE, VR_WALK, VR_CHECK, VR_NREASON };

#define VR_KEEP      0x1u    // mode bits (testing): start from the registers the code has; 0 = from nothing, which is better (docs/vregs.md)
#define VR_NOCLAIM   0x2u    // no callee-saved register the function does not save yet
#define VR_NOCOAL    0x4u    // no recolouring for copies
#define VR_NOSAVE    0x10u   // no register that has to be saved around calls
#define VR_NODISP    0x20u   // no web goes to memory to make room for another
#define VR_NOHALF    0x40u   // arms of an `if` run as often as the code around them   (0x80: see s_vregs in arch_d.cu)
#define VR_LAZY      0x200u  // callee-saved registers are saved where they are needed instead of at the entry (on: VR_BASE_MODE; docs/vregs.md)
#define VR_PAID      0x10000u // the callee-saved registers that the stages in front gave away count as saved already (testing; GPUCC_VREGS=0x20001)
#define VR_FACTS     0x400u  // the front-end facts go along with the ops (stages that read them come behind this one)
#define VR_SPLIT     0x800u  // a slot is in memory only in the blocks that need it there, not wherever its web goes (vr_split)
#define VR_SHARE     0x1000000u  // a slot may have the register of the parameter or result it is a copy of, while both are in use (vr_share)
#define VR_SPARE     0x2000000u  // a function with loops saves two registers more, for the loop stages behind this one; what they leave is trimmed (O2B_CSR_TRIM)
#define VR_SINK      0x4000000u  // stores into slots go behind the last read of their register (vr_sink)
#define VR_LATE      0x8000000u  // a value loaded through a pointer and used inside one block takes, of equally good registers, the one that is written again last: what it leaves can be used again
#define VR_FAINT     0x10000000u // copies that only feed each other go first (vr_faint)
#define VR_REPACK    0x20000000u // several short values move aside for a slot
#define VR_REPACK_MAX 8000u
#define VR_NEAR      0x40000000u // loads of a slot that stayed in memory read a register that still has the value (vr_near)
#define VR_BFREQ     0x20000u    // frequencies from the graph of the blocks (vr_bfreq)
#define VR_MEAS      0x80000000u // -fprofile-use: VR_BFREQ in functions whose jumps carry measured odds (VR_MEAS2: and VR_STEP, VR_ISLES, VR_ADDR)
#define VR_MEAS2     0x80u
#define VR_STEP      0x40000u    // `lea r,[p+4]` and the like: r should be p (a quarter of a copy)
#define VR_ISLES     0x80000u    // a callee-saved register may be saved and loaded several times on one way through the function, if that is less often
#define VR_ADDR      0x100000u   // the address of a local is made where it is used, not kept in a register or a slot (vr_addrs)
#define VR_KNOWN     0x100u      // a value saved around calls is stored only where its place in memory does not have it yet (vr_known)
#define VR_NOPOST    0x8u    // no copy propagation and dead code removal behind the stage (testing)
#define VR_BASE_MODE 0x481E0300     // on by default: VR_LAZY (GPUCC_VREGS=0x401 turns it off), VR_KNOWN (0x201), VR_BFREQ (0x40001), VR_STEP (0x80001), VR_ISLES (0x100001), VR_ADDR (0x200001), VR_NEAR (0x80000001), VR_LATE (0x10000001) (the gate reads the number for the host tool)
#define VR_EARLY_MODE 0x7F000C00    // what GPUCC_VREG_EARLY turns on (the gate reads the number for the host tool)
static_assert(VR_EARLY_MODE == (VR_FACTS | VR_SPLIT | VR_SHARE | VR_SPARE | VR_SINK | VR_LATE | VR_FAINT | VR_REPACK | VR_NEAR), "VR_EARLY_MODE");
static_assert(VR_BASE_MODE == (VR_LAZY | VR_KNOWN | VR_BFREQ | VR_STEP | VR_ISLES | VR_ADDR | VR_NEAR | VR_LATE), "VR_BASE_MODE");

// -DVR_TIME: clock at the ends of the phases of the longest function (printed with GPUCC_VREGS_STAT)
#if defined(VR_TIME) && (defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__))
#define VR_LAP(k) do { if (lane == 0u && s.clk) s.clk[k] = (uint32_t)wall_clock64(); } while (0)
#else
#define VR_LAP(k) ((void)0)
#endif
struct VrS {
    uint32_t* clk;
    uint32_t* A; uint32_t cap, top;
    IrOp* Q; uint32_t m, n, B, NS, WV, NN, ncell;
    uint32_t *FQ, *BI, *BS, *S1, *S2, *CT, *SD, *USE, *DEF, *LIN, *INB, *INT, *OB, *CS, *R;
    uint32_t *R0, *EB, *AB, *TC, *KM, *K1, *K2; uint32_t nmark; bool anyaddr; uint32_t frame0; bool kills;
    uint32_t *DW, *HM, *MK; uint32_t id0, turn;
    uint32_t *TL, *TN, *TX; uint32_t ntr;      // VR_SPLIT: loads and stores where a slot changes between memory and register (vr_split)
    uint32_t *VT, *TI, *TO, *TD;    // VR_SPLIT: address in a slot nothing else reaches: the `lea` it came from + 1, VR_VMANY, 0 none; slots that hold one at a block's start / end
    uint32_t *NR;              // VR_NEAR: the register + 1 a load reads instead of its slot
    uint32_t *FW;              // VR_FACTS: fact word of each op
    uint32_t *LZ; uint32_t lazy, lhome;     // callee-saved registers saved where they are needed (bits as in used_callee_mask), what to insert, their first home
    uint32_t nhome, frame;
    uint32_t *NP, *NV, *WEB, *LST, *LSB, *WT, *WF, *REC, *BZ, *OWN, *ADJ, *ADB, *ORD;
    uint32_t cl, nweb, nw, saved, saved0, nadj, mode;
    uint32_t c0, c1, b0, b1;      // this lane's ops and blocks
    uint32_t *KN;              // VR_KNOWN: registers that op i need not store
    __host__ __device__ __forceinline__ uint32_t* get(uint32_t w) { uint32_t* p = A + top; top += (w + 3u) & ~3u; return p; }
    __host__ __device__ __forceinline__ bool full() const { return top > cap; }
};

// What an op does with the variables. f: VR_U1 .. ; fu / fd: registers it uses / writes without naming them in a field.
#define VR_U1 1u
#define VR_U2 2u
#define VR_D1 4u
#define VR_D2 8u
#define VR_UI 16u
#define VR_SAME 32u      // `xor r,r`: both fields name the register that is written
struct VrOp { uint32_t f, fu, fd, slot, st; };   // slot: number + 1, st: it is written

// The third register of an op: the index of its address, or in vector code the index or the register a vector is made from.
__host__ __device__ __forceinline__ uint8_t vr_idx(const IrOp& o) { return o.op == IR_VEX ? (uint8_t)VX_AUX_S2(o.aux) : (uint8_t)(o.aux & 15u); }
__host__ __device__ __forceinline__ void vr_set_idx(IrOp& o, uint8_t x) { o.aux = o.op == IR_VEX ? ((o.aux & ~(15u << 24)) | ((uint32_t)x << 24)) : ((o.aux & ~15u) | x); }
__host__ __device__ inline uint32_t vr_acc(uint8_t op, bool& st) {   // log2 of the width of a plain load / store + 1, 0 = not one
    st = false;
    switch (op) {
        case IR_MOV_RM64: return 4u;
        case IR_MOV_RM32: case IR_MOVSXD_RM: return 3u;
        case IR_MOVSX_RM16: case IR_MOVZX_RM16: return 2u;
        case IR_MOVSX_RM8: case IR_MOVZX_RM8: return 1u;
        case IR_MOV_MR64: st = true; return 4u;
        case IR_MOV_MR32: st = true; return 3u;
        case IR_MOV_MR16: st = true; return 2u;
        case IR_MOV_MR8: st = true; return 1u;
        default: return 0u;
    }
}
__host__ __device__ inline uint32_t vr_slot_of(const VrS& s, const IrOp& o, bool& st) {
    const uint32_t w = vr_acc(o.op, st);
    if (w == 0u || (st ? o.r1 : o.r2) != RBP || (o.flags & 0x30u) || ir_has_idx(o)) return 0u;
    const int32_t d = (int32_t)(int64_t)o.imm;
    if (d >= 0 || (d & 3)) return 0u;
    const uint32_t k = (uint32_t)(-d - 4) >> 2;
    return (k < s.ncell) ? s.CT[4u * k + w - 1u] : 0u;
}
// Calls fn(v, whole) for every variable (v: its number from 16) that shares bytes with [lo, hi) of the frame.
template <class FN>
__host__ __device__ __forceinline__ void vr_overlap(const VrS& s, int64_t lo, int64_t hi, FN fn) {
    if (hi > 0) hi = 0;
    for (int64_t c = (lo & ~3ll) - 4; c < hi; c += 4) {
        const int64_t k = (-c - 4) >> 2;
        if (k < 0 || k >= (int64_t)s.ncell) continue;
        for (uint32_t w = 0; w < 4u; w++) {
            const uint32_t v = s.CT[4u * (uint32_t)k + w];
            bool seen = v == 0u;
            for (uint32_t u = 0; u < w; u++) if (s.CT[4u * (uint32_t)k + u] == v) seen = true;
            if (seen) continue;
            const int64_t e = c + (1 << (s.SD[v - 1u] & 7u));
            if (e > lo) fn(15u + v, c >= lo && e <= hi);
        }
    }
}
// The bytes of the frame op o reads or writes directly (lo = 0: none). st: it is a store.
__host__ __device__ inline void vr_bytes(const IrOp& o, int64_t& lo, int64_t& hi, bool& st) {
    lo = hi = 0; st = false;
    if (o.op == IR_VEX) {
        const int32_t d = (int32_t)(int64_t)o.imm;
        if (!(o.aux & VX_MEM) || o.r2 != RBP || d >= 0) return;
        st = (o.aux & VX_STORE) != 0u; lo = d; hi = (int64_t)d + vec_mem_bytes(o.aux);
        return;
    }
    if (!ir_is_mem_op(o.op) || o.op == IR_LEA_IDX) return;
    const uint32_t w = vr_acc(o.op, st);
    if (o.op == IR_MOVSD_MX || o.op == IR_MOVSS_MX) st = true;
    if ((st ? o.r1 : o.r2) != RBP) return;
    const int32_t d = (int32_t)(int64_t)o.imm;
    if (d >= 0) return;
    lo = d; hi = (int64_t)d + (w ? (1 << (w - 1u)) : (o.op == IR_MOVSS_MX || o.op == IR_MOVSS_XM) ? 4 : 8);
}
// The object whose address op o takes (lo = 0: none), or a volatile one.
__host__ __device__ inline void vr_addr(const IrOp& o, int64_t& lo, int64_t& hi) {
    lo = hi = 0;
    if (o.op == IR_LEA && o.r2 == RBP) { int32_t cd; uint32_t cs; o2_lea_cover(o, cd, cs); if (cs) { lo = cd; hi = (int64_t)cd + (int64_t)cs; } }
    else if (o.op == IR_FRAME_KILL && o.r1 == 2u) { lo = (int64_t)(int32_t)(int64_t)o.imm; hi = lo + (int64_t)o.aux; }
    if (lo >= 0) lo = 0;
}
// Does the end of a scope, op o, end variable v? (Not the slots of hoisted values, which lie below all others and live on.)
__host__ __device__ __forceinline__ bool vr_kills(const VrS& s, const IrOp& o, uint32_t v) {
    const int32_t d = -(int32_t)((s.SD[v - 16u] >> 3) * 4u) - 4, w = 1 << (s.SD[v - 16u] & 7u);
    return d + w <= (int32_t)(int64_t)o.imm && d >= -(int32_t)s.frame0 && (o.r1 != 3u || d >= -(int32_t)o.aux);
}
__host__ __device__ inline bool vr_decode(const VrS& s, const IrOp& o, VrOp& d) {
    d = VrOp{0u, 0u, 0u, 0u, 0u};
    if (o.op == IR_FRAME_KILL) return true;
    const O2Dsc t = O2_DSC.e[o.op];
    if (t.w & O2D_SLOW) {
        switch (o.op) {
            case IR_RET: d.fu = ((o.aux & O2_FLAGS) ? o.aux : (O2_G(RAX) | O2_G(RDX))) & VR_GP & ~O2_CALLEE_SAVED; return true;
            case IR_CALL_R64: if (o.r1 == RSP || o.r1 == RBP) return false; d.f = VR_U1;   // fall through
            case IR_CALL_SYM:
                d.fu = ((o.aux & O2_FLAGS) ? o.aux : (O2_ARG_REGS | O2_G(RAX))) & VR_GP;
                d.fd = O2_CALLER_SAVED & VR_GP; return true;
            case IR_VEX: {
                const VecDu v = vec_du(o.r1, o.r2, o.aux);
                const uint32_t fm = VX_FORM(vec_insn_info(VX_AUX_INSN(o.aux)));
                if (fm >= VF_FLG) { d.fu = v.guse & VR_GP; d.fd = v.gdef & VR_GP; return true; }      // (registers no field names)
                if (fm >= VF_GGG) {
                    if (!(v.gdef & VR_GP) || (v.guse & ~VR_GP)) return false;
                    d.f |= VR_D1 | VR_UI | (fm == VF_GGG ? VR_U2 : fm == VF_GDG ? VR_U1 : 0u); return true;
                }
                if (v.gdef) { if (!(v.gdef & VR_GP)) return false; d.f |= VR_D1; }
                if (o.aux & VX_MEM) { if (o.r2 != RSP && o.r2 != RBP) d.f |= VR_U2; if (o.aux & VX_IDX) { if (!((VR_GP >> vr_idx(o)) & 1u)) return false; d.f |= VR_UI; } }
                else if (v.guse) { if (!(v.guse & VR_GP)) return false; d.f |= VR_UI; }
                return true;
            }
            case IR_INLINE_ASM: case IR_RAW_BYTES: case IR_ASM_BARRIER: if (!ir_asm_known(o)) return false;   // fall through
            case IR_X87: { const O2Du u = o2_du_ref(o); d.fu = u.use & VR_GP; d.fd = u.def & VR_GP; return true; }
            default: return false;
        }
    }
    if (o.op == IR_LEAVE || o.op == IR_PROLOGUE_SUB_RSP) return true;
    if (o.op > IR_UD2_P32 && o.op != IR_P32_DEC && o.op != IR_P32_ENC && o.op != IR_SQRTSD && o.op != IR_SQRTSS) return false;   // made by later stages
    const uint32_t w = t.w;
    if ((w & O2D_EQZ) && o.r1 == o.r2) d.f = ((w & O2D_DG1) ? (VR_D1 | VR_SAME) : 0u);
    else d.f = ((w & O2D_UG1) ? VR_U1 : 0u) | ((w & O2D_UG2) ? VR_U2 : 0u) | ((w & O2D_DG1) ? VR_D1 : 0u) | ((w & O2D_DG2) ? VR_D2 : 0u);
    if (o.r1 == RSP || o.r1 == RBP) d.f &= ~(VR_U1 | VR_D1 | VR_SAME);
    if (o.r2 == RSP || o.r2 == RBP) d.f &= ~(VR_U2 | VR_D2);
    if (ir_has_idx(o)) { const uint8_t x = vr_idx(o); if (x != RSP && x != RBP) d.f |= VR_UI; }
    d.fu = t.fuse & VR_GP; d.fd = t.fdef & VR_GP;
    bool st;
    d.slot = vr_slot_of(s, o, st); d.st = st ? 1u : 0u;
    return true;
}

// Prefix sum over the lanes of x; total in `all`.
template <class SY>
__host__ __device__ inline uint32_t vr_scan(SY& sy, VrS& s, uint32_t lane, uint32_t x, uint32_t& all) {
    const uint32_t N = VrLanes<SY>::N;
    s.R[lane] = x;
    sy.sync();
    uint32_t b = 0u, t = 0u;
    for (uint32_t l = 0; l < N; l++) { if (l == lane) b = t; t += s.R[l]; }
    all = t;
    sy.sync();
    return b;
}

// ---- the variables in the frame: every place and width that some op loads or stores directly ----
template <class SY>
__host__ __device__ __noinline__ bool vr_slots(SY& sy, VrS& s, uint32_t lane, const IrOp* ops, uint32_t c_s, uint32_t c_e) {
    const uint32_t N = VrLanes<SY>::N;
    uint32_t my_fr = 0u;
    for (uint32_t i = c_s; i < c_e; i++) if (ops[i].op == IR_PROLOGUE_SUB_RSP) my_fr = (uint32_t)ops[i].imm + 1u;
    const uint32_t fr = sy.max_all(my_fr);
    s.frame = fr ? fr - 1u : 0u;
    s.NS = 0u; s.ncell = 0u; s.CT = s.A; s.kills = false;
    if (fr <= 1u) return true;
    s.ncell = (fr >> 2) + 1u;
    if (s.ncell > VR_MAXCELL) s.ncell = VR_MAXCELL;
    s.CT = s.get(4u * s.ncell); s.SD = s.get(VR_MAXSLOT); s.R0 = s.get((s.ncell >> 5) + 1u);
    if (s.full()) { s.ncell = 0u; s.top = (uint32_t)(s.CT - s.A); return true; }     // (a large frame in a short function: registers only)
    for (uint32_t k = lane; k < 4u * s.ncell; k += N) s.CT[k] = 0u;
    sy.sync();
    // (cells with other accesses: bit 2 of their first word)
    auto odd = [&](int64_t lo, int64_t hi) { if (hi > 0) hi = 0; for (int64_t c = lo & ~3ll; c < hi; c += 4) { const int64_t k = (-c - 4) >> 2; if (k < (int64_t)s.ncell) vr_or(&s.CT[4u * (uint32_t)k], 4u); } };
    uint32_t bad = 0u;     // 1: some address reaches everything; 2: the markers of scopes do not hold
    for (uint32_t i = c_s; i < c_e; i++) {
        const IrOp o = ops[i];
        if (o.op == IR_NOP) continue;
        if (o.op == IR_FRAME_KILL) { if (o.r1 == 1u) bad |= 2u; continue; }
        if (ir_is_mem_op(o.op)) {
            bool st; const uint32_t w = vr_acc(o.op, st);
            const bool sx = (o.op == IR_MOVSD_MX || o.op == IR_MOVSS_MX);
            if ((ir_has_idx(o) && vr_idx(o) == RBP) || (st && o.r2 == RBP)) { bad |= 1u; continue; }
            if (((st || sx) ? o.r1 : o.r2) != RBP) continue;
            if (ir_has_idx(o) || (o.flags & 0x30u) || o.op == IR_LEA_IDX) { bad |= 1u; continue; }
            const int32_t d = (int32_t)(int64_t)o.imm;
            if (d >= 0) continue;
            if (!w || (d & 3)) { odd(d, (int64_t)d + (w ? (1 << (w - 1u)) : 8)); continue; }
            const uint32_t k = (uint32_t)(-d - 4) >> 2;
            if (w == 4u && k == 0u) { bad |= 1u; continue; }       // reaches into the saved RBP
            if (k < s.ncell) vr_or(&s.CT[4u * k + w - 1u], st ? 2u : 1u);
        } else if (o.op == IR_VEX) {
            const uint32_t us = vec_du(o.r1, o.r2, o.aux).guse | vec_du(o.r1, o.r2, o.aux).gdef;
            if (!(us & O2_G(RBP))) continue;
            if (!(o.aux & VX_MEM) || (o.aux & VX_IDX) || o.r2 != RBP) { bad |= 1u; continue; }
            int64_t l, h; bool t2; vr_bytes(o, l, h, t2);
            if (l) odd(l, h);
        } else if (o.op == IR_LEA && o.r2 == RBP) {
            int32_t cd; uint32_t cs; o2_lea_cover(o, cd, cs);
            if (cs == 0u && (int32_t)(int64_t)o.imm < 0) bad |= 1u;
            if (cs) odd(cd, (int64_t)cd + (int64_t)cs);
        } else {
            if (o.op == IR_RET || o.op == IR_LEAVE || o.op == IR_PROLOGUE_SUB_RSP || o.op == IR_CALL_SYM) continue;
            if (i < 2u && ((o.op == IR_PUSH && o.r1 == RBP) || (o.op == IR_MOV_RR64 && o.r1 == RBP && o.r2 == RSP))) continue;
            const O2Du du = o2_du(o);
            if (o.op == IR_CALL_R64 ? (o.r1 == RBP) : (((du.use | du.def) & O2_G(RBP)) != 0u)) bad |= 1u;
        }
    }
    bad = sy.or_all(bad);
    if (bad & 1u) { s.ncell = 0u; return true; }
    s.kills = !(bad & 2u);
    // At one place, loads of up to L bytes and stores of L bytes or more (L: the widest load) are one variable of L bytes: nobody reads
    // through it what a wider store puts behind it, unless there are accesses of some other kind: then L is the widest access. A narrower
    // store is a variable of its own, which overlaps.
    const uint32_t nk = s.ncell, ck = (nk + N - 1u) / N, k0 = lane * ck < nk ? lane * ck : nk, k1 = k0 + ck < nk ? k0 + ck : nk;
    for (uint32_t q = lane; q <= (nk >> 5); q += N) s.R0[q] = 0u;
    sy.sync();
    for (uint32_t k = k0; k < k1; k++) if (s.CT[4u * k] & 4u) vr_or(&s.R0[k >> 5], 1u << (k & 31u));
    sy.sync();
    uint32_t cnt = 0u;
    for (uint32_t k = k0; k < k1; k++) {
        uint32_t* const c = s.CT + 4u * k;
        uint32_t ld = 0u, st = 0u;
        for (uint32_t w = 0; w < 4u; w++) { ld |= (c[w] & 1u) << w; st |= ((c[w] >> 1) & 1u) << w; }
        if (!(ld | st)) { c[0] = 0u; continue; }
        const bool od = ((s.R0[k >> 5] >> (k & 31u)) & 1u) != 0u || (k > 0u && ((s.R0[(k - 1u) >> 5] >> ((k - 1u) & 31u)) & 1u) != 0u);
        uint32_t L = ld ? 0u : vr_low(st);
        if (ld) while (ld >> (L + 1u)) L++;
        if (od) { L = 0u; while ((ld | st) >> (L + 1u)) L++; }
        for (uint32_t w = 0; w < 4u; w++) c[w] = (w < L && ((st >> w) & 1u)) ? (8u | w) : (((ld | st) >> w) & 1u) ? (4u | L) : 0u;
        // (a narrow load where there is a narrow store as well belongs to that one)
        cnt += 1u + vr_popc(st & ((1u << L) - 1u));
    }
    uint32_t all, r = vr_scan(sy, s, lane, cnt, all);
    if (all > VR_MAXSLOT) { s.ncell = 0u; s.kills = false; return true; }
    for (uint32_t k = k0; k < k1; k++) {
        uint32_t* const c = s.CT + 4u * k;
        uint32_t wide = 0u;
        for (uint32_t w = 0; w < 4u; w++) {
            if (!c[w]) continue;
            if (c[w] & 4u) { if (!wide) { s.SD[r] = (k << 3) | (c[w] & 3u); wide = ++r; } c[w] = wide; }
            else { s.SD[r] = (k << 3) | w; c[w] = ++r; }
        }
    }
    s.NS = all;
    sy.sync();
    return true;
}

#define VR_ENDS(o) ((o).r1 == 0u || (o).r1 == 3u)      // (3: a block of a function that is taken in, with the lowest byte in aux)
#define VR_LIVE_OP(o) ((o).op != IR_NOP && ((o).op != IR_FRAME_KILL || (s.NS && ((o).r1 == 2u || (VR_ENDS(o) && s.kills)))))
// ---- the live ops, moved together; branch targets; basic blocks. POS: one word per op of the function. ----
template <class SY>
__host__ __device__ __noinline__ uint32_t vr_compact(SY& sy, VrS& s, uint32_t lane, const IrOp* ops, const uint32_t* F, uint32_t* POS, uint32_t c_s, uint32_t c_e) {
    const uint32_t N = VrLanes<SY>::N;
    uint32_t cnt = 0u;
    for (uint32_t i = c_s; i < c_e; i++) if (VR_LIVE_OP(ops[i])) cnt++;
    uint32_t r = vr_scan(sy, s, lane, cnt, s.m);
    if (s.m < 4u) return VR_NOTHING;
    if (s.m > 65000u) return VR_BIGM;
    s.Q = (IrOp*)(void*)s.get(4u * s.m); s.FQ = s.get(s.m + 1u); s.BI = s.get(s.m + 1u);
    s.FW = (F && (s.mode & VR_FACTS)) ? s.get(s.m) : nullptr;
    if (s.full()) return VR_ROOM;
    const uint32_t j0 = r;
    for (uint32_t i = c_s; i < c_e; i++) {
        POS[i] = r;
        if (VR_LIVE_OP(ops[i])) { s.Q[r] = ops[i]; s.FQ[r] = F ? F[i] : 0u; if (s.FW) s.FW[r] = F[i]; r++; }
    }
    // (each lane that has ops needs a word per slot for the walk: with very many slots fewer lanes have any)
    s.cl = s.n >= VR_LONG ? VR_BLANES : 32u;
    if (s.NS && s.cl * s.NS > s.cap / 6u) { s.cl = s.cap / 6u / s.NS; if (s.cl < 32u) s.cl = 32u; }
    const uint32_t K = N < s.cl ? N : s.cl, ch = ((s.m + K - 1u) / K < 16u && N > 1u) ? 16u : (s.m + K - 1u) / K;
    s.c0 = (lane * ch < s.m) ? lane * ch : s.m; s.c1 = (s.c0 + ch < s.m) ? s.c0 + ch : s.m;
    for (uint32_t i = s.c0; i < s.c1; i++) s.BI[i] = (i == 0u) ? 1u : 0u;
    sy.sync();
    uint32_t bad = 0u;
    for (uint32_t j = j0; j < r; j++) {
        IrOp o = s.Q[j];
        VrOp d;
        if (!vr_decode(s, o, d)) bad |= 1u;
        const uint32_t pr = o2_du(o).prop;
        if (o.op == IR_JMP || o.op == IR_JCC) {
            const uint32_t t = (uint32_t)o.imm;
            if (t >= s.n || (o.flags & 0x30u)) { bad |= 2u; continue; }
            const uint32_t u = POS[t];
            if (u >= s.m) { bad |= 2u; continue; }
            if (!(o.op == IR_JCC && o.r1 == IR_CC_JTAB)) o.aux = (o.aux == (IR_COLD_MAGIC | t)) ? (IR_COLD_MAGIC | u) : 0u;
            o.imm = u;
            s.Q[j] = o;
            vr_or(&s.BI[u], 1u);
        }
        if (s.NS && j > 0u) if (o.op == IR_FRAME_KILL) vr_or(&s.BI[j], 1u);
        if ((pr & (O2P_STOP | O2P_BRANCH)) && j + 1u < s.m) vr_or(&s.BI[j + 1u], 1u);
    }
    bad = sy.or_all(bad);
    if (bad) return (bad & 1u) ? VR_OPS : VR_JUMP;
    cnt = 0u;
    for (uint32_t i = s.c0; i < s.c1; i++) cnt += s.BI[i];
    r = vr_scan(sy, s, lane, cnt, s.B);
    s.b0 = r; s.b1 = r + cnt;
    s.BS = s.get(s.B + 1u); s.S1 = s.get(s.B); s.S2 = s.get(s.B);
    if (s.full()) return VR_ROOM;
    for (uint32_t i = s.c0; i < s.c1; i++) { if (s.BI[i]) s.BS[r++] = i; s.BI[i] = r - 1u; }
    if (lane == 0u) s.BS[s.B] = s.m;
    sy.sync();
    for (uint32_t b = s.b0; b < s.b1; b++) {
        const IrOp o = s.Q[s.BS[b + 1u] - 1u];
        const uint32_t pr = o2_du(o).prop;
        s.S1[b] = (!(pr & O2P_STOP) && b + 1u < s.B) ? b + 1u : s.B;
        s.S2[b] = (o.op == IR_JMP || o.op == IR_JCC) ? s.BI[(uint32_t)o.imm] : s.B;
    }
    sy.sync();
    return VR_OK;
}

// Does the function return right behind op t?
__host__ __device__ inline bool vr_exits(const VrS& s, uint32_t t) {
    for (uint32_t k = 0; k < 8u && t < s.m; k++, t++) {
        const IrOp o = s.Q[t];
        if (o.op == IR_RET || o.op == IR_LEAVE) return true;
        if (o.op == IR_JMP) { if ((uint32_t)o.imm <= t) return false; t = (uint32_t)o.imm - 1u; continue; }
        if (o.op == IR_JCC || o.op == IR_JTAB || o.op == IR_CALL_SYM || o.op == IR_CALL_R64) return false;
    }
    return false;
}
#define VR_W(f) (f)
#define VR_ENTRY_W 1024u
// Less than one call of itself for each start of a function (a.PV: how many stand in each block): the arms that lead to them become less likely until that holds.
// An arm is the run of blocks that nothing in front of it or behind it leads into.
__host__ __device__ __noinline__ void vr_self(const VrS& s, const OboA& a, uint32_t* W, uint32_t* X) {
    for (uint32_t it = 0u; it < 8u; it++) {
        uint64_t sum = 0u;
        for (uint32_t b = 0u; b < a.nb; b++) sum += (uint64_t)X[b] * a.PV[b];
        if (sum <= 65536u + 8192u) return;
        bool any = false;
        for (uint32_t b = 0u; b < a.nb; b++) {
            if (!(a.FT[b] & OBO_JCC) || a.TG[b] <= b) continue;
            uint32_t has[2];
            for (uint32_t h = 0u; h < 2u; h++) {
                const uint32_t x = h ? a.TG[b] : a.next(b); has[h] = 0u;
                if (x >= a.nb || a.NP[x] != 1u) continue;
                uint32_t e = x;
                do { has[h] |= a.PV[e]; e++; } while (!has[h] && e < a.nb && e < x + 256u && a.MP[e] >= x && a.MP[e] < e);
            }
            if ((has[0] != 0u) == (has[1] != 0u)) continue;
            const uint32_t u = a.UF[b], p = has[1] ? u : 4096u - u, q = p * 3u / 4u;
            a.UF[b] = has[1] ? q : 4096u - q; any = true;
        }
        if (!any) return;
        obo_freq(s.Q, a, W, X, 0u, a.PV);
    }
}
// ---- how often every op runs, as a number: VR_ENTRY_W where the function begins ----
// The guesses of the stage for the order of the blocks (gpu_ir_blockorder.cuh: obo_graph, obo_odds), in integers, so that host and GPU agree.
// Returns false if there is no room; then vr_freq does it. The weights of a web are sums of 32 bits: no op may weigh more than 2^31 / m.
template <class SY>
__host__ __device__ __noinline__ bool vr_bfreq(SY& sy, VrS& s, uint32_t lane) {
    const uint32_t top0 = s.top, m = s.m;
    uint32_t* const L = s.get(m + 1u);
    if (s.full()) { s.top = top0; return false; }
    for (uint32_t i = s.c0; i < s.c1; i++) L[i] = 0u;
    sy.sync();
    // (blocks of their own: this stage also begins one at every marker of a scope and for every entry of a jump table)
    for (uint32_t i = s.c0; i < s.c1; i++) {
        const IrOp o = s.Q[i];
        if (i == 0u) vr_or(&L[0], 1u);
        if (o.op == IR_JMP || o.op == IR_JCC) vr_or(&L[(uint32_t)o.imm], 1u);
        if (i + 1u < m && ((o.op == IR_JCC && !(obo_entry(o) && obo_entry(s.Q[i + 1u]))) || (o.op != IR_JTAB && o.op != IR_JCC && (o2_du(o).prop & O2P_STOP)))) vr_or(&L[i + 1u], 1u);
    }
    sy.sync();
    uint32_t cnt = 0u, nb;
    for (uint32_t i = s.c0; i < s.c1; i++) cnt += L[i];
    uint32_t r = vr_scan(sy, s, lane, cnt, nb);
    for (uint32_t i = s.c0; i < s.c1; i++) { r += L[i]; L[i] = r - 1u; }
    OboA a; const uint32_t h = nb + 1u;
    a.nb = nb; a.n = m; a.moved = 0u; a.BN = L; a.PR = nullptr; a.FR = nullptr; a.LK = nullptr; a.HD = nullptr;
    uint32_t** const all[] = {&a.EN, &a.ST, &a.TO, &a.TG, &a.ORD, &a.NX, &a.CN, &a.MP, &a.NP, &a.FT, &a.DP, &a.LE, &a.UF, &a.PV};
    for (uint32_t k = 0u; k < 14u; k++) *all[k] = s.get(h);
    uint32_t *const W = s.get(2u * h), *const X = s.get(h);
    if (s.full()) { sy.sync(); s.top = top0; return false; }
    sy.sync();
    obo_graph(sy, lane, s.Q, m, s.c0, s.c1, L, a, true);
    const uint32_t lanes = VrLanes<SY>::N;
    // An interpreter with a dispatch behind every handler (goto *tab[i]) jumps back from all of them to all of them. Each handler would be the head of a loop around
    // the ones behind it, dozens deep: all these jumps are one loop.
    uint32_t lo = 0u, hi = 0u;                                  // (~ of the first target, the block behind the last table)
    for (uint32_t i = s.c0; i < s.c1; i++) {
        const IrOp o = s.Q[i];
        if (obo_entry(o) && L[(uint32_t)o.imm] <= L[i]) { if (~L[(uint32_t)o.imm] > lo) lo = ~L[(uint32_t)o.imm]; if (L[i] + 1u > hi) hi = L[i] + 1u; }
    }
    lo = sy.max_all(lo); hi = sy.max_all(hi);
    if (hi) {
        for (uint32_t b = lane; b < nb; b += lanes) { a.LE[b] = 0u; a.DP[b] = 0u; }
        sy.sync();
        for (uint32_t i = s.c0; i < s.c1; i++) { const IrOp o = s.Q[i]; if ((o.op == IR_JMP || o.op == IR_JCC) && !obo_entry(o) && L[(uint32_t)o.imm] <= L[i]) vr_max(&a.LE[L[(uint32_t)o.imm]], L[i] + 1u); }
        if (lane == 0u) vr_max(&a.LE[~lo], hi);
        sy.sync();
        for (uint32_t b = lane; b < nb; b += lanes) if (a.LE[b]) { vr_add(&a.DP[b], 1u); if (a.LE[b] < nb) vr_add(&a.DP[a.LE[b]], ~0u); }
        sy.sync();
        if (lane == 0u) { uint32_t d = 0u; for (uint32_t b = 0u; b < nb; b++) { d += a.DP[b]; a.DP[b] = d; } }
        sy.sync();
    }
    // calls of the function itself: each start of it makes less than one of them on average, or it would never end. CN (the ops of a block, not needed any more): how many are in block b
    uint32_t self = 0u;
    for (uint32_t b = lane; b < nb; b += lanes) a.PV[b] = 0u;
    sy.sync();
    if (!(s.mode & VR_MEAS)) for (uint32_t i = s.c0; i < s.c1; i++) if (s.Q[i].op == IR_CALL_SYM && s.Q[i].r1 == IR_CALL_SELF) { vr_add(&a.PV[L[i]], 1u); self = 1u; }
    self = sy.max_all(self);
    for (uint32_t b = lane; b < nb; b += lanes) {
        int z = 0;
        if (a.FT[b] & OBO_JCC) {
            const bool meas = s.Q[a.TO[b]].r2 != 0u;            // (-fprofile-use: counted, not guessed)
            z = obo_odds(s.Q, a, b);
            if (z != OBO_BACK && !meas) {
                z /= 2;
                const uint32_t t = a.TG[b], f = a.next(b);      // (a way out is the rare case)
                if (t < nb && f < nb) { const bool xt = vr_exits(s, a.ST[t]), xf = vr_exits(s, a.ST[f]); if (xt != xf) z += xt ? -16 : 16; }
            }
        }
        a.UF[b] = obo_p12(z);
    }
    sy.sync();
    if (lane == 0u) { obo_freq(s.Q, a, W, X, (s.mode & VR_MEAS) ? 4u : 0u, self ? a.PV : nullptr); if (self) vr_self(s, a, W, X); }
    sy.sync();
    sy.sync();
    const uint32_t lim = 0x7FFFFFFFu / m, fmax = lim > 1024u * VR_ENTRY_W ? 1024u * VR_ENTRY_W : lim;
    for (uint32_t i = s.c0; i < s.c1; i++) {
        uint32_t f = X[L[i]] >> 6;                           // (65536 at the entry)
        if (f > fmax) f = fmax;
        if ((s.FQ[i] & IRF_COLD) && f > 4u) f = 4u;
        s.FQ[i] = f ? f : 1u;
    }
    sy.sync();
    s.top = top0;
    return true;
}
// The older rule:
// A factor of 4 per loop, arms of jump tables and arms with calls as in o2r_freq (gpu_ir_ranges.cuh); and half in every arm of an `if`,
// counted from the forward jumps. A jump to where the function returns is taken for the rare case and halves nothing.
template <class SY>
__host__ __device__ __noinline__ bool vr_freq(SY& sy, VrS& s, uint32_t lane) {
    const uint32_t top0 = s.top;
    uint32_t *HV = s.get(s.m + 1u), *LV = s.get(s.m + 1u), *D = s.get(s.m + 1u), *U = s.get(s.m + 1u), *H = s.get(s.m + 1u);
    if (s.full()) return false;
    const uint32_t m = s.m;
    for (uint32_t i = s.c0; i < s.c1; i++) { HV[i] = 0u; LV[i] = 0u; D[i] = 0u; U[i] = 0u; H[i] = 0u; }
    if (lane == 0u) { HV[m] = 0u; LV[m] = 0u; D[m] = 0u; U[m] = 0u; H[m] = 0u; }
    sy.sync();
    for (uint32_t i = s.c0; i < s.c1; i++) {
        const IrOp o = s.Q[i];
        if (o.op == IR_JTAB) {
            uint32_t lo = m, hi = 0u;
            for (uint32_t x = i + 1u; x < m && s.Q[x].op == IR_JCC && s.Q[x].r1 == IR_CC_JTAB; x++) { const uint32_t t = (uint32_t)s.Q[x].imm; if (t < lo) lo = t; if (t > hi) hi = t; }
            if (lo < hi) { vr_add(&U[lo], 3u); vr_add(&U[hi], 0u - 3u); }
            continue;
        }
        if (o.op != IR_JMP && o.op != IR_JCC) continue;
        const uint32_t t = (uint32_t)o.imm;
        if (o.op == IR_JCC && o.r1 == IR_CC_JTAB) { vr_or(&H[t], 1u); continue; }
        if (s.FQ[i] & (IRF_COLD | IRF_SWITCH)) continue;
        if (t <= i) { vr_max(&LV[t], i + 1u); continue; }
        if (o.op != IR_JCC || t - i > O2R_ARM_MAX || t < i + 3u) continue;
        const uint32_t e2 = (s.Q[t - 1u].op == IR_JMP) ? (uint32_t)s.Q[t - 1u].imm : 0u;
        if (!vr_exits(s, t)) {
            vr_add(&HV[i + 1u], 1u); vr_add(&HV[t], 0u - 1u);
            if (e2 > t && e2 <= m && e2 - t <= O2R_ARM_MAX && !vr_exits(s, e2)) { vr_add(&HV[t], 1u); vr_add(&HV[e2], 0u - 1u); }
        }
        uint32_t c[2];
        for (uint32_t h = 0; h < 2u; h++) {                   // 1: a call on every way through the arm
            const uint32_t a = h ? t : i + 1u, b = h ? ((e2 > t && e2 <= m && e2 - t <= O2R_ARM_MAX) ? e2 : t) : t;
            uint32_t skip = a; c[h] = 0u;
            for (uint32_t x = a; x < b; x++) {
                const uint8_t op = s.Q[x].op;
                if (op == IR_JCC || op == IR_JMP) {
                    const uint32_t v = (uint32_t)s.Q[x].imm;
                    if (v <= i) { c[h] = 2u; break; }
                    if (v > x && v <= b && v > skip) skip = v;
                } else if ((op == IR_CALL_SYM || op == IR_CALL_R64) && x >= skip) c[h] = 1u;
            }
        }
        if (c[0] + c[1] != 1u) continue;
        const uint32_t a = c[0] ? i + 1u : t, b = c[0] ? t : e2;
        vr_add(&U[a], 1u); vr_add(&U[b], 0u - 1u);
    }
    sy.sync();
    for (uint32_t i = s.c0; i < s.c1; i++) if (LV[i]) { vr_add(&D[i], 1u); vr_add(&D[LV[i]], 0u - 1u); }
    sy.sync();
    uint32_t d = 0u, u = 0u, h = 0u, x;
    for (uint32_t i = s.c0; i < s.c1; i++) { d += D[i]; u += U[i]; h += HV[i]; }
    d = vr_scan(sy, s, lane, d, x); u = vr_scan(sy, s, lane, u, x); h = vr_scan(sy, s, lane, h, x);
    for (uint32_t i = s.c0; i < s.c1; i++) {
        d += D[i]; u += U[i]; h += HV[i];
        int32_t un = (int32_t)u; un = un < 0 ? 0 : un > 5 ? 5 : un;
        int32_t f = 4 + (int32_t)(d > 3u ? 3u : d) - un;
        if (f < 1) f = 1;
        if (s.FQ[i] & IRF_COLD) f = 0;
        const int32_t hh = ((int32_t)h < 0 || (s.mode & VR_NOHALF)) ? 0 : (int32_t)h > 4 ? 4 : (int32_t)h;
        s.FQ[i] = ((4u << (2 * f)) >> hh) | 1u;
    }
    sy.sync();
    s.top = top0;
    return true;
}

// Both rules, and the mean of the two: each alone has programs where it is far off (bisort +5%, Pathfinder +9% of the instructions with the graph alone), and those are not the same ones.
template <class SY>
__host__ __device__ __noinline__ bool vr_guess(SY& sy, VrS& s, uint32_t lane) {
    if (!(s.mode & VR_BFREQ)) return vr_freq(sy, s, lane);
    if (s.mode & VR_MEAS) return vr_bfreq(sy, s, lane) || vr_freq(sy, s, lane);      // (counts need no second opinion)
    const uint32_t top0 = s.top; uint32_t *const F0 = s.get(s.m), *const F1 = s.get(s.m);
    if (s.full()) { sy.sync(); s.top = top0; return vr_freq(sy, s, lane); }
    for (uint32_t i = s.c0; i < s.c1; i++) F0[i] = s.FQ[i];
    sy.sync();
    if (!vr_freq(sy, s, lane)) return false;
    for (uint32_t i = s.c0; i < s.c1; i++) { F1[i] = s.FQ[i]; s.FQ[i] = F0[i]; }
    sy.sync();
    if (vr_bfreq(sy, s, lane)) { for (uint32_t i = s.c0; i < s.c1; i++) s.FQ[i] = (s.FQ[i] >> 1) + (F1[i] >> 1) + 1u; }
    else for (uint32_t i = s.c0; i < s.c1; i++) s.FQ[i] = F1[i];
    sy.sync();
    s.top = top0;
    return true;
}

// What op o does with frame addresses, R = registers that may hold one (updated): VR_T* bits.
#define VR_TLD 1u      // reads through one
#define VR_TST 2u      // writes through one
#define VR_TLEAK 4u    // one goes out of sight
#define VR_TNEW 8u     // an lea of a local
// ob: for the registers of R the number + 1 of the `lea` in this block that made the address, 0 if it is not known or not one alone. Then it is known
// for op i as well, and returned above the flags (VR_TOBJ): a pointer stays inside the object it was made for.
#define VR_TOBJ(t) ((t) >> 8)
// Such an address may also lie in a slot for a while (the parameter of a function that was inlined). If only plain loads and stores reach its bytes,
// this is no way out: a load of any of these bytes gives the address back (VT, for all stores into the slot together). Where addresses of
// different objects meet in a slot, they have got out as before.
#define VR_VMANY 0xFFFFFFu
__host__ __device__ inline bool vr_private(const VrS& s, uint32_t slot) {
    const uint32_t k = s.SD[slot - 1u] >> 3, n = (s.SD[slot - 1u] & 7u) == 3u ? 2u : 1u;      // cells k, k - 1
    for (uint32_t c = 0; c < n; c++) { if (k < c) return false; if ((s.R0[(k - c) >> 5] >> ((k - c) & 31u)) & 1u) return false; }
    return true;
}
__host__ __device__ inline uint32_t vr_vmeet(const VrS& s, uint32_t a, uint32_t b) {
    if (a == 0u || a == b) return b;
    if (b == 0u) return a;
    if (a == VR_VMANY || b == VR_VMANY) return VR_VMANY;
    int64_t l, h, m, k; vr_addr(s.Q[a - 1u], l, h); vr_addr(s.Q[b - 1u], m, k);
    return (l == m && h == k) ? (a < b ? a : b) : VR_VMANY;
}
__host__ __device__ inline uint32_t vr_prov(const IrOp& o, const VrOp& x, uint32_t& R, uint32_t* ob = nullptr, uint32_t i = 0u, const VrS* vs = nullptr, uint32_t* T = nullptr, uint32_t* ch = nullptr) {      // T: TO of the block
    uint32_t us = x.fu, df = x.fd, t = 0u;
    if (x.f & VR_U1) us |= O2_G(o.r1);
    if (x.f & VR_U2) us |= O2_G(o.r2);
    if (x.f & VR_UI) us |= O2_G(vr_idx(o));
    if (x.f & VR_D1) df |= O2_G(o.r1);
    if (x.f & VR_D2) df |= O2_G(o.r2);
    us &= R;
    uint32_t add = 0u, one = 0u;
    if (vs && x.slot && x.st && us && vr_private(*vs, x.slot)) {
        uint32_t* const a = &vs->VT[x.slot - 1u];
        const uint32_t q = ob[o.r2 & 15u] ? ob[o.r2 & 15u] : VR_VMANY;
        uint32_t was = *a;
        for (;;) { const uint32_t to = vr_vmeet(*vs, was, q); if (to == was) break; const uint32_t old = vr_cas(a, was, to); if (old == was) { if (ch) *ch = 1u; was = to; break; } was = old; }
        T[(x.slot + 15u) >> 5] |= 1u << ((x.slot + 15u) & 31u);
        if (was != VR_VMANY) return 0u;
        return VR_TLEAK | (ob[o.r2 & 15u] << 8);
    }
    if (vs && x.slot && x.st) {      // (something else now)
        const int64_t lo = -(int64_t)(vs->SD[x.slot - 1u] >> 3) * 4 - 4;
        vr_overlap(*vs, lo, lo + (1 << (vs->SD[x.slot - 1u] & 7u)), [&](uint32_t v, bool whole) { if (whole) T[v >> 5] &= ~(1u << (v & 31u)); });
    }
    if (vs && x.slot && !x.st) {
        // (half an address, loaded as a variable of its own that shares the place, is a number)
        const int64_t lo = -(int64_t)(vs->SD[x.slot - 1u] >> 3) * 4 - 4; uint32_t q = 0u; const bool w8 = (vs->SD[x.slot - 1u] & 7u) == 3u;
        vr_overlap(*vs, lo, lo + (1 << (vs->SD[x.slot - 1u] & 7u)), [&](uint32_t v, bool) {
            const uint32_t t1 = ((T[v >> 5] >> (v & 31u)) & 1u) && (w8 || v == 15u + x.slot) ? vs->VT[v - 16u] : 0u;
            // (While the sets still grow, ch, a slot with addresses of several objects hands on an address as well: otherwise the end would depend on
            //  the order in which the lanes come by.)
            if (t1 && (ch || t1 != VR_VMANY)) q = q ? vr_vmeet(*vs, q, t1) : t1;
        });
        if (q) {
            R |= df;
            for (uint32_t z = df; z; z &= z - 1u) ob[vr_low(z)] = q == VR_VMANY ? 0u : q;
            return 0u;
        }
    }
    if (ob) {
        bool first = true;
        for (uint32_t z = us; z; z &= z - 1u) { const uint32_t v = ob[vr_low(z)]; if (first) one = v; else if (one != v) one = 0u; first = false; }
    }
    if (o.op == IR_LEA && o.r2 == RBP && (x.f & VR_D1)) { int64_t lo, hi; vr_addr(o, lo, hi); if (lo) { t = VR_TNEW; add = df; one = i + 1u; } }
    else if (us) {
        if (ir_is_mem_op(o.op) && o.op != IR_LEA_IDX) {
            bool st; const uint32_t w = vr_acc(o.op, st);
            const bool sx = o.op == IR_MOVSD_MX || o.op == IR_MOVSS_MX;
            if (w || sx || o.op == IR_MOVSD_XM || o.op == IR_MOVSS_XM) t = (st || sx) ? VR_TST : VR_TLD; else t = VR_TLD | VR_TST;
            if (st && (us & O2_G(o.r2))) t |= VR_TLEAK;
        } else if (o.op == IR_VEX) {          // (a vector made from an address: as good as gone)
            t = (o.aux & VX_MEM) ? ((o.aux & VX_STORE) ? VR_TST : VR_TLD) : VR_TLEAK;
        } else if (o.op == IR_REP_MOVSB || o.op == IR_REP_STOSB || o.op == IR_X87) {
            t = VR_TLD | VR_TST; add = df;
            if (o.op == IR_REP_STOSB && (us & O2_G(RAX))) t |= VR_TLEAK;
        } else if (o.op == IR_RET) {
        } else {
            const O2Du du = o2_du(o);
            if ((du.prop & O2P_PURE) && !(du.def & O2_XMM_ALL)) add = df; else { t = VR_TLEAK | VR_TLD | VR_TST; add = df; }
        }
    }
    R = (R & ~df) | add;
    if (ob) { for (uint32_t z = df; z; z &= z - 1u) ob[vr_low(z)] = ((add >> vr_low(z)) & 1u) ? one : 0u; return t ? t | (one << 8) : 0u; }
    return t;
}

// What dies on the edge from block b to its successor h (0: falls through, 1: jumps), word w.
__host__ __device__ __forceinline__ uint32_t vr_dies(const VrS& s, uint32_t b, uint32_t h, uint32_t w) {
    const uint32_t k = h ? s.K2[b] : s.K1[b];
    return k ? s.KM[(k - 1u) * s.WV + w] : 0u;
}
// The variables live behind block b, word w.
__host__ __device__ __forceinline__ uint32_t vr_liveout(const VrS& s, uint32_t b, uint32_t w) {
    return (s.LIN[s.S1[b] * s.WV + w] & ~vr_dies(s, b, 0u, w)) | (s.LIN[s.S2[b] * s.WV + w] & ~vr_dies(s, b, 1u, w));
}
// The markers: KM = the variables each one ends; K1 / K2 = the one (+ 1) that ends most of those a jump crosses.
template <class SY>
__host__ __device__ __noinline__ bool vr_marks(SY& sy, VrS& s, uint32_t lane) {
    const uint32_t W = s.WV;
    uint32_t cnt = 0u;
    for (uint32_t b = s.b0; b < s.b1; b++) { const IrOp o = s.Q[s.BS[b]]; if (o.op == IR_FRAME_KILL && VR_ENDS(o)) cnt++; }
    uint32_t r = vr_scan(sy, s, lane, cnt, s.nmark);
    s.K1 = s.get(s.B); s.K2 = s.get(s.B); s.KM = s.get(s.nmark * W + 1u);
    uint32_t* const ML = s.get(s.nmark + 1u);      // the block of each, in order
    uint32_t lv = 1u; while ((1u << lv) <= s.nmark) lv++;
    uint32_t* const MX = s.get(lv * (s.nmark + 1u));   // MX[l]: the highest among 2^l of them, its number (+ 1); the first of equals
    uint32_t* const MI = s.get(s.nmark + 1u);      // how high each one reaches, biased to order as unsigned
    if (s.full()) return false;
    for (uint32_t b = s.b0; b < s.b1; b++) {
        const IrOp o = s.Q[s.BS[b]];
        if (o.op != IR_FRAME_KILL || !VR_ENDS(o)) continue;
        uint32_t* const k = s.KM + r * W;
        for (uint32_t w = 0; w < W; w++) k[w] = 0u;
        for (uint32_t v = 16u; v < 16u + s.NS; v++) if (vr_kills(s, o, v)) k[v >> 5] |= 1u << (v & 31u);
        MI[r] = (uint32_t)(int32_t)(int64_t)o.imm ^ 0x80000000u; MX[r] = r + 1u;
        ML[r++] = b;
    }
    sy.sync();
    const uint32_t N = VrLanes<SY>::N, nm = s.nmark;
    for (uint32_t l = 1u; l < lv; l++) {
        const uint32_t *p = MX + (l - 1u) * nm, h = 1u << (l - 1u);
        for (uint32_t k = lane; k + (1u << l) <= nm; k += N) { const uint32_t x = p[k], y = p[k + h]; MX[l * nm + k] = MI[y - 1u] > MI[x - 1u] ? y : x; }
        sy.sync();
    }
    for (uint32_t b = s.b0; b < s.b1; b++) {
        s.K1[b] = 0u; s.K2[b] = 0u;
        const uint32_t t = s.S2[b];
        if (t >= s.B || !s.nmark) continue;
        const uint32_t lo = t > b ? b + 1u : t, hi = t > b ? t : b + 1u;      // markers at the heads of the blocks [lo, hi)
        uint32_t x = 0u, y = s.nmark;
        while (x < y) { const uint32_t z = (x + y) >> 1; if (ML[z] < lo) x = z + 1u; else y = z; }
        uint32_t z = nm;            // the markers [x, z)
        for (uint32_t q = x; q < z;) { const uint32_t c = (q + z) >> 1; if (ML[c] < hi) q = c + 1u; else z = c; }
        if (x >= z) continue;
        uint32_t l = 0u; while ((2u << l) <= z - x) l++;
        const uint32_t u = MX[l * nm + x], v = MX[l * nm + z - (1u << l)];
        s.K2[b] = MI[v - 1u] > MI[u - 1u] ? v : u;
    }
    sy.sync();
    return true;
}

// ---- where variables are escaped, and liveness, per block ----
// fn(v) for the variables in the object of an access (VR_TOBJ)
template <class FN>
__host__ __device__ __forceinline__ void vr_object(const VrS& s, uint32_t t, FN fn) {
    int64_t lo, hi; vr_addr(s.Q[VR_TOBJ(t) - 1u], lo, hi);
    vr_overlap(s, lo, hi, [&](uint32_t v, bool) { fn(v); });
}
template <class SY>
__host__ __device__ __noinline__ uint32_t vr_live(SY& sy, VrS& s, uint32_t lane) {
    s.WV = (16u + s.NS + 31u) >> 5;
    const uint32_t W = s.WV;
    s.USE = s.get(s.B * W); s.DEF = s.get(s.B * W); s.LIN = s.get((s.B + 1u) * W); s.EB = s.get((s.B + 1u) * W); s.AB = s.get((s.B + 1u) * W); s.TC = s.get(s.m);
    s.VT = s.TI = s.TO = nullptr;
    if ((s.mode & VR_SPLIT) && s.NS) { s.VT = s.get(s.NS); s.TI = s.get((s.B + 1u) * W); s.TO = s.get((s.B + 1u) * W); s.TD = s.get(s.B + 1u); }
    if (s.full() || !vr_marks(sy, s, lane)) return VR_ROOM;
    if (s.VT) for (uint32_t v = lane; v < s.NS; v += VrLanes<SY>::N) s.VT[v] = 0u;
    if (s.VT) for (uint32_t x = lane; x < (s.B + 1u) * W; x += VrLanes<SY>::N) { s.TI[x] = 0u; s.TO[x] = 0u; if (x <= s.B) s.TD[x] = 0u; }
    // (scratch: USE = variables whose scope ends at the block's first op, DEF[b * W] = RB)
    uint32_t my = 0u;
    for (uint32_t b = s.b0; b < s.b1; b++) {
        uint32_t *const k = s.USE + b * W, *const g = s.EB + b * W, *const a = s.AB + b * W;
        for (uint32_t w = 0; w < W; w++) { k[w] = 0u; g[w] = 0u; a[w] = 0u; }
        s.DEF[b * W] = 0u;
        if (!s.NS) continue;
        for (uint32_t i = s.BS[b]; i < s.BS[b + 1u]; i++) {
            const IrOp o = s.Q[i];
            int64_t lo, hi; vr_addr(o, lo, hi);
            if (lo) { my = 1u; uint32_t* const y = o.op == IR_LEA ? a : g; vr_overlap(s, lo, hi, [&](uint32_t v, bool) { y[v >> 5] |= 1u << (v & 31u); }); }
            else if (o.op == IR_FRAME_KILL && VR_ENDS(o)) for (uint32_t v = 16u; v < 16u + s.NS; v++) if (vr_kills(s, o, v)) k[v >> 5] |= 1u << (v & 31u);
        }
    }
    if (lane == 0u) for (uint32_t w = 0; w < W; w++) { s.EB[s.B * W + w] = 0u; s.AB[s.B * W + w] = 0u; }
    s.anyaddr = sy.any(my != 0u);
    if (s.anyaddr) {
        bool anew = false;                            // (an address has come into a slot: look at every block again)
        for (uint32_t it = 0; ; it++) {               // addresses: registers and what they may point to
            if (it >= 400u) return VR_LIVE;
            uint32_t ch = 0u, cv = 0u;
            for (uint32_t b = s.b0; b < s.b1; b++) {
                // (LIN is free until the liveness: what came in and out the time before; bit 4, RSP, says that there was one)
                uint32_t R = s.DEF[b * W];
                uint32_t& seen = s.LIN[b * W];
                if (it == 0u || anew || (seen & 0xFFFFu) != (R | 16u) || (s.VT && s.TD[b] >= it)) {       // (TD: the round in which something new came in, + 1)
                    const uint32_t in = R; uint32_t ob[16];
                    for (uint32_t k = 0; k < 16u; k++) ob[k] = 0u;
                    if (s.VT) for (uint32_t w = 0; w < W; w++) s.TO[b * W + w] = s.TI[b * W + w];
                    for (uint32_t i = s.BS[b]; i < s.BS[b + 1u]; i++) { const IrOp o = s.Q[i]; VrOp x; vr_decode(s, o, x); if (s.VT) vr_prov(o, x, R, ob, i, &s, s.TO + b * W, &cv); else vr_prov(o, x, R); }
                    seen = in | 16u | (R << 16);
                } else R = seen >> 16;
                for (uint32_t h = 0; h < 2u; h++) {
                    const uint32_t t = h ? s.S2[b] : s.S1[b];
                    if (t >= s.B) continue;
                    if (R & ~s.DEF[t * W]) { vr_or(&s.DEF[t * W], R); ch = 1u; }
                    for (uint32_t w = 0; w < W; w++) {
                        const uint32_t x = s.AB[b * W + w] & ~s.USE[t * W + w] & ~vr_dies(s, b, h, w);
                        if (x & ~s.AB[t * W + w]) { vr_or(&s.AB[t * W + w], x); ch = 1u; }
                        if (!s.VT) continue;
                        const uint32_t y = s.TO[b * W + w] & ~s.USE[t * W + w] & ~vr_dies(s, b, h, w);
                        if (y & ~s.TI[t * W + w]) { vr_or(&s.TI[t * W + w], y); vr_max(&s.TD[t], it + 1u); ch = 1u; }
                    }
                }
            }
            cv = sy.or_all(ch | (cv << 1));
            anew = (cv & 2u) != 0u;
            if (!cv) break;
        }
        for (uint32_t b = s.b0; b < s.b1; b++) {
            uint32_t R = s.DEF[b * W], leak = 0u, ob[16];
            for (uint32_t k = 0; k < 16u; k++) ob[k] = 0u;
            if (s.VT) for (uint32_t w = 0; w < W; w++) s.TO[b * W + w] = s.TI[b * W + w];
            for (uint32_t i = s.BS[b]; i < s.BS[b + 1u]; i++) {
                const IrOp o = s.Q[i]; VrOp x; vr_decode(s, o, x); s.TC[i] = vr_prov(o, x, R, (s.mode & VR_SPLIT) ? ob : nullptr, i, s.VT ? &s : nullptr, s.VT ? s.TO + b * W : nullptr);
                if ((s.TC[i] & VR_TLEAK) && VR_TOBJ(s.TC[i])) vr_object(s, s.TC[i], [&](uint32_t v) { vr_or(&s.EB[b * W + (v >> 5)], 1u << (v & 31u)); });
                else leak |= s.TC[i];
#ifdef VR_WHY
                if (getenv("VR_DUMP") && s.TC[i]) printf("addr op %u (%u): %u\n", i, o.op, s.TC[i]);
#endif
            }
            if (leak & VR_TLEAK) for (uint32_t w = 0; w < W; w++) vr_or(&s.EB[b * W + w], s.AB[b * W + w]);
        }
        sy.sync();
        for (uint32_t it = 0; ; it++) {
            if (it >= 400u) return VR_LIVE;
            uint32_t ch = 0u;
            for (uint32_t b = s.b0; b < s.b1; b++) for (uint32_t h = 0; h < 2u; h++) {
                const uint32_t t = h ? s.S2[b] : s.S1[b];
                if (t >= s.B) continue;
                for (uint32_t w = 0; w < W; w++) {
                    const uint32_t x = s.EB[b * W + w] & ~s.USE[t * W + w] & ~vr_dies(s, b, h, w);
                    if (x & ~s.EB[t * W + w]) { vr_or(&s.EB[t * W + w], x); ch = 1u; }
                }
            }
            if (!sy.any(ch != 0u)) break;
        }
    }
    for (uint32_t b = s.b0; b < s.b1; b++) {
        uint32_t* const u = s.USE + b * W; uint32_t* const d = s.DEF + b * W;
        for (uint32_t w = 0; w < W; w++) { d[w] = u[w]; u[w] = s.EB[b * W + w]; }     // (the end of a scope: a definition nobody made)
        for (uint32_t i = s.BS[b]; i < s.BS[b + 1u]; i++) {
            const IrOp o = s.Q[i];
            VrOp x; vr_decode(s, o, x);
            uint32_t us = x.fu, df = x.fd;
            if (x.f & VR_U1) us |= O2_G(o.r1);
            if (x.f & VR_U2) us |= O2_G(o.r2);
            if (x.f & VR_UI) us |= O2_G(vr_idx(o));
            if (x.f & VR_D1) df |= O2_G(o.r1);
            if (x.f & VR_D2) df |= O2_G(o.r2);
            u[0] |= us & ~d[0]; d[0] |= df;
            if (!s.NS) continue;
            if (s.anyaddr && (s.TC[i] & VR_TLD) && VR_TOBJ(s.TC[i])) vr_object(s, s.TC[i], [&](uint32_t v) { u[v >> 5] |= (1u << (v & 31u)) & ~d[v >> 5]; });
            else if (s.anyaddr && (s.TC[i] & VR_TLD)) for (uint32_t w = 0; w < W; w++) u[w] |= s.AB[b * W + w] & ~d[w];
            int64_t lo, hi; bool st; vr_bytes(o, lo, hi, st);
            if (!lo) continue;
            if (x.slot && !st) { const uint32_t v = 15u + x.slot, bit = 1u << (v & 31u); u[v >> 5] |= bit & ~d[v >> 5]; continue; }
            vr_overlap(s, lo, hi, [&](uint32_t v, bool whole) {
                const uint32_t bit = 1u << (v & 31u);
                if (!st) u[v >> 5] |= bit & ~d[v >> 5]; else if (whole) d[v >> 5] |= bit;
            });
        }
        for (uint32_t w = 0; w < W; w++) s.LIN[b * W + w] = u[w];
    }
    if (lane == 0u) for (uint32_t w = 0; w < W; w++) s.LIN[s.B * W + w] = 0u;   // the block no edge leads to
    sy.sync();
    // (The sets only grow and the fixed point is unique; a sweep that changes nothing has seen the final sets.)
    for (uint32_t it = 0; it < 400u; it++) {
        uint32_t ch = 0u;
        for (uint32_t b = s.b1; b-- > s.b0;) {
            uint32_t* l = s.LIN + b * W;
            for (uint32_t w = 0; w < W; w++) {
                const uint32_t x = s.USE[b * W + w] | (vr_liveout(s, b, w) & ~s.DEF[b * W + w]);
                if (x & ~l[w]) { l[w] |= x; ch = 1u; }
            }
        }
        if (!sy.any(ch != 0u)) return VR_OK;
    }
    return VR_LIVE;
}

// ---- the walk over the blocks, backward, that numbers the nodes ----
// The same walk three times: counting the nodes, writing them down, and checking an assignment (then it looks at
// nothing the assignment has used besides the webs).
enum { VR_COUNT, VR_BUILD, VR_VERIFY };
#ifdef VR_WHY
#define VR_BAD(w, k) (printf("  check %d\n", k), w bad = 1u)
#define VR_SAY(...) printf(__VA_ARGS__)
#define VR_NOTE(n, why) do { if (MODE == VR_BUILD) vr_reason[n - 1u] |= 1u << (why); } while (0)
#else
#define VR_BAD(w, k) (w bad = 1u)
#define VR_SAY(...) ((void)0)
#define VR_NOTE(n, why) ((void)0)
#endif
template <int MODE>
struct VrWalk {
    VrS& s; uint32_t id; uint32_t* cs; uint32_t bad;
    uint32_t cr[16], occ[16], sh[16], nsave;      // sh: how many webs of vr_share (several only beside the one they are copies of)
    __host__ __device__ __forceinline__ uint32_t cur(uint32_t v) const { return v < 16u ? cr[v] : cs[v - 16u]; }
    __host__ __device__ __forceinline__ void set(uint32_t v, uint32_t n) { if (v < 16u) cr[v] = n; else cs[v - 16u] = n; }
    __host__ __device__ __forceinline__ uint32_t open(uint32_t v, uint32_t gap) {
        const uint32_t k = id++;
        if (MODE == VR_BUILD) { s.NP[k] = (gap << 16) | gap; s.NV[k] = v; }
        if (MODE == VR_VERIFY) take(k);
        set(v, k + 1u);
        return k + 1u;
    }
    __host__ __device__ __forceinline__ void take(uint32_t k) {
        const uint32_t w = s.WEB[k], c = s.WF[w] & 0xFFu;
        if (c >= 16u) return;
        if (s.WF[w] & VR_SHARED) {
            if (occ[c] ? !(s.WF[occ[c] - 1u] & VR_PIN) : sh[c] != 0u) { VR_BAD(,7); VR_SAY("    node %u web %u colour %u, there: web %u, shared %u\n", k, w, c, occ[c] - 1u, sh[c]); }
            sh[c]++; return;
        }
        if (sh[c] && !(s.WF[w] & VR_PIN)) VR_BAD(,8);
        if (occ[c] && occ[c] != w + 1u) { VR_BAD(,5); VR_SAY("    node %u web %u colour %u, there: web %u\n", k, w, c, occ[c] - 1u); }
        occ[c] = w + 1u;
    }
    __host__ __device__ __forceinline__ uint32_t def(uint32_t v, uint32_t i) { const uint32_t n = cur(v); return n ? n : open(v, i + 1u); }
    __host__ __device__ __forceinline__ void close(uint32_t v, uint32_t gap) {
        const uint32_t n = cur(v);
        if (!n) return;
        if (MODE == VR_BUILD) s.NP[n - 1u] = (s.NP[n - 1u] & 0xFFFF0000u) | gap;
        if (MODE == VR_VERIFY) { const uint32_t f = s.WF[s.WEB[n - 1u]], c = f & 0xFFu; if (c < 16u) { if (f & VR_SHARED) sh[c]--; else occ[c] = 0u; } }
        set(v, 0u);
    }
    __host__ __device__ __forceinline__ uint32_t use(uint32_t v, uint32_t i) { const uint32_t n = cur(v); return n ? n : open(v, i); }
    __host__ __device__ __forceinline__ void pin(uint32_t n) { if (MODE == VR_BUILD) s.NV[n - 1u] |= 0x10000u; }
    // (the check: a web that has to stay in the frame is there)
    __host__ __device__ __forceinline__ void mem(uint32_t n, uint32_t why = 0u) { pin(n); VR_NOTE(n, why); if (MODE == VR_VERIFY && (s.WF[s.WEB[n - 1u]] & 0xFFu) != VR_MEM) VR_BAD(,6); }
};
template <int MODE>
__host__ __device__ __noinline__ uint32_t vr_walk(VrS& s, uint32_t lane, uint32_t id0, uint32_t& bad) {
    VrWalk<MODE> w{s, id0, s.CS + (lane < s.cl ? lane : 0u) * s.NS, 0u, {}, {}, {}, 0u};
    const uint32_t W = s.WV;
    for (uint32_t k = 0; k < 16u; k++) { w.cr[k] = 0u; w.occ[k] = 0u; w.sh[k] = 0u; }
    if (s.b0 < s.b1) for (uint32_t k = 0; k < s.NS; k++) w.cs[k] = 0u;
    for (uint32_t b = s.b0; b < s.b1; b++) {
        const uint32_t a = s.BS[b], e = s.BS[b + 1u];
        if (MODE == VR_BUILD) s.OB[b] = w.id;
        const uint32_t* const eb = s.EB + b * W;
        // (live out of a block that falls into the next one behind an ordinary op: also in the gap behind that op, which may define something)
        const uint32_t fall = (s.mode & VR_SPLIT) && e < s.m && !(o2_du(s.Q[e - 1u]).prop & (O2P_BRANCH | O2P_STOP)) ? 1u : 0u;
        for (uint32_t x = 0; x < W; x++) {
            uint32_t o = vr_liveout(s, b, x);
            while (o) { const uint32_t v = 32u * x + vr_low(o); o &= o - 1u; w.open(v, e - 1u + fall); }
        }
        for (uint32_t i = e; i-- > a;) {
            const IrOp o = s.Q[i];
            VrOp d; vr_decode(s, o, d);
            uint32_t r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u;
            const uint32_t sv = 15u + d.slot;
            int64_t lo = 0, hi = 0; bool bst = false;
            if (s.NS) vr_bytes(o, lo, hi, bst);
            // written: everything opens before anything closes, what is written together lies side by side behind the op
            // (the stub of IR_P32_ENC needs a second register to test for the window in line; with one it calls the run-time library)
            if (o.op == IR_P32_ENC && o.r1 != o.r2) w.def(o.r2, i);
            if (d.f & VR_D1) r0 = w.def(o.r1, i);
            if (d.f & VR_D2) r1 = w.def(o.r2, i);
            if (d.slot && d.st) r3 = w.def(sv, i);
            uint32_t fd = d.fd;
            while (fd) {
                const uint32_t r = vr_low(fd); fd &= fd - 1u;
                if (w.cr[r]) w.pin(w.cr[r]);
                if (MODE == VR_VERIFY && w.sh[r]) VR_BAD(w.,9);
                if (MODE == VR_VERIFY && w.occ[r] && !(w.cr[r] && w.occ[r] == s.WEB[w.cr[r] - 1u] + 1u)) {
                    if (s.WF[w.occ[r] - 1u] & VR_SAVE) w.nsave++; else VR_BAD(w.,1);
                }
            }
            fd = d.fd;
            while (fd) { const uint32_t r = vr_low(fd); fd &= fd - 1u; w.close(r, i + 1u); }
            if ((d.f & (VR_D1 | VR_U1)) == VR_D1) w.close(o.r1, i + 1u);
            if (d.f & VR_D2) w.close(o.r2, i + 1u);
            if (lo && bst) {
                // a store: other variables in these bytes that are live behind it, and then this one, belong in the frame
                vr_overlap(s, lo, hi, [&](uint32_t v, bool whole) {
                    const uint32_t n = w.cur(v);
                    const bool esc = ((eb[v >> 5] >> (v & 31u)) & 1u) != 0u;
                    if (v == sv && d.slot) { if (esc) w.mem(n, 1u); else w.close(v, i + 1u); return; }
                    if (!n) return;
                    w.mem(n, 2u); if (r3) w.mem(r3, 2u);
                    if (whole && !esc) w.close(v, i + 1u);
                });
            } else if (lo && !d.slot) vr_overlap(s, lo, hi, [&](uint32_t v, bool) { w.mem(w.use(v, i), 3u); });
            if (s.anyaddr && (s.TC[i] & (VR_TLD | VR_TST)) && VR_TOBJ(s.TC[i])) vr_object(s, s.TC[i], [&](uint32_t v) {
                if (s.TC[i] & VR_TLD) w.mem(w.use(v, i), 4u); else if (w.cur(v)) w.mem(w.cur(v), 5u);
            });
            else if (s.anyaddr && (s.TC[i] & (VR_TLD | VR_TST))) for (uint32_t x = 0; x < W; x++) {
                uint32_t z = s.AB[b * W + x];
                while (z) { const uint32_t v = 32u * x + vr_low(z); z &= z - 1u; if (s.TC[i] & VR_TLD) w.mem(w.use(v, i), 4u); else if (w.cur(v)) w.mem(w.cur(v), 5u); }
            }
            if (o.op == IR_FRAME_KILL && VR_ENDS(o)) for (uint32_t v = 16u; v < 16u + s.NS; v++) if (w.cur(v) && vr_kills(s, o, v)) w.close(v, i + 1u);
            // read
            if (d.f & VR_U1) r0 = w.use(o.r1, i);      // (read and written: still the node it was behind the op)
            if (d.f & VR_U2) r1 = w.use(o.r2, i);
            if (d.f & VR_SAME) r1 = r0;
            if (d.f & VR_UI) r2 = w.use(vr_idx(o), i);
            if (d.slot && !d.st) r3 = w.use(sv, i);
            uint32_t fu = d.fu;
            while (fu) { const uint32_t r = vr_low(fu); fu &= fu - 1u; w.pin(w.use(r, i)); }
            if (MODE == VR_BUILD) { uint32_t* q = s.REC + 4u * i; q[0] = r0; q[1] = r1; q[2] = r2; q[3] = r3; }
            if (MODE == VR_VERIFY) {
                const uint32_t* q = s.REC + 4u * i;
                const uint32_t r[4] = {r0, r1, r2, r3};
                for (uint32_t k = 0; k < 4u; k++) if (q[k] != (r[k] ? s.WEB[r[k] - 1u] + 1u : 0u)) VR_BAD(w.,2);
            }
        }
        for (uint32_t x = 0; x < W; x++) { uint32_t o = eb[x]; while (o) { const uint32_t v = 32u * x + vr_low(o); o &= o - 1u; w.mem(w.use(v, a), 1u); } }
        uint32_t k = (MODE == VR_COUNT) ? 0u : s.INB[b];
        for (uint32_t x = 0; x < W; x++) {
            uint32_t o = s.LIN[b * W + x];
            while (o) {
                const uint32_t v = 32u * x + vr_low(o); o &= o - 1u;
                const uint32_t n = w.cur(v);
                if (!n) { VR_BAD(w.,3); k++; continue; }
                if (b == 0u && v < 16u) w.pin(n);      // parameters
                if (MODE == VR_BUILD) s.INT[k] = n - 1u;
                k++;
                w.close(v, a);
            }
        }
        for (uint32_t r = 0; r < 16u; r++) if (w.cr[r]) { VR_BAD(w.,4); w.cr[r] = 0u; }
    }
    bad = w.bad;
    return MODE == VR_VERIFY ? w.nsave : w.id - id0;
}

__host__ __device__ inline uint32_t vr_find(const uint32_t* P, uint32_t x) { uint32_t g = 0u; while (P[x] != x && g++ < 100000u) x = P[x]; return x; }

// ---- a store into a slot goes behind the last read of its register ----
// `mov [s],r; use r` has two names for one value between the two, and so two registers; `use r; mov [s],r` has one. Only past plain ops of the same block that
// leave r and the slot alone, where nothing but direct loads and stores reaches the slot, and only if r is dead then.
#define VR_SINKS 12u
#define VR_RENAME 48u
// Op x of the block that ends at e reads register `a` and writes it anew: the new value gets another name, one that is free as long as it lives. Names mean nothing
// before the assignment. Only where ops name it in a field of theirs.
__host__ __device__ __noinline__ bool vr_rename(VrS& s, uint32_t x, uint32_t e, uint32_t lout, uint8_t a) {
    const uint32_t ab = O2_G(a);
    uint32_t seen = 0u, end = x; bool over = false;       // registers named while it lives; its last read
    { VrOp d; vr_decode(s, s.Q[x], d); if (((d.f & VR_D1) != 0u) != (s.Q[x].r1 == a) || (d.f & (VR_D2 | VR_U1)) || (d.fd & ab) || s.Q[x].r1 != a) return false; seen = d.fd; }
    uint32_t y = x + 1u;
    for (; y < e && y < x + VR_RENAME; y++) {
        const IrOp o = s.Q[y]; VrOp d; vr_decode(s, o, d); const O2Du du = o2_du(o);
        const bool u = ((du.use | d.fu) & ab) != 0u;
        if (((d.fu | d.fd) & ab) != 0u && u) return false;
        if (u) end = y;
        if ((((du.def & 0xFFFFu) | d.fd) & ab) && !(u && (d.f & VR_U1) && (d.f & VR_D1) && o.r1 == a)) { over = true; break; }      // (its last read may be the op that writes the next value)
    }
    if (!over && (y < e || (lout & ab))) return false;
    for (uint32_t k = x; k <= end; k++) { const O2Du du = o2_du(s.Q[k]); VrOp d; vr_decode(s, s.Q[k], d); seen |= ((k > x ? du.use : 0u) | du.def | d.fu | d.fd) & 0xFFFFu; }
    uint32_t can = VR_GP & ~seen & ~ab, good = 0u;
    for (uint32_t k = x; k < e && k < x + 2u * VR_RENAME && can; k++) {       // free: written before it is read, or not live out
        const O2Du du = o2_du(s.Q[k]); VrOp d; vr_decode(s, s.Q[k], d);
        can &= ~(du.use | d.fu);
        good |= can & ((du.def & 0xFFFFu) | d.fd); can &= ~good;
        if (k + 1u == e) good |= can & ~lout;
    }
    if (!good) return false;
    const uint8_t z = (uint8_t)vr_low(good);
    s.Q[x].r1 = z;
    for (uint32_t k = x + 1u; k <= end; k++) {
        IrOp& o = s.Q[k]; VrOp d; vr_decode(s, o, d);
        if ((d.f & VR_U1) && o.r1 == a) o.r1 = z;
        if ((d.f & VR_U2) && o.r2 == a) o.r2 = z;
        if ((d.f & VR_UI) && vr_idx(o) == a) vr_set_idx(o, z);
    }
    return true;
}
template <class SY>
__host__ __device__ __noinline__ void vr_sink(SY& sy, VrS& s) {
    for (uint32_t b = s.b0; b < s.b1; b++) {
        const uint32_t e = s.BS[b + 1u], lout = vr_liveout(s, b, 0u);
        for (uint32_t i = s.BS[b]; i + 1u < e; i++) {
            const IrOp o = s.Q[i];
            bool st; if (!vr_acc(o.op, st) || !st || o.r1 != RBP) continue;
            VrOp d; vr_decode(s, o, d);
            if (!d.slot || !d.st || o.r2 == RSP || !vr_private(s, d.slot)) continue;
            const int64_t lo = (int64_t)(int32_t)(int64_t)o.imm, hi = lo + (1 << (s.SD[d.slot - 1u] & 7u));
            const uint32_t rb = O2_G(o.r2);
            uint32_t last = i, x = i + 1u; bool dead = false, go = true;
            for (; x < e && x <= i + VR_SINKS; x++) {
                const IrOp q = s.Q[x]; const O2Du du = o2_du(q);
                VrOp dq; vr_decode(s, q, dq);
                const uint32_t us = du.use & 0xFFFFu, df = (du.def & 0xFFFFu) | dq.fd;
                if (us & rb) {
                    if (!go) break;
                    last = x;
                }
                if (df & rb) { dead = !(us & rb) || (go && vr_rename(s, x, e, lout, o.r2)); break; }
                // what the store may not pass: (reads behind it only show that r is not dead)
                if ((du.prop & (O2P_CALL | O2P_BRANCH | O2P_STOP)) || q.op == IR_FRAME_KILL || (q.op == IR_LEA && q.r2 == RBP)) go = false;
                int64_t l, h; bool s2; vr_bytes(q, l, h, s2);
                if (l && l < hi && h > lo) go = false;
                if (!go && last == x) break;
            }
            if (x == e) dead = !(lout & rb);
            if (!dead || last == i || (x < e && x > i + VR_SINKS)) continue;
            const uint32_t fw = s.FW ? s.FW[i] : 0u, tc = s.TC[i];
            for (uint32_t k = i; k < last; k++) { s.Q[k] = s.Q[k + 1u]; s.TC[k] = s.TC[k + 1u]; if (s.FW) s.FW[k] = s.FW[k + 1u]; }
            s.Q[last] = o; s.TC[last] = tc; if (s.FW) s.FW[last] = fw;
        }
    }
    sy.sync();
}

// Two nodes into one web. (The pointers are read while other lanes hook: a parent that is out of date is still an ancestor or
// gives a failed exchange, which returns the present one.)
__host__ __device__ __forceinline__ void vr_join(uint32_t* P, uint32_t x, uint32_t y) {
    for (;;) {
        x = vr_find(P, x); y = vr_find(P, y);
        if (x == y) return;
        if (x > y) { const uint32_t c = x; x = y; y = c; }
        const uint32_t old = vr_cas(&P[y], y, x);
        if (old == y) return;
        y = old;
    }
}
// fn(b, t, out node, place of the in node in INT, variable) for each variable that goes along an edge b -> t out of this lane's blocks.
// PM: only these variables (inv: only the others)
template <class FN>
__host__ __device__ __forceinline__ void vr_edges(const VrS& s, const uint32_t* PM, bool inv, FN fn) {
    const uint32_t W = s.WV;
    for (uint32_t b = s.b0; b < s.b1; b++) for (uint32_t h = 0; h < 2u; h++) {
        const uint32_t t = h ? s.S2[b] : s.S1[b];
        if (t >= s.B) continue;
        uint32_t ko = s.OB[b], ki = s.INB[t];
        for (uint32_t w = 0; w < W; w++) {
            const uint32_t in = s.LIN[t * W + w], out = vr_liveout(s, b, w);
            uint32_t z = in & ~vr_dies(s, b, h, w);
            if (PM) z &= inv ? ~PM[w] : PM[w];
            while (z) {
                const uint32_t below = (z & (0u - z)) - 1u, v = 32u * w + vr_low(z); z &= z - 1u;
                fn(b, t, ko + vr_popc(out & below), ki + vr_popc(in & below), v);
            }
            ko += vr_popc(out); ki += vr_popc(in);
        }
    }
}
// ---- slots that are in memory in some blocks only ----
// A node that needs its slot in memory (an address that is out, a read by a variable index ...) used to keep the whole web there. Here an edge
// between such a node and one that does not need it joins nothing; the value is loaded or stored there instead. The place is the entry of the block
// if all edges into it are alike, else the end of the block before if that has no other way to go. Where neither holds, the other node stays in memory as well,
// which may give new edges of this kind, until nothing changes.
// TL: {web | place << 28, op} of each load and store; the places stand in the order in which they come in the code:
#define VR_T_IN_ST  0u     // in front of the first op of a block: stores
#define VR_T_IN_LD  1u     // ... loads
#define VR_T_JMP_ST 2u     // in front of the jump at the end of a block
#define VR_T_END_ST 3u     // behind the last op of a block that falls into the next one
#define VR_T_END_LD 4u
#define VR_T_LOAD(k) ((k) == VR_T_IN_LD || (k) == VR_T_END_LD)
// (A load does not stand behind an op that clobbers registers: the web would look as if it had to live through that op.)
__host__ __device__ __forceinline__ bool vr_clobbers(const VrS& s, uint32_t i) { VrOp d; vr_decode(s, s.Q[i], d); return d.fd != 0u; }
__host__ __device__ __forceinline__ bool vr_entry_ok(const VrS& s, uint32_t t, bool load) {
    if (t == 0u) return false;
    const IrOp& o = s.Q[s.BS[t]];
    return o.op != IR_CLABEL && !(o.op == IR_JCC && o.r1 == IR_CC_JTAB) && !(load && vr_clobbers(s, s.BS[t] - 1u));
}
// The place at the end of block b: 0 none
__host__ __device__ __forceinline__ uint32_t vr_end_ok(const VrS& s, uint32_t b, bool load) {
    const IrOp& o = s.Q[s.BS[b + 1u] - 1u];
    if (o.op == IR_JMP) return load ? 0u : VR_T_JMP_ST;      // (the register of a load would have to be free in front of the jump)
    if (o.op == IR_JCC || o.op == IR_JTAB || s.S2[b] < s.B || s.S1[b] >= s.B) return 0u;
    if ((o2_du(o).prop & (O2P_BRANCH | O2P_STOP)) || (load && vr_clobbers(s, s.BS[b + 1u] - 1u))) return 0u;
    return load ? VR_T_END_LD : VR_T_END_ST;
}
// Pins at the edges. FL[place in INT]: bit 0 a node in memory comes in, bit 1 another one; 4: both kinds or no room at the entry.
template <class SY>
__host__ __device__ __noinline__ bool vr_split(SY& sy, VrS& s, uint32_t lane, uint32_t nin, uint32_t* FL, const uint32_t* PM) {
    const uint32_t N = VrLanes<SY>::N;
    for (uint32_t it = 0; it < 24u; it++) {
        for (uint32_t k = lane; k < nin; k += N) FL[k] = 0u;
        sy.sync();
        vr_edges(s, PM, false, [&](uint32_t, uint32_t, uint32_t o, uint32_t i, uint32_t) { const uint32_t f = (s.NV[o] & 0x10000u) ? 1u : 2u; vr_or(&FL[i], f); });
        sy.sync();
        uint32_t ch = 0u;
        vr_edges(s, PM, false, [&](uint32_t b, uint32_t t, uint32_t o, uint32_t i, uint32_t) {
            const uint32_t x = s.INT[i]; const bool po = (s.NV[o] & 0x10000u) != 0u, pi = (s.NV[x] & 0x10000u) != 0u;
            if (po == pi) return;
            if ((FL[i] != 3u && vr_entry_ok(s, t, po)) || vr_end_ok(s, b, po)) return;
            vr_or(&s.NV[po ? x : o], 0x20000u); ch = 1u;
        });
        if (!sy.any(ch != 0u)) return true;
        for (uint32_t k = lane; k < s.NN; k += N) if (s.NV[k] & 0x20000u) s.NV[k] = (s.NV[k] & 0xFFFFu) | 0x10000u;
        sy.sync();
    }
    return false;
}
// The list, once the webs are known. (Of an entry only the first edge into it is asked: RP.)
template <class SY>
__host__ __device__ __noinline__ uint32_t vr_changes(SY& sy, VrS& s, uint32_t lane, const uint32_t* FL, const uint32_t* RP, const uint32_t* PM) {
    uint32_t cnt = 0u, at = 0u;
    for (int fill = 0; fill < 2; fill++) {
        if (fill) { at = vr_scan(sy, s, lane, cnt, s.ntr); if (s.ntr == 0u) return VR_OK; s.TL = s.get(2u * s.ntr); s.TX = s.get(s.ntr); s.TN = s.get(s.m); if (s.full()) return VR_ROOM; }
        vr_edges(s, PM, false, [&](uint32_t b, uint32_t t, uint32_t o, uint32_t i, uint32_t) {
            const uint32_t x = s.INT[i]; const bool po = (s.NV[o] & 0x10000u) != 0u, pi = (s.NV[x] & 0x10000u) != 0u;
            if (po == pi) return;
            const bool in = FL[i] != 3u && vr_entry_ok(s, t, po);
            if (in && RP[i] != o) return;
            if (!fill) { cnt++; return; }
            s.TL[2u * at] = s.WEB[po ? x : o] | ((in ? (po ? VR_T_IN_LD : VR_T_IN_ST) : vr_end_ok(s, b, po)) << 28);
            s.TL[2u * at + 1u] = in ? s.BS[t] : s.BS[b + 1u] - 1u;
            at++;
        });
    }
    sy.sync();
    const uint32_t N = VrLanes<SY>::N;
    for (uint32_t i = lane; i < s.m; i += N) s.TN[i] = 0u;
    sy.sync();
    for (uint32_t k = lane; k < s.ntr; k += N) s.TX[k] = vr_xchg(&s.TN[s.TL[2u * k + 1u]], k + 1u);
    sy.sync();
    return VR_OK;
}
// Is change k made, now that the registers are known? (Not of a web that stayed in memory, nor a store of what memory has.)
__host__ __device__ __forceinline__ bool vr_change(const VrS& s, uint32_t k) {
    const uint32_t w = s.TL[2u * k] & 0xFFFFFFFu, f = s.WF[w];
    if ((f & 0xFFu) >= 16u) return false;
    return VR_T_LOAD(s.TL[2u * k] >> 28) || (s.DW[w] != 0u && !(f & VR_SAVEDEF));
}
// The ops of these changes for op i, those in front of it or those behind it.
__host__ __device__ inline IrOp vr_home(const VrS& s, uint32_t w, bool store);
template <class FN>
__host__ __device__ __forceinline__ void vr_each_change(const VrS& s, uint32_t i, uint32_t from, uint32_t to, FN fn) {      // from, to: kinds of place
    if (!s.ntr || !s.TN[i]) return;
    for (uint32_t p = from; p <= to; p++)
        for (uint32_t last = 0u;;) {           // (by their numbers: the order in the chain is a matter of timing)
            uint32_t k1 = 0xFFFFFFFFu;
            for (uint32_t k = s.TN[i]; k; k = s.TX[k - 1u]) if (k > last && k < k1 && (s.TL[2u * (k - 1u)] >> 28) == p) k1 = k;
            if (k1 == 0xFFFFFFFFu) break;
            last = k1;
            if (vr_change(s, k1 - 1u)) fn(s.TL[2u * (k1 - 1u)] & 0xFFFFFFFu, !VR_T_LOAD(p));
        }
}

// ---- webs: nodes, edges, lists, weights ----
template <class SY>
__host__ __device__ __noinline__ uint32_t vr_webs(SY& sy, VrS& s, uint32_t lane) {
    const uint32_t N = VrLanes<SY>::N, W = s.WV;
    s.CS = s.get(s.cl * s.NS + 1u); s.INB = s.get(s.B + 1u); s.OB = s.get(s.B + 1u); s.REC = s.get(4u * s.m);
    if (s.full()) return VR_ROOM;
    uint32_t cnt = 0u, all, bad = 0u;
    for (uint32_t b = s.b0; b < s.b1; b++) for (uint32_t w = 0; w < W; w++) cnt += vr_popc(s.LIN[b * W + w]);
    uint32_t r = vr_scan(sy, s, lane, cnt, all);
    for (uint32_t b = s.b0; b < s.b1; b++) { s.INB[b] = r; for (uint32_t w = 0; w < W; w++) r += vr_popc(s.LIN[b * W + w]); }
    const uint32_t nin = all + 1u;
    sy.sync();
    cnt = vr_walk<VR_COUNT>(s, lane, 0u, bad);
    if (sy.any(bad != 0u)) return VR_WALK;
    const uint32_t id0 = vr_scan(sy, s, lane, cnt, s.NN);
    s.id0 = id0;
    const uint32_t NN = s.NN;
    if (NN == 0u) return VR_NOTHING;
    s.NP = s.get(NN); s.NV = s.get(NN); s.WEB = s.get(NN); s.LST = s.get(NN);
    const uint32_t top1 = s.top;
    uint32_t* const P = s.get(NN); s.INT = s.get(nin);      // (only until the webs are known)
    if (s.full()) return VR_ROOM;
    vr_walk<VR_BUILD>(s, lane, id0, bad);
    for (uint32_t k = lane; k < NN; k += N) P[k] = k;
    if (sy.any(bad != 0u)) return VR_WALK;
    sy.sync();
    uint32_t *FL = nullptr, *RP = nullptr, *PM = nullptr;      // PM: slots with a node that has to be in memory
    s.ntr = 0u;
    if ((s.mode & VR_SPLIT) && s.NS) {
        FL = s.get(nin); RP = s.get(nin); PM = s.get(W);
        if (s.full()) return VR_ROOM;
        for (uint32_t w = lane; w < W; w += N) PM[w] = 0u;
        sy.sync();
        for (uint32_t k = lane; k < NN; k += N) { const uint32_t v = s.NV[k]; if ((v & 0x10000u) && (v & 0xFFFFu) >= 16u) { const uint32_t x = v & 0xFFFFu; vr_or(&PM[x >> 5], 1u << (x & 31u)); } }
        sy.sync();
        if (!vr_split(sy, s, lane, nin, FL, PM)) FL = nullptr;
    }
    if (!FL) vr_edges(s, nullptr, false, [&](uint32_t, uint32_t, uint32_t o, uint32_t i, uint32_t) { vr_join(P, o, s.INT[i]); });
    else {
        for (uint32_t k = lane; k < nin; k += N) RP[k] = 0xFFFFFFFFu;
        sy.sync();
        vr_edges(s, PM, true, [&](uint32_t, uint32_t, uint32_t o, uint32_t i, uint32_t) { vr_join(P, o, s.INT[i]); });
        vr_edges(s, PM, false, [&](uint32_t, uint32_t, uint32_t o, uint32_t i, uint32_t) { vr_min(&RP[i], o); });
        sy.sync();
        vr_edges(s, PM, false, [&](uint32_t, uint32_t t, uint32_t o, uint32_t i, uint32_t) {
            const uint32_t x = s.INT[i]; const bool po = (s.NV[o] & 0x10000u) != 0u;
            if (po == ((s.NV[x] & 0x10000u) != 0u)) vr_join(P, o, x);
            else if (FL[i] != 3u && vr_entry_ok(s, t, po)) vr_join(P, o, RP[i]);      // (one load or store for all edges into the block: one register)
        });
    }
    sy.sync();
    for (uint32_t k = lane; k < NN; k += N) s.WEB[k] = vr_find(P, k);
    sy.sync();
    // webs are numbered in the order of their smallest nodes
    const uint32_t ck = (NN + N - 1u) / N, k0 = lane * ck < NN ? lane * ck : NN, k1 = k0 + ck < NN ? k0 + ck : NN;
    cnt = 0u;
    for (uint32_t k = k0; k < k1; k++) if (s.WEB[k] == k) cnt++;
    r = vr_scan(sy, s, lane, cnt, s.nweb);
    for (uint32_t k = k0; k < k1; k++) if (s.WEB[k] == k) P[k] = r++;
    sy.sync();
    for (uint32_t k = lane; k < NN; k += N) s.WEB[k] = P[s.WEB[k]];
    sy.sync();
    if (FL) { const uint32_t e = vr_changes(sy, s, lane, FL, RP, PM); if (e != VR_OK) return e; }
    if (!s.ntr) s.top = top1;
    else if (top1 + 3u * s.ntr + s.m + 12u <= (uint32_t)(s.TL - s.A)) {     // (down over what was only needed until here)
        s.top = top1;
        uint32_t *const tl = s.get(2u * s.ntr), *const tx = s.get(s.ntr), *const tn = s.get(s.m);
        for (uint32_t k = lane; k < 2u * s.ntr; k += N) tl[k] = s.TL[k];
        for (uint32_t k = lane; k < s.ntr; k += N) tx[k] = s.TX[k];
        for (uint32_t i = lane; i < s.m; i += N) tn[i] = s.TN[i];
        s.TL = tl; s.TX = tx; s.TN = tn;
        sy.sync();
    }
    const uint32_t nw = s.nweb;
    s.LSB = s.get(nw + 1u); s.WT = s.get(nw); s.WF = s.get(nw); s.DW = s.get(nw); s.HM = s.get(nw);
    uint32_t* const C = s.get(nw);      // (the next stage's space again)
    if (s.full()) return VR_ROOM;
    for (uint32_t w = lane; w < nw; w += N) { s.LSB[w] = 0u; s.WT[w] = 0u; s.WF[w] = 0u; s.DW[w] = 0u; s.HM[w] = 0u; C[w] = 0u; }
    sy.sync();
    // flags, the nodes of each web (LSB[w] .. LSB[w + 1]), weights
    for (uint32_t k = lane; k < NN; k += N) {
        const uint32_t w = s.WEB[k], v = s.NV[k], x = v & 0xFFFFu;
        vr_add(&s.LSB[w], 1u);
        const uint32_t hi = s.NP[k] >> 16;
        vr_or(&s.WF[w], (x << 16) | (x < 16u ? x : VR_MEM) | ((v & 0x10000u) ? VR_PIN : 0u) | ((hi >= s.m || s.BI[hi] != s.BI[(s.NP[k] & 0xFFFFu) - ((s.NP[k] & 0xFFFFu) ? 1u : 0u)]) ? VR_EDGE : 0u));
    }
    sy.sync();
    const uint32_t cw = (nw + N - 1u) / N, w0 = lane * cw < nw ? lane * cw : nw, w1 = w0 + cw < nw ? w0 + cw : nw;
    cnt = 0u;
    for (uint32_t w = w0; w < w1; w++) cnt += s.LSB[w];
    r = vr_scan(sy, s, lane, cnt, all);
    for (uint32_t w = w0; w < w1; w++) { const uint32_t c = s.LSB[w]; s.LSB[w] = r; r += c; }
    if (lane == 0u) s.LSB[nw] = NN;
    sy.sync();
    for (uint32_t k = lane; k < NN; k += N) { const uint32_t w = s.WEB[k]; s.LST[s.LSB[w] + vr_add(&C[w], 1u)] = k; }
    for (uint32_t i = s.c0; i < s.c1; i++) {
        uint32_t* q = s.REC + 4u * i;
        for (uint32_t h = 0; h < 4u; h++) if (q[h]) {
            const uint32_t w = s.WEB[q[h] - 1u];
            q[h] = w + 1u;
            vr_add(&s.WT[w], VR_W(s.FQ[i]));
        }
        VrOp d; vr_decode(s, s.Q[i], d);
        if (d.f & VR_D1) vr_add(&s.DW[q[0] - 1u], VR_W(s.FQ[i]));
        if (d.f & VR_D2) vr_add(&s.DW[q[1] - 1u], VR_W(s.FQ[i]));
        if (d.slot && d.st) vr_add(&s.DW[q[3] - 1u], VR_W(s.FQ[i]));
    }
    sy.sync();
    if (s.ntr) {        // what the loads and stores cost comes off the weight
        for (uint32_t w = lane; w < nw; w += N) C[w] = 0u;
        sy.sync();
        for (uint32_t k = lane; k < s.ntr; k += N) { const uint32_t w = s.TL[2u * k] & 0xFFFFFFFu; if (VR_T_LOAD(s.TL[2u * k] >> 28) || s.DW[w]) vr_add(&C[w], VR_W(s.FQ[s.TL[2u * k + 1u]])); }
        sy.sync();
        for (uint32_t w = lane; w < nw; w += N) s.WT[w] = s.WT[w] > C[w] ? s.WT[w] - C[w] : 0u;
        sy.sync();
    }
    s.top = (uint32_t)(C - s.A);
    return VR_OK;
}

// The registers that cost nothing (more).
__host__ __device__ __forceinline__ uint32_t vr_free(const VrS& s) { return (O2_CALLER_SAVED | s.saved) & VR_GP; }

// ---- addresses of locals ----
// `lea r,[rbp - 2512]` once in front of a loop, and r (or the slot of the parameter of a function that was taken in) holds it for all of it: a register that can be
// had for nothing. A web whose every definition is the same `lea`, or a copy, a load or a store of such a web, is gone when everything that reads it can do
// without: an access names the frame itself, a copy becomes the `lea`. Returns whether the code has changed; then liveness and webs are made anew.
// V[w]: the `lea` (its op + 1, of equal ones the first), ~0 nothing seen yet, 0 something else. K[w]: must stay. Both only go one way, so the order of the lanes does not matter.
__host__ __device__ __forceinline__ bool vr_isaddr(const IrOp& o) { return o.op == IR_LEA && o.r2 == RBP && !ir_has_idx(o) && !(o.flags & 0x30u) && o.aux != 0u && o.aux < 0x80000000u; }
__host__ __device__ __forceinline__ bool vr_deref(const IrOp& o, bool& st) {      // a plain access, its base the second operand (st: the first)
    const uint32_t w = vr_acc(o.op, st);
    if (o.op == IR_MOVSD_MX || o.op == IR_MOVSS_MX) st = true; else if (o.op == IR_MOVSD_XM || o.op == IR_MOVSS_XM) st = false; else if (!w) return false;
    return !ir_has_idx(o) && !(o.flags & 0x30u);
}
template <class SY>
__host__ __device__ __noinline__ bool vr_addrs(SY& sy, VrS& s, uint32_t lane) {
    const uint32_t N = VrLanes<SY>::N, top0 = s.top, nw = s.nweb;
    uint32_t any = 0u;
    for (uint32_t i = s.c0; i < s.c1 && !any; i++) { const uint32_t q = s.REC[4u * i]; if (q && vr_isaddr(s.Q[i]) && !(s.WF[q - 1u] & VR_PIN)) any = 1u; }
    if (!sy.any(any != 0u)) return false;
    uint32_t *const V = s.get(nw), *const K = s.get(nw), *const D = s.get(nw), *const X = s.get(nw);
    if (s.full()) { s.top = top0; return false; }
    for (uint32_t w = lane; w < nw; w += N) { V[w] = (s.WF[w] & VR_PIN) ? 0u : ~0u; K[w] = 0u; }
    sy.sync();
    bool more = true;
    for (uint32_t it = 0u; more; it++) {
        if (it >= 64u) { s.top = top0; return false; }
        uint32_t ch = 0u;
        const auto meet = [&](uint32_t w, uint32_t c) {
            if (c == ~0u) return;
            for (;;) {
                const uint32_t v = vr_or(&V[w], 0u); uint32_t z = c;
                if (v == c || v == 0u) return;
                if (v != ~0u && c != 0u) { const IrOp a = s.Q[v - 1u], b = s.Q[c - 1u]; z = (a.imm == b.imm && a.aux == b.aux) ? (v < c ? v : c) : 0u; if (z == v) return; }
                if (vr_cas(&V[w], v, z) == v) { ch = 1u; return; }
            }
        };
        for (uint32_t i = s.c0; i < s.c1; i++) {
            const IrOp o = s.Q[i]; const uint32_t* q = s.REC + 4u * i;
            if (!(q[0] | q[1] | q[3])) continue;
            VrOp d; vr_decode(s, o, d);
            if ((d.f & VR_D1) && q[0]) {
                uint32_t c = 0u;
                if (vr_isaddr(o)) c = i + 1u;
                else if (o.op == IR_MOV_RR64 && q[1]) c = V[q[1] - 1u];
                else if (o.op == IR_MOV_RM64 && q[3]) c = V[q[3] - 1u];
                meet(q[0] - 1u, c);
            }
            if ((d.f & VR_D2) && q[1]) meet(q[1] - 1u, 0u);
            if (d.slot && d.st && q[3]) meet(q[3] - 1u, o.op == IR_MOV_MR64 && q[1] ? V[q[1] - 1u] : 0u);
        }
        more = sy.any(ch != 0u);
    }
    for (uint32_t w = lane; w < nw; w += N) {
        if (V[w] == ~0u) V[w] = 0u;
        if (V[w]) { const IrOp a = s.Q[V[w] - 1u]; D[w] = (uint32_t)a.imm; X[w] = a.aux; }
    }
    sy.sync();
    // what cannot do without its register
    more = true;
    for (uint32_t it = 0u; more; it++) {
        if (it >= 64u) { s.top = top0; return false; }
        uint32_t ch = 0u;
        const auto keep = [&](uint32_t w) { if (V[w] && !K[w]) { vr_or(&K[w], 1u); ch = 1u; } };
        for (uint32_t i = s.c0; i < s.c1; i++) {
            const IrOp o = s.Q[i]; const uint32_t* q = s.REC + 4u * i;
            if (!(q[0] | q[1] | q[2] | q[3])) continue;
            VrOp d; vr_decode(s, o, d);
            if ((d.f & VR_UI) && q[2]) keep(q[2] - 1u);
            bool st; const bool mem = vr_deref(o, st);
            if ((d.f & VR_U1) && q[0] && !(mem && st)) keep(q[0] - 1u);
            if ((d.f & VR_U2) && q[1]) {
                const uint32_t w = q[1] - 1u;
                if (!V[w] || o.op == IR_MOV_RR64) {}
                else if (d.slot && d.st && o.op == IR_MOV_MR64 && q[3]) { const uint32_t z = q[3] - 1u; if (!V[z] || K[z]) keep(w); }
                else if (o.op == IR_LEA && !ir_has_idx(o) && !(o.flags & 0x30u)) {
                    int32_t cd; uint32_t cs; o2_lea_cover(IrOp{IR_LEA, 0, RBP, 0, X[w], (uint64_t)(int64_t)(int32_t)D[w]}, cd, cs);
                    if (o2_lea_aux((int32_t)D[w] + (int32_t)(int64_t)o.imm, cd, cs) == 0u) keep(w);
                } else if (!(mem && !st)) keep(w);
            }
            if (d.slot && !d.st && q[3] && o.op != IR_MOV_RM64) keep(q[3] - 1u);
        }
        more = sy.any(ch != 0u);
    }
    any = 0u;
    for (uint32_t w = lane; w < nw; w += N) if (V[w] && !K[w] && (s.LSB[w + 1u] - s.LSB[w] > 1u || (s.WF[w] & VR_EDGE))) any = 1u;     // (inside a block the registers suffice)
    if (!sy.any(any != 0u)) { s.top = top0; return false; }
    for (uint32_t i = s.c0; i < s.c1; i++) {
        IrOp o = s.Q[i]; const uint32_t* q = s.REC + 4u * i;
        if (!(q[0] | q[1] | q[3])) continue;
        VrOp d; vr_decode(s, o, d);
        const auto gone = [&](uint32_t h) { return q[h] && V[q[h] - 1u] && !K[q[h] - 1u]; };
        const auto lea = [&](uint32_t w) { o = gone(0u) ? IrOp{IR_NOP, 0, 0, o.flags, 0u, 0ull} : IrOp{IR_LEA, o.r1, RBP, o.flags, X[w], (uint64_t)(int64_t)(int32_t)D[w]}; };
        bool st; const bool mem = vr_deref(o, st);
        if (d.slot && gone(3u)) { if (d.st) o = IrOp{IR_NOP, 0, 0, o.flags, 0u, 0ull}; else lea(q[3] - 1u); }
        else if (vr_isaddr(o) && gone(0u)) o = IrOp{IR_NOP, 0, 0, o.flags, 0u, 0ull};
        else if (o.op == IR_MOV_RR64 && (d.f & VR_U2) && gone(1u)) lea(q[1] - 1u);
        else if (o.op == IR_LEA && (d.f & VR_U2) && gone(1u)) {
            const uint32_t w = q[1] - 1u; int32_t cd; uint32_t cs; o2_lea_cover(IrOp{IR_LEA, 0, RBP, 0, X[w], (uint64_t)(int64_t)(int32_t)D[w]}, cd, cs);
            const int32_t at = (int32_t)D[w] + (int32_t)(int64_t)o.imm;
            o.r2 = RBP; o.imm = (uint64_t)(int64_t)at; o.aux = o2_lea_aux(at, cd, cs);
        } else if (mem && st && (d.f & VR_U1) && gone(0u)) { o.r1 = RBP; o.imm = (uint64_t)((int64_t)o.imm + (int64_t)(int32_t)D[q[0] - 1u]); }
        else if (mem && !st && (d.f & VR_U2) && gone(1u)) { o.r2 = RBP; o.imm = (uint64_t)((int64_t)o.imm + (int64_t)(int32_t)D[q[1] - 1u]); }
        else continue;
        s.Q[i] = o;
    }
    sy.sync();
    s.top = top0;
    return true;
}

// ---- occupation: BZ[g] = registers taken at gap g (low half by webs, high half by ops that destroy them); OWN = by which web ----
__host__ __device__ __forceinline__ uint32_t& vr_own(const VrS& s, uint32_t r, uint32_t g) { return s.OWN[r * (s.m + 1u) + g]; }
// The points of web w, shared out over the lanes: with fewer nodes than lanes several lanes take turns in each node.
template <class SY, class FN>
__host__ __device__ __forceinline__ void vr_points(const VrS& s, uint32_t lane, uint32_t w, FN fn) {
    const uint32_t N = VrLanes<SY>::N, a = s.LSB[w], nn = s.LSB[w + 1u] - a;
    uint32_t x = a + lane, g0 = 0u, st = 1u, sx = N;
    if (nn < N && nn) { st = N / nn; x = a + lane % nn; g0 = lane / nn; sx = nn; if (g0 >= st) return; }
    for (; x < a + nn; x += sx) {
        const uint32_t p = s.NP[s.LST[x]];
        for (uint32_t g = (p & 0xFFFFu) + g0; g <= (p >> 16); g += st) fn(g);
    }
}
template <class SY>
__host__ __device__ inline void vr_put(SY& sy, VrS& s, uint32_t lane, uint32_t w, uint32_t c) {
    vr_points<SY>(s, lane, w, [&](uint32_t g) { vr_or(&s.BZ[g], 1u << c); vr_own(s, c, g) = w + 1u; });
    if (lane == 0u) s.WF[w] = (s.WF[w] & ~0xFFu) | c;
    sy.sync();
}
template <class SY>
__host__ __device__ inline void vr_take(SY& sy, VrS& s, uint32_t lane, uint32_t w, uint32_t c) {
    vr_points<SY>(s, lane, w, [&](uint32_t g) { vr_and(&s.BZ[g], ~(1u << c)); vr_own(s, c, g) = 0u; });
    if (lane == 0u) s.WF[w] = (s.WF[w] | 0xFFu) & ~(VR_SAVE | VR_SAVEDEF);
    sy.sync();
}
// Registers taken by others somewhere in web w (own: the register w has now, or 0).
template <class SY>
__host__ __device__ inline uint32_t vr_taken(SY& sy, VrS& s, uint32_t lane, uint32_t w, uint32_t own) {
    uint32_t t = 0u;
    vr_points<SY>(s, lane, w, [&](uint32_t g) { const uint32_t z = s.BZ[g]; t |= (z & ~own) | (z >> 16); });
    return sy.or_all(t & 0xFFFFu) | ~VR_GP;
}

// VR_RAREA zeroed words in which the lanes add up something between this call and the next barrier; to be read behind it. Three areas
// take turns: one is being read, one written, and lane 0 clears the third for the next call, so that no barrier is needed for that.
__host__ __device__ __forceinline__ uint32_t* vr_area(VrS& s, uint32_t lane) {
    uint32_t* const a = s.R + VR_RSORT + VR_RAREA * (s.turn % 3u);
    s.turn++;
    if (lane == 0u) { uint32_t* const z = s.R + VR_RSORT + VR_RAREA * (s.turn % 3u); for (uint32_t k = 0; k < VR_RAREA; k++) z[k] = 0u; }
    return a;
}
// What it costs to have web w in each register (c[0..15], accesses by frequency): nothing, or saving it around the ops that overwrite the
// register. Returns the registers other webs hold somewhere in w (own: as above); their c is meaningless.
template <class SY>
__host__ __device__ __noinline__ uint32_t vr_cost(SY& sy, VrS& s, uint32_t lane, uint32_t w, uint32_t own, uint32_t* c) {
    const uint32_t N = VrLanes<SY>::N;
    uint32_t t = 0u, hi = 0u;
    for (uint32_t r = 0; r < 16u; r++) c[r] = 0u;
    vr_points<SY>(s, lane, w, [&](uint32_t g) {
            const uint32_t z = s.BZ[g];
            t |= z & ~own;
            uint32_t h = z >> 16;
            if (!h) return;
            hi |= h;
            const uint32_t f = VR_W(s.FQ[g - 1u]);
            while (h) { const uint32_t r = vr_low(h); h &= h - 1u; c[r] += f; }
    });
    uint32_t* const R = vr_area(s, lane);
    t = (t & 0xFFFFu) | (hi << 16);
    if (t) vr_or(&R[16], t);
    if (hi) for (uint32_t r = 0; r < 16u; r++) if (c[r]) vr_add(&R[r], c[r]);
    sy.sync();
    t = R[16]; hi = t >> 16; t = (t & 0xFFFFu) | (~VR_GP & 0xFFFFu);
    for (uint32_t r = 0; r < 16u; r++) { const uint32_t a = R[r]; c[r] = a + (a < s.DW[w] ? a : s.DW[w]); }
    if ((s.mode & VR_NOSAVE) || ((s.WF[w] >> 16) < 16u && (s.mode & VR_NOCLAIM))) return t | hi;     // (no place to save it)
    return t;
}

__host__ __device__ __forceinline__ bool vr_is_copy(const IrOp& o) { return o.op == IR_MOV_RR64 || o.op == IR_MOV_RR32; }
// Two webs that had better have one register (numbers + 1; b = 0: none), and what that saves: a copy, a load or a store, a step to another register.
__host__ __device__ __forceinline__ uint32_t vr_pair(const VrS& s, uint32_t i, uint32_t& a, uint32_t& b) {
    const IrOp& o = s.Q[i]; const uint32_t *q = s.REC + 4u * i, f = VR_W(s.FQ[i]);
    a = b = 0u;
    if (vr_is_copy(o)) { a = q[0]; b = q[1]; }
    else if (q[3]) { a = q[3]; b = q[0] ? q[0] : q[1]; }
    else if ((s.mode & VR_STEP) && (o.op == IR_LEA || o.op == IR_LEA32) && !ir_has_idx(o) && f >= VR_ENTRY_W) { a = q[0]; b = q[1]; if (!a || a == b) b = 0u; return f >> 2; }
    if (!a || a == b) b = 0u;
    return f;
}

template <class SY>
__host__ __device__ __noinline__ uint32_t vr_tables(SY& sy, VrS& s, uint32_t lane) {
    const uint32_t N = VrLanes<SY>::N, m1 = s.m + 1u;
    s.BZ = s.get(m1); s.OWN = s.get(16u * m1); s.ADB = s.get(s.nweb + 1u); s.ORD = s.get(s.nweb); s.MK = s.get(s.nweb);
    if (s.full()) return VR_ROOM;
    for (uint32_t g = lane; g < m1; g += N) { s.BZ[g] = 0u; for (uint32_t r = 0; r < 16u; r++) vr_own(s, r, g) = 0u; }
    for (uint32_t k = lane; k <= s.nweb; k += N) { s.ADB[k] = 0u; if (k < s.nweb) s.MK[k] = 0u; }
    sy.sync();
    for (uint32_t i = s.c0; i < s.c1; i++) {
        const IrOp o = s.Q[i];
        VrOp d; vr_decode(s, o, d);
        if (d.fd) vr_or(&s.BZ[i + 1u], d.fd << 16);
    }
    if (lane == 0u) for (uint32_t k = 0; k < 3u * VR_RAREA; k++) s.R[VR_RSORT + k] = 0u;
    s.turn = 0u;
    const bool scratch = !(s.mode & VR_KEEP);
    for (uint32_t k = lane; k < s.NN; k += N) {
        const uint32_t w = s.WEB[k], f = s.WF[w], c = f & 0xFFu, p = s.NP[k];
        if (c >= 16u || (scratch && !(f & VR_PIN))) continue;
        for (uint32_t g = p & 0xFFFFu; g <= (p >> 16); g++) { vr_or(&s.BZ[g], 1u << c); vr_own(s, c, g) = w + 1u; }
    }
    sy.sync();
    // (a pinned web that an op writes without naming it lies on that op's own mark)
    if (scratch) { for (uint32_t k = lane; k < s.nweb; k += N) if (!(s.WF[k] & VR_PIN)) s.WF[k] |= 0xFFu; }
    // copies: both webs of each, at both
    for (uint32_t i = s.c0; i < s.c1; i++) {
        uint32_t a, b; vr_pair(s, i, a, b);
        if (b) { vr_add(&s.ADB[a - 1u], 1u); vr_add(&s.ADB[b - 1u], 1u); }
    }
    sy.sync();
    const uint32_t ck = (s.nweb + N - 1u) / N, k0 = lane * ck < s.nweb ? lane * ck : s.nweb, k1 = k0 + ck < s.nweb ? k0 + ck : s.nweb;
    uint32_t cnt = 0u;
    for (uint32_t k = k0; k < k1; k++) cnt += s.ADB[k];
    uint32_t r = vr_scan(sy, s, lane, cnt, s.nadj);
    s.ADJ = s.get(2u * s.nadj + 1u);
    if (s.full()) return VR_ROOM;
    for (uint32_t k = k0; k < k1; k++) { r += s.ADB[k]; s.ADB[k] = r; }     // filled from the end: then ADB[k] is the start
    if (lane == 0u) s.ADB[s.nweb] = s.nadj;
    sy.sync();
    for (uint32_t i = s.c0; i < s.c1; i++) {
        uint32_t a, b; const uint32_t f = vr_pair(s, i, a, b);
        if (!b) continue;
        uint32_t x = vr_add(&s.ADB[a - 1u], 0xFFFFFFFFu) - 1u; s.ADJ[2u * x] = b - 1u; s.ADJ[2u * x + 1u] = f;
        x = vr_add(&s.ADB[b - 1u], 0xFFFFFFFFu) - 1u;          s.ADJ[2u * x] = a - 1u; s.ADJ[2u * x + 1u] = f;
    }
    sy.sync();
    return VR_OK;
}

// ---- a slot in the register it is copied from ----
// `mov [s],rdi`, and the value pass lets the ops behind it read rdi as long as it is there: two webs for one value, and two registers. The slot gets rdi
// itself if nothing else needs rdi as long as the slot lives, and if the two are equal wherever both live: the slot is written only by copies of
// this rdi then, and rdi is not written at all. The other web is pinned (a parameter, a result), so it never moves, and the slot is pinned from here on.
__host__ __device__ __noinline__ bool vr_shares(const VrS& s, uint32_t w, uint32_t p, uint32_t c) {
    const bool w8 = (s.SD[(s.WF[w] >> 16) - 16u] & 7u) == 3u;
    if (!w8 && s.MK[p]) return false;      // (the copy clears the upper half)
    bool both = false;
    for (uint32_t x = s.LSB[w]; x < s.LSB[w + 1u]; x++) {
        const uint32_t q = s.NP[s.LST[x]];
        for (uint32_t g = q & 0xFFFFu; g <= (q >> 16); g++) {
            const uint32_t z = s.BZ[g];
            if (((z >> 16) >> c) & 1u) return false;
            if (!((z >> c) & 1u)) continue;
            if (vr_own(s, c, g) != p + 1u || g == 0u) return false;
            both = true;
            const uint32_t i = g - 1u, *e = s.REC + 4u * i;
            VrOp d; vr_decode(s, s.Q[i], d);
            if (((d.f & VR_D1) && e[0] == p + 1u) || ((d.f & VR_D2) && e[1] == p + 1u) || ((d.fd >> c) & 1u)) return false;
            if (d.slot && d.st && e[3] == w + 1u && !(e[1] == p + 1u && s.Q[i].op == (w8 ? IR_MOV_MR64 : IR_MOV_MR32))) return false;
        }
    }
    return both;       // (never at the same time: the usual way finds that register as well)
}
template <class SY>
__host__ __device__ __noinline__ void vr_share(SY& sy, VrS& s, uint32_t lane) {
    const uint32_t N = VrLanes<SY>::N;
    for (uint32_t i = s.c0; i < s.c1; i++) {      // MK: pinned webs whose upper half something reads
        const uint32_t u = o2_upper_any(s.Q[i]), *q = s.REC + 4u * i;
        if (!u) continue;
        for (uint32_t t = u & s.BZ[i] & 0xFFFFu; t; t &= t - 1u) { const uint32_t o = vr_own(s, vr_low(t), i); if (o) vr_or(&s.MK[o - 1u], 1u); }
        (void)q;
    }
    sy.sync();
    const uint32_t ck = (s.nweb + N - 1u) / N, k0 = lane * ck < s.nweb ? lane * ck : s.nweb, k1 = k0 + ck < s.nweb ? k0 + ck : s.nweb;
    uint32_t cnt = 0u, nc;
    for (uint32_t w = k0; w < k1; w++) {
        s.ORD[w] = 0xFFFFFFFFu;
        if ((s.WF[w] & VR_PIN) || (s.WF[w] >> 16) < 16u || s.WT[w] == 0u) continue;
        uint32_t best = 0u, p = 0u;
        for (uint32_t x = s.ADB[w]; x < s.ADB[w + 1u]; x++) {      // (the heaviest, of equals the first web: the list has no fixed order)
            const uint32_t o = s.ADJ[2u * x], f = s.WF[o], g = s.ADJ[2u * x + 1u];
            if ((f & VR_PIN) && !(f & VR_SHARED) && (f & 0xFFu) < 16u && ((VR_GP >> (f & 15u)) & 1u) && (g > best || (g == best && o < p))) { best = g; p = o; }
        }
        if (best && vr_shares(s, w, p, s.WF[p] & 0xFFu)) { s.ORD[w] = p; cnt++; }
    }
    sy.sync();
    if (s.ntr) { for (uint32_t k = lane; k < s.ntr; k += N) if (VR_T_LOAD(s.TL[2u * k] >> 28)) s.ORD[s.TL[2u * k] & 0xFFFFFFFu] = 0xFFFFFFFFu; sy.sync(); }   // (written by a load there)
    cnt = 0u;
    for (uint32_t w = k0; w < k1; w++) if (s.ORD[w] != 0xFFFFFFFFu) cnt++;
    uint32_t at = vr_scan(sy, s, lane, cnt, nc);
    for (uint32_t w = k0; w < k1; w++) s.MK[w] = 0u;
    sy.sync();
    for (uint32_t w = k0; w < k1; w++) if (s.ORD[w] != 0xFFFFFFFFu) s.MK[at++] = w;
    sy.sync();
    for (uint32_t k = 0; k < nc; k++) {             // one after the other: two of them may want the same register
        const uint32_t w = s.MK[k], p = s.ORD[w], c = s.WF[p] & 0xFFu;
        uint32_t bad = 0u;
        for (uint32_t x = s.LSB[w] + lane; x < s.LSB[w + 1u]; x += N) {
            const uint32_t q = s.NP[s.LST[x]];
            for (uint32_t g = q & 0xFFFFu; g <= (q >> 16); g++) if (((s.BZ[g] >> c) & 1u) && vr_own(s, c, g) != p + 1u) bad = 1u;
        }
        if (sy.any(bad != 0u)) continue;
        for (uint32_t x = s.LSB[w] + lane; x < s.LSB[w + 1u]; x += N) {
            const uint32_t q = s.NP[s.LST[x]];
            for (uint32_t g = q & 0xFFFFu; g <= (q >> 16); g++) if (vr_own(s, c, g) != p + 1u) { vr_or(&s.BZ[g], 1u << c); vr_own(s, c, g) = w + 1u; }
        }
        if (lane == 0u) s.WF[w] = (s.WF[w] & ~0xFFu) | c | VR_PIN | VR_SHARED;
        sy.sync();
    }
    for (uint32_t k = lane; k < nc; k += N) s.MK[k] = 0u;
    sy.sync();
}


// The register whose owners along w weigh least, freed: they go to their frame slots. Only owners that have one, and weigh less than `gain`
// together. MK: a word per web, zero in between. VR_MEM: there is none.
template <class SY>
__host__ __device__ __noinline__ uint32_t vr_displace(SY& sy, VrS& s, uint32_t lane, uint32_t w, uint32_t gain) {
    const uint32_t N = VrLanes<SY>::N, e = s.LSB[w + 1u];
    uint32_t ok = vr_free(s), no = 0u;
    if (lane == 0u) for (uint32_t r = 0; r < 16u; r++) s.R[r] = 0u;
    #define VR_EACH_OWNER(mask, ...) for (uint32_t x = s.LSB[w] + lane; x < e; x += N) { \
            const uint32_t p = s.NP[s.LST[x]]; \
            for (uint32_t g = p & 0xFFFFu; g <= (p >> 16); g++) { uint32_t t = s.BZ[g] & (mask); \
                while (t) { const uint32_t r = vr_low(t); t &= t - 1u; const uint32_t o = vr_own(s, r, g) - 1u; __VA_ARGS__; } } }
    for (uint32_t x = s.LSB[w] + lane; x < e; x += N) { const uint32_t p = s.NP[s.LST[x]]; for (uint32_t g = p & 0xFFFFu; g <= (p >> 16); g++) no |= s.BZ[g] >> 16; }
    VR_EACH_OWNER(ok, if ((s.WF[o] & VR_PIN) || (s.WF[o] >> 16) < 16u) no |= 1u << r)
    ok &= ~sy.or_all(no);
    if (!ok) return VR_MEM;
    VR_EACH_OWNER(ok, if (vr_or(&s.MK[o], 1u) == 0u) vr_add(&s.R[r], s.WT[o] < 0x4000000u ? s.WT[o] : 0x4000000u))
    sy.sync();
    uint32_t best = VR_MEM, bw = gain;
    for (uint32_t r = 0; r < 16u; r++) if (((ok >> r) & 1u) && s.R[r] < bw) { best = r; bw = s.R[r]; }
    sy.sync();
    VR_EACH_OWNER(ok, s.MK[o] = 0u)
    sy.sync();
    while (best != VR_MEM) {
        uint32_t f = 0u;      // the owner with the smallest number
        VR_EACH_OWNER(1u << best, if (~o > f) f = ~o)
        f = sy.max_all(f);
        if (!f) break;
        vr_take(sy, s, lane, ~f, best);
    }
    #undef VR_EACH_OWNER
    return best;
}

// A web of one node that does not reach into the next block concerns nobody outside its block.
__host__ __device__ __forceinline__ bool vr_is_local(const VrS& s, uint32_t w) { return s.LSB[w + 1u] - s.LSB[w] == 1u && !(s.WF[w] & VR_EDGE); }
// The webs in the order in which they are served: most accesses per occupied point first, in VR_BUCKETS steps of a factor of
// sqrt(2), smaller number first within a step.
template <class SY>
__host__ __device__ __noinline__ void vr_order(SY& sy, VrS& s, uint32_t lane, bool by_weight) {
    const uint32_t M = VrLanes<SY>::N, N = M < 32u ? M : 32u, NN = s.nweb;     // (32 lanes sort, the first of every M / 32)
    const bool on = lane % (M / N) == 0u; const uint32_t ln = lane / (M / N);
    const uint32_t ck = (NN + N - 1u) / N, k0 = !on ? NN : ln * ck < NN ? ln * ck : NN, k1 = k0 + ck < NN ? k0 + ck : NN;
    uint32_t* const H = s.R + 64u * ln;
    if (on) for (uint32_t h = 0; h < VR_BUCKETS; h++) H[h] = 0u;
    if (!by_weight) for (uint32_t k = lane; k < s.NN; k += M) { const uint32_t p = s.NP[k]; vr_add(&s.MK[s.WEB[k]], (p >> 16) - (p & 0xFFFFu) + 1u); }      // (points a web occupies)
    sy.sync();
    for (int pass = 0; pass < 2; pass++) {
        for (uint32_t k = k0; k < k1; k++) {
            if ((s.WF[k] & VR_PIN) || (vr_is_local(s, k) && (s.WF[k] & 0xFFu) != VR_MEM)) continue;
            uint64_t v = s.WT[k];
            if (!by_weight) {
                const uint32_t len = s.MK[k];
                v = (v << 4) / (len ? len : 1u);
            }
            uint32_t e = 0u; while ((v >> e) > 3u) e++;
            uint32_t h = 2u * e + ((uint32_t)(v >> e) & 1u) + 1u;
            if (h >= VR_BUCKETS) h = VR_BUCKETS - 1u;
            h = VR_BUCKETS - 1u - h;
            // (values without a frame slot of their own come first: a slot can wait for what they leave; before them those that found no
            //  place the time before)
            if (!by_weight) h = (h >> 1) + ((s.WF[k] >> 16) < 16u ? 0u : VR_BUCKETS / 2u);
            if (s.WF[k] & VR_FIRST) h = 0u; else if (h == 0u) h = 1u;
            if (pass == 0) H[h]++; else s.ORD[H[h]++] = k;
        }
        sy.sync();
        if (pass == 0) {
            // starts: everything in earlier steps, and this step in earlier lanes
            uint32_t st[VR_BUCKETS], t = 0u;
            for (uint32_t h = 0; h < VR_BUCKETS; h++) for (uint32_t l = 0; l < N; l++) { if (l == ln) st[h] = t; t += s.R[64u * l + h]; }
            s.nw = t;
            sy.sync();
            if (on) for (uint32_t h = 0; h < VR_BUCKETS; h++) H[h] = st[h];
            sy.sync();
        }
    }
    if (!by_weight) { for (uint32_t k = lane; k < NN; k += M) s.MK[k] = 0u; sy.sync(); }
}

// What the copies of web w would save in each register: SC[0..15], in every lane's view the same.
template <class SY>
__host__ __device__ inline void vr_score(SY& sy, VrS& s, uint32_t lane, uint32_t w, uint32_t* out) {
    const uint32_t a = s.ADB[w], b = s.ADB[w + 1u];
    for (uint32_t r = 0; r < 16u; r++) out[r] = 0u;
    if (b - a <= 64u) {          // (few: every lane by itself, which needs no barrier)
        for (uint32_t x = a; x < b; x++) { const uint32_t c = s.WF[s.ADJ[2u * x]] & 0xFFu; if (c < 16u) out[c] += s.ADJ[2u * x + 1u]; }
        return;
    }
    uint32_t* const SC = s.R;
    if (lane == 0u) for (uint32_t r = 0; r < 16u; r++) SC[r] = 0u;
    sy.sync();
    for (uint32_t x = a + lane; x < b; x += VrLanes<SY>::N) {
        const uint32_t c = s.WF[s.ADJ[2u * x]] & 0xFFu;
        if (c < 16u) vr_add(&SC[c], s.ADJ[2u * x + 1u]);
    }
    sy.sync();
    for (uint32_t r = 0; r < 16u; r++) out[r] = SC[r];
    sy.sync();
}

// The register in `avail` that costs least (c: saving, or null), copies that disappear (sc) counted against it. Costs must stay below `gain`.
#define VR_ENTRY (2u * VR_ENTRY_W)     // a store and a load at the ends of the function
__host__ __device__ inline uint32_t vr_choose(const VrS& s, uint32_t avail, const uint32_t* sc, const uint32_t* c, uint32_t gain, uint32_t& cost) {
    static const uint8_t pref[14] = {RAX, RCX, RDX, RSI, RDI, R8, R9, R10, R11, RBX, R12, R13, R14, R15};
    uint32_t best = VR_MEM; int64_t bv = 0;
    cost = 0u;
    for (uint32_t k = 0; k < 14u; k++) {
        const uint32_t r = pref[k], bit = 1u << r;
        if (!(avail & bit)) continue;
        uint32_t x = c ? c[r] : 0u;
        if (bit & O2_CALLEE_SAVED & ~s.saved) { if (s.mode & VR_NOCLAIM) continue; x += VR_ENTRY; }
        if (x && x + (x >> 2) >= gain) continue;
        const int64_t v = (int64_t)x - (int64_t)sc[r];
        if (best == VR_MEM || v < bv) { best = r; bv = v; cost = x; }
    }
    return best;
}

// The callee-saved registers an attempt may take without paying for them. None: what the older slot stage gave away is not in use any more when everything
// is assigned anew, and its saves go if nobody takes the register. Only the attempt that starts from the code as it is has them.
__host__ __device__ __forceinline__ uint32_t vr_paid(const VrS& s) { return (s.mode & (VR_KEEP | VR_NOCLAIM | VR_PAID)) ? s.saved0 : 0u; }

// Web w goes into register c, which costs saves if it is overwritten along the way.
template <class SY>
__host__ __device__ inline void vr_settle(SY& sy, VrS& s, uint32_t lane, uint32_t w, uint32_t c, uint32_t saves) {
    s.saved |= (1u << c) & O2_CALLEE_SAVED;
    if (saves) {
        const bool home = (s.WF[w] >> 16) < 16u && s.HM[w] == 0u;
        sy.sync();
        // (saves = reloads + the cheaper of stores in front and stores at the definitions)
        if (lane == 0u) s.WF[w] |= VR_SAVE | (saves > 2u * s.DW[w] ? VR_SAVEDEF : 0u);
        if (home) { s.nhome++; if (lane == 0u) s.HM[w] = s.nhome; }
    }
    vr_put(sy, s, lane, w, c);
}
#define VR_OWNERS 96u
// For a value that must have a register: one whose owners, however many, can all go, to other registers or to their frame slots; the one where
// that costs least accesses. Or VR_MEM.
template <class SY>
__host__ __device__ __noinline__ uint32_t vr_clear(SY& sy, VrS& s, uint32_t lane, uint32_t w, uint32_t most = 0xFFFFFFFFu) {      // most: what it may cost
    const uint32_t N = VrLanes<SY>::N, all = vr_free(s);
    uint32_t no = 0u;
    for (uint32_t x = s.LSB[w] + lane; x < s.LSB[w + 1u]; x += N) { const uint32_t p = s.NP[s.LST[x]]; for (uint32_t g = p & 0xFFFFu; g <= (p >> 16); g++) no |= s.BZ[g] >> 16; }
    no = sy.or_all(no);
    uint32_t best = VR_MEM, bl = most;
    for (uint32_t q = 0; q <= 16u; q++) {             // look at each register, from the last (least used), then clear the best
        const bool go = q == 16u || bl == 0u;
        const uint32_t r = go ? best : 15u - q;
        if (r == VR_MEM || (!go && !(((all & ~no) >> r) & 1u))) continue;
        uint32_t loss = 0u;
        // the owners: each one once into R[1 ..], counted in R[0]; then in the order of their numbers, which every lane finds by itself
        if (lane == 0u) s.R[0] = 0u;
        sy.sync();
        for (uint32_t x = s.LSB[w] + lane; x < s.LSB[w + 1u]; x += N) {
            const uint32_t p = s.NP[s.LST[x]];
            uint32_t was = 0u;
            for (uint32_t g = p & 0xFFFFu; g <= (p >> 16); g++) {
                const uint32_t o = vr_own(s, r, g);
                if (!o || o == was) continue;
                was = o;
                if (vr_or(&s.MK[o - 1u], 1u) == 0u) { const uint32_t at = vr_add(&s.R[0], 1u); if (at < VR_RSORT - 1u) s.R[1u + at] = o - 1u; }
            }
        }
        sy.sync();
        const uint32_t cnt = s.R[0];
        uint32_t own[VR_OWNERS];
        if (cnt <= VR_OWNERS) for (uint32_t k = 0; k < cnt; k++) { const uint32_t o = s.R[1u + k]; uint32_t q_ = k; while (q_ && own[q_ - 1u] > o) { own[q_] = own[q_ - 1u]; q_--; } own[q_] = o; }
        for (uint32_t k = lane; k < (cnt < VR_RSORT - 1u ? cnt : VR_RSORT - 1u); k += N) s.MK[s.R[1u + k]] = 0u;
        if (cnt >= VR_RSORT - 1u) for (uint32_t k = lane; k < s.nweb; k += N) s.MK[k] = 0u;
        sy.sync();
        if (cnt > VR_OWNERS) continue;
        for (uint32_t k = 0u; k < cnt; k++) {          // (they never meet each other, so each goes by itself)
            const uint32_t o = own[k];
            VR_COUNT_STEP(6);
            uint32_t c = VR_MEM, co[16], sc[16], cost = 0u;
            if (!(s.WF[o] & VR_PIN)) {
                const uint32_t to = vr_free(s) & ~vr_cost(sy, s, lane, o, 1u << r, co) & ~(1u << r);
                vr_score(sy, s, lane, o, sc);
                if (to) c = vr_choose(s, to, sc, co, (s.WF[o] >> 16) >= 16u ? s.WT[o] : 0xFFFFFFFFu, cost);
            }
            if (c == VR_MEM) cost = ((s.WF[o] & VR_PIN) || (s.WF[o] >> 16) < 16u) ? 0xFFFFFFFFu : s.WT[o];
            loss = (cost > 0x40000000u || loss > 0x40000000u) ? 0xFFFFFFFFu : loss + cost;
            if (!go && loss >= bl) { loss = 0xFFFFFFFFu; break; }
            if (!go) continue;
            vr_take(sy, s, lane, o, r);
            if (c != VR_MEM) vr_settle(sy, s, lane, o, c, co[c]);
        }
        if (go) return r;
        if (loss < bl) { bl = loss; best = r; }
    }
    return VR_MEM;
}

// No register is free for w: one of `cand` whose owners (at most two) can move to other registers. Returns it, freed, or VR_MEM.
// sw: what w saves in copies in each register, have: what it saves now; then only if that gains more than the owners lose.
template <class SY>
__host__ __device__ __noinline__ uint32_t vr_evict(SY& sy, VrS& s, uint32_t lane, uint32_t w, uint32_t cand, const uint32_t* sw = nullptr, uint32_t have = 0u) {
    const uint32_t N = VrLanes<SY>::N;
    uint32_t lo[16], hi[16], hard = 0u;
    for (uint32_t r = 0; r < 16u; r++) { lo[r] = 0xFFFFFFFFu; hi[r] = 0u; }
    vr_points<SY>(s, lane, w, [&](uint32_t g) {
            const uint32_t z = s.BZ[g];
            hard |= z >> 16;
            uint32_t t = z & cand;
            while (t) { const uint32_t r = vr_low(t); t &= t - 1u; const uint32_t o = vr_own(s, r, g); if (o < lo[r]) lo[r] = o; if (o > hi[r]) hi[r] = o; }
    });
    uint32_t* R = vr_area(s, lane);           // (the smallest owner as the largest complement)
    for (uint32_t r = 0; r < 16u; r++) if (hi[r]) { vr_max(&R[r], ~lo[r]); vr_max(&R[16u + r], hi[r]); }
    if (hard) vr_or(&R[32], hard);
    sy.sync();
    for (uint32_t r = 0; r < 16u; r++) { lo[r] = ~R[r]; hi[r] = R[16u + r]; }
    hard = R[32];
    uint32_t more = 0u;     // registers with a third owner
    vr_points<SY>(s, lane, w, [&](uint32_t g) {
            uint32_t t = s.BZ[g] & cand & ~more;
            while (t) { const uint32_t r = vr_low(t); t &= t - 1u; const uint32_t o = vr_own(s, r, g); if (o != lo[r] && o != hi[r]) more |= 1u << r; }
    });
    more = sy.or_all(more);
    const uint32_t ok = cand & ~hard & ~more;
    // Where each of these owners could go, all at once: the lanes share them out.
    uint32_t who[32], ne = 0u;
    for (uint32_t r = 0; r < 16u; r++) {
        if (!((ok >> r) & 1u) || hi[r] == 0u) continue;
        if ((s.WF[lo[r] - 1u] | s.WF[hi[r] - 1u]) & VR_PIN) continue;
        who[ne++] = ((lo[r] - 1u) << 4) | r; who[ne++] = ((hi[r] - 1u) << 4) | r;
    }
    if (!ne) return VR_MEM;
    R = vr_area(s, lane);
    for (uint32_t e = lane % ne; e < ne; e += N) {
        const uint32_t v = who[e] >> 4, own = 1u << (who[e] & 15u), share = N >= ne ? (N - e + ne - 1u) / ne : 1u;     // lanes on this one
        uint32_t t = 0u;
        for (uint32_t x = s.LSB[v] + (N >= ne ? lane / ne : 0u); x < s.LSB[v + 1u]; x += share) {
            const uint32_t p = s.NP[s.LST[x]];
            for (uint32_t g = p & 0xFFFFu; g <= (p >> 16); g++) { const uint32_t z = s.BZ[g]; t |= (z & ~own) | (z >> 16); }
        }
        if (t) vr_or(&R[e], t & 0xFFFFu);
    }
    sy.sync();
    for (uint32_t e = 0; e < ne; e += 2u) {
        const uint32_t r = who[e] & 15u, a = who[e] >> 4, b = who[e + 1u] >> 4;
        const uint32_t fa = vr_free(s) & ~R[e] & ~(1u << r), fb = vr_free(s) & ~R[e + 1u] & ~(1u << r);
        if (!fa || !fb) continue;
        uint32_t sc[16], x, cb = VR_MEM, loss;
        vr_score(sy, s, lane, a, sc);
        const uint32_t ca = vr_choose(s, fa, sc, nullptr, 0u, x);
        loss = sc[r] > sc[ca] ? sc[r] - sc[ca] : 0u;
        if (a != b) {
            vr_score(sy, s, lane, b, sc);
            cb = vr_choose(s, fb, sc, nullptr, 0u, x);    // (a and b shared r, so they never meet)
            loss += sc[r] > sc[cb] ? sc[r] - sc[cb] : 0u;
        }
        if (sw && sw[r] <= have + loss) continue;         // more copies would come back than go
        sy.sync();       // (b's score has read a's register)
        vr_take(sy, s, lane, a, r); vr_put(sy, s, lane, a, ca);
        if (a != b) { vr_take(sy, s, lane, b, r); vr_put(sy, s, lane, b, cb); }
        return r;
    }
    return VR_MEM;
}

// The webs inside one block, every block by itself: most webs of a function, all at once. Nobody else touches the block's gaps, the
// colours of webs that span blocks do not change meanwhile, and a copy's two webs are in the same block or span blocks.
// again: they have registers, and move where more copies disappear.
// Is what is written in front of point g a word loaded through a pointer? (With all loads, or all values, programs got worse: fewer registers stay free.)
__host__ __device__ inline bool vr_loaded(const VrS& s, uint32_t g) {
    if (g == 0u) return false;
    const IrOp& o = s.Q[g - 1u]; bool st; const uint32_t w = vr_acc(o.op, st);
    return w != 0u && !st && o.r2 != RBP && o.r2 != RSP && !ir_has_idx(o) && w == 4u;
}
template <class SY>
__host__ __device__ __noinline__ void vr_local(SY& sy, VrS& s, uint32_t lane, bool again) {
    for (uint32_t b = s.b0; b < s.b1; b++) {
        const uint32_t k1 = (b + 1u < s.B) ? s.OB[b + 1u] : s.NN;
        uint32_t nx[16];      // the next place behind where each register is written
        for (uint32_t r = 0; r < 16u; r++) nx[r] = 0xFFFFu;
        for (uint32_t k = s.OB[b]; k < k1; k++) {          // (from the block's end backward: what the walk numbered)
            const uint32_t w = s.WEB[k], f = s.WF[w], c = f & 0xFFu;
            if ((f & VR_PIN) || !vr_is_local(s, w) || (c < 16u) != again) continue;
            const uint32_t g0 = s.NP[k] & 0xFFFFu, g1 = s.NP[k] >> 16, own = again ? 1u << c : 0u;
            uint32_t sc[16];
            for (uint32_t r = 0; r < 16u; r++) sc[r] = 0u;
            for (uint32_t x = s.ADB[w]; x < s.ADB[w + 1u]; x++) { const uint32_t p = s.WF[s.ADJ[2u * x]] & 0xFFu; if (p < 16u) sc[p] += s.ADJ[2u * x + 1u]; }
            uint32_t t = ~VR_GP;
            if (again) { for (uint32_t r = 0; r < 16u; r++) if (sc[r] <= sc[c]) t |= 1u << r; if ((t & 0xFFFFu) == 0xFFFFu) continue; }
            for (uint32_t g = g0; g <= g1; g++) { const uint32_t z = s.BZ[g]; t |= (z & ~own) | (z >> 16); }
            uint32_t cost;
            uint32_t to = vr_choose(s, ~t & vr_free(s), sc, nullptr, 0u, cost);
            if ((s.mode & VR_LATE) && !again && to < 16u && ((O2_CALLER_SAVED >> to) & 1u) && vr_loaded(s, g0)) {
                static const uint16_t TIER[2] = {(1u << RAX) | (1u << RCX) | (1u << RDX) | (1u << RSI) | (1u << RDI), (1u << R8) | (1u << R9) | (1u << R10) | (1u << R11)};
                const uint32_t tier = (TIER[0] >> to) & 1u ? TIER[0] : TIER[1];       // (the others are left for the loop stages)
                for (uint32_t m = ~t & VR_GP & tier; m; m &= m - 1u) { const uint32_t r = vr_low(m); if (sc[r] == sc[to] && nx[r] > nx[to]) to = r; }
            }
            if (to < 16u) nx[to] = g0;
            if (to == VR_MEM) continue;
            for (uint32_t g = g0; g <= g1; g++) {
                if (again) { s.BZ[g] &= ~own; vr_own(s, c, g) = 0u; }
                s.BZ[g] |= 1u << to; vr_own(s, to, g) = w + 1u;
            }
            s.WF[w] = (s.WF[w] & ~0xFFu) | to;
            if (again) for (uint32_t x = s.ADB[w]; x < s.ADB[w + 1u]; x++) if (s.WF[s.ADJ[2u * x]] & VR_IDLE) vr_and(&s.WF[s.ADJ[2u * x]], ~VR_IDLE);
        }
    }
    sy.sync();
}

// False: a value that cannot live in memory found no register (only when starting from nothing).
template <class SY>
__host__ __device__ __noinline__ bool vr_assign(SY& sy, VrS& s, uint32_t lane) {
    for (uint32_t k = 0; k < s.nw; k++) {
        const uint32_t w = s.ORD[k];
        if ((s.WF[w] & 0xFFu) != VR_MEM || s.WT[w] == 0u) continue;
        const bool slot = (s.WF[w] >> 16) >= 16u;
        VR_COUNT_STEP(0);
        const uint32_t gain = slot ? s.WT[w] : 0xFFFFFFFFu;
        uint32_t c = VR_MEM, sc[16], co[16], cost = 0u;
        const uint32_t avail = ~vr_cost(sy, s, lane, w, 0u, co) & VR_GP;
        if (avail) { vr_score(sy, s, lane, w, sc); c = vr_choose(s, avail, sc, co, gain, cost); }
        if (c == VR_MEM || cost > (gain >> 2)) {
            VR_COUNT_STEP(1); if (c == VR_MEM) VR_COUNT_STEP(2);
            const uint32_t e = vr_evict(sy, s, lane, w, vr_free(s));
            if (e != VR_MEM) { c = e; co[c] = 0u; }
        }
        if (c == VR_MEM && !(s.mode & VR_NODISP) && gain >= 2u * VR_ENTRY) { VR_COUNT_STEP(3); c = vr_displace(sy, s, lane, w, slot ? gain - (gain >> 2) : 0xFFFFFFFFu); if (c != VR_MEM) co[c] = 0u; }
        // (a slot that is worth it as well, except in the longest functions: it looks at every owner of every register)
        if (c == VR_MEM && slot && (s.mode & VR_REPACK) && gain >= 2u * VR_ENTRY && s.m < VR_REPACK_MAX) { VR_COUNT_STEP(5); c = vr_clear(sy, s, lane, w, gain >> 1); if (c != VR_MEM) co[c] = 0u; }
        if (c == VR_MEM && !slot) { VR_COUNT_STEP(5); c = vr_clear(sy, s, lane, w); if (c != VR_MEM) co[c] = 0u; }
#ifdef VR_WHY
        if (c == VR_MEM && !slot && getenv("VR_SIZES")) vr_stuck(s, w);
#endif
        if (c == VR_MEM) { if (slot) continue; if (lane == 0u) s.WF[w] |= VR_FIRST; sy.sync(); return false; }
        vr_settle(sy, s, lane, w, c, co[c]);
    }
    return true;
}

// Web w goes where it costs least, copies that disappear included; true if it moved.
template <class SY>
__host__ __device__ __noinline__ bool vr_move(SY& sy, VrS& s, uint32_t lane, uint32_t w) {
    const uint32_t c = s.WF[w] & 0xFFu;
    if (c >= 16u || (s.ADB[w] == s.ADB[w + 1u] && !(s.WF[w] & VR_SAVE))) return false;
    uint32_t sc[16], want = 0u;
    vr_score(sy, s, lane, w, sc);
    for (uint32_t r = 0; r < 16u; r++) if (sc[r] > sc[c]) want |= 1u << r;
    if (s.WF[w] & VR_SAVE) want = 0xFFFFu;
    want &= vr_free(s) & ~(1u << c);
    if (!want) return false;
    uint32_t co[16], cost;
    const uint32_t taken = vr_cost(sy, s, lane, w, 1u << c, co), blocked = (s.WF[w] & VR_SAVE) ? 0u : want & taken;
    want &= ~taken;
    if (!want && !blocked) return false;
    uint32_t to = vr_choose(s, want, sc, co, 0xFFFFFFFFu, cost);
    if (to == VR_MEM && blocked) {        // others may make room for it
        to = vr_evict(sy, s, lane, w, blocked, sc, sc[c]);
        if (to == VR_MEM) return false;
        co[to] = 0u;
    } else if (to == VR_MEM || (int64_t)co[to] - (int64_t)sc[to] >= (int64_t)co[c] - (int64_t)sc[c]) return false;
    vr_take(sy, s, lane, w, c); vr_settle(sy, s, lane, w, to, co[to]);
    return true;
}
// Every web goes where it costs least.
template <class SY>
__host__ __device__ __noinline__ void vr_coalesce(SY& sy, VrS& s, uint32_t lane, int passes) {
    for (int pass = 0; pass < passes; pass++) {
        // Which ones could gain at all: every lane looks at its own share. (A web that only could after another has moved waits for the next pass.)
        uint32_t cnt = 0u, nc;
        const uint32_t N = VrLanes<SY>::N, ck = (s.nw + N - 1u) / N, k0 = lane * ck < s.nw ? lane * ck : s.nw, k1 = k0 + ck < s.nw ? k0 + ck : s.nw;
        for (int fill = 0; fill < 2; fill++) {
            uint32_t at = fill ? vr_scan(sy, s, lane, cnt, nc) : 0u;
            for (uint32_t k = k0; k < k1; k++) {
                const uint32_t w = s.ORD[k], c = s.WF[w] & 0xFFu;
                if (c >= 16u || (s.WF[w] & VR_IDLE)) continue;
                bool may = (s.WF[w] & VR_SAVE) != 0u;
                if (!may && s.ADB[w] != s.ADB[w + 1u]) {
                    uint32_t sc[16];
                    for (uint32_t r = 0; r < 16u; r++) sc[r] = 0u;
                    for (uint32_t x = s.ADB[w]; x < s.ADB[w + 1u]; x++) { const uint32_t p = s.WF[s.ADJ[2u * x]] & 0xFFu; if (p < 16u) sc[p] += s.ADJ[2u * x + 1u]; }
                    uint32_t want = 0u; bool much = false;
                    for (uint32_t r = 0; r < 16u; r++) if (sc[r] > sc[c]) { want |= 1u << r; if (sc[r] - sc[c] >= VR_ENTRY_W) much = true; }
                    want &= vr_free(s);
                    // (not worth others' moving, and short enough to see by oneself whether the register is free)
                    if (want && !much && s.LSB[w + 1u] - s.LSB[w] <= 32u) for (uint32_t x = s.LSB[w]; x < s.LSB[w + 1u]; x++) {
                        const uint32_t p = s.NP[s.LST[x]];
                        for (uint32_t g = p & 0xFFFFu; g <= (p >> 16); g++) { const uint32_t z = s.BZ[g]; want &= ~z; }
                    }
                    may = want != 0u;
                }
                if (may) { if (fill) s.MK[at++] = w; else cnt++; }
            }
        }
        sy.sync();
        bool any = false;
        for (uint32_t k = 0; k < nc; k++) {
            const uint32_t w = s.MK[k];
            VR_COUNT_STEP(4);
            const bool moved = vr_move(sy, s, lane, w);
            any |= moved;
            if (!moved) { if (lane == 0u) s.WF[w] |= VR_IDLE; }
            else for (uint32_t x = s.ADB[w] + lane; x < s.ADB[w + 1u]; x += N) vr_and(&s.WF[s.ADJ[2u * x]], ~VR_IDLE);
            sy.sync();
        }
        for (uint32_t k = lane; k < nc; k += N) s.MK[k] = 0u;
        sy.sync();
        if (!any) break;
    }
}

// ---- a slot that stayed in memory, read from a register all the same ----
// Behind a store or a load of the slot a register has its value. The loads behind it in the same block read that register, if it or another one is free
// so long and nothing writes the slot or the register in between. The webs are all placed by now: a web of this block may change its register, all others stay.
// (A store that is read back at once makes what follows wait for it.) Each block by itself.
// (A slot that has to be in memory because its address is out as well, up to anything that could write it: all but what is known to be harmless.)
__host__ __device__ __noinline__ bool vr_writes(const VrS& s, const IrOp& o, int64_t lo, int64_t hi) {      // may o write bytes [lo, hi) of the frame, whose address may be out?
    if (ir_is_mem_op(o.op) || o.op == IR_LEA) {
        bool st; vr_acc(o.op, st);
        if (o.op == IR_MOVSD_MX || o.op == IR_MOVSS_MX) st = true;
        if (o.op >= IR_K_FIRST && o.op <= IR_K_LAST) return true;
        if (!st) return false;
        if (o.r1 != RBP || ir_has_idx(o)) return true;
        int64_t l, h; bool t; vr_bytes(o, l, h, t);
        return l == 0 || (l < hi && h > lo);
    }
    if (o.op == IR_NOP || (o.op == IR_FRAME_KILL && o.r1 != 2u)) return false;
    if (o.op == IR_VEX) return (o.aux & VX_STORE) != 0u;
    const O2Du du = o2_du(o);
    return !(du.prop & O2P_PURE) || (du.prop & (O2P_CALL | O2P_BAIL));
}
__host__ __device__ __noinline__ void vr_near_from(VrS& s, uint32_t i, uint32_t e) {
    const uint32_t* q = s.REC + 4u * i;
    VrOp d; vr_decode(s, s.Q[i], d);
    const uint32_t w = q[3] - 1u, rw = (d.st ? q[1] : q[0]) - 1u;
    const uint8_t kind = s.Q[i].op;
    const uint32_t wl = s.SD[(s.WF[w] >> 16) - 16u] & 7u;
    if (!d.st && !(wl == 3u && kind == IR_MOV_RM64) && !(wl == 2u && kind == IR_MOV_RM32)) return;
    const bool out = (s.WF[w] & VR_PIN) != 0u;
    const int64_t lo = -(int64_t)(s.SD[(s.WF[w] >> 16) - 16u] >> 3) * 4 - 4, hi = lo + (1 << wl);
    uint32_t at[8], n = 0u;
    for (uint32_t k = i + 1u; k < e && n < 8u; k++) {
        const uint32_t* p = s.REC + 4u * k;
        VrOp x; vr_decode(s, s.Q[k], x);
        if (p[3] == w + 1u) { if (x.st) break; if (s.NR[k] == 0u) at[n++] = k; }
        else if (out && vr_writes(s, s.Q[k], lo, hi)) break;
        if (((x.f & VR_D1) && p[0] == rw + 1u) || ((x.f & VR_D2) && p[1] == rw + 1u) || (x.slot && x.st && p[3] == rw + 1u)) break;      // (the op itself may still read it)
    }
    const uint32_t c0 = s.WF[rw] & 0xFFu;
    const bool may = !(s.WF[rw] & (VR_PIN | VR_STAYS)) && vr_is_local(s, rw);
    for (; n; n--) {
        const uint32_t last = at[n - 1u];
        uint32_t t = ~vr_free(s), own = 0u;      // not free (but for rw itself)
        for (uint32_t g = i + 1u; g <= last; g++) {
            const uint32_t z = s.BZ[g];
            t |= (z & 0xFFFFu) | (z >> 16);
            if (((z >> c0) & 1u) && vr_own(s, c0, g) != rw + 1u) own = 1u;
            if ((z >> 16 >> c0) & 1u) own = 1u;
        }
        uint32_t c = c0;
        if (own) {
            if (!may) continue;
            const uint32_t nd = s.NP[s.LST[s.LSB[rw]]];
            for (uint32_t g = nd & 0xFFFFu; g <= (nd >> 16); g++) { const uint32_t z = s.BZ[g]; t |= (z & 0xFFFFu) | (z >> 16); }
            t |= 1u << c0;
            uint32_t sc = 0u;      // (not away from a register that a copy wants)
            for (uint32_t x = s.ADB[rw]; x < s.ADB[rw + 1u]; x++) if ((s.WF[s.ADJ[2u * x]] & 0xFFu) == c0) sc += s.ADJ[2u * x + 1u];
            if (sc || !(~t & 0xFFFFu)) continue;
            c = vr_low(~t & 0xFFFFu);
            for (uint32_t g = nd & 0xFFFFu; g <= (nd >> 16); g++) { s.BZ[g] = (s.BZ[g] & ~(1u << c0)) | (1u << c); vr_own(s, c0, g) = 0u; vr_own(s, c, g) = rw + 1u; }
            s.WF[rw] = (s.WF[rw] & ~0xFFu) | c;
        }
        for (uint32_t g = i + 1u; g <= last; g++) { s.BZ[g] |= 1u << c; vr_own(s, c, g) = rw + 1u; }
        for (uint32_t k = 0; k < n; k++) s.NR[at[k]] = c + 1u;
        vr_or(&s.WF[rw], VR_STAYS);
        return;
    }
}
template <class SY>
__host__ __device__ __noinline__ void vr_near(SY& sy, VrS& s, uint32_t lane, uint32_t* VO) {      // VO: slots of volatile objects, which are read as often as the source says
    for (uint32_t i = s.c0; i < s.c1; i++) s.NR[i] = 0u;
    for (uint32_t w = lane; w < s.WV; w += VrLanes<SY>::N) VO[w] = 0u;
    sy.sync();
    for (uint32_t i = s.c0; i < s.c1; i++) if (s.Q[i].op == IR_FRAME_KILL && s.Q[i].r1 == 2u) {
        int64_t l, h; vr_addr(s.Q[i], l, h);
        vr_overlap(s, l, h, [&](uint32_t v, bool) { vr_or(&VO[v >> 5], 1u << (v & 31u)); });
    }
    sy.sync();
    for (uint32_t b = s.b0; b < s.b1; b++) {
        const uint32_t e = s.BS[b + 1u];
        for (uint32_t i = s.BS[b]; i + 1u < e; i++) {
            const uint32_t* q = s.REC + 4u * i;
            if (!q[3] || s.NR[i]) continue;
            const uint32_t f = s.WF[q[3] - 1u];
            const uint32_t v = f >> 16;
            if ((f & 0xFFu) != VR_MEM || ((VO[v >> 5] >> (v & 31u)) & 1u)) continue;
            VrOp d; vr_decode(s, s.Q[i], d);
            const uint32_t r = d.st ? q[1] : q[0];
            if (!r || (s.WF[r - 1u] & 0xFFu) >= 16u || (s.WF[r - 1u] & VR_SHARED)) continue;
            vr_near_from(s, i, e);
        }
    }
    sy.sync();
}

// ---- the new code into ops[0 .. m'), NOPs behind it ----
// The webs that op i makes the registers in the result lose (they are saved around it).
__host__ __device__ inline uint32_t vr_lost(const VrS& s, uint32_t i, const VrOp& d) {
    uint32_t t = d.fd, m = 0u;
    while (t) {
        const uint32_t r = vr_low(t); t &= t - 1u;
        const uint32_t o = vr_own(s, r, i + 1u);
        if (o && (s.WF[o - 1u] & VR_SAVE) && (s.WF[o - 1u] & 0xFFu) == r) m |= 1u << r;
    }
    return m;
}
// The web that op i writes and that is stored there (+ 1).
__host__ __device__ inline uint32_t vr_wrsave(const VrS& s, uint32_t i, const uint32_t* q, const VrOp& d) {
    if (s.Q[i].op == IR_JTAB) return 0u;      // (its table follows directly, and what it writes is dead)
    const uint32_t w = (d.f & VR_D1) ? q[0] : (d.f & VR_D2) ? q[1] : (d.slot && d.st) ? q[3] : 0u;
    return (w && (s.WF[w - 1u] & VR_SAVEDEF)) ? w : 0u;
}
// Its access to memory: a load into or a store from its register.
__host__ __device__ inline IrOp vr_home(const VrS& s, uint32_t w, bool store) {
    const uint32_t v = s.WF[w] >> 16; const uint8_t c = (uint8_t)(s.WF[w] & 0xFFu);
    int32_t d; uint32_t wl = 3u;
    if (v < 16u) d = -(int32_t)(s.frame + 8u * s.HM[w]); else { d = -(int32_t)((s.SD[v - 16u] >> 3) * 4u) - 4; wl = s.SD[v - 16u] & 7u; }
    static const uint8_t LD[4] = {IR_MOVZX_RM8, IR_MOVZX_RM16, IR_MOV_RM32, IR_MOV_RM64}, ST[4] = {IR_MOV_MR8, IR_MOV_MR16, IR_MOV_MR32, IR_MOV_MR64};
    return store ? IrOp{ST[wl], RBP, c, 0u, 0u, (uint64_t)(int64_t)d} : IrOp{LD[wl], c, RBP, 0u, 0u, (uint64_t)(int64_t)d};
}
// ---- callee-saved registers, saved only where they are needed ----
// RS[b]: the registers (five bits) that are saved while control is in block b. It begins as the registers the block uses and grows: an edge into such
// a block from outside must take a store, one out of it a load, and where no op can stand on the edge (the taken side of a conditional jump to a
// label others reach, a jump table), or the edge runs more often than the function is entered, the block at the other end joins. What comes
// out is unique, whatever the order. A register whose region reaches the entry, or that needs too many places, is saved at the entry as ever.
// LZ[i], five bits each: store and load at the label in front of op i, then store and load behind op i, then store and load between the label and op i
// (a block may be a single jump, with something to do on the edge that enters it and on the one that leaves it).
__host__ __device__ __forceinline__ uint32_t vr_five(uint32_t m) { return ((m >> RBX) & 1u) | ((m >> (R12 - 1u)) & 0x1Eu); }
__host__ __device__ inline bool vr_edge_ok(const VrS& s, const uint32_t* PR, uint32_t b, uint32_t h) {
    const IrOp o = s.Q[s.BS[b + 1u] - 1u];
    const bool table = o.op == IR_JTAB || (o.op == IR_JCC && o.r1 == IR_CC_JTAB);
    if (!h) return !table;
    return o.op == IR_JMP || PR[s.S2[b]] == 1u;
}
template <class SY>
__host__ __device__ __noinline__ uint32_t vr_lazy(SY& sy, VrS& s, uint32_t lane, bool may) {
    const uint32_t N = VrLanes<SY>::N;
    s.lazy = 0u; s.LZ = s.get(s.m);
    uint32_t *RS = s.get(s.B), *PR = s.get(s.B), *FW = s.get(s.B), *BW = s.get(s.B);
    if (s.full()) return VR_ROOM;
    for (uint32_t i = s.c0; i < s.c1; i++) s.LZ[i] = 0u;
    for (uint32_t b = s.b0; b < s.b1; b++) {
        uint32_t m = 0u;
        for (uint32_t i = s.BS[b]; i < s.BS[b + 1u]; i++) {
            m |= s.BZ[i];
            for (uint32_t h = 0; h < 4u; h++) { const uint32_t q = s.REC[4u * i + h], c = q ? s.WF[q - 1u] & 0xFFu : VR_MEM; if (c < 16u) m |= 1u << c; }
            if (s.NR != nullptr && s.NR[i]) m |= 1u << (s.NR[i] - 1u);      // (vr_near)
        }
        RS[b] = vr_five(m & O2_CALLEE_SAVED); PR[b] = 0u; FW[b] = 0u; BW[b] = 0u;
    }
    sy.sync();
    if (!may) return VR_OK;
    // (vr_split: what goes between a slot and a register at an edge reads or writes the register there; a load at the end of a block is for the next one)
    if (s.ntr) for (uint32_t b = s.b0; b < s.b1; b++) for (uint32_t i = s.BS[b]; i < s.BS[b + 1u]; i++) for (uint32_t k = s.TN[i]; k; k = s.TX[k - 1u]) {
        if (!vr_change(s, k - 1u)) continue;
        const uint32_t t = (s.TL[2u * (k - 1u)] >> 28) == VR_T_END_LD ? s.S1[b] : b, c = vr_five((1u << (s.WF[s.TL[2u * (k - 1u)] & 0xFFFFFFFu] & 0xFFu)) & O2_CALLEE_SAVED);
        if (c && t < s.B) vr_or(&RS[t], c);
    }
    sy.sync();
    for (uint32_t b = s.b0; b < s.b1; b++) { if (s.S1[b] < s.B) vr_add(&PR[s.S1[b]], 1u); if (s.S2[b] < s.B) vr_add(&PR[s.S2[b]], 1u); }
    sy.sync();
    // Two regions are looked at: the smallest one (VR_ISLES), which may be entered and left several times on one way through the function, and the one that
    // is entered at most once (never more than at the entry, if some way goes round it). By the frequencies the cheaper one is taken, for each register.
    uint32_t* const RI = (s.mode & VR_ISLES) ? s.get(s.B) : RS;
    if (s.full()) return VR_ROOM;
    uint32_t cost[2][10];
    #define VR_EACH5(mask, ...) for (uint32_t z = (mask); z; z &= z - 1u) { const uint32_t r = vr_low(z); __VA_ARGS__; }
    for (uint32_t once = (s.mode & VR_ISLES) ? 0u : 1u; once < 2u; once++) {
    for (uint32_t it = 0; ; it++) {
        if (it >= 400u) return VR_OK;
        uint32_t ch = 0u;
        for (uint32_t b = s.b0; b < s.b1; b++) for (uint32_t h = 0; h < 2u; h++) {
            const uint32_t t = h ? s.S2[b] : s.S1[b];
            if (t >= s.B) continue;
            const uint32_t x = RS[b], y = RS[t];
            if (x == y) continue;
            const uint32_t fb = s.FQ[s.BS[b + 1u] - 1u], ft = s.FQ[s.BS[t]];
            if (vr_edge_ok(s, PR, b, h) && (fb < ft ? fb : ft) <= VR_ENTRY_W) continue;
            if (y & ~x) vr_or(&RS[b], y & ~x);
            if (x & ~y) vr_or(&RS[t], x & ~y);
            ch = 1u;
        }
        if (once) {
        // (FW: a block control can come to after it was in the region, BW: one it can still get to the region from; a block that is both would
        //  have the register stored twice on one way through the function, so it joins as well)
        for (uint32_t b = s.b0; b < s.b1; b++) for (uint32_t h = 0; h < 2u; h++) {
            const uint32_t t = h ? s.S2[b] : s.S1[b];
            if (t >= s.B) continue;
            const uint32_t f = (RS[b] | FW[b]) & ~FW[t], g = (RS[t] | BW[t]) & ~BW[b];
            if (f) { vr_or(&FW[t], f); ch = 1u; }
            if (g) { vr_or(&BW[b], g); ch = 1u; }
        }
        for (uint32_t b = s.b0; b < s.b1; b++) { const uint32_t x = FW[b] & BW[b] & ~RS[b]; if (x) { vr_or(&RS[b], x); ch = 1u; } }
        }
        if (!sy.any(ch != 0u)) break;
    }
    // R[0..4]: what it costs, R[5..9]: at how many places
    if (lane == 0u) for (uint32_t r = 0; r < 10u; r++) s.R[r] = 0u;
    sy.sync();
    for (uint32_t b = s.b0; b < s.b1; b++) {
        const uint32_t e = s.BS[b + 1u] - 1u;
        if (s.Q[e].op == IR_RET) { const uint32_t f = s.FQ[e]; VR_EACH5(RS[b], vr_add(&s.R[r], f); vr_add(&s.R[5u + r], 1u)) }
        for (uint32_t h = 0; h < 2u; h++) {
            const uint32_t t = h ? s.S2[b] : s.S1[b];
            if (t >= s.B) continue;
            const uint32_t fb = s.FQ[e], ft = s.FQ[s.BS[t]], f = fb < ft ? fb : ft;
            VR_EACH5(RS[b] ^ RS[t], vr_add(&s.R[r], f); vr_add(&s.R[5u + r], 1u))
        }
    }
    sy.sync();
    for (uint32_t r = 0; r < 10u; r++) cost[once][r] = s.R[r];
    sy.sync();
    if (!once) for (uint32_t b = s.b0; b < s.b1; b++) RI[b] = RS[b];
    }
    if (s.mode & VR_ISLES) {
        uint32_t sm = 0u;                                     // registers that take the smallest region
        for (uint32_t r = 0; r < 5u; r++) if (cost[0][r] < cost[1][r] && cost[0][5u + r] <= 12u) { sm |= 1u << r; cost[1][r] = cost[0][r]; cost[1][5u + r] = cost[0][5u + r]; }
        for (uint32_t b = s.b0; b < s.b1; b++) RS[b] = (RS[b] & ~sm) | (RI[b] & sm);
        sy.sync();
    }
    const uint32_t entry = RS[0], all = vr_five(s.saved);
    for (uint32_t r = 0; r < 5u; r++) if (((all & ~entry) >> r) & 1u && cost[1][r] > 0u && cost[1][5u + r] <= 12u && (!(s.mode & VR_ISLES) || cost[1][r] <= VR_ENTRY)) s.lazy |= 1u << r;
    sy.sync();
    if (!s.lazy) return VR_OK;
    s.lhome = s.nhome + 1u;
    s.nhome += vr_popc(s.lazy);
    for (uint32_t b = s.b0; b < s.b1; b++) {
        const uint32_t e = s.BS[b + 1u] - 1u, x = RS[b] & s.lazy;
        if (s.Q[e].op == IR_RET) { const uint32_t i = (e > s.BS[b] && s.Q[e - 1u].op == IR_LEAVE) ? e - 1u : e; if (x) vr_or(&s.LZ[i], x << 25); }
        for (uint32_t h = 0; h < 2u; h++) {
            const uint32_t t = h ? s.S2[b] : s.S1[b];
            if (t >= s.B) continue;
            const uint32_t y = RS[t] & s.lazy, mv = (y & ~x) | ((x & ~y) << 5);
            if (!mv) continue;
            if (!h) vr_or(&s.LZ[e], mv << 10); else if (s.Q[e].op == IR_JMP) vr_or(&s.LZ[e], mv << 20); else vr_or(&s.LZ[s.BS[t]], mv);
        }
    }
    sy.sync();
    (void)N;
    return VR_OK;
}
// The store or load of callee-saved register number r (0..4).
__host__ __device__ inline IrOp vr_lazy_op(const VrS& s, uint32_t r, bool store) {
    static const uint8_t CSR[5] = {RBX, R12, R13, R14, R15};
    const int32_t d = -(int32_t)(s.frame + 8u * (s.lhome + vr_popc(s.lazy & ((1u << r) - 1u))));
    return store ? IrOp{IR_MOV_MR64, RBP, CSR[r], 0u, 0u, (uint64_t)(int64_t)d} : IrOp{IR_RESTORE64, CSR[r], RBP, 0u, 0u, (uint64_t)(int64_t)d};
}

// ---- stores in front of calls that change nothing ----
// A value that is saved around several calls is stored in front of each. Behind the first of them its place in memory has it until an op writes the value: in
// the blocks that are reached only that way the store goes. KN[i]: the registers that need no store at op i.
// The same numbers tell whether stores behind the definitions (VR_SAVEDEF) would be fewer.
template <class SY>
__host__ __device__ __noinline__ void vr_known(SY& sy, VrS& s, uint32_t lane) {
    const uint32_t N = VrLanes<SY>::N, top0 = s.top;
    s.KN = nullptr;
    uint32_t my = 0u, K;
    const uint32_t ck = (s.nweb + N - 1u) / N, k0 = lane * ck < s.nweb ? lane * ck : s.nweb, k1 = k0 + ck < s.nweb ? k0 + ck : s.nweb;
    for (uint32_t w = k0; w < k1; w++) if (s.WF[w] & VR_SAVE) my++;
    uint32_t at = vr_scan(sy, s, lane, my, K);
    if (K == 0u || s.ntr) return;
    const uint32_t W = (K + 31u) >> 5;
    if ((uint64_t)W * s.B * 3u > s.cap) return;
    uint32_t *const KN = s.get(s.m), *const NO = s.get(s.nweb), *const CO = s.get(K), *const IN = s.get(W * s.B), *const GE = s.get(W * s.B), *const KI = s.get(W * s.B), *const PR = s.get(s.B + 1u);
    if (s.full()) { sy.sync(); s.top = top0; return; }
    for (uint32_t w = k0; w < k1; w++) NO[w] = (s.WF[w] & VR_SAVE) ? ++at : 0u;
    for (uint32_t k = lane; k < K; k += N) CO[k] = 0u;
    for (uint32_t b = lane; b <= s.B; b += N) PR[b] = 0u;
    sy.sync();
    // fn(number, loses its register, is written) in the order of the code; stores stand in front of an op
    const auto each = [&](uint32_t i, auto fn) {
        VrOp d; vr_decode(s, s.Q[i], d);
        const uint32_t* q = s.REC + 4u * i;
        for (uint32_t t = vr_lost(s, i, d); t; t &= t - 1u) { const uint32_t r = vr_low(t); fn(NO[vr_own(s, r, i + 1u) - 1u] - 1u, 1u << r); }
        const uint32_t df[3] = {(d.f & VR_D1) ? q[0] : 0u, (d.f & VR_D2) ? q[1] : 0u, (d.slot && d.st) ? q[3] : 0u};
        for (uint32_t h = 0u; h < 3u; h++) if (df[h] && NO[df[h] - 1u]) fn(NO[df[h] - 1u] - 1u, 0u);
    };
    for (uint32_t b = s.b0; b < s.b1; b++) {
        uint32_t *const g = GE + W * b, *const k = KI + W * b;
        for (uint32_t w = 0u; w < W; w++) { IN[W * b + w] = ~0u; g[w] = 0u; k[w] = 0u; }
        for (uint32_t i = s.BS[b]; i < s.BS[b + 1u]; i++) each(i, [&](uint32_t n, uint32_t lost) { const uint32_t z = 1u << (n & 31u); if (lost) g[n >> 5] |= z; else { g[n >> 5] &= ~z; k[n >> 5] |= z; } });
        if (s.S1[b] < s.B) vr_or(&PR[s.S1[b]], 1u);
        if (s.S2[b] < s.B) vr_or(&PR[s.S2[b]], 1u);
    }
    sy.sync();
    for (uint32_t b = s.b0; b < s.b1; b++) if (b == 0u || !PR[b] || s.Q[s.BS[b]].op == IR_CLABEL) for (uint32_t w = 0u; w < W; w++) IN[W * b + w] = 0u;
    sy.sync();
    for (;;) {                  // (sets only shrink, so the end is the same whatever the order)
        uint32_t ch = 0u;
        for (uint32_t b = s.b0; b < s.b1; b++) for (uint32_t h = 0u; h < 2u; h++) {
            const uint32_t t = h ? s.S2[b] : s.S1[b];
            if (t >= s.B) continue;
            for (uint32_t w = 0u; w < W; w++) {
                const uint32_t o = (IN[W * b + w] & ~KI[W * b + w]) | GE[W * b + w];
                if (IN[W * t + w] & ~o) { vr_and(&IN[W * t + w], o); ch = 1u; }
            }
        }
        if (!sy.any(ch != 0u)) break;
    }
    for (uint32_t b = s.b0; b < s.b1; b++) {
        uint32_t* const v = IN + W * b;
        for (uint32_t i = s.BS[b]; i < s.BS[b + 1u]; i++) {
            uint32_t skip = 0u; const uint32_t f = VR_W(s.FQ[i]);
            each(i, [&](uint32_t n, uint32_t lost) {
                const uint32_t z = 1u << (n & 31u); uint32_t& x = v[n >> 5];
                if (lost) { if (x & z) skip |= lost; else vr_add(&CO[n], f); x |= z; } else x &= ~z;
            });
            KN[i] = skip;
        }
    }
    sy.sync();
    for (uint32_t w = k0; w < k1; w++) if (NO[w]) s.WF[w] = (s.WF[w] & ~VR_SAVEDEF) | (s.DW[w] && CO[NO[w] - 1u] > s.DW[w] ? VR_SAVEDEF : 0u);
    sy.sync();
    s.KN = KN;
}
// Places: PO[i] = where op i's stores begin. Returns false if the function has no room for them.
template <class SY>
__host__ __device__ __noinline__ uint32_t vr_places(SY& sy, VrS& s, uint32_t lane, uint32_t nsave, uint32_t& m2) {
    s.BI = s.get(s.m + 1u);
    if (s.full()) return VR_ROOM;
    uint32_t cnt = 0u, seen = 0u;
    for (uint32_t i = s.c0; i < s.c1; i++) {
        VrOp d; vr_decode(s, s.Q[i], d);
        const uint32_t* q = s.REC + 4u * i;
        const uint32_t l = vr_lost(s, i, d);
        uint32_t k = 1u, t = l;
        while (t) { const uint32_t r = vr_low(t); t &= t - 1u; k += (s.WF[vr_own(s, r, i + 1u) - 1u] & VR_SAVEDEF) || (s.KN && ((s.KN[i] >> r) & 1u)) ? 1u : 2u; seen++; }
        if (vr_wrsave(s, i, q, d)) k++;
        vr_each_change(s, i, VR_T_IN_ST, VR_T_END_LD, [&](uint32_t, bool) { k++; });
        k += vr_popc(s.LZ[i]);
        s.BI[i] = k; cnt += k;
    }
    uint32_t r = vr_scan(sy, s, lane, cnt, m2), a;
    for (uint32_t i = s.c0; i < s.c1; i++) { const uint32_t k = s.BI[i]; s.BI[i] = r; r += k; }
    if (lane == 0u) s.BI[s.m] = m2;
    vr_scan(sy, s, lane, seen, a);
    vr_scan(sy, s, lane, nsave, r);
    if (a != r) return VR_CHECK;                // the walk of the check and the tables see the same saves
    return m2 <= s.n ? VR_OK : VR_NOTHING;
}
template <class SY>
__host__ __device__ __noinline__ void vr_write(SY& sy, VrS& s, uint32_t lane, IrOp* ops, uint32_t* F, uint32_t c_s, uint32_t c_e, IrFuncMeta* fm, uint32_t m2) {
    for (uint32_t i = c_s; i < c_e; i++) { if (i >= m2) ops[i] = IrOp{IR_NOP, 0, 0, 0, 0u, 0ull}; if (F) F[i] = 0u; }   // (the facts were for the places of the old code)
    if (s.FW) sy.sync();
    uint32_t used = 0u;
    #define VR_COL(h) ((uint8_t)(s.WF[q[h] - 1u] & 0xFFu))
    for (uint32_t i = s.c0; i < s.c1; i++) {
        IrOp o = s.Q[i];
        const uint32_t* q = s.REC + 4u * i;
        VrOp d; vr_decode(s, o, d);
        uint32_t at = s.BI[i], lost = vr_lost(s, i, d);
        // (a callee-saved register is put away in front of a load into it, and comes back behind a store from it)
        const uint32_t lz = s.LZ[i];
        const auto change = [&](uint32_t w, bool st) { ops[at++] = vr_home(s, w, st); };
        const auto behind = [&]() {
            vr_each_change(s, i, VR_T_END_ST, VR_T_END_ST, change);
            VR_EACH5((lz >> 10) & 1023u, ops[at++] = vr_lazy_op(s, r % 5u, r < 5u))
            vr_each_change(s, i, VR_T_END_LD, VR_T_END_LD, change);
        };
        vr_each_change(s, i, VR_T_IN_ST, VR_T_IN_ST, change);
        VR_EACH5(lz & 1023u, ops[at++] = vr_lazy_op(s, r % 5u, r < 5u))
        vr_each_change(s, i, VR_T_IN_LD, VR_T_JMP_ST, change);
        VR_EACH5(lz >> 20, ops[at++] = vr_lazy_op(s, r % 5u, r < 5u))
        for (uint32_t t = lost; t; t &= t - 1u) { const uint32_t w = vr_own(s, vr_low(t), i + 1u) - 1u; if (!(s.WF[w] & VR_SAVEDEF) && !(s.KN && ((s.KN[i] >> vr_low(t)) & 1u))) ops[at++] = vr_home(s, w, true); }
        if (o.op == IR_FRAME_KILL) { ops[at++] = IrOp{IR_NOP, 0, 0, o.flags, 0u, 0ull}; behind(); continue; }
        if (o.op == IR_JMP || o.op == IR_JCC) {
            const uint32_t t = s.BI[(uint32_t)o.imm];
            if (!(o.op == IR_JCC && o.r1 == IR_CC_JTAB) && o.aux) o.aux = IR_COLD_MAGIC | t;
            o.imm = t;
        }
        if (q[0]) { o.r1 = VR_COL(0); used |= 1u << o.r1; }
        if (q[1]) { o.r2 = VR_COL(1); used |= 1u << o.r2; }
        if (q[2]) { const uint8_t x = VR_COL(2); used |= 1u << x; vr_set_idx(o, x); }
        const bool near = s.NR != nullptr && s.NR[i] != 0u;
        if (q[3] && (VR_COL(3) < 16u || near)) {
            const uint8_t c = near ? (uint8_t)(s.NR[i] - 1u) : VR_COL(3); used |= 1u << c;
            const uint8_t op = o.op;
            bool st; vr_acc(op, st);
            const bool w8 = (s.SD[(s.WF[q[3] - 1u] >> 16) - 16u] & 7u) == 3u;
            if (st) o = IrOp{(uint8_t)(w8 ? IR_MOV_RR64 : IR_MOV_RR32), c, o.r2, o.flags, 0u, 0ull};
            else {
                // (every store into the slot clears the upper half of the register: a 32-bit load into it is nothing)
                const bool gone = op == IR_MOV_RM32 && o.r1 == c && !w8 && !near;      // (vr_near: that register need not have been cleared)
                const uint8_t rop = (op == IR_MOV_RM64) ? IR_MOV_RR64 : (op == IR_MOVSXD_RM) ? IR_MOVSXD_RR : (op == IR_MOVZX_RM8) ? IR_MOVZX_RR8 :
                                    (op == IR_MOVSX_RM8) ? IR_MOVSX_RR8 : (op == IR_MOVZX_RM16) ? IR_MOVZX_RR16 : (op == IR_MOVSX_RM16) ? IR_MOVSX_RR16 : IR_MOV_RR32;
                o = IrOp{(uint8_t)(gone ? IR_NOP : rop), o.r1, c, o.flags, 0u, 0ull};
            }
            o.flags &= (uint8_t)~IR_FL_PLAIN;
        }
        if (o.op == IR_MOV_RR64 && o.r1 == o.r2) o.op = IR_NOP;
        if (s.FW) {      // (what stands around the op is in the same place; an access that became a move has nothing more to say)
            const uint32_t f = s.FW[i], e = (i + 1u < s.m) ? s.BI[i + 1u] : m2;
            for (uint32_t x = s.BI[i]; x < e; x++) F[x] = f & IRF_PLACE_MASK;
            if (!(q[3] && (VR_COL(3) < 16u || near))) F[at] = f;
        }
        ops[at++] = o;
        const uint32_t ws = vr_wrsave(s, i, q, d);
        if (ws) ops[at++] = vr_home(s, ws - 1u, true);
        for (uint32_t t = lost; t; t &= t - 1u) ops[at++] = vr_home(s, vr_own(s, vr_low(t), i + 1u) - 1u, false);
        behind();
    }
    #undef VR_COL
    used = sy.or_all(used) & O2_CALLEE_SAVED;
    // The frame grows by the homes, then by a save area of its own if there are new callee-saved registers (else the old one stays).
    if (fm != nullptr) {
        static const uint8_t CSR[5] = {RBX, R12, R13, R14, R15};
        uint32_t mask = 0u;
        for (int r = 0; r < 5; r++) if ((used & O2_G(CSR[r])) && !((s.lazy >> r) & 1u)) mask |= 1u << r;
        if ((s.mode & VR_SPARE) && !(s.mode & VR_NOCLAIM)) {
            uint32_t back = 0u;
            for (uint32_t i = s.c0; i < s.c1; i++) if ((s.Q[i].op == IR_JMP || s.Q[i].op == IR_JCC) && (uint32_t)s.Q[i].imm <= i) back = 1u;
            if (sy.any(back != 0u)) for (int r = 0, k = 0; r < 5 && k < 2; r++) if (!(((mask | s.lazy) >> r) & 1u)) { mask |= 1u << r; k++; }
        }
        const bool area = (mask & ~(uint32_t)fm->used_callee_mask) != 0u;
        sy.sync();
        if (lane == 0u) {
            if (area || s.nhome || ((s.mode >> 12) & 15u)) for (uint32_t i = 0; i < 64u && i < m2; i++) if (ops[i].op == IR_PROLOGUE_SUB_RSP) {
                uint32_t f = s.frame + ((8u * s.nhome + 15u) & ~15u) + ((s.mode >> 12) & 15u) * 16u;
                if (area) { fm->callee_save_base = -(int32_t)(f + 8u); f += (vr_popc(mask) * 8u + 15u) & ~15u; }
                ops[i].imm = f;
                break;
            }
            fm->used_callee_mask = (uint8_t)mask;
        }
    }
    sy.sync();
}

// The stage. ops, F: the function, n ops; POS: a word per op; A: cap words of scratch. Returns VR_OK when the code was replaced; then
// it stands in ops[0 .. m) and m is set.
// ---- values nobody needs ----
// The code generator puts its scratch register away and back (`mov r10,r11` ... `mov r11,r10`) whether there is something in it or not. Around a loop such
// copies keep each other alive, from the entry on, and a register with them. Here a copy reads its source only if its result is needed
// (the sets grow from nothing, so what only feeds itself never gets in), and those that are not needed go.
__host__ __device__ __forceinline__ bool vr_faintable(uint8_t op) {
    switch (op) {
        case IR_MOV_RR64: case IR_MOV_RR32: case IR_MOVSXD_RR: case IR_MOVZX_RR8: case IR_MOVZX_RR16: case IR_MOVSX_RR8: case IR_MOVSX_RR16: case IR_LEA: case IR_LEA_IDX: return true;
        default: return false;
    }
}
__host__ __device__ inline bool vr_needed(const VrS& s, const IrOp& o, uint32_t& live) {      // live: registers behind op o, then in front of it
    VrOp d; vr_decode(s, o, d);
    uint32_t us = d.fu, df = d.fd;
    if (d.f & VR_U1) us |= O2_G(o.r1);
    if (d.f & VR_U2) us |= O2_G(o.r2);
    if (d.f & VR_UI) us |= O2_G(vr_idx(o));
    if (d.f & VR_D1) df |= O2_G(o.r1);
    if (d.f & VR_D2) df |= O2_G(o.r2);
    if (vr_faintable(o.op) && df && !(df & live)) return false;
    live = (live & ~df) | us;
    return true;
}
template <class SY>
__host__ __device__ __noinline__ bool vr_faint(SY& sy, VrS& s, uint32_t lane) {
    const uint32_t top0 = s.top;
    uint32_t *const LI = s.get(s.B + 1u), *const LO = s.get(s.B);
    if (s.full()) return false;
    for (uint32_t b = s.b0; b < s.b1; b++) { LI[b] = 0u; LO[b] = 0xFFFFFFFFu; }
    if (lane == 0u) LI[s.B] = 0u;
    sy.sync();
    bool done = false;
    for (uint32_t it = 0; it < 400u && !done; it++) {
        uint32_t ch = 0u;
        for (uint32_t b = s.b1; b-- > s.b0;) {
            uint32_t v = LI[s.S1[b]] | LI[s.S2[b]];
            if (v == LO[b]) continue;
            LO[b] = v;
            for (uint32_t i = s.BS[b + 1u]; i-- > s.BS[b];) vr_needed(s, s.Q[i], v);
            if (v != LI[b]) { LI[b] = v; ch = 1u; }
        }
        done = !sy.any(ch != 0u);
    }
    if (done) for (uint32_t b = s.b0; b < s.b1; b++) {
        uint32_t v = LI[s.S1[b]] | LI[s.S2[b]];
        for (uint32_t i = s.BS[b + 1u]; i-- > s.BS[b];) if (!vr_needed(s, s.Q[i], v)) s.Q[i] = IrOp{IR_NOP, 0, 0, s.Q[i].flags, 0u, 0ull};
    }
    sy.sync();
    s.top = top0;
    return true;
}
template <class SY>
__host__ __device__ __noinline__ uint32_t vr_run(SY& sy, uint32_t lane, IrOp* ops, uint32_t n, uint32_t* F, uint32_t* POS, uint32_t* A, uint32_t cap,
                                                 IrFuncMeta* fm, uint32_t mode, uint32_t& m, uint32_t* clk = nullptr) {
    const uint32_t N = VrLanes<SY>::N;
    VrS s;
    s.clk = clk; VR_LAP(0);
    s.A = A; s.cap = cap; s.top = 0u; s.n = n; s.mode = mode;
    s.R = s.get(VR_RWORDS);
    if (s.full()) return VR_ROOM;
    const uint32_t ch = (n + N - 1u) / N, c_s = lane * ch < n ? lane * ch : n, c_e = c_s + ch < n ? c_s + ch : n;
    uint32_t my_sv = 0u;
    {
        static const uint8_t CSR[5] = {RBX, R12, R13, R14, R15};
        uint32_t pro = 0u;
        for (uint32_t i = c_s; i < c_e; i++) if (ops[i].op == IR_PROLOGUE_SUB_RSP && (ops[i].imm & 15ull) == 0ull && ops[i].imm < 0x1000000ull) pro = 1u;
        pro = sy.or_all(pro);
        if (!pro || fm == nullptr) s.mode |= VR_NOCLAIM;
        if (!(s.mode & VR_LAZY) || (s.mode & VR_NOCLAIM)) s.mode &= ~VR_ISLES;
        if (fm) for (int r = 0; r < 5; r++) if ((fm->used_callee_mask >> r) & 1u) my_sv |= O2_G(CSR[r]);
    }
    s.saved0 = sy.or_all(my_sv); s.saved = vr_paid(s);
    s.frame0 = fm ? fm->frame0 : 0u;
    if (!vr_slots(sy, s, lane, ops, c_s, c_e)) return VR_ROOM;
    uint32_t r = vr_compact(sy, s, lane, ops, F, POS, c_s, c_e);
    if (r != VR_OK) return r;
    VR_LAP(1);
    if (s.mode & VR_MEAS) {
        uint32_t q = 0u;
        for (uint32_t i = s.c0; i < s.c1; i++) { const IrOp o = s.Q[i]; if (o.op == IR_JCC && o.r1 <= 15u && o.r2) q = 1u; }
        if (sy.or_all(q)) s.mode |= VR_BFREQ | ((s.mode & VR_MEAS2) ? VR_STEP | VR_ADDR | ((s.mode & VR_LAZY) && !(s.mode & VR_NOCLAIM) ? VR_ISLES : 0u) : 0u); else s.mode &= ~VR_MEAS;
    }
    if (!vr_guess(sy, s, lane)) return VR_ROOM;
    VR_LAP(2);
    if ((s.mode & VR_FAINT) && !vr_faint(sy, s, lane)) return VR_ROOM;
    const uint32_t top2 = s.top; const bool kills = s.NS != 0u && s.kills;
    for (uint32_t k = 0u; ; k++) {
        if (k) {      // (accesses of other places and widths may have come: the variables anew. Markers that were left out stay out.)
            s.top = top2;
            if (!vr_slots(sy, s, lane, s.Q, s.c0, s.c1)) return VR_ROOM;
            s.kills = s.kills && kills;
        }
        if ((r = vr_live(sy, s, lane)) != VR_OK) return r;
        if ((s.mode & VR_SINK) && s.NS) vr_sink(sy, s);
        VR_LAP(3);
        if ((r = vr_webs(sy, s, lane)) != VR_OK) return r;
        if (k || !(s.mode & VR_ADDR) || (s.mode & VR_SPLIT) || !vr_addrs(sy, s, lane)) break;
    }
    VR_LAP(4);
    const uint32_t top1 = s.top;
    uint32_t m2 = s.m, tries = 0u;
  again:
    for (;;) {
        s.top = top1; s.nhome = 0u;
        if ((r = vr_tables(sy, s, lane)) != VR_OK) return r;
        VR_LAP(5);
        if ((s.mode & VR_SHARE) && s.NS && !(s.mode & VR_KEEP) && tries == 0u && !(s.mode & VR_NOSAVE)) vr_share(sy, s, lane);
        vr_local(sy, s, lane, false);
        VR_LAP(6);
        vr_order(sy, s, lane, (s.mode & VR_KEEP) != 0u);
        VR_LAP(7);
        if (vr_assign(sy, s, lane)) break;
        // Once more, with the value that was left over in front; the third time starting from the registers the code has.
        if (++tries >= 3u) {
            s.mode |= VR_KEEP;
            for (uint32_t k = lane; k < s.nweb; k += N) if (s.WF[k] & VR_SHARED) s.WF[k] = (s.WF[k] | 0xFFu) & ~(VR_PIN | VR_SHARED);
            sy.sync();
        }
        s.saved = vr_paid(s);
        for (uint32_t k = lane; k < s.nweb; k += N)
            if (!(s.WF[k] & VR_PIN)) { const uint32_t v = s.WF[k] >> 16; s.WF[k] = (v << 16) | (s.WF[k] & (VR_EDGE | VR_FIRST)) | (v < 16u ? v : VR_MEM); s.HM[k] = 0u; }
        sy.sync();
    }
    VR_LAP(8);
    if (!(s.mode & VR_NOCOAL)) { vr_order(sy, s, lane, true); for (int k = 0; k < 2; k++) { vr_coalesce(sy, s, lane, 2); vr_local(sy, s, lane, true); } }
    VR_LAP(9);
    s.NR = nullptr;
    if ((s.mode & VR_NEAR) && s.NS) { s.NR = s.get(s.m); uint32_t* const VO = s.get(s.WV); if (s.full()) return VR_ROOM; vr_near(sy, s, lane, VO); }
    uint32_t bad = 0u;
    const uint32_t nsave = vr_walk<VR_VERIFY>(s, lane, s.id0, bad);
#ifdef VR_WHY
    if (getenv("VR_DUMP")) vr_dump(s);
#endif
    if (sy.any(bad != 0u)) return VR_CHECK;
    r = vr_lazy(sy, s, lane, fm != nullptr && (s.mode & VR_LAZY) && !(s.mode & VR_NOCLAIM));
    s.KN = nullptr;
    if (r == VR_OK && (s.mode & VR_KNOWN)) vr_known(sy, s, lane);
    if (r == VR_OK) r = vr_places(sy, s, lane, nsave, m2);
    if (r == VR_NOTHING && !(s.mode & VR_NOSAVE)) {      // no room for the saves: once more without
        s.mode |= VR_NOSAVE; s.saved = vr_paid(s);
        for (uint32_t k = lane; k < s.nweb; k += N)
            if (!(s.WF[k] & VR_PIN)) { const uint32_t v = s.WF[k] >> 16; s.WF[k] = (v << 16) | (s.WF[k] & VR_EDGE) | (v < 16u ? v : VR_MEM); s.HM[k] = 0u; }
        sy.sync();
        goto again;
    }
    if (r != VR_OK) return r;
#ifdef VR_WHY
    vr_why_note(s);
#endif
#ifdef VR_HOOK
    VR_HOOK(s);                                 // (the host tool: old ops and where they go)
#endif
    vr_write(sy, s, lane, ops, F, c_s, c_e, fm, m2);
    VR_LAP(10);
    m = m2;
    return VR_OK;
}
