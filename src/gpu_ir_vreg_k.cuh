#pragma once
// Kernels of the whole-function register assignment (gpu_ir_vreg.cuh, docs/vregs.md). Three steps behind the optimizer kernels when
// GPUCC_VREGS is on: k_vreg_clear (in front of them), k_vreg (the stage) and k_vreg_tail (the rest of opt2 on its result),
// the last two each for short functions (a warp) and for long ones (a block, one warp per chunk).
#include "gpu_ir_vreg.cuh"
#define GPUCC_KERNELS_IN GPUCC_PART_VREG
#include "build_parts.cuh"

// control words
#define VRC_NEXT 0u     // next job
#define VRC_PRE  1u     // O2Pre records handed out
#define VRC_ARENA 2u    // scratch words handed out
#define VRC_BIG  3u     // functions in the list
#define VRC_STAT 4u     // [VR_NREASON] functions by outcome, then [VR_NREASON] their IR ops
#define VRC_CLK  32u     // [11] see VR_LAP
#define VRC_LIST 48u    // {ir_off, ir_len, pre_off, arena_off, job id} of each long function
#define VRC_ENT  5u
static_assert(O2_BIG_MIN >= VR_LONG && O2_BIG_THREADS == 1024, "a block runs only functions that have reserved room for its lanes");
static_assert(VRC_STAT + 2u * VR_NREASON <= VRC_CLK, "VRC_STAT");

// Scratch words of a function with n IR ops: depends on n alone, so that what does not fit never depends on timing.
__host__ __device__ __forceinline__ uint32_t vr_budget(uint32_t n) { return 5120u + 64u * n; }

__global__ void k_vreg_clear(IrFuncMeta* __restrict__ d_meta, uint32_t num_jobs) {
    for (uint32_t j = blockIdx.x * blockDim.x + threadIdx.x; j < num_jobs; j += gridDim.x * blockDim.x) { d_meta[j].vr = 0u; d_meta[j].len0 = d_meta[j].ir_len; }
}

struct VrArgs {
    IrOp* ir; IrFuncMeta* meta; uint32_t* L; O2Pre* pre; uint32_t* slot; uint32_t* facts; uint32_t* arena; uint32_t* ctl;
    uint32_t* work; uint32_t warp_works;   // O2S_WORK words per warp (4 * blocks of them), then per block
    uint64_t sw;                          // O2_SW_* for k_vreg_rest
    uint32_t passes, passes2, tgt, mode, big_min, num_jobs, lo, hi; uint64_t sw2;   // lo, hi: only jobs in [lo, hi) (GPUCC_VREGS_LO / _HI, for bisecting)
};

// One function, the stage.
template <class SY>
__device__ __noinline__ void vr_do(SY& sy, uint32_t lane, const VrArgs& a, uint32_t off, uint32_t len, uint32_t ar, uint32_t jid) {
    uint32_t m = len;
    IrFuncMeta* const fm = a.meta + jid;
    const uint32_t r = vr_run(sy, lane, a.ir + off, len, a.facts ? a.facts + off : nullptr, a.L + off, a.arena + ar, vr_budget(len), fm, a.mode, m, len > 30000u ? a.ctl + VRC_CLK : nullptr);
    sy.sync();
    if (lane == 0u) {
        atomicAdd(a.ctl + VRC_STAT + r, 1u); atomicAdd(a.ctl + VRC_STAT + VR_NREASON + r, len);
        fm->ir_len = m; fm->vr = (r == VR_OK) ? 3u : 2u;
    }
    sy.sync();
}
// Ops the rest of the optimizer may add to a function of n ops (gpu_ir_search.cuh): what the stage saved and a few more. Depends on the function alone, not on timing.
__device__ __forceinline__ uint32_t vr_room(const VrArgs& a, uint32_t j, uint32_t n) {
    if (!(a.sw2 & (O2_SW_SEARCH | O2_SW_SHRINK))) return 0u;
    const uint32_t l0 = a.meta[j].len0, r = (l0 > n ? l0 - n : 0u) + O2V_PAD;
    return r < O2V_ROOM ? r : O2V_ROOM;
}
// What a function of n ops gets of the optimizer's arrays, and how long it may become: the room above, and with GPUCC_BLOCKORDER places for the
// jumps that stage adds. Never more than its first length and O2V_PAD, which is what the arrays are made for (the IR arena has O2V_ROOM behind that).
// Whoever reserves and whoever fills must both ask here: another function's arrays begin right behind.
__device__ __forceinline__ uint32_t vr_span(const VrArgs& a, uint32_t j, uint32_t n) {
    const uint32_t r = vr_room(a, j, n);
    if (!(a.sw2 & O2_SW_BORDER)) return n + r;
    const uint32_t l0 = a.meta[j].len0, most = (l0 > n ? l0 - n : 0u) + O2V_PAD, want = r + n / 4u;
    return n + (want < most ? want : most);
}
// One function, the rest of the optimizer. On new code first what follows an allocation: copies, dead code.
template <class SY>
__device__ __noinline__ void vr_tail(SY& sy, uint32_t lane, const VrArgs& a, uint32_t off, uint32_t n, uint32_t pre, uint32_t jid, bool fresh) {
    const uint32_t cap = vr_span(a, jid, n);
    n = o2v_pad(sy, lane, a.ir + off, n, vr_room(a, jid, n), a.meta + jid, (a.sw2 & O2_SW_SHRINK) && (a.passes & O2C_HOSTED));
    IrOp* const ops = a.ir + off; uint32_t* const L = a.L + off; O2Pre* const P = a.pre + pre;
    const uint32_t chunk = (((n + 31u) >> 5) < 192u) ? 192u : ((n + 31u) >> 5);
    const uint32_t c_s = (lane * chunk < n) ? lane * chunk : n, c_e = (c_s + chunk < n) ? (c_s + chunk) : n;
    if (fresh) o2_remark(sy, ops, n, c_s, c_e);      // (marks stood on NOPs as well)
    if (fresh && !(a.mode & VR_NOPOST)) {
        if (o2l_liveness(sy, ops, n, L, P, c_s, c_e)) {
            o2_values_chunk(ops, L, n, c_s, c_e, a.passes);
            sy.sync();
            if (o2l_liveness(sy, ops, n, L, P, c_s, c_e)) {
                o2_dce_chunk(ops, L, n, c_s, c_e);
                sy.sync();
                o2t_coalesce_chunk(ops, L, n, c_s, c_e);
                sy.sync();
            }
        }
    }
    opt2_tail(sy, lane, ops, n, L, P, a.passes, a.slot + O2S_W * (size_t)pre, a.meta + jid, a.passes2, a.tgt, c_s, c_e, 0, a.sw2, cap);
}

// One function, the optimizer from behind the frame-slot stage on, whose place k_vreg has taken (GPUCC_VREG_EARLY).
template <class SY>
__device__ __noinline__ void vr_rest(SY& sy, uint32_t lane, const VrArgs& a, uint32_t off, uint32_t n, uint32_t pre, uint32_t jid, bool fresh, uint32_t* W) {
    IrOp* const ops = a.ir + off;
    const uint32_t chunk = (((n + 31u) >> 5) < 192u) ? 192u : ((n + 31u) >> 5);
    const uint32_t c_s = (lane * chunk < n) ? lane * chunk : n, c_e = (c_s + chunk < n) ? (c_s + chunk) : n;
    if (fresh) o2_remark(sy, ops, n, c_s, c_e);
    opt2_run(sy, lane, ops, n, a.L + off, a.pre + pre, a.passes, 0u, a.slot + O2S_W * (size_t)pre, a.meta + jid, W, a.passes2, a.tgt, a.facts ? a.facts + off : nullptr, a.sw);
}

// The long functions get their list first (VR_LISTED in `vr`), so that they can run beside the short ones.
#define VR_LISTED 0x80u
__global__ void k_vreg_list(VrArgs a, uint32_t tail) {
    for (uint32_t j = blockIdx.x * blockDim.x + threadIdx.x; j < a.num_jobs; j += gridDim.x * blockDim.x) {
        const uint32_t len = a.meta[j].ir_len, vr = a.meta[j].vr;
        if (!vr || len < a.big_min || (!tail && (j < a.lo || j >= a.hi))) continue;
        const uint32_t k = atomicAdd(a.ctl + VRC_BIG, 1u);
        if (k >= O2_BIG_CAP) continue;            // (one of the short ones, then)
        uint32_t* e = a.ctl + VRC_LIST + VRC_ENT * k;
        e[0] = a.meta[j].ir_off; e[1] = len; e[2] = tail ? atomicAdd(a.ctl + VRC_PRE, vr_span(a, j, len)) : 0u;
        e[3] = tail ? (vr == 3u ? 1u : 0u) : atomicAdd(a.ctl + VRC_ARENA, vr_budget(len)); e[4] = j;
        a.meta[j].vr = (uint8_t)(vr | VR_LISTED);
    }
}
template <int TAIL>
__device__ __forceinline__ void vr_short(const VrArgs& a) {
    const uint32_t lane = threadIdx.x & 31u;
    O2SyncWarp sy;
    while (true) {
        uint32_t j = 0u;
        if (lane == 0u) j = atomicAdd(a.ctl + VRC_NEXT, 1u);
        j = __shfl_sync(0xFFFFFFFFu, j, 0);
        if (j >= a.num_jobs) break;
        // (lane 0 reads the state for all: a long function's may change while this kernel runs)
        uint32_t vr = lane == 0u ? a.meta[j].vr : 0u;
        vr = __shfl_sync(0xFFFFFFFFu, vr, 0);
        // (k_vreg_big sets 2 or 3 when it is through, which must not look like a function still to do)
        if (vr != 0u && !(vr & VR_LISTED) && (TAIL ? true : (vr == 1u && j >= a.lo && j < a.hi))) {
            const uint32_t off = a.meta[j].ir_off, len = a.meta[j].ir_len;
            uint32_t at = 0u;
            if (lane == 0u) at = TAIL ? atomicAdd(a.ctl + VRC_PRE, vr_span(a, j, len)) : atomicAdd(a.ctl + VRC_ARENA, vr_budget(len));
            at = __shfl_sync(0xFFFFFFFFu, at, 0);
            __syncwarp();
            if (TAIL == 2) vr_rest(sy, lane, a, off, len, at, j, vr == 3u, a.work + O2S_WORK * (size_t)(blockIdx.x * 4u + (threadIdx.x >> 5)));
            else if (TAIL) vr_tail(sy, lane, a, off, len, at, j, vr == 3u); else vr_do(sy, lane, a, off, len, at, j);
        }
        GPUCC_REJOIN();
    }
}
template <int TAIL>
__device__ __forceinline__ void vr_long(const VrArgs& a, uint32_t* s_f) {
    const uint32_t per = TAIL ? 1u : VR_BLANES / 32u, in = threadIdx.x & 31u;      // threads of each warp that take part
    if (in >= per) return;
    const uint32_t lane = (threadIdx.x >> 5) * per + in;
    const uint32_t* e = a.ctl + VRC_LIST + VRC_ENT * blockIdx.x;
    const uint32_t off = e[0], len = e[1], pre = e[2], x = e[3], j = e[4];
    if (lane == 0u) { for (int i = 0; i < 9; i++) s_f[i] = 0u; }
    __syncthreads();
    if (TAIL == 2) { O2SyncBlock sy{s_f, 0u, lane == 0u, 0u, 0u}; vr_rest(sy, lane, a, off, len, pre, j, x != 0u, a.work + O2S_WORK * (size_t)(a.warp_works + blockIdx.x)); }
    else if (TAIL) { O2SyncBlock sy{s_f, 0u, lane == 0u, 0u, 0u}; vr_tail(sy, lane, a, off, len, pre, j, x != 0u); }
    else { VrBlockSync sy; sy.f = s_f; sy.k = 0u; sy.first = lane == 0u; sy.kg = 0u; sy.km = 0u; vr_do(sy, lane, a, off, len, x, j); }
}
__global__ void k_vreg(VrArgs a)          { vr_short<0>(a); }
__global__ void k_vreg_tail(VrArgs a)     { vr_short<1>(a); }
__global__ void k_vreg_rest(VrArgs a)     { vr_short<2>(a); }
__global__ void k_vreg_rest_big(VrArgs a) { __shared__ uint32_t s_f[9]; vr_long<2>(a, s_f); }
__global__ void k_vreg_big(VrArgs a)      { __shared__ uint32_t s_f[9]; vr_long<0>(a, s_f); }
__global__ void k_vreg_tail_big(VrArgs a) { __shared__ uint32_t s_f[9]; vr_long<1>(a, s_f); }
