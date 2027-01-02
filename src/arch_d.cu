#include "compiler_api.hpp"
#include "target_desc.hpp"
#include "prof.hpp"
#include "gpu_x86_enc.cuh"
#include "gpu_types.cuh"
#include "gpu_decl_pass.cuh"
#define GPUCC_ARCH_D_ONLY 1
#include "gpu_func_codegen.cuh"
#include "gpu_ir.cuh"
#define GPUCC_KERNELS_IN GPUCC_PART_MISC
#include "build_parts.cuh"
#include "gpu_parse_lean.cuh"
#if GPUCC_PARTS & GPUCC_PART_HOST  // static kernels: see build_parts.cuh
#define GPUCC_KERNELS_IN GPUCC_PART_HOST
#include "build_parts.cuh"
#include "gpu_elf.cuh"
#endif
#include "host_asm_emit.hpp"
#include "host_elf_merge.hpp"
#if GPUCC_PARTS & GPUCC_PART_HOST
#include "opt_value_check.hpp"
#endif
#include <cub/cub.cuh>
#include <chrono>
#include <memory>
#include <unordered_set>
#define GPUCC_KERNELS_IN GPUCC_PART_MISC
#include "build_parts.cuh"

// Note: mark internal kernels uniquely to avoid ODR collisions with arch_abc.cu!
// Fused Raw-Job Compaction + Per-TU Exact-Range `d_sym_map` Init + BFS Root Seeding!
// Eliminates 114MB full-cap cudaMemset(d_sym_map), wasted d_sort_keys/vals writes,
// and separate k_reach_seed pass (saving 158MB re-read of d_flat_raw on Linux!).
__global__ void k_compact_and_seed_d(
    const FuncJob* __restrict__ d_raw_jobs,
    const uint32_t* __restrict__ d_tu_counts,
    const uint32_t* __restrict__ d_tu_offsets,
    uint32_t num_tus, uint32_t max_jobs_per_tu,
    uint32_t max_syms_tu,
    TuDesc* __restrict__ d_tus,
    const TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_flat_jobs,
    uint32_t* __restrict__ d_sym_to_job,
    uint32_t* __restrict__ d_job_alive,
    uint32_t* __restrict__ d_bfs_queue,
    uint32_t* __restrict__ d_q_tail)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t tid  = threadIdx.x;
    uint32_t lane = tid & 31u;

    const TuEnv& env = d_envs[tu];
    uint32_t cnt = d_tu_counts[tu];
    uint32_t dst_base = d_tu_offsets[tu];
    if (tid == 0u) d_tus[tu].func_start = dst_base;

    // 1. Clear ONLY [0 .. env.num_syms) in this TU's sym_to_job slice (vectorized uint4!)
    uint32_t nsyms = (env.num_syms <= max_syms_tu) ? env.num_syms : max_syms_tu;
    uint32_t* my_s2j = d_sym_to_job + (size_t)tu * max_syms_tu;
    uint32_t n4 = nsyms >> 2;
    uint4* s2j4 = (uint4*)my_s2j;
    uint4 ff4 = make_uint4(UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX);
    for (uint32_t i = tid; i < n4; i += 256u) s2j4[i] = ff4;
    for (uint32_t i = (n4 << 2) + tid; i < nsyms; i += 256u) my_s2j[i] = UINT32_MAX;
    __syncthreads();

    // 2. Coalesced uint32 raw FuncJob compaction (100% coalesced 128B transactions!)
    const FuncJob* src = d_raw_jobs + (size_t)tu * max_jobs_per_tu;
    uint32_t total_u32 = cnt * (uint32_t)(sizeof(FuncJob) / sizeof(uint32_t));
    const uint32_t* src_u32 = (const uint32_t*)src;
    uint32_t* dst_u32 = (uint32_t*)(d_flat_jobs + dst_base);
    for (uint32_t w = tid; w < total_u32; w += 256u) dst_u32[w] = src_u32[w];

    // 3. Populate sym_to_job + warp-aggregated BFS root push!
    for (uint32_t base = 0u; base < cnt; base += 256u) {
        uint32_t i = base + tid;
        bool alive = false;
        uint32_t gidx = dst_base + i;
        if (i < cnt) {
            uint32_t sym_id = __ldg(&src[i].sym_id);
            uint32_t fflags = __ldg(&src[i].func_flags);
            if (sym_id < nsyms) my_s2j[sym_id] = gidx;
            alive = ((fflags & 1u) == 0u);
            if (!alive && sym_id < nsyms) {
                alive = (__ldg(&env.syms[sym_id].is_referenced) != 0);
            }
            d_job_alive[gidx] = alive ? 1u : 0u;
        }
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, alive);
        if (mask != 0u) {
            uint32_t wbase = 0u;
            if (lane == 0u) wbase = atomicAdd(d_q_tail, (uint32_t)__popc(mask));
            wbase = __shfl_sync(0xFFFFFFFFu, wbase, 0);
            if (alive) {
                uint32_t off = (uint32_t)__popc(mask & ((1u << lane) - 1u));
                d_bfs_queue[wbase + off] = gidx;
            }
        }
    }
}

__global__ void k_extract_tu_toks(
    const TuDesc* __restrict__ d_tus, uint32_t num_tus,
    uint32_t* __restrict__ d_keys, uint32_t* __restrict__ d_vals)
{
    uint32_t tu = blockIdx.x * blockDim.x + threadIdx.x;
    if (tu >= num_tus) return;
    d_keys[tu] = d_tus[tu].tok_count;
    d_vals[tu] = tu;
}

// Tag all non-synth string offsets in built Multi-PCH TuEnvs with 0x40000000u (pch_src)
// and mark all PCH FuncJobs with FJ_IN_PCH_TS (256u)!
__global__ void k_tag_pch_env_offsets(
    TuEnv* __restrict__ d_pch_envs,
    FuncJob* __restrict__ d_pch_raw_jobs,
    const uint32_t* __restrict__ d_pch_fcnt,
    uint32_t num_pchs,
    uint32_t pch_max_jobs)
{
    uint32_t k = blockIdx.x;
    if (k >= num_pchs) return;
    TuEnv& env = d_pch_envs[k];
    uint32_t tid = threadIdx.x;
    uint32_t bsz = blockDim.x;
    auto tag = [](uint32_t& off, uint32_t len) {
        if (len > 0 && !(off & 0x80000000u)) off |= 0x40000000u;
    };
    uint32_t ns = (env.num_syms <= env.max_syms) ? env.num_syms : env.max_syms;
    for (uint32_t i = tid; i < ns; i += bsz) {
        tag(env.syms[i].name_off, env.syms[i].name_len);
        tag(env.syms[i].asm_name_off, env.syms[i].asm_name_len);
        tag(env.syms[i].alias_off, env.syms[i].alias_len);
    }
    // A struct type's `base` is its index (+1) in the deferred-struct list of the build that laid it
    // out. The header's list is gone once the header is built, and a TU that clones these types has
    // a list of its own: left in place, the index would make the TU's layout passes wait for an
    // unrelated struct of the TU (dep_ready), in an order that changes from run to run, and a struct
    // that runs out of passes is laid out with members of size 0.
    uint32_t nt = (env.num_types <= env.max_types) ? env.num_types : env.max_types;
    for (uint32_t i = tid; i < nt; i += bsz) {
        TypeRec& t = env.types[i];
        if (t.kind == TY_STRUCT || t.kind == TY_UNION) t.base = 0u;
    }
    uint32_t nf = (env.num_fields <= env.max_fields) ? env.num_fields : env.max_fields;
    for (uint32_t i = tid; i < nf; i += bsz) {
        tag(env.fields[i].name_off, env.fields[i].name_len);
    }
    uint32_t np = (env.num_params <= env.max_params) ? env.num_params : env.max_params;
    for (uint32_t i = tid; i < np; i += bsz) {
        tag(env.params[i].name_off, env.params[i].name_len);
    }
    uint32_t nc = (env.num_custom_secs <= env.max_custom_secs) ? env.num_custom_secs : env.max_custom_secs;
    for (uint32_t i = tid; i < nc; i += bsz) {
        tag(env.custom_secs[i].name_off, env.custom_secs[i].name_len);
    }
    uint32_t nj = d_pch_fcnt[k];
    FuncJob* jobs = d_pch_raw_jobs + (size_t)k * pch_max_jobs;
    for (uint32_t i = tid; i < nj; i += bsz) {
        jobs[i].func_flags |= 256u; // FJ_IN_PCH_TS
    }
}

// Alignment-safe vectorized 128-bit block zeroing for [byte_off, byte_end)
static __device__ __forceinline__ void block_zero_bytes(
    void* ptr, size_t byte_off, size_t byte_end, uint32_t tid, uint32_t bsz)
{
    if (byte_off >= byte_end) return;
    uint8_t* base = (uint8_t*)ptr;
    uintptr_t p0 = (uintptr_t)(base + byte_off);
    uintptr_t p1 = (uintptr_t)(base + byte_end);
    uintptr_t a0 = (p0 + 15u) & ~uintptr_t(15u);
    uintptr_t a1 = p1 & ~uintptr_t(15u);
    if (a0 < a1) {
        for (uintptr_t p = p0 + tid; p < a0; p += bsz) *(uint8_t*)p = 0u;
        uint4* v4 = (uint4*)a0;
        size_t n4 = (a1 - a0) >> 4;
        uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        for (size_t i = tid; i < n4; i += bsz) v4[i] = z4;
        for (uintptr_t p = a1 + tid; p < p1; p += bsz) *(uint8_t*)p = 0u;
    } else {
        for (uintptr_t p = p0 + tid; p < p1; p += bsz) *(uint8_t*)p = 0u;
    }
}

// Coalesced 250+ GB/s Multi-PCH TuEnv + raw FuncJob clone + exact-tail zeroing (1 block per TU!)
// Also initializes non-PCH TUs (pid < 0) so ZERO pre-Decl giant cudaMemsets are needed!
__global__ void k_clone_pch_envs(
    const TuEnv* __restrict__ d_pch_envs,
    const FuncJob* __restrict__ d_pch_raw_jobs,
    const uint32_t* __restrict__ d_pch_fcnt,
    uint32_t pch_max_jobs,
    const int8_t* __restrict__ d_tu_pch_id,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_raw_jobs,
    uint32_t max_jobs_per_tu,
    uint32_t* __restrict__ d_tu_func_counts,
    uint32_t num_tus)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    int8_t pid = d_tu_pch_id[tu];
    TuEnv& dst = d_envs[tu];
    uint32_t tid = threadIdx.x;
    uint32_t bsz = blockDim.x;
    uint32_t h4 = TU_SYM_HASH_CAP >> 2;
    uint4* shd = (uint4*)dst.sym_hash;
    uint4* thd = (uint4*)dst.tag_hash;

    if (pid < 0) {
        uint4 ff4 = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
        for (uint32_t i = tid; i < h4; i += bsz) { shd[i] = ff4; thd[i] = ff4; }
        block_zero_bytes(dst.syms, 0, (size_t)dst.max_syms * sizeof(SymRec), tid, bsz);
        block_zero_bytes(dst.data, 0, (size_t)dst.data_cap, tid, bsz);
        return;
    }
    const TuEnv& src = d_pch_envs[(uint32_t)pid];

    uint32_t nt = (src.num_types  < dst.max_types)  ? src.num_types  : dst.max_types;
    uint32_t nf = (src.num_fields < dst.max_fields) ? src.num_fields : dst.max_fields;
    uint32_t np = (src.num_params < dst.max_params) ? src.num_params : dst.max_params;
    uint32_t ns = (src.num_syms   < dst.max_syms)   ? src.num_syms   : dst.max_syms;
    for (uint32_t i = tid; i < nt; i += bsz) dst.types[i]  = src.types[i];
    for (uint32_t i = tid; i < nf; i += bsz) dst.fields[i] = src.fields[i];
    for (uint32_t i = tid; i < np; i += bsz) dst.params[i] = src.params[i];
    for (uint32_t i = tid; i < ns; i += bsz) dst.syms[i]   = src.syms[i];
    // Zero ONLY the unused tail [ns .. dst.max_syms) instead of double-writing all of d_all_syms!
    block_zero_bytes(dst.syms, (size_t)ns * sizeof(SymRec), (size_t)dst.max_syms * sizeof(SymRec), tid, bsz);

    // Copy sym_hash & tag_hash (uint4 vectorized!)
    const uint4* shs = (const uint4*)src.sym_hash;
    const uint4* ths = (const uint4*)src.tag_hash;
    for (uint32_t i = tid; i < h4; i += bsz) { shd[i] = shs[i]; thd[i] = ths[i]; }

    uint32_t rsz = (src.rodata_size <= dst.rodata_cap) ? src.rodata_size : dst.rodata_cap;
    for (uint32_t i = tid; i < rsz; i += bsz) dst.rodata[i] = src.rodata[i];
    uint32_t dsz = (src.data_size <= dst.data_cap) ? src.data_size : dst.data_cap;
    for (uint32_t i = tid; i < dsz; i += bsz) dst.data[i] = src.data[i];
    block_zero_bytes(dst.data, (size_t)dsz, (size_t)dst.data_cap, tid, bsz);
    uint32_t ndr = (src.num_data_relocs <= dst.max_data_relocs) ? src.num_data_relocs : dst.max_data_relocs;
    for (uint32_t i = tid; i < ndr; i += bsz) dst.data_relocs[i] = src.data_relocs[i];
    uint32_t ssz = (src.synth_used <= dst.synth_cap) ? src.synth_used : dst.synth_cap;
    for (uint32_t i = tid; i < ssz; i += bsz) dst.synth_names[i] = src.synth_names[i];
    uint32_t ncs = (src.num_custom_secs <= dst.max_custom_secs) ? src.num_custom_secs : dst.max_custom_secs;
    for (uint32_t i = tid; i < ncs; i += bsz) dst.custom_secs[i] = src.custom_secs[i];
    uint32_t ncd = (src.num_cdata_items <= dst.max_cdata_items) ? src.num_cdata_items : dst.max_cdata_items;
    for (uint32_t i = tid; i < ncd; i += bsz) dst.cdata_items[i] = src.cdata_items[i];
    uint32_t asz = (src.asm_text_used <= dst.asm_text_cap) ? src.asm_text_used : dst.asm_text_cap;
    for (uint32_t i = tid; i < asz; i += bsz) dst.asm_text[i] = src.asm_text[i];

    uint32_t nj = d_pch_fcnt[(uint32_t)pid];
    if (nj > max_jobs_per_tu) nj = max_jobs_per_tu;
    const FuncJob* sj = d_pch_raw_jobs + (size_t)((uint32_t)pid) * pch_max_jobs;
    FuncJob*       dj = d_raw_jobs     + (size_t)tu * max_jobs_per_tu;
    for (uint32_t i = tid; i < nj; i += bsz) {
        FuncJob fj = sj[i];
        fj.tu_id = tu;
        dj[i] = fj;
    }

    if (tid == 0) {
        dst.num_types       = nt;
        dst.num_fields      = nf;
        dst.num_params      = np;
        dst.num_syms        = ns;
        dst.rodata_size     = rsz;
        dst.data_size       = dsz;
        dst.bss_size        = src.bss_size;
        dst.base[0] = rsz; dst.base[1] = dsz; dst.base[2] = src.bss_size;
        for (int k = 0; k < 3; k++) dst.sec_align[k] = src.sec_align[k];
        dst.num_data_relocs = ndr;
        dst.synth_used      = ssz;
        dst.num_custom_secs = ncs;
        dst.num_cdata_items = ncd;
        dst.asm_text_used   = asz;
        dst.num_top_asms    = src.num_top_asms;
        for (uint32_t i = 0; i < src.num_top_asms && i < 64u; i++) {
            dst.top_asm_offs[i] = src.top_asm_offs[i];
            dst.top_asm_lens[i] = src.top_asm_lens[i];
        }
        dst.has_real_asm    = src.has_real_asm;
        dst.diag            = src.diag;
        dst.pack_align      = src.pack_align;
        dst.pack_sp         = src.pack_sp;
        for (int i = 0; i < 8; i++) dst.pack_stk[i] = src.pack_stk[i];
        d_tu_func_counts[tu] = nj;
    }
}

#define GPUCC_KERNELS_IN GPUCC_PART_DECL
#include "build_parts.cuh"
// Multi-Warp Giant-TU Phase 3A Parallel Read-Only Pre-Scanner (GIANT_W=8 warps per giant TU across all 82 SMs!)
__global__ __launch_bounds__(32, 10) void k_arch_d_decl_prescan_giant(
    TokenStreamSoA ts,
    const TuDesc* __restrict__ d_tus,
    const uint32_t* __restrict__ d_giant_tus,
    uint32_t n_giant,
    PreDeclItem* __restrict__ d_pre_items,
    uint32_t* __restrict__ d_pre_cnts)
{
    uint32_t g = blockIdx.x / GIANT_W;
    uint32_t w = blockIdx.x % GIANT_W;
    if (g >= n_giant) return;
    uint32_t lane = threadIdx.x;
    uint32_t tu = d_giant_tus[g];
    uint32_t t_start = d_tus[tu].tok_start;
    uint32_t t_count = d_tus[tu].tok_count;
    uint32_t t_end   = t_start + t_count;
    uint32_t step = t_count / GIANT_W;
    uint32_t cs = (w == 0u) ? t_start : find_safe_tu_cut_warp(ts, t_start + w * step, t_start, t_end, lane);
    uint32_t ce = (w + 1u == GIANT_W) ? t_end : find_safe_tu_cut_warp(ts, t_start + (w + 1u) * step, t_start, t_end, lane);
    uint32_t cnt = 0u;
    if (cs < ce) {
        PreDeclItem* my_out = d_pre_items + (size_t)(g * GIANT_W + w) * MAX_PRE_PER_CHUNK;
        run_giant_tu_prescan_warp(ts, cs, ce, my_out, MAX_PRE_PER_CHUNK, cnt, lane);
    }
    if (lane == 0) d_pre_cnts[g * GIANT_W + w] = cnt;
}

// Persistent LPT work-stealing 32-Thread Warp-Cooperative Phase 3A Decl Pass!
// Uses ~9 KB SMEM (256 sym + 128 tag + ConstEval stacks + 32-func batch) -> 7 blocks/SM at 50% carveout (64KB SMEM + 64KB L1D)!
__global__ __launch_bounds__(32, 7) void k_arch_d_decl_pass(
    TokenStreamSoA ts,
    TuDesc* __restrict__ d_tus,
    const uint32_t* __restrict__ d_tu_order,
    uint32_t num_tus,
    uint32_t* __restrict__ d_next_tu,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_raw_jobs,
    uint32_t max_jobs_per_tu,
    uint32_t* __restrict__ d_tu_func_counts,
    DeclScratch* __restrict__ d_decl_scratches,
    DeferredFuncDecl* __restrict__ d_deferred,
    uint32_t* __restrict__ d_deferred_cnt,
    uint32_t max_deferred,
    DeferredStructDef* __restrict__ d_def_structs,
    uint32_t* __restrict__ d_def_struct_cnt,
    uint32_t max_def_structs,
    uint32_t* __restrict__ d_trace = nullptr,
    DeferredGlobalInit* __restrict__ d_def_inits = nullptr,
    uint32_t* __restrict__ d_def_init_cnt = nullptr,
    uint32_t max_def_inits = 0,
    const int32_t* __restrict__ d_tu_giant_idx = nullptr,
    const PreDeclItem* __restrict__ d_pre_items = nullptr,
    const uint32_t* __restrict__ d_pre_cnts = nullptr)
{
    __shared__ DeclHotCache s_hot;
    __shared__ WarpDeclSmem s_ws;
    __shared__ uint32_t     s_slot;
    uint32_t wid  = blockIdx.x;
    uint32_t lane = threadIdx.x;
    DeclScratch* my_dscr = &d_decl_scratches[wid];
    while (true) {
        if (lane == 0) s_slot = atomicAdd(d_next_tu, 1u);
        __syncwarp();
        uint32_t slot = s_slot;
        if (slot >= num_tus) break;
        uint32_t tu = d_tu_order ? d_tu_order[slot] : slot;
        uint64_t t0 = (lane == 0 && d_trace) ? clock64() : 0ULL;
        // 32-lane parallel SMEM hot-cache clear (~12 cycles!)
        for (uint32_t i = lane; i < DHC_SYM_CAP; i += 32u) s_hot.sym_meta[i] = 0u;
        for (uint32_t i = lane; i < DHC_TAG_CAP; i += 32u) s_hot.tag_len[i]  = 0u;
        __syncwarp();
        uint32_t init_jobs = 0;
        uint32_t cnt = 0;
        if (lane == 0) {
            d_envs[tu].hot_cache = &s_hot;
            init_jobs = d_tu_func_counts[tu];
            cnt = init_jobs;
        }
        int32_t gidx = (d_tu_giant_idx && d_pre_items && d_pre_cnts) ? d_tu_giant_idx[tu] : -1;
        const PreDeclItem* my_pre = (gidx >= 0) ? (d_pre_items + (size_t)gidx * GIANT_W * MAX_PRE_PER_CHUNK) : nullptr;
        const uint32_t*    my_pc  = (gidx >= 0) ? (d_pre_cnts  + (size_t)gidx * GIANT_W) : nullptr;
        uint32_t stats3a[3] = {0u, 0u, 0u};
        run_tu_decl_pass_dev_warp(
            ts, d_tus[tu], d_envs[tu], d_raw_jobs + (size_t)tu * max_jobs_per_tu,
            max_jobs_per_tu, cnt, my_dscr, init_jobs, s_ws,
            d_deferred, d_deferred_cnt, max_deferred,
            d_def_structs, d_def_struct_cnt, max_def_structs,
            d_def_inits, d_def_init_cnt, max_def_inits,
            d_trace ? stats3a : nullptr, my_pre, my_pc);
        if (lane == 0) {
            d_envs[tu].hot_cache = nullptr;
            d_tu_func_counts[tu] = cnt;
            d_tus[tu].func_count = cnt;
            if (d_trace) {
                uint32_t kclk = (uint32_t)((clock64() - t0) >> 10);
                if (kclk > atomicMax(d_trace + 0, kclk)) {
                    d_trace[1] = tu;
                    d_trace[2] = d_tus[tu].tok_count;
                    d_trace[3] = stats3a[0];
                    d_trace[4] = stats3a[1];
                    d_trace[5] = stats3a[2];
                }
            }
        }
        __syncwarp();
    }
}

// Phase 3B-Struct Part 1A (TIER-1 FAST PATH): Ultra-Lean 32-Thread SMEM Parser (REG<=51, STACK=0, 8 blocks/SM = 256 thr/SM!)
// Captures ~78% of all structs (<=12 simple fields) in ~1.3ms/wave with ZERO warp divergence!
#define GPUCC_KERNELS_IN GPUCC_PART_DECL2
#include "build_parts.cuh"
__global__ __launch_bounds__(32, 8) void k_arch_d_decl_deferred_structs_fast(
    TokenStreamSoA ts,
    DeferredStructDef* __restrict__ d_def_structs,
    const uint32_t* __restrict__ d_def_struct_cnt,
    uint32_t max_def_structs,
    TuEnv* __restrict__ d_envs,
    uint32_t* __restrict__ d_slow_structs,
    uint32_t* __restrict__ d_slow_cnt)
{
    __shared__ FieldRec s_fbuf[32 * 12]; // 12,288 B SMEM -> 8 blocks/SM = 98 KB SMEM (256 threads/SM, STACK=0)!
    uint32_t n = *d_def_struct_cnt;
    if (n > max_def_structs) n = max_def_structs;
    if (n == 0u) return;
    uint32_t n_chunks = (n + 31u) >> 5;
    uint32_t lane = threadIdx.x;
    FieldRec* my_fbuf = s_fbuf + lane * 12u;
    for (uint32_t c = blockIdx.x; c < n_chunks; c += gridDim.x) {
        uint32_t idx = (c << 5) + lane;
        bool need_slow = false;
        if (idx < n) {
            DeferredStructDef& def = d_def_structs[idx];
            if (!def.done && !def.parsed) {
                if (!run_deferred_struct_parse_fast_dev(ts, def, d_envs[def.tu_id], my_fbuf, 12u)) {
                    need_slow = true;
                }
            }
        }
        uint32_t smask = __ballot_sync(0xFFFFFFFFu, need_slow);
        if (smask != 0u) {
            uint32_t base = 0u;
            if (lane == 0u) base = atomicAdd(d_slow_cnt, (uint32_t)__popc(smask));
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (need_slow) {
                uint32_t off = (uint32_t)__popc(smask & ((1u << lane) - 1u));
                if (base + off < max_def_structs) d_slow_structs[base + off] = idx;
            }
        }
    }
}

// Phase 3B-Struct Part 1B (SLOW PATH): Zero-divergence 1-thread-per-block parser (16 blocks/SM = 1,312 workers across 82 SMs!)
__global__ void k_arch_d_decl_deferred_structs_slow(
    TokenStreamSoA ts,
    DeferredStructDef* __restrict__ d_def_structs,
    const uint32_t* __restrict__ d_slow_structs,
    uint32_t n_slow,
    uint32_t* __restrict__ d_def_struct_cnt,
    uint32_t max_def_structs,
    uint32_t* __restrict__ d_next_struct,
    TuEnv* __restrict__ d_envs,
    DeclScratch* __restrict__ d_decl_scratches)
{
    if (n_slow == 0u) return;
    DeclScratch* my_dscr = &d_decl_scratches[blockIdx.x];
    uint32_t step = (n_slow > 512u) ? 4u : 1u;
    while (true) {
        uint32_t base = atomicAdd(d_next_struct, step);
        if (base >= n_slow) break;
        uint32_t end = (base + step < n_slow) ? (base + step) : n_slow;
        for (uint32_t slot = base; slot < end; slot++) {
            uint32_t idx = d_slow_structs[slot];
            DeferredStructDef& def = d_def_structs[idx];
            if (!def.done && !def.parsed) {
                run_deferred_struct_parse_dev(ts, def, d_envs[def.tu_id], my_dscr,
                                              d_def_structs, d_def_struct_cnt, max_def_structs);
            }
        }
    }
}

// Phase 3B-Struct Part 1 (legacy all-in-one, kept for PCH): Zero-divergence 1-thread-per-block parallel field-list parser
__global__ void k_arch_d_decl_deferred_structs(
    TokenStreamSoA ts,
    DeferredStructDef* __restrict__ d_def_structs,
    uint32_t* __restrict__ d_def_struct_cnt,
    uint32_t max_def_structs,
    uint32_t* __restrict__ d_next_struct,
    TuEnv* __restrict__ d_envs,
    DeclScratch* __restrict__ d_decl_scratches)
{
    uint32_t n = *d_def_struct_cnt;
    if (n > max_def_structs) n = max_def_structs;
    if (n == 0u) return;
    DeclScratch* my_dscr = &d_decl_scratches[blockIdx.x];
    while (true) {
        uint32_t base = atomicAdd(d_next_struct, 8u);
        if (base >= n) break;
        uint32_t end = (base + 8u < n) ? (base + 8u) : n;
        for (uint32_t idx = base; idx < end; idx++) {
            DeferredStructDef& def = d_def_structs[idx];
            if (!def.done && !def.parsed) {
                run_deferred_struct_parse_dev(ts, def, d_envs[def.tu_id], my_dscr,
                                              d_def_structs, d_def_struct_cnt, max_def_structs);
            }
        }
    }
}

// Phase 3B-Struct Part 2 (Pass 0): Parallel SysV AMD64 byte/bitfield layout + compact active-list emission!
__global__ void k_arch_d_layout_deferred_structs(
    DeferredStructDef* __restrict__ d_def_structs,
    const uint32_t* __restrict__ d_def_struct_cnt,
    uint32_t max_def_structs,
    TuEnv* __restrict__ d_envs,
    uint32_t pass_tag,
    uint32_t force_complete,
    uint32_t* __restrict__ d_pend_out = nullptr,
    uint32_t* __restrict__ d_pend_cnt = nullptr)
{
    uint32_t n = *d_def_struct_cnt;
    if (n > max_def_structs) n = max_def_structs;
    uint32_t lane = threadIdx.x & 31u;
    for (uint32_t base = (blockIdx.x * blockDim.x) + (threadIdx.x & ~31u); base < n; base += gridDim.x * blockDim.x) {
        uint32_t i = base + lane;
        bool still_pend = false;
        if (i < n) {
            DeferredStructDef& def = d_def_structs[i];
            if (!def.done) {
                run_deferred_struct_layout_dev(def, d_envs[def.tu_id], force_complete != 0u, d_def_structs, (uint8_t)pass_tag);
                if (!def.done) still_pend = true;
            }
        }
        if (d_pend_out && d_pend_cnt) {
            uint32_t pm = __ballot_sync(0xFFFFFFFFu, still_pend);
            if (pm != 0u) {
                uint32_t wbase = 0u;
                if (lane == 0u) wbase = atomicAdd(d_pend_cnt, (uint32_t)__popc(pm));
                wbase = __shfl_sync(0xFFFFFFFFu, wbase, 0);
                if (still_pend) {
                    uint32_t off = (uint32_t)__popc(pm & ((1u << lane) - 1u));
                    if (wbase + off < max_def_structs) d_pend_out[wbase + off] = i;
                }
            }
        }
    }
}

// Phase 3B-Struct Part 2 (Passes 1..9): Active-list-only layout pass (reads ONLY still-incomplete structs!)
__global__ void k_arch_d_layout_deferred_structs_list(
    DeferredStructDef* __restrict__ d_def_structs,
    const uint32_t* __restrict__ d_pend_in,
    uint32_t n_in,
    uint32_t max_def_structs,
    TuEnv* __restrict__ d_envs,
    uint32_t pass_tag,
    uint32_t force_complete,
    uint32_t* __restrict__ d_pend_out,
    uint32_t* __restrict__ d_pend_cnt)
{
    uint32_t lane = threadIdx.x & 31u;
    for (uint32_t base = (blockIdx.x * blockDim.x) + (threadIdx.x & ~31u); base < n_in; base += gridDim.x * blockDim.x) {
        uint32_t slot = base + lane;
        uint32_t idx = (slot < n_in) ? d_pend_in[slot] : 0u;
        bool still_pend = false;
        if (slot < n_in) {
            DeferredStructDef& def = d_def_structs[idx];
            if (!def.done) {
                run_deferred_struct_layout_dev(def, d_envs[def.tu_id], force_complete != 0u, d_def_structs, (uint8_t)pass_tag);
                if (!def.done) still_pend = true;
            }
        }
        if (d_pend_out && d_pend_cnt) {
            uint32_t pm = __ballot_sync(0xFFFFFFFFu, still_pend);
            if (pm != 0u) {
                uint32_t wbase = 0u;
                if (lane == 0u) wbase = atomicAdd(d_pend_cnt, (uint32_t)__popc(pm));
                wbase = __shfl_sync(0xFFFFFFFFu, wbase, 0);
                if (still_pend) {
                    uint32_t off = (uint32_t)__popc(pm & ((1u << lane) - 1u));
                    if (wbase + off < max_def_structs) d_pend_out[wbase + off] = idx;
                }
            }
        }
    }
}

// Phase 3B (PCH eager): Massively parallel high-occupancy TU-chunked deferred function signature parser across ALL 82 SMs!
__global__ __launch_bounds__(32, 10) void k_arch_d_decl_deferred_funcs(
    TokenStreamSoA ts,
    DeferredFuncDecl* __restrict__ d_deferred,
    const uint32_t* __restrict__ d_deferred_cnt,
    uint32_t max_deferred,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_raw_jobs,
    uint32_t max_jobs_per_tu)
{
    __shared__ FuncParamRec s_pbuf[32 * 8]; // 6,144 B SMEM -> 10 blocks/SM = 320 threads/SM!
    uint32_t n_def = *d_deferred_cnt;
    if (n_def > max_deferred) n_def = max_deferred;
    uint32_t n_chunks = (n_def + 31u) >> 5;
    FuncParamRec* my_pbuf = s_pbuf + threadIdx.x * 8u;
    for (uint32_t c = blockIdx.x; c < n_chunks; c += gridDim.x) {
        uint32_t i = (c << 5) + threadIdx.x;
        if (i >= n_def) continue;
        const DeferredFuncDecl& df = d_deferred[i];
        if (df.skip) continue;
        run_deferred_func_decl_dev(ts, df, d_envs[df.tu_id],
                                   d_raw_jobs + (size_t)df.tu_id * max_jobs_per_tu, my_pbuf, 8u, d_deferred);
    }
}

// Phase 3B-Func LAZY (Post-BFS!): Parses signatures ONLY for BFS-alive functions & prototypes actually referenced by live code!
// Cuts 4.87M raw deferred funcs down to ~200K (~20x fewer signatures parsed & TypeRec/ParamRec writes!)
__global__ __launch_bounds__(32, 10) void k_arch_d_decl_deferred_funcs_lazy(
    TokenStreamSoA ts,
    DeferredFuncDecl* __restrict__ d_deferred,
    const uint32_t* __restrict__ d_live_def_idx,
    uint32_t n_live_def,
    uint32_t max_deferred,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_foff)
{
    __shared__ FuncParamRec s_pbuf[32 * 8]; // 6,144 B SMEM -> 10 blocks/SM = 320 threads/SM!
    uint32_t n_chunks = (n_live_def + 31u) >> 5;
    FuncParamRec* my_pbuf = s_pbuf + threadIdx.x * 8u;
    for (uint32_t c = blockIdx.x; c < n_chunks; c += gridDim.x) {
        uint32_t slot = (c << 5) + threadIdx.x;
        if (slot >= n_live_def) continue;
        uint32_t didx = d_live_def_idx[slot];
        if (didx >= max_deferred) continue;
        const DeferredFuncDecl& df = d_deferred[didx];
        if (df.skip) continue;
        FuncJob* tu_jobs = (df.job_slot != UINT32_MAX) ? (d_flat_raw + d_foff[df.tu_id]) : nullptr;
        run_deferred_func_decl_dev(ts, df, d_envs[df.tu_id], tu_jobs, my_pbuf, 8u, d_deferred);
    }
}

// Multi-Warp Expansion for Giant Phase 3B-Init Arrays & Structs (>4096 tokens):
// 1. Giant TY_STRUCT of braced array fields (e.g. FFmpeg `twinvqdec.c` `tab`, 195K tokens, 79 fields!) -> 1 warp per field across all 82 SMs!
// 2. 2D int-expr arrays (e.g. Linux `crc32table_be[8][256]`) -> expand into R independent 1D row sub-jobs!
// 3. 1D positional braced arrays (e.g. FFmpeg `avcodec_options[]`) -> split into 8-16 warp-parallel slice sub-jobs!
__global__ void k_expand_big_inits(
    TokenStreamSoA ts,
    DeferredGlobalInit* __restrict__ d_inits,
    uint32_t orig_n,
    uint32_t* __restrict__ d_init_cnt,
    uint32_t max_def_inits,
    const TuEnv* __restrict__ d_envs)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= orig_n) return;
    DeferredGlobalInit di = d_inits[i];
    if (di.pad[0] != 0u || di.rbrace <= di.lbrace + 4096u) return;

    const TuEnv& env = d_envs[di.tu_id];
    if (di.decl_tid >= env.max_types) return;
    const TypeRec& vt = env.types[di.decl_tid];
    const uint8_t* kinds = ts.d_kind;
    if (!ts.d_match) return;

    // Case 0: Giant TY_STRUCT of braced fields (e.g. FFmpeg twinvqdec.c `tab`, 79 designated array fields = 195K tokens!)
    if (vt.kind == TY_STRUCT && vt.is_complete && vt.members_count >= 2u) {
        uint32_t p = di.lbrace + 1u;
        uint32_t fidx = 0u;
        uint32_t n_sub = 0u;
        uint64_t seen0 = 0ULL, seen1 = 0ULL;
        int32_t  last_fidx = -1;
        bool ok = true;
        while (p < di.rbrace) {
            uint8_t k = __ldg(kinds + p);
            if (k == TK_DOT) {
                if (p + 3u >= di.rbrace || __ldg(kinds + p + 1u) != TK_IDENT || __ldg(kinds + p + 2u) != TK_ASSIGN) {
                    ok = false; break;
                }
                uint64_t fh = __ldg(ts.d_val + p + 1u);
                uint32_t fl = __ldg(ts.d_len + p + 1u);
                uint32_t found = vt.members_count;
                for (uint32_t m = 0u; m < vt.members_count; m++) {
                    const FieldRec& cf = env.fields[vt.members_start + m];
                    if (!cf.is_anon && cf.name_hash == fh && cf.name_len == fl) { found = m; break; }
                }
                if (found >= vt.members_count) { ok = false; break; }
                fidx = found;
                p += 3u;
            }
            if (fidx >= vt.members_count) { ok = false; break; }
            const FieldRec& f = env.fields[vt.members_start + fidx];
            if (f.bit_width > 0 || f.is_anon || f.type_id >= env.max_types) { ok = false; break; }
            const TypeRec& ft = env.types[f.type_id];
            if (!ft.is_complete || ft.size == 0u) { ok = false; break; }
            if (__ldg(kinds + p) != TK_LBRACE) { ok = false; break; }
            uint32_t er = ts.d_match[p];
            if (er == UINT32_MAX || er >= di.rbrace) { ok = false; break; }
            // Guarantee zero duplicate writes to the same field!
            if (fidx < 64u) {
                uint64_t bit = 1ULL << fidx;
                if (seen0 & bit) { ok = false; break; }
                seen0 |= bit;
            } else if (fidx < 128u) {
                uint64_t bit = 1ULL << (fidx - 64u);
                if (seen1 & bit) { ok = false; break; }
                seen1 |= bit;
            } else {
                if ((int32_t)fidx <= last_fidx) { ok = false; break; }
            }
            last_fidx = (int32_t)fidx;
            n_sub++;
            fidx++;
            p = er + 1u;
            if (p < di.rbrace && __ldg(kinds + p) == TK_COMMA) p++;
        }
        if (ok && n_sub >= 2u) {
            uint32_t base = atomicAdd(d_init_cnt, n_sub);
            if (base + n_sub <= max_def_inits) {
                p = di.lbrace + 1u;
                fidx = 0u;
                uint32_t k = 0u;
                while (p < di.rbrace && k < n_sub) {
                    if (__ldg(kinds + p) == TK_DOT) {
                        uint64_t fh = __ldg(ts.d_val + p + 1u);
                        uint32_t fl = __ldg(ts.d_len + p + 1u);
                        for (uint32_t m = 0u; m < vt.members_count; m++) {
                            const FieldRec& cf = env.fields[vt.members_start + m];
                            if (!cf.is_anon && cf.name_hash == fh && cf.name_len == fl) { fidx = m; break; }
                        }
                        p += 3u;
                    }
                    const FieldRec& f = env.fields[vt.members_start + fidx];
                    const TypeRec& ft = env.types[f.type_id];
                    uint32_t er = ts.d_match[p];
                    d_inits[base + k++] = { di.tu_id, di.sid, f.type_id, di.doff + f.offset,
                                            ft.size, di.al, p, er, di.vsec, {0, 0, 0} };
                    fidx++;
                    p = er + 1u;
                    if (p < di.rbrace && __ldg(kinds + p) == TK_COMMA) p++;
                }
                d_inits[i].pad[0] = 255u; // mark original struct init expanded!
            }
        }
        return;
    }

    if (vt.kind != TY_ARRAY || !vt.is_complete || vt.base >= env.max_types) return;
    const TypeRec& et = env.types[vt.base];
    if (et.size == 0u) return;

    uint8_t fk1 = __ldg(kinds + di.lbrace + 1u);

    // Case 2b: Designated braced STRUCT array `[idx] = { ... }, [idx] = { ... }` (e.g. FFmpeg `av_pix_fmt_descriptors`, 18K tokens!)
    // Every element has its own explicit `[idx] =` designator -> every slice shares `di.doff` and runs across 8-16 warps in parallel!
    if (fk1 == TK_LBRACK && et.kind == TY_STRUCT) {
        uint32_t p = di.lbrace + 1u;
        uint32_t nelems = 0u;
        bool ok = true;
        while (p < di.rbrace) {
            if (__ldg(kinds + p) != TK_LBRACK) { ok = false; break; }
            uint32_t q = p + 1u;
            uint32_t qlim = (p + 64u < di.rbrace) ? (p + 64u) : di.rbrace;
            int brd = 1;
            while (q < qlim && brd > 0) {
                uint8_t qk = __ldg(kinds + q);
                if (qk == TK_LBRACK) brd++;
                else if (qk == TK_RBRACK) brd--;
                else if (qk == TK_ELLIPSIS) { ok = false; break; }
                if (brd > 0) q++;
            }
            if (!ok || brd != 0 || q + 2u >= di.rbrace || __ldg(kinds + q + 1u) != TK_ASSIGN ||
                __ldg(kinds + q + 2u) != TK_LBRACE) { ok = false; break; }
            uint32_t er = ts.d_match[q + 2u];
            if (er == UINT32_MAX || er >= di.rbrace) { ok = false; break; }
            nelems++;
            p = er + 1u;
            if (p < di.rbrace && __ldg(kinds + p) == TK_COMMA) p++;
        }
        if (ok && nelems >= 32u) {
            uint32_t S = (nelems >= 64u && (di.rbrace - di.lbrace) > 12288u) ? 16u : 8u;
            uint32_t per = (nelems + S - 1u) / S;
            uint32_t actual_s = (nelems + per - 1u) / per;
            uint32_t base = atomicAdd(d_init_cnt, actual_s);
            if (base + actual_s <= max_def_inits) {
                p = di.lbrace + 1u;
                uint32_t el = 0u;
                for (uint32_t s = 0u; s < actual_s; s++) {
                    uint32_t s_tok_start = p;
                    uint32_t s_tok_end   = p;
                    uint32_t target = (el + per < nelems) ? (el + per) : nelems;
                    while (el < target) {
                        uint32_t q = p + 1u;
                        int brd = 1;
                        while (q < di.rbrace && brd > 0) {
                            uint8_t qk = __ldg(kinds + q);
                            if (qk == TK_LBRACK) brd++; else if (qk == TK_RBRACK) brd--;
                            if (brd > 0) q++;
                        }
                        uint32_t er = ts.d_match[q + 2u];
                        s_tok_end = er + 1u;
                        p = er + 1u;
                        if (p < di.rbrace && __ldg(kinds + p) == TK_COMMA) p++;
                        el++;
                    }
                    d_inits[base + s] = { di.tu_id, di.sid, di.decl_tid, di.doff,
                                          di.sz, di.al, s_tok_start, s_tok_end, di.vsec, {1, 0, 0} };
                }
                d_inits[i].pad[0] = 255u; // mark original expanded!
            }
        }
        return;
    }

    if (fk1 != TK_LBRACE) return;

    // Validate all outer elements are positional `{ ... }` with valid d_match (no `[idx]=` designators!)
    uint32_t p = di.lbrace + 1u;
    uint32_t nelems = 0u;
    bool ok = true;
    while (p < di.rbrace) {
        if (__ldg(kinds + p) != TK_LBRACE) { ok = false; break; }
        uint32_t er = ts.d_match[p];
        if (er == UINT32_MAX || er >= di.rbrace) { ok = false; break; }
        nelems++;
        p = er + 1u;
        if (p < di.rbrace && __ldg(kinds + p) == TK_COMMA) p++;
    }
    if (!ok || nelems == 0u || nelems > vt.array_len) return;

    // Case 1: 2D/3D positional array with <=16 outer rows (e.g. Linux `crc32table_be[8][256]`, FFmpeg `long_codes_def[3][125][224]`)!
    if (et.kind == TY_ARRAY && et.is_complete && nelems >= 2u && nelems <= 16u) {
        uint32_t base = atomicAdd(d_init_cnt, nelems);
        if (base + nelems <= max_def_inits) {
            p = di.lbrace + 1u;
            for (uint32_t r = 0; r < nelems; r++) {
                uint32_t er = ts.d_match[p];
                d_inits[base + r] = { di.tu_id, di.sid, vt.base, di.doff + r * et.size,
                                      et.size, di.al, p, er, di.vsec, {0, 0, 0} };
                p = er + 1u;
                if (p < di.rbrace && __ldg(kinds + p) == TK_COMMA) p++;
            }
            d_inits[i].pad[0] = 255u; // mark original expanded!
        }
        return;
    }

    // Case 2: 1D positional braced STRUCT array (e.g. FFmpeg `avcodec_options[]`) -> split into 8-16 warp-sized slices!
    // (Skip pure-numeric 2D arrays so they stay on fast 32-lane `warp_exec_flat_struct_or_2d`!)
    if (et.kind == TY_STRUCT && nelems >= 32u) {
        uint32_t S = (nelems >= 64u && (di.rbrace - di.lbrace) > 16384u) ? 16u : 8u;
        uint32_t per = (nelems + S - 1u) / S;
        uint32_t actual_s = (nelems + per - 1u) / per;
        uint32_t base = atomicAdd(d_init_cnt, actual_s);
        if (base + actual_s <= max_def_inits) {
            p = di.lbrace + 1u;
            uint32_t el = 0u;
            for (uint32_t s = 0; s < actual_s; s++) {
                uint32_t s_start_el = el;
                uint32_t s_tok_start = p;
                uint32_t s_tok_end = p;
                uint32_t target = (el + per < nelems) ? (el + per) : nelems;
                while (el < target) {
                    uint32_t er = ts.d_match[p];
                    s_tok_end = er + 1u;
                    p = er + 1u;
                    if (p < di.rbrace && __ldg(kinds + p) == TK_COMMA) p++;
                    el++;
                }
                d_inits[base + s] = { di.tu_id, di.sid, di.decl_tid, di.doff + s_start_el * et.size,
                                      di.sz, di.al, s_tok_start, s_tok_end, di.vsec, {1, 0, 0} };
            }
            d_inits[i].pad[0] = 255u; // mark original expanded!
        }
    }
}

__global__ void k_extract_init_lens(
    const DeferredGlobalInit* __restrict__ d_inits, uint32_t n,
    uint32_t* __restrict__ d_keys, uint32_t* __restrict__ d_vals)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        d_keys[i] = (d_inits[i].pad[0] == 255u) ? 0u : (d_inits[i].rbrace - d_inits[i].lbrace);
        d_vals[i] = i;
    }
}

// Phase 3B-Init: Massively parallel 32-lane warp-cooperative global initializer pass across ALL 82 SMs!
// Runs AFTER Phase 3B-Struct so all struct layouts are complete and sym_hash is RO!
__global__ __launch_bounds__(32, 7) void k_arch_d_decl_deferred_inits(
    TokenStreamSoA ts,
    const DeferredGlobalInit* __restrict__ d_def_inits,
    const uint32_t* __restrict__ d_init_order,
    const uint32_t* __restrict__ d_def_init_cnt,
    uint32_t max_def_inits,
    uint32_t* __restrict__ d_next_init,
    TuEnv* __restrict__ d_envs,
    DeferredFuncDecl* __restrict__ d_deferred = nullptr,
    uint32_t* __restrict__ d_init_trace = nullptr)
{
    __shared__ WarpDeclSmem s_ws;
    __shared__ uint32_t     s_idx;
    uint32_t n = *d_def_init_cnt;
    if (n > max_def_inits) n = max_def_inits;
    if (n == 0u) return;
    uint32_t lane = threadIdx.x;
    while (true) {
        if (lane == 0) s_idx = atomicAdd(d_next_init, 1u);
        __syncwarp();
        uint32_t slot = s_idx;
        if (slot >= n) break;
        uint32_t idx = d_init_order ? d_init_order[slot] : slot;
        const DeferredGlobalInit di = d_def_inits[idx];
        if (di.pad[0] == 255u) continue;
        uint64_t t0 = (lane == 0 && d_init_trace) ? clock64() : 0ULL;
        uint32_t mode_fb = 0u;
        run_deferred_global_init_warp(ts, di, d_envs[di.tu_id], s_ws, lane, d_deferred,
                                      d_init_trace ? &mode_fb : nullptr);
        if (lane == 0 && d_init_trace) {
            if (mode_fb & 1u) atomicAdd(d_init_trace + 6, 1u);
            uint32_t kclk = (uint32_t)((clock64() - t0) >> 10);
            if (kclk > atomicMax(d_init_trace + 0, kclk)) {
                const TuEnv& te = d_envs[di.tu_id];
                uint32_t vtk = (di.decl_tid < te.max_types) ? te.types[di.decl_tid].kind : 255u;
                uint32_t etk = (vtk == TY_ARRAY && te.types[di.decl_tid].base < te.max_types)
                               ? te.types[te.types[di.decl_tid].base].kind : 255u;
                d_init_trace[1] = di.tu_id;
                d_init_trace[2] = di.sid;
                d_init_trace[3] = di.rbrace - di.lbrace;
                d_init_trace[4] = (vtk << 8) | etk;
                d_init_trace[5] = mode_fb;
            }
        }
        __syncwarp();
    }
}

#define GPUCC_KERNELS_IN GPUCC_PART_MISC
#include "build_parts.cuh"
__global__ void k_clear_sym_hash_ro(TuEnv* __restrict__ d_envs, uint32_t num_tus) {
    uint32_t tu = blockIdx.x * blockDim.x + threadIdx.x;
    if (tu < num_tus) d_envs[tu].sym_hash_ro = 0u;
}

// ============================================================
// F: `volatile` (docs/facts.md). The type system drops the qualifier, so the facts about loads and
// stores go by names and places. One thread per token; a token is a "place" when it is
//   mode 0: the keyword, __auto_type (which copies the qualifiers of its initialiser's type), or the
//           name of the may_alias attribute (a type the front end must not classify either);
//   mode 1: an identifier that is a volatile type name (FXV_TYPE) used as one - followed by an
//           identifier, `*` or a qualifier - or a typeof whose operand names something volatile.
// Every place marks its block of 8 tokens: a function compiled from tokens of a marked block gets no
// access facts at all. That covers locals, casts and whatever else a body does with the keyword.
// A place outside all braces and parentheses declares names up to the end of its declaration:
// they become volatile variables and members, and type names if the declaration is a typedef. In a
// parameter list outside all braces it marks the block of the function body that follows, if one
// does. Inside the braces of a struct body the names up to the `;` become volatile members; inside those
// of a function body the mark already says everything.
// Typedefs of typedefs: the host repeats mode 1 until a round adds no name. A round asks the set as the
// round before left it (d_prev), never the one that its own threads are filling: when it did that, how far a
// chain got in one launch was a matter of timing, and the same compile gave different code.
// ============================================================
__device__ __forceinline__ void fxv_set(uint32_t* b, uint64_t h, uint32_t kind) {
    const uint64_t m = fxv_mix(h, kind);
    const uint32_t b1 = (uint32_t)(m >> 48), b2 = (uint32_t)(m >> 28) & 0xFFFFu;
    const uint32_t m1 = 1u << (b1 & 31u), m2 = 1u << (b2 & 31u);
    // (most names come up thousands of times: look before the atomic. A stale 0 only costs the atomic.)
    if ((b[b1 >> 5] & m1) == 0u && (atomicOr(b + (b1 >> 5), m1) & m1) == 0u) b[FXV_CHANGED] = 1u;
    if ((b[b2 >> 5] & m2) == 0u && (atomicOr(b + (b2 >> 5), m2) & m2) == 0u) b[FXV_CHANGED] = 1u;
}
// Which identifiers behind a place does its declaration declare? Not the type names and tags in it, nor what
// stands in a parameter list, a typeof, an attribute, brackets or an initialiser. (Taking those too made
// the set feed itself: `bool`, `u32` and `device` became volatile, then every typeof that has one of them.)
// The identifier at q: false for a tag and for a type name (a declarator, or more of the type, follows it).
__device__ __forceinline__ bool fxv_declared(const TokenStreamSoA& ts, uint32_t n, uint32_t q) {
    const uint8_t b = q ? ts.d_kind[q - 1u] : (uint8_t)TK_EOF, a = q + 1u < n ? ts.d_kind[q + 1u] : (uint8_t)TK_EOF;
    if (b == TK_STRUCT || b == TK_UNION || b == TK_ENUM) return false;
    if (a == TK_IDENT || a == TK_STAR || a == TK_CONST || a == TK_VOLATILE || a == TK_RESTRICT) return false;
    return !(a == TK_LPAREN && q + 2u < n && ts.d_kind[q + 2u] == TK_STAR);
}
// The `(` at q: true if nothing inside it is a declared name. `T (x)` could be one, so a lone identifier counts.
__device__ __forceinline__ bool fxv_no_names(const TokenStreamSoA& ts, uint32_t n, uint32_t q) {
    const uint8_t b = q ? ts.d_kind[q - 1u] : (uint8_t)TK_EOF;
    if (b == TK_TYPEOF || b == TK_ATTRIBUTE || b == TK_ALIGNAS || b == TK_ASM) return true;
    if ((b != TK_IDENT && b != TK_RPAREN) || q + 2u >= n) return false;
    const uint8_t a = ts.d_kind[q + 1u];
    return a != TK_STAR && a != TK_LPAREN && !(a == TK_IDENT && (ts.d_kind[q + 2u] == TK_RPAREN || ts.d_kind[q + 2u] == TK_LPAREN || ts.d_kind[q + 2u] == TK_LBRACK));
}
// The last token of the group that opens at q, or of the initialiser whose `=` is at q.
__device__ __forceinline__ uint32_t fxv_skip(const TokenStreamSoA& ts, uint32_t n, uint32_t q) {
    int d = ts.d_kind[q] == TK_ASSIGN ? 0 : 1;
    for (const bool init = d == 0; ++q < n;) {
        const uint8_t k = ts.d_kind[q];
        if (k == TK_EOF) return q - 1u;
        if (init && d == 0 && (k == TK_COMMA || k == TK_SEMI)) return q - 1u;
        if (k == TK_LPAREN || k == TK_LBRACK || k == TK_LBRACE) d++;
        else if ((k == TK_RPAREN || k == TK_RBRACK || k == TK_RBRACE) && --d <= 0 && !init) return q;
    }
    return n;
}
// The name of the attribute vector_size at token q
__device__ __forceinline__ bool fxv_is_vsize(const TokenStreamSoA& ts, uint32_t q) {
    const uint32_t ln = ts.d_len[q];
    return ln == 11u ? dev_streq_cstr(ts.d_src + ts.d_off[q], 11u, "vector_size") : ln == 15u && dev_streq_cstr(ts.d_src + ts.d_off[q], 15u, "__vector_size__");
}
__global__ void k_fx_vol(TokenStreamSoA ts, uint32_t n, uint32_t* __restrict__ d_fxv, uint32_t* __restrict__ d_map,
                         const uint32_t* __restrict__ d_prev, uint32_t mode) {
    const uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    const uint8_t k0 = ts.d_kind[p];
    // __attribute__((may_alias)): a type that may alias everything. The front end does not see
    // attributes, so it is treated like `volatile` - every access through such a type gets no class.
    // The attribute may stand behind the name it applies to, so the names in front of it count too.
    bool may_alias = false;
    if (mode == 0u && k0 == TK_IDENT) {
        const uint32_t ln = ts.d_len[p];
        if (ln == 9u) may_alias = dev_streq_cstr(ts.d_src + ts.d_off[p], 9u, "may_alias");
        else if (ln == 13u) may_alias = dev_streq_cstr(ts.d_src + ts.d_off[p], 13u, "__may_alias__");
        if (!may_alias) return;
        // (Not a vector type: its loads and stores are IR_VEX ops, which have no facts and overlap everything, and an element of one gets none.)
        for (uint32_t q = p, d = 0u; q-- > 0u && p - q < 64u;) {
            const uint8_t k = ts.d_kind[q];
            if (k == TK_RPAREN) d++;
            else if (k == TK_LPAREN) { if (d == 0u) break; d--; }
            else if (k == TK_ATTRIBUTE || k == TK_SEMI || k == TK_EOF) break;
            else if (k == TK_IDENT && d == 0u && fxv_is_vsize(ts, q)) return;
        }
        for (uint32_t q = p + 1u, d = 0u; q < n && q < p + 64u; q++) {
            const uint8_t k = ts.d_kind[q];
            if (k == TK_LPAREN) d++;
            else if (k == TK_RPAREN) { if (d == 0u) break; d--; }
            else if (k == TK_SEMI || k == TK_EOF) break;
            else if (k == TK_IDENT && d == 0u && fxv_is_vsize(ts, q)) return;
        }
    } else if (mode == 0u) {
        if (k0 != TK_VOLATILE && k0 != TK_AUTO_TYPE) return;
    } else if (k0 == TK_IDENT) {
        if (p + 1u >= n || !fxv_has(d_prev, ts.d_val[p], FXV_TYPE)) return;
        const uint8_t k1 = ts.d_kind[p + 1u];
        if (k1 != TK_IDENT && k1 != TK_STAR && k1 != TK_CONST && k1 != TK_RESTRICT && k1 != TK_VOLATILE) return;
    } else if (k0 == TK_TYPEOF) {
        bool hit = false; int d = 0;
        for (uint32_t q = p + 1u; q < n && q < p + 256u; q++) {
            const uint8_t k = ts.d_kind[q];
            if (k == TK_LPAREN) d++;
            else if (k == TK_RPAREN) { if (--d <= 0) break; }
            else if (k == TK_VOLATILE) { hit = true; break; }
            else if (k == TK_IDENT && (fxv_has(d_prev, ts.d_val[q], FXV_VAR) || fxv_has(d_prev, ts.d_val[q], FXV_MEMBER) ||
                                       fxv_has(d_prev, ts.d_val[q], FXV_TYPE))) { hit = true; break; }
            else if (k == TK_EOF) break;
        }
        if (!hit) return;
    } else return;
    atomicAdd(d_fxv + FXV_COUNT, 1u);
    atomicOr(d_map + (p >> (FXV_BLK_SHIFT + 5u)), 1u << ((p >> FXV_BLK_SHIFT) & 31u));
    if (k0 == TK_AUTO_TYPE) return;
    // where is it? (no depth array: assume both a struct body and file scope)
    const bool in_braces = (ts.d_depth == nullptr) || ts.d_depth[p] > 0;
    bool in_parens = false, is_typedef = false;
    // Inside braces: a local of a function body is no member of anything, and the mark covers every
    // use of it. Only claimed where the `{` around the place is certainly that of a statement (or `({`).
    bool in_block = false;
    if (in_braces && ts.d_depth != nullptr && !may_alias) {
        int bd = 0; uint32_t b = p; bool found = false;
        while (b-- > 0u && p - b < 4096u) {
            const uint8_t k = ts.d_kind[b];
            if (k == TK_EOF) break;
            if (k == TK_RBRACE) bd++;
            else if (k == TK_LBRACE && bd-- == 0) { found = true; break; }
        }
        if (found && b > 0u) {
            const uint8_t k = ts.d_kind[b - 1u];
            if (k == TK_SEMI || k == TK_LBRACE || k == TK_RBRACE || k == TK_ELSE || k == TK_DO || k == TK_LPAREN || k == TK_COLON) in_block = true;
            else if (k == TK_RPAREN) {   // (`struct __attribute__((..)) {` ends in one as well)
                int pd = 0;
                for (uint32_t q = b; q-- > 0u && b - q < 4096u;) {
                    const uint8_t kq = ts.d_kind[q];
                    if (kq == TK_EOF) break;
                    if (kq == TK_RPAREN) pd++;
                    else if (kq == TK_LPAREN && --pd == 0) { in_block = q > 0u && ts.d_kind[q - 1u] != TK_ATTRIBUTE; break; }
                }
            }
        }
    }
    if (!in_block) {
        int pd = 0;
        for (uint32_t q = p; q-- > 0u && p - q < 4096u;) {
            const uint8_t k = ts.d_kind[q];
            if (k == TK_SEMI || k == TK_LBRACE || k == TK_RBRACE || k == TK_EOF) break;
            if (k == TK_RPAREN) pd++;
            else if (k == TK_LPAREN) { if (pd > 0) pd--; else if (ts.d_kind[q + 1u] != TK_STAR) in_parens = true; }   // (`(* volatile name)` declares it)
            else if (k == TK_TYPEDEF) is_typedef = true;
        }
    }
    if (may_alias) {
        is_typedef = true; in_parens = false;
        int bd = 0;
        for (uint32_t q = p; q-- > 0u && p - q < 200000u;) {
            const uint8_t k = ts.d_kind[q];
            if (k == TK_EOF) break;
            if (k == TK_RBRACE) {
                // the body of the struct the attribute belongs to, or the end of the function in front of this
                // declaration? (`struct [attributes] [tag] {`: walk from its `{` back over tag and attributes)
                if (bd == 0) {
                    uint32_t b = q; int d = 0;
                    for (; b > 0u && p - b < 200000u; b--) {
                        const uint8_t kb = ts.d_kind[b];
                        if (kb == TK_RBRACE) d++;
                        else if (kb == TK_LBRACE && --d == 0) break;
                        else if (kb == TK_EOF) break;
                    }
                    if (d != 0) break;
                    int pd = 0; bool agg = false;
                    while (b-- > 0u) {
                        const uint8_t kb = ts.d_kind[b];
                        if (kb == TK_RPAREN) pd++;
                        else if (kb == TK_LPAREN) { if (--pd < 0) break; }
                        else if (kb == TK_STRUCT || kb == TK_UNION || kb == TK_ENUM) { if (pd == 0) { agg = true; break; } }
                        else if (pd == 0 && kb != TK_IDENT && kb != TK_ATTRIBUTE) break;
                        else if (kb == TK_EOF || kb == TK_SEMI || kb == TK_LBRACE || kb == TK_RBRACE) break;
                    }
                    // (a function that returns a struct: `struct S f(..) {` has more than a tag there)
                    if (agg && ts.d_kind[b + 1u] == TK_IDENT && ts.d_kind[b + 2u] != TK_LBRACE && ts.d_kind[b + 2u] != TK_ATTRIBUTE) agg = false;
                    if (!agg) break;
                }
                bd++;
            }
            else if (k == TK_LBRACE) { if (bd == 0) break; bd--; }
            else if (k == TK_SEMI) { if (bd == 0) break; }
            else if (k == TK_IDENT) { fxv_set(d_fxv, ts.d_val[q], FXV_VAR); fxv_set(d_fxv, ts.d_val[q], FXV_MEMBER); if (bd == 0) fxv_set(d_fxv, ts.d_val[q], FXV_TYPE); }
        }
    }
    if (in_block) return;
    int depth = 0, braces = 0;
    for (uint32_t q = p + 1u; q < n; q++) {
        const uint8_t k = ts.d_kind[q];
        if (k == TK_EOF) break;
        if (k == TK_SEMI) { if (depth <= 0) break; }
        else if (k == TK_LBRACE) {
            // the body of a function whose declarator the place is in: no facts for it
            if (depth <= 0 && ts.d_kind[q - 1u] == TK_RPAREN) { atomicOr(d_map + (q >> (FXV_BLK_SHIFT + 5u)), 1u << ((q >> FXV_BLK_SHIFT) & 31u)); break; }
            depth++; braces++;
        }
        else if (!may_alias && ((k == TK_LPAREN && fxv_no_names(ts, n, q)) || k == TK_LBRACK || (k == TK_ASSIGN && depth <= 0))) {
            q = fxv_skip(ts, n, q);      // (on the last token of what declares nothing)
        }
        else if (k == TK_LPAREN || k == TK_LBRACK) depth++;
        else if (k == TK_RPAREN || k == TK_RBRACK) depth--;
        else if (k == TK_RBRACE) { if (depth <= 0) break; depth--; braces--; }
        else if (k == TK_IDENT && !in_parens && (may_alias || fxv_declared(ts, n, q))) {
            if (in_braces) fxv_set(d_fxv, ts.d_val[q], FXV_MEMBER);
            if (!in_braces || ts.d_depth == nullptr || may_alias) {
                fxv_set(d_fxv, ts.d_val[q], FXV_VAR);
                fxv_set(d_fxv, ts.d_val[q], FXV_MEMBER);
                if (is_typedef && braces == 0) fxv_set(d_fxv, ts.d_val[q], FXV_TYPE);
            }
        }
    }
}

// ============================================================
// 3-Stage Zero-Stack-Overhead Post-BFS Inline Classifier (ONLY on ~55K live funcs!)
// ============================================================
// Conservative zero-stack O(N) pre-filter for check_const_p_range(s, e):
// Mirrors check_const_p_range's exact top-level ?: / || / && / & 0 semantics,
// strictly requiring `is_inline_asm == 2` for called functions (not all LINK_STATIC wrappers!)
// and properly skipping sizeof/builtin(...) args without falsely accepting non-const siblings!
// Helper for Pass 1: returns true ONLY if [s, e) actually contains a call `fn(...)`
// to at least one function currently marked `is_inline_asm == 2`!
// (Any expression without such a call is guaranteed to return the exact same `false` as Pass 0!)
__device__ __forceinline__ bool range_calls_any_inline2(
    const uint8_t* f_kind, const uint32_t* f_off, const uint32_t* f_len,
    const uint64_t* f_val, const char* f_src,
    const char* wave_src, const TuEnv& env,
    uint32_t s, uint32_t e)
{
    for (uint32_t p = s; p + 1 < e; p++) {
        if (__ldg(f_kind + p) == TK_IDENT && __ldg(f_kind + p + 1) == TK_LPAREN) {
            int32_t sid = tu_find_sym_ro(env, wave_src, env.sym_hash,
                                         __ldg(f_val + p), f_src + __ldg(f_off + p), __ldg(f_len + p));
            if (sid >= 0 && __ldg(&env.syms[sid].kind) == SYM_FUNC &&
                __ldg(&env.syms[sid].is_inline_asm) == 2) {
                return true;
            }
        }
    }
    return false;
}

__device__ __forceinline__ bool fast_atom_may_be_const(
    const uint8_t* f_kind, const uint32_t* f_off, const uint32_t* f_len,
    const uint64_t* f_val, const char* f_src,
    const char* wave_src, const TuEnv& env,
    uint32_t s, uint32_t e, bool allow_nested_sc)
{
    if (s >= e) return false;
    while (s + 1 < e && __ldg(f_kind + s) == TK_BANG) s++;
    while (s + 1 < e && __ldg(f_kind + s) == TK_LPAREN && __ldg(f_kind + e - 1) == TK_RPAREN) {
        int d = 0; bool enc = true;
        for (uint32_t p = s; p < e - 1; p++) {
            uint8_t tk = __ldg(f_kind + p);
            if (tk == TK_LPAREN) d++;
            else if (tk == TK_RPAREN) { d--; if (d == 0) { enc = false; break; } }
        }
        if (enc) { s++; e--; } else break;
    }
    if (allow_nested_sc) {
        // Handle 1 nested level of || / && (e.g. `(c>='0' && c<='9') || ...`) without deferring!
        int pd = 0, bd = 0, sd = 0;
        uint32_t n_lor = UINT32_MAX, n_land = UINT32_MAX;
        for (uint32_t p = s; p < e; p++) {
            uint8_t tk = __ldg(f_kind + p);
            if (tk == TK_LPAREN) pd++; else if (tk == TK_RPAREN) pd--;
            else if (tk == TK_LBRACE) bd++; else if (tk == TK_RBRACE) bd--;
            else if (tk == TK_LBRACK) sd++; else if (tk == TK_RBRACK) sd--;
            else if (pd == 0 && bd == 0 && sd == 0) {
                if (tk == TK_QUEST || tk == TK_AMP) return true;
                if (tk == TK_LOR && n_lor == UINT32_MAX) n_lor = p;
                if (tk == TK_LAND && n_land == UINT32_MAX) n_land = p;
            }
        }
        if (n_lor != UINT32_MAX || n_land != UINT32_MAX) {
            uint8_t want = (n_lor != UINT32_MAX) ? TK_LOR : TK_LAND;
            uint32_t seg_s = s;
            uint32_t p = (want == TK_LOR) ? n_lor : n_land;
            pd = 0; bd = 0; sd = 0;
            while (true) {
                if (fast_atom_may_be_const(f_kind, f_off, f_len, f_val, f_src, wave_src, env, seg_s, p, false)) {
                    return true;
                }
                if (p >= e) return false;
                seg_s = p + 1; p = seg_s;
                while (p < e) {
                    uint8_t tk = __ldg(f_kind + p);
                    if (tk == TK_LPAREN) pd++; else if (tk == TK_RPAREN) pd--;
                    else if (tk == TK_LBRACE) bd++; else if (tk == TK_RBRACE) bd--;
                    else if (tk == TK_LBRACK) sd++; else if (tk == TK_RBRACK) sd--;
                    else if (pd == 0 && bd == 0 && sd == 0 && tk == want) break;
                    p++;
                }
            }
        }
    }
    for (uint32_t p = s; p < e; p++) {
        uint8_t tk = __ldg(f_kind + p);
        if (tk == TK_IDENT) {
            uint64_t h  = __ldg(f_val + p);
            uint32_t ln = __ldg(f_len + p);
            int32_t sid = tu_find_sym_ro(env, wave_src, env.sym_hash, h, f_src + __ldg(f_off + p), ln);
            if (sid < 0) return false;
            uint8_t sk = __ldg(&env.syms[sid].kind);
            if (sk == SYM_ENUMVAL || sk == SYM_TYPEDEF) continue;
            if (sk == SYM_FUNC && __ldg(&env.syms[sid].is_inline_asm) == 2 &&
                p + 1 < e && __ldg(f_kind + p + 1) == TK_LPAREN) {
                int d = 1; p += 2;
                while (p < e && d > 0) {
                    uint8_t ak = __ldg(f_kind + p);
                    if (ak == TK_LPAREN) d++; else if (ak == TK_RPAREN) d--;
                    p++;
                }
                p--;
                continue;
            }
            return false;
        } else if (tk == TK_SIZEOF || tk == TK_ALIGNOF || tk == TK_BUILTIN_OFFSETOF ||
                   tk == TK_BUILTIN_TYPES_COMPAT || tk == TK_BUILTIN_CONSTANT_P) {
            if (p + 1 < e && __ldg(f_kind + p + 1) == TK_LPAREN) {
                int d = 1; p += 2;
                while (p < e && d > 0) {
                    uint8_t ak = __ldg(f_kind + p);
                    if (ak == TK_LPAREN) d++; else if (ak == TK_RPAREN) d--;
                    p++;
                }
                p--;
            }
        } else if (tk == TK_STR || tk == TK_INC || tk == TK_DEC || tk == TK_ARROW || tk == TK_DOT ||
                   tk == TK_LBRACK || tk == TK_LBRACE || tk == TK_SEMI ||
                   (tk >= TK_ASSIGN && tk <= TK_OR_ASSIGN)) {
            return false;
        }
    }
    return true;
}

__device__ __forceinline__ bool fast_may_be_const_range(
    const uint8_t* f_kind, const uint32_t* f_off, const uint32_t* f_len,
    const uint64_t* f_val, const char* f_src,
    const char* wave_src, const TuEnv& env,
    uint32_t s, uint32_t e)
{
    if (s >= e || e - s > 4096u) return false;
    // O(1) fast-accept for Linux cpu_feature_enabled / static_cpu_has expressions starting with `(__builtin_constant_p(`!
    if (s + 1 < e && (__ldg(f_kind + s) == TK_BUILTIN_CONSTANT_P ||
        (__ldg(f_kind + s) == TK_LPAREN && __ldg(f_kind + s + 1) == TK_BUILTIN_CONSTANT_P))) {
        return true;
    }
    while (s + 1 < e && __ldg(f_kind + s) == TK_LPAREN && __ldg(f_kind + e - 1) == TK_RPAREN) {
        int d = 0; bool enc = true;
        for (uint32_t p = s; p < e - 1; p++) {
            uint8_t tk = __ldg(f_kind + p);
            if (tk == TK_LPAREN) d++;
            else if (tk == TK_RPAREN) { d--; if (d == 0) { enc = false; break; } }
        }
        if (enc) { s++; e--; } else break;
    }

    uint32_t qpos = UINT32_MAX, cpos = UINT32_MAX;
    uint32_t first_lor = UINT32_MAX, first_land = UINT32_MAX;
    bool has_top_bin_amp = false;
    {
        int pd = 0, bd = 0, sd = 0, qd = 0;
        for (uint32_t p = s; p < e; p++) {
            uint8_t tk = __ldg(f_kind + p);
            if (tk == TK_LPAREN) pd++; else if (tk == TK_RPAREN) pd--;
            else if (tk == TK_LBRACE) bd++; else if (tk == TK_RBRACE) bd--;
            else if (tk == TK_LBRACK) sd++; else if (tk == TK_RBRACK) sd--;
            else if (pd == 0 && bd == 0 && sd == 0) {
                if (tk == TK_QUEST) { if (qd == 0 && qpos == UINT32_MAX) qpos = p; qd++; }
                else if (tk == TK_COLON && qd > 0) { qd--; if (qd == 0 && cpos == UINT32_MAX) cpos = p; }
                else if (tk == TK_LOR && first_lor == UINT32_MAX) first_lor = p;
                else if (tk == TK_LAND && first_land == UINT32_MAX) first_land = p;
                else if (tk == TK_AMP && p > s) {
                    uint8_t pk = __ldg(f_kind + p - 1);
                    if (pk == TK_IDENT || pk == TK_INT || pk == TK_CHAR || pk == TK_RPAREN ||
                        pk == TK_RBRACK || pk == TK_RBRACE || pk == TK_INC || pk == TK_DEC) {
                        if (!(p + 2 == e && __ldg(f_kind + p + 1) == TK_INT && __ldg(f_val + p + 1) != 0ULL)) {
                            has_top_bin_amp = true;
                        }
                    }
                }
            }
        }
    }

    if (qpos != UINT32_MAX && cpos != UINT32_MAX) {
        return fast_atom_may_be_const(f_kind, f_off, f_len, f_val, f_src, wave_src, env, s, qpos, true);
    }

    if (first_lor != UINT32_MAX || first_land != UINT32_MAX) {
        uint8_t want = (first_lor != UINT32_MAX) ? TK_LOR : TK_LAND;
        uint32_t seg_s = s;
        uint32_t p = (want == TK_LOR) ? first_lor : first_land;
        int pd = 0, bd = 0, sd = 0;
        while (true) {
            if (fast_atom_may_be_const(f_kind, f_off, f_len, f_val, f_src, wave_src, env, seg_s, p, true)) {
                return true;
            }
            if (p >= e) return false;
            seg_s = p + 1; p = seg_s;
            while (p < e) {
                uint8_t tk = __ldg(f_kind + p);
                if (tk == TK_LPAREN) pd++; else if (tk == TK_RPAREN) pd--;
                else if (tk == TK_LBRACE) bd++; else if (tk == TK_RBRACE) bd--;
                else if (tk == TK_LBRACK) sd++; else if (tk == TK_RBRACK) sd--;
                else if (pd == 0 && bd == 0 && sd == 0 && tk == want) break;
                p++;
            }
        }
    }

    if (has_top_bin_amp) {
        int pd = 0, bd = 0, sd = 0;
        for (uint32_t p = s; p < e; p++) {
            uint8_t tk = __ldg(f_kind + p);
            if (tk == TK_LPAREN) pd++; else if (tk == TK_RPAREN) pd--;
            else if (tk == TK_LBRACE) bd++; else if (tk == TK_RBRACE) bd--;
            else if (tk == TK_LBRACK) sd++; else if (tk == TK_RBRACK) sd--;
            else if (pd == 0 && bd == 0 && sd == 0 && tk == TK_AMP && p > s) {
                uint8_t pk = __ldg(f_kind + p - 1);
                if (pk == TK_IDENT || pk == TK_INT || pk == TK_CHAR || pk == TK_RPAREN ||
                    pk == TK_RBRACK || pk == TK_RBRACE || pk == TK_INC || pk == TK_DEC) {
                    if (!(p + 2 == e && __ldg(f_kind + p + 1) == TK_INT && __ldg(f_val + p + 1) != 0ULL)) {
                        if (fast_atom_may_be_const(f_kind, f_off, f_len, f_val, f_src, wave_src, env, p + 1, e, true)) {
                            return true;
                        }
                    }
                }
            }
        }
    }

    return fast_atom_may_be_const(f_kind, f_off, f_len, f_val, f_src, wave_src, env, s, e, false);
}

// k_classify_trivial, passes 1 and 2: a body of the form `{ return [!] callee(args); }` whose arguments
// mention one of the function's parameters (np == 0: any identifier). Returns the callee's symbol or -1.
static __device__ __noinline__ int32_t cls_wrapper_callee(const TuEnv& env, const TokenStreamSoA& t, uint32_t bs, uint32_t be,
                                                          uint32_t ms, uint32_t np) {
    const uint8_t* wk = t.d_kind;
    if (be < bs + 7u || be - bs > 96u || __ldg(wk + bs) != TK_LBRACE || __ldg(wk + bs + 1u) != TK_RETURN) return -1;
    uint32_t q = bs + 2u;
    if (__ldg(wk + q) == TK_BANG) q++;
    if (__ldg(wk + q) != TK_IDENT || __ldg(wk + q + 1u) != TK_LPAREN) return -1;
    const uint32_t callee_tok = q;
    bool fwd = false;
    int pd = 1;
    q += 2u;
    while (q < be && pd > 0) {
        uint8_t k = __ldg(wk + q);
        if (k == TK_LPAREN) pd++;
        else if (k == TK_RPAREN) pd--;
        else if (k == TK_LBRACE || k == TK_SEMI || k == TK_INC || k == TK_DEC || (k >= TK_ASSIGN && k <= TK_OR_ASSIGN)) return -1;
        else if (k == TK_IDENT && __ldg(wk + q + 1u) != TK_LPAREN) {
            if (np == 0u) fwd = true;
            const uint64_t h = __ldg(t.d_val + q);
            for (uint32_t pi = 0; pi < np && pi < 8u; pi++)
                if (ms + pi < env.max_params && env.params[ms + pi].name_hash == h) fwd = true;
        }
        q++;
    }
    if (pd != 0 || !fwd || __ldg(wk + q) != TK_SEMI || q + 1u != be) return -1;
    int32_t csid = tu_find_sym(env, t.d_src, env.sym_hash, __ldg(t.d_val + callee_tok), t.d_src + __ldg(t.d_off + callee_tok), __ldg(t.d_len + callee_tok));
    return (csid >= 0 && env.syms[csid].kind == SYM_FUNC) ? csid : -1;
}
static __device__ __noinline__ bool cls_body_has_asm(const TokenStreamSoA& t, uint32_t bs, uint32_t be) {
    if (be < bs || be - bs > 4096u) return false;
    for (uint32_t c = bs; c <= be; c++) if (__ldg(t.d_kind + c) == TK_ASM) return true;
    return false;
}

// Is the `for` at token p of the form `for ([type] i = INT; i < INT; ...)` with at most UNR_MAX_TRIP iterations (step 1)? The code
// generator writes such a loop out (try_unroll_for), so a body that has no other loop counts as loop-free.
// Tokens of the body [b, e] that are the initialiser of a `static const` object: a table is data, and the limits for inlining are about code.
__device__ __noinline__ static uint32_t cls_table_toks(const uint8_t* k, uint32_t b, uint32_t e) {
    uint32_t sum = 0u;
    for (uint32_t p = b; p + 1u <= e; p++) {
        if (k[p] != TK_STATIC || k[p + 1u] != TK_CONST) continue;
        uint32_t q = p + 2u;
        while (q <= e && k[q] != TK_ASSIGN && k[q] != TK_SEMI && k[q] != TK_LBRACE) q++;
        if (q + 1u > e || k[q] != TK_ASSIGN || k[q + 1u] != TK_LBRACE) { p = q; continue; }
        uint32_t d = 0u;
        for (p = q + 1u; p <= e; p++) {
            if (k[p] == TK_LBRACE) d++;
            else if (k[p] == TK_RBRACE && --d == 0u) break;
            sum++;
        }
    }
    return sum;
}

__device__ static bool cls_short_const_for(const uint8_t* k, const uint64_t* v, uint32_t p, uint32_t e) {
    uint32_t q = p + 2u;
    if (q + 8u > e || __ldg(k + p + 1u) != TK_LPAREN) return false;
    for (uint32_t n = 0; n < 3u; n++) {
        const uint8_t t = __ldg(k + q);
        if (t == TK_INT_KW || t == TK_UNSIGNED || t == TK_LONG || t == TK_REGISTER) q++; else break;
    }
    if (q + 7u > e || __ldg(k + q) != TK_IDENT || __ldg(k + q + 1u) != TK_ASSIGN || __ldg(k + q + 2u) != TK_INT ||
        __ldg(k + q + 3u) != TK_SEMI || __ldg(k + q + 4u) != TK_IDENT || __ldg(v + q + 4u) != __ldg(v + q) ||
        __ldg(k + q + 6u) != TK_INT || __ldg(k + q + 7u) != TK_SEMI) return false;
    const uint8_t rel = __ldg(k + q + 5u);
    const uint64_t a = __ldg(v + q + 2u), b = __ldg(v + q + 6u);
    if (a > 4096u || b > 4096u) return false;
    if (rel == TK_LT || rel == TK_LE || rel == TK_NE) return b >= a && b - a < UNR_MAX_TRIP;
    if (rel == TK_GT || rel == TK_GE) return a >= b && a - b < UNR_MAX_TRIP;
    return false;
}

// Variables defined with a type gpucc does not have (ty_is_unsup), static initialisers with the address of a thread-local one. One block per TU.
__global__ void k_unsup_vars(TuEnv* __restrict__ d_envs) {
    TuEnv& env = d_envs[blockIdx.x];
    const uint32_t n = env.num_syms < env.max_syms ? env.num_syms : env.max_syms;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        const SymRec& s = env.syms[i];
        if (s.kind == SYM_VAR && (s.is_defined || s.section != SEC_UNDEF)) tu_need_type(env, s.type_id, s.name_off, s.name_len);
    }
    // The address of a thread-local variable is no constant
    const uint32_t nr = env.num_data_relocs < env.max_data_relocs ? env.num_data_relocs : env.max_data_relocs;
    for (uint32_t i = threadIdx.x; i < nr; i += blockDim.x) {
        const RelocRec& r = env.data_relocs[i];
        if (r.target_kind == REL_SYM && r.target_id < n && env.syms[r.target_id].tls) tu_diag(env, TUD_THREAD_LOCAL);
    }
}
// __attribute__((visibility("hidden"))) on any declaration of a name, and #pragma GCC visibility. One thread per token, as in k_mark_noinline. An
// attribute behind a declarator is that one's (`int a, b VIS;`), one in front of the first is for all of them.
__global__ void k_mark_vis(TokenStreamSoA ts, uint32_t n_tok, const TuDesc* __restrict__ d_tus, uint32_t num_tus, TuEnv* __restrict__ d_envs, bool over_all) {
    const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tok || __ldg(ts.d_kind + t) != TK_IDENT) return;
    const uint64_t h = __ldg(ts.d_val + t);
    const bool weak = h == decl_fnv1a_cstr("weak") && t >= 2u && __ldg(ts.d_kind + t - 2u) == TK_HASH;      // #pragma weak
    if (h != decl_fnv1a_cstr("visibility") && h != decl_fnv1a_cstr("__visibility__") && !weak) return;
    uint32_t tu0 = 0u, tu1 = num_tus;
    if (!over_all) {
        uint32_t lo = 0u, hi = num_tus;
        while (lo + 1u < hi) { const uint32_t m = (lo + hi) >> 1; if (d_tus[m].tok_start <= t) lo = m; else hi = m; }
        tu0 = lo; tu1 = lo + 1u;
    }
    if (weak) {
        if (t + 1u >= n_tok || __ldg(ts.d_kind + t + 1u) != TK_IDENT) return;
        const uint32_t tag = over_all ? 0x40000000u : 0u; const bool to = t + 3u < n_tok && __ldg(ts.d_kind + t + 2u) == TK_ASSIGN && __ldg(ts.d_kind + t + 3u) == TK_IDENT;
        for (uint32_t u = tu0; u < tu1; u++) {
            TuEnv& env = d_envs[u];
            auto find = [&](uint32_t q) { return tu_find_sym_ro(env, ts.d_src, env.sym_hash, __ldg(ts.d_val + q), ts.d_src + __ldg(ts.d_off + q), __ldg(ts.d_len + q)); };
            int32_t sid = find(t + 1u);
            if (sid >= 0 && (env.syms[sid].kind == SYM_FUNC || env.syms[sid].kind == SYM_VAR)) env.syms[sid].is_weak = 1;
            if (!to || (sid >= 0 && env.syms[sid].is_defined)) continue;
            const int32_t tg = find(t + 3u);
            if (tg < 0 || !env.syms[tg].is_defined) continue;       // (a target of another file: gcc says nothing either)
            if (sid < 0) {
                SymRec sr{}; sr.name_hash = __ldg(ts.d_val + t + 1u); sr.name_off = __ldg(ts.d_off + t + 1u) | tag; sr.name_len = __ldg(ts.d_len + t + 1u); sr.type_id = env.syms[tg].type_id; sr.kind = env.syms[tg].kind; sr.section = SEC_UNDEF; sr.is_weak = 1;
                sid = tu_add_sym(env, env.sym_hash, sr); if (sid < 0) continue;
            }
            SymRec& s = env.syms[sid]; s.alias_off = __ldg(ts.d_off + t + 3u) | tag; s.alias_len = __ldg(ts.d_len + t + 3u); s.is_alias = 1; s.linkage = LINK_GLOBAL; s.is_defined = 1;
        }
        return;
    }
    auto what = [&](uint32_t at, uint32_t skip) -> uint8_t {       // the word at token `at`, inside quotes (skip = 1) or not
        const char* p = ts.d_src + __ldg(ts.d_off + at) + skip; const uint32_t n = __ldg(ts.d_len + at) - 2u * skip;
        if (n == 7u && dev_streq(p, 7u, "default", 7u)) return VIS_DEFAULT;
        if (n == 6u && dev_streq(p, 6u, "hidden", 6u)) return VIS_HIDDEN;
        if (n == 8u && dev_streq(p, 8u, "internal", 8u)) return VIS_INTERNAL;
        if (n == 9u && dev_streq(p, 9u, "protected", 9u)) return VIS_PROTECTED;
        return 0u;
    };
    if (t >= 3u && __ldg(ts.d_val + t - 1u) == decl_fnv1a_cstr("GCC") && __ldg(ts.d_kind + t - 3u) == TK_HASH) {
        uint8_t v = 0u;
        if (t + 3u < n_tok && __ldg(ts.d_val + t + 1u) == decl_fnv1a_cstr("push") && __ldg(ts.d_kind + t + 2u) == TK_LPAREN) v = what(t + 3u, 0u);
        else if (t + 1u < n_tok && __ldg(ts.d_val + t + 1u) != decl_fnv1a_cstr("pop")) return;
        for (uint32_t u = tu0; u < tu1; u++) {
            const uint32_t i = atomicAdd(&d_envs[u].num_vis, 1u);
            if (i >= VIS_MAX_EVENTS) { tu_diag(d_envs[u], TUD_CTORS); continue; }
            d_envs[u].vis_ev[2u * i] = __ldg(ts.d_off + t) | (over_all ? 0x40000000u : 0u); d_envs[u].vis_ev[2u * i + 1u] = v;
        }
        return;
    }
    if (t + 2u >= n_tok || __ldg(ts.d_kind + t + 1u) != TK_LPAREN || __ldg(ts.d_kind + t + 2u) != TK_STR) return;
    const uint8_t v = what(t + 2u, 1u);
    if (!v) return;
    int d = 0; uint32_t p = t, at = 0u; bool in_attr = false;
    for (uint32_t n = 0; p > 0u && n < 512u; n++) {
        p--;
        const uint8_t k = __ldg(ts.d_kind + p);
        if (k == TK_RPAREN) d++; else if (k == TK_LPAREN) { if (in_attr && d == 0) return; d--; }      // (`int (*VIS f)(int)`, `int f(int a VIS)`: not the name's; gcc ignores it there)
        else if (k == TK_ATTRIBUTE && d == -2 && !in_attr) { in_attr = true; d = 0; at = p; }
        else if (d == 0 && in_attr && (k == TK_SEMI || k == TK_LBRACE || k == TK_RBRACE || k == TK_EOF)) { p++; break; }
        else if (!in_attr && (k == TK_SEMI || k == TK_LBRACE || k == TK_RBRACE || k == TK_EOF)) return;
    }
    if (!in_attr) return;
    // The names declared from here to the `;`, the body or the initialiser's end
    auto mark = [&](uint32_t q) {
        for (uint32_t u = tu0; u < tu1; u++) {
            TuEnv& env = d_envs[u];
            const int32_t sid = tu_find_sym_ro(env, ts.d_src, env.sym_hash, __ldg(ts.d_val + q), ts.d_src + __ldg(ts.d_off + q), __ldg(ts.d_len + q));
            if (sid >= 0 && (env.syms[sid].kind == SYM_FUNC || env.syms[sid].kind == SYM_VAR)) env.syms[sid].vis = v;
        }
    };
    uint32_t last = UINT32_MAX; bool named = false; d = 0;      // named: the declarator at hand has its name
    for (uint32_t n = 0; p < n_tok && n < 4096u; p++, n++) {
        const uint8_t k = __ldg(ts.d_kind + p);
        if (p == at && last != UINT32_MAX) { mark(last); return; }
        if (k == TK_ATTRIBUTE || k == TK_ASM || k == TK_TYPEOF) {   // skip its parentheses
            while (p + 1u < n_tok && __ldg(ts.d_kind + p) != TK_LPAREN) p++;
            int e = 0;
            for (; p < n_tok; p++) { const uint8_t q = __ldg(ts.d_kind + p); if (q == TK_LPAREN) e++; else if (q == TK_RPAREN && --e == 0) break; else if (q == TK_EOF) return; }
            continue;
        }
        if (k == TK_LPAREN || k == TK_LBRACK || (k == TK_LBRACE && named && d > 0)) { d++; continue; }
        if (k == TK_RPAREN || k == TK_RBRACK || (k == TK_RBRACE && d > 0)) { d--; continue; }
        if (k == TK_EOF || (k == TK_SEMI && d == 0) || k == TK_LBRACE) break;
        if (k == TK_COMMA && d == 0) { named = false; continue; }
        if (k == TK_ASSIGN && d == 0) {     // over the initialiser
            int e = 0;
            for (p++; p < n_tok; p++) { const uint8_t q = __ldg(ts.d_kind + p); if (q == TK_LPAREN || q == TK_LBRACE || q == TK_LBRACK) e++; else if (q == TK_RPAREN || q == TK_RBRACE || q == TK_RBRACK) e--; else if (q == TK_EOF) return; else if (e == 0 && (q == TK_COMMA || q == TK_SEMI)) break; }
            p--; continue;
        }
        if (k != TK_IDENT || named || p + 1u >= n_tok) continue;
        const uint8_t k1 = __ldg(ts.d_kind + p + 1u);
        if (k1 != TK_LPAREN && k1 != TK_LBRACK && k1 != TK_SEMI && k1 != TK_COMMA && k1 != TK_ASSIGN && k1 != TK_RPAREN && k1 != TK_ATTRIBUTE && k1 != TK_ASM) continue;
        bool sym = false;                   // (not the name of a type)
        for (uint32_t u = tu0; u < tu1 && !sym; u++) {
            const TuEnv& env = d_envs[u];
            const int32_t sid = tu_find_sym_ro(env, ts.d_src, env.sym_hash, __ldg(ts.d_val + p), ts.d_src + __ldg(ts.d_off + p), __ldg(ts.d_len + p));
            sym = sid >= 0 && (env.syms[sid].kind == SYM_FUNC || env.syms[sid].kind == SYM_VAR);
        }
        if (!sym) continue;
        named = true; last = p;
        if (p > at) mark(p);                // the attribute stood in front of the first declarator
    }
}
// What the pragmas say about names without an attribute, then -fvisibility= for what this file defines. One block per TU, one thread per symbol.
__global__ void k_apply_vis(TuEnv* __restrict__ d_envs, uint32_t deflt) {
    TuEnv& env = d_envs[blockIdx.x];
    const uint32_t ne = env.num_vis < VIS_MAX_EVENTS ? env.num_vis : VIS_MAX_EVENTS, n = env.num_syms < env.max_syms ? env.num_syms : env.max_syms;
    if (ne == 0u && deflt == 0u) return;
    if (threadIdx.x == 0u)                  // in the order of the text: a header set first, then the file
        for (uint32_t i = 1u; i < ne; i++) {
            const uint32_t o = env.vis_ev[2u * i], w = env.vis_ev[2u * i + 1u]; uint32_t j = i;
            for (; j > 0u && (env.vis_ev[2u * j - 2u] ^ 0x40000000u) > (o ^ 0x40000000u); j--) { env.vis_ev[2u * j] = env.vis_ev[2u * j - 2u]; env.vis_ev[2u * j + 1u] = env.vis_ev[2u * j - 1u]; }
            env.vis_ev[2u * j] = o; env.vis_ev[2u * j + 1u] = w;
        }
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        SymRec& s = env.syms[i];
        if ((s.kind != SYM_VAR && s.kind != SYM_FUNC) || s.linkage == LINK_STATIC || s.linkage == LINK_LOCAL || s.vis != 0u) continue;
        uint8_t st[16]; uint32_t sp = 0u;
        if (ne != 0u && !(s.name_off & 0x80000000u))
            for (uint32_t k = 0u; k < ne && (env.vis_ev[2u * k] ^ 0x40000000u) < (s.name_off ^ 0x40000000u); k++) {
                const uint32_t w = env.vis_ev[2u * k + 1u];
                if (w != 0u) { if (sp < 16u) st[sp] = (uint8_t)w; sp++; } else if (sp > 0u) sp--;
            }
        if (sp > 0u) s.vis = st[sp < 16u ? sp - 1u : 15u];
        else if (deflt != 0u && s.is_defined) s.vis = (uint8_t)deflt;
    }
}

// __attribute__((constructor)), destructor, with a priority or without, on any declaration of a function: the function goes into the
// TU's list. One thread per token, as in k_mark_noinline; k_emit_ctors makes the sections from the list.
__global__ void k_mark_ctor(TokenStreamSoA ts, uint32_t n_tok, const TuDesc* __restrict__ d_tus, uint32_t num_tus, TuEnv* __restrict__ d_envs, bool over_all) {
    const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tok || __ldg(ts.d_kind + t) != TK_IDENT) return;
    const uint64_t h = __ldg(ts.d_val + t);
    constexpr uint64_t C1 = decl_fnv1a_cstr("constructor"), C2 = decl_fnv1a_cstr("__constructor__"), D1 = decl_fnv1a_cstr("destructor"), D2 = decl_fnv1a_cstr("__destructor__");
    if (h != C1 && h != C2 && h != D1 && h != D2) return;
    const uint8_t what = (h == C1 || h == C2) ? 1u : 2u;
    uint32_t prio = 0u;
    if (t + 2u < n_tok && __ldg(ts.d_kind + t + 1u) == TK_LPAREN && __ldg(ts.d_kind + t + 2u) == TK_INT) prio = (uint32_t)__ldg(ts.d_val + t + 2u) & 0xFFFFu;
    int d = 0; uint32_t p = t; bool in_attr = false;
    for (uint32_t n = 0; p > 0u && n < 512u; n++) {
        p--;
        const uint8_t k = __ldg(ts.d_kind + p);
        if (k == TK_RPAREN) d++; else if (k == TK_LPAREN) d--;
        else if (k == TK_ATTRIBUTE && d == -2 && !in_attr) { in_attr = true; d = 0; }
        else if (d == 0 && in_attr && (k == TK_SEMI || k == TK_LBRACE || k == TK_RBRACE || k == TK_EOF)) { p++; break; }
        else if (!in_attr && (k == TK_SEMI || k == TK_LBRACE || k == TK_RBRACE || k == TK_EOF)) return;
    }
    if (!in_attr) return;
    uint32_t tu0 = 0u, tu1 = num_tus;
    if (!over_all) {
        uint32_t lo = 0u, hi = num_tus;
        while (lo + 1u < hi) { const uint32_t m = (lo + hi) >> 1; if (d_tus[m].tok_start <= t) lo = m; else hi = m; }
        tu0 = lo; tu1 = lo + 1u;
    }
    for (uint32_t n = 0; p < n_tok && n < 1024u; p++, n++) {
        const uint8_t k = __ldg(ts.d_kind + p);
        if (k == TK_ATTRIBUTE || k == TK_ASM || k == TK_TYPEOF) {
            while (p + 1u < n_tok && __ldg(ts.d_kind + p) != TK_LPAREN) p++;
            int e = 0;
            for (; p < n_tok; p++) { const uint8_t q = __ldg(ts.d_kind + p); if (q == TK_LPAREN) e++; else if (q == TK_RPAREN && --e == 0) break; else if (q == TK_EOF) return; }
            continue;
        }
        if (k == TK_SEMI || k == TK_LBRACE || k == TK_ASSIGN || k == TK_EOF) break;
        if (k != TK_IDENT || p + 1u >= n_tok || (__ldg(ts.d_kind + p + 1u) != TK_LPAREN && __ldg(ts.d_kind + p + 1u) != TK_RPAREN)) continue;
        bool any = false;
        for (uint32_t u = tu0; u < tu1; u++) {
            TuEnv& env = d_envs[u];
            const int32_t sid = tu_find_sym_ro(env, ts.d_src, env.sym_hash, __ldg(ts.d_val + p), ts.d_src + __ldg(ts.d_off + p), __ldg(ts.d_len + p));
            if (sid < 0 || env.syms[sid].kind != SYM_FUNC) continue;
            any = true;
            const uint32_t i = atomicAdd(&env.num_ctors, 1u);
            if (i >= 32u) { tu_diag(env, TUD_CTORS); continue; }
            env.ctors[2u * i] = (uint32_t)sid | ((uint32_t)what << 30); env.ctors[2u * i + 1u] = t | (over_all ? 0u : 0x80000000u);
            if (prio) env.syms[sid].ctor_prio = (uint16_t)prio;
        }
        if (any) break;   // (the declarator; what follows are its parameters)
    }
}
// One entry of .init_array or .fini_array (with .NNNNN for a priority) for every function of the list that is defined here, in the
// order of the file; the linker and the C library do the rest.
__global__ void k_emit_ctors(TokenStreamSoA ts, const TuDesc* __restrict__ d_tus, uint32_t num_tus, TuEnv* __restrict__ d_envs) {
    const uint32_t u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= num_tus) return;
    TuEnv& env = d_envs[u];
    const uint32_t n = env.num_ctors < 32u ? env.num_ctors : 32u;
    uint32_t num = 0u;
    if (n > 1u) {   // the order is that of the definitions: where each of them stands
        int d = 0; uint32_t cand = UINT32_MAX, at = 0u;
        for (uint32_t p = d_tus[u].tok_start, e = p + d_tus[u].tok_count; p < e; p++) {
            const uint8_t k = __ldg(ts.d_kind + p);
            if (k == TK_LBRACE) { if (d++ == 0 && cand != UINT32_MAX) env.ctors[2u * cand + 1u] = 0x80000000u | at; cand = UINT32_MAX; }
            else if (k == TK_RBRACE) { if (d > 0) d--; }
            else if (d == 0 && k == TK_SEMI) cand = UINT32_MAX;
            else if (d == 0 && k == TK_IDENT && p + 1u < e && __ldg(ts.d_kind + p + 1u) == TK_LPAREN)
                for (uint32_t i = 0; i < n; i++) if (env.syms[env.ctors[2u * i] & 0x3FFFFFFFu].name_hash == __ldg(ts.d_val + p)) { cand = i; at = p; break; }
        }
        for (uint32_t i = 0; i < n; i++) for (uint32_t j = 0; j < i; j++)   // the same function twice: one place
            if (((env.ctors[2u * i] ^ env.ctors[2u * j]) & 0x3FFFFFFFu) == 0u) env.ctors[2u * i + 1u] = env.ctors[2u * j + 1u];
    }
    for (uint32_t done = 0; done < n; done++) {
        uint32_t b = UINT32_MAX;
        for (uint32_t i = 0; i < n; i++) if (env.ctors[2u * i] != UINT32_MAX && (b == UINT32_MAX || env.ctors[2u * i + 1u] < env.ctors[2u * b + 1u])) b = i;
        if (b == UINT32_MAX) return;
        const uint32_t sid = env.ctors[2u * b] & 0x3FFFFFFFu, what = env.ctors[2u * b] >> 30;
        env.ctors[2u * b] = UINT32_MAX;
        SymRec& sr = env.syms[sid];
        if (!sr.is_defined || (sr.ctor & what)) continue;      // (declared only, or on two declarations)
        sr.ctor |= (uint8_t)what;
        char nm[20]; uint32_t l = 0;
        for (const char* q = (what == 1u) ? ".init_array" : ".fini_array"; *q; q++) nm[l++] = *q;
        if (sr.ctor_prio) { nm[l++] = '.'; for (uint32_t dv = 10000u; dv; dv /= 10u) nm[l++] = (char)('0' + (sr.ctor_prio / dv) % 10u); }
        const uint32_t so = tu_alloc_synth(env, l + 1u), doff = tu_alloc_data(env, 8u, 8u);
        const uint32_t ridx = atomicAdd(&env.num_data_relocs, 1u), cd = atomicAdd(&env.num_cdata_items, 1u);
        if (so == UINT32_MAX || doff == UINT32_MAX || ridx >= env.max_data_relocs || !env.cdata_items || cd >= env.max_cdata_items) { tu_diag(env, TUD_CTORS); return; }
        for (uint32_t i = 0; i <= l; i++) env.synth_names[so + i] = i < l ? nm[i] : '\0';
        const uint8_t sec = tu_get_or_add_custom_sec(env, ts.d_src, 0x80000000u | so, l, false, false, false, 8u);
        if (sec < SEC_FIRST_CUSTOM) { tu_diag(env, TUD_CTORS); return; }
        for (uint32_t i = 0; i < 8u; i++) env.data[doff + i] = 0;
        env.data_relocs[ridx] = RelocRec{doff, sid, 0, R_X86_64_64, REL_SYM, sec, 0};
        sr.is_referenced |= 4u;
        const uint32_t vn = tu_alloc_synth(env, 24u);          // the object the section holds
        if (vn == UINT32_MAX) { tu_diag(env, TUD_CTORS); return; }
        uint32_t vl = 0;
        for (const char* q = (what == 1u) ? ".Lctor" : ".Ldtor"; *q; q++) env.synth_names[vn + vl++] = *q;
        for (uint32_t dv = 1000000000u; dv; dv /= 10u) env.synth_names[vn + vl++] = (char)('0' + (num / dv) % 10u);      // (not sid, which depends on timing)
        num++;
        env.synth_names[vn + vl] = '\0';
        SymRec es{};
        es.name_hash = fnv1a_hash(env.synth_names + vn, vl); es.name_off = 0x80000000u | vn; es.name_len = vl;
        es.kind = SYM_VAR; es.linkage = LINK_STATIC; es.section = sec; es.is_defined = 1; es.type_id = TID_U64; es.val = (int64_t)doff;
        const int32_t esid = tu_add_sym(env, env.sym_hash, es);
        if (esid < 0) { tu_diag(env, TUD_CTORS); return; }
        env.cdata_items[cd] = CustomDataItem{(uint32_t)esid, doff, 8u, 8u, 0u, (uint8_t)(sec - SEC_FIRST_CUSTOM), {1, 0, 0}};
    }
}

// noinline, noclone, noipa and cold count on whichever declaration of a function they stand (`void f(int) __attribute__((noinline));`
// in front of a plain definition). One thread per token: at such a name inside `__attribute__((...))` every function declared by
// the declaration around it is marked, in all TUs for the shared header tokens (over_all; marking too many does no harm).
__global__ void k_mark_noinline(TokenStreamSoA ts, uint32_t n_tok, const TuDesc* __restrict__ d_tus, uint32_t num_tus, TuEnv* __restrict__ d_envs, bool over_all) {
    const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tok || __ldg(ts.d_kind + t) != TK_IDENT) return;
    const uint64_t h = __ldg(ts.d_val + t);
    constexpr uint64_t H1 = decl_fnv1a_cstr("noinline"), H2 = decl_fnv1a_cstr("__noinline__"), H3 = decl_fnv1a_cstr("noipa"), H4 = decl_fnv1a_cstr("__noipa__"),
                       H5 = decl_fnv1a_cstr("cold"), H6 = decl_fnv1a_cstr("__cold__"), H7 = decl_fnv1a_cstr("noclone"), H8 = decl_fnv1a_cstr("__noclone__"),
                       H9 = decl_fnv1a_cstr("returns_twice"), HA = decl_fnv1a_cstr("__returns_twice__");
    if (h != H1 && h != H2 && h != H3 && h != H4 && h != H5 && h != H6 && h != H7 && h != H8 && h != H9 && h != HA) return;
    // the `__attribute__` in front, then the start of the declaration
    int d = 0; uint32_t p = t; bool in_attr = false;
    for (uint32_t n = 0; p > 0u && n < 512u; n++) {
        p--;
        const uint8_t k = __ldg(ts.d_kind + p);
        if (k == TK_RPAREN) d++; else if (k == TK_LPAREN) d--;
        else if (k == TK_ATTRIBUTE && d == -2 && !in_attr) { in_attr = true; d = 0; }
        else if (d == 0 && in_attr && (k == TK_SEMI || k == TK_LBRACE || k == TK_RBRACE || k == TK_EOF)) { p++; break; }
        else if (!in_attr && (k == TK_SEMI || k == TK_LBRACE || k == TK_RBRACE || k == TK_EOF)) return;
    }
    if (!in_attr) return;
    uint32_t tu0 = 0u, tu1 = num_tus;
    if (!over_all) {
        uint32_t lo = 0u, hi = num_tus;
        while (lo + 1u < hi) { const uint32_t m = (lo + hi) >> 1; if (d_tus[m].tok_start <= t) lo = m; else hi = m; }
        tu0 = lo; tu1 = lo + 1u;
    }
    d = 0;
    for (uint32_t n = 0; p < n_tok && n < 1024u; p++, n++) {
        const uint8_t k = __ldg(ts.d_kind + p);
        if (k == TK_ATTRIBUTE || k == TK_ASM || k == TK_TYPEOF) {   // skip its parentheses
            while (p + 1u < n_tok && __ldg(ts.d_kind + p) != TK_LPAREN) p++;
            int e = 0;
            for (; p < n_tok; p++) { const uint8_t q = __ldg(ts.d_kind + p); if (q == TK_LPAREN) e++; else if (q == TK_RPAREN && --e == 0) break; else if (q == TK_EOF) return; }
            continue;
        }
        if (k == TK_LPAREN) d++; else if (k == TK_RPAREN) d--;
        else if (k == TK_SEMI || k == TK_LBRACE || k == TK_ASSIGN || k == TK_EOF) break;
        else if (k == TK_IDENT && p + 1u < n_tok && (__ldg(ts.d_kind + p + 1u) == TK_LPAREN || (d > 0 && __ldg(ts.d_kind + p + 1u) == TK_RPAREN && __ldg(ts.d_kind + p + 2u) == TK_LPAREN))) {
            const uint64_t nh = __ldg(ts.d_val + p);
            for (uint32_t u = tu0; u < tu1; u++) {
                TuEnv& env = d_envs[u];
                const int32_t sid = tu_find_sym_ro(env, ts.d_src, env.sym_hash, nh, ts.d_src + __ldg(ts.d_off + p), __ldg(ts.d_len + p));
                if (sid >= 0 && env.syms[sid].kind == SYM_FUNC) env.syms[sid].no_inline = 1;
            }
        }
    }
}

// May a helper with this asm statement be put into its callers? Only one that the optimizer will know everything about there (IR_ASM_KNOWN): judged by its
// strings, and no in case of doubt, because one unknown statement keeps the optimizer out of the whole caller.
static __device__ __noinline__ bool asm_stmt_plain(const uint8_t* __restrict__ kind, const uint32_t* __restrict__ off, const uint32_t* __restrict__ len, const char* __restrict__ src, uint32_t p, uint32_t e) {
    uint32_t q = p + 1u;
    while (q <= e && __ldg(kind + q) != TK_LPAREN) { if (__ldg(kind + q) == TK_GOTO || __ldg(kind + q) == TK_SEMI) return false; q++; }
    int d = 1, part = 0;
    for (q++; q <= e && d > 0; q++) {
        const uint8_t k = __ldg(kind + q);
        if (k == TK_LPAREN) d++;
        else if (k == TK_RPAREN) d--;
        else if (k == TK_COLON && d == 1) part++;
        if (k != TK_STR || d != 1) continue;
        const char* s = src + __ldg(off + q); const uint32_t l = __ldg(len + q);
        if (l > 400u) return false;
        for (uint32_t i = 1u; i + 1u < l; i++) {
            const char c = s[i], n = s[i + 1u], b = s[i - 1u];
            if ((part == 1 || part == 2) && c == 'b') return false;                                                      // rbx is its caller's
            if (c == 'b' && (n == 'x' || n == 'p')) return false;
            if (c == 's' && n == 'p') return false;
            if (c == 'r' && n == '1' && s[i + 2u] >= '2' && s[i + 2u] <= '5') return false;
            if (c == 'p' && ((n == 'u' && s[i + 2u] == 's') || (n == 'o' && s[i + 2u] == 'p' && s[i + 3u] != 'c'))) return false;      // push, pop
            if (c == 'c' && n == 'a' && s[i + 2u] == 'l') return false;
            if (c == 'r' && n == 'e' && s[i + 2u] == 't') return false;
            if (c == 'l' && n == 'e' && s[i + 2u] == 'a' && s[i + 3u] == 'v') return false;
            if (c == '.' && n >= 'a' && n <= 'z') return false;
            if (c == ':' && !(b >= '0' && b <= '9')) return false;
        }
    }
    return d == 0;
}

// Stage A1 (ZERO STACK): detects `is_inline_asm == 1` (TK_ASM) and trivial `is_inline_asm == 2`
// ONLY on functions that are ACTUALLY directly called somewhere in their TU (`d_job_alive[jid] & 4u`)!
// -fprofile, -fprofile-use: a checksum of every function's source text, as far as its sites depend on it: names, operators and the kind of everything
// else (numbers may change, __LINE__ does with every edit above). With -fprofile-use a function with another checksum than the profile has
// gets 0, which hides its records, and the entry is marked for the report (prof_report_changed).
__global__ void k_prof_sums(TokenStreamSoA ts, TokenStreamSoA pch_ts, const FuncJob* __restrict__ d_flat_raw, const uint32_t* __restrict__ d_bfs_queue,
                            uint32_t bfs_alive, TuEnv* __restrict__ d_envs) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= bfs_alive) return;
    const FuncJob& fj = d_flat_raw[d_bfs_queue[idx]];
    TuEnv& env = d_envs[fj.tu_id];
    if (fj.sym_id >= env.max_syms) return;
    const bool in_pch = ((fj.func_flags & 256u) != 0) && (pch_ts.d_src != nullptr);
    const uint8_t* kind = in_pch ? pch_ts.d_kind : ts.d_kind; const uint64_t* val = in_pch ? pch_ts.d_val : ts.d_val;
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t p = fj.body_start; p <= fj.body_end; p++) {
        const uint8_t k = __ldg(kind + p);
        h = (h ^ k) * 1099511628211ULL;
        if (k == TK_IDENT) h = (h ^ __ldg(val + p)) * 1099511628211ULL;
        h ^= h >> 29;
    }
    uint32_t s = (uint32_t)(h ^ (h >> 32)) | 1u;
    if (env.prof.mode & 2u) {
        ProfEnt* e = (ProfEnt*)prof_find(env.prof, prof_site_key(env.syms[fj.sym_id].name_hash, PROF_K_SUM, 0u, 0u));
        if (e && e->val != s) { e->heat = PROF_SUM_CHANGED; if (!(env.prof.mode & 1u)) s = 0u; }
    }
    env.prof.sums[fj.sym_id] = s;
}

__global__ void k_classify_trivial(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_bfs_queue,
    uint32_t* __restrict__ d_job_alive,
    uint32_t bfs_alive,
    TuEnv* __restrict__ d_envs,
    uint32_t pass = 0u)   // 1: second run, kernel model only: wrappers of the asm helpers found by the first
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= bfs_alive) return;
    uint32_t jid = d_bfs_queue[idx];
    if ((d_job_alive[jid] & 4u) == 0u) return; // NEVER directly called -> inlining/const-folding can NEVER fire!
    FuncJob& fj = d_flat_raw[jid];
    TuEnv& env = d_envs[fj.tu_id];
    uint32_t sid = fj.sym_id;
    // External linkage: only a class 5 candidate (its out-of-line copy is always emitted), and only when the definition
    // here is the one every caller gets: not weak, no -fPIC (FE_NO_EXTERN_INLINE).
    const bool is_ext = !(fj.func_flags & 128u);
    if (is_ext && (pass != 0u || !cf_hosted_opt(env.compile_flags) || (env.tgt.fe_off & FE_NO_EXTERN_INLINE) ||
                   sid >= env.max_syms || env.syms[sid].is_weak || env.syms[sid].is_alias)) {
        if (pass == 0u) d_job_alive[jid] |= (uint32_t)INLF_NOT_STATIC << 8;
        return;
    }
    if (sid >= env.max_syms || env.syms[sid].is_inline_asm != 0) return;

    if (pass != 0u) {
        // A `static inline` function that only hands one of its parameters on to an asm helper which must be
        // inlined (class 1), e.g. Linux `static_key_false(key) { return arch_static_branch(key, false); }`:
        // the helper's asm needs the value as a link-time constant (`"i"(key)`), which it can only be at
        // the wrapper's call sites. So the wrapper is inlined too and gets no out-of-line copy (in one its
        // asm operand would be empty: a `__jump_table` entry without a key).
        // Shape: `{ return [!] callee(args); }` with a parameter mentioned in the arguments.
        // Pass 1 takes wrappers of functions whose own body has `asm`; pass 2 also wrappers of pass-1
        // wrappers (`__perf_sw_enabled(e)` -> `static_key_false(&keys[e])` -> asm). Both tests read only
        // tokens and the marks of the first run, so the result does not depend on thread timing.
        if (!(env.compile_flags & CF_KERNEL_MODEL) || !(fj.func_flags & 1u) || fj.tok_len > 96u) return;
        bool w_pch = ((fj.func_flags & 256u) != 0) && (pch_ts.d_src != nullptr);
        uint32_t tid = fj.type_id;
        if (tid >= env.max_types) return;
        int32_t csid = cls_wrapper_callee(env, w_pch ? pch_ts : ts, fj.body_start, fj.body_end,
                                          env.types[tid].members_start, env.types[tid].members_count);
        if (csid < 0 || env.syms[csid].is_inline_asm != 1) return;
        const uint32_t cbs = env.syms[csid].body_start, cbe = env.syms[csid].body_end;
        const TokenStreamSoA& cts = (cbs & 0x80000000u) ? pch_ts : ts;
        if (!cts.d_kind) return;
        bool ok = cls_body_has_asm(cts, cbs & 0x7FFFFFFFu, cbe);
        if (!ok && pass >= 2u) {
            // the callee is itself such a wrapper (its parameters are not at hand here: any identifier counts)
            int32_t dsid = cls_wrapper_callee(env, cts, cbs & 0x7FFFFFFFu, cbe, 0u, 0u);
            if (dsid >= 0 && env.syms[dsid].is_inline_asm == 1) {
                const uint32_t dbs = env.syms[dsid].body_start;
                const TokenStreamSoA& dts = (dbs & 0x80000000u) ? pch_ts : ts;
                ok = dts.d_kind && cls_body_has_asm(dts, dbs & 0x7FFFFFFFu, env.syms[dsid].body_end);
            }
        }
        if (!ok) return;
        env.syms[sid].is_inline_asm = 1;
        env.syms[sid].body_start = fj.body_start | (w_pch ? 0x80000000u : 0u);
        env.syms[sid].body_end   = fj.body_end;
        fj.func_flags |= 2u;
        return;
    }

    bool in_pch = ((fj.func_flags & 256u) != 0) && (pch_ts.d_src != nullptr);
    const uint8_t*  f_kind = in_pch ? pch_ts.d_kind : ts.d_kind;
    const uint32_t* f_off  = in_pch ? pch_ts.d_off  : ts.d_off;
    const uint32_t* f_len  = in_pch ? pch_ts.d_len  : ts.d_len;
    const uint64_t* f_val  = in_pch ? pch_ts.d_val  : ts.d_val;
    const char*     f_src  = in_pch ? pch_ts.d_src  : ts.d_src;
    uint32_t pch_body_bit = in_pch ? 0x80000000u : 0u;

    uint32_t body_s = fj.body_start;
    uint32_t body_e = fj.body_end;
    uint32_t tlen   = fj.tok_len;
    uint32_t decl_tid = fj.type_id;
    bool is_si = (fj.func_flags & 1u) != 0;

    // 1. Detect `is_inline_asm == 1` (small `static inline` containing `TK_ASM` that ACTUALLY needs inlining!)
    // Simple register/memory-only asm helpers (e.g. `readl`, `writel`, `__ffs`, `fls`) work 100% out-of-line
    // and avoid 58x re-parsing `gen_inline_asm` inside hot callers like `e1000_update_stats` & `arch_show_interrupts`!
    if (is_si && tlen <= 320u && decl_tid < env.max_types && env.types[decl_tid].members_count > 0) {
        uint32_t ms = env.types[decl_tid].members_start;
        uint32_t np = env.types[decl_tid].members_count;
        uint64_t phash[8];
        uint32_t nph = (np <= 8u) ? np : 8u;
        bool param_has_as = false;
        for (uint32_t pi = 0; pi < nph; pi++) {
            if (ms + pi < env.max_params) {
                phash[pi] = env.params[ms + pi].name_hash;
                uint32_t ptid = env.params[ms + pi].type_id;
                if (ptid < env.max_types) {
                    const TypeRec& pt = env.types[ptid];
                    if (pt.addr_space != 0 || (pt.kind == TY_PTR && pt.base < env.max_types && env.types[pt.base].addr_space != 0)) {
                        param_has_as = true;
                    }
                }
            } else {
                phash[pi] = 0ULL;
            }
        }
        bool has_asm = false, asm_uses_param = false, must_inline = param_has_as;
        for (uint32_t ap = body_s; ap <= body_e; ap++) {
            uint8_t ak = __ldg(f_kind + ap);
            if (ak == TK_BUILTIN_CONSTANT_P || ak == TK_IF) {
                must_inline = true;
            } else if (ak == TK_ASM) {
                has_asm = true;
                uint32_t q = ap + 1u;
                while (q <= body_e && __ldg(f_kind + q) != TK_LPAREN && __ldg(f_kind + q) != TK_SEMI) {
                    if (__ldg(f_kind + q) == TK_GOTO) must_inline = true;
                    q++;
                }
                if (q <= body_e && __ldg(f_kind + q) == TK_LPAREN) {
                    int pd = 1; q++;
                    int colon_cnt = 0;
                    while (q <= body_e && pd > 0) {
                        uint8_t qk = __ldg(f_kind + q);
                        if (qk == TK_LPAREN) pd++;
                        else if (qk == TK_RPAREN) pd--;
                        else if (qk == TK_COLON && pd == 1) colon_cnt++;
                        else if (qk == TK_STR && pd == 1 && !must_inline) {
                            uint32_t soff = __ldg(f_off + q);
                            uint32_t slen = __ldg(f_len + q);
                            const char* sp = f_src + soff;
                            if (colon_cnt == 0) {
                                // Asm template: check for %P/%c/%a/%n/%%gs/%%fs/.pushsection
                                for (uint32_t k = 0; k + 1u < slen; k++) {
                                    char c0 = sp[k], c1 = sp[k + 1u];
                                    if (c0 == '%' && (c1 == 'P' || c1 == 'c' || c1 == 'a' || c1 == 'n')) { must_inline = true; break; }
                                    if (c0 == '%' && c1 == '%' && k + 3u < slen &&
                                        ((sp[k + 2u] == 'g' && sp[k + 3u] == 's') || (sp[k + 2u] == 'f' && sp[k + 3u] == 's'))) {
                                        must_inline = true; break;
                                    }
                                    if (c0 == '.' && c1 == 'p' && k + 11u < slen && sp[k + 2u] == 'u' && sp[k + 3u] == 's' && sp[k + 4u] == 'h') {
                                        must_inline = true; break;
                                    }
                                }
                            } else if (colon_cnt == 1 || colon_cnt == 2) {
                                // Operand constraint string: check for immediate/port/symbol/const constraints
                                for (uint32_t k = 0; k < slen; k++) {
                                    char c = sp[k];
                                    if (c == 'i' || c == 'n' || c == 'e' || c == 's' ||
                                        c == 'I' || c == 'J' || c == 'K' || c == 'L' ||
                                        c == 'M' || c == 'N' || c == 'O' || c == 'p' ||
                                        c == 'X' || c == 'g' || c == 'Z') {
                                        must_inline = true; break;
                                    }
                                }
                            }
                        } else if (qk == TK_IDENT && !asm_uses_param) {
                            uint64_t qh = __ldg(f_val + q);
                            for (uint32_t pi = 0; pi < nph; pi++) {
                                if (phash[pi] != 0ULL && qh == phash[pi]) { asm_uses_param = true; break; }
                            }
                        }
                        q++;
                    }
                }
            }
        }
        if (has_asm && must_inline) {
            env.syms[sid].is_inline_asm = 1;
            env.syms[sid].body_start = body_s | pch_body_bit;
            env.syms[sid].body_end   = body_e;
            // Only suppress out-of-line emission when asm() references a parameter (may require constant "i" constraint!)
            if (asm_uses_param) fj.func_flags |= 2u;
            return;
        }
    }

    // 1b. `is_inline_asm == 5`: plain static helper (with or without `inline`), inlined at its call sites
    // when the call site's budget allows (try_gen_call_inline). The out-of-line copy is still emitted and
    // is dropped later if nothing references it. A trivial-constant body (class 2 below) overrides this.
    if (cf_hosted_opt(env.compile_flags)) {
        uint32_t facts = is_si ? 0u : (uint32_t)INLF_NO_INLINE;
        if (tlen < 4u || __ldg(f_kind + body_s) != TK_LBRACE) facts |= INLF_SHAPE;
        // -fprofile-use, inlining by heat (docs/profile.md): a function the profile ranks hot or warm may
        // be larger and may contain loops. Whatever a plain compile inlines is inlined with a profile too, unless
        // GPUCC_PGO_COLD_TOKS or GPUCC_PGO_HEAVY (both off by default) ask for less.
        uint32_t pgo_max = inl5_max_toks(env.compile_flags);
        bool pgo_hot = false;
        if ((env.prof.mode & 2u) && (env.prof.use & PROF_USE_INLINE)) {
            const ProfEnt* pe = prof_fn_ent(env, sid);
            if (prof_inline_hot(env.prof, pe)) { pgo_hot = true; if (env.prof.inl_hot_toks > pgo_max) pgo_max = env.prof.inl_hot_toks; }
            else if (pe && env.prof.inl_cold_toks && pe->heat < PROF_HEAT_WARM && pgo_max > env.prof.inl_cold_toks) pgo_max = env.prof.inl_cold_toks;
            // one call of it does so much (a loop over a whole buffer) that the call costs nothing, and the
            // loop gets better registers in a function of its own than as part of its caller
            if (pe && env.prof.inl_heavy && pe->bias >= env.prof.inl_heavy) pgo_max = 0u;
        }
        // cgfix: attributes written on the definition, between the end of the previous declaration and
        // the body: noinline and cold keep the function out of line, always_inline lifts the size limit
        // and the loop rule (the hard reasons below still apply). Only names inside the double
        // parentheses of __attribute__((...)) count; an attribute on an earlier prototype is not seen.
        bool cg_always = false;
        if (env.syms[sid].no_inline) facts |= INLF_ATTR_NO;   // on any declaration, see k_mark_noinline
        {
            constexpr uint64_t H_NI = decl_fnv1a_cstr("noinline"), H_NI2 = decl_fnv1a_cstr("__noinline__");
            constexpr uint64_t H_CO = decl_fnv1a_cstr("cold"), H_CO2 = decl_fnv1a_cstr("__cold__");
            constexpr uint64_t H_AI = decl_fnv1a_cstr("always_inline"), H_AI2 = decl_fnv1a_cstr("__always_inline__");
            int cg_d = 0;
            uint32_t cg_q = body_s;
            for (uint32_t cg_n = 0; cg_q > 0u && cg_n < 96u; cg_n++) {
                cg_q--;
                const uint8_t ck = __ldg(f_kind + cg_q);
                if (ck == TK_RPAREN) cg_d++;
                else if (ck == TK_LPAREN) cg_d--;
                else if (cg_d <= 0 && (ck == TK_SEMI || ck == TK_RBRACE || ck == TK_LBRACE)) break;
                else if (ck == TK_IDENT && cg_d >= 2) {
                    const uint64_t ch = __ldg(f_val + cg_q);
                    if (ch == H_NI || ch == H_NI2 || ch == H_CO || ch == H_CO2) facts |= INLF_ATTR_NO;
                    else if (ch == H_AI || ch == H_AI2) cg_always = true;
                }
            }
        }
        if (cg_always && pgo_max < 1024u) pgo_max = 1024u;
        // the only call in the file: the copy replaces the function, so the code does not grow
        bool once = !is_ext && !(d_job_alive[jid] & JA_CALL2) && !(env.prof.mode & 1u) && !(env.tgt.fe_off & FE_NO_ONCE_INLINE) && tlen <= INL5_ONCE_TOKS;
        bool once_only = once && tlen > pgo_max;      // too long for any other reason
        if (once_only) pgo_max = INL5_ONCE_TOKS;
        uint32_t self_n = 0u;
        const uint32_t tab_n = (tlen > pgo_max && tlen <= INL5_TABLE_TOKS && !(env.tgt.fe_off & FE_NO_WIDER_INLINE)) ? cls_table_toks(f_kind, body_s, body_e) : 0u;
        // A function that calls itself from one place is only ever copied into itself (below), so it may be larger and contain a loop.
        const bool big = tlen - tab_n > pgo_max, maybe_self = big && tlen <= INL5_SELF1_TOKS && !(env.tgt.fe_off & (FE_NO_SELF_INLINE | FE_NO_WIDER_INLINE));
        if (big && !maybe_self) facts |= INLF_BIG;
        if (!(decl_tid < env.max_types && env.types[decl_tid].kind == TY_FUNC &&
              env.types[decl_tid].is_variadic == 0 && env.types[decl_tid].members_count <= (cg_always ? 16u : 8u))) facts |= INLF_SIG;
        if (!(facts & (INLF_BIG | INLF_SIG | INLF_SHAPE))) {
            constexpr uint64_t H_FUNC = decl_fnv1a_cstr("__func__");
            constexpr uint64_t H_FN   = decl_fnv1a_cstr("__FUNCTION__");
            constexpr uint64_t H_PFN  = decl_fnv1a_cstr("__PRETTY_FUNCTION__");
            constexpr uint64_t H_ALLOCA = decl_fnv1a_cstr("alloca");
            // what saves or duplicates the frame of the function that calls it
            constexpr uint64_t H_SJ1 = decl_fnv1a_cstr("setjmp"), H_SJ2 = decl_fnv1a_cstr("_setjmp"), H_SJ3 = decl_fnv1a_cstr("__sigsetjmp"), H_SJ4 = decl_fnv1a_cstr("sigsetjmp"),
                               H_VF = decl_fnv1a_cstr("vfork"), H_GC = decl_fnv1a_cstr("getcontext"), H_SJ5 = decl_fnv1a_cstr("__builtin_setjmp");
            const uint64_t self_hash = env.syms[sid].name_hash;
            uint32_t self_calls = 0u;
            bool big_arr = false;
            bool self_other = false;    // the name is used in another way than `name(...)`
            for (uint32_t ap = body_s; ap <= body_e; ap++) {
                uint8_t ak = __ldg(f_kind + ap);
                if (ak == TK_LBRACK && once) {
                    for (uint32_t q = ap + 1u; q < body_e && q < ap + 12u && __ldg(f_kind + q) != TK_RBRACK; q++) {
                        const uint8_t k = __ldg(f_kind + q);
                        if ((k == TK_INT && __ldg(f_val + q) > INL5_ONCE_ARRAY) || k == TK_SHL || k == TK_SIZEOF) big_arr = true;
                    }
                }
                if (ak == TK_ASM && ((env.tgt.fe_off & FE_NO_ASM_OPT) || !asm_stmt_plain(f_kind, f_off, f_len, f_src, ap, body_e))) facts |= INLF_ASM;
                else if (ak == TK_THREAD) facts |= INLF_STATIC_LOC;
                else if (ak == TK_STATIC) {
                    // `static const T name[...] = ...` (no pointer declarator) is a read-only table: every inlined
                    // copy of the body may have its own. Anything else static keeps state and must stay shared.
                    bool ro = (ap + 1u <= body_e && __ldg(f_kind + ap + 1u) == TK_CONST);
                    for (uint32_t q = ap + 2u; ro && q <= body_e; q++) {
                        uint8_t qk = __ldg(f_kind + q);
                        if (qk == TK_ASSIGN || qk == TK_SEMI) break;
                        if (qk == TK_STAR || qk == TK_LPAREN || qk == TK_COMMA || qk == TK_VOLATILE) ro = false;
                    }
                    // ... unless its address is seen: that is one address, whichever copy asks. An array may only be
                    // indexed, a scalar only be read.
                    if (ro) {
                        uint32_t nt = 0u; bool arr = false;
                        for (uint32_t q = ap + 2u; q <= body_e && !nt; q++) {
                            const uint8_t qn = (q < body_e) ? __ldg(f_kind + q + 1u) : (uint8_t)TK_EOF;
                            if (__ldg(f_kind + q) == TK_IDENT && (qn == TK_LBRACK || qn == TK_ASSIGN || qn == TK_SEMI)) { nt = q; arr = (qn == TK_LBRACK); }
                        }
                        const uint64_t nh = nt ? __ldg(f_val + nt) : 0ull;
                        if (!nt) ro = false;
                        for (uint32_t q = nt + 1u; ro && q <= body_e; q++) {
                            if (__ldg(f_kind + q) != TK_IDENT || __ldg(f_val + q) != nh) continue;
                            uint32_t b = q - 1u;
                            while (b > body_s && __ldg(f_kind + b) == TK_LPAREN) b--;
                            if (__ldg(f_kind + b) == TK_AMP || (arr && (q >= body_e || __ldg(f_kind + q + 1u) != TK_LBRACK))) ro = false;
                        }
                    }
                    if (!ro) facts |= INLF_STATIC_LOC;
                }
                else if (ak == TK_FOR) { if ((env.tgt.fe_off & FE_NO_UNROLL) || !cls_short_const_for(f_kind, f_val, ap, body_e)) facts |= INLF_LOOP; }
                else if (ak == TK_WHILE) {
                    // `do { ... } while (0)` from a statement macro is not a loop
                    bool once = (ap + 3u <= body_e && __ldg(f_kind + ap + 1u) == TK_LPAREN && __ldg(f_kind + ap + 2u) == TK_INT &&
                                 __ldg(f_val + ap + 2u) == 0ULL && __ldg(f_kind + ap + 3u) == TK_RPAREN);
                    if (!once) facts |= INLF_LOOP;
                }
                else if (ak == TK_GOTO) facts |= INLF_GOTO;
                else if (ak == TK_LAND && ap + 1u <= body_e && __ldg(f_kind + ap + 1u) == TK_IDENT) {
                    // `&&label` (unary: the token before it cannot end an operand): label numbers belong to the
                    // function that is compiled on its own (see gen_computed_goto), so it is not inlined.
                    const uint8_t pk = __ldg(f_kind + ap - 1u);
                    if (pk != TK_IDENT && pk != TK_INT && pk != TK_CHAR && pk != TK_STR && pk != TK_FLOAT &&
                        pk != TK_RBRACK && pk != TK_RPAREN) facts |= INLF_GOTO;
                }
                else if (ak == TK_SWITCH) facts |= INLF_SWITCH;
                else if (ak == TK_BUILTIN_VA_START || ak == TK_BUILTIN_VA_ARG || ak == TK_BUILTIN_VA_END ||
                         ak == TK_BUILTIN_VA_COPY) facts |= INLF_VA;
                else if (ak == TK_BUILTIN_ALLOCA || ak == TK_BUILTIN_RET_ADDR || ak == TK_BUILTIN_FRAME_ADDR) facts |= INLF_ALLOCA;
                else if (ak == TK_IDENT) {
                    uint64_t ah = __ldg(f_val + ap);
                    const uint8_t pk = __ldg(f_kind + ap - 1u);
                    if (pk == TK_DOT || pk == TK_ARROW) continue;      // a member may have any name, this function's own too (`CAR(x)` of siod in `car`)
                    if (ah == self_hash) {
                        if (ap + 1u <= body_e && __ldg(f_kind + ap + 1u) == TK_LPAREN) self_calls++; else self_other = true;
                    }
                    else if (ah == H_FUNC || ah == H_FN || ah == H_PFN) facts |= INLF_FUNC_NAME;
                    // alloca() by its plain name is expanded like the builtin (gen_call): the memory lives until
                    // the function returns, so a body that calls it must keep its own frame. Inlined into a
                    // loop it would take new stack on every pass.
                    else if ((ah == H_ALLOCA || ah == decl_fnv1a_cstr("__builtin_alloca_with_align")) && ap + 1u <= body_e && __ldg(f_kind + ap + 1u) == TK_LPAREN) facts |= INLF_ALLOCA;
                    else if (ah == H_SJ1 || ah == H_SJ2 || ah == H_SJ3 || ah == H_SJ4 || ah == H_SJ5 || ah == H_VF || ah == H_GC) facts |= INLF_ALLOCA;
                }
            }
            // A recursive function is inlined into itself only (try_gen_call_inline reads the number of calls from `val`).
            uint32_t copies = self_calls;
            if (self_calls && !self_other && !(env.tgt.fe_off & FE_NO_TAIL_LOOP)) {      // calls that become jumps make no copies
                const uint32_t n = tl_body(f_kind, f_val, body_s, body_e, self_hash, env.types[env.types[decl_tid].base].kind == TY_VOID);
                if (n < self_calls) copies -= n;
            }
            if (self_other || (self_calls && ((env.tgt.fe_off & FE_NO_SELF_INLINE) ||
                                              inl5_self_levels(env.compile_flags, tlen, copies) == 0u))) facts |= INLF_RECURSIVE;
            else self_n = copies;
            if (maybe_self && self_n != 1u) facts |= INLF_BIG;
            if (big_arr) { if (once_only) facts |= INLF_BIG; once = false; }
        }
        if (once && (facts & INLF_LOOP) && !cg_always) once_only = true;
        const bool self_loop = self_n == 1u && !(env.tgt.fe_off & FE_NO_WIDER_INLINE);
        if ((facts & INLF_LOOP) && !self_loop && !once && !(env.compile_flags & CF_INLINE_LOOPS) && !pgo_hot && !cg_always) facts |= INLF_LOOP_BIG;
        d_job_alive[jid] |= facts << 8;     // read back only by the GPUCC_INLINE_TRACE dump
        if (!(facts & INLF_REJECT)) {
            env.syms[sid].is_inline_asm = 5;
            env.syms[sid].val = (int64_t)((uint64_t)self_n | ((uint64_t)tab_n << 32) | (cg_always ? 1ull << 63 : 0ull) | (once ? 1ull << 62 : 0ull) | (once_only ? 1ull << 61 : 0ull));     // (read by try_gen_call_inline)
            env.syms[sid].body_start = body_s | pch_body_bit;
            env.syms[sid].body_end   = body_e;
            if (tlen > 16u) return;
        }
    }
    if (is_ext) return;

    // 2. Trivial `is_inline_asm == 2`: `{ return INT / -INT / ~INT / !INT / ENUMVAL / (void*)0; }`
    if (tlen >= 4u && tlen <= 16u && __ldg(f_kind + body_s) == TK_LBRACE &&
        __ldg(f_kind + body_s + 1) == TK_RETURN && __ldg(f_kind + body_e - 1) == TK_SEMI) {
        uint32_t rs = body_s + 2, re = body_e - 1;
        while (re - rs >= 3u && re - rs <= 8u &&
               __ldg(f_kind + rs) == TK_LPAREN && __ldg(f_kind + re - 1) == TK_RPAREN) {
            int d = 0; bool enc = true;
            for (uint32_t p = rs; p < re - 1; p++) {
                uint8_t tk = __ldg(f_kind + p);
                if (tk == TK_LPAREN) d++; else if (tk == TK_RPAREN) { d--; if (d == 0) { enc = false; break; } }
            }
            if (enc) { rs++; re--; } else break;
        }
        if (re - rs == 1u) {
            uint8_t k0 = __ldg(f_kind + rs);
            if (k0 == TK_INT) {
                uint64_t uv = __ldg(f_val + rs);
                env.syms[sid].is_inline_asm = 2;
                env.syms[sid].body_start = (uint32_t)(uv & 0xFFFFFFFFULL);
                env.syms[sid].body_end   = (uint32_t)(uv >> 32);
                return;
            }
            if (k0 == TK_IDENT) {
                int32_t esid = tu_find_sym_ro(env, ts.d_src, env.sym_hash,
                                              __ldg(f_val + rs), f_src + __ldg(f_off + rs), __ldg(f_len + rs));
                if (esid >= 0 && __ldg(&env.syms[esid].kind) == SYM_ENUMVAL) {
                    uint64_t uv = (uint64_t)env.syms[esid].val;
                    env.syms[sid].is_inline_asm = 2;
                    env.syms[sid].body_start = (uint32_t)(uv & 0xFFFFFFFFULL);
                    env.syms[sid].body_end   = (uint32_t)(uv >> 32);
                }
                return;
            }
        }
        if (re - rs == 2u && __ldg(f_kind + rs + 1) == TK_INT) {
            uint8_t uo = __ldg(f_kind + rs);
            uint64_t uv = __ldg(f_val + rs + 1);
            if (uo == TK_MINUS || uo == TK_TILDE || uo == TK_BANG) {
                uint64_t cv = (uo == TK_MINUS) ? (uint64_t)(-(int64_t)uv)
                            : ((uo == TK_TILDE) ? ~uv : ((uv == 0ULL) ? 1ULL : 0ULL));
                env.syms[sid].is_inline_asm = 2;
                env.syms[sid].body_start = (uint32_t)(cv & 0xFFFFFFFFULL);
                env.syms[sid].body_end   = (uint32_t)(cv >> 32);
                return;
            }
        }
        if (re - rs == 5u && __ldg(f_kind + rs) == TK_LPAREN && __ldg(f_kind + rs + 1) == TK_VOID &&
            __ldg(f_kind + rs + 2) == TK_STAR && __ldg(f_kind + rs + 3) == TK_RPAREN &&
            __ldg(f_kind + rs + 4) == TK_INT) {
            uint64_t uv = __ldg(f_val + rs + 4);
            env.syms[sid].is_inline_asm = 2;
            env.syms[sid].body_start = (uint32_t)(uv & 0xFFFFFFFFULL);
            env.syms[sid].body_end   = (uint32_t)(uv >> 32);
            return;
        }
    }
}

struct PchClsMemo {
    uint32_t key_bs;   // fj.body_start + 1u (0 = empty)
    uint32_t key_be;   // fj.body_end
    uint32_t res_kind; // 0 = non-const, 2 = is_inline_asm == 2
    uint32_t val_lo;
    uint32_t val_hi;
    uint32_t pad;
};
static constexpr uint32_t PCH_CLS_MEMO_CAP = 16384u;

// Stage A2 (ZERO STACK): strictly filters directly-called `bfs_alive` using `fast_may_be_const_range`
// AND deduplicates identical PCH functions (`FJ_IN_PCH_TS`) across all TUs so each PCH helper is
// evaluated ONCE instead of 400x!
__global__ void k_classify_filter(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    const FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_bfs_queue,
    const uint32_t* __restrict__ d_job_alive,
    uint32_t bfs_alive,
    TuEnv* __restrict__ d_envs,
    uint32_t* __restrict__ d_const_cands,
    uint32_t* __restrict__ d_cand_slots,
    uint32_t* __restrict__ d_cand_cnt,
    PchClsMemo* __restrict__ d_pch_memo,
    uint32_t* __restrict__ d_pch_dups,
    uint32_t* __restrict__ d_pch_dup_slots,
    uint32_t* __restrict__ d_dup_cnt,
    uint32_t pass1_only_calls_inline2)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= bfs_alive) return;
    uint32_t jid = d_bfs_queue[idx];
    if ((d_job_alive[jid] & 4u) == 0u) return; // NEVER directly called anywhere in this TU!
    const FuncJob& fj = d_flat_raw[jid];
    if (!(fj.func_flags & 128u)) return;

    TuEnv& env = d_envs[fj.tu_id];
    uint32_t sid = fj.sym_id;
    if (sid >= env.max_syms || env.syms[sid].is_inline_asm != 0) return;

    bool in_pch = ((fj.func_flags & 256u) != 0) && (pch_ts.d_src != nullptr);
    const uint8_t*  f_kind = in_pch ? pch_ts.d_kind : ts.d_kind;
    const uint32_t* f_off  = in_pch ? pch_ts.d_off  : ts.d_off;
    const uint32_t* f_len  = in_pch ? pch_ts.d_len  : ts.d_len;
    const uint64_t* f_val  = in_pch ? pch_ts.d_val  : ts.d_val;
    const char*     f_src  = in_pch ? pch_ts.d_src  : ts.d_src;

    uint32_t body_s = fj.body_start;
    uint32_t body_e = fj.body_end;
    uint32_t tlen   = fj.tok_len;
    if (tlen < 4u || __ldg(f_kind + body_s) != TK_LBRACE) return;

    uint8_t k1 = __ldg(f_kind + body_s + 1);
    bool is_ret_cand = (tlen <= 4096u && k1 == TK_RETURN && __ldg(f_kind + body_e - 1) == TK_SEMI);
    bool is_if_cand  = (!is_ret_cand && k1 == TK_IF && body_s + 2 < body_e && __ldg(f_kind + body_s + 2) == TK_LPAREN);
    if (!is_ret_cand && !is_if_cand) return;

    // Deduplicate identical PCH functions BEFORE running fast_may_be_const_range (400x less filter work!)
    uint32_t pch_slot = UINT32_MAX;
    if (in_pch && d_pch_memo) {
        uint32_t kbs = body_s + 1u;
        uint32_t slot = (body_s * 2654435761u) & (PCH_CLS_MEMO_CAP - 1u);
        bool claimed = false, dup = false;
        for (int pr = 0; pr < 64; pr++) {
            uint32_t cur = atomicCAS(&d_pch_memo[slot].key_bs, 0u, kbs);
            if (cur == 0u) {
                d_pch_memo[slot].key_be = body_e;
                claimed = true;
                break;
            }
            if (cur == kbs) {
                dup = true;
                break;
            }
            slot = (slot + 1u) & (PCH_CLS_MEMO_CAP - 1u);
        }
        if (dup) {
            uint32_t dpos = atomicAdd(d_dup_cnt, 1u);
            d_pch_dups[dpos]      = jid;
            d_pch_dup_slots[dpos] = slot;
            return;
        }
        if (claimed) pch_slot = slot;
    }

    bool accept = false;
    if (is_ret_cand) {
        uint32_t rs = body_s + 2, re = body_e - 1;
        if (!pass1_only_calls_inline2 ||
            range_calls_any_inline2(f_kind, f_off, f_len, f_val, f_src, ts.d_src, env, rs, re)) {
            accept = fast_may_be_const_range(f_kind, f_off, f_len, f_val, f_src, ts.d_src, env, rs, re);
        }
    } else {
        uint32_t lp = body_s + 2, rp = 0u;
        int pd = 1; uint32_t q = lp + 1;
        while (q < body_e && pd > 0) {
            uint8_t k = __ldg(f_kind + q);
            if (k == TK_LPAREN) pd++; else if (k == TK_RPAREN) { pd--; if (pd == 0) { rp = q; break; } }
            q++;
        }
        if (rp > lp + 1 && rp + 3 < body_e && __ldg(f_kind + rp + 1) == TK_RETURN) {
            uint32_t sp = rp + 2;
            while (sp < body_e && __ldg(f_kind + sp) != TK_SEMI) sp++;
            if (sp < body_e && sp > rp + 2 && sp - (rp + 2) <= 256u) {
                if (!pass1_only_calls_inline2 ||
                    range_calls_any_inline2(f_kind, f_off, f_len, f_val, f_src, ts.d_src, env, lp + 1, sp)) {
                    accept = fast_may_be_const_range(f_kind, f_off, f_len, f_val, f_src, ts.d_src, env, lp + 1, rp);
                }
            }
        }
    }
    if (!accept) return;

    uint32_t pos = atomicAdd(d_cand_cnt, 1u);
    d_const_cands[pos] = jid;
    d_cand_slots[pos]  = pch_slot;
}

// Match `(` <-> `)` and `[` <-> `]` for ONLY the deduplicated `d_const_cands` (~50-1000 funcs, ~0.03ms!)
// Enables O(1) paren peeling and O(1) sub-expression skipping inside `eval_const_cand_range`!
__global__ void k_match_cand_parens(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    const FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_const_cands,
    uint32_t n_cands)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_cands) return;
    const FuncJob fj = d_flat_raw[d_const_cands[idx]];
    bool in_pch = ((fj.func_flags & 256u) != 0) && (pch_ts.d_kind != nullptr);
    const uint8_t* kinds = in_pch ? pch_ts.d_kind : ts.d_kind;
    uint32_t*      match = in_pch ? pch_ts.d_match : ts.d_match;
    uint32_t bs = fj.body_start, be = fj.body_end;
    if (!match || bs >= be) return;
    // For huge `if (cond) return expr; ...` funcs (e.g. t=9606), only match through the end of the `if` condition + return stmt!
    uint32_t lim = be;
    if (be - bs > 4096u && __ldg(kinds + bs + 1) == TK_IF && bs + 2 < be && __ldg(kinds + bs + 2) == TK_LPAREN) {
        int pd = 1; uint32_t q = bs + 3;
        while (q < be && pd > 0) {
            uint8_t k = __ldg(kinds + q);
            if (k == TK_LPAREN) pd++; else if (k == TK_RPAREN) pd--;
            q++;
        }
        uint32_t sp = q;
        while (sp < be && __ldg(kinds + sp) != TK_SEMI && sp - q < 260u) sp++;
        if (sp < be) lim = sp;
    }
    uint32_t pstk[128], bstk[64];
    int psp = 0, bsp = 0;
    for (uint32_t p = bs; p <= lim; p++) {
        uint8_t k = __ldg(kinds + p);
        if (k == TK_LPAREN) { if (psp < 128) pstk[psp] = p; psp++; }
        else if (k == TK_RPAREN && psp > 0) { psp--; if (psp < 128) { uint32_t lp = pstk[psp]; match[lp] = p; match[p] = lp; } }
        else if (k == TK_LBRACK) { if (bsp < 64) bstk[bsp] = p; bsp++; }
        else if (k == TK_RBRACK && bsp > 0) { bsp--; if (bsp < 64) { uint32_t lb = bstk[bsp]; match[lb] = p; match[p] = lb; } }
    }
}

// Fast zero-recursion integer/enum/inline2 arithmetic evaluator for `k_classify_const_eval`
// Kept __noinline__ so recursive `eval_const_cand_range` carries ZERO local array/spill frame!
// Returns: 1 = constant (out_val set), 0 = definitely non-const, -1 = complex (defer to general/ConstEval)
__device__ __noinline__ int cand_try_fast_arith(
    const uint8_t* f_kind, const uint32_t* f_off, const uint32_t* f_len,
    const uint64_t* f_val, const char* f_src, const uint32_t* dm,
    const char* wave_src, const TuEnv& env,
    uint32_t s, uint32_t e, int64_t& out_val)
{
    int64_t vst[32] = {};
    uint8_t ost[32] = {}; // 0 = '(', 201 = u+, 202 = u-, 203 = u~, 204 = u!, else binary TK_*
    int vsp = 0, osp = 0;
    bool expect_val = true;

    auto op_prec = [](uint8_t op) -> int {
        switch (op) {
            case 201: case 202: case 203: case 204: return 11;
            case TK_STAR: case TK_SLASH: case TK_PERCENT: return 10;
            case TK_PLUS: case TK_MINUS: return 9;
            case TK_SHL:  case TK_SHR:   return 8;
            case TK_LT: case TK_LE: case TK_GT: case TK_GE: return 7;
            case TK_EQ: case TK_NE: return 6;
            case TK_AMP:   return 5;
            case TK_CARET: return 4;
            case TK_PIPE:  return 3;
            case TK_LAND:  return 2;
            case TK_LOR:   return 1;
            default: return 0;
        }
    };
    auto apply_top = [&]() -> bool {
        if (osp <= 0) return false;
        uint8_t op = ost[--osp];
        if (op >= 201u) {
            if (vsp < 1) return false;
            int64_t a = vst[vsp - 1];
            if (op == 202u) vst[vsp - 1] = -a;
            else if (op == 203u) vst[vsp - 1] = ~a;
            else if (op == 204u) vst[vsp - 1] = (a == 0) ? 1 : 0;
            return true;
        }
        if (vsp < 2) return false;
        int64_t b = vst[--vsp], a = vst[vsp - 1], r = 0;
        switch (op) {
            case TK_STAR:    r = a * b; break;
            case TK_SLASH:   r = b ? (a / b) : 0; break;
            case TK_PERCENT: r = b ? (a % b) : 0; break;
            case TK_PLUS:    r = a + b; break;
            case TK_MINUS:   r = a - b; break;
            case TK_SHL:     r = (int64_t)((uint64_t)a << (b & 63)); break;
            case TK_SHR:     r = a >> (b & 63); break;
            case TK_LT:      r = a < b; break;
            case TK_LE:      r = a <= b; break;
            case TK_GT:      r = a > b; break;
            case TK_GE:      r = a >= b; break;
            case TK_EQ:      r = a == b; break;
            case TK_NE:      r = a != b; break;
            case TK_AMP:     r = a & b; break;
            case TK_CARET:   r = a ^ b; break;
            case TK_PIPE:    r = a | b; break;
            case TK_LAND:    r = (a && b) ? 1 : 0; break;
            case TK_LOR:     r = (a || b) ? 1 : 0; break;
            default: return false;
        }
        vst[vsp - 1] = r;
        return true;
    };

    for (uint32_t p = s; p < e; p++) {
        uint8_t k = __ldg(f_kind + p);
        if (expect_val) {
            if (k == TK_INT || k == TK_CHAR) {
                if (vsp >= 32) return -1;
                vst[vsp++] = (int64_t)__ldg(f_val + p);
                expect_val = false;
            } else if (k == TK_LPAREN) {
                if (osp >= 32) return -1;
                ost[osp++] = 0u;
            } else if (k == TK_PLUS || k == TK_MINUS || k == TK_TILDE || k == TK_BANG) {
                if (osp >= 32) return -1;
                ost[osp++] = (k == TK_PLUS) ? 201u : ((k == TK_MINUS) ? 202u : ((k == TK_TILDE) ? 203u : 204u));
            } else if (k == TK_IDENT) {
                int32_t sid = tu_find_sym_ro(env, wave_src, env.sym_hash,
                                             __ldg(f_val + p), f_src + __ldg(f_off + p), __ldg(f_len + p));
                if (sid < 0) return 0; // local/param -> definitely non-const!
                uint8_t sk = __ldg(&env.syms[sid].kind);
                if (sk == SYM_ENUMVAL) {
                    if (vsp >= 32) return -1;
                    vst[vsp++] = env.syms[sid].val;
                    expect_val = false;
                } else if (sk == SYM_FUNC && __ldg(&env.syms[sid].is_inline_asm) == 2 &&
                           p + 1 < e && __ldg(f_kind + p + 1) == TK_LPAREN) {
                    uint32_t rp = dm ? __ldg(dm + p + 1) : UINT32_MAX;
                    if (rp == UINT32_MAX || rp >= e) return -1;
                    if (vsp >= 32) return -1;
                    uint64_t cv = (uint64_t)env.syms[sid].body_start | ((uint64_t)env.syms[sid].body_end << 32);
                    vst[vsp++] = (int64_t)cv;
                    p = rp;
                    expect_val = false;
                } else if (sk == SYM_TYPEDEF) {
                    return -1; // type cast -> fallback
                } else {
                    return 0; // non-const var/func!
                }
            } else if (k == TK_STR || k == TK_INC || k == TK_DEC || k == TK_LBRACE) {
                return 0;
            } else {
                return -1; // sizeof, cast keyword, __builtin_*, etc.
            }
        } else {
            if (k == TK_RPAREN) {
                while (osp > 0 && ost[osp - 1] != 0u) { if (!apply_top()) return -1; }
                if (osp == 0) return -1;
                osp--;
            } else {
                int pr = op_prec(k);
                if (pr > 0) {
                    while (osp > 0 && ost[osp - 1] != 0u && op_prec(ost[osp - 1]) >= pr) {
                        if (!apply_top()) return -1;
                    }
                    if (osp >= 32) return -1;
                    ost[osp++] = k;
                    expect_val = true;
                } else if (k == TK_ARROW || k == TK_DOT || k == TK_LBRACK || k == TK_LPAREN ||
                           k == TK_INC || k == TK_DEC || k == TK_COMMA ||
                           (k >= TK_ASSIGN && k <= TK_OR_ASSIGN)) {
                    return 0;
                } else {
                    return -1; // TK_QUEST, etc.
                }
            }
        }
    }
    if (expect_val) return -1;
    while (osp > 0) {
        if (ost[osp - 1] == 0u) return -1;
        if (!apply_top()) return -1;
    }
    if (vsp != 1) return -1;
    out_val = vst[0];
    return 1;
}

    // Rare fallback wrapper kept __noinline__ so recursive `eval_const_cand_range` never allocates a ConstEval frame!
__device__ __noinline__ bool cand_fallback_const_eval(
    const TokenStreamSoA& fts, TuEnv& env, uint32_t s, uint32_t e, int cdep, int64_t& out_val)
{
    TokCursor rc{&fts, s, e, nullptr};
    ConstEval rev{rc, env, 0, nullptr};
    return rev.check_const_p_range(s, e, cdep, &out_val);
}

// Fast d_match-accelerated constant range evaluator (O(top-level tokens) instead of O(3720 * depth)!):
// Evaluates Linux `cpu_feature_enabled` / `DISABLED_MASK_BIT_SET` / `BUILD_BUG_ON_ZERO` in ~2us instead of 4.8ms!
__device__ bool eval_const_cand_range(
    const TokenStreamSoA& fts, const char* wave_src, TuEnv& env,
    uint32_t s, uint32_t e, int cdep, int64_t& out_val)
{
    const uint8_t*  f_kind = fts.d_kind;
    const uint32_t* f_off  = fts.d_off;
    const uint32_t* f_len  = fts.d_len;
    const uint64_t* f_val  = fts.d_val;
    const char*     f_src  = fts.d_src;
    const uint32_t* dm     = fts.d_match;
    bool invert_res = false;

    while (true) {
        if (cdep > 48 || s >= e || e - s > 16384u) return false;

        // 1. O(1) peel outer matching parentheses using d_match!
        while (s + 1 < e && __ldg(f_kind + s) == TK_LPAREN && __ldg(f_kind + e - 1) == TK_RPAREN) {
            if (dm) {
                uint32_t m = __ldg(dm + s);
                if (m == e - 1) { s++; e--; continue; }
                break;
            }
            int d = 0; bool enc = true;
            for (uint32_t p = s; p < e - 1; p++) {
                uint8_t tk = __ldg(f_kind + p);
                if (tk == TK_LPAREN) d++; else if (tk == TK_RPAREN) { d--; if (d == 0) { enc = false; break; } }
            }
            if (enc) { s++; e--; } else break;
        }

        // 2. O(1) fast path for Linux `BUILD_BUG_ON_ZERO(e)` == `(int)sizeof(struct { int : (-!!(e)); })` == 0!
        if (dm && e - s >= 8u) {
            uint32_t ps = s, pe = e;
            if (__ldg(f_kind + ps) == TK_LPAREN && __ldg(f_kind + ps + 1) == TK_INT_KW &&
                __ldg(f_kind + ps + 2) == TK_RPAREN) {
                ps += 3;
                while (ps + 1 < pe && __ldg(f_kind + ps) == TK_LPAREN && __ldg(dm + ps) == pe - 1) { ps++; pe--; }
            }
            if (pe - ps >= 8u && __ldg(f_kind + ps) == TK_SIZEOF &&
                __ldg(f_kind + ps + 1) == TK_LPAREN && __ldg(dm + ps + 1) == pe - 1 &&
                __ldg(f_kind + ps + 2) == TK_STRUCT && __ldg(f_kind + ps + 3) == TK_LBRACE) {
                uint32_t rb = __ldg(dm + ps + 3);
                if (rb == pe - 2 && __ldg(f_kind + ps + 4) == TK_INT_KW &&
                    __ldg(f_kind + ps + 5) == TK_COLON && __ldg(f_kind + rb - 1) == TK_SEMI) {
                    out_val = invert_res ? 1 : 0;
                    return true;
                }
            }
        }

        // 3. O(1) fast path for `__builtin_constant_p(arg)`!
        if (dm && e - s >= 4u && __ldg(f_kind + s) == TK_BUILTIN_CONSTANT_P &&
            __ldg(f_kind + s + 1) == TK_LPAREN && __ldg(dm + s + 1) == e - 1) {
            int64_t dummy = 0;
            int64_t v = eval_const_cand_range(fts, wave_src, env, s + 2, e - 1, cdep + 1, dummy) ? 1 : 0;
            out_val = invert_res ? (v == 0 ? 1 : 0) : v;
            return true;
        }

        // 4. Single O(top-level tokens) scan for `?:`, `||`, `&&`, `&` using O(1) d_match jumps!
        uint32_t qpos = UINT32_MAX, cpos = UINT32_MAX;
        uint32_t first_lor = UINT32_MAX, first_land = UINT32_MAX;
        bool has_top_amp = false;
        {
            int pd = 0, bd = 0, sd = 0, qd = 0;
            for (uint32_t p = s; p < e; p++) {
                uint8_t tk = __ldg(f_kind + p);
                if (tk == TK_LPAREN || tk == TK_LBRACE || tk == TK_LBRACK) {
                    if (dm) {
                        uint32_t m = __ldg(dm + p);
                        if (m != UINT32_MAX && m < e) { p = m; continue; }
                    }
                    if (tk == TK_LPAREN) pd++; else if (tk == TK_LBRACE) bd++; else sd++;
                } else if (tk == TK_RPAREN) pd--;
                else if (tk == TK_RBRACE) bd--;
                else if (tk == TK_RBRACK) sd--;
                else if (pd == 0 && bd == 0 && sd == 0) {
                    if (tk == TK_QUEST) { if (qd == 0 && qpos == UINT32_MAX) qpos = p; qd++; }
                    else if (tk == TK_COLON && qd > 0) { qd--; if (qd == 0 && cpos == UINT32_MAX) cpos = p; }
                    else if (tk == TK_LOR && first_lor == UINT32_MAX) first_lor = p;
                    else if (tk == TK_LAND && first_land == UINT32_MAX) first_land = p;
                    else if (tk == TK_AMP && p > s) has_top_amp = true;
                }
            }
        }

        // 5. Top-level ternary `C ? T : F`: evaluate ONLY C, then tail-loop into the taken branch!
        if (qpos != UINT32_MAX && cpos != UINT32_MAX) {
            int64_t cv = 0;
            if (!eval_const_cand_range(fts, wave_src, env, s, qpos, cdep + 1, cv)) return false;
            if (cv != 0) {
                if (qpos + 1 == cpos) { out_val = invert_res ? (cv == 0 ? 1 : 0) : cv; return true; }
                s = qpos + 1; e = cpos; cdep++; continue;
            }
            s = cpos + 1; cdep++; continue;
        }

        // 6. Top-level `||` or `&&` (O(top-level tokens) with O(1) d_match jumps!)
        if (first_lor != UINT32_MAX || first_land != UINT32_MAX) {
            uint8_t want = (first_lor != UINT32_MAX) ? TK_LOR : TK_LAND;
            uint32_t seg_s = s;
            uint32_t p = (want == TK_LOR) ? first_lor : first_land;
            bool all_const = true, all_pure = true;
            int pd = 0, bd = 0, sd = 0;
            while (true) {
                int64_t sv = 0;
                if (eval_const_cand_range(fts, wave_src, env, seg_s, p, cdep + 1, sv)) {
                    if (want == TK_LOR  && sv != 0 && all_pure) { out_val = invert_res ? 0 : 1; return true; }
                    if (want == TK_LAND && sv == 0 && all_pure) { out_val = invert_res ? 1 : 0; return true; }
                } else {
                    all_const = false;
                    if (all_pure) {
                        for (uint32_t q = seg_s; q < p; q++) {
                            uint8_t qk = __ldg(f_kind + q);
                            if (qk == TK_INC || qk == TK_DEC || qk == TK_ASM || qk == TK_LBRACE ||
                                (qk >= TK_ASSIGN && qk <= TK_OR_ASSIGN) ||
                                (qk == TK_IDENT && q + 1 < p && __ldg(f_kind + q + 1) == TK_LPAREN)) {
                                all_pure = false; break;
                            }
                        }
                    }
                    if (!all_pure) return false;
                }
                if (p >= e) {
                    if (!all_const) return false;
                    int64_t v = (want == TK_LOR) ? 0 : 1;
                    out_val = invert_res ? (v == 0 ? 1 : 0) : v;
                    return true;
                }
                seg_s = p + 1; p = seg_s;
                while (p < e) {
                    uint8_t tk = __ldg(f_kind + p);
                    if (tk == TK_LPAREN || tk == TK_LBRACE || tk == TK_LBRACK) {
                        if (dm) { uint32_t m = __ldg(dm + p); if (m != UINT32_MAX && m < e) { p = m + 1; continue; } }
                        if (tk == TK_LPAREN) pd++; else if (tk == TK_LBRACE) bd++; else sd++;
                    } else if (tk == TK_RPAREN) pd--;
                    else if (tk == TK_RBRACE) bd--;
                    else if (tk == TK_RBRACK) sd--;
                    else if (pd == 0 && bd == 0 && sd == 0 && tk == want) break;
                    p++;
                }
            }
        }

        // 7. Leading `!` (tail-loop!)
        if (s + 1 < e && __ldg(f_kind + s) == TK_BANG) {
            invert_res = !invert_res;
            s++; cdep++; continue;
        }

        // 8. Out-of-line zero-recursion fast arithmetic path (keeps recursive frame tiny!)
        int64_t v = 0;
        int fast_r = cand_try_fast_arith(f_kind, f_off, f_len, f_val, f_src, dm, wave_src, env, s, e, v);
        if (fast_r == 1) { out_val = invert_res ? (v == 0 ? 1 : 0) : v; return true; }
        if (fast_r == 0 && !has_top_amp) return false;

        // 9. Rare out-of-line fallback to full ConstEval!
        if (!cand_fallback_const_eval(fts, env, s, e, cdep, v)) return false;
        out_val = invert_res ? (v == 0 ? 1 : 0) : v;
        return true;
    }
}

// Stage B (1-thread/block persistent workers on ONLY deduplicated candidates!):
__global__ void k_classify_const_eval(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    const FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_const_cands,
    const uint32_t* __restrict__ d_cand_slots,
    uint32_t n_cands,
    uint32_t* __restrict__ d_next_cand,
    TuEnv* __restrict__ d_envs,
    PchClsMemo* __restrict__ d_pch_memo,
    uint32_t* __restrict__ d_found_cnt,
    uint32_t* __restrict__ d_slow_trace = nullptr)
{
    while (true) {
        uint32_t idx = atomicAdd(d_next_cand, 1u);
        if (idx >= n_cands) break;
        uint32_t jid = d_const_cands[idx];
        const FuncJob& fj = d_flat_raw[jid];
        TuEnv& env = d_envs[fj.tu_id];
        uint32_t sid = fj.sym_id;
        if (sid >= env.max_syms || env.syms[sid].is_inline_asm != 0) continue;

        uint64_t t0 = d_slow_trace ? clock64() : 0ULL;
        bool in_pch = ((fj.func_flags & 256u) != 0) && (pch_ts.d_src != nullptr);
        const TokenStreamSoA& fts = in_pch ? pch_ts : ts;
        uint32_t body_s = fj.body_start;
        uint32_t body_e = fj.body_end;
        uint32_t tlen   = fj.tok_len;

        uint32_t rs = UINT32_MAX, re = UINT32_MAX;
        if (tlen <= 4096u && __ldg(fts.d_kind + body_s + 1) == TK_RETURN && __ldg(fts.d_kind + body_e - 1) == TK_SEMI) {
            rs = body_s + 2; re = body_e - 1;
        } else if (__ldg(fts.d_kind + body_s + 1) == TK_IF && body_s + 2 < body_e && __ldg(fts.d_kind + body_s + 2) == TK_LPAREN) {
            uint32_t lp = body_s + 2;
            uint32_t rp = fts.d_match ? __ldg(fts.d_match + lp) : UINT32_MAX;
            if (rp == UINT32_MAX || rp >= body_e) {
                int pd = 1; uint32_t q = lp + 1;
                while (q < body_e && pd > 0) {
                    uint8_t k = __ldg(fts.d_kind + q);
                    if (k == TK_LPAREN) pd++; else if (k == TK_RPAREN) { pd--; if (pd == 0) { rp = q; break; } }
                    q++;
                }
            }
            if (rp != UINT32_MAX && rp > lp + 1 && rp + 3 < body_e && __ldg(fts.d_kind + rp + 1) == TK_RETURN) {
                int64_t cond_v = 0;
                if (eval_const_cand_range(fts, ts.d_src, env, lp + 1, rp, 0, cond_v) && cond_v != 0) {
                    uint32_t sp = rp + 2;
                    while (sp < body_e && __ldg(fts.d_kind + sp) != TK_SEMI) sp++;
                    if (sp < body_e && sp > rp + 2 && sp - (rp + 2) <= 256u) { rs = rp + 2; re = sp; }
                }
            }
        }
        if (rs != UINT32_MAX && rs < re) {
            int64_t cv = 0;
            if (eval_const_cand_range(fts, ts.d_src, env, rs, re, 0, cv)) {
                uint32_t vlo = (uint32_t)((uint64_t)cv & 0xFFFFFFFFULL);
                uint32_t vhi = (uint32_t)((uint64_t)cv >> 32);
                env.syms[sid].is_inline_asm = 2;
                env.syms[sid].body_start = vlo;
                env.syms[sid].body_end   = vhi;
                uint32_t slot = d_cand_slots[idx];
                if (slot != UINT32_MAX && d_pch_memo) {
                    d_pch_memo[slot].val_lo   = vlo;
                    d_pch_memo[slot].val_hi   = vhi;
                    d_pch_memo[slot].res_kind = 2u;
                }
                if (d_found_cnt) atomicAdd(d_found_cnt, 1u);
            }
        }
        if (d_slow_trace) {
            uint32_t kclk = (uint32_t)((clock64() - t0) >> 10);
            if (kclk > atomicMax(d_slow_trace + 0, kclk)) {
                d_slow_trace[1] = fj.tu_id;
                d_slow_trace[2] = sid;
                d_slow_trace[3] = tlen;
            }
        }
    }
}

// Scatter deduplicated PCH const-eval results back to all duplicate TUs in ~0.01ms!
__global__ void k_classify_scatter_pch(
    const FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_pch_dups,
    const uint32_t* __restrict__ d_pch_dup_slots,
    uint32_t n_dups,
    const PchClsMemo* __restrict__ d_pch_memo,
    TuEnv* __restrict__ d_envs)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_dups) return;
    uint32_t slot = d_pch_dup_slots[idx];
    const PchClsMemo& m = d_pch_memo[slot];
    if (m.res_kind != 2u) return;
    const FuncJob& fj = d_flat_raw[d_pch_dups[idx]];
    TuEnv& env = d_envs[fj.tu_id];
    uint32_t sid = fj.sym_id;
    if (sid < env.max_syms && env.syms[sid].is_inline_asm == 0) {
        env.syms[sid].is_inline_asm = 2;
        env.syms[sid].body_start    = m.val_lo;
        env.syms[sid].body_end      = m.val_hi;
    }
}

// Stage C (ZERO STACK, NO ConstEval, KERNEL-ONLY!): detects `is_inline_asm == 4` on ONLY directly-called live funcs!
__global__ void k_classify_inline4(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    const FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_bfs_queue,
    const uint32_t* __restrict__ d_job_alive,
    uint32_t bfs_alive,
    TuEnv* __restrict__ d_envs)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= bfs_alive) return;
    uint32_t jid = d_bfs_queue[idx];
    if ((d_job_alive[jid] & 4u) == 0u) return; // NEVER directly called!
    const FuncJob& fj = d_flat_raw[jid];
    if (!(fj.func_flags & 128u)) return;
    uint32_t tlen = fj.tok_len;
    if (tlen > 1024u) return;

    TuEnv& env = d_envs[fj.tu_id];
    uint32_t sid = fj.sym_id;
    uint32_t decl_tid = fj.type_id;
    if (sid >= env.max_syms || env.syms[sid].is_inline_asm != 0 || decl_tid >= env.max_types) return;
    const TypeRec& dt = env.types[decl_tid];
    if (dt.kind != TY_FUNC || dt.is_variadic || ty_is_agg(env.types[dt.base]) ||
        dt.members_count == 0 || dt.members_count > 8) return;

    uint32_t ms = dt.members_start;
    uint32_t np = dt.members_count;
    uint64_t phash[8];
    for (uint32_t pi = 0; pi < np; pi++) {
        if (ms + pi >= env.max_params || ty_is_agg(env.types[env.params[ms + pi].type_id])) return;
        phash[pi] = env.params[ms + pi].name_hash;
    }

    bool in_pch = ((fj.func_flags & 256u) != 0) && (pch_ts.d_src != nullptr);
    const uint8_t*  f_kind = in_pch ? pch_ts.d_kind : ts.d_kind;
    const uint32_t* f_off  = in_pch ? pch_ts.d_off  : ts.d_off;
    const uint32_t* f_len  = in_pch ? pch_ts.d_len  : ts.d_len;
    const uint64_t* f_val  = in_pch ? pch_ts.d_val  : ts.d_val;
    const char*     f_src  = in_pch ? pch_ts.d_src  : ts.d_src;
    uint32_t pch_body_bit = in_pch ? 0x80000000u : 0u;
    uint32_t body_s = fj.body_start;
    uint32_t body_e = fj.body_end;
    uint64_t self_h = env.syms[sid].name_hash;
    uint32_t if_param_mask = 0u;
    bool needs_inline4 = false; // ONLY inline as i4 when body actually has asm / i1 call / guard!

    auto has_sub = [](const char* s, uint32_t n, const char* sub, uint32_t m) -> bool {
        if (m > n) return false;
        for (uint32_t i = 0; i + m <= n; i++) {
            bool ok = true;
            for (uint32_t j = 0; j < m; j++) { if (s[i + j] != sub[j]) { ok = false; break; } }
            if (ok) return true;
        }
        return false;
    };

    for (uint32_t bp = body_s; bp <= body_e; bp++) {
        uint8_t bk = __ldg(f_kind + bp);
        if (bk == TK_IF && bp + 1 <= body_e && __ldg(f_kind + bp + 1) == TK_LPAREN) {
            int pd = 1; uint32_t q = bp + 2;
            while (q <= body_e && pd > 0) {
                uint8_t qk = __ldg(f_kind + q);
                if (qk == TK_LPAREN) pd++;
                else if (qk == TK_RPAREN) pd--;
                else if (qk == TK_BUILTIN_CONSTANT_P) if_param_mask = 0xFFu;
                else if (qk == TK_IDENT) {
                    uint64_t qh = __ldg(f_val + q);
                    for (uint32_t pi = 0; pi < np; pi++) {
                        if (phash[pi] != 0 && qh == phash[pi]) { if_param_mask |= (1u << pi); break; }
                    }
                }
                q++;
            }
        } else if (bk == TK_ASM) {
            needs_inline4 = true;
        } else if (bk == TK_GOTO || bk == TK_STATIC || bk == TK_SWITCH ||
                   bk == TK_WHILE || bk == TK_FOR || bk == TK_DO) {
            return;
        } else if (bk == TK_IDENT) {
            uint64_t bh = __ldg(f_val + bp);
            if (bh == self_h) return;
            // For `static inline`, only inline as i4 if it calls an i1 asm helper or a compiletime-assert/bug/overflow/ia32 guard!
            if (!needs_inline4 && bp + 1u <= body_e && __ldg(f_kind + bp + 1u) == TK_LPAREN) {
                uint32_t nl = __ldg(f_len + bp);
                const char* nm = f_src + __ldg(f_off + bp);
                if (has_sub(nm, nl, "assert", 6) || has_sub(nm, nl, "BUG", 3) ||
                    has_sub(nm, nl, "bad_", 4) || has_sub(nm, nl, "overflow", 8) ||
                    has_sub(nm, nl, "panic", 5) || has_sub(nm, nl, "ia32", 4) ||
                    has_sub(nm, nl, "compat", 6) || has_sub(nm, nl, "fortify", 7) ||
                    has_sub(nm, nl, "invalid", 7) || has_sub(nm, nl, "unsup", 5) ||
                    has_sub(nm, nl, "fxsr", 4) || has_sub(nm, nl, "xstate", 6) ||
                    has_sub(nm, nl, "32bit", 5)) {
                    needs_inline4 = true;
                } else {
                    int32_t csid = tu_find_sym_ro(env, f_src, env.sym_hash, bh, nm, nl);
                    if (csid >= 0 && env.syms[csid].is_inline_asm == 1) needs_inline4 = true;
                }
            }
        }
    }
    if (if_param_mask != 0u && needs_inline4) {
        env.syms[sid].is_inline_asm = 4;
        env.syms[sid].body_start = body_s | pch_body_bit;
        env.syms[sid].body_end   = body_e;
        env.syms[sid].val        = (int64_t)if_param_mask;
    }
}

// ============================================================
// GPU-Parallel Dead `static inline` Function Elimination (BFS)
// ============================================================
// Zero-stack inline function-only hash lookup (raw pointers -> STACK: 0!):
// Skips d_src string fetches for 98% of tokens (locals, typedefs, enums, vars, already-alive calls)!
__global__ void k_reach_expand_block(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    FuncJob* __restrict__ d_flat_raw,
    TuEnv* __restrict__ d_envs,
    const uint32_t* __restrict__ d_sym_to_job,
    uint32_t max_syms_tu,
    const uint32_t* __restrict__ d_front_curr,
    uint32_t front_cnt,
    uint32_t* __restrict__ d_job_alive,
    uint32_t* __restrict__ d_bfs_queue,
    uint32_t* __restrict__ d_q_tail,
    uint32_t* __restrict__ d_def_claimed,
    uint32_t* __restrict__ d_live_def_idx,
    uint32_t* __restrict__ d_live_def_cnt,
    uint32_t max_deferred)
{
    uint32_t b = blockIdx.x;
    if (b >= front_cnt) return;
    uint32_t jid = d_front_curr[b];
    const FuncJob fj = d_flat_raw[jid];
    if (fj.body_start + threadIdx.x > fj.body_end) return;

    uint32_t tu_id = fj.tu_id;
    const TuEnv& env = d_envs[tu_id];
    bool in_pch = ((fj.func_flags & 256u) != 0) && (pch_ts.d_src != nullptr);
    const uint8_t*  f_kind = in_pch ? pch_ts.d_kind : ts.d_kind;
    const uint32_t* f_off  = in_pch ? pch_ts.d_off  : ts.d_off;
    const uint32_t* f_len  = in_pch ? pch_ts.d_len  : ts.d_len;
    const uint64_t* f_val  = in_pch ? pch_ts.d_val  : ts.d_val;
    const char*     f_src  = in_pch ? pch_ts.d_src  : ts.d_src;
    const uint32_t* my_s2j = d_sym_to_job + (size_t)tu_id * max_syms_tu;
    uint32_t nsyms = (env.num_syms <= max_syms_tu) ? env.num_syms : max_syms_tu;
    const int32_t* sym_hash = env.sym_hash;
    const SymRec*  syms     = env.syms;
    uint32_t bs = fj.body_start;
    uint32_t be = fj.body_end;

    // Lazy Phase 3B-Func self-claim: every BFS-alive function claims its DeferredFuncDecl (or syncs on-demand tid)!
    if (threadIdx.x == 0u && fj.sym_id < nsyms) {
        const SymRec& self_s = syms[fj.sym_id];
        if (self_s.type_id == UINT32_MAX && self_s.kind == SYM_FUNC && d_def_claimed) {
            uint32_t didx = (uint32_t)self_s.val;
            if (didx < max_deferred) {
                uint32_t w = didx >> 5, bit = 1u << (didx & 31u);
                if ((__ldg(d_def_claimed + w) & bit) == 0u &&
                    (atomicOr(d_def_claimed + w, bit) & bit) == 0u) {
                    uint32_t pos = atomicAdd(d_live_def_cnt, 1u);
                    if (pos < max_deferred) d_live_def_idx[pos] = didx;
                }
            }
        } else if (fj.type_id == 0u && self_s.type_id != UINT32_MAX) {
            d_flat_raw[jid].type_id = self_s.type_id;
        }
    }

    for (uint32_t p = bs + threadIdx.x; p <= be; p += blockDim.x) {
        uint8_t tk = __ldg(f_kind + p);
        uint64_t h = 0ULL;
        uint32_t len = 0u;
        const char* tname = nullptr;
        bool is_builtin_fn = false;
        if (tk == TK_IDENT) {
            if (p > bs) {
                uint8_t prev = __ldg(f_kind + p - 1);
                if (prev == TK_DOT || prev == TK_ARROW) continue;
            }
            h   = __ldg(f_val + p);
            len = __ldg(f_len + p);
            // `__builtin_fputs(...)` becomes a call of fputs (builtin_lib_result): a use of that name, which stands nowhere else
            if (len > 10u) {
                const char* const t = f_src + __ldg(f_off + p);
                if (t[0] == '_' && t[2] == 'b' && dev_streq_cstr(t, 10u, "__builtin_")) { tname = t + 10; len -= 10u; h = fnv1a_hash(tname, len); is_builtin_fn = true; }
            }
        } else if (tk == TK_BUILTIN_MEMCPY || tk == TK_BUILTIN_MEMSET ||
                   tk == TK_BUILTIN_MEMMOVE || tk == TK_BUILTIN_MEMCMP || tk == TK_BUILTIN_STRLEN) {
            // ParseIR lowers __builtin_mem*/str* via tu_find_sym("memcpy"/etc.) -> claim its deferred signature!
            static constexpr uint64_t H_MEMCPY  = decl_fnv1a_cstr("memcpy");
            static constexpr uint64_t H_MEMSET  = decl_fnv1a_cstr("memset");
            static constexpr uint64_t H_MEMMOVE = decl_fnv1a_cstr("memmove");
            static constexpr uint64_t H_MEMCMP  = decl_fnv1a_cstr("memcmp");
            static constexpr uint64_t H_STRLEN  = decl_fnv1a_cstr("strlen");
            h     = (tk == TK_BUILTIN_MEMCPY) ? H_MEMCPY : (tk == TK_BUILTIN_MEMSET) ? H_MEMSET :
                    (tk == TK_BUILTIN_MEMMOVE) ? H_MEMMOVE : (tk == TK_BUILTIN_MEMCMP) ? H_MEMCMP : H_STRLEN;
            len   = (tk == TK_BUILTIN_MEMMOVE) ? 7u : 6u;
            tname = (tk == TK_BUILTIN_MEMCPY) ? "memcpy" : (tk == TK_BUILTIN_MEMSET) ? "memset" :
                    (tk == TK_BUILTIN_MEMMOVE) ? "memmove" : (tk == TK_BUILTIN_MEMCMP) ? "memcmp" : "strlen";
            is_builtin_fn = true;
        } else {
            continue;
        }
        int32_t cur  = __ldg(sym_hash + (uint32_t)(h & (TU_SYM_HASH_CAP - 1u)));
        int steps = 0;
        while (cur >= 0 && (uint32_t)cur < nsyms && steps++ < 4096) {
            const SymRec& s = syms[cur];
            if (s.name_hash == h && s.name_len == len) {
                uint32_t tjid = __ldg(my_s2j + cur);
                bool is_def_proto = (tjid == UINT32_MAX) && (s.kind == SYM_FUNC) && (s.type_id == UINT32_MAX) && (d_def_claimed != nullptr);
                if (tjid != UINT32_MAX || is_def_proto) {
                    bool is_direct_call = is_builtin_fn || (p + 1 <= be && __ldg(f_kind + p + 1) == TK_LPAREN);
                    if (tjid != UINT32_MAX && is_direct_call && (d_job_alive[tjid] & (5u | JA_CALL2)) == (5u | JA_CALL2)) break;
                    if (is_def_proto) {
                        uint32_t didx = (uint32_t)s.val;
                        if (didx < max_deferred && (__ldg(d_def_claimed + (didx >> 5)) & (1u << (didx & 31u))) != 0u) break;
                    }
                    const char* sname = tu_str_ptr(env, ts.d_src, s.name_off);
                    const char* cmp_t = is_builtin_fn ? tname : (f_src + __ldg(f_off + p));
                    if (dev_streq(sname, len, cmp_t, len)) {
                        if (tjid != UINT32_MAX) {
                            if (is_direct_call) {
                                if (atomicOr(&d_job_alive[tjid], 4u) & 4u) atomicOr(&d_job_alive[tjid], JA_CALL2);
                            } else {
                                atomicOr(&d_job_alive[tjid], JA_CALL2);
                                if (env.syms[cur].is_referenced == 0) {
                                    d_envs[tu_id].syms[cur].is_referenced = 1;
                                }
                            }
                            if ((d_job_alive[tjid] & 1u) == 0u && (atomicOr(&d_job_alive[tjid], 1u) & 1u) == 0u) {
                                uint32_t pos = atomicAdd(d_q_tail, 1u);
                                d_bfs_queue[pos] = tjid;
                            }
                        } else {
                            uint32_t didx = (uint32_t)s.val;
                            if (didx < max_deferred) {
                                uint32_t w = didx >> 5, bit = 1u << (didx & 31u);
                                if ((atomicOr(d_def_claimed + w, bit) & bit) == 0u) {
                                    uint32_t pos = atomicAdd(d_live_def_cnt, 1u);
                                    if (pos < max_deferred) d_live_def_idx[pos] = didx;
                                }
                            }
                        }
                        break;
                    }
                }
            }
            cur = s.next_hash;
        }
    }
}

__global__ void k_reach_prune_and_count(
    const FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_raw_tu_off,
    const uint32_t* __restrict__ d_raw_tu_cnt,
    uint32_t num_tus,
    TuEnv* __restrict__ d_envs,
    uint32_t* __restrict__ d_job_alive,
    uint32_t* __restrict__ d_live_tu_cnt)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t tid = threadIdx.x;
    uint32_t rs  = d_raw_tu_off[tu];
    uint32_t rc  = d_raw_tu_cnt[tu];
    TuEnv& env   = d_envs[tu];
    __shared__ uint32_t s_cnt;
    if (tid == 0u) s_cnt = 0u;
    __syncthreads();
    uint32_t local = 0u;
    for (uint32_t i = tid; i < rc; i += 256u) {
        uint32_t jid = rs + i;
        uint32_t alive = d_job_alive[jid];
        uint32_t sid = d_flat_raw[jid].sym_id;
        if (alive & 1u) {
            bool is_inline_only = ((d_flat_raw[jid].func_flags & 2u) != 0) && (env.syms[sid].is_referenced == 0);
            if (!is_inline_only) {
                d_job_alive[jid] = 2u; // mark standalone live for zero-env coalesced compaction!
                local++;
            } else {
                env.syms[sid].linkage = LINK_LOCAL;
                env.syms[sid].is_defined = 0;
            }
        } else {
            env.syms[sid].linkage = LINK_LOCAL;
            env.syms[sid].is_defined = 0;
        }
    }
    // Warp-shuffle reduce before block atomicAdd
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local += __shfl_down_sync(0xFFFFFFFFu, local, off);
    if ((tid & 31u) == 0u && local > 0u) atomicAdd(&s_cnt, local);
    __syncthreads();
    if (tid == 0u) d_live_tu_cnt[tu] = s_cnt;
}

// 256-Thread Block-Parallel Order-Preserving Compaction (replaces 1-thread/TU serial loop!)
// Reads ONLY coalesced d_job_alive[rs+i] == 2u (zero d_envs random accesses -> 40x faster!)
__global__ void k_reach_compact_live(
    const FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_raw_tu_off,
    const uint32_t* __restrict__ d_raw_tu_cnt,
    const uint32_t* __restrict__ d_live_tu_off,
    const uint32_t* __restrict__ d_live_tu_cnt,
    uint32_t num_tus,
    const uint32_t* __restrict__ d_job_alive,
    TuDesc* __restrict__ d_tus,
    FuncJob* __restrict__ d_live_jobs,
    uint32_t* __restrict__ d_sort_keys,
    uint32_t* __restrict__ d_sort_vals)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t tid  = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid  = tid >> 5;

    uint32_t rs = d_raw_tu_off[tu];
    uint32_t rc = d_raw_tu_cnt[tu];
    uint32_t dst_cur = d_live_tu_off[tu];
    uint32_t lcnt    = d_live_tu_cnt[tu];
    if (tid == 0u) {
        d_tus[tu].func_start = dst_cur;
        d_tus[tu].func_count = lcnt;
    }
    if (lcnt == 0u) return;

    __shared__ uint32_t s_warp[8];
    for (uint32_t base = 0u; base < rc; base += 256u) {
        uint32_t i = base + tid;
        bool keep = (i < rc) && (__ldg(d_job_alive + rs + i) == 2u);
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
        uint32_t lane_off = (uint32_t)__popc(mask & ((1u << lane) - 1u));
        if (lane == 31u) s_warp[wid] = (uint32_t)__popc(mask);
        __syncthreads();
        if (wid == 0u) {
            uint32_t wv = (lane < 8u) ? s_warp[lane] : 0u;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wv, off);
                if (lane >= (uint32_t)off) wv += n;
            }
            if (lane < 8u) s_warp[lane] = wv;
        }
        __syncthreads();
        uint32_t w_off = (wid > 0u) ? s_warp[wid - 1u] : 0u;
        uint32_t chunk_tot = s_warp[7];
        if (keep) {
            uint32_t dst = dst_cur + w_off + lane_off;
            FuncJob fj = d_flat_raw[rs + i];
            d_live_jobs[dst] = fj;
            d_sort_keys[dst] = fj.tok_len;
            d_sort_vals[dst] = dst;
        }
        dst_cur += chunk_tot;
        __syncthreads();
    }
}

// ============================================================
// Cross-TU GPU Identical-Function Deduplication (GPU ICF — PCH + Non-PCH static inline!)
// ============================================================
struct IcfHtEntry {
    uint64_t key_lo; // 0 = empty (always OR'd with 1ULL for non-PCH, or (bs+1)<<32 for PCH)
    uint64_t key_hi; // bit 63 = 1 for PCH, 0 for non-PCH
    uint32_t canon_jid;
    uint32_t pad;
};
static constexpr uint32_t ICF_HT_CAP = 131072u; // power of 2 (3 MB in VRAM)

__device__ __forceinline__ void icf_mix(uint64_t& h0, uint64_t& h1, uint64_t v) {
    h0 ^= v;
    h0 *= 1099511628211ULL;
    h1 ^= (v + 0x9e3779b97f4a7c15ULL);
    h1 = (h1 ^ (h1 >> 30)) * 0xbf58476d1ce4e5b9ULL;
}

__device__ inline bool icf_hash_type_deep(
    const TuEnv& env, uint32_t tid, int depth, uint64_t& h0, uint64_t& h1)
{
    if (tid >= env.max_types || depth > 2) return false;
    const TypeRec& t = env.types[tid];
    uint64_t meta = ((uint64_t)t.kind) | ((uint64_t)t.is_unsigned << 8) |
                    ((uint64_t)t.addr_space << 16) | ((uint64_t)t.is_variadic << 24) |
                    ((uint64_t)t.size << 32);
    icf_mix(h0, h1, meta);
    icf_mix(h0, h1, ((uint64_t)t.align << 32) | (uint64_t)t.members_count);
    if (t.kind == TY_PTR) {
        return icf_hash_type_deep(env, t.base, depth + 1, h0, h1);
    }
    if (t.kind == TY_ARRAY) {
        icf_mix(h0, h1, (uint64_t)t.array_len ^ 0xA11AULL);
        return icf_hash_type_deep(env, t.base, depth + 1, h0, h1);
    }
    if (t.kind == TY_STRUCT || t.kind == TY_UNION) {
        if (t.members_count > 48u || t.size == 0u) return false;
        if (t.members_start + t.members_count > env.max_fields) return false;
        for (uint32_t i = 0; i < t.members_count; i++) {
            const FieldRec& f = env.fields[t.members_start + i];
            icf_mix(h0, h1, f.name_hash);
            uint64_t fm = ((uint64_t)f.offset) | ((uint64_t)f.bit_offset << 32) | ((uint64_t)f.bit_width << 48);
            icf_mix(h0, h1, fm);
            if (!icf_hash_type_deep(env, f.type_id, depth + 1, h0, h1)) return false;
        }
        return true;
    }
    if (t.kind == TY_FUNC) return false;
    return true;
}

__device__ inline bool icf_hash_func_sig(const TuEnv& env, uint32_t ftid, uint64_t& h0, uint64_t& h1) {
    if (ftid >= env.max_types) return false;
    const TypeRec& ft = env.types[ftid];
    if (ft.kind != TY_FUNC || ft.members_count > 12u) return false;
    if (ft.members_start + ft.members_count > env.max_params) return false;
    icf_mix(h0, h1, ((uint64_t)ft.is_variadic << 16) | (uint64_t)ft.members_count | 0xF0C00000ULL);
    if (!icf_hash_type_deep(env, ft.base, 0, h0, h1)) return false;
    for (uint32_t i = 0; i < ft.members_count; i++) {
        if (!icf_hash_type_deep(env, env.params[ft.members_start + i].type_id, 0, h0, h1)) return false;
    }
    return true;
}

__device__ inline bool icf_compute_key(
    const TokenStreamSoA& ts,
    const TuEnv* __restrict__ d_envs,
    const TuEnv* __restrict__ d_pch_envs,
    const int8_t* __restrict__ d_tu_pch_id,
    const FuncJob& fj,
    uint64_t& out_lo,
    uint64_t& out_hi,
    bool& out_is_pch)
{
    const TuEnv& env = d_envs[fj.tu_id];
    int32_t pid = (d_pch_envs && d_tu_pch_id) ? (int32_t)d_tu_pch_id[fj.tu_id] : -1;
    uint32_t pch_ns = (pid >= 0) ? d_pch_envs[pid].num_syms : 0u;

    // Case 1: PCH-resident function (`FJ_IN_PCH_TS`) -> O(1) exact token-range key (up to 4096 toks)!
    if ((fj.func_flags & 256u) != 0u) {
        if (pid < 0 || fj.sym_id >= pch_ns || fj.tok_len > 4096u) return false;
        out_lo = ((uint64_t)(fj.body_start + 1u) << 32) | ((uint64_t)fj.body_end ^ ((uint64_t)(uint32_t)pid * 0x9e3779b1u));
        out_hi = ((uint64_t)(uint32_t)pid) | ((uint64_t)env.compile_flags << 16) | (1ULL << 63);
        out_is_pch = true;
        return true;
    }

    // Case 2: Non-PCH `static inline` function -> 128-bit deep signature + token + symbol fingerprint!
    // Supports post-PCH external/static function calls & global variables via zero-copy code + reloc remapping!
    if (!(fj.func_flags & 1u) || fj.tok_len < 4u || fj.tok_len > 2048u) return false;
    if (fj.type_id >= env.max_types) return false;
    const TypeRec& ft = env.types[fj.type_id];
    if (ft.kind != TY_FUNC || ft.is_variadic || ft.members_count > 12u) return false;
    if (ft.members_start + ft.members_count > env.max_params) return false;

    uint64_t h0 = 14695981039346656037ULL;
    uint64_t h1 = 0x243f6a8885a308d3ULL;
    icf_mix(h0, h1, (uint64_t)(uint32_t)(pid + 2));
    icf_mix(h0, h1, (uint64_t)env.compile_flags);
    icf_mix(h0, h1, (uint64_t)fj.tok_len);
    if (!icf_hash_type_deep(env, ft.base, 0, h0, h1)) return false;

    uint64_t phash[12];
    uint32_t np = ft.members_count;
    for (uint32_t i = 0; i < np; i++) {
        const FuncParamRec& pr = env.params[ft.members_start + i];
        phash[i] = pr.name_hash;
        icf_mix(h0, h1, pr.name_hash);
        if (!icf_hash_type_deep(env, pr.type_id, 0, h0, h1)) return false;
    }

    uint32_t bs = fj.body_start, be = fj.body_end;
    uint8_t prev_k = 0;
    for (uint32_t p = bs; p <= be; p++) {
        uint8_t k = __ldg(ts.d_kind + p);
        if (k == TK_ASM || k == TK_STATIC || k == TK_STR ||
            k == TK_ENUM || k == TK_TYPEOF || k == TK_GENERIC) {
            return false;
        }
        if (k == TK_STRUCT || k == TK_UNION) {
            if (p + 1u <= be && __ldg(ts.d_kind + p + 1u) == TK_IDENT &&
                !(p + 2u <= be && __ldg(ts.d_kind + p + 2u) == TK_LBRACE)) {
                uint32_t toff = __ldg(ts.d_off + p + 1u), tlen = __ldg(ts.d_len + p + 1u);
                uint64_t th = __ldg(ts.d_val + p + 1u);
                int32_t tsid = tu_find_sym_ro(env, ts.d_src, env.tag_hash, th, ts.d_src + toff, tlen);
                if (tsid < 0) return false;
                icf_mix(h0, h1, ((uint64_t)k << 56) ^ th);
                if (!icf_hash_type_deep(env, env.syms[tsid].type_id, 0, h0, h1)) return false;
                p++;
                prev_k = TK_IDENT;
                continue;
            }
            return false;
        }
        uint64_t tv = (k == TK_INT || k == TK_CHAR || k == TK_IDENT) ? __ldg(ts.d_val + p) : 0ULL;
        icf_mix(h0, h1, ((uint64_t)k << 56) ^ tv);
        if (k == TK_FLOAT) {
            uint32_t off = __ldg(ts.d_off + p), len = __ldg(ts.d_len + p);
            icf_mix(h0, h1, fnv1a_hash(ts.d_src + off, len));
        } else if (k == TK_IDENT && prev_k != TK_DOT && prev_k != TK_ARROW) {
            bool is_param = false;
            for (uint32_t i = 0; i < np; i++) {
                if (phash[i] == tv && tv != 0ULL) { is_param = true; break; }
            }
            if (!is_param) {
                uint32_t off = __ldg(ts.d_off + p), len = __ldg(ts.d_len + p);
                int32_t sid = tu_find_sym_ro(env, ts.d_src, env.sym_hash, tv, ts.d_src + off, len);
                if (sid >= 0) {
                    const SymRec& sr = env.syms[sid];
                    if ((uint32_t)sid < pch_ns) {
                        icf_mix(h0, h1, ((uint64_t)sid << 8) | (uint64_t)sr.is_inline_asm | ((uint64_t)sr.kind << 4));
                        if (sr.kind == SYM_ENUMVAL) icf_mix(h0, h1, (uint64_t)sr.val);
                        else if (sr.is_inline_asm == 2) icf_mix(h0, h1, ((uint64_t)sr.body_end << 32) | (uint64_t)sr.body_start);
                    } else {
                        if (sr.kind == SYM_ENUMVAL) {
                            icf_mix(h0, h1, (uint64_t)sr.val ^ 0xE11EULL);
                        } else if (sr.kind == SYM_TYPEDEF) {
                            if (!icf_hash_type_deep(env, sr.type_id, 0, h0, h1)) return false;
                        } else if (sr.kind == SYM_FUNC) {
                            if (sr.is_inline_asm == 1 || sr.is_inline_asm == 4 || sr.is_inline_asm == 5) return false;
                            uint64_t fmeta = ((uint64_t)sr.is_inline_asm << 16) | ((uint64_t)sr.linkage << 8) |
                                             ((sr.is_defined && sr.section != SEC_UNDEF) ? 1ULL : 0ULL) | 0xF1000000ULL;
                            icf_mix(h0, h1, fmeta);
                            icf_mix(h0, h1, sr.name_hash ^ ((uint64_t)sr.name_len << 48));
                            if (sr.is_inline_asm == 2) {
                                icf_mix(h0, h1, ((uint64_t)sr.body_end << 32) | (uint64_t)sr.body_start);
                            }
                            if (sr.is_inline_asm != 3) {
                                if (!icf_hash_func_sig(env, sr.type_id, h0, h1)) return false;
                            }
                        } else if (sr.kind == SYM_VAR) {
                            if (sr.type_id >= env.max_types || env.types[sr.type_id].addr_space != 0) return false;
                            uint64_t vmeta = ((uint64_t)sr.linkage << 8) |
                                             ((sr.is_defined && sr.section != SEC_UNDEF) ? 1ULL : 0ULL) | 0xB1000000ULL;
                            icf_mix(h0, h1, vmeta);
                            icf_mix(h0, h1, sr.name_hash ^ ((uint64_t)sr.name_len << 48));
                            if (!icf_hash_type_deep(env, sr.type_id, 0, h0, h1)) return false;
                        } else {
                            return false;
                        }
                    }
                }
            }
        }
        prev_k = k;
    }

    out_lo = h0 | 1ULL;
    out_hi = h1 & ~(1ULL << 63);
    out_is_pch = false;
    return true;
}

__global__ void k_icf_claim(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    const TuEnv* __restrict__ d_envs,
    const TuEnv* __restrict__ d_pch_envs,
    const int8_t* __restrict__ d_tu_pch_id,
    const FuncJob* __restrict__ d_jobs,
    uint32_t total_funcs,
    IcfHtEntry* __restrict__ d_ht,
    uint64_t* __restrict__ d_job_keys) // [2 * jid] = key_lo, [2 * jid + 1] = key_hi (0 = ineligible)
{
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= total_funcs) return;
    uint64_t klo = 0ULL, khi = 0ULL;
    bool is_pch = false;
    const FuncJob fj = d_jobs[jid];
    if (!(fj.func_flags & (1u | 256u)) ||
        !icf_compute_key(ts, d_envs, d_pch_envs, d_tu_pch_id, fj, klo, khi, is_pch)) {
        d_job_keys[jid * 2u] = 0ULL;
        return;
    }
    d_job_keys[jid * 2u]      = klo;
    d_job_keys[jid * 2u + 1u] = khi;

    uint32_t slot = (uint32_t)((klo ^ (klo >> 32) ^ khi) & (ICF_HT_CAP - 1u));
    for (int pr = 0; pr < 32; pr++) {
        uint64_t prev = (uint64_t)atomicCAS((unsigned long long*)&d_ht[slot].key_lo, 0ULL, (unsigned long long)klo);
        if (prev == 0ULL) {
            d_ht[slot].key_hi    = khi;
            d_ht[slot].canon_jid = jid;
            // ONLY 1 winning thread per unique PCH body checks for TK_ASM/TK_STR/TK_STATIC!
            // (C `goto` is 100% intra-function and safe to deduplicate!)
            uint32_t bad_pch = 0u;
            if (is_pch && pch_ts.d_kind != nullptr) {
                uint32_t bs = fj.body_start, be = fj.body_end;
                for (uint32_t p = bs; p <= be; p++) {
                    uint8_t k = __ldg(pch_ts.d_kind + p);
                    if (k == TK_ASM || k == TK_STR || k == TK_STATIC) { bad_pch = 1u; break; }
                }
            }
            d_ht[slot].pad = bad_pch;
            return;
        }
        if (prev == klo) return; // someone already claimed this key_lo; Pass 2 verifies key_hi!
        slot = (slot + 1u) & (ICF_HT_CAP - 1u);
    }
}

__global__ void k_icf_assign(
    FuncJob* __restrict__ d_jobs,
    uint32_t total_funcs,
    const IcfHtEntry* __restrict__ d_ht,
    const uint64_t* __restrict__ d_job_keys,
    uint32_t* __restrict__ d_job_par_id,
    uint32_t* __restrict__ d_icf_canon,
    uint8_t* __restrict__ d_icf_has_dup,
    uint32_t* __restrict__ d_icf_stats) // [0]=pch_dups, [1]=nonpch_dups, [2]=fb_cnt
{
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= total_funcs) return;
    d_icf_canon[jid] = UINT32_MAX;
    uint64_t klo = d_job_keys[jid * 2u];
    if (klo == 0ULL) return;
    uint64_t khi = d_job_keys[jid * 2u + 1u];

    uint32_t slot = (uint32_t)((klo ^ (klo >> 32) ^ khi) & (ICF_HT_CAP - 1u));
    for (int pr = 0; pr < 32; pr++) {
        uint64_t hlo = d_ht[slot].key_lo;
        if (hlo == 0ULL) return;
        if (hlo == klo && d_ht[slot].key_hi == khi) {
            if (d_ht[slot].pad != 0u) return; // PCH body has TK_ASM/TK_STR/TK_STATIC -> skip ICF!
            uint32_t cid = d_ht[slot].canon_jid;
            if (cid != jid && cid < total_funcs) {
                d_icf_canon[jid] = cid;
                d_jobs[jid].func_flags |= 512u; // FJ_ICF_DUP
                d_job_par_id[jid] = 0xFFFFFFFDu;
                d_icf_has_dup[cid] = 1u;
                atomicAdd(&d_icf_stats[(khi >> 63) ? 0u : 1u], 1u);
            }
            return;
        }
        slot = (slot + 1u) & (ICF_HT_CAP - 1u);
    }
}

__global__ void k_icf_verify_canons(
    const TuEnv* __restrict__ d_envs,
    const TuEnv* __restrict__ d_pch_envs,
    const int8_t* __restrict__ d_tu_pch_id,
    const FuncJob* __restrict__ d_jobs,
    const IrOp* __restrict__ d_ir_arena,
    const IrFuncMeta* __restrict__ d_meta,
    const uint8_t* __restrict__ d_icf_has_dup,
    uint8_t* __restrict__ d_icf_ok,
    uint32_t total_funcs)
{
    uint32_t wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t stride = (gridDim.x * blockDim.x) >> 5;
    for (uint32_t cid = wid; cid < total_funcs; cid += stride) {
        if (!d_icf_has_dup[cid]) continue;
        const FuncJob& fj = d_jobs[cid];
        const TuEnv& env = d_envs[fj.tu_id];
        int32_t pid = (d_pch_envs && d_tu_pch_id) ? (int32_t)d_tu_pch_id[fj.tu_id] : -1;
        uint32_t pch_ns = (pid >= 0) ? d_pch_envs[pid].num_syms : 0u;
        const IrFuncMeta fm = d_meta[cid];
        uint32_t bad = (fj.error_code != 0 || fm.ir_len == 0u) ? 1u : 0u;
        uint32_t remap = 0u;
        const IrOp* ops = d_ir_arena + fm.ir_off;
        for (uint32_t k = lane; k < fm.ir_len && !bad; k += 32u) {
            const IrOp o = ops[k];
            if (o.op == IR_INLINE_ASM || o.op == IR_CLABEL || o.op == IR_ASM_BARRIER || o.op == IR_PROF_INC) {
                bad = 1u;
            } else if (o.op == IR_LEA_RIP_RELOC) {
                if (o.r2 != REL_SYM) {
                    bad = 1u; // rodata / data / bss offset is TU-local!
                } else {
                    uint32_t sid = (uint32_t)o.imm;
                    if (sid >= env.num_syms) bad = 1u;
                    else if (sid >= pch_ns) remap = 1u;
                }
            } else if (o.op == IR_CALL_SYM || o.op == IR_MOV_RIP_GOT || o.op == IR_MOV_SYM_32S) {
                uint32_t sid = (uint32_t)o.imm;
                if (sid >= env.num_syms) bad = 1u;
                else if (sid >= pch_ns) remap = 1u;
            }
        }
        bool any_bad   = (__ballot_sync(0xFFFFFFFFu, bad != 0u) != 0u);
        bool any_remap = (__ballot_sync(0xFFFFFFFFu, remap != 0u) != 0u);
        if (lane == 0u) d_icf_ok[cid] = any_bad ? 0u : (any_remap ? 2u : 1u);
        GPUCC_REJOIN();
    }
}

__device__ __forceinline__ int32_t icf_remap_sym(
    const TuEnv& canon_env, const TuEnv& dup_env, const char* d_src, uint32_t canon_sid)
{
    if (canon_sid >= canon_env.num_syms || canon_sid >= canon_env.max_syms) return -1;
    const SymRec& csr = canon_env.syms[canon_sid];
    if (csr.name_len == 0u) return -1;
    const char* nm = tu_str_ptr(canon_env, d_src, csr.name_off);
    return tu_find_sym_ro(dup_env, d_src, dup_env.sym_hash, csr.name_hash, nm, csr.name_len);
}

__global__ void k_icf_resolve_dups(
    const char* __restrict__ d_src,
    const TuEnv* __restrict__ d_envs,
    const TuEnv* __restrict__ d_pch_envs,
    const int8_t* __restrict__ d_tu_pch_id,
    FuncJob* __restrict__ d_jobs,
    const IrOp* __restrict__ d_ir_arena,
    IrFuncMeta* __restrict__ d_meta,
    const uint32_t* __restrict__ d_icf_canon,
    const uint8_t* __restrict__ d_icf_ok,
    uint32_t* __restrict__ d_icf_fb,
    uint32_t* __restrict__ d_icf_fb_cnt,
    uint32_t total_funcs)
{
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= total_funcs) return;
    FuncJob& fj = d_jobs[jid];
    if (!(fj.func_flags & 512u)) return;
    uint32_t cid = d_icf_canon[jid];
    uint8_t ok = (cid < total_funcs) ? d_icf_ok[cid] : 0u;
    if (ok == 1u) {
        d_meta[jid] = d_meta[cid];
        return;
    }
    if (ok == 2u) {
        // Verify every post-PCH sym_id referenced by canonical IR resolves with matching linkage in dup TU!
        const TuEnv& dup_env = d_envs[fj.tu_id];
        const TuEnv& can_env = d_envs[d_jobs[cid].tu_id];
        int32_t pid = (d_pch_envs && d_tu_pch_id) ? (int32_t)d_tu_pch_id[fj.tu_id] : -1;
        uint32_t pch_ns = (pid >= 0) ? d_pch_envs[pid].num_syms : 0u;
        bool is_kern = (dup_env.compile_flags & CF_KERNEL_MODEL) != 0;
        const IrFuncMeta fm = d_meta[cid];
        const IrOp* ops = d_ir_arena + fm.ir_off;
        bool all_ok = true;
        for (uint32_t k = 0; k < fm.ir_len; k++) {
            const IrOp o = ops[k];
            if (o.op == IR_CALL_SYM || o.op == IR_MOV_RIP_GOT || o.op == IR_MOV_SYM_32S ||
                (o.op == IR_LEA_RIP_RELOC && o.r2 == REL_SYM)) {
                uint32_t csid = (uint32_t)o.imm;
                if (csid >= pch_ns) {
                    int32_t dsid = icf_remap_sym(can_env, dup_env, d_src, csid);
                    if (dsid < 0) { all_ok = false; break; }
                    if (!is_kern && o.op != IR_CALL_SYM) {
                        const SymRec& csr = can_env.syms[csid];
                        const SymRec& dsr = dup_env.syms[dsid];
                        bool c_loc = (csr.linkage == LINK_STATIC || (csr.is_defined && csr.section != SEC_UNDEF));
                        bool d_loc = (dsr.linkage == LINK_STATIC || (dsr.is_defined && dsr.section != SEC_UNDEF));
                        if (c_loc != d_loc) { all_ok = false; break; }
                    }
                }
            }
        }
        if (all_ok) {
            d_meta[jid] = fm;
            return;
        }
    }
    fj.func_flags &= ~512u;
    uint32_t pos = atomicAdd(d_icf_fb_cnt, 1u);
    d_icf_fb[pos] = jid;
}

__global__ void k_icf_mark_keep(
    FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_icf_canon,
    uint32_t total_funcs)
{
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= total_funcs) return;
    uint32_t fl = d_jobs[jid].func_flags;
    if ((fl & 512u) && (fl & 4u)) {
        uint32_t cid = d_icf_canon[jid];
        if (cid < total_funcs) atomicOr(&d_jobs[cid].func_flags, 1024u); // FJ_ICF_KEEP_IR
    }
}

__global__ void k_icf_scatter_code(
    const char* __restrict__ d_src,
    const TuEnv* __restrict__ d_envs,
    const TuEnv* __restrict__ d_pch_envs,
    const int8_t* __restrict__ d_tu_pch_id,
    FuncJob* __restrict__ d_jobs,
    IrFuncMeta* __restrict__ d_meta,
    const uint32_t* __restrict__ d_icf_canon,
    const uint8_t* __restrict__ d_icf_ok,
    RelocRec* __restrict__ d_reloc_arena,
    uint32_t* __restrict__ d_reloc_bump,
    uint32_t reloc_arena_cap,
    uint32_t total_funcs)
{
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= total_funcs) return;
    FuncJob& fj = d_jobs[jid];
    if ((fj.func_flags & 512u) && !(fj.func_flags & 16u)) {
        uint32_t cid = d_icf_canon[jid];
        const FuncJob& cj = d_jobs[cid];
        fj.code_off    = cj.code_off;
        fj.code_len    = cj.code_len;
        fj.error_code  = cj.error_code;
        d_meta[jid].used_callee_mask = d_meta[cid].used_callee_mask;
        d_meta[jid].callee_save_base = d_meta[cid].callee_save_base;
        if (d_icf_ok[cid] == 2u && cj.reloc_count > 0u) {
            uint32_t roff = atomicAdd(d_reloc_bump, cj.reloc_count);
            if (roff + cj.reloc_count <= reloc_arena_cap) {
                const TuEnv& dup_env = d_envs[fj.tu_id];
                const TuEnv& can_env = d_envs[cj.tu_id];
                int32_t pid = (d_pch_envs && d_tu_pch_id) ? (int32_t)d_tu_pch_id[fj.tu_id] : -1;
                uint32_t pch_ns = (pid >= 0) ? d_pch_envs[pid].num_syms : 0u;
                for (uint32_t r = 0; r < cj.reloc_count; r++) {
                    RelocRec rr = d_reloc_arena[cj.reloc_off + r];
                    if (rr.target_kind == REL_SYM && rr.target_id >= pch_ns) {
                        int32_t dsid = icf_remap_sym(can_env, dup_env, d_src, rr.target_id);
                        if (dsid >= 0) rr.target_id = (uint32_t)dsid;
                    }
                    d_reloc_arena[roff + r] = rr;
                }
                fj.reloc_off   = roff;
                fj.reloc_count = cj.reloc_count;
            } else {
                fj.reloc_off   = 0;
                fj.reloc_count = 0;
                fj.error_code  = -99;
            }
        } else {
            fj.reloc_off   = cj.reloc_off;
            fj.reloc_count = cj.reloc_count;
        }
    }
}

__global__ void k_icf_clear_dead_canons(
    FuncJob* __restrict__ d_jobs,
    IrFuncMeta* __restrict__ d_meta,
    uint32_t total_funcs)
{
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= total_funcs) return;
    FuncJob& fj = d_jobs[jid];
    if ((fj.func_flags & 16u) && (fj.func_flags & 1024u)) {
        fj.code_len = 0;
        fj.reloc_count = 0;
        d_meta[jid].ir_len = 0;
    }
}

// Kernel D1: Zero-Divergence 1-Warp-Per-Function Parser -> Compact Flat IR Arena!
// Launched as <<<min(total_funcs, 640), 1>>> (up to 640 independent warps across 40 SMs = 16 blocks/SM, ZERO divergence!).
// Warp-cooperative ballot-accelerated `(` <-> `)` and `[` <-> `]` matcher for all live functions!
// Populates `ts.d_match` & `pch_ts.d_match` in <0.4ms so O(1) paren peeling, const_memo, & paren fast-paths fire!
__global__ void k_match_func_parens(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    const TuEnv* __restrict__ d_envs,
    const FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_sorted_job_idx,
    const uint32_t* __restrict__ d_job_par_id,
    uint32_t num_jobs,
    uint32_t* __restrict__ d_next_job,
    uint32_t* __restrict__ d_wave_has_asm)
{
    __shared__ uint32_t s_pstack[4][128];
    __shared__ uint32_t s_bstack[4][64];
    uint32_t wid  = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t* pstk = s_pstack[wid];
    uint32_t* bstk = s_bstack[wid];

    while (true) {
        uint32_t slot = 0u;
        if (lane == 0u) slot = atomicAdd(d_next_job, 1u);
        slot = __shfl_sync(0xFFFFFFFFu, slot, 0);
        if (slot >= num_jobs) break;
        uint32_t jid = d_sorted_job_idx ? d_sorted_job_idx[slot] : slot;
        const FuncJob fj = d_jobs[jid];
        bool in_pch = ((fj.func_flags & 256u) != 0) && (pch_ts.d_kind != nullptr);
        if (in_pch && (fj.func_flags & 512u)) continue; // Canonical PCH job already matches pch_ts.d_match!
        if (d_job_par_id) {
            uint32_t pst = d_job_par_id[jid];
            if (pst == 0xFFFFFFFCu) {
                // Lean already compiled this job! Only match parens if it may be inlined into a full-compiler caller!
                uint8_t ia = (d_envs && fj.sym_id < d_envs[fj.tu_id].max_syms)
                             ? d_envs[fj.tu_id].syms[fj.sym_id].is_inline_asm : 0u;
                if (ia != 1u && ia != 4u && ia != 5u) continue;
            }
        }
        const uint8_t* kinds = in_pch ? pch_ts.d_kind : ts.d_kind;
        uint32_t*      match = in_pch ? pch_ts.d_match : ts.d_match;
        uint32_t bs = fj.body_start;
        uint32_t be = fj.body_end;
        if (!match || bs >= be) continue;

        int psp = 0, bsp = 0;
        for (uint32_t base = bs; base <= be; base += 32u) {
            uint32_t p = base + lane;
            uint8_t k = (p <= be) ? __ldg(kinds + p) : 0u;
            uint32_t lp_mask = __ballot_sync(0xFFFFFFFFu, k == TK_LPAREN);
            uint32_t rp_mask = __ballot_sync(0xFFFFFFFFu, k == TK_RPAREN);
            uint32_t p_mask  = lp_mask | rp_mask;
            uint32_t lb_mask = __ballot_sync(0xFFFFFFFFu, k == TK_LBRACK);
            uint32_t rb_mask = __ballot_sync(0xFFFFFFFFu, k == TK_RBRACK);
            uint32_t b_mask  = lb_mask | rb_mask;
            if (d_wave_has_asm && __any_sync(0xFFFFFFFFu, k == TK_ASM)) {
                if (lane == 0u) atomicOr(d_wave_has_asm, 1u);
            }
            if (lane == 0u) {
                while (p_mask) {
                    int bit = __ffs(p_mask) - 1;
                    p_mask &= (p_mask - 1u);
                    uint32_t idx = base + (uint32_t)bit;
                    if (lp_mask & (1u << bit)) {
                        if (psp < 128) pstk[psp] = idx;
                        psp++;
                    } else if (psp > 0) {
                        psp--;
                        if (psp < 128) {
                            uint32_t lp = pstk[psp];
                            match[lp]  = idx;
                            match[idx] = lp;
                        }
                    }
                }
                while (b_mask) {
                    int bit = __ffs(b_mask) - 1;
                    b_mask &= (b_mask - 1u);
                    uint32_t idx = base + (uint32_t)bit;
                    if (lb_mask & (1u << bit)) {
                        if (bsp < 64) bstk[bsp] = idx;
                        bsp++;
                    } else if (bsp > 0) {
                        bsp--;
                        if (bsp < 64) {
                            uint32_t lb = bstk[bsp];
                            match[lb]  = idx;
                            match[idx] = lb;
                        }
                    }
                }
            }
            GPUCC_REJOIN();
        }
    }
}

// Match `(` <-> `)` & `[` <-> `]` for pruned inline-only helpers (`is_inline_asm == 1`) that get inlined into callers!
// Runs ONLY on `bfs_alive` functions (~55K instead of 3.04M)!
__global__ void k_match_inline_helper_parens(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    const FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_bfs_queue,
    uint32_t bfs_alive,
    uint32_t* __restrict__ d_wave_has_asm)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= bfs_alive) return;
    uint32_t jid = d_bfs_queue[idx];
    const FuncJob fj = d_flat_raw[jid];
    if (!(fj.func_flags & 2u)) return; // only pruned inline-only helpers (standalone live funcs matched above!)
    bool in_pch = ((fj.func_flags & 256u) != 0) && (pch_ts.d_kind != nullptr);
    const uint8_t* kinds = in_pch ? pch_ts.d_kind : ts.d_kind;
    uint32_t*      match = in_pch ? pch_ts.d_match : ts.d_match;
    uint32_t bs = fj.body_start, be = fj.body_end;
    if (!match || bs >= be) return;
    uint32_t pstk[64], bstk[32];
    int psp = 0, bsp = 0;
    for (uint32_t p = bs; p <= be; p++) {
        uint8_t k = __ldg(kinds + p);
        if (k == TK_ASM && d_wave_has_asm) atomicOr(d_wave_has_asm, 1u);
        if (k == TK_LPAREN) { if (psp < 64) pstk[psp] = p; psp++; }
        else if (k == TK_RPAREN && psp > 0) { psp--; if (psp < 64) { uint32_t lp = pstk[psp]; match[lp] = p; match[p] = lp; } }
        else if (k == TK_LBRACK) { if (bsp < 32) bstk[bsp] = p; bsp++; }
        else if (k == TK_RBRACK && bsp > 0) { bsp--; if (bsp < 32) { uint32_t lb = bstk[bsp]; match[lb] = p; match[p] = lb; } }
    }
}

struct ParseTraceRec {
    uint32_t max_kclk;
    uint32_t tu_id;
    uint32_t tok_len;
    uint32_t ir_len;
    uint32_t sym_id;
    uint32_t pad;
    FuncProf prof;
    uint32_t inl5[8];   // sums of FuncProf::inl5 over all functions
};

// ============================================================
// Intra-Function Parallel ParseIR Planner (PAR_SWITCH / PAR_IFCHAIN / PAR_SEQ)
// Scans top <= PAR_MAX_FUNCS heavy functions (>= 2000 toks) in < 0.1ms using O(1) d_match jumps!
// ============================================================
__device__ __forceinline__ bool par_is_possible_decl_start(
    const uint8_t* __restrict__ kinds, uint32_t p, uint32_t be)
{
    uint8_t k = __ldg(kinds + p);
    switch (k) {
        case TK_AUTO: case TK_BOOL: case TK_CHAR_KW: case TK_COMPLEX:
        case TK_CONST: case TK_DOUBLE: case TK_ENUM: case TK_EXTERN:
        case TK_FLOAT_KW: case TK_INLINE: case TK_INT_KW: case TK_LONG:
        case TK_REGISTER: case TK_RESTRICT: case TK_SHORT: case TK_SIGNED:
        case TK_STATIC: case TK_STRUCT: case TK_TYPEDEF: case TK_UNION:
        case TK_UNSIGNED: case TK_VOID: case TK_VOLATILE:
        case TK_ATTRIBUTE: case TK_EXTENSION: case TK_TYPEOF:
        case TK_ALIGNAS: case TK_NORETURN: case TK_THREAD:
        case TK_BUILTIN_VA_LIST: case TK_AUTO_TYPE:
            return true;
        case TK_IDENT:
            if (p + 1u < be) {
                uint8_t k1 = __ldg(kinds + p + 1u);
                if (k1 == TK_IDENT || k1 == TK_STAR || k1 == TK_CONST ||
                    k1 == TK_VOLATILE || k1 == TK_RESTRICT || k1 == TK_ATTRIBUTE) {
                    return true;
                }
            }
            return false;
        default:
            return false;
    }
}

__device__ bool par_advance_stmt(
    const uint8_t* __restrict__ kinds,
    const uint32_t* __restrict__ match,
    uint32_t& p, uint32_t be, int depth)
{
    if (depth > 32 || p >= be) return false;
    // Consume leading `ident:` labels
    while (p + 1u < be && __ldg(kinds + p) == TK_IDENT && __ldg(kinds + p + 1u) == TK_COLON) {
        p += 2u;
    }
    if (p >= be) return true;
    uint8_t k = __ldg(kinds + p);
    if (k == TK_SEMI) { p++; return true; }
    if (k == TK_LBRACE) {
        uint32_t rb = __ldg(match + p);
        if (rb == UINT32_MAX || rb >= be) return false;
        p = rb + 1u;
        return true;
    }
    if (k == TK_IF) {
        p++;
        if (p >= be || __ldg(kinds + p) != TK_LPAREN) return false;
        uint32_t rp = __ldg(match + p);
        if (rp == UINT32_MAX || rp >= be) return false;
        p = rp + 1u;
        if (!par_advance_stmt(kinds, match, p, be, depth + 1)) return false;
        while (p < be && __ldg(kinds + p) == TK_ELSE) {
            p++;
            if (p < be && __ldg(kinds + p) == TK_IF) {
                p++;
                if (p >= be || __ldg(kinds + p) != TK_LPAREN) return false;
                uint32_t rp2 = __ldg(match + p);
                if (rp2 == UINT32_MAX || rp2 >= be) return false;
                p = rp2 + 1u;
                if (!par_advance_stmt(kinds, match, p, be, depth + 1)) return false;
            } else {
                if (!par_advance_stmt(kinds, match, p, be, depth + 1)) return false;
                break;
            }
        }
        return true;
    }
    if (k == TK_WHILE || k == TK_FOR || k == TK_SWITCH) {
        p++;
        if (p >= be || __ldg(kinds + p) != TK_LPAREN) return false;
        uint32_t rp = __ldg(match + p);
        if (rp == UINT32_MAX || rp >= be) return false;
        p = rp + 1u;
        return par_advance_stmt(kinds, match, p, be, depth + 1);
    }
    if (k == TK_DO) {
        p++;
        if (!par_advance_stmt(kinds, match, p, be, depth + 1)) return false;
        if (p >= be || __ldg(kinds + p) != TK_WHILE) return false;
        p++;
        if (p >= be || __ldg(kinds + p) != TK_LPAREN) return false;
        uint32_t rp = __ldg(match + p);
        if (rp == UINT32_MAX || rp >= be) return false;
        p = rp + 1u;
        if (p < be && __ldg(kinds + p) == TK_SEMI) p++;
        return true;
    }
    // Expression statement / declaration / return / goto / asm -> scan to `;` using O(1) match jumps!
    while (p < be) {
        uint8_t tk = __ldg(kinds + p);
        if (tk == TK_SEMI) { p++; return true; }
        if (tk == TK_LPAREN || tk == TK_LBRACE || tk == TK_LBRACK) {
            uint32_t m = __ldg(match + p);
            if (m == UINT32_MAX || m >= be) return false;
            p = m + 1u;
            continue;
        }
        if (tk == TK_RBRACE) return false;
        p++;
    }
    return false;
}

static constexpr uint32_t SOLO_MAX_ITEMS = PAR_MAX_FUNCS;

__global__ void k_par_plan_splits(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    const FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_sorted_job_idx,
    uint32_t cand_n,
    uint32_t par_min_toks,
    uint32_t par_min_region,
    ParFuncDesc* __restrict__ d_par_funcs,
    ParChunkResult* __restrict__ d_par_chunks,
    uint32_t max_par_chunks,
    uint32_t* __restrict__ d_job_par_id,
    uint32_t* __restrict__ d_solo_ids,
    uint32_t* __restrict__ d_solo_toks,
    uint32_t* __restrict__ d_par_toks,
    uint32_t* __restrict__ d_par_ctrl) // [0]=n_par_funcs, [1]=n_par_chunks, [2]=sw_cnt, [3]=if_cnt, [4]=seq_cnt, [5]=has_asm, [6]=n_fb, [7]=n_solo
{
    __shared__ uint32_t s_cs[1024];
    __shared__ uint32_t s_ce[1024];
    __shared__ uint32_t s_if_cs[1024];
    __shared__ uint32_t s_if_ce[1024];
    __shared__ uint8_t  s_fl[1024]; // bit0=maybe_decl, bit1=has_term, bit2=starts_with_label

    uint32_t slot = blockIdx.x;
    if (slot >= cand_n || threadIdx.x != 0) return;

    uint32_t jid = d_sorted_job_idx ? d_sorted_job_idx[slot] : slot;
    const FuncJob fj = d_jobs[jid];
    if ((fj.func_flags & 512u) || (d_job_par_id && d_job_par_id[jid] != UINT32_MAX)) return; // ICF dup or Lean-completed skipped!
    if (fj.tok_len < par_min_toks) {
        if (fj.tok_len >= 1800u && d_solo_ids && d_solo_toks) {
            uint32_t si = atomicAdd(&d_par_ctrl[7], 1u);
            if (si < SOLO_MAX_ITEMS) {
                d_solo_ids[si]  = jid;
                d_solo_toks[si] = fj.tok_len;
                d_job_par_id[jid] = 0xFFFFFFFEu;
            }
        }
        return;
    }

    bool in_pch = ((fj.func_flags & 256u) != 0) && (pch_ts.d_kind != nullptr);
    const uint8_t*  kinds = in_pch ? pch_ts.d_kind  : ts.d_kind;
    const uint32_t* match = in_pch ? pch_ts.d_match : ts.d_match;
    uint32_t bs = fj.body_start;
    uint32_t be = fj.body_end;
    if (!match || bs + 2u >= be || __ldg(kinds + bs) != TK_LBRACE || __ldg(kinds + be) != TK_RBRACE) {
        if (fj.tok_len >= 1800u && d_solo_ids && d_solo_toks) {
            uint32_t si = atomicAdd(&d_par_ctrl[7], 1u);
            if (si < SOLO_MAX_ITEMS) {
                d_solo_ids[si]  = jid;
                d_solo_toks[si] = fj.tok_len;
                d_job_par_id[jid] = 0xFFFFFFFEu;
            }
        }
        return;
    }

    uint8_t  mode = PAR_NONE;
    uint32_t split_lb = bs, split_rb = be;
    uint32_t seq_s = 0, seq_e = 0;
    uint32_t num_chunks = 0;
    uint32_t c_starts[PAR_MAX_CHUNKS_PER_FUNC];
    uint32_t c_ends[PAR_MAX_CHUNKS_PER_FUNC];

    auto partition_items = [&](const uint32_t* cs, const uint32_t* ce, uint32_t n_items, uint32_t total_span) -> uint32_t {
        if (n_items < 2u || total_span < par_min_region) return 0u;
        uint32_t k_tgt = total_span / PAR_TARGET_CHUNK_TOKS;
        if (k_tgt < 2u) k_tgt = 2u;
        if (k_tgt > PAR_MAX_CHUNKS_PER_FUNC) k_tgt = PAR_MAX_CHUNKS_PER_FUNC;
        if (k_tgt > n_items) k_tgt = n_items;
        uint32_t tgt_sz = (total_span + k_tgt - 1u) / k_tgt;
        uint32_t nc = 0;
        uint32_t i = 0;
        while (i < n_items && nc < PAR_MAX_CHUNKS_PER_FUNC) {
            uint32_t st = cs[i];
            uint32_t en = ce[i];
            if (nc + 1u == PAR_MAX_CHUNKS_PER_FUNC) {
                en = ce[n_items - 1u];
                c_starts[nc] = st;
                c_ends[nc]   = en;
                nc++;
                break;
            }
            i++;
            while (i < n_items && (en - st) < tgt_sz) {
                if (nc == 0u && i + 1u == n_items && (en - st) >= 256u) break;
                en = ce[i];
                i++;
            }
            c_starts[nc] = st;
            c_ends[nc]   = en;
            nc++;
        }
        return nc;
    };

    auto try_seq_block = [&](uint32_t blk_lb, uint32_t blk_rb, bool allow_ifchain) -> bool {
        uint32_t n_stmts = 0;
        uint32_t p = blk_lb + 1u;
        bool ok_walk = true;
        uint32_t big_if_s = 0, big_if_e = 0, big_if_len = 0;
        while (p < blk_rb && n_stmts < 1024u) {
            uint32_t st = p;
            uint8_t k0 = __ldg(kinds + st);
            bool starts_lbl = (st + 1u < blk_rb && k0 == TK_IDENT && __ldg(kinds + st + 1u) == TK_COLON);
            uint32_t q = st;
            while (q + 1u < blk_rb && __ldg(kinds + q) == TK_IDENT && __ldg(kinds + q + 1u) == TK_COLON) q += 2u;
            uint8_t k_after_lbl = (q < blk_rb) ? __ldg(kinds + q) : TK_EOF;
            bool mdecl = (q < blk_rb) && par_is_possible_decl_start(kinds, q, blk_rb);
            bool is_term = (k_after_lbl == TK_RETURN || k_after_lbl == TK_GOTO || k_after_lbl == TK_BREAK || k_after_lbl == TK_CONTINUE);
            if (!par_advance_stmt(kinds, match, p, blk_rb, 0) || p <= st) { ok_walk = false; break; }
            // Treat `x &= const_zero;` (Linux `ia32_frame &= ...` / `ia32_fxstate &= ...`) as a PAR_SEQ barrier
            // so it executes in the skeleton before snapshot_par_state!
            if (!mdecl && q + 1u < p && __ldg(kinds + q) == TK_IDENT && __ldg(kinds + q + 1u) == TK_AND_ASSIGN) {
                mdecl = true;
            }
            s_cs[n_stmts] = st;
            s_ce[n_stmts] = p;
            s_fl[n_stmts] = (mdecl ? 1u : 0u) | (is_term ? 2u : 0u) | (starts_lbl ? 4u : 0u);
            n_stmts++;
            if (allow_ifchain && !starts_lbl && k_after_lbl == TK_IF && (p - st) > big_if_len) {
                big_if_len = p - st;
                big_if_s   = st;
                big_if_e   = p;
            }
        }
        if (!ok_walk) return false;

        // Giant top-level `if (...) ... else if (...) ...` chain!
        if (allow_ifchain && big_if_len >= par_min_region && big_if_len * 2u >= fj.tok_len) {
            uint32_t n_arms = 0;
            uint32_t ip = big_if_s;
            bool ok_if = true;
            while (ip < big_if_e && __ldg(kinds + ip) == TK_IF && n_arms < 1024u) {
                uint32_t a_if = ip;
                ip++;
                if (ip >= big_if_e || __ldg(kinds + ip) != TK_LPAREN) { ok_if = false; break; }
                uint32_t rp = __ldg(match + ip);
                if (rp == UINT32_MAX || rp >= big_if_e) { ok_if = false; break; }
                ip = rp + 1u;
                if (!par_advance_stmt(kinds, match, ip, big_if_e, 0)) { ok_if = false; break; }
                uint32_t a_end = ip;
                s_if_cs[n_arms] = a_if;
                s_if_ce[n_arms] = a_end;
                n_arms++;
                if (ip < big_if_e && __ldg(kinds + ip) == TK_ELSE) {
                    if (ip + 1u < big_if_e && __ldg(kinds + ip + 1u) == TK_IF) {
                        ip++;
                        continue;
                    } else {
                        s_if_ce[n_arms - 1u] = big_if_e;
                        ip = big_if_e;
                        break;
                    }
                } else {
                    break;
                }
            }
            if (ok_if && n_arms >= 3u) {
                uint32_t nc = partition_items(s_if_cs, s_if_ce, n_arms, big_if_len);
                if (nc >= 2u) {
                    mode       = PAR_IFCHAIN;
                    split_lb   = blk_lb;
                    split_rb   = blk_rb;
                    seq_s      = big_if_s;
                    seq_e      = big_if_e;
                    num_chunks = nc;
                    return true;
                }
            }
        }

        // Giant contiguous non-declaration statement run (`PAR_SEQ`)!
        if (n_stmts >= 2u) {
            uint32_t best_r0 = 0, best_r1 = 0, best_rlen = 0;
            uint32_t cur_r0 = 0;
            for (uint32_t i = 0; i <= n_stmts; i++) {
                bool split_here = (i == n_stmts) || ((s_fl[i] & 1u) != 0);
                if (!split_here && i > cur_r0 && (s_fl[i - 1u] & 2u) && !(s_fl[i] & 4u)) {
                    split_here = true;
                }
                if (split_here) {
                    if (i > cur_r0 + 1u) {
                        uint32_t rlen = s_ce[i - 1u] - s_cs[cur_r0];
                        if (rlen > best_rlen) {
                            best_rlen = rlen;
                            best_r0   = cur_r0;
                            best_r1   = i;
                        }
                    }
                    cur_r0 = (i < n_stmts && (s_fl[i] & 1u)) ? (i + 1u) : i;
                }
            }
            if (best_rlen >= par_min_region && best_rlen * 3u >= fj.tok_len && (best_r1 - best_r0) >= 2u) {
                uint32_t m = best_r1 - best_r0;
                for (uint32_t i = 0; i < m; i++) {
                    s_cs[i] = s_cs[best_r0 + i];
                    s_ce[i] = s_ce[best_r0 + i];
                }
                uint32_t nc = partition_items(s_cs, s_ce, m, best_rlen);
                if (nc >= 2u) {
                    mode       = PAR_SEQ;
                    split_lb   = blk_lb;
                    split_rb   = blk_rb;
                    seq_s      = s_cs[0];
                    seq_e      = s_ce[m - 1u];
                    num_chunks = nc;
                    return true;
                }
            }
        }
        return false;
    };

    // Priority 1: Search for largest giant `switch (expr) { ... }` AND largest giant loop `{ ... }` body in ONE fast O(1)-jump scan!
    uint32_t best_sw_lb = 0, best_sw_rb = 0, best_sw_len = 0;
    uint32_t best_lp_lb = 0, best_lp_rb = 0, best_lp_len = 0;
    for (uint32_t p = bs + 1u; p < be; ) {
        uint8_t k = __ldg(kinds + p);
        if (k == TK_ASSIGN && p + 1u < be && __ldg(kinds + p + 1u) == TK_LBRACE) {
            uint32_t rb = __ldg(match + p + 1u);
            if (rb != UINT32_MAX && rb < be) { p = rb + 1u; continue; }
        }
        if (k == TK_SWITCH && p + 2u < be && __ldg(kinds + p + 1u) == TK_LPAREN) {
            uint32_t rp = __ldg(match + p + 1u);
            if (rp != UINT32_MAX && rp + 1u < be && __ldg(kinds + rp + 1u) == TK_LBRACE) {
                uint32_t lb = rp + 1u;
                uint32_t rb = __ldg(match + lb);
                if (rb != UINT32_MAX && rb < be) {
                    uint32_t sl = rb - lb;
                    if (sl > best_sw_len) {
                        best_sw_len = sl;
                        best_sw_lb  = lb;
                        best_sw_rb  = rb;
                        if (sl * 2u >= fj.tok_len) break;
                    }
                }
            }
            if (rp != UINT32_MAX && rp < be) { p = rp + 1u; continue; }
        }
        if ((k == TK_FOR || k == TK_WHILE) && p + 2u < be && __ldg(kinds + p + 1u) == TK_LPAREN) {
            uint32_t rp = __ldg(match + p + 1u);
            if (rp != UINT32_MAX && rp + 1u < be && __ldg(kinds + rp + 1u) == TK_LBRACE) {
                uint32_t lb = rp + 1u;
                uint32_t rb = __ldg(match + lb);
                if (rb != UINT32_MAX && rb < be) {
                    uint32_t ll = rb - lb;
                    if (ll > best_lp_len) {
                        best_lp_len = ll;
                        best_lp_lb  = lb;
                        best_lp_rb  = rb;
                    }
                }
            }
            if (rp != UINT32_MAX && rp < be) { p = rp + 1u; continue; }
        }
        if (k == TK_DO && p + 1u < be && __ldg(kinds + p + 1u) == TK_LBRACE) {
            uint32_t lb = p + 1u;
            uint32_t rb = __ldg(match + lb);
            if (rb != UINT32_MAX && rb < be) {
                uint32_t ll = rb - lb;
                if (ll > best_lp_len) {
                    best_lp_len = ll;
                    best_lp_lb  = lb;
                    best_lp_rb  = rb;
                }
            }
        }
        if (k == TK_LPAREN || k == TK_LBRACK) {
            uint32_t m = __ldg(match + p);
            if (m != UINT32_MAX && m < be) { p = m + 1u; continue; }
        }
        p++;
    }

    if (best_sw_len >= par_min_region && best_sw_len * 2u >= fj.tok_len) {
        uint32_t n_arms = 0;
        uint32_t p = best_sw_lb + 1u;
        bool prev_was_case_colon = false;
        while (p < best_sw_rb) {
            uint8_t k = __ldg(kinds + p);
            if (k == TK_LBRACE || k == TK_LPAREN || k == TK_LBRACK) {
                uint32_t m = __ldg(match + p);
                if (m == UINT32_MAX || m >= best_sw_rb) { n_arms = 0; break; }
                p = m + 1u;
                prev_was_case_colon = false;
                continue;
            }
            if (k == TK_CASE || k == TK_DEFAULT) {
                if (!prev_was_case_colon && n_arms < 1024u) {
                    s_cs[n_arms++] = p;
                }
                p++;
                while (p < best_sw_rb) {
                    uint8_t ck = __ldg(kinds + p);
                    if (ck == TK_LPAREN || ck == TK_LBRACK) {
                        uint32_t m = __ldg(match + p);
                        if (m == UINT32_MAX || m >= best_sw_rb) { p = best_sw_rb; break; }
                        p = m + 1u; continue;
                    }
                    if (ck == TK_COLON) { p++; break; }
                    p++;
                }
                prev_was_case_colon = true;
                continue;
            }
            prev_was_case_colon = false;
            p++;
        }
        if (n_arms >= 2u) {
            for (uint32_t i = 0; i < n_arms; i++) {
                s_ce[i] = (i + 1u < n_arms) ? s_cs[i + 1u] : best_sw_rb;
            }
            uint32_t span = best_sw_rb - s_cs[0];
            uint32_t nc = partition_items(s_cs, s_ce, n_arms, span);
            if (nc >= 2u) {
                mode       = PAR_SWITCH;
                split_lb   = best_sw_lb;
                split_rb   = best_sw_rb;
                seq_s      = s_cs[0];
                seq_e      = best_sw_rb;
                num_chunks = nc;
            }
        }
    }

    // Priority 2 (PAR_IFCHAIN) & Priority 3 (top-level PAR_SEQ)
    if (mode == PAR_NONE) {
        try_seq_block(bs, be, true);
    }
    // Priority 4 (giant loop `{ ... }` body PAR_SEQ or PAR_IFCHAIN, e.g. blake2s_compress_generic, KeccakF1600Step!)
    if (mode == PAR_NONE && best_lp_len >= par_min_region && best_lp_len * 2u >= fj.tok_len) {
        try_seq_block(best_lp_lb, best_lp_rb, true);
    }

    // Priority 5: Iteratively peel single dominant inner `{ ... }` block (up to 4 levels deep!)
    // Splits `xbr_filter` (for -> for -> if/else if) and `planarCopyWrapper` (for -> else -> if -> if/else if)!
    if (mode == PAR_NONE) {
        uint32_t cur_lb = bs, cur_rb = be;
        for (int peel = 0; peel < 4 && mode == PAR_NONE; peel++) {
            uint32_t sub_lb = 0, sub_rb = 0, sub_len = 0;
            uint32_t p = cur_lb + 1u;
            while (p < cur_rb) {
                uint8_t k = __ldg(kinds + p);
                if (k == TK_ASSIGN && p + 1u < cur_rb && __ldg(kinds + p + 1u) == TK_LBRACE) {
                    uint32_t m = __ldg(match + p + 1u);
                    if (m != UINT32_MAX && m < cur_rb) { p = m + 1u; continue; }
                }
                if (k == TK_LPAREN || k == TK_LBRACK) {
                    uint32_t m = __ldg(match + p);
                    if (m != UINT32_MAX && m < cur_rb) { p = m + 1u; continue; }
                }
                if (k == TK_LBRACE) {
                    uint32_t m = __ldg(match + p);
                    if (m != UINT32_MAX && m < cur_rb) {
                        uint32_t sl = m - p;
                        if (sl > sub_len) { sub_len = sl; sub_lb = p; sub_rb = m; }
                        p = m + 1u;
                        continue;
                    }
                }
                p++;
            }
            if (sub_len < par_min_region || sub_len * 2u < fj.tok_len) break;
            if (try_seq_block(sub_lb, sub_rb, true)) break;
            cur_lb = sub_lb; cur_rb = sub_rb;
        }
    }

    if (mode == PAR_NONE || num_chunks < 2u) {
        if (fj.tok_len >= 1200u && d_solo_ids && d_solo_toks) {
            uint32_t si = atomicAdd(&d_par_ctrl[7], 1u);
            if (si < SOLO_MAX_ITEMS) {
                d_solo_ids[si]  = jid;
                d_solo_toks[si] = fj.tok_len;
                d_job_par_id[jid] = 0xFFFFFFFEu;
            }
        }
        return;
    }

    uint32_t pfid = atomicAdd(&d_par_ctrl[0], 1u);
    if (pfid >= PAR_MAX_FUNCS) return;
    if (d_par_toks) d_par_toks[pfid] = fj.tok_len;
    uint32_t cbase = atomicAdd(&d_par_ctrl[1], num_chunks);
    if (cbase + num_chunks > max_par_chunks) {
        ParFuncDesc& pd = d_par_funcs[pfid];
        pd.jid = jid; pd.mode = PAR_NONE; pd.num_chunks = 0; pd.chunk_base = 0; pd.skel_ok = 0;
        d_job_par_id[jid] = pfid;
        return;
    }

    if (mode == PAR_SWITCH) atomicAdd(&d_par_ctrl[2], 1u);
    else if (mode == PAR_IFCHAIN) atomicAdd(&d_par_ctrl[3], 1u);
    else atomicAdd(&d_par_ctrl[4], 1u);

    ParFuncDesc& pd = d_par_funcs[pfid];
    pd.jid          = jid;
    pd.mode         = mode;
    pd.has_outer_loop = 0;
    pd.has_const_local = 0;
    pd.split_lbrace = split_lb;
    pd.split_rbrace = split_rb;
    pd.seq_start_tok = seq_s;
    pd.seq_end_tok   = seq_e;
    pd.num_chunks   = num_chunks;
    pd.chunk_base   = cbase;
    pd.skel_ok      = 0;
    for (uint32_t c = 0; c < num_chunks; c++) {
        pd.chunk_start[c] = c_starts[c];
        pd.chunk_end[c]   = c_ends[c];
        uint32_t cid = cbase + c;
        ParChunkResult& cr = d_par_chunks[cid];
        cr.par_fid    = pfid;
        cr.chunk_idx  = c;
        cr.tok_start  = c_starts[c];
        cr.tok_end    = c_ends[c];
        cr.ir_off     = 0;
        cr.ir_len     = 0;
        cr.abort_flag = 0;
        cr.err_code   = 0;
    }
    d_job_par_id[jid] = pfid;
}

// ============================================================
// 128-Thread-Per-Function Parallel IR Stitcher for Split Functions (< 0.15ms!)
// ============================================================
__global__ void k_par_stitch(
    const char* __restrict__ d_src,
    const TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_jobs,
    IrOp* __restrict__ d_ir_arena,
    uint32_t* __restrict__ d_ir_bump,
    uint32_t ir_arena_cap,
    IrFuncMeta* __restrict__ d_meta,
    const ParFuncDesc* __restrict__ d_par_funcs,
    uint32_t n_par_funcs,
    const ParChunkResult* __restrict__ d_par_chunks,
    uint32_t* __restrict__ d_fallback_jids,
    uint32_t* __restrict__ d_fallback_cnt,
    uint32_t* __restrict__ d_ir_facts = nullptr)   // F: one word per op of the IR arena, or null
{
    uint32_t pfid = blockIdx.x;
    if (pfid >= n_par_funcs) return;
    uint32_t tid = threadIdx.x;
    const ParFuncDesc& pd = d_par_funcs[pfid];
    uint32_t jid = pd.jid;

    __shared__ uint32_t s_ok;
    __shared__ uint32_t s_chunk_base[PAR_MAX_CHUNKS_PER_FUNC];
    __shared__ uint8_t  s_chunk_drop[PAR_MAX_CHUNKS_PER_FUNC];
    __shared__ uint32_t s_j_after_body;
    __shared__ uint32_t s_disp_pos;
    __shared__ uint32_t s_suffix_base;
    __shared__ uint32_t s_suffix_len;
    __shared__ uint32_t s_final_len;
    __shared__ int32_t  s_suffix_delta;
    __shared__ int32_t  s_max_frame;
    __shared__ uint32_t s_final_ir_off;
    __shared__ int32_t  s_final_default_pos;
    __shared__ uint32_t s_def_w;      // -fprofile-use: weight of `default`
    __shared__ uint32_t s_sw_bsearch;   // number of cases when the dispatch is a binary search, else 0
    __shared__ uint32_t s_sw_tab_range; // number of entries when the dispatch is a jump table, else 0
    __shared__ int64_t  s_sw_tab_min;   // ... and the case value of entry 0

    if (tid == 0) {
        s_ok = 0u;
        s_sw_bsearch = 0u;
        s_sw_tab_range = 0u; s_sw_tab_min = 0;
        if (!pd.skel_ok) {
            // Skeleton never hit split point (e.g. constant switch or dead branch):
            // If skeleton compiled cleanly, d_meta[jid] already holds the complete valid IR!
            if (d_jobs[jid].error_code != 0) {
                uint32_t fi = atomicAdd(d_fallback_cnt, 1u);
                if (fi < PAR_MAX_FUNCS) d_fallback_jids[fi] = jid;
            }
        } else {
            bool all_ok = true;
            uint32_t cur_pos = pd.hole_ir_pos;
            int32_t max_fr = pd.skel_frame_used;
            int32_t def_pos = -1;
            uint32_t def_w = 0u;
            uint32_t disp_ops = 0;
            uint32_t sw_total_cases = 0u;
            bool sw_all_i32 = true;
            int64_t sw_min = INT64_MAX, sw_max = INT64_MIN;

            bool prev_dead = false;
            for (uint32_t c = 0; c < pd.num_chunks; c++) {
                const ParChunkResult& cr = d_par_chunks[pd.chunk_base + c];
                if (cr.abort_flag != 0u || cr.err_code != 0) { all_ok = false; break; }
                bool has_top_lbl = false;
                for (uint32_t li = 0; li < cr.num_labels; li++) {
                    if (cr.labels[li].inline_id == 0u) { has_top_lbl = true; break; }
                }
                bool drop = (pd.mode == PAR_SEQ && prev_dead && !has_top_lbl);
                s_chunk_drop[c] = drop ? 1u : 0u;
                s_chunk_base[c] = cur_pos;
                if (drop) continue;
                if (pd.mode == PAR_SWITCH) {
                    if (cr.default_pos >= 0) { def_pos = (int32_t)(cur_pos + (uint32_t)cr.default_pos); def_w = cr.default_w; }
                    for (uint32_t i = 0; i < cr.num_cases; i++) {
                        int64_t v = cr.cases[i].val;
                        disp_ops += (v >= -2147483648LL && v <= 2147483647LL) ? 2u : 3u;
                        if (!(v >= -2147483648LL && v <= 2147483647LL)) sw_all_i32 = false;
                        if (v < sw_min) sw_min = v;
                        if (v > sw_max) sw_max = v;
                    }
                    sw_total_cases += cr.num_cases;
                }
                cur_pos += cr.ir_len;
                if (cr.frame_used > max_fr) max_fr = cr.frame_used;
                if (pd.mode == PAR_SEQ) prev_dead = (cr.ended_dead != 0u);
            }

            if (all_ok) {
                uint32_t after_chunks = cur_pos;
                if (pd.mode == PAR_SWITCH) {
                    s_j_after_body = after_chunks;
                    s_disp_pos     = after_chunks + 1u;
                    uint32_t total_disp = 1u + disp_ops + (def_pos >= 0 ? 1u : 0u);
                    if (sw_all_i32 && sw_total_cases >= 8u && (d_envs[d_jobs[jid].tu_id].compile_flags & CF_INLINE_SMALL)) {
                        // Binary search: at most 3 ops per case, plus N scratch slots at the end for sorting.
                        s_sw_bsearch = sw_total_cases;
                        total_disp = 1u + 4u * sw_total_cases + 3u;
                    }
                    // Dense case values: a jump table instead (same rule as gen_switch; see IR_JTAB).
                    // Area: the load, sub / cmp / ja, the dispatch, the entries, a closing jump, and the
                    // N scratch slots the sorted case list needs while the table is written.
                    const uint32_t sw_cf = d_envs[d_jobs[jid].tu_id].compile_flags;
                    if (sw_all_i32 && (sw_cf & CF_INLINE_SMALL) && cf_jump_tables(sw_cf)) {
                        const uint64_t range = (uint64_t)(sw_max - sw_min) + 1ull;
                        if (sw_jtab_dense(d_envs[d_jobs[jid].tu_id].tgt, sw_total_cases, range)) {
                            s_sw_bsearch = sw_total_cases;
                            s_sw_tab_range = (uint32_t)range; s_sw_tab_min = sw_min;
                            total_disp = 1u + 5u + (uint32_t)range + sw_total_cases;
                        }
                    }
                    s_suffix_base  = s_disp_pos + total_disp;
                } else {
                    s_j_after_body = UINT32_MAX;
                    s_disp_pos     = UINT32_MAX;
                    s_suffix_base  = after_chunks;
                }
                s_suffix_len        = (pd.skel_ir_len >= pd.suffix_skel_pos) ? (pd.skel_ir_len - pd.suffix_skel_pos) : 0u;
                s_final_len         = s_suffix_base + s_suffix_len;
                s_suffix_delta      = (int32_t)s_suffix_base - (int32_t)pd.suffix_skel_pos;
                s_max_frame         = max_fr;
                s_final_default_pos = def_pos;
                s_def_w             = def_w;

                uint32_t foff = atomicAdd(d_ir_bump, s_final_len + O2V_ROOM);
                if (foff + s_final_len + O2V_ROOM <= ir_arena_cap) {
                    s_final_ir_off = foff;
                    s_ok = 1u;
                } else {
                    all_ok = false;
                }
            }

            if (!all_ok) {
                uint32_t fi = atomicAdd(d_fallback_cnt, 1u);
                if (fi < PAR_MAX_FUNCS) d_fallback_jids[fi] = jid;
            }
        }
    }
    __syncthreads();
    if (!s_ok) return;

    const IrOp* skel_ops = d_ir_arena + pd.skel_ir_off;
    IrOp* dst = d_ir_arena + s_final_ir_off;
    // F: the fact words travel with the ops; what thread 0 writes below (the dispatch) has none
    const uint32_t* fx_skel = d_ir_facts ? d_ir_facts + pd.skel_ir_off : nullptr;
    uint32_t* fx_dst = d_ir_facts ? d_ir_facts + s_final_ir_off : nullptr;
    if (fx_dst && s_j_after_body != UINT32_MAX)
        for (uint32_t i = s_j_after_body + tid; i < s_suffix_base; i += blockDim.x) fx_dst[i] = 0u;

    // 1. Copy PREFIX [0 .. hole_ir_pos) with suffix branch shifting
    for (uint32_t i = tid; i < pd.hole_ir_pos; i += blockDim.x) {
        IrOp o = skel_ops[i];
        if ((o.op == IR_JMP || o.op == IR_JCC) && o.imm != UINT32_MAX && o.imm >= pd.suffix_skel_pos) {
            o.imm = (uint64_t)((int64_t)o.imm + (int64_t)s_suffix_delta);
        }
        dst[i] = o;
        if (fx_dst) fx_dst[i] = fx_skel[i];
    }

    // 2. Copy SUFFIX [suffix_skel_pos .. skel_ir_len) with suffix branch shifting
    for (uint32_t i = tid; i < s_suffix_len; i += blockDim.x) {
        IrOp o = skel_ops[pd.suffix_skel_pos + i];
        if ((o.op == IR_JMP || o.op == IR_JCC) && o.imm != UINT32_MAX && o.imm >= pd.suffix_skel_pos) {
            o.imm = (uint64_t)((int64_t)o.imm + (int64_t)s_suffix_delta);
        }
        dst[s_suffix_base + i] = o;
        if (fx_dst) fx_dst[s_suffix_base + i] = fx_skel[pd.suffix_skel_pos + i];
    }

    // 3. Copy all K chunk IR arrays with chunk-base branch shifting
    for (uint32_t c = 0; c < pd.num_chunks; c++) {
        if (s_chunk_drop[c]) continue;
        const ParChunkResult& cr = d_par_chunks[pd.chunk_base + c];
        const IrOp* c_ops = d_ir_arena + cr.ir_off;
        uint32_t cbase = s_chunk_base[c];
        for (uint32_t i = tid; i < cr.ir_len; i += blockDim.x) {
            IrOp o = c_ops[i];
            if ((o.op == IR_JMP || o.op == IR_JCC) && o.imm != UINT32_MAX) {
                o.imm += (uint64_t)cbase;
            }
            dst[cbase + i] = o;
            if (fx_dst) fx_dst[cbase + i] = d_ir_facts[cr.ir_off + i];
        }
    }
    __syncthreads();

    // 4. Thread 0 emits switch dispatch, patches frame / break / exit / cont / ret / unified gotos!
    if (tid == 0) {
        auto shift_skel = [&](uint32_t pos) -> uint32_t {
            if (pos == UINT32_MAX) return UINT32_MAX;
            return (pos >= pd.suffix_skel_pos) ? (uint32_t)((int32_t)pos + s_suffix_delta) : pos;
        };

        // Patch prologue stack frame size (16-byte aligned!)
        uint32_t aligned_fr = ((uint32_t)s_max_frame + 15u) & ~15u;
        dst[pd.frame_imm_at].imm = aligned_fr;

        // Emit switch dispatch chain (if PAR_SWITCH)
        if (pd.mode == PAR_SWITCH) {
            dst[s_j_after_body] = {IR_JMP, 0, 0, 0, 0, s_suffix_base};
            dst[pd.sw_j_disp].imm = s_disp_pos;
            uint32_t wp = s_disp_pos;
            dst[wp++] = {IR_MOV_RM64, RAX, RBP, 0, 0, (uint64_t)(int64_t)pd.sw_expr_slot};
            if (s_sw_bsearch) {
                // Gather (value, target) into the last N slots of the dispatch area, sort, emit a search tree.
                const uint32_t N = s_sw_bsearch;
                IrOp* rec = dst + (s_suffix_base - N);
                uint32_t nr = 0u;
                for (uint32_t c = 0; c < pd.num_chunks; c++) {
                    const ParChunkResult& cr = d_par_chunks[pd.chunk_base + c];
                    uint32_t cbase = s_chunk_base[c];
                    for (uint32_t i = 0; i < cr.num_cases && nr < N; i++) {
                        rec[nr++] = {IR_NOP, 0, (uint8_t)cr.cases[i].w, 0, cbase + cr.cases[i].target_pos, (uint64_t)cr.cases[i].val};
                    }
                }
                for (uint32_t gap = nr >> 1; gap > 0u; gap >>= 1) {
                    for (uint32_t i = gap; i < nr; i++) {
                        IrOp t = rec[i];
                        uint32_t j = i;
                        while (j >= gap && (int64_t)rec[j - gap].imm > (int64_t)t.imm) { rec[j] = rec[j - gap]; j -= gap; }
                        rec[j] = t;
                    }
                }
                const uint32_t miss = (s_final_default_pos >= 0) ? (uint32_t)s_final_default_pos : s_suffix_base;
                uint32_t st_lo[16], st_hi[16], st_patch[16];
                int sp = 1;
                st_lo[0] = 0u; st_hi[0] = nr; st_patch[0] = UINT32_MAX;
                if (s_sw_tab_range) {
                    sp = 0;   // no search tree
                    dst[wp++] = (s_sw_tab_min != 0) ? IrOp{IR_SUB_RI64, RAX, 0, 0, 0, (uint64_t)s_sw_tab_min}
                                                    : IrOp{IR_NOP, 0, 0, 0, 0, 0};
                    dst[wp++] = {IR_CMP_RI64, RAX, 0, 0, 0, (uint64_t)(s_sw_tab_range - 1u)};
                    dst[wp++] = {IR_JCC, CC_A, 0, 0, 0, (uint64_t)miss};
                    dst[wp++] = {IR_JTAB, RAX, RCX, 0, 0, 0};
                    uint32_t ci = 0u;
                    for (uint32_t k = 0; k < s_sw_tab_range; k++) {
                        const int64_t v = s_sw_tab_min + (int64_t)k;
                        while (ci < nr && (int64_t)rec[ci].imm < v) ci++;
                        const bool hit = ci < nr && (int64_t)rec[ci].imm == v;
                        const uint32_t tgt = hit ? rec[ci].aux : miss;
                        dst[wp++] = {IR_JCC, (uint8_t)IR_CC_JTAB, hit ? rec[ci].r2 : (uint8_t)s_def_w, 0, k, (uint64_t)tgt};
                    }
                    dst[wp++] = {IR_JMP, 0, 0, 0, 0, (uint64_t)miss};   // never taken; ends the table
                }
                while (sp > 0) {
                    sp--;
                    uint32_t lo = st_lo[sp], hi = st_hi[sp];
                    if (st_patch[sp] != UINT32_MAX) dst[st_patch[sp]].imm = wp;
                    while (hi - lo > 4u && sp < 15) {
                        uint32_t mid = (lo + hi) >> 1;
                        dst[wp++] = {IR_CMP_RI64, RAX, 0, 0, 0, rec[mid].imm};
                        dst[wp++] = {IR_JCC, CC_E, 0, 0, 0, (uint64_t)rec[mid].aux};
                        st_lo[sp] = lo; st_hi[sp] = mid; st_patch[sp] = wp; sp++;
                        dst[wp++] = {IR_JCC, CC_L, 0, 0, 0, 0};
                        lo = mid + 1u;
                    }
                    for (uint32_t i = lo; i < hi; i++) {
                        dst[wp++] = {IR_CMP_RI64, RAX, 0, 0, 0, rec[i].imm};
                        dst[wp++] = {IR_JCC, CC_E, 0, 0, 0, (uint64_t)rec[i].aux};
                    }
                    dst[wp++] = {IR_JMP, 0, 0, 0, 0, (uint64_t)miss};
                }
                while (wp < s_suffix_base) dst[wp++] = {IR_NOP, 0, 0, 0, 0, 0};
            } else {
            for (uint32_t c = 0; c < pd.num_chunks; c++) {
                const ParChunkResult& cr = d_par_chunks[pd.chunk_base + c];
                uint32_t cbase = s_chunk_base[c];
                for (uint32_t i = 0; i < cr.num_cases; i++) {
                    int64_t val = cr.cases[i].val;
                    uint32_t tgt = cbase + cr.cases[i].target_pos;
                    if (val >= -2147483648LL && val <= 2147483647LL) {
                        dst[wp++] = {IR_CMP_RI64, RAX, 0, 0, 0, (uint64_t)val};
                    } else {
                        dst[wp++] = {IR_MOV_RI64, RCX, 0, 0, 0, (uint64_t)val};
                        dst[wp++] = {IR_CMP_RR64, RAX, RCX, 0, 0, 0};
                    }
                    dst[wp++] = {IR_JCC, CC_E, 0, 0, 0, tgt};
                }
            }
            if (s_final_default_pos >= 0) {
                dst[wp++] = {IR_JMP, 0, 0, 0, 0, (uint64_t)(uint32_t)s_final_default_pos};
            }
            }
        }

        uint32_t final_epi_pos  = shift_skel(pd.skel_epi_pos);
        uint32_t final_cont_pos = shift_skel(pd.skel_cont_pos);
        uint32_t final_brk_pos  = (pd.mode != PAR_SWITCH && pd.has_outer_loop)
                                  ? shift_skel(pd.skel_brk_pos) : s_suffix_base;

        for (uint32_t c = 0; c < pd.num_chunks; c++) {
            if (s_chunk_drop[c]) continue;
            const ParChunkResult& cr = d_par_chunks[pd.chunk_base + c];
            uint32_t cbase = s_chunk_base[c];
            if (final_brk_pos != UINT32_MAX) {
                for (uint32_t i = 0; i < cr.num_breaks; i++) dst[cbase + cr.break_patches[i]].imm = final_brk_pos;
            }
            for (uint32_t i = 0; i < cr.num_exits; i++)  dst[cbase + cr.exit_patches[i]].imm  = s_suffix_base;
            if (final_cont_pos != UINT32_MAX) {
                for (uint32_t i = 0; i < cr.num_conts; i++) dst[cbase + cr.cont_patches[i]].imm = final_cont_pos;
            }
            for (uint32_t i = 0; i < cr.num_rets; i++) dst[cbase + cr.ret_patches[i]].imm = final_epi_pos;
        }

        // Unified Goto Resolution (skeleton unresolved gotos + all chunk unresolved gotos!)
        const TuEnv& env = d_envs[d_jobs[jid].tu_id];
        auto find_lbl = [&](const GotoPatch& gp) -> uint32_t {
            const char* gstr = tu_str_ptr(env, d_src, gp.off);
            for (uint32_t l = 0; l < pd.skel_num_labels; l++) {
                const LabelRec& lr = pd.skel_labels[l];
                if (lr.inline_id == gp.inline_id && lr.hash == gp.hash && lr.len == gp.len &&
                    dev_streq(tu_str_ptr(env, d_src, lr.off), lr.len, gstr, gp.len)) {
                    return shift_skel(lr.code_pos);
                }
            }
            for (uint32_t c = 0; c < pd.num_chunks; c++) {
                if (s_chunk_drop[c]) continue;
                const ParChunkResult& cr = d_par_chunks[pd.chunk_base + c];
                uint32_t cbase = s_chunk_base[c];
                for (uint32_t l = 0; l < cr.num_labels; l++) {
                    const LabelRec& lr = cr.labels[l];
                    if (lr.inline_id == gp.inline_id && lr.hash == gp.hash && lr.len == gp.len &&
                        dev_streq(tu_str_ptr(env, d_src, lr.off), lr.len, gstr, gp.len)) {
                        return cbase + lr.code_pos;
                    }
                }
            }
            return UINT32_MAX;
        };

        bool lost = false;   // a label that is not there, or one of a block (`__label__`) around the parts: compile it in one piece
        for (uint32_t g = 0; g < pd.skel_num_gotos; g++) {
            uint32_t tgt = find_lbl(pd.skel_gotos[g]);
            if (tgt != UINT32_MAX) dst[shift_skel(pd.skel_gotos[g].jmp_disp_at)].imm = tgt;
            else lost = true;
        }
        for (uint32_t c = 0; c < pd.num_chunks; c++) {
            if (s_chunk_drop[c]) continue;
            const ParChunkResult& cr = d_par_chunks[pd.chunk_base + c];
            uint32_t cbase = s_chunk_base[c];
            for (uint32_t g = 0; g < cr.num_gotos; g++) {
                uint32_t tgt = find_lbl(cr.gotos[g]);
                if (tgt != UINT32_MAX) dst[cbase + cr.gotos[g].jmp_disp_at].imm = tgt;
                else lost = true;
            }
        }

        if (lost) {
            uint32_t fi = atomicAdd(d_fallback_cnt, 1u);
            if (fi < PAR_MAX_FUNCS) { d_fallback_jids[fi] = jid; return; }
        }
        d_meta[jid] = {s_final_ir_off, s_final_len, 0, 0};
        d_jobs[jid].error_code = 0;
    }
}

// ============================================================
// 256-Thread-Per-Array GPU-Parallel Deferred Local Static Array Initializer!
// Crushes FFmpeg xbmdec.c:get_nibble & xpmdec.c:hex_char_to_number (75K toks: 98ms -> <0.3ms!)
// ============================================================
__device__ __noinline__ bool par_static_eval_int(
    const TokenStreamSoA& cts, const TuEnv& env, const char* wave_src,
    uint32_t s, uint32_t e, int64_t& out_val)
{
    int64_t vst[24];
    uint8_t ust[24];
    uint8_t ost[24];
    vst[0] = 0; ust[0] = 0; ost[0] = 0;
    int vsp = 0, osp = 0;
    bool expect_val = true;
    auto op_prec = [](uint8_t op) -> int {
        if (op >= 200u) return 11;
        switch (op) {
            case TK_STAR: case TK_SLASH: case TK_PERCENT: return 10;
            case TK_PLUS: case TK_MINUS:                  return 9;
            case TK_SHL:  case TK_SHR:                    return 8;
            case TK_LT: case TK_LE: case TK_GT: case TK_GE: return 7;
            case TK_EQ: case TK_NE:                       return 6;
            case TK_AMP:                                  return 5;
            case TK_CARET:                                return 4;
            case TK_PIPE:                                 return 3;
            case TK_LAND:                                 return 2;
            case TK_LOR:                                  return 1;
            default: return 0;
        }
    };
    auto apply_top = [&]() -> bool {
        uint8_t op = ost[--osp];
        if (op >= 200u) {
            if (vsp < 1) return false;
            if (op == 201u) vst[vsp - 1] = -vst[vsp - 1];
            else if (op == 202u) vst[vsp - 1] = ~vst[vsp - 1];
            else if (op == 203u) { vst[vsp - 1] = (vst[vsp - 1] == 0) ? 1 : 0; ust[vsp - 1] = 0; }
            return true;
        }
        if (vsp < 2) return false;
        int64_t r = vst[--vsp]; uint8_t ru = ust[vsp];
        int64_t l = vst[vsp - 1]; uint8_t lu = ust[vsp - 1];
        uint8_t cu = lu | ru;
        int64_t res = 0; uint8_t res_u = cu;
        switch (op) {
            case TK_PLUS:    res = l + r; break;
            case TK_MINUS:   res = l - r; break;
            case TK_STAR:    res = l * r; break;
            case TK_SLASH:   if (r == 0) return false; res = cu ? (int64_t)((uint64_t)l / (uint64_t)r) : (l / r); break;
            case TK_PERCENT: if (r == 0) return false; res = cu ? (int64_t)((uint64_t)l % (uint64_t)r) : (l % r); break;
            case TK_SHL:     res = (int64_t)((uint64_t)l << ((uint64_t)r & 63u)); res_u = lu; break;
            case TK_SHR:     res = lu ? (int64_t)((uint64_t)l >> ((uint64_t)r & 63u)) : (l >> ((uint64_t)r & 63u)); res_u = lu; break;
            case TK_AMP:     res = l & r; break;
            case TK_CARET:   res = l ^ r; break;
            case TK_PIPE:    res = l | r; break;
            case TK_EQ:      res = (l == r) ? 1 : 0; res_u = 0; break;
            case TK_NE:      res = (l != r) ? 1 : 0; res_u = 0; break;
            case TK_LT:      res = (cu ? ((uint64_t)l <  (uint64_t)r) : (l <  r)) ? 1 : 0; res_u = 0; break;
            case TK_LE:      res = (cu ? ((uint64_t)l <= (uint64_t)r) : (l <= r)) ? 1 : 0; res_u = 0; break;
            case TK_GT:      res = (cu ? ((uint64_t)l >  (uint64_t)r) : (l >  r)) ? 1 : 0; res_u = 0; break;
            case TK_GE:      res = (cu ? ((uint64_t)l >= (uint64_t)r) : (l >= r)) ? 1 : 0; res_u = 0; break;
            case TK_LAND:    res = (l != 0 && r != 0) ? 1 : 0; res_u = 0; break;
            case TK_LOR:     res = (l != 0 || r != 0) ? 1 : 0; res_u = 0; break;
            default: return false;
        }
        vst[vsp - 1] = res;
        ust[vsp - 1] = res_u;
        return true;
    };
    for (uint32_t p = s; p < e; p++) {
        uint8_t k = __ldg(cts.d_kind + p);
        if (expect_val) {
            if (k == TK_INT) {
                if (vsp >= 24) return false;
                vst[vsp] = (int64_t)__ldg(cts.d_val + p);
                ust[vsp] = (__ldg(cts.d_flags + p) & TF_UNSIGNED) ? 1u : 0u;
                vsp++; expect_val = false;
            } else if (k == TK_CHAR) {
                if (vsp >= 24) return false;
                vst[vsp] = (int64_t)__ldg(cts.d_val + p);
                ust[vsp] = 0u;
                vsp++; expect_val = false;
            } else if (k == TK_LPAREN) {
                if (osp >= 24) return false;
                ost[osp++] = 0u;
            } else if (k == TK_PLUS || k == TK_MINUS || k == TK_TILDE || k == TK_BANG) {
                if (osp >= 24) return false;
                ost[osp++] = (k == TK_PLUS) ? 200u : (k == TK_MINUS) ? 201u : (k == TK_TILDE) ? 202u : 203u;
            } else if (k == TK_IDENT) {
                uint64_t h = __ldg(cts.d_val + p);
                int32_t sid = tu_find_sym_ro(env, wave_src, env.sym_hash, h, cts.d_src + __ldg(cts.d_off + p), __ldg(cts.d_len + p));
                if (sid >= 0 && env.syms[sid].kind == SYM_ENUMVAL) {
                    if (vsp >= 24) return false;
                    vst[vsp] = env.syms[sid].val; ust[vsp] = 0u;
                    vsp++; expect_val = false;
                } else return false;
            } else return false;
        } else {
            if (k == TK_RPAREN) {
                while (osp > 0 && ost[osp - 1] != 0u) { if (!apply_top()) return false; }
                if (osp == 0) return false;
                osp--;
            } else {
                int pr = op_prec(k);
                if (pr <= 0) return false;
                while (osp > 0 && ost[osp - 1] != 0u && op_prec(ost[osp - 1]) >= pr) {
                    if (!apply_top()) return false;
                }
                if (osp >= 24) return false;
                ost[osp++] = k; expect_val = true;
            }
        }
    }
    if (expect_val) return false;
    while (osp > 0) { if (ost[osp - 1] == 0u || !apply_top()) return false; }
    if (vsp != 1) return false;
    out_val = vst[0];
    return true;
}

__global__ void k_par_local_static_init(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    TuEnv* __restrict__ d_envs,
    const DeferredLocalStaticInit* __restrict__ d_items,
    uint32_t n_items)
{
    uint32_t bi = blockIdx.x;
    if (bi >= n_items) return;
    uint32_t tid = threadIdx.x;

    __shared__ uint32_t s_es[2048];
    __shared__ uint32_t s_ee[2048];
    __shared__ uint32_t s_vs[2048];
    __shared__ int32_t  s_idx[2048];
    __shared__ uint32_t s_seen[128]; // 4096-bit duplicate-index guard for designated inits
    __shared__ uint32_t s_nelems;
    __shared__ uint32_t s_fallback;
    __shared__ uint32_t s_has_desig;

    const DeferredLocalStaticInit it = d_items[bi];
    TuEnv& env = d_envs[it.tu_id];
    const TokenStreamSoA& cts = (it.in_pch && pch_ts.d_kind) ? pch_ts : ts;
    const uint8_t*  kinds = cts.d_kind;
    const uint32_t* dm    = cts.d_match;
    const TypeRec& at = env.types[it.decl_tid];
    const TypeRec& et = env.types[at.base];
    bool is_fp   = (et.kind == TY_F32 || et.kind == TY_F64);
    bool is_bool = (et.kind == TY_BOOL);
    uint32_t esz = et.size;
    uint32_t rb  = it.rb_pos;

    if (tid == 0u) {
        s_nelems    = 0u;
        s_fallback  = 0u;
        s_has_desig = 0u;
        uint32_t p = it.brace_pos + 1u;
        while (p < rb) {
            uint8_t k = __ldg(kinds + p);
            if (k == TK_DOT || k == TK_LBRACE) { s_fallback = 1u; break; }
            if (k == TK_LBRACK) s_has_desig = 1u;
            if (s_nelems >= 2048u) { s_fallback = 1u; break; }
            uint32_t es = p;
            int pd = 0, bd = 0, sd = 0;
            while (p < rb) {
                uint8_t vk = __ldg(kinds + p);
                if (vk == TK_LPAREN || vk == TK_LBRACE || vk == TK_LBRACK) {
                    uint32_t m = __ldg(dm + p);
                    if (m != UINT32_MAX && m < rb) { p = m + 1u; continue; }
                    if (vk == TK_LPAREN) pd++; else if (vk == TK_LBRACE) bd++; else sd++;
                } else if (vk == TK_RPAREN) pd--;
                else if (vk == TK_RBRACE) bd--;
                else if (vk == TK_RBRACK) sd--;
                else if (vk == TK_COMMA && pd == 0 && bd == 0 && sd == 0) break;
                p++;
            }
            if (p > es) {
                s_es[s_nelems] = es;
                s_ee[s_nelems] = p;
                s_nelems++;
            }
            if (p < rb && __ldg(kinds + p) == TK_COMMA) p++;
        }
    }
    if (tid < 128u) s_seen[tid] = 0u;
    __syncthreads();

    if (!s_fallback) {
        // Phase 2a: Parse optional `[idx] =` designators in parallel across all 256 threads!
        for (uint32_t i = tid; i < s_nelems; i += blockDim.x) {
            uint32_t es = s_es[i], ee = s_ee[i];
            if (__ldg(kinds + es) == TK_LBRACK) {
                uint32_t rbr = __ldg(dm + es);
                if (rbr == UINT32_MAX || rbr >= ee || rbr <= es + 1u) {
                    atomicOr(&s_fallback, 1u);
                } else {
                    int64_t iv = 0;
                    if (!par_static_eval_int(cts, env, ts.d_src, es + 1u, rbr, iv) || iv < 0 || iv > 65536LL) {
                        atomicOr(&s_fallback, 1u);
                    } else {
                        s_idx[i] = (int32_t)iv;
                        uint32_t vp = rbr + 1u;
                        if (vp < ee && __ldg(kinds + vp) == TK_ASSIGN) vp++;
                        s_vs[i] = vp;
                    }
                }
            } else {
                s_idx[i] = -1;
                s_vs[i]  = es;
            }
        }
        __syncthreads();

        // Phase 2b: Resolve final element indices & guard against duplicate designated indices!
        if (tid == 0u && !s_fallback) {
            if (s_has_desig && it.arr_len > 4096u) {
                s_fallback = 1u;
            } else {
                uint32_t cur_i = 0u;
                for (uint32_t i = 0u; i < s_nelems; i++) {
                    if (s_idx[i] >= 0) cur_i = (uint32_t)s_idx[i];
                    else s_idx[i] = (int32_t)cur_i;
                    if (s_has_desig && cur_i < 4096u) {
                        uint32_t w = cur_i >> 5, b = 1u << (cur_i & 31u);
                        if (s_seen[w] & b) { s_fallback = 1u; break; }
                        s_seen[w] |= b;
                    }
                    cur_i++;
                }
            }
        }
        __syncthreads();

        // Phase 2c: ALL 256 threads evaluate element values & write to env.data in parallel!
        if (!s_fallback) {
            for (uint32_t i = tid; i < s_nelems; i += blockDim.x) {
                uint32_t val_s = s_vs[i], val_e = s_ee[i];
                uint64_t uv = 0ULL;
                bool ok = false;
                if (is_fp) {
                    double dv = 0.0;
                    if (par_static_eval_fp(cts, val_s, val_e, dv)) {
                        if (et.kind == TY_F32) { float fv = (float)dv; uint32_t fb; memcpy(&fb, &fv, 4); uv = fb; }
                        else memcpy(&uv, &dv, 8);
                        ok = true;
                    }
                } else {
                    int64_t ev = 0;
                    uint32_t es = val_s, ee = val_e;
                    for (int t_iter = 0; t_iter < 32 && es < ee; t_iter++) {
                        while (es + 1u < ee && __ldg(kinds + es) == TK_LPAREN && __ldg(dm + es) == ee - 1u) {
                            es++; ee--;
                        }
                        uint32_t qpos = UINT32_MAX;
                        for (uint32_t q = es; q < ee; ) {
                            uint8_t qk = __ldg(kinds + q);
                            if (qk == TK_LPAREN || qk == TK_LBRACE || qk == TK_LBRACK) {
                                uint32_t m = __ldg(dm + q);
                                if (m != UINT32_MAX && m < ee) { q = m + 1u; continue; }
                                qpos = UINT32_MAX; break;
                            }
                            if (qk == TK_QUEST) { qpos = q; break; }
                            q++;
                        }
                        if (qpos == UINT32_MAX) {
                            ok = par_static_eval_int(cts, env, ts.d_src, es, ee, ev);
                            break;
                        }
                        uint32_t colpos = UINT32_MAX;
                        int qd = 0;
                        for (uint32_t q = qpos + 1u; q < ee; ) {
                            uint8_t qk = __ldg(kinds + q);
                            if (qk == TK_LPAREN || qk == TK_LBRACE || qk == TK_LBRACK) {
                                uint32_t m = __ldg(dm + q);
                                if (m != UINT32_MAX && m < ee) { q = m + 1u; continue; }
                                break;
                            }
                            if (qk == TK_QUEST) qd++;
                            else if (qk == TK_COLON) {
                                if (qd == 0) { colpos = q; break; }
                                qd--;
                            }
                            q++;
                        }
                        if (colpos == UINT32_MAX) break;
                        int64_t cv = 0;
                        if (!par_static_eval_int(cts, env, ts.d_src, es, qpos, cv) || !static_arms_are_int(cts, qpos + 1u, ee)) break;
                        if (cv != 0) { es = qpos + 1u; ee = colpos; }
                        else         { es = colpos + 1u; }
                    }
                    if (!ok) {
                        double dv = 0.0;
                        if (par_static_eval_fp(cts, val_s, val_e, dv)) { ev = const_fp_to_int(dv, is_bool); ok = true; }
                    }
                    if (ok) {
                        if (is_bool) ev = (ev != 0) ? 1 : 0;
                        uv = (uint64_t)ev;
                    }
                }
                if (!ok) {
                    atomicOr(&s_fallback, 1u);
                } else {
                    uint32_t idx = (uint32_t)s_idx[i];
                    if (idx < it.arr_len && it.doff + (idx + 1u) * esz <= env.data_cap) {
                        uint8_t* dst = env.data + it.doff + idx * esz;
                        for (uint32_t b = 0; b < esz; b++) dst[b] = (uint8_t)((uv >> (b * 8u)) & 0xFFu);
                    }
                }
            }
        }
    }
    __syncthreads();

    // Phase 3: Rare exact fallback to serial emit_global_init if any element had non-trivial exprs/relocs!
    if (s_fallback && tid == 0u) {
        uint32_t sz = at.size ? at.size : 8u;
        for (uint32_t z = 0; z < sz && it.doff + z < env.data_cap; z++) env.data[it.doff + z] = 0u;
        TokCursor ec{&cts, it.brace_pos, it.rb_pos + 1u, nullptr};
        emit_global_init(ec, env, it.doff, it.decl_tid, 0, it.ssec, nullptr);
    }
}

#define GPUCC_KERNELS_IN GPUCC_PART_CG_ASM
#include "build_parts.cuh"
template <bool ENABLE_ASM, bool KERNEL_MODEL>
__global__ __launch_bounds__(64, 10) void k_arch_d_parse_to_ir(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_sorted_job_idx,
    uint32_t num_jobs,
    uint32_t* __restrict__ d_next_job,
    FuncScratch* __restrict__ d_scratches,
    IrOp* __restrict__ d_ir_arena,
    uint32_t* __restrict__ d_ir_bump,
    uint32_t ir_arena_cap,
    IrFuncMeta* __restrict__ d_meta,
    uint32_t sm_cnt,
    uint32_t* __restrict__ d_sm_heavy,
    uint32_t* __restrict__ d_heavy_armed,
    uint32_t par_phase, // 0=skeletons, 1=chunks+bulk, 2=fallback
    ParFuncDesc* __restrict__ d_par_funcs,
    uint32_t n_par_funcs,
    ParChunkResult* __restrict__ d_par_chunks,
    uint32_t n_par_chunks,
    uint32_t* __restrict__ d_job_par_id,
    const uint32_t* __restrict__ d_solo_ids,
    uint32_t n_solo_total,
    uint32_t n_solo_cap,
    uint32_t solo_drain_lim,
    const uint32_t* __restrict__ d_fallback_jids,
    uint32_t n_fallback,
    uint32_t* __restrict__ d_par_sched, // [0]=skel_next [1]=skel_done [2..17]=skel_ready_mask[16] [18]=fb_next [32..32+PAR_MAX_FUNCS-1]=pf_chunk_next
    DeferredLocalStaticInit* __restrict__ d_def_static,
    uint32_t* __restrict__ d_def_static_cnt,
    uint32_t lpw = 1u,
    uint32_t use_cas_claim = 0u,
    ParseTraceRec* __restrict__ d_trace = nullptr,
    uint32_t* __restrict__ d_ir_facts = nullptr,   // F: one word per op of the IR arena (IRF_*), or null
    const uint32_t* __restrict__ d_fxv = nullptr)  // F: what k_fx_vol found (FXV_*), or null
{
    uint32_t lane = threadIdx.x & 31u;
    uint32_t w_in_blk = threadIdx.x >> 5;
    uint32_t warps_per_blk = (blockDim.x >= 64u) ? (blockDim.x >> 5) : 1u;
    uint32_t wid = blockIdx.x * warps_per_blk + w_in_blk;
    if (par_phase == 0u && wid >= n_par_funcs) return;
    // SMEM-resident hot parser state (~5.0 KB/block -> 50 KB at 10 blks/SM inside 64 KB SMEM carveout -> occ=10 + 64 KB L1D!)
    // Eliminates 32-lane interleaved local-memory L1D thrashing for FuncCompilerT, local_hash[256], sym_cache[32], and field_cache[16]!
    __shared__ alignas(16) uint8_t s_fc_raw[2][sizeof(FuncCompilerT<X64IrRec, ENABLE_ASM, KERNEL_MODEL>)];
    __shared__ int16_t         s_local_hash[2][256];
    __shared__ SymCacheEntry   s_sym_cache[2][32];
    __shared__ FieldCacheEntry s_field_cache[2][16];
    (void)lpw;
    // 32-lane warp-parallel ONCE-per-worker init (~8 cycles in SMEM + ~8 cycles in VRAM!)
    FuncScratch* my_sc = &d_scratches[wid];
    for (uint32_t i = lane; i < 256u; i += 32u) {
        s_local_hash[w_in_blk][i] = -1;
        my_sc->const_memo[i].epoch = 0u;
    }
    s_sym_cache[w_in_blk][lane].epoch = 0u;
    if (lane < 16u) s_field_cache[w_in_blk][lane].pad = 0u;
    if (lane == 0u) {
        my_sc->memo_epoch  = 1u;
        my_sc->cache_epoch = 1u;
        my_sc->dscr.init();      // (the parser reads its buffer pointers and capacities; the allocation is not cleared)
    }
    __syncwarp();
    if (lane != 0u) return;
    FuncCompilerT<X64IrRec, ENABLE_ASM, KERNEL_MODEL>& fc =
        *reinterpret_cast<FuncCompilerT<X64IrRec, ENABLE_ASM, KERNEL_MODEL>*>(s_fc_raw[w_in_blk]);
    FuncProf& local_prof = my_sc->prof_buf;

    auto run_full_func = [&](uint32_t jid, ParFuncDesc* pdesc) {
        uint64_t t0 = d_trace ? clock64() : 0ULL;
        if (d_trace) local_prof = {};
        FuncJob& fj = d_jobs[jid];

        uint32_t est_ir = fj.tok_len * 6u + 1536u + inl5_ir_allow(d_envs[fj.tu_id].compile_flags, fj.tok_len, d_envs[fj.tu_id].syms[fj.sym_id].is_inline_asm == 5 && (uint32_t)((uint64_t)d_envs[fj.tu_id].syms[fj.sym_id].val & 0xFFFFFFFFull) != 0u)
                        + prof_ir_allow(d_envs[fj.tu_id], fj.sym_id, fj.tok_len);
        if (est_ir > 512 * 1024u) est_ir = 512 * 1024u;
        uint32_t ir_off = atomicAdd(d_ir_bump, est_ir + O2V_ROOM);   // (the room: gpu_ir_search.cuh)
        if (ir_off + est_ir + O2V_ROOM > ir_arena_cap) {
            fj.error_code = -99;
            d_meta[jid] = {0, 0, 0, 0};
            if (pdesc) pdesc->skel_ok = 0;
            return;
        }

        my_sc->dscr.field_sp = 0;
        my_sc->dscr.param_sp = 0;
        my_sc->if_jmp_sp     = 0;
        my_sc->dscr.func_tag_salt   = fj.sym_id + 1u;
        my_sc->dscr.func_local_tags = 0; my_sc->dscr.fn_num_locals = nullptr;

        bool in_pch = ((fj.func_flags & 256u) != 0) && (pch_ts.d_src != nullptr);
        fc = {};
        fc.cur = {in_pch ? &pch_ts : &ts, fj.body_start, fj.body_end + 1, &my_sc->dscr};
        fc.wave_ts = &ts;
        fc.pch_ts  = pch_ts.d_src ? &pch_ts : nullptr;
        fc.env = &d_envs[fj.tu_id];
        fc.a   = {d_ir_arena + ir_off, 0, est_ir, 0, false};
        fc.a.facts = (d_ir_facts != nullptr && (fc.env->fx & FXE_RECORD)) ? d_ir_facts + ir_off : nullptr;   // F
        fc.fx_vmap_ok = (d_fxv != nullptr);
        if (d_fxv != nullptr && d_fxv[FXV_COUNT] != 0u) {
            fc.fx_vol = d_fxv;
            fc.fx_vmap[0] = d_fxv + FXV_MAPS;
            fc.fx_vmap[1] = d_fxv + FXV_MAPS + FXV_MAP_WORDS(ts.total_tokens);
        }
        fc.sc  = my_sc;
        fc.local_hash_ptr   = s_local_hash[w_in_blk];
        fc.sym_cache_ptr    = s_sym_cache[w_in_blk];
        fc.sym_cache_mask   = 31u;
        fc.field_cache_ptr  = s_field_cache[w_in_blk];
        fc.field_cache_mask = 15u;
        fc.func_sym_id  = fj.sym_id;
        fc.pgo_tok0     = fj.body_start;
        fc.func_type_id = fj.type_id;
        fc.tu_id        = fj.tu_id;
        fc.prof         = d_trace ? &local_prof : nullptr;
        fc.par_desc     = pdesc;
        fc.d_def_static     = d_def_static;
        fc.d_def_static_cnt = d_def_static_cnt;

        fc.compile_function();

        uint32_t actual_ir = (fc.a.pos <= est_ir) ? fc.a.pos : est_ir;
        if (pdesc) pdesc->skel_ir_off = ir_off;
        d_meta[jid] = {ir_off, actual_ir, 0, 0};
        fj.error_code = fc.a.overflow ? -98 : fc.err_code;
        if (d_trace) {
            for (int q = 0; q < 8; q++) if (local_prof.inl5[q]) atomicAdd(&d_trace->inl5[q], local_prof.inl5[q]);
            uint32_t kclk = (uint32_t)((clock64() - t0) >> 10);
            if (kclk > atomicMax(&d_trace->max_kclk, kclk)) {
                d_trace->tu_id = fj.tu_id;
                d_trace->tok_len = fj.tok_len;
                d_trace->ir_len = actual_ir;
                d_trace->sym_id = fj.sym_id;
                d_trace->prof = local_prof;
            }
        }
    };

    auto run_par_chunk = [&](uint32_t cid) {
        ParChunkResult& cr = d_par_chunks[cid];
        const ParFuncDesc& pd = d_par_funcs[cr.par_fid & 0x7FFFFFFFu];
        if (!pd.skel_ok) {
            cr.abort_flag = 0;
            cr.ir_len = 0;
            return;
        }
        uint64_t t0 = d_trace ? clock64() : 0ULL;
        if (d_trace) local_prof = {};
        const FuncJob& fj = d_jobs[pd.jid];
        uint32_t c_tlen = (cr.tok_end > cr.tok_start) ? (cr.tok_end - cr.tok_start) : 1u;
        uint32_t est_ir = c_tlen * 6u + 1536u + inl5_ir_allow(d_envs[fj.tu_id].compile_flags, c_tlen)
                        + prof_ir_allow(d_envs[fj.tu_id], fj.sym_id, c_tlen);
        if (est_ir > 256 * 1024u) est_ir = 256 * 1024u;
        uint32_t ir_off = atomicAdd(d_ir_bump, est_ir + O2V_ROOM);   // (the room: gpu_ir_search.cuh)
        if (ir_off + est_ir + O2V_ROOM > ir_arena_cap) {
            cr.abort_flag = 1u;
            cr.err_code   = -99;
            return;
        }
        cr.ir_off = ir_off;
        my_sc->dscr.field_sp = 0;
        my_sc->dscr.param_sp = 0;
        my_sc->if_jmp_sp     = 0;
        my_sc->dscr.func_tag_salt   = fj.sym_id + 1u;   // same salt as the skeleton: its tags are visible here
        my_sc->dscr.func_local_tags = pd.snap_local_tags; my_sc->dscr.fn_num_locals = nullptr;

        bool in_pch = ((fj.func_flags & 256u) != 0) && (pch_ts.d_src != nullptr);
        fc = {};
        fc.cur = {in_pch ? &pch_ts : &ts, cr.tok_start, cr.tok_end, &my_sc->dscr};
        fc.wave_ts = &ts;
        fc.pch_ts  = pch_ts.d_src ? &pch_ts : nullptr;
        fc.env = &d_envs[fj.tu_id];
        fc.a   = {d_ir_arena + ir_off, 0, est_ir, 0, false};
        fc.a.facts = (d_ir_facts != nullptr && (fc.env->fx & FXE_RECORD)) ? d_ir_facts + ir_off : nullptr;   // F
        fc.fx_vmap_ok = (d_fxv != nullptr);
        if (d_fxv != nullptr && d_fxv[FXV_COUNT] != 0u) {
            fc.fx_vol = d_fxv;
            fc.fx_vmap[0] = d_fxv + FXV_MAPS;
            fc.fx_vmap[1] = d_fxv + FXV_MAPS + FXV_MAP_WORDS(ts.total_tokens);
        }
        fc.sc  = my_sc;
        fc.local_hash_ptr   = s_local_hash[w_in_blk];
        fc.sym_cache_ptr    = s_sym_cache[w_in_blk];
        fc.sym_cache_mask   = 31u;
        fc.field_cache_ptr  = s_field_cache[w_in_blk];
        fc.field_cache_mask = 15u;
        fc.func_sym_id  = fj.sym_id;
        fc.pgo_tok0     = fj.body_start;
        fc.func_type_id = fj.type_id;
        fc.tu_id        = fj.tu_id;
        fc.prof         = d_trace ? &local_prof : nullptr;
        fc.d_def_static     = d_def_static;
        fc.d_def_static_cnt = d_def_static_cnt;

        fc.compile_par_chunk(pd, cr);

        if (d_trace) {
            for (int q = 0; q < 8; q++) if (local_prof.inl5[q]) atomicAdd(&d_trace->inl5[q], local_prof.inl5[q]);
            uint32_t kclk = (uint32_t)((clock64() - t0) >> 10);
            if (kclk > atomicMax(&d_trace->max_kclk, kclk)) {
                d_trace->tu_id = fj.tu_id;
                d_trace->tok_len = c_tlen;
                d_trace->ir_len = cr.ir_len;
                d_trace->sym_id = fj.sym_id;
                d_trace->prof = local_prof;
            }
        }
    };

    auto run_solo_item = [&](uint32_t packed) {
        if (packed & 0x80000000u) run_par_chunk(packed & 0x7FFFFFFFu);
        else run_full_func(packed, nullptr);
    };

    auto run_skel = [&](uint32_t pf) {
        ParFuncDesc& pd = d_par_funcs[pf];
        run_full_func(pd.jid, &pd);
        __threadfence();
        if (pd.skel_ok && pd.num_chunks > 0u) {
            atomicOr(&d_par_sched[2u + (pf >> 5)], 1u << (pf & 31u));
            __threadfence();
        }
        atomicAdd(&d_par_sched[1u], 1u);
    };

    // Phase 0: Legacy standalone skeleton phase (unused when fused in Phase 1!)
    if (par_phase == 0u) {
        if (wid >= n_par_funcs) return;
        ParFuncDesc& pd = d_par_funcs[wid];
        run_full_func(pd.jid, &pd);
        return;
    }

    // Phase 2: Work-stealing fallback for aborted split funcs OR ICF fallback funcs!
    if (par_phase == 2u) {
        while (true) {
            uint32_t fi = atomicAdd(&d_par_sched[18u], 1u);
            if (fi >= n_fallback) break;
            run_full_func(d_fallback_jids[fi], nullptr);
        }
        return;
    }

    // Phase 1: FUSED Skeletons + Solo-SM Heavy Funcs + Dynamic Chunks + Bulk across ALL 82 SMs AT t=0!
    // Eliminates the entire serial `skel` barrier (~7-10ms/wave)!
    uint32_t smid = 0u;
#ifdef GPUCC_HIP
    smid = blockIdx.x;  // no SM id on AMD: use the block as the locality group
#else
    asm("mov.u32 %0, %%smid;" : "=r"(smid));
#endif
    smid &= 127u;

    uint32_t* d_sm_owner = d_sm_heavy ? (d_sm_heavy + 132) : nullptr;
    bool is_sm_primary = (!d_sm_owner) ? true : (atomicCAS(&d_sm_owner[smid], 0u, 1u) == 0u);
    const uint32_t total_top = n_par_funcs + n_solo_total;
    const uint32_t drain_lim = (n_solo_cap > 0u && solo_drain_lim < n_solo_total) ? solo_drain_lim : ((n_solo_cap > 0u) ? n_solo_total : 0u);

    if (n_solo_cap > 0u && total_top > 0u && d_sm_heavy && d_heavy_armed) {
        if (is_sm_primary) {
            uint32_t h = atomicAdd(&d_heavy_armed[1], 1u);
            if (h < n_solo_cap) {
                atomicAdd(&d_sm_heavy[smid], 1u);
                __threadfence();
                atomicAdd(&d_heavy_armed[0], 1u);
                // ADAPTIVE SOLO-SM DRAIN: run top skeletons + top `drain_lim` unsplit heavy functions
                // at 1 warp/SM (ZERO SM contention -> 4x faster per straggler!), then release SM back to bulk!
                uint32_t skel_solo_cap = (n_par_funcs > 0u) ? ((n_par_funcs < (n_solo_cap >> 2)) ? n_par_funcs : (n_solo_cap >> 2)) : 0u;
                if (skel_solo_cap == 0u && n_par_funcs > 0u) skel_solo_cap = 1u;
                if (h < skel_solo_cap) {
                    uint32_t ord_pf = atomicAdd(&d_par_sched[0u], 1u);
                    if (ord_pf < n_par_funcs) run_skel(d_par_sched[32u + PAR_MAX_FUNCS + ord_pf]);
                }
                while (true) {
                    uint32_t si = atomicAdd(&d_heavy_armed[2], 1u);
                    if (si >= drain_lim) break;
                    run_solo_item(d_solo_ids[si]);
                }
                atomicSub(&d_sm_heavy[smid], 1u);
                __threadfence();
            }
        } else {
            uint64_t w0 = clock64();
            while (GPUCC_VLOAD(&d_heavy_armed[0]) < n_solo_cap && (clock64() - w0) < 131072ULL) {}
        }
    }

    const uint32_t n_arm = (total_top == 0u) ? ((num_jobs < 24u) ? num_jobs : 24u) : 0u;
    if (!is_sm_primary && d_sm_heavy && d_heavy_armed && n_arm > 0u) {
        uint64_t w0 = clock64();
        while (GPUCC_VLOAD(d_heavy_armed) < n_arm && (clock64() - w0) < 65536ULL) {}
    }

    const uint32_t rem_solo = (n_solo_total > drain_lim) ? (n_solo_total - drain_lim) : 0u;
    bool first_primary = is_sm_primary;
    while (true) {
        if (!is_sm_primary && d_sm_heavy && GPUCC_VLOAD(&d_sm_heavy[smid]) != 0u) {
            if (GPUCC_VLOAD(d_next_job) >= num_jobs &&
                GPUCC_VLOAD(&d_par_sched[1u]) >= n_par_funcs &&
                GPUCC_VLOAD(&d_heavy_armed[3]) >= rem_solo) {
                uint32_t any_m = 0u;
                for (uint32_t w = 0u; w < (PAR_MAX_FUNCS >> 5); w++) any_m |= GPUCC_VLOAD(&d_par_sched[2u + w]);
                if (!any_m) break;
            }
            __nanosleep(4096u);
            continue;
        }
        // 1. Drain remaining skeletons immediately across all active SMs!
        if (n_par_funcs > 0u && GPUCC_VLOAD(&d_par_sched[0u]) < n_par_funcs) {
            uint32_t ord_pf = atomicAdd(&d_par_sched[0u], 1u);
            if (ord_pf < n_par_funcs) {
                uint32_t pf = d_par_sched[32u + PAR_MAX_FUNCS + ord_pf];
                run_skel(pf);
                continue;
            }
        }
        // 2. Claim any ready parallel chunks from finished skeletons (~8 cycles check!)
        if (n_par_chunks > 0u) {
            uint32_t claimed_cid = UINT32_MAX;
            for (uint32_t w = 0u; w < (PAR_MAX_FUNCS >> 5); w++) {
                uint32_t m = GPUCC_VLOAD_ACQ(&d_par_sched[2u + w]);  // a set bit publishes the skeleton's records
                if (!m) continue;
                uint32_t b = (uint32_t)(__ffs((int)m) - 1);
                uint32_t pf = (w << 5) | b;
                uint32_t c = atomicAdd(&d_par_sched[32u + pf], 1u);
                uint32_t nc = d_par_funcs[pf].num_chunks;
                if (c < nc) {
                    claimed_cid = d_par_funcs[pf].chunk_base + c;
                    if (c + 1u >= nc) atomicAnd(&d_par_sched[2u + w], ~(1u << b));
                    break;
                } else {
                    atomicAnd(&d_par_sched[2u + w], ~(1u << b));
                }
            }
            if (claimed_cid != UINT32_MAX) {
                run_par_chunk(claimed_cid);
                continue;
            }
        }
        // 3. Drain remaining heavy unsplit solo items [drain_lim .. n_solo_total)!
        if (rem_solo > 0u && d_heavy_armed && GPUCC_VLOAD(&d_heavy_armed[3]) < rem_solo) {
            uint32_t h2 = atomicAdd(&d_heavy_armed[3], 1u);
            if (h2 < rem_solo) {
                run_solo_item(d_solo_ids[drain_lim + h2]);
                continue;
            }
        }
        // 4. Bulk functions!
        uint32_t fslot = atomicAdd(d_next_job, 1u);
        if (fslot >= num_jobs) {
            // Check if all skeletons finished AND all ready chunks drained
            if (GPUCC_VLOAD(&d_par_sched[1u]) >= n_par_funcs &&
                (!d_heavy_armed || GPUCC_VLOAD(&d_heavy_armed[3]) >= rem_solo)) {
                uint32_t any_m = 0u;
                for (uint32_t w = 0u; w < (PAR_MAX_FUNCS >> 5); w++) any_m |= GPUCC_VLOAD(&d_par_sched[2u + w]);
                if (!any_m) break;
                continue; // grab remaining chunk right away!
            }
            __nanosleep(2048u);
            continue;
        }

        bool is_first_arm = (first_primary && fslot < n_arm);
        first_primary = false;

        uint32_t jid = d_sorted_job_idx ? d_sorted_job_idx[fslot] : fslot;
        if (d_job_par_id) {
            if (use_cas_claim) {
                if (GPUCC_VLOAD(&d_job_par_id[jid]) != UINT32_MAX ||
                    atomicCAS(&d_job_par_id[jid], UINT32_MAX, 0xFFFFFFFBu) != UINT32_MAX) {
                    if (is_first_arm && d_heavy_armed) atomicAdd(d_heavy_armed, 1u);
                    continue;
                }
            } else if (d_job_par_id[jid] != UINT32_MAX) {
                if (is_first_arm && d_heavy_armed) atomicAdd(d_heavy_armed, 1u);
                continue;
            }
        }
        FuncJob& fj = d_jobs[jid];
        bool is_heavy = (is_sm_primary && d_sm_heavy != nullptr && total_top == 0u && fslot < 24u && fj.tok_len >= 4000u);
        if (is_heavy) {
            atomicAdd(&d_sm_heavy[smid], 1u);
            __threadfence();
        }
        if (is_first_arm && d_heavy_armed) atomicAdd(d_heavy_armed, 1u);

        run_full_func(jid, nullptr);
        if (is_heavy) atomicSub(&d_sm_heavy[smid], 1u);
    }
}

// The code generator is one template in one variant (with inline assembly and the kernel model), compiled in a device piece of its own (build_parts.cuh).
#if GPUCC_PARTS != 0xFFFFFFFFu
#if GPUCC_PARTS & GPUCC_PART_CG_ASM
static inline const void* arch_d_part_cg_asm() { return (const void*)k_arch_d_parse_to_ir<true, true>; }
#endif
#endif
#define GPUCC_KERNELS_IN GPUCC_PART_MISC
#include "build_parts.cuh"
// Kernel D1b: 32-Lane Warp-Parallel Global Post-IR Dead `static inline` Pruning across ALL 82 SMs!
// Crushes SQLite (2 TUs, 3017 funcs) from 22.84ms -> <0.5ms and FFmpeg from 13.08ms -> ~1.5ms!
__global__ void k_post_ir_seed(
    const char* __restrict__ d_src,
    const TuDesc* __restrict__ d_tus,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_jobs,
    uint32_t num_tus)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t tid = threadIdx.x;
    uint32_t fs = d_tus[tu].func_start;
    uint32_t fc = d_tus[tu].func_count;
    TuEnv& env = d_envs[tu];
    if (fc == 0) {
        if (tid == 0) env.has_real_asm = (env.num_top_asms > 0) ? 1u : 0u;
        return;
    }
    uint32_t nsyms = (env.num_syms <= env.max_syms) ? env.num_syms : env.max_syms;
    for (uint32_t k = tid; k < env.num_data_relocs; k += blockDim.x) {
        const RelocRec& rr = env.data_relocs[k];
        if (rr.target_kind == REL_SYM && rr.target_id < nsyms) {
            atomicOr((uint32_t*)&env.syms[rr.target_id].is_referenced, 4u);
        }
    }
    for (uint32_t s = tid; s < nsyms; s += blockDim.x) {
        if (env.syms[s].is_alias && env.syms[s].alias_len > 0) {
            const char* anm = tu_str_ptr(env, d_src, env.syms[s].alias_off);
            uint64_t ah = fnv1a_hash(anm, env.syms[s].alias_len);
            int32_t tsid = tu_find_sym_ro(env, d_src, env.sym_hash, ah, anm, env.syms[s].alias_len);
            if (tsid >= 0 && (uint32_t)tsid < nsyms) {
                atomicOr((uint32_t*)&env.syms[tsid].is_referenced, 4u);
            }
        }
    }
    __syncthreads();
    for (uint32_t i = tid; i < fc; i += blockDim.x) {
        FuncJob& fj = d_jobs[fs + i];
        bool is_root = ((fj.func_flags & 32u) != 0) ||
                       (env.num_top_asms > 0 && !(fj.func_flags & 1u)) ||
                       (fj.sym_id < nsyms && (env.syms[fj.sym_id].linkage != LINK_STATIC || (env.syms[fj.sym_id].is_referenced & 6u) != 0));
        if (is_root) fj.func_flags |= 4u;
    }
}

__global__ void k_post_ir_scan(
    const char* __restrict__ d_src,
    TuEnv* __restrict__ d_envs,
    const TuEnv* __restrict__ d_pch_envs,
    const int8_t* __restrict__ d_tu_pch_id,
    FuncJob* __restrict__ d_jobs,
    const IrOp* __restrict__ d_ir_arena,
    const IrFuncMeta* __restrict__ d_meta,
    const uint32_t* __restrict__ d_icf_canon,
    const uint8_t* __restrict__ d_icf_ok,
    uint32_t total_funcs)
{
    uint32_t wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t stride = (gridDim.x * blockDim.x) >> 5;
    for (uint32_t jid = wid; jid < total_funcs; jid += stride) {
        uint32_t fl = d_jobs[jid].func_flags;
        if (!(fl & 4u) || (fl & 8u)) continue;
        uint32_t tu = d_jobs[jid].tu_id;
        TuEnv& env = d_envs[tu];
        uint32_t nsyms = (env.num_syms <= env.max_syms) ? env.num_syms : env.max_syms;
        bool need_remap = false;
        uint32_t can_tu = tu, pch_ns = 0u;
        if ((fl & 512u) && d_icf_canon && d_icf_ok) {
            uint32_t cid = d_icf_canon[jid];
            if (cid < total_funcs && d_icf_ok[cid] == 2u) {
                need_remap = true;
                can_tu = d_jobs[cid].tu_id;
                int32_t pid = (d_pch_envs && d_tu_pch_id) ? (int32_t)d_tu_pch_id[tu] : -1;
                pch_ns = (pid >= 0) ? d_pch_envs[pid].num_syms : 0u;
            }
        }
        const IrFuncMeta fm = d_meta[jid];
        const IrOp* ops = d_ir_arena + fm.ir_off;
        uint32_t my_asm = 0u;
        for (uint32_t k = lane; k < fm.ir_len; k += 32u) {
            const IrOp o = ops[k];
            if (o.op == IR_INLINE_ASM) my_asm = 1u;
            if (o.op == IR_CALL_SYM || o.op == IR_MOV_RIP_GOT || o.op == IR_MOV_SYM_32S ||
                (o.op == IR_LEA_RIP_RELOC && o.r2 == REL_SYM)) {
                uint32_t tsid = (uint32_t)o.imm;
                if (need_remap && tsid >= pch_ns) {
                    int32_t dsid = icf_remap_sym(d_envs[can_tu], env, d_src, tsid);
                    if (dsid < 0) continue;
                    tsid = (uint32_t)dsid;
                }
                if (tsid < nsyms && !(env.syms[tsid].is_referenced & 4u)) {
                    atomicOr((uint32_t*)&env.syms[tsid].is_referenced, 4u);
                }
            }
        }
        bool any_asm = (__ballot_sync(0xFFFFFFFFu, my_asm != 0u) != 0u);
        if (lane == 0u) {
            d_jobs[jid].func_flags = fl | 8u | (any_asm ? 64u : 0u);
        }
        GPUCC_REJOIN();
    }
}

__global__ void k_post_ir_mark(
    const TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_jobs,
    uint32_t total_funcs,
    uint32_t* __restrict__ d_changed)
{
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= total_funcs) return;
    FuncJob& fj = d_jobs[jid];
    if (fj.func_flags & 4u) return;
    const TuEnv& env = d_envs[fj.tu_id];
    uint32_t nsyms = (env.num_syms <= env.max_syms) ? env.num_syms : env.max_syms;
    if (fj.sym_id < nsyms && (env.syms[fj.sym_id].is_referenced & 4u)) {
        fj.func_flags |= 4u;
        atomicOr(d_changed, 1u);
    }
}

__global__ void k_post_ir_finalize(
    const TuDesc* __restrict__ d_tus,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_jobs,
    IrFuncMeta* __restrict__ d_meta,
    uint32_t num_tus)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t tid = threadIdx.x;
    uint32_t fs = d_tus[tu].func_start;
    uint32_t fc = d_tus[tu].func_count;
    TuEnv& env = d_envs[tu];
    if (fc == 0) return;
    uint32_t nsyms = (env.num_syms <= env.max_syms) ? env.num_syms : env.max_syms;
    __shared__ uint32_t s_live_asm;
    if (tid == 0) s_live_asm = 0;
    __syncthreads();
    uint32_t my_asm = 0;
    for (uint32_t i = tid; i < fc; i += blockDim.x) {
        FuncJob& fj = d_jobs[fs + i];
        if (!(fj.func_flags & 4u)) {
            fj.func_flags |= 16u;
            if (!(fj.func_flags & 1024u)) d_meta[fs + i].ir_len = 0; // keep IR alive if live ICF dup needs it!
            if (fj.sym_id < nsyms) {
                env.syms[fj.sym_id].linkage = LINK_LOCAL;
                env.syms[fj.sym_id].is_defined = 0;
            }
        } else if (fj.func_flags & 64u) {
            my_asm++;
            if (fj.sym_id < nsyms) atomicOr((uint32_t*)&env.syms[fj.sym_id].is_referenced, 8u);
        }
    }
    if (my_asm) atomicAdd(&s_live_asm, my_asm);
    __syncthreads();
    if (tid == 0) {
        if (env.num_top_asms > 0 || s_live_asm > 0) env.has_real_asm = 1u;
        else env.has_real_asm = 0u;
    }
}

// ============================================================
// GPU-Compacted Single-Buffer Mini-GAS Packer (eliminates 49K cudaMemcpy + 1.08 GB h_src_wave!)
// ============================================================
struct MiniTuCounts {
    uint32_t n_funcs;
    uint32_t n_aliases;
    uint32_t n_ops;
    uint32_t n_str_bytes;
    uint32_t n_asm_bytes;
    uint32_t n_top_asm_bytes;
};

__device__ __forceinline__ void mini_sym_name_slice(
    const TuEnv& env, const char* d_src, uint32_t sid, const char*& ptr, uint32_t& len)
{
    uint32_t nsyms = (env.num_syms <= env.max_syms) ? env.num_syms : env.max_syms;
    if (sid >= nsyms) { ptr = "__gpucc_unk"; len = 11; return; }
    const SymRec& s = env.syms[sid];
    if (s.asm_name_len > 0) { ptr = tu_str_ptr(env, d_src, s.asm_name_off); len = s.asm_name_len; return; }
    ptr = tu_str_ptr(env, d_src, s.name_off);
    len = s.name_len;
}

// Which per-TU tables of `e` overflowed (bit i = table i of TU_LIMIT_NAMES). Byte arenas and the
// type/field/parameter tables keep counting past their capacity; the others stop at it, so for those
// "full" is taken as "overflowed".
static constexpr uint32_t TUL_DATA = 1u, TUL_RODATA = 2u, TUL_DRELOC = 4u;
__host__ __device__ inline uint32_t tu_limit_mask(const TuEnv& e) {
    uint32_t m = 0;
    if (e.data_size       >  e.data_cap)        m |= TUL_DATA;
    if (e.rodata_size     >  e.rodata_cap)      m |= TUL_RODATA;
    if (e.num_data_relocs >= e.max_data_relocs) m |= TUL_DRELOC;
    if (e.num_types       >  e.max_types)       m |= 1u << 3;
    if (e.num_fields      >  e.max_fields)      m |= 1u << 4;
    if (e.num_params      >  e.max_params)      m |= 1u << 5;
    if (e.num_syms        >= e.max_syms)        m |= 1u << 6;
    if (e.synth_used      >  e.synth_cap)       m |= 1u << 7;
    if (e.num_custom_secs >  e.max_custom_secs) m |= 1u << 8;
    if (e.max_cdata_items && e.num_cdata_items >= e.max_cdata_items) m |= 1u << 9;
    if (e.asm_text_cap && e.asm_text_used > e.asm_text_cap) m |= 1u << 10;
    return m;
}

// d_flags[0] |= table-overflow mask over all TUs, d_flags[1] |= TuEnv::diag over all TUs.
__global__ void k_check_tu_limits(
    const TuEnv* __restrict__ d_envs,
    uint32_t num_tus,
    uint32_t* __restrict__ d_flags)
{
    uint32_t tu = blockIdx.x * blockDim.x + threadIdx.x;
    if (tu >= num_tus) return;
    uint32_t m = tu_limit_mask(d_envs[tu]);
    if (m) atomicOr(d_flags + 0, m);
    uint32_t d = d_envs[tu].diag;
    if (d) atomicOr(d_flags + 1, d);
}

// Keywords of features gpucc does not implement, wherever they occur in a TU's own tokens: the
// declaration parsers skip them, which would silently give an ordinary shared variable for __thread
// and a real type for _Complex.
__global__ void k_scan_unsupported_tokens(
    const uint8_t* __restrict__ d_kind,
    const TuDesc* __restrict__ d_tus,
    uint32_t num_tus,
    TuEnv* __restrict__ d_envs)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t s = d_tus[tu].tok_start, n = d_tus[tu].tok_count;
    uint32_t bits = 0;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        uint8_t k = __ldg(d_kind + s + i);
        if (k == TK_COMPLEX) {
            // A typedef or an extern declaration that merely mentions _Complex (glibc's <bits/floatn.h>
            // has `typedef _Complex float __cfloat128 ...` for GNU C) generates no code: only a
            // definition or a use in a function body is refused.
            bool decl_only = false;
            for (uint32_t b = i, steps = 0; steps < 48u; steps++) {
                if (b == 0) break;
                b--;
                const uint8_t pk = __ldg(d_kind + s + b);
                if (pk == TK_SEMI || pk == TK_LBRACE || pk == TK_RBRACE) break;
                if (pk == TK_TYPEDEF || pk == TK_EXTERN) { decl_only = true; break; }
            }
            if (!decl_only) bits |= TUD_COMPLEX;
        }
    }
    if (bits) atomicOr(&d_envs[tu].diag, bits);
}

// A function whose IR could not be produced (IR buffer or arena overflow) would be emitted empty.
__global__ void k_check_job_errors(
    const FuncJob* __restrict__ d_jobs,
    uint32_t total_funcs,
    TuEnv* __restrict__ d_envs)
{
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= total_funcs) return;
    if (d_jobs[j].error_code != 0) atomicOr(&d_envs[d_jobs[j].tu_id].diag, (uint32_t)TUD_FUNC_FAILED);
}

// After an unrecoverable overflow: make the sizes safe for the ELF stage (the objects of these TUs
// are discarded by the caller).
__global__ void k_clamp_tu_sizes(TuEnv* __restrict__ d_envs, uint32_t num_tus) {
    uint32_t tu = blockIdx.x * blockDim.x + threadIdx.x;
    if (tu >= num_tus) return;
    TuEnv& e = d_envs[tu];
    if (e.data_size > e.data_cap) e.data_size = e.data_cap;
    if (e.rodata_size > e.rodata_cap) e.rodata_size = e.rodata_cap;
    if (e.num_data_relocs > e.max_data_relocs) e.num_data_relocs = e.max_data_relocs;
}

// Fast 1-block check for whether ANY TU in wave needs Mini-GAS (1) or Full-GAS (2)
// Eliminates 945KB h_envs_post D2H on non-kernel builds (FFmpeg, SQLite, zlib, single_c99)!
__global__ void k_check_real_asm(
    const TuEnv* __restrict__ d_envs,
    uint32_t num_tus,
    uint32_t* __restrict__ d_flags) // [0]=mini_cnt, [1]=full_cnt
{
    uint32_t tu = blockIdx.x * blockDim.x + threadIdx.x;
    if (tu >= num_tus) return;
    uint32_t h = d_envs[tu].has_real_asm;
    if (h == 1u) atomicAdd(d_flags + 0, 1u);
    else if (h == 2u) atomicAdd(d_flags + 1, 1u);
}

// Block-Parallel Coalesced Mini-GAS Count (1 full 256-thread block per TU across ALL 82 SMs!)
// Eliminates ~80ms/wave uncoalesced 1-thread-per-TU SymRec scan across 40,000 syms/TU!
__global__ void k_mini_gas_count(
    const char* __restrict__ d_src,
    const TuDesc* __restrict__ d_tus,
    const TuEnv* __restrict__ d_envs,
    const FuncJob* __restrict__ d_jobs,
    const IrOp* __restrict__ d_ir_arena,
    const IrFuncMeta* __restrict__ d_meta,
    uint32_t num_tus,
    MiniTuCounts* __restrict__ d_cnts)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t tid  = threadIdx.x;
    uint32_t lane = tid & 31u;
    const TuEnv& env = d_envs[tu];
    if (env.has_real_asm != 1u) {
        if (tid == 0u) d_cnts[tu] = MiniTuCounts{0, 0, 0, 0, 0, 0};
        return;
    }

    __shared__ uint32_t s_tot[6];
    if (tid < 6u) s_tot[tid] = 0u;
    __syncthreads();

    if (tid == 0u) {
        uint32_t top_b = 0u;
        for (uint32_t k = 0; k < env.num_top_asms && k < 64u; k++) top_b += env.top_asm_lens[k];
        s_tot[5] = top_b;
        s_tot[4] = top_b;
    }

    const TuDesc& td = d_tus[tu];
    uint32_t nsyms = (env.num_syms <= env.max_syms) ? env.num_syms : env.max_syms;
    uint32_t ncs   = (env.custom_secs && env.num_custom_secs <= env.max_custom_secs) ? env.num_custom_secs : 0u;

    uint32_t lf = 0u, la = 0u, lops = 0u, lstr = 0u, lasm = 0u;

    for (uint32_t j = tid; j < td.func_count; j += 256u) {
        uint32_t gidx = td.func_start + j;
        const FuncJob& fj = d_jobs[gidx];
        if ((fj.func_flags & 16u) || !(fj.func_flags & 64u)) continue;
        lf++;
        const char* p; uint32_t l;
        mini_sym_name_slice(env, d_src, fj.sym_id, p, l);
        lstr += l;
        if (fj.sym_id < nsyms) {
            uint8_t sec = env.syms[fj.sym_id].section;
            if (sec >= SEC_FIRST_CUSTOM && (uint32_t)(sec - SEC_FIRST_CUSTOM) < ncs) {
                lstr += env.custom_secs[sec - SEC_FIRST_CUSTOM].name_len;
            }
        }
        const IrFuncMeta& fm = d_meta[gidx];
        lops += fm.ir_len;
        const IrOp* ops = d_ir_arena + fm.ir_off;
        for (uint32_t k = 0; k < fm.ir_len; k++) {
            const IrOp& o = ops[k];
            if (o.op == IR_CALL_SYM || o.op == IR_MOV_RIP_GOT || o.op == IR_MOV_SYM_32S ||
                (o.op == IR_LEA_RIP_RELOC && o.r2 == REL_SYM)) {
                mini_sym_name_slice(env, d_src, (uint32_t)o.imm, p, l);
                lstr += l;
            } else if (o.op == IR_CLABEL) {
                lstr += (uint32_t)(o.imm >> 32);
            } else if (o.op == IR_INLINE_ASM) {
                lasm += (uint32_t)(o.imm >> 32);
            }
        }
    }

    // Coalesced 256-thread scan for rare __attribute__((alias)) targeting FJ_HAS_ASM funcs!
    for (uint32_t s = tid; s < nsyms; s += 256u) {
        if (__ldg(&env.syms[s].is_alias) == 0u) continue;
        const SymRec& sym = env.syms[s];
        if (sym.alias_len == 0u) continue;
        const char* anm = tu_str_ptr(env, d_src, sym.alias_off);
        int32_t tsid = tu_find_sym_ro(env, d_src, env.sym_hash, fnv1a_hash(anm, sym.alias_len), anm, sym.alias_len);
        if (tsid >= 0 && (uint32_t)tsid < nsyms && (env.syms[tsid].is_referenced & 8u)) {
            la++;
            const char* p; uint32_t l;
            mini_sym_name_slice(env, d_src, s, p, l);
            lstr += l + sym.alias_len;
        }
    }

    // Warp reduction + SMEM atomicAdd (at most 8 warps -> zero contention!)
    for (int off = 16; off > 0; off >>= 1) {
        lf   += __shfl_down_sync(0xFFFFFFFFu, lf,   off);
        la   += __shfl_down_sync(0xFFFFFFFFu, la,   off);
        lops += __shfl_down_sync(0xFFFFFFFFu, lops, off);
        lstr += __shfl_down_sync(0xFFFFFFFFu, lstr, off);
        lasm += __shfl_down_sync(0xFFFFFFFFu, lasm, off);
    }
    if (lane == 0u) {
        if (lf)   atomicAdd(&s_tot[0], lf);
        if (la)   atomicAdd(&s_tot[1], la);
        if (lops) atomicAdd(&s_tot[2], lops);
        if (lstr) atomicAdd(&s_tot[3], lstr);
        if (lasm) atomicAdd(&s_tot[4], lasm);
    }
    __syncthreads();
    if (tid == 0u) {
        d_cnts[tu] = MiniTuCounts{s_tot[0], s_tot[1], s_tot[2], s_tot[3], s_tot[4], s_tot[5]};
    }
}

// Block-Parallel Coalesced Mini-GAS Pack (1 full 256-thread block per TU across ALL 82 SMs!)
__global__ void k_mini_gas_pack(
    const char* __restrict__ d_src,
    const TuDesc* __restrict__ d_tus,
    const TuEnv* __restrict__ d_envs,
    const FuncJob* __restrict__ d_jobs,
    const IrOp* __restrict__ d_ir_arena,
    const IrFuncMeta* __restrict__ d_meta,
    uint32_t num_tus,
    const MiniTuCounts* __restrict__ d_offs,
    host_asm::MiniFuncDesc* __restrict__ d_funcs,
    host_asm::MiniAliasDesc* __restrict__ d_aliases,
    IrOp* __restrict__ d_ops,
    char* __restrict__ d_strs,
    char* __restrict__ d_asms)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t tid = threadIdx.x;
    const TuEnv& env = d_envs[tu];
    if (env.has_real_asm != 1u) return;

    __shared__ uint32_t s_pos[5]; // 0=fpos, 1=apos, 2=opos, 3=spos, 4=mpos
    if (tid == 0u) {
        s_pos[0] = d_offs[tu].n_funcs;
        s_pos[1] = d_offs[tu].n_aliases;
        s_pos[2] = d_offs[tu].n_ops;
        s_pos[3] = d_offs[tu].n_str_bytes;
        uint32_t mpos = d_offs[tu].n_asm_bytes;
        // Pack file-scope top_asms (e.g. .static_call.text) at start of this TU's asm slice!
        for (uint32_t k = 0; k < env.num_top_asms && k < 64u; k++) {
            uint32_t aoff = env.top_asm_offs[k];
            uint32_t alen = env.top_asm_lens[k];
            if (aoff + alen <= env.asm_text_cap) {
                for (uint32_t i = 0; i < alen; i++) d_asms[mpos + i] = env.asm_text[aoff + i];
            }
            mpos += alen;
        }
        s_pos[4] = mpos;
    }
    __syncthreads();

    const TuDesc& td = d_tus[tu];
    uint32_t nsyms = (env.num_syms <= env.max_syms) ? env.num_syms : env.max_syms;
    uint32_t ncs   = (env.custom_secs && env.num_custom_secs <= env.max_custom_secs) ? env.num_custom_secs : 0u;

    for (uint32_t j = tid; j < td.func_count; j += 256u) {
        uint32_t gidx = td.func_start + j;
        const FuncJob& fj = d_jobs[gidx];
        if ((fj.func_flags & 16u) || !(fj.func_flags & 64u)) continue;

        const char* fn_p; uint32_t fn_l;
        mini_sym_name_slice(env, d_src, fj.sym_id, fn_p, fn_l);
        uint32_t sc_len = 0;
        const char* sc_p = nullptr;
        uint8_t link = LINK_STATIC, weak = 0;
        if (fj.sym_id < nsyms) {
            const SymRec& fs = env.syms[fj.sym_id];
            link = fs.linkage;
            weak = sym_binds_weak(fs);
            if (fs.section >= SEC_FIRST_CUSTOM && (uint32_t)(fs.section - SEC_FIRST_CUSTOM) < ncs) {
                const CustomSecRec& cs = env.custom_secs[fs.section - SEC_FIRST_CUSTOM];
                sc_len = cs.name_len;
                sc_p = tu_str_ptr(env, d_src, cs.name_off);
            }
        }

        const IrFuncMeta& fm = d_meta[gidx];
        const IrOp* src_ops = d_ir_arena + fm.ir_off;
        uint32_t need_str = fn_l + sc_len;
        uint32_t need_asm = 0u;
        for (uint32_t k = 0; k < fm.ir_len; k++) {
            const IrOp& o = src_ops[k];
            if (o.op == IR_CALL_SYM || o.op == IR_MOV_RIP_GOT || o.op == IR_MOV_SYM_32S ||
                (o.op == IR_LEA_RIP_RELOC && o.r2 == REL_SYM)) {
                const char* p; uint32_t l;
                mini_sym_name_slice(env, d_src, (uint32_t)o.imm, p, l);
                need_str += l;
            } else if (o.op == IR_CLABEL) {
                need_str += (uint32_t)(o.imm >> 32);
            } else if (o.op == IR_INLINE_ASM) {
                need_asm += (uint32_t)(o.imm >> 32);
            }
        }

        uint32_t my_fpos = atomicAdd(&s_pos[0], 1u);
        uint32_t my_opos = (fm.ir_len > 0u) ? atomicAdd(&s_pos[2], fm.ir_len) : d_offs[tu].n_ops;
        uint32_t my_spos = (need_str > 0u)  ? atomicAdd(&s_pos[3], need_str)  : d_offs[tu].n_str_bytes;
        uint32_t my_mpos = (need_asm > 0u)  ? atomicAdd(&s_pos[4], need_asm)  : d_offs[tu].n_asm_bytes;

        auto push_str = [&](const char* src, uint32_t len) -> uint32_t {
            uint32_t o = my_spos;
            for (uint32_t i = 0; i < len; i++) d_strs[my_spos + i] = src[i];
            my_spos += len;
            return o;
        };

        uint32_t nm_off = push_str(fn_p, fn_l);
        uint32_t sc_off = (sc_len > 0u) ? push_str(sc_p, sc_len) : 0u;

        uint32_t op_start = my_opos;
        for (uint32_t k = 0; k < fm.ir_len; k++) {
            IrOp o = src_ops[k];
            if (o.op == IR_CALL_SYM || o.op == IR_MOV_RIP_GOT || o.op == IR_MOV_SYM_32S ||
                (o.op == IR_LEA_RIP_RELOC && o.r2 == REL_SYM)) {
                const char* p; uint32_t l;
                mini_sym_name_slice(env, d_src, (uint32_t)o.imm, p, l);
                uint32_t so = push_str(p, l);
                o.imm = ((uint64_t)l << 32) | (uint64_t)so;
            } else if (o.op == IR_CLABEL) {
                uint32_t loff = (uint32_t)(o.imm & 0xFFFFFFFFULL);
                uint32_t llen = (uint32_t)(o.imm >> 32);
                uint32_t so = push_str(tu_str_ptr(env, d_src, loff), llen);
                o.imm = ((uint64_t)llen << 32) | (uint64_t)so;
            } else if (o.op == IR_INLINE_ASM) {
                uint32_t aoff = (uint32_t)(o.imm & 0xFFFFFFFFULL);
                uint32_t alen = (uint32_t)(o.imm >> 32);
                uint32_t mo = my_mpos;
                if (aoff + alen <= env.asm_text_cap) {
                    for (uint32_t i = 0; i < alen; i++) d_asms[my_mpos + i] = env.asm_text[aoff + i];
                }
                my_mpos += alen;
                o.imm = ((uint64_t)alen << 32) | (uint64_t)mo;
            }
            d_ops[my_opos++] = o;
        }

        host_asm::MiniFuncDesc fd{};
        fd.sym_id           = fj.sym_id;
        fd.job              = gidx;
        fd.name_off         = nm_off;
        fd.name_len         = fn_l;
        fd.sec_off          = sc_off;
        fd.sec_len          = sc_len;
        fd.op_off           = op_start;
        fd.op_len           = fm.ir_len;
        fd.linkage          = link;
        fd.is_weak          = weak;
        fd.used_callee_mask = fm.used_callee_mask;
        fd.callee_save_base = fm.callee_save_base;
        d_funcs[my_fpos] = fd;
    }

    for (uint32_t s = tid; s < nsyms; s += 256u) {
        if (__ldg(&env.syms[s].is_alias) == 0u) continue;
        const SymRec& sym = env.syms[s];
        if (sym.alias_len == 0u) continue;
        const char* anm = tu_str_ptr(env, d_src, sym.alias_off);
        int32_t tsid = tu_find_sym_ro(env, d_src, env.sym_hash, fnv1a_hash(anm, sym.alias_len), anm, sym.alias_len);
        if (tsid >= 0 && (uint32_t)tsid < nsyms && (env.syms[tsid].is_referenced & 8u)) {
            const char* p; uint32_t l;
            mini_sym_name_slice(env, d_src, s, p, l);
            uint32_t my_apos = atomicAdd(&s_pos[1], 1u);
            uint32_t my_spos = atomicAdd(&s_pos[3], l + sym.alias_len);
            uint32_t no = my_spos;
            for (uint32_t i = 0; i < l; i++) d_strs[my_spos + i] = p[i];
            my_spos += l;
            uint32_t to = my_spos;
            for (uint32_t i = 0; i < sym.alias_len; i++) d_strs[my_spos + i] = anm[i];
            d_aliases[my_apos] = host_asm::MiniAliasDesc{no, l, to, sym.alias_len, sym.linkage, sym.is_weak, 0};
        }
    }
}

#if GPUCC_PARTS & GPUCC_PART_HOST  // host side, to "#endif // GPUCC_PART_HOST"
// ============================================================
// Persistent Grow-on-Demand VRAM Pool across Multi-Wave Builds
// (Eliminates 32 cudaMalloc + 32 cudaFree calls per wave!)
// ============================================================
struct DevBuf {
    void*  ptr = nullptr;
    size_t cap = 0;

    template <typename T>
    T* ensure(size_t count) {
        size_t bytes = count * sizeof(T);
        if (bytes == 0) bytes = 16;
        if (bytes > cap) {
            if (ptr) CUDA_CHECK(cudaFree(ptr));
            CUDA_CHECK(cudaMalloc(&ptr, bytes));
            cap = bytes;
        }
        return (T*)ptr;
    }
    void release() {
        if (ptr) { cudaFree(ptr); ptr = nullptr; cap = 0; }
    }
};

// GPUCC_FILL=<byte>: the buffers whose bytes are copied into the object start with this byte instead of whatever the memory held. An object that
// depends on it contains bytes nobody wrote (tests/hip/sameobj.sh compares two values).
static void fill_unwritten(void* p, size_t bytes) {
    static const int v = getenv("GPUCC_FILL") ? (int)(strtol(getenv("GPUCC_FILL"), nullptr, 0) & 255) : -1;
    if (v >= 0 && bytes) CUDA_CHECK(cudaMemset(p, v, bytes));
}

#endif
#include "gpu_seclayout.cuh"
#if GPUCC_PARTS & GPUCC_PART_HOST
struct ArchDPool {
    DevBuf pieces, piece_cnt, lay_refs, lay_tu, lay_dr, lay_sy, lay_cd, lay_mv, lay_tmp, lay_ord, lay_aat, lay_aref;
    DevBuf types, fields, params, syms, shash, thash;
    DevBuf rodata, data, drelocs, synth, envs;
    DevBuf csecs, cdata, asm_text;
    DevBuf raw_jobs, fcnt, foff, decl_scratches, deferred_decls, deferred_structs, deferred_inits;
    DevBuf def_claimed, live_def_idx, slow_structs, pend_a, pend_b;
    DevBuf giant_tus, tu_giant_idx, pre_items, pre_cnts;
    DevBuf jobs, raw_flat_jobs, job_alive, front_a, front_b, live_cnt, live_off;
    DevBuf keys_in, keys_out, vals_in, vals_out;
    DevBuf ir_arena, meta, bumps, scratches;
    DevBuf ir_facts;   // F: one fact word per op of ir_arena
    DevBuf fx_vol;     // F: what k_fx_vol found
    DevBuf ir_to_byte, code_arena, reloc_arena, opt2_pre, opt2_ctl, opt2_slot, opt2_work, opt2_keep;
    DevBuf elf_out, elf_szs, elf_offs, sym_map, elf_buf, cub_tmp;
    DevBuf mini_cnts, mini_offs, mini_funcs, mini_aliases, mini_ops, mini_strs, mini_asms;
    DevBuf vr_arena, vr_ctl;   // GPUCC_VREGS
    DevBuf parse_trace, opt_trace, sm_heavy, pch_memo;
    DevBuf par_funcs, par_chunks, job_par_id, par_ctrl, par_fallback, par_sched;
    DevBuf icf_ht, icf_keys, icf_canon, icf_has_dup, icf_ok, icf_fb, icf_stats;
    DevBuf lean_buf, lean_stats;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;

    void init_events() {
        if (!ev0) {
            CUDA_CHECK(cudaEventCreate(&ev0));
            cudaFuncSetAttribute((const void*)k_arch_d_decl_pass, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
            cudaFuncSetAttribute((const void*)k_arch_d_decl_deferred_inits, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
            cudaFuncSetAttribute((const void*)k_arch_d_decl_deferred_structs_fast, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
            gpu_prefer_max_l1(k_arch_d_decl_deferred_structs);
            gpu_prefer_max_l1(k_arch_d_decl_deferred_structs_slow);
            gpu_prefer_max_l1(k_classify_const_eval);
            gpu_prefer_max_l1(k_reach_expand_block);
            gpu_prefer_max_l1(k_arch_d_parse_lean);
            gpu_prefer_max_l1(k_arch_d_parse_to_ir<true, true>);
            gpu_prefer_max_l1(k_arch_d_opt_regalloc);
            gpu_prefer_max_l1(k_arch_d_lower_x86);
        }
        if (!ev1) CUDA_CHECK(cudaEventCreate(&ev1));
    }

    void release_all() {
        types.release(); fields.release(); params.release(); syms.release();
        pieces.release(); piece_cnt.release(); lay_refs.release(); lay_tu.release(); lay_dr.release(); lay_sy.release(); lay_cd.release(); lay_mv.release(); lay_tmp.release(); lay_ord.release(); lay_aat.release(); lay_aref.release();
        shash.release(); thash.release(); rodata.release(); data.release();
        drelocs.release(); synth.release(); envs.release();
        csecs.release(); cdata.release(); asm_text.release();
        raw_jobs.release(); fcnt.release(); foff.release(); decl_scratches.release();
        deferred_decls.release(); deferred_structs.release(); deferred_inits.release();
        def_claimed.release(); live_def_idx.release(); slow_structs.release(); pend_a.release(); pend_b.release();
        giant_tus.release(); tu_giant_idx.release(); pre_items.release(); pre_cnts.release();
        jobs.release(); raw_flat_jobs.release(); job_alive.release();
        front_a.release(); front_b.release(); live_cnt.release(); live_off.release();
        keys_in.release(); keys_out.release(); vals_in.release(); vals_out.release();
        ir_arena.release(); meta.release(); bumps.release(); scratches.release(); ir_facts.release(); fx_vol.release();
        ir_to_byte.release(); code_arena.release(); reloc_arena.release();
        opt2_pre.release(); opt2_ctl.release(); opt2_slot.release(); opt2_work.release(); opt2_keep.release();
        elf_out.release(); elf_szs.release(); elf_offs.release();
        sym_map.release(); elf_buf.release(); cub_tmp.release();
        mini_cnts.release(); mini_offs.release(); mini_funcs.release();
        mini_aliases.release(); mini_ops.release(); mini_strs.release(); mini_asms.release();
        vr_arena.release(); vr_ctl.release(); parse_trace.release(); opt_trace.release(); sm_heavy.release(); pch_memo.release();
        par_funcs.release(); par_chunks.release(); job_par_id.release();
        par_ctrl.release(); par_fallback.release(); par_sched.release();
        icf_ht.release(); icf_keys.release(); icf_canon.release();
        icf_has_dup.release(); icf_ok.release(); icf_fb.release(); icf_stats.release();
        lean_buf.release(); lean_stats.release();
        if (ev0) { cudaEventDestroy(ev0); ev0 = nullptr; }
        if (ev1) { cudaEventDestroy(ev1); ev1 = nullptr; }
    }
};

static ArchDPool g_arch_d_pool;

void gpu_arch_d_release_pool() {
    g_arch_d_pool.release_all();
}

void gpu_build_multi_pch(
    const GpuVfs& vfs,
    const std::vector<int32_t>& synth_pch_fids,
    uint32_t compile_flags,
    GpuPchContext& out_pch,
    double& out_ms)
{
    out_ms = 0.0;
    uint32_t K = (uint32_t)synth_pch_fids.size();
    if (K == 0) return;
    auto t0 = std::chrono::high_resolution_clock::now();

    std::vector<TuDesc> h_ptus(K);
    for (uint32_t k = 0; k < K; k++) {
        memset(&h_ptus[k], 0, sizeof(TuDesc));
        h_ptus[k].tu_id = k;
        h_ptus[k].vfs_file_id = synth_pch_fids[k];
    }
    TuDesc* d_ptus = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ptus, sizeof(TuDesc) * K));
    CUDA_CHECK(cudaMemcpy(d_ptus, h_ptus.data(), sizeof(TuDesc) * K, cudaMemcpyHostToDevice));

    double fe_ms = 0.0;
    gpu_run_frontend_pchs(vfs, d_ptus, K, out_pch.pch_ts, fe_ms);

    // Single-slab VRAM allocation for ALL K PCH TuEnvs (per-PCH token average + compact K>=8 sizing!)
    auto ta0 = std::chrono::high_resolution_clock::now();
    uint32_t avg_pch_toks = out_pch.pch_ts.total_tokens / (K ? K : 1u);
    bool small_pch = (avg_pch_toks < 60000u);
    bool wide_pch  = (!small_pch && K >= 8u);
    const uint32_t P_TYPES  = small_pch ? 8192  : (wide_pch ? 32768 : 49152);
    const uint32_t P_FIELDS = small_pch ? 16384 : (wide_pch ? 65536 : 98304);
    const uint32_t P_PARAMS = small_pch ? 16384 : (wide_pch ? 65536 : 98304);
    const uint32_t P_SYMS   = small_pch ? 8192  : (wide_pch ? 36864 : 49152);
    const uint32_t P_RODATA = small_pch ? (64 * 1024) : (256 * 1024);
    const uint32_t P_DATA   = small_pch ? (64 * 1024) : (256 * 1024);
    const uint32_t P_DRELOC = small_pch ? 2048  : 8192;
    const uint32_t P_SYNTH  = small_pch ? (16 * 1024) : (64 * 1024);
    const uint32_t P_ASMTXT = small_pch ? (16 * 1024) : (64 * 1024);
    const uint32_t P_JOBS   = small_pch ? 4096  : (wide_pch ? 20480 : 24576);

    auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~size_t(255u); };
    size_t off_types   = 0;
    size_t off_fields  = align256(off_types   + sizeof(TypeRec) * K * P_TYPES);
    size_t off_params  = align256(off_fields  + sizeof(FieldRec) * K * P_FIELDS);
    size_t off_rodata  = align256(off_params  + sizeof(FuncParamRec) * K * P_PARAMS);
    size_t off_drelocs = align256(off_rodata  + (size_t)K * P_RODATA);
    size_t off_synth   = align256(off_drelocs + sizeof(RelocRec) * K * P_DRELOC);
    size_t off_csecs   = align256(off_synth   + (size_t)K * P_SYNTH);
    size_t off_cdata   = align256(off_csecs   + sizeof(CustomSecRec) * K * MAX_CUSTOM_SECS_TU);
    size_t off_asmtxt  = align256(off_cdata   + sizeof(CustomDataItem) * K * MAX_CDATA_ITEMS_TU);
    size_t off_envs    = align256(off_asmtxt  + (size_t)K * P_ASMTXT);
    size_t off_jobs    = align256(off_envs    + sizeof(TuEnv) * K);
    // Group 0xFF-initialized hash tables contiguously -> ONE cudaMemsetAsync!
    size_t off_shash   = align256(off_jobs    + sizeof(FuncJob) * K * P_JOBS);
    size_t off_thash   = align256(off_shash   + sizeof(int32_t) * K * TU_SYM_HASH_CAP);
    size_t end_ff      = align256(off_thash   + sizeof(int32_t) * K * TU_SYM_HASH_CAP);
    // Group 0x00-initialized slabs contiguously -> ONE cudaMemsetAsync!
    size_t off_data    = end_ff;
    size_t off_syms    = align256(off_data    + (size_t)K * P_DATA);
    size_t off_fcnt    = align256(off_syms    + sizeof(SymRec) * K * P_SYMS);
    size_t total_slab  = align256(off_fcnt    + sizeof(uint32_t) * K);

    uint8_t* d_slab = nullptr;
    CUDA_CHECK(cudaMalloc(&d_slab, total_slab));
    out_pch.d_slab_types   = d_slab + off_types;
    out_pch.d_slab_fields  = d_slab + off_fields;
    out_pch.d_slab_params  = d_slab + off_params;
    out_pch.d_slab_rodata  = d_slab + off_rodata;
    out_pch.d_slab_drelocs = d_slab + off_drelocs;
    out_pch.d_slab_synth   = d_slab + off_synth;
    out_pch.d_slab_csecs   = d_slab + off_csecs;
    out_pch.d_slab_cdata   = d_slab + off_cdata;
    out_pch.d_slab_asmtxt  = d_slab + off_asmtxt;
    out_pch.d_pch_envs     = d_slab + off_envs;
    out_pch.d_pch_raw_jobs = d_slab + off_jobs;
    out_pch.d_slab_shash   = d_slab + off_shash;
    out_pch.d_slab_thash   = d_slab + off_thash;
    out_pch.d_slab_data    = d_slab + off_data;
    out_pch.d_slab_syms    = d_slab + off_syms;
    out_pch.d_pch_fcnt     = (uint32_t*)(d_slab + off_fcnt);

    CUDA_CHECK(cudaMemsetAsync(d_slab + off_shash, 0xFF, end_ff - off_shash));
    CUDA_CHECK(cudaMemsetAsync(d_slab + off_data,  0x00, total_slab - off_data));
    CUDA_CHECK(cudaMemsetAsync(d_slab + off_csecs, 0x00, off_cdata - off_csecs));      // an entry whose hash is 0 is free

    std::vector<TuEnv> hp(K);
    for (uint32_t k = 0; k < K; k++) {
        TuEnv& e = hp[k];
        memset(&e, 0, sizeof(e));
        e.types           = (TypeRec*)out_pch.d_slab_types     + (size_t)k * P_TYPES;   e.max_types       = P_TYPES;
        e.fields          = (FieldRec*)out_pch.d_slab_fields   + (size_t)k * P_FIELDS;  e.max_fields      = P_FIELDS;
        e.params          = (FuncParamRec*)out_pch.d_slab_params + (size_t)k * P_PARAMS; e.max_params     = P_PARAMS;
        e.syms            = (SymRec*)out_pch.d_slab_syms       + (size_t)k * P_SYMS;    e.max_syms        = P_SYMS;
        e.sym_hash        = (int32_t*)out_pch.d_slab_shash     + (size_t)k * TU_SYM_HASH_CAP;
        e.tag_hash        = (int32_t*)out_pch.d_slab_thash     + (size_t)k * TU_SYM_HASH_CAP;
        e.rodata          = (uint8_t*)out_pch.d_slab_rodata    + (size_t)k * P_RODATA;  e.rodata_cap      = P_RODATA;
        e.data            = (uint8_t*)out_pch.d_slab_data      + (size_t)k * P_DATA;    e.data_cap        = P_DATA;
        e.data_relocs     = (RelocRec*)out_pch.d_slab_drelocs  + (size_t)k * P_DRELOC;  e.max_data_relocs = P_DRELOC;
        e.synth_names     = (char*)out_pch.d_slab_synth        + (size_t)k * P_SYNTH;   e.synth_cap       = P_SYNTH;
        e.single_threaded = 1u;
        e.compile_flags   = compile_flags;
        e.tgt             = gpucc_target_cfg_ref();
        e.fx              = cf_tbaa(compile_flags) ? gpucc_fx_knobs() : (gpucc_fx_knobs() & ~FXE_TBAA);
        if (gpucc_p32_nocheck_ref()) e.fx |= FXE_P32NOCHECK;
        { const GpuccP32Form pf = gpucc_p32_form_ref(); if (gpucc_short_enums()) e.fx |= FXE_SHORT_ENUM; e.fx |= pf == P32_OFF ? FXE_P32OFF : pf == P32_34G ? FXE_P32OVF : pf == P32_10G ? (FXE_P32OVF | FXE_P32UNIT4) : 0u; }
        e.custom_secs     = (CustomSecRec*)out_pch.d_slab_csecs  + (size_t)k * MAX_CUSTOM_SECS_TU; e.max_custom_secs = MAX_CUSTOM_SECS_TU;
        e.cdata_items     = (CustomDataItem*)out_pch.d_slab_cdata + (size_t)k * MAX_CDATA_ITEMS_TU; e.max_cdata_items = MAX_CDATA_ITEMS_TU;
        e.asm_text        = (char*)out_pch.d_slab_asmtxt       + (size_t)k * P_ASMTXT;  e.asm_text_cap    = P_ASMTXT;
        e.wave_src        = out_pch.pch_ts.d_src;
        e.pch_src         = out_pch.pch_ts.d_src;
    }
    CUDA_CHECK(cudaMemcpy(out_pch.d_pch_envs, hp.data(), sizeof(TuEnv) * K, cudaMemcpyHostToDevice));

    ArchDPool& P = g_arch_d_pool;
    static bool s_pch_decl_attr_set = false;
    if (!s_pch_decl_attr_set) {
        cudaFuncSetAttribute((const void*)k_arch_d_decl_pass, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
        gpu_prefer_max_l1(k_arch_d_decl_deferred_structs);
        s_pch_decl_attr_set = true;
    }
    const uint32_t sm_cnt_p = (uint32_t)gpu_dev_info().sm_count;
    uint32_t p_struct_w = small_pch ? ((sm_cnt_p < 64u) ? sm_cnt_p : 64u) : (sm_cnt_p * 4u);
    uint32_t p_scr_cnt  = (K > p_struct_w) ? K : p_struct_w;
    DeclScratch* d_dscr = P.decl_scratches.ensure<DeclScratch>(p_scr_cnt);
    uint32_t* d_next = P.bumps.ensure<uint32_t>(24); // [8]=tu_next, [9]=def_func_cnt, [10]=def_struct_cnt, [16]=def_struct_next, [17]=def_init_cnt, [18]=def_init_next
    uint32_t max_pch_def = (out_pch.pch_ts.total_tokens / 8u) + 8192u;
    if (max_pch_def > 512u * 1024u) max_pch_def = 512u * 1024u;
    DeferredFuncDecl* d_pch_def = P.deferred_decls.ensure<DeferredFuncDecl>(max_pch_def);
    uint32_t max_pch_dstr = (out_pch.pch_ts.total_tokens / 16u) + 4096u;
    if (max_pch_dstr > 131072u) max_pch_dstr = 131072u;
    DeferredStructDef* d_pch_dstr = P.deferred_structs.ensure<DeferredStructDef>(max_pch_dstr);
    uint32_t max_pch_dinit = 8192u;
    DeferredGlobalInit* d_pch_dinit = P.deferred_inits.ensure<DeferredGlobalInit>(max_pch_dinit);
    CUDA_CHECK(cudaMemsetAsync(d_next + 8, 0, sizeof(uint32_t) * 12));
    auto ta1 = std::chrono::high_resolution_clock::now();
    bool tr_p = (getenv("GPUCC_TRACE") != nullptr);
    cudaEvent_t pe0 = nullptr, pe1 = nullptr, pe2 = nullptr, pe3 = nullptr;
    if (tr_p) {
        CUDA_CHECK(cudaEventCreate(&pe0)); CUDA_CHECK(cudaEventCreate(&pe1));
        CUDA_CHECK(cudaEventCreate(&pe2)); CUDA_CHECK(cudaEventCreate(&pe3));
        CUDA_CHECK(cudaEventRecord(pe0));
    }
    k_arch_d_decl_pass<<<K, 32>>>(
        out_pch.pch_ts, d_ptus, nullptr, K, d_next + 8,
        (TuEnv*)out_pch.d_pch_envs, (FuncJob*)out_pch.d_pch_raw_jobs, P_JOBS,
        out_pch.d_pch_fcnt, d_dscr, d_pch_def, d_next + 9, max_pch_def,
        d_pch_dstr, d_next + 10, max_pch_dstr, nullptr,
        d_pch_dinit, d_next + 17, max_pch_dinit);
    if (tr_p) CUDA_CHECK(cudaEventRecord(pe1));
    // Phase 3B-Struct: Zero-divergence 1-thread-per-block field parse + iterative SysV AMD64 layout across ALL 82 SMs!
    k_arch_d_decl_deferred_structs<<<p_struct_w, 1>>>(
        out_pch.pch_ts, d_pch_dstr, d_next + 10, max_pch_dstr, d_next + 16,
        (TuEnv*)out_pch.d_pch_envs, d_dscr);
    {   // A structure is laid out in the round after the ones it contains: as many rounds as they are nested, as long as each brings
        // some on. What is left then contains a type that never becomes complete.
        static DevBuf s_pend;
        uint32_t* const d_left = s_pend.ensure<uint32_t>((size_t)max_pch_dstr + 1u);
        uint32_t left = UINT32_MAX;
        for (uint32_t lp = 0; lp < 240u && left > 0u; lp++) {
            const bool count = lp >= 5u;      // (most are done after a few: no look at the number before)
            if (count) CUDA_CHECK(cudaMemsetAsync(d_left, 0, sizeof(uint32_t)));
            k_arch_d_layout_deferred_structs<<<sm_cnt_p * 2u, 128>>>(
                d_pch_dstr, d_next + 10, max_pch_dstr, (TuEnv*)out_pch.d_pch_envs, lp + 2u, 0u, count ? d_left + 1 : nullptr, count ? d_left : nullptr);
            if (!count) continue;
            uint32_t now = 0u;
            CUDA_CHECK(cudaMemcpy(&now, d_left, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            if (now >= left) break;
            left = now;
        }
        if (left > 0u) k_arch_d_layout_deferred_structs<<<sm_cnt_p * 2u, 128>>>(
            d_pch_dstr, d_next + 10, max_pch_dstr, (TuEnv*)out_pch.d_pch_envs, 250u, 1u);
    }
    if (tr_p) CUDA_CHECK(cudaEventRecord(pe2));
    k_arch_d_decl_deferred_funcs<<<sm_cnt_p * 16u, 32>>>(
        out_pch.pch_ts, d_pch_def, d_next + 9, max_pch_def,
        (TuEnv*)out_pch.d_pch_envs, (FuncJob*)out_pch.d_pch_raw_jobs, P_JOBS);
    k_arch_d_decl_deferred_inits<<<sm_cnt_p * 6u, 32>>>(
        out_pch.pch_ts, d_pch_dinit, nullptr, d_next + 17, max_pch_dinit, d_next + 18,
        (TuEnv*)out_pch.d_pch_envs);
    k_clear_sym_hash_ro<<<(K + 63u) / 64u, 64>>>((TuEnv*)out_pch.d_pch_envs, K);
    if (tr_p) {
        CUDA_CHECK(cudaEventRecord(pe3));
        CUDA_CHECK(cudaEventSynchronize(pe3));
        float m3a = 0, m3s = 0, m3f = 0;
        CUDA_CHECK(cudaEventElapsedTime(&m3a, pe0, pe1));
        CUDA_CHECK(cudaEventElapsedTime(&m3s, pe1, pe2));
        CUDA_CHECK(cudaEventElapsedTime(&m3f, pe2, pe3));
        double alloc_ms = std::chrono::duration<double, std::milli>(ta1 - ta0).count();
        uint32_t h_cnts[2] = {};
        CUDA_CHECK(cudaMemcpy(h_cnts, d_next + 9, sizeof(uint32_t) * 2, cudaMemcpyDeviceToHost));
        fprintf(stderr, "[TRACE-PCH-SPLIT] alloc=%.2fms | 3A=%.2fms | 3B-Struct=%.2fms(n=%u) | 3B-Func=%.2fms(n=%u)\n",
                alloc_ms, m3a, m3s, h_cnts[1], m3f, h_cnts[0]);
        fflush(stderr);
        cudaEventDestroy(pe0); cudaEventDestroy(pe1); cudaEventDestroy(pe2); cudaEventDestroy(pe3);
    }
    k_tag_pch_env_offsets<<<K, 256>>>(
        (TuEnv*)out_pch.d_pch_envs, (FuncJob*)out_pch.d_pch_raw_jobs, out_pch.d_pch_fcnt, K, P_JOBS);

    std::vector<TuEnv> hp_post(K);
    CUDA_CHECK(cudaMemcpy(hp_post.data(), out_pch.d_pch_envs, sizeof(TuEnv) * K, cudaMemcpyDeviceToHost));
    uint32_t max_syms = 0;
    for (uint32_t k = 0; k < K; k++) {
        if (hp_post[k].num_syms > max_syms) max_syms = hp_post[k].num_syms;
    }
    // Debug: GPUCC_DUMP_DIR=<dir> also writes each precompiled header's type and field tables.
    if (const char* dd = getenv("GPUCC_DUMP_DIR")) {
        for (uint32_t k = 0; k < K; k++) {
            const TuEnv& e = hp_post[k];
            auto wr = [&](const char* what, const void* dptr, size_t bytes) {
                std::vector<char> h(bytes);
                if (bytes) CUDA_CHECK(cudaMemcpy(h.data(), dptr, bytes, cudaMemcpyDeviceToHost));
                FILE* f = fopen((std::string(dd) + "/pch" + std::to_string(k) + "_" + what + ".bin").c_str(), "wb");
                if (f) { fwrite(h.data(), 1, bytes, f); fclose(f); }
            };
            wr("types",  e.types,  sizeof(TypeRec)  * (e.num_types  < e.max_types  ? e.num_types  : e.max_types));
            wr("fields", e.fields, sizeof(FieldRec) * (e.num_fields < e.max_fields ? e.num_fields : e.max_fields));
            wr("syms",   e.syms,   sizeof(SymRec)   * (e.num_syms   < e.max_syms   ? e.num_syms   : e.max_syms));
        }
    }
    // Defer copying 40-50MB pch_ts.d_src to host until rare Full-GAS fallback actually needs it (0ms on 100% of builds!)
    out_pch.h_pch_src.clear();
    cudaFree(d_ptus);

    out_pch.num_pchs     = K;
    out_pch.pch_max_jobs = P_JOBS;
    out_pch.max_pch_syms = max_syms;
    auto t1 = std::chrono::high_resolution_clock::now();
    out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (getenv("GPUCC_TRACE")) {
        fprintf(stderr, "[TRACE-PCH] Built %u PCHs in %.2fms (fe=%.2fms, decl=%.2fms, pch_toks=%u, pch_src=%.2fMB, max_syms=%u)\n",
                K, out_ms, fe_ms, out_ms - fe_ms, out_pch.pch_ts.total_tokens, out_pch.pch_ts.src_size / 1048576.0, max_syms);
        fflush(stderr);
    }
}

void gpu_release_multi_pch(GpuPchContext& p) {
    if (p.pch_ts.d_src) cudaFree(p.pch_ts.d_src);
    if (p.pch_ts.d_kind) {
        cudaFree(p.pch_ts.d_kind); cudaFree(p.pch_ts.d_off); cudaFree(p.pch_ts.d_len); cudaFree(p.pch_ts.d_val);
        cudaFree(p.pch_ts.d_flags); cudaFree(p.pch_ts.d_match); cudaFree(p.pch_ts.d_depth); cudaFree(p.pch_ts.d_line);
    }
    if (p.d_slab_types) cudaFree(p.d_slab_types);
    p.d_pch_envs = nullptr; p.d_pch_raw_jobs = nullptr; p.d_pch_fcnt = nullptr;
    p.d_slab_types = nullptr; p.d_slab_fields = nullptr; p.d_slab_params = nullptr; p.d_slab_syms = nullptr;
    p.d_slab_shash = nullptr; p.d_slab_thash = nullptr; p.d_slab_rodata = nullptr; p.d_slab_data = nullptr;
    p.d_slab_drelocs = nullptr; p.d_slab_synth = nullptr; p.d_slab_csecs = nullptr; p.d_slab_cdata = nullptr;
    p.d_slab_asmtxt = nullptr;
    p.h_pch_src.clear();
    p.pch_ts = {};
    p.num_pchs = 0;
}

// What one pass of the back end learned about per-TU table sizes, for the next pass over the same wave.
struct ArchDRetry {
    int  pass = 0;
    int  tier = 0;                 // 0: sizes by heuristics, 1: "heavy" sizes, 2: "single giant" sizes
    bool pin_started = false;
    std::vector<uint32_t> data_cap, rodata_cap, dreloc_cap, cdata_cap, asm_cap;   // per TU; empty: defaults
};

static const char* const TU_LIMIT_NAMES[11] = {
    "initialized data (bytes)", "read-only data (bytes)", "relocations in initialized data", "types",
    "struct/union members", "function parameters", "symbols", "generated symbol names (bytes)",
    "named sections", "objects in named sections", "inline assembly text (bytes)" };

static void tu_diag_text(uint32_t tu, uint32_t diag, std::vector<std::pair<uint32_t, std::string>>& errs) {
    static const struct { uint32_t bit; const char* msg; } T[] = {
        { TUD_FUNC_FAILED,   "a function is too large to compile (IR buffer, or a table of the code generator is full)" },
        { TUD_FLOAT_INIT,    "unsupported: this floating-point expression in a static initializer" },
        { TUD_COMPLEX,       "unsupported: _Complex types" },
        { TUD_LONG_DOUBLE,   "unsupported: _Float128 passed to or returned from the C library or another file (gpucc computes it in double precision), or a long double or an x87 register as an operand of an asm statement" },
        { TUD_THREAD_LOCAL,  "unsupported: __thread / _Thread_local in this place" },
        { TUD_COMPUTED_GOTO, "unsupported: computed goto (&&label, goto *expr)" },
        { TUD_SYNC_BUILTIN,  "unsupported: a __sync_* or __atomic_* builtin gpucc does not have, or an atomic object that is no integer, pointer or floating type of 1, 2, 4 or 8 bytes" },
        { TUD_MS_STRUCT,     "unsupported: __attribute__((ms_struct)) layout" },
        { TUD_VA_ARG_AGG,    "unsupported: va_arg of this struct or union type" },
        { TUD_VLA,           "unsupported: this use of a variable-length array" },
        { TUD_PACKED_BITFIELD, "unsupported: a packed bit-field that spans more bytes than its type has" },
        { TUD_INTRINSIC,     "unsupported: an SSE/AVX intrinsic (_mm_*) whose header is not included or that gpucc does not have, or one with an immediate operand that is no constant" },
        { TUD_PARAMS,        "a function with more parameters, or a call with more arguments, than gpucc can handle (about 250 and 1000)" },
        { TUD_ASM_LONG,      "unsupported: an inline asm statement longer than 16 KB" },
        { TUD_P32_PLACE,     "__attribute__((gpucc_ptr32)) must stand directly after the `*` it applies to" },
        { TUD_P32_INIT,      "a 32-bit pointer (gpucc_ptr32) in a static initializer can only be null: set it when the program runs" },
        { TUD_P32_PTR,       "the address of a 32-bit pointer (gpucc_ptr32) is used as the address of an ordinary pointer, or the other way round" },
        { TUD_INT128,        "unsupported: this use of __int128 (switch, bit-field, inline asm operand, overflow builtin, or an initializer that is no plain constant expression)" },
        { TUD_DESIG,         "a designator in an initializer that names no element or member of the object, or (unsupported) ranges that select more than 256 separate places of an automatic object" },
        { TUD_CONST_INIT,    "unsupported: this expression in a static initializer" },
        { TUD_CTORS,         "too many functions with __attribute__((constructor)) or destructor in one file (32)" },
        { TUD_ALIGN,         "unsupported: an alignment of more than 32768 bytes" },
        { TUD_MS_ABI,        "unsupported: a call or a definition of a function with __attribute__((ms_abi))" },
        { TUD_TOP_ASM,       "too many file-scope asm statements between other uses of inline assembly" },
    };
    for (const auto& t : T) if (diag & t.bit) errs.push_back({tu, t.msg});
}

static int g_obj_opts = 0;
static uint32_t g_visibility = 0;            // -fvisibility=: a VIS_* value, 0 for default
void gpu_backend_set_visibility(uint32_t v) { g_visibility = v; }
static bool g_implicit_functions = false;   // -std=gnu89 and its like: a call of an undeclared name declares `int name()`
void gpu_backend_set_implicit_functions(bool on) { g_implicit_functions = on; }
void gpu_backend_set_obj_opts(int mode) { g_obj_opts = mode; }

static bool arch_d_backend_pass(
    const TokenStreamSoA& ts,
    TuDesc* d_tus, uint32_t num_tus,
    CompileProfile& prof,
    CompiledObjResult& out,
    uint32_t compile_flags,
    const GpuPchContext* pch,
    const int8_t* d_tu_pch_id,
    ArchDRetry& rt);

void gpu_run_backend_arch_d(
    const TokenStreamSoA& ts,
    TuDesc* d_tus, uint32_t num_tus,
    CompileProfile& prof,
    CompiledObjResult& out,
    uint32_t compile_flags,
    const GpuPchContext* pch,
    const int8_t* d_tu_pch_id)
{
    // A pass returns false when a per-TU table was too small and it has put larger sizes in `rt`.
    ArchDRetry rt;
    while (!arch_d_backend_pass(ts, d_tus, num_tus, prof, out, compile_flags, pch, d_tu_pch_id, rt)) rt.pass++;
}

static bool arch_d_backend_pass(
    const TokenStreamSoA& ts,
    TuDesc* d_tus, uint32_t num_tus,
    CompileProfile& prof,
    CompiledObjResult& out,
    uint32_t compile_flags,
    const GpuPchContext* pch,
    const int8_t* d_tu_pch_id,
    ArchDRetry& rt)
{
    ArchDPool& P = g_arch_d_pool;
    P.init_events();

    bool use_pch = (pch && pch->num_pchs > 0 && d_tu_pch_id != nullptr);
    TokenStreamSoA pch_ts{};
    if (use_pch) pch_ts = pch->pch_ts;

    uint32_t avg_tok = ts.total_tokens / (num_tus ? num_tus : 1);
    bool heavy_tu = (avg_tok > 120000) || (use_pch && pch->max_pch_syms > 6000) || (num_tus <= 8 && ts.total_tokens > 200000);
    bool single_giant = (num_tus <= 8 && ts.total_tokens > 200000);
    if (rt.tier >= 1) heavy_tu = true;
    if (rt.tier >= 2) single_giant = true;
    bool wide_heavy = heavy_tu && !single_giant && (num_tus >= 200);
    const uint32_t MAX_TYPES_TU   = single_giant ? 65536 : (wide_heavy ? 32768 : (heavy_tu ? 49152 : 8192));
    const uint32_t MAX_FIELDS_TU  = single_giant ? 131072 : (wide_heavy ? 57344 : (heavy_tu ? 98304 : 16384));
    const uint32_t MAX_PARAMS_TU  = single_giant ? 131072 : (wide_heavy ? 49152 : (heavy_tu ? 98304 : 16384));
    const uint32_t MAX_SYMS_TU    = single_giant ? 65536 : (wide_heavy ? 40960 : (heavy_tu ? 49152 : 8192));
    const uint32_t MAX_RODATA_TU  = single_giant ? (8 * 1024 * 1024) : (wide_heavy ? (192 * 1024) : (256 * 1024));
    // (-fprofile keeps its counter records in .data: 48 bytes per function, loop and `if`)
    const uint32_t MAX_DATA_TU    = single_giant ? (8 * 1024 * 1024) : (wide_heavy ? (512 * 1024) : (640 * 1024))
                                  * (prof_host().instrument ? (num_tus <= 256u ? 6u : 2u) : 1u);
    const uint32_t MAX_DRELOC_TU  = single_giant ? 65536 : (heavy_tu ? 16384 : 4096);
    const uint32_t MAX_SYNTH_TU   = single_giant ? (1024 * 1024) : (64 * 1024);
    const uint32_t MAX_ASM_TXT_TU = (compile_flags & CF_KERNEL_MODEL) ? (wide_heavy ? (256 * 1024) : (512 * 1024)) : (16 * 1024);
    const uint32_t MAX_JOBS_TU    = wide_heavy ? 20480 : (heavy_tu ? 28672 : 4096);

    TypeRec*      d_all_types   = P.types.ensure<TypeRec>((size_t)num_tus * MAX_TYPES_TU);
    FieldRec*     d_all_fields  = P.fields.ensure<FieldRec>((size_t)num_tus * MAX_FIELDS_TU);
    FuncParamRec* d_all_params  = P.params.ensure<FuncParamRec>((size_t)num_tus * MAX_PARAMS_TU);
    SymRec*       d_all_syms    = P.syms.ensure<SymRec>((size_t)num_tus * MAX_SYMS_TU);
    int32_t*      d_all_shash   = P.shash.ensure<int32_t>((size_t)num_tus * TU_SYM_HASH_CAP);
    int32_t*      d_all_thash   = P.thash.ensure<int32_t>((size_t)num_tus * TU_SYM_HASH_CAP);
    // .data, .rodata and the data relocations may have a larger arena for individual TUs (ArchDRetry):
    // a TU's arena starts at tu_*_off[t] and holds tu_*_cap[t]; the last entry of *_off is the total.
    std::vector<uint32_t> tu_ro_cap(num_tus, MAX_RODATA_TU), tu_da_cap(num_tus, MAX_DATA_TU), tu_dr_cap(num_tus, MAX_DRELOC_TU), tu_cd_cap(num_tus, MAX_CDATA_ITEMS_TU), tu_as_cap(num_tus, MAX_ASM_TXT_TU);
    std::vector<size_t>   tu_ro_off(num_tus + 1), tu_da_off(num_tus + 1), tu_dr_off(num_tus + 1), tu_cd_off(num_tus + 1), tu_as_off(num_tus + 1);
    for (uint32_t t = 0; t < num_tus; t++) {
        if (t < rt.rodata_cap.size() && rt.rodata_cap[t] > tu_ro_cap[t]) tu_ro_cap[t] = rt.rodata_cap[t];
        if (t < rt.data_cap.size()   && rt.data_cap[t]   > tu_da_cap[t]) tu_da_cap[t] = rt.data_cap[t];
        if (t < rt.dreloc_cap.size() && rt.dreloc_cap[t] > tu_dr_cap[t]) tu_dr_cap[t] = rt.dreloc_cap[t];
        tu_ro_off[t + 1] = tu_ro_off[t] + tu_ro_cap[t];
        tu_da_off[t + 1] = tu_da_off[t] + tu_da_cap[t];
        if (t < rt.cdata_cap.size()  && rt.cdata_cap[t]  > tu_cd_cap[t]) tu_cd_cap[t] = rt.cdata_cap[t];
        tu_dr_off[t + 1] = tu_dr_off[t] + tu_dr_cap[t];
        if (t < rt.asm_cap.size()    && rt.asm_cap[t]    > tu_as_cap[t]) tu_as_cap[t] = rt.asm_cap[t];
        tu_cd_off[t + 1] = tu_cd_off[t] + tu_cd_cap[t];
        tu_as_off[t + 1] = tu_as_off[t] + tu_as_cap[t];
    }
    uint8_t*      d_all_rodata  = P.rodata.ensure<uint8_t>(tu_ro_off[num_tus]);
    uint8_t*      d_all_data    = P.data.ensure<uint8_t>(tu_da_off[num_tus]);
    RelocRec*     d_all_drelocs = P.drelocs.ensure<RelocRec>(tu_dr_off[num_tus]);
    char*         d_all_synth   = P.synth.ensure<char>((size_t)num_tus * MAX_SYNTH_TU);
    CustomSecRec* d_all_csecs   = P.csecs.ensure<CustomSecRec>((size_t)num_tus * MAX_CUSTOM_SECS_TU);
    CustomDataItem* d_all_cdata = P.cdata.ensure<CustomDataItem>(tu_cd_off[num_tus]);
    char*         d_all_asm_txt = P.asm_text.ensure<char>(tu_as_off[num_tus]);
    TuEnv*        d_envs        = P.envs.ensure<TuEnv>(num_tus);
    CUDA_CHECK(cudaMemsetAsync(d_all_csecs, 0, sizeof(CustomSecRec) * (size_t)num_tus * MAX_CUSTOM_SECS_TU));   // an entry whose hash is 0 is free
    fill_unwritten(d_all_rodata, tu_ro_off[num_tus]);
    fill_unwritten(d_all_synth, (size_t)num_tus * MAX_SYNTH_TU);
    fill_unwritten(d_all_asm_txt, tu_as_off[num_tus]);

    // places handed out in .rodata, .data and .bss (gpu_seclayout.cuh); GPUCC_SAME_OBJECT=0: no log, the layout depends on timing
    static const bool same_object = !(getenv("GPUCC_SAME_OBJECT") && getenv("GPUCC_SAME_OBJECT")[0] == '0');
    const uint32_t piece_cap = (uint32_t)std::min<size_t>((size_t)ts.total_tokens / 2u + (size_t)num_tus * 4096u + 65536u, 16u << 20);
    SecPiece*     d_pieces      = same_object ? P.pieces.ensure<SecPiece>(piece_cap) : nullptr;
    uint32_t*     d_piece_cnt   = P.piece_cnt.ensure<uint32_t>(4);
    CUDA_CHECK(cudaMemsetAsync(d_piece_cnt, 0, sizeof(uint32_t) * 4));

    auto be_t0 = std::chrono::high_resolution_clock::now();
    // When use_pch is true, k_clone_pch_envs fills shash/thash AND zeroes ONLY unused tails [ns..max_syms) & [dsz..data_cap)!
    // Eliminates 1.91 GB of redundant synchronous cudaMemset per wave on Linux!
    if (!use_pch) {
        CUDA_CHECK(cudaMemsetAsync(d_all_shash, 0xFF, (size_t)num_tus * TU_SYM_HASH_CAP * sizeof(int32_t)));
        CUDA_CHECK(cudaMemsetAsync(d_all_thash, 0xFF, (size_t)num_tus * TU_SYM_HASH_CAP * sizeof(int32_t)));
        CUDA_CHECK(cudaMemsetAsync(d_all_data,  0x00, tu_da_off[num_tus]));
        CUDA_CHECK(cudaMemsetAsync(d_all_syms,  0x00, (size_t)num_tus * MAX_SYMS_TU * sizeof(SymRec)));
    }

    std::vector<TuEnv> h_envs(num_tus);
    for (uint32_t t = 0; t < num_tus; t++) {
        TuEnv& e = h_envs[t];
        memset(&e, 0, sizeof(e));
        e.types           = d_all_types   + (size_t)t * MAX_TYPES_TU;   e.max_types       = MAX_TYPES_TU;
        e.fields          = d_all_fields  + (size_t)t * MAX_FIELDS_TU;  e.max_fields      = MAX_FIELDS_TU;
        e.params          = d_all_params  + (size_t)t * MAX_PARAMS_TU;  e.max_params      = MAX_PARAMS_TU;
        e.syms            = d_all_syms    + (size_t)t * MAX_SYMS_TU;    e.max_syms        = MAX_SYMS_TU;
        e.sym_hash        = d_all_shash   + (size_t)t * TU_SYM_HASH_CAP;
        e.tag_hash        = d_all_thash   + (size_t)t * TU_SYM_HASH_CAP;
        e.rodata          = d_all_rodata  + tu_ro_off[t];  e.rodata_cap      = tu_ro_cap[t];
        e.data            = d_all_data    + tu_da_off[t];  e.data_cap        = tu_da_cap[t];
        e.data_relocs     = d_all_drelocs + tu_dr_off[t];  e.max_data_relocs = tu_dr_cap[t];
        e.synth_names     = d_all_synth   + (size_t)t * MAX_SYNTH_TU;   e.synth_cap       = MAX_SYNTH_TU;
        e.pieces = d_pieces; e.piece_cnt = d_piece_cnt; e.piece_cap = piece_cap; e.tu_index = t;
        e.single_threaded = 1u;
        e.compile_flags   = compile_flags;
        e.tgt             = gpucc_target_cfg_ref();
        e.fx              = cf_tbaa(compile_flags) ? gpucc_fx_knobs() : (gpucc_fx_knobs() & ~FXE_TBAA);
        if (gpucc_p32_nocheck_ref()) e.fx |= FXE_P32NOCHECK;
        { const GpuccP32Form pf = gpucc_p32_form_ref(); if (gpucc_short_enums()) e.fx |= FXE_SHORT_ENUM; e.fx |= pf == P32_OFF ? FXE_P32OFF : pf == P32_34G ? FXE_P32OVF : pf == P32_10G ? (FXE_P32OVF | FXE_P32UNIT4) : 0u; }
        e.custom_secs     = d_all_csecs   + (size_t)t * MAX_CUSTOM_SECS_TU; e.max_custom_secs = MAX_CUSTOM_SECS_TU;
        e.cdata_items     = d_all_cdata   + tu_cd_off[t]; e.max_cdata_items = tu_cd_cap[t];
        e.asm_text        = d_all_asm_txt + tu_as_off[t];     e.asm_text_cap    = tu_as_cap[t];
        e.wave_src        = ts.d_src;
        e.pch_src         = pch_ts.d_src;
    }
    prof_fill_envs(h_envs.data(), num_tus);   // -fprofile / -fprofile-use
    CUDA_CHECK(cudaMemcpy(d_envs, h_envs.data(), sizeof(TuEnv) * num_tus, cudaMemcpyHostToDevice));

    float fms = 0;
    FuncJob*     d_raw_jobs       = P.raw_jobs.ensure<FuncJob>((size_t)num_tus * MAX_JOBS_TU);
    uint32_t*    d_fcnt           = P.fcnt.ensure<uint32_t>(num_tus + 1);
    uint32_t*    d_foff           = P.foff.ensure<uint32_t>(num_tus + 1);
    const uint32_t sm_cnt         = (uint32_t)gpu_dev_info().sm_count;
    uint32_t     max_decl_w       = sm_cnt * 7u;
    uint32_t     decl_workers     = (num_tus < max_decl_w) ? num_tus : max_decl_w;
    if (decl_workers < 1) decl_workers = 1;
    uint32_t     struct_workers   = sm_cnt * 16u; // 16 blocks/SM = 1,312 zero-divergence workers across 82 SMs!
    uint32_t     scr_cnt          = (decl_workers > struct_workers) ? decl_workers : struct_workers;
    DeclScratch* d_decl_scratches = P.decl_scratches.ensure<DeclScratch>(scr_cnt);
    uint32_t     max_deferred     = (ts.total_tokens / 12u) + num_tus * 32u + 8192u;
    if (max_deferred > 4000000u) max_deferred = 4000000u;
    DeferredFuncDecl* d_deferred  = P.deferred_decls.ensure<DeferredFuncDecl>(max_deferred);
    uint32_t     max_def_structs  = (ts.total_tokens / 16u) + num_tus * 16u + 4096u;
    if (max_def_structs > 1000000u) max_def_structs = 1000000u;
    DeferredStructDef* d_def_structs = P.deferred_structs.ensure<DeferredStructDef>(max_def_structs);
    uint32_t     max_def_inits    = num_tus * 64u + 16384u;
    if (max_def_inits > 262144u) max_def_inits = 262144u;
    DeferredGlobalInit* d_def_inits = P.deferred_inits.ensure<DeferredGlobalInit>(max_def_inits);
    uint32_t*    d_bumps          = P.bumps.ensure<uint32_t>(48); // [8..23]=counters, [24..31]=3A trace, [32..39]=3Bi trace
    uint32_t*    d_slow_structs   = P.slow_structs.ensure<uint32_t>(max_def_structs);
    uint32_t*    d_pend_a         = P.pend_a.ensure<uint32_t>(max_def_structs);
    uint32_t*    d_pend_b         = P.pend_b.ensure<uint32_t>(max_def_structs);
    CUDA_CHECK(cudaMemsetAsync(d_fcnt, 0, (num_tus + 1) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemsetAsync(d_bumps + 8, 0, sizeof(uint32_t) * 32));

    // LPT order for Decl pass (largest TUs start first across SMs!) + Select Giant TUs for Multi-Warp Pre-Scan!
    uint32_t* d_tu_order = nullptr;
    uint32_t  n_giant = 0u;
    uint32_t* d_giant_tus = nullptr;
    int32_t*  d_tu_giant_idx = nullptr;
    PreDeclItem* d_pre_items = nullptr;
    uint32_t* d_pre_cnts = nullptr;
    uint32_t giant_thresh = (num_tus <= 8u) ? 32000u : ((compile_flags & CF_KERNEL_MODEL) ? 100000u : 40000u);
    std::vector<uint32_t> h_giant_tus;
    if (num_tus > 1) {
        uint32_t* d_tk_in  = P.keys_in.ensure<uint32_t>(num_tus);
        uint32_t* d_tk_out = P.keys_out.ensure<uint32_t>(num_tus);
        uint32_t* d_tv_in  = P.vals_in.ensure<uint32_t>(num_tus);
        uint32_t* d_tv_out = P.vals_out.ensure<uint32_t>(num_tus);
        k_extract_tu_toks<<<(num_tus + 63) / 64, 64>>>(d_tus, num_tus, d_tk_in, d_tv_in);
        size_t tb_ds = 0;
        CUDA_CHECK(cub::DeviceRadixSort::SortPairsDescending(nullptr, tb_ds, d_tk_in, d_tk_out, d_tv_in, d_tv_out, num_tus));
        void* dt = P.cub_tmp.ensure<uint8_t>(tb_ds + 16);
        CUDA_CHECK(cub::DeviceRadixSort::SortPairsDescending(dt, tb_ds, d_tk_in, d_tk_out, d_tv_in, d_tv_out, num_tus));
        d_tu_order = d_tv_out;
        uint32_t top_n = (num_tus < MAX_GIANT_TUS) ? num_tus : MAX_GIANT_TUS;
        uint32_t h_top_toks[MAX_GIANT_TUS], h_top_tus[MAX_GIANT_TUS];
        CUDA_CHECK(cudaMemcpy(h_top_toks, d_tk_out, sizeof(uint32_t) * top_n, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_top_tus,  d_tv_out, sizeof(uint32_t) * top_n, cudaMemcpyDeviceToHost));
        for (uint32_t i = 0; i < top_n; i++) {
            if (h_top_toks[i] >= giant_thresh) h_giant_tus.push_back(h_top_tus[i]);
            else break;
        }
    } else if (num_tus == 1 && ts.total_tokens >= giant_thresh) {
        h_giant_tus.push_back(0u);
    }
    n_giant = (uint32_t)h_giant_tus.size();
    if (n_giant > 0u) {
        std::vector<int32_t> h_gmap(num_tus, -1);
        for (uint32_t g = 0; g < n_giant; g++) h_gmap[h_giant_tus[g]] = (int32_t)g;
        d_giant_tus    = P.giant_tus.ensure<uint32_t>(n_giant);
        d_tu_giant_idx = P.tu_giant_idx.ensure<int32_t>(num_tus);
        d_pre_items    = P.pre_items.ensure<PreDeclItem>((size_t)n_giant * GIANT_W * MAX_PRE_PER_CHUNK);
        d_pre_cnts     = P.pre_cnts.ensure<uint32_t>(n_giant * GIANT_W);
        CUDA_CHECK(cudaMemcpyAsync(d_giant_tus, h_giant_tus.data(), sizeof(uint32_t) * n_giant, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpyAsync(d_tu_giant_idx, h_gmap.data(), sizeof(int32_t) * num_tus, cudaMemcpyHostToDevice));
    }

    // Debug: GPUCC_DUMP_DIR=<dir> also writes the back end's state after each stage (per-TU type,
    // field, parameter and symbol tables, data sections, job records, IR per function, code), to
    // find the first stage whose output differs between two runs.
    const char* be_dd = getenv("GPUCC_DUMP_DIR");
    auto be_wr = [&](const std::string& name, const void* dptr, size_t bytes) {
        std::vector<char> h(bytes);
        if (bytes) CUDA_CHECK(cudaMemcpy(h.data(), dptr, bytes, cudaMemcpyDeviceToHost));
        FILE* f = fopen((std::string(be_dd) + "/" + name).c_str(), "wb");
        if (f) { fwrite(h.data(), 1, bytes, f); fclose(f); }
    };
    const uint32_t* be_dump_facts = nullptr;   // F: set once the facts array exists; dumped next to the IR
    auto be_dump = [&](const char* stage, const FuncJob* dj, uint32_t nj, const IrFuncMeta* dm, const IrOp* dir, const uint8_t* dcode) {
        if (!be_dd) return;
        const char* only_s = getenv("GPUCC_DUMP_TU_IDX");
        const int only = only_s ? atoi(only_s) : -1;   // -1: every TU, -2: none in this wave
        if (only == -2) return;
        // GPUCC_DUMP_STAGES=<list>, e.g. "1decl,3ir": the device synchronisation a dump needs can
        // hide a timing-dependent fault, so allow dumping only some stages.
        if (const char* stg = getenv("GPUCC_DUMP_STAGES")) { if (!strstr(stg, stage)) return; }
        CUDA_CHECK(cudaDeviceSynchronize());
        std::string st = std::string("be_") + stage + "_";
        std::vector<TuEnv> he(num_tus);
        CUDA_CHECK(cudaMemcpy(he.data(), d_envs, sizeof(TuEnv) * num_tus, cudaMemcpyDeviceToHost));
        for (uint32_t t = 0; t < num_tus; t++) {
            if (only >= 0 && t != (uint32_t)only) continue;
            const TuEnv& e = he[t];
            std::string pt = st + "tu" + std::to_string(t) + "_";
            uint32_t cnt[10] = { e.num_types, e.num_fields, e.num_params, e.num_syms, e.rodata_size, e.data_size,
                                 e.bss_size, e.num_data_relocs, e.synth_used, e.num_cdata_items };
            FILE* f = fopen((std::string(be_dd) + "/" + pt + "counts.bin").c_str(), "wb");
            if (f) { fwrite(cnt, 1, sizeof(cnt), f); fclose(f); }
            be_wr(pt + "types.bin",  e.types,  sizeof(TypeRec) * (e.num_types < e.max_types ? e.num_types : e.max_types));
            be_wr(pt + "fields.bin", e.fields, sizeof(FieldRec) * (e.num_fields < e.max_fields ? e.num_fields : e.max_fields));
            be_wr(pt + "params.bin", e.params, sizeof(FuncParamRec) * (e.num_params < e.max_params ? e.num_params : e.max_params));
            be_wr(pt + "syms.bin",   e.syms,   sizeof(SymRec) * (e.num_syms < e.max_syms ? e.num_syms : e.max_syms));
            be_wr(pt + "rodata.bin", e.rodata, e.rodata_size < e.rodata_cap ? e.rodata_size : e.rodata_cap);
            be_wr(pt + "data.bin",   e.data,   e.data_size < e.data_cap ? e.data_size : e.data_cap);
            be_wr(pt + "drelocs.bin", e.data_relocs, sizeof(RelocRec) * (e.num_data_relocs < e.max_data_relocs ? e.num_data_relocs : e.max_data_relocs));
        }
        if (dj && nj) {
            std::vector<FuncJob> hj(nj);
            CUDA_CHECK(cudaMemcpy(hj.data(), dj, sizeof(FuncJob) * nj, cudaMemcpyDeviceToHost));
            FILE* f = fopen((std::string(be_dd) + "/" + st + "jobs.bin").c_str(), "wb");
            if (f) { fwrite(hj.data(), 1, sizeof(FuncJob) * nj, f); fclose(f); }
            std::vector<IrFuncMeta> hm(nj);
            if (dm) {
                CUDA_CHECK(cudaMemcpy(hm.data(), dm, sizeof(IrFuncMeta) * nj, cudaMemcpyDeviceToHost));
                f = fopen((std::string(be_dd) + "/" + st + "meta.bin").c_str(), "wb");
                if (f) { fwrite(hm.data(), 1, sizeof(IrFuncMeta) * nj, f); fclose(f); }
            }
            for (uint32_t j = 0; j < nj; j++) {
                if (only >= 0 && hj[j].tu_id != (uint32_t)only) continue;
                std::string pf = st + "f" + std::to_string(j) + "_tu" + std::to_string(hj[j].tu_id) + "_sym" + std::to_string(hj[j].sym_id);
                if (dm && dir && hm[j].ir_len && hm[j].ir_len < (1u << 24)) be_wr(pf + "_ir.bin", dir + hm[j].ir_off, sizeof(IrOp) * hm[j].ir_len);
                if (dm && dir && be_dump_facts && hm[j].ir_len && hm[j].ir_len < (1u << 24)) be_wr(pf + "_fx.bin", be_dump_facts + hm[j].ir_off, sizeof(uint32_t) * hm[j].ir_len);
                if (dcode && hj[j].code_len && hj[j].code_len < (1u << 24)) be_wr(pf + "_code.bin", dcode + hj[j].code_off, hj[j].code_len);
            }
        }
    };
    bool tr = (getenv("GPUCC_TRACE") != nullptr);
    // Start background pinned-host alloc NOW (all PCH + Frontend + ArchDPool cudaMallocs are DONE -> zero lock contention!)
    if (out.start_bg_pin && !rt.pin_started) { rt.pin_started = true; out.start_bg_pin(); }

    // Per-TU table check, run after the declaration pass and again after code generation. Returns
    // 0: all fine, or errors were recorded in out.errors and the pass goes on (the TUs' objects are
    // not to be used); 1: rt holds larger sizes, the caller must return false to rerun the wave.
    const bool force_retry = (getenv("GPUCC_FORCE_RETRY") != nullptr);   // testing: exercise the rerun path
    auto check_tu_limits = [&](bool final_check) -> int {
        uint32_t h_fl[2] = {0, 0};
        CUDA_CHECK(cudaMemsetAsync(d_bumps + 40, 0, sizeof(uint32_t) * 2));
        if (final_check) k_unsup_vars<<<num_tus, 256>>>(d_envs);
        k_check_tu_limits<<<(num_tus + 63u) / 64u, 64>>>(d_envs, num_tus, d_bumps + 40);
        CUDA_CHECK(cudaMemcpy(h_fl, d_bumps + 40, sizeof(uint32_t) * 2, cudaMemcpyDeviceToHost));
        if (force_retry && rt.pass == 0 && final_check) { rt.data_cap.assign(num_tus, MAX_DATA_TU + 4096u); return 1; }
        if (h_fl[0] == 0u && (h_fl[1] == 0u || !final_check)) return 0;
        std::vector<TuEnv> he(num_tus);
        CUDA_CHECK(cudaMemcpy(he.data(), d_envs, sizeof(TuEnv) * num_tus, cudaMemcpyDeviceToHost));
        static const uint32_t ARENA_HARD_MAX = 1024u * 1024u * 1024u;   // per TU, .data or .rodata
        bool grow = false, hard = false, tier_up = false;
        std::vector<std::pair<uint32_t, std::string>> errs;
        for (uint32_t t = 0; t < num_tus; t++) {
            const TuEnv& e = he[t];
            uint32_t m = tu_limit_mask(e);
            if (!m) continue;
            const uint32_t used[11] = { e.data_size, e.rodata_size, e.num_data_relocs, e.num_types, e.num_fields, e.num_params,
                                        e.num_syms, e.synth_used, e.num_custom_secs, e.num_cdata_items, e.asm_text_used };
            const uint32_t caps[11] = { e.data_cap, e.rodata_cap, e.max_data_relocs, e.max_types, e.max_fields, e.max_params,
                                        e.max_syms, e.synth_cap, e.max_custom_secs, e.max_cdata_items, e.asm_text_cap };
            for (int k = 0; k < 11; k++) {
                if (!(m & (1u << k))) continue;
                // Tables with a per-TU size: 0, 1, 10 (bytes, the need is known or nearly), 2, 9 (entries, counting stops at the cap).
                std::vector<uint32_t>* v = (k == 0) ? &rt.data_cap : (k == 1) ? &rt.rodata_cap : (k == 2) ? &rt.dreloc_cap : (k == 9) ? &rt.cdata_cap : (k == 10) ? &rt.asm_cap : nullptr;
                bool by_bytes = (k <= 1 || k == 10);
                uint32_t hard_max = (k <= 1) ? ARENA_HARD_MAX : (k == 2) ? (1u << 26) : (k == 9) ? (1u << 20) : (k == 10) ? (64u << 20) : caps[k];
                // Types, members, parameters, symbols, names: sized for the whole wave by tier.
                bool tiered = (k >= 3 && k <= 7);
                bool can = v ? ((k <= 1) ? (used[k] <= hard_max) : (caps[k] < hard_max))
                             : (tiered && (rt.tier == 0 || (rt.tier == 1 && num_tus <= 16u)));
                if (rt.pass >= 8) can = false;
                if (!can) {
                    hard = true;
                    char b[256];
                    snprintf(b, sizeof(b), "per-file limit exceeded: %s: %s%u, limit %u%s", TU_LIMIT_NAMES[k],
                             (used[k] > caps[k]) ? "" : "at least ", used[k], hard_max,
                             (tiered && num_tus > 16u) ? " (the limit is higher when at most 16 files are compiled per batch: --batch-size)" : "");
                    errs.push_back({t, b});
                } else if (v) {
                    grow = true;
                    if (v->size() < num_tus) v->resize(num_tus, 0u);
                    uint64_t want = (k <= 1) ? (((uint64_t)used[k] + used[k] / 8u + 65536u) & ~(uint64_t)65535u) : (uint64_t)caps[k] * 4u;
                    if (want > hard_max) want = hard_max;
                    if (want > (*v)[t]) (*v)[t] = (uint32_t)want;
                } else {
                    tier_up = true;
                }
            }
        }
        if (!hard && (grow || tier_up)) {
            if (tier_up) rt.tier++;
            if (tr) { fprintf(stderr, "[TRACE] per-TU table overflow (mask 0x%x): rerunning the wave with larger tables (pass %d, tier %d)\n", h_fl[0], rt.pass + 1, rt.tier); fflush(stderr); }
            return 1;
        }
        // Errors are recorded once, by the final check.
        if (!final_check) return 0;
        out.errors.insert(out.errors.end(), errs.begin(), errs.end());
        for (uint32_t t = 0; t < num_tus; t++) {
            static const struct { uint32_t bit; const char* msg; } DEEP[] = {
                { DEEP_TYPE, "more than about 30 levels of structures or parentheses in one declaration" }, { DEEP_DIMS, "more than 12 dimensions in one declarator" },
                { DEEP_INIT, "an initializer of a static object with more than 16 levels" }, { DEEP_ANON, "more than 32 anonymous structures or unions in each other" },
            };
            for (const auto& d : DEEP) if (he[t].deep & d.bit) out.errors.push_back({t, std::string("a limit of gpucc: ") + d.msg});
            tu_diag_text(t, he[t].deep ? he[t].diag & ~(uint32_t)TUD_PARAMS : he[t].diag, out.errors);
            auto name_at = [&](const uint32_t* u) {
                const uint32_t off = u[0], len = std::min(u[1], 200u); std::string name(len, '?');
                const char* const src = (off & 0x80000000u) ? he[t].synth_names : (off & 0x40000000u) ? he[t].pch_src : (he[t].wave_src ? he[t].wave_src : ts.d_src);
                if (src && len) CUDA_CHECK(cudaMemcpy(&name[0], src + (off & 0x3FFFFFFFu), len, cudaMemcpyDeviceToHost));
                for (char c : name) if (!isalnum((unsigned char)c) && c != '_' && c != '$') { name.clear(); break; }
                return name.empty() ? std::string() : " ('" + name + "')";
            };
            if (he[t].diag & TUD_BUILTIN) out.errors.push_back({t, "unsupported" + name_at(he[t].nobi) + ": a __builtin_* function that gpucc does not implement"});
            if (he[t].diag & TUD_VECTOR) out.errors.push_back({t, "unsupported" + name_at(he[t].unsup) + ": a type with __attribute__((vector_size)), or with a mode gpucc does not have (vectors, XF, TF, HF, complex) or that does not fit the declaration"});
            for (uint32_t k = 0; k < 2u; k++) {   // undeclared names
                const bool nested = (he[t].diag & TUD_UNDECLARED) && he[t].undecl[3] == UNDECL_NESTED_FN;
                if (nested) { if (k) out.errors.push_back({t, "unsupported: nested function"}); continue; }   // (and not what it makes undeclared)
                if (!(he[t].diag & (k ? TUD_UNDECLARED : TUD_UNDECL_FUNC))) continue;
                const uint32_t off = he[t].undecl[2u * k], raw = he[t].undecl[2u * k + 1u] & ~UNDECL_MEMBER, len = raw < 200u ? raw : 200u;
                const char* const src = (off & 0x80000000u) ? he[t].synth_names : (off & 0x40000000u) ? he[t].pch_src : (he[t].wave_src ? he[t].wave_src : ts.d_src);
                std::string name(len, '?');
                if (src && len) CUDA_CHECK(cudaMemcpy(&name[0], src + (off & 0x3FFFFFFFu), len, cudaMemcpyDeviceToHost));
                if (k == 0u && g_implicit_functions) { out.warnings.push_back({t, "implicit declaration of function '" + name + "'"}); continue; }
                out.errors.push_back({t, k && (he[t].undecl[3] & UNDECL_MEMBER) ? "'" + name + "' is a variable where a constant is needed (a structure with members of variable length is unsupported)" : k ? "'" + name + "' undeclared" : "implicit declaration of function '" + name + "' (allowed before C99: -std=gnu89)"});
            }
            if (he[t].diag & TUW_MS_ABI) out.warnings.push_back({t, "a call or a definition of a function with __attribute__((ms_abi)): gpucc uses the System V convention, the call will go wrong"});
            if (he[t].diag & TUW_LONG_DOUBLE) out.warnings.push_back({t, "_Float128 is computed in double precision (53 bits)"});
            if (he[t].diag & TUW_P32_LOCAL) out.warnings.push_back({t, "a 32-bit pointer (GPUCC_PTR32) is given the address of a local variable: it does not fit, the program will stop there"});
            if (he[t].diag & TUW_P32_STATIC) out.warnings.push_back({t, "a 32-bit pointer (GPUCC_PTR32) is given the address of a static object, string or function: it fits only in a program linked with -no-pie"});
        }
        if (hard) k_clamp_tu_sizes<<<(num_tus + 63u) / 64u, 64>>>(d_envs, num_tus);
        return 0;
    };
    // Phase 3: Optional Multi-PCH Clone (~2ms) + LPT Work-Stealing Decl Pass (non-atomic/non-volatile!)
    if (tr) {
        double setup_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - be_t0).count();
        fprintf(stderr, "[TRACE] Decl start (setup=%.2fms)\n", setup_ms); fflush(stderr);
    }
    CUDA_CHECK(cudaEventRecord(P.ev0));
    cudaEvent_t de_cl = nullptr, de_pre = nullptr, de_3a = nullptr, de_3sf = nullptr, de_3ss = nullptr, de_3s = nullptr, de_3f = nullptr, de_3i = nullptr;
    if (tr) {
        CUDA_CHECK(cudaEventCreate(&de_cl)); CUDA_CHECK(cudaEventCreate(&de_pre));
        CUDA_CHECK(cudaEventCreate(&de_3a));
        CUDA_CHECK(cudaEventCreate(&de_3sf)); CUDA_CHECK(cudaEventCreate(&de_3ss));
        CUDA_CHECK(cudaEventCreate(&de_3s)); CUDA_CHECK(cudaEventCreate(&de_3f));
        CUDA_CHECK(cudaEventCreate(&de_3i));
    }
    if (use_pch) {
        k_clone_pch_envs<<<num_tus, 256>>>(
            (const TuEnv*)pch->d_pch_envs, (const FuncJob*)pch->d_pch_raw_jobs,
            pch->d_pch_fcnt, pch->pch_max_jobs, d_tu_pch_id,
            d_envs, d_raw_jobs, MAX_JOBS_TU, d_fcnt, num_tus);
    }
    if (tr) CUDA_CHECK(cudaEventRecord(de_cl));
    if (n_giant > 0u) {
        k_arch_d_decl_prescan_giant<<<n_giant * GIANT_W, 32>>>(
            ts, d_tus, d_giant_tus, n_giant, d_pre_items, d_pre_cnts);
    }
    if (tr) CUDA_CHECK(cudaEventRecord(de_pre));
    k_arch_d_decl_pass<<<decl_workers, 32>>>(
        ts, d_tus, d_tu_order, num_tus, d_bumps + 8, d_envs, d_raw_jobs, MAX_JOBS_TU,
        d_fcnt, d_decl_scratches, d_deferred, d_bumps + 9, max_deferred,
        d_def_structs, d_bumps + 10, max_def_structs,
        tr ? (d_bumps + 24) : nullptr,
        d_def_inits, d_bumps + 17, max_def_inits,
        d_tu_giant_idx, d_pre_items, d_pre_cnts);
    if (tr) CUDA_CHECK(cudaEventRecord(de_3a));
    // Phase 3B-Struct Part 1A (FAST): 32-thread SMEM 12-field zero-divergence parser (256 thr/SM across 82 SMs!)
    {
        static bool s_carveout_set = false;
        if (!s_carveout_set) {
            cudaFuncSetAttribute(k_arch_d_decl_deferred_structs_fast, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            s_carveout_set = true;
        }
    }
    k_arch_d_decl_deferred_structs_fast<<<sm_cnt * 8u, 32>>>(
        ts, d_def_structs, d_bumps + 10, max_def_structs, d_envs, d_slow_structs, d_bumps + 19);
    // Read [9]=n_def, [10]=n_def_structs, [17]=n_def_inits, [19]=n_slow_str in ONE tiny D2H!
    uint32_t h_3a_cnts[12] = {};
    CUDA_CHECK(cudaMemcpy(h_3a_cnts, d_bumps + 9, sizeof(uint32_t) * 12, cudaMemcpyDeviceToHost));
    uint32_t h_n_def_pre    = (h_3a_cnts[0]  < max_deferred)    ? h_3a_cnts[0]  : max_deferred;
    uint32_t h_n_str_pre    = (h_3a_cnts[1]  < max_def_structs) ? h_3a_cnts[1]  : max_def_structs;
    uint32_t h_ni_pre       = (h_3a_cnts[8]  < max_def_inits)   ? h_3a_cnts[8]  : max_def_inits;
    uint32_t h_n_slow_str   = (h_3a_cnts[10] < max_def_structs) ? h_3a_cnts[10] : max_def_structs;
    if (tr) CUDA_CHECK(cudaEventRecord(de_3sf));
    if (h_n_slow_str > 0u) {
        uint32_t sw = (h_n_slow_str < struct_workers) ? h_n_slow_str : struct_workers;
        k_arch_d_decl_deferred_structs_slow<<<sw, 1>>>(
            ts, d_def_structs, d_slow_structs, h_n_slow_str, d_bumps + 10, max_def_structs,
            d_bumps + 16, d_envs, d_decl_scratches);
    }
    if (tr) CUDA_CHECK(cudaEventRecord(de_3ss));
    // Phase 3B-Struct Part 2: Active-list iterative SysV AMD64 layout with early exit!
    uint32_t layout_passes = 0u, layout_p0_rem = 0u;
    if (h_n_str_pre > 0u) {
        layout_passes = 1u;
        uint32_t lg0 = (h_n_str_pre + 127u) / 128u;
        if (lg0 > sm_cnt * 4u) lg0 = sm_cnt * 4u;
        k_arch_d_layout_deferred_structs<<<lg0, 128>>>(
            d_def_structs, d_bumps + 10, max_def_structs, d_envs, 2u, 0u, d_pend_a, d_bumps + 20);
        uint32_t h_pend = 0u;
        CUDA_CHECK(cudaMemcpy(&h_pend, d_bumps + 20, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (h_pend > max_def_structs) h_pend = max_def_structs;
        layout_p0_rem = h_pend;
        uint32_t* d_pin = d_pend_a;
        uint32_t* d_pout = d_pend_b;
        uint32_t* d_pcnt = d_bumps + 21;
        bool last = false;   // (rounds as long as each brings some structures on, see the precompiled headers; then the rest is forced)
        for (uint32_t lp = 1u; h_pend > 0u; lp++) {
            layout_passes++;
            CUDA_CHECK(cudaMemsetAsync(d_pcnt, 0, sizeof(uint32_t)));
            uint32_t lg = (h_pend + 127u) / 128u;
            if (lg > sm_cnt * 4u) lg = sm_cnt * 4u;
            k_arch_d_layout_deferred_structs_list<<<lg, 128>>>(
                d_def_structs, d_pin, h_pend, max_def_structs, d_envs, last ? 250u : lp + 2u, last ? 1u : 0u,
                last ? nullptr : d_pout, last ? nullptr : d_pcnt);
            if (last) break;
            const uint32_t before = h_pend;
            CUDA_CHECK(cudaMemcpy(&h_pend, d_pcnt, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            if (h_pend > max_def_structs) h_pend = max_def_structs;
            last = h_pend >= before || lp >= 240u;
            std::swap(d_pin, d_pout);
            d_pcnt = (d_pcnt == d_bumps + 21) ? (d_bumps + 20) : (d_bumps + 21);
        }
    }
    if (tr) CUDA_CHECK(cudaEventRecord(de_3s));
    // Phase 3B-Func is now LAZY (runs AFTER BFS on ONLY ~4% live/called functions!)
    if (tr) CUDA_CHECK(cudaEventRecord(de_3f));
    if (h_ni_pre > 0u) {
        // Multi-warp expansion for giant 2D int-expr arrays (`crc32table_be`) & 1D braced arrays (`avcodec_options`)!
        k_expand_big_inits<<<(h_ni_pre + 63u) / 64u, 64>>>(
            ts, d_def_inits, h_ni_pre, d_bumps + 17, max_def_inits, d_envs);
        CUDA_CHECK(cudaMemcpy(&h_ni_pre, d_bumps + 17, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (h_ni_pre > max_def_inits) h_ni_pre = max_def_inits;
        uint32_t* d_init_order = nullptr;
        if (h_ni_pre > 32u) {
            uint32_t* d_ik_in  = P.keys_in.ensure<uint32_t>(h_ni_pre);
            uint32_t* d_ik_out = P.keys_out.ensure<uint32_t>(h_ni_pre);
            uint32_t* d_iv_in  = P.vals_in.ensure<uint32_t>(h_ni_pre);
            uint32_t* d_iv_out = P.vals_out.ensure<uint32_t>(h_ni_pre);
            k_extract_init_lens<<<(h_ni_pre + 63u) / 64u, 64>>>(d_def_inits, h_ni_pre, d_ik_in, d_iv_in);
            size_t tb_is = 0;
            CUDA_CHECK(cub::DeviceRadixSort::SortPairsDescending(nullptr, tb_is, d_ik_in, d_ik_out, d_iv_in, d_iv_out, h_ni_pre));
            void* dt_i = P.cub_tmp.ensure<uint8_t>(tb_is + 16);
            CUDA_CHECK(cub::DeviceRadixSort::SortPairsDescending(dt_i, tb_is, d_ik_in, d_ik_out, d_iv_in, d_iv_out, h_ni_pre));
            d_init_order = d_iv_out;
        }
        uint32_t init_w = (h_ni_pre < sm_cnt * 6u) ? h_ni_pre : (sm_cnt * 6u);
        k_arch_d_decl_deferred_inits<<<init_w, 32>>>(
            ts, d_def_inits, d_init_order, d_bumps + 17, max_def_inits, d_bumps + 18, d_envs,
            d_deferred, tr ? (d_bumps + 32) : nullptr);
    }
    if (tr) CUDA_CHECK(cudaEventRecord(de_3i));
    // Most of a TU's static data is laid out by the declaration pass: find an arena that was too
    // small now, before any code is generated.
    if (check_tu_limits(false) == 1) return false;
    k_scan_unsupported_tokens<<<num_tus, 256>>>(ts.d_kind, d_tus, num_tus, d_envs);
    size_t tb = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, tb, d_fcnt, d_foff, num_tus + 1));
    void* d_tmp = P.cub_tmp.ensure<uint8_t>(tb + 16);
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_tmp, tb, d_fcnt, d_foff, num_tus + 1));
    uint32_t total_funcs = 0;
    CUDA_CHECK(cudaMemcpy(&total_funcs, d_foff + num_tus, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(P.ev1));
    CUDA_CHECK(cudaEventSynchronize(P.ev1));
    CUDA_CHECK(cudaEventElapsedTime(&fms, P.ev0, P.ev1));
    prof.gpu_decl_pass_ms = fms;
    be_dump("1decl", d_raw_jobs, 0, nullptr, nullptr, nullptr);
    prof.total_funcs = total_funcs;
    if (tr) {
        uint32_t dt[6] = {};
        CUDA_CHECK(cudaMemcpy(dt, d_bumps + 24, sizeof(uint32_t) * 6, cudaMemcpyDeviceToHost));
        uint32_t it[7] = {};
        if (h_ni_pre > 0u) CUDA_CHECK(cudaMemcpy(it, d_bumps + 32, sizeof(uint32_t) * 7, cudaMemcpyDeviceToHost));
        float mcl = 0, mpre = 0, m3a = 0, m3sf = 0, m3ss = 0, m3sl = 0, m3s = 0, m3f = 0, m3i = 0;
        CUDA_CHECK(cudaEventElapsedTime(&mcl, P.ev0, de_cl));
        CUDA_CHECK(cudaEventElapsedTime(&mpre, de_cl, de_pre));
        CUDA_CHECK(cudaEventElapsedTime(&m3a, de_pre, de_3a));
        CUDA_CHECK(cudaEventElapsedTime(&m3sf, de_3a, de_3sf));
        CUDA_CHECK(cudaEventElapsedTime(&m3ss, de_3sf, de_3ss));
        CUDA_CHECK(cudaEventElapsedTime(&m3sl, de_3ss, de_3s));
        CUDA_CHECK(cudaEventElapsedTime(&m3s, de_3a, de_3s));
        CUDA_CHECK(cudaEventElapsedTime(&m3f, de_3s, de_3f));
        CUDA_CHECK(cudaEventElapsedTime(&m3i, de_3f, de_3i));
        fprintf(stderr, "[TRACE] Decl done (%.2fms [cl=%.2f pre=%.2f(g=%u) 3A=%.2f 3Bs=%.2f(n=%u f=%.2f s=%.2f(%u) lay=%.2f(p=%u,r0=%u)) 3Bf=LAZY(raw=%u) 3Bi=%.2f(n=%u)] funcs=%u slow_decl=%uKclk@tu=%u(%u toks,scan=%uK,brk=%u,d=%u))\n",
                fms, mcl, mpre, n_giant, m3a, m3s, h_n_str_pre, m3sf, m3ss, h_n_slow_str, m3sl, layout_passes, layout_p0_rem, h_n_def_pre, m3i, h_ni_pre, total_funcs, dt[0], dt[1], dt[2], dt[3], dt[4], dt[5]);
        if (h_ni_pre > 0u && it[0] > 0u) {
            char iname[96] = "-";
            if (it[1] < num_tus && it[2] < MAX_SYMS_TU) {
                SymRec sr{};
                CUDA_CHECK(cudaMemcpy(&sr, h_envs[it[1]].syms + it[2], sizeof(SymRec), cudaMemcpyDeviceToHost));
                uint32_t nl = sr.name_len < 95 ? sr.name_len : 95;
                if (nl > 0 && !(sr.name_off & 0xC0000000u)) {
                    CUDA_CHECK(cudaMemcpy(iname, ts.d_src + sr.name_off, nl, cudaMemcpyDeviceToHost)); iname[nl] = 0;
                } else if (nl > 0 && (sr.name_off & 0x40000000u) && pch_ts.d_src) {
                    CUDA_CHECK(cudaMemcpy(iname, pch_ts.d_src + (sr.name_off & 0x3FFFFFFFu), nl, cudaMemcpyDeviceToHost)); iname[nl] = 0;
                }
            }
            fprintf(stderr, "[TRACE-3BI] slow=%uKclk@tu=%u sym=%s ntoks=%u vt=%u et=%u mode=%u fb=%u tot_fb=%u\n",
                    it[0], it[1], iname, it[3], it[4] >> 8, it[4] & 0xFFu, it[5] >> 8, it[5] & 0xFFu, it[6]);
        }
        fflush(stderr);
        cudaEventDestroy(de_cl); cudaEventDestroy(de_pre); cudaEventDestroy(de_3a); cudaEventDestroy(de_3sf); cudaEventDestroy(de_3ss);
        cudaEventDestroy(de_3s); cudaEventDestroy(de_3f); cudaEventDestroy(de_3i);
    }

    uint32_t raw_total = total_funcs;
    uint32_t raw_alloc = raw_total ? raw_total : 1;
    FuncJob*  d_flat_raw = P.raw_flat_jobs.ensure<FuncJob>(raw_alloc);
    uint32_t* d_keys_in  = P.keys_in.ensure<uint32_t>(raw_alloc);
    uint32_t* d_keys_out = P.keys_out.ensure<uint32_t>(raw_alloc);
    uint32_t* d_vals_in  = P.vals_in.ensure<uint32_t>(raw_alloc);
    uint32_t* d_vals_out = P.vals_out.ensure<uint32_t>(raw_alloc);
    uint32_t* d_sym_map  = P.sym_map.ensure<uint32_t>((size_t)num_tus * MAX_SYMS_TU);

    cudaEvent_t se_0, se_1, se_2, se_2f, se_3, se_4, se_5, se_6, se_c1, se_c2;
    if (tr) {
        cudaEventCreate(&se_0); cudaEventCreate(&se_1); cudaEventCreate(&se_2); cudaEventCreate(&se_2f);
        cudaEventCreate(&se_3); cudaEventCreate(&se_4); cudaEventCreate(&se_5);
        cudaEventCreate(&se_6); cudaEventCreate(&se_c1); cudaEventCreate(&se_c2);
    }
    int bfs_iters = 0;
    uint32_t bfs_alive = 0;
    uint32_t n_live_def = 0;
    uint32_t n_const_cands = 0;
    uint32_t n_const_found = 0;

    CUDA_CHECK(cudaEventRecord(P.ev0));
    if (tr) CUDA_CHECK(cudaEventRecord(se_0));

    // GPU-Parallel Dead `static inline` BFS Reachability Pass + Lazy Phase 3B-Func!
    FuncJob* d_jobs = d_flat_raw;
    uint32_t* d_bfs_queue = nullptr;
    k_mark_vis<<<(ts.total_tokens + 255u) / 256u, 256>>>(ts, ts.total_tokens, d_tus, num_tus, d_envs, false);
    if (pch_ts.d_src && pch_ts.total_tokens) k_mark_vis<<<(pch_ts.total_tokens + 255u) / 256u, 256>>>(pch_ts, pch_ts.total_tokens, d_tus, num_tus, d_envs, true);
    k_apply_vis<<<num_tus, 256>>>(d_envs, g_visibility);
    if (raw_total > 0) {
        uint32_t* d_job_alive   = P.job_alive.ensure<uint32_t>(raw_alloc);
        d_bfs_queue             = P.front_a.ensure<uint32_t>(raw_alloc);
        uint32_t* d_const_cands = P.front_b.ensure<uint32_t>(raw_alloc);
        uint32_t* d_live_cnt    = P.live_cnt.ensure<uint32_t>(num_tus + 1);
        uint32_t* d_live_off    = P.live_off.ensure<uint32_t>(num_tus + 1);
        uint32_t* d_def_claimed = nullptr;
        uint32_t* d_live_def_idx = nullptr;
        if (h_n_def_pre > 0u) {
            uint32_t claim_words = (h_n_def_pre + 31u) >> 5;
            d_def_claimed  = P.def_claimed.ensure<uint32_t>(claim_words);
            d_live_def_idx = P.live_def_idx.ensure<uint32_t>(h_n_def_pre);
            CUDA_CHECK(cudaMemsetAsync(d_def_claimed, 0, sizeof(uint32_t) * claim_words));
            CUDA_CHECK(cudaMemsetAsync(d_bumps + 22, 0, sizeof(uint32_t)));
        }

        // Zero [6]=q_tail, [7]=cand_cnt, [8]=found_cnt, [9]=next_cand, [10]=dup_cnt + d_live_cnt
        CUDA_CHECK(cudaMemsetAsync(d_bumps + 6, 0, sizeof(uint32_t) * 5));
        CUDA_CHECK(cudaMemsetAsync(d_live_cnt, 0, sizeof(uint32_t) * (num_tus + 1)));

        k_mark_ctor<<<(ts.total_tokens + 255u) / 256u, 256>>>(ts, ts.total_tokens, d_tus, num_tus, d_envs, false);
        if (pch_ts.d_src && pch_ts.total_tokens) k_mark_ctor<<<(pch_ts.total_tokens + 255u) / 256u, 256>>>(pch_ts, pch_ts.total_tokens, d_tus, num_tus, d_envs, true);
        k_emit_ctors<<<(num_tus + 63u) / 64u, 64>>>(ts, d_tus, num_tus, d_envs);
        // Fused raw-job compaction + exact-range d_sym_map clear + BFS root seed!
        k_compact_and_seed_d<<<num_tus, 256>>>(
            d_raw_jobs, d_fcnt, d_foff, num_tus, MAX_JOBS_TU, MAX_SYMS_TU,
            d_tus, d_envs, d_flat_raw, d_sym_map, d_job_alive, d_bfs_queue, d_bumps + 6);

        uint32_t q_head = 0, q_tail = 0;
        CUDA_CHECK(cudaMemcpy(&q_tail, d_bumps + 6, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (tr) CUDA_CHECK(cudaEventRecord(se_1));

        // Monotonic flat-queue BFS (zero per-iter cudaMemset, zero-stack 128-thread/func block!)
        // Simultaneously claims ONLY live/called DeferredFuncDecls into d_live_def_idx[]!
        for (int iter = 0; iter < 32 && q_head < q_tail; iter++) {
            uint32_t front_cnt = q_tail - q_head;
            bfs_iters++;
            k_reach_expand_block<<<front_cnt, 128>>>(
                ts, pch_ts, d_flat_raw, d_envs, d_sym_map, MAX_SYMS_TU,
                d_bfs_queue + q_head, front_cnt, d_job_alive, d_bfs_queue, d_bumps + 6,
                d_def_claimed, d_live_def_idx, d_bumps + 22, h_n_def_pre);
            q_head = q_tail;
            CUDA_CHECK(cudaMemcpy(&q_tail, d_bumps + 6, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        }
        bfs_alive = q_tail;
        if (tr) CUDA_CHECK(cudaEventRecord(se_2));

        // LAZY Phase 3B-Func: parse signatures ONLY for live/called deferred funcs (~4% of raw!)
        if (h_n_def_pre > 0u) {
            CUDA_CHECK(cudaMemcpy(&n_live_def, d_bumps + 22, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            if (n_live_def > h_n_def_pre) n_live_def = h_n_def_pre;
            if (n_live_def > 0u) {
                uint32_t n_chunks = (n_live_def + 31u) >> 5;
                uint32_t fg = (n_chunks < sm_cnt * 16u) ? n_chunks : (sm_cnt * 16u);
                k_arch_d_decl_deferred_funcs_lazy<<<fg, 32>>>(
                    ts, d_deferred, d_live_def_idx, n_live_def, h_n_def_pre, d_envs, d_flat_raw, d_foff);
            }
        }
        if (tr) CUDA_CHECK(cudaEventRecord(se_2f));

        // 3-Stage Zero-Stack-Overhead Classifier on ONLY `bfs_alive` functions (~55K vs 3.04M!)
        // Deduplicates PCH functions across all TUs -> evaluates each unique PCH helper ONCE instead of 400x!
        uint32_t n_cands_p1 = 0u;
        uint32_t n_dups0 = 0u;
        PchClsMemo* d_pch_memo = pch_ts.d_src ? P.pch_memo.ensure<PchClsMemo>(PCH_CLS_MEMO_CAP) : nullptr;
        if (d_pch_memo) CUDA_CHECK(cudaMemsetAsync(d_pch_memo, 0, sizeof(PchClsMemo) * PCH_CLS_MEMO_CAP));
        if (tr) CUDA_CHECK(cudaMemsetAsync(d_bumps + 11, 0, sizeof(uint32_t) * 4));
        if (bfs_alive > 0u) {
            // Reuse d_keys_in / d_keys_out / d_vals_in as zero-alloc scratch (untouched until k_reach_compact_live!)
            uint32_t* d_cand_slots    = d_keys_in;
            uint32_t* d_pch_dups      = d_keys_out;
            uint32_t* d_pch_dup_slots = d_vals_in;

            uint32_t bg = (bfs_alive + 127u) / 128u;
            if (cf_hosted_opt(compile_flags)) {
                k_mark_noinline<<<(ts.total_tokens + 255u) / 256u, 256>>>(ts, ts.total_tokens, d_tus, num_tus, d_envs, false);
                if (pch_ts.d_src && pch_ts.total_tokens) k_mark_noinline<<<(pch_ts.total_tokens + 255u) / 256u, 256>>>(pch_ts, pch_ts.total_tokens, d_tus, num_tus, d_envs, true);
            }
            if (prof_host().instrument || !prof_host().use_file.empty()) k_prof_sums<<<bg, 128>>>(ts, pch_ts, d_flat_raw, d_bfs_queue, bfs_alive, d_envs);
            if (!prof_host().use_file.empty()) prof_report_changed();
            k_classify_trivial<<<bg, 128>>>(ts, pch_ts, d_flat_raw, d_bfs_queue, d_job_alive, bfs_alive, d_envs);
            if (compile_flags & CF_KERNEL_MODEL) {   // wrappers of the asm helpers just found, two levels
                k_classify_trivial<<<bg, 128>>>(ts, pch_ts, d_flat_raw, d_bfs_queue, d_job_alive, bfs_alive, d_envs, 1u);
                k_classify_trivial<<<bg, 128>>>(ts, pch_ts, d_flat_raw, d_bfs_queue, d_job_alive, bfs_alive, d_envs, 2u);
            }
            k_classify_filter<<<bg, 128>>>(
                ts, pch_ts, d_flat_raw, d_bfs_queue, d_job_alive, bfs_alive, d_envs,
                d_const_cands, d_cand_slots, d_bumps + 7,
                d_pch_memo, d_pch_dups, d_pch_dup_slots, d_bumps + 10, 0u);
            uint32_t h_cd[4] = {};
            CUDA_CHECK(cudaMemcpy(h_cd, d_bumps + 7, sizeof(uint32_t) * 4, cudaMemcpyDeviceToHost));
            n_const_cands = h_cd[0];
            n_dups0       = h_cd[3];
            if (tr) CUDA_CHECK(cudaEventRecord(se_c1));
            if (n_const_cands > 0u) {
                k_match_cand_parens<<<(n_const_cands + 63u) / 64u, 64>>>(
                    ts, pch_ts, d_flat_raw, d_const_cands, n_const_cands);
                uint32_t cw = (n_const_cands < sm_cnt * 8u) ? n_const_cands : (sm_cnt * 8u);
                k_classify_const_eval<<<cw, 1>>>(
                    ts, pch_ts, d_flat_raw, d_const_cands, d_cand_slots, n_const_cands,
                    d_bumps + 9, d_envs, d_pch_memo, d_bumps + 8, tr ? (d_bumps + 11) : nullptr);
                CUDA_CHECK(cudaMemcpy(&n_const_found, d_bumps + 8, sizeof(uint32_t), cudaMemcpyDeviceToHost));
                if (n_const_found > 0u) {
                    if (n_dups0 > 0u && d_pch_memo) {
                        k_classify_scatter_pch<<<(n_dups0 + 127u) / 128u, 128>>>(
                            d_flat_raw, d_pch_dups, d_pch_dup_slots, n_dups0, d_pch_memo, d_envs);
                    }
                    // Pass 1: re-filter ONLY functions calling at least one is_inline_asm==2 helper!
                    CUDA_CHECK(cudaMemsetAsync(d_bumps + 7, 0, sizeof(uint32_t) * 4));
                    if (d_pch_memo) CUDA_CHECK(cudaMemsetAsync(d_pch_memo, 0, sizeof(PchClsMemo) * PCH_CLS_MEMO_CAP));
                    k_classify_filter<<<bg, 128>>>(
                        ts, pch_ts, d_flat_raw, d_bfs_queue, d_job_alive, bfs_alive, d_envs,
                        d_const_cands, d_cand_slots, d_bumps + 7,
                        d_pch_memo, d_pch_dups, d_pch_dup_slots, d_bumps + 10, 1u);
                    uint32_t h_cd1[4] = {};
                    CUDA_CHECK(cudaMemcpy(h_cd1, d_bumps + 7, sizeof(uint32_t) * 4, cudaMemcpyDeviceToHost));
                    n_cands_p1 = h_cd1[0];
                    uint32_t n_dups1 = h_cd1[3];
                    if (n_cands_p1 > 0u) {
                        k_match_cand_parens<<<(n_cands_p1 + 63u) / 64u, 64>>>(
                            ts, pch_ts, d_flat_raw, d_const_cands, n_cands_p1);
                        uint32_t cw1 = (n_cands_p1 < sm_cnt * 8u) ? n_cands_p1 : (sm_cnt * 8u);
                        k_classify_const_eval<<<cw1, 1>>>(
                            ts, pch_ts, d_flat_raw, d_const_cands, d_cand_slots, n_cands_p1,
                            d_bumps + 9, d_envs, d_pch_memo, d_bumps + 8, tr ? (d_bumps + 11) : nullptr);
                        if (n_dups1 > 0u && d_pch_memo) {
                            k_classify_scatter_pch<<<(n_dups1 + 127u) / 128u, 128>>>(
                                d_flat_raw, d_pch_dups, d_pch_dup_slots, n_dups1, d_pch_memo, d_envs);
                        }
                    }
                }
            }
            if (tr) CUDA_CHECK(cudaEventRecord(se_c2));
            if (compile_flags & CF_KERNEL_MODEL) {
                k_classify_inline4<<<bg, 128>>>(
                    ts, pch_ts, d_flat_raw, d_bfs_queue, d_job_alive, bfs_alive, d_envs);
            }
        } else if (tr) {
            CUDA_CHECK(cudaEventRecord(se_c1));
            CUDA_CHECK(cudaEventRecord(se_c2));
        }
        if (tr) CUDA_CHECK(cudaEventRecord(se_3));

        // GPUCC_INLINE_TRACE=1: one line per directly called function with its inlining class and, in `facts`,
        // the InlFact bits found by k_classify_trivial (debugging aid; slow).
        if (bfs_alive > 0u && getenv("GPUCC_INLINE_TRACE")) {
            std::vector<uint32_t> hq(bfs_alive), ha(raw_alloc);
            std::vector<FuncJob> hj(raw_alloc);
            std::vector<TuEnv> he(num_tus);
            CUDA_CHECK(cudaMemcpy(hq.data(), d_bfs_queue, sizeof(uint32_t) * bfs_alive, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ha.data(), d_job_alive, sizeof(uint32_t) * raw_alloc, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hj.data(), d_flat_raw, sizeof(FuncJob) * raw_alloc, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(he.data(), d_envs, sizeof(TuEnv) * num_tus, cudaMemcpyDeviceToHost));
            for (uint32_t qi = 0; qi < bfs_alive; qi++) {
                uint32_t jid = hq[qi];
                if (jid >= raw_alloc || !(ha[jid] & 4u)) continue;
                const FuncJob& fj = hj[jid];
                if (fj.tu_id >= num_tus || fj.sym_id >= he[fj.tu_id].max_syms) continue;
                SymRec sr{};
                CUDA_CHECK(cudaMemcpy(&sr, he[fj.tu_id].syms + fj.sym_id, sizeof(SymRec), cudaMemcpyDeviceToHost));
                char nm[96] = "?";
                uint32_t nl = sr.name_len < 95 ? sr.name_len : 95;
                const TuEnv& e1 = he[fj.tu_id];
                const char* nsrc = (sr.name_off & 0x80000000u) ? e1.synth_names + (sr.name_off & 0x3FFFFFFFu)
                                 : (sr.name_off & 0x40000000u) ? e1.pch_src + (sr.name_off & 0x3FFFFFFFu)
                                 : (e1.wave_src ? e1.wave_src : ts.d_src) + sr.name_off;
                if (nl > 0 && nsrc) {
                    CUDA_CHECK(cudaMemcpy(nm, nsrc, nl, cudaMemcpyDeviceToHost));
                    nm[nl] = 0;
                }
                fprintf(stderr, "[INLINE] tu=%u %s toks=%u class=%u facts=0x%x\n",
                        fj.tu_id, nm, fj.tok_len, (unsigned)sr.is_inline_asm, ha[jid] >> 8);
            }
        }

        k_reach_prune_and_count<<<num_tus, 256>>>(
            d_flat_raw, d_foff, d_fcnt, num_tus, d_envs, d_job_alive, d_live_cnt);
        size_t tb_l = 0;
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, tb_l, d_live_cnt, d_live_off, num_tus + 1));
        d_tmp = P.cub_tmp.ensure<uint8_t>(tb_l + 16);
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_tmp, tb_l, d_live_cnt, d_live_off, num_tus + 1));
        CUDA_CHECK(cudaMemcpy(&total_funcs, d_live_off + num_tus, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (tr) CUDA_CHECK(cudaEventRecord(se_4));

        uint32_t live_alloc = total_funcs ? total_funcs : 1;
        d_jobs = P.jobs.ensure<FuncJob>(live_alloc);
        k_reach_compact_live<<<num_tus, 256>>>(
            d_flat_raw, d_foff, d_fcnt, d_live_off, d_live_cnt, num_tus,
            d_job_alive, d_tus, d_jobs, d_keys_in, d_vals_in);
        if (tr) CUDA_CHECK(cudaEventRecord(se_5));
    } else if (tr) {
        CUDA_CHECK(cudaEventRecord(se_1)); CUDA_CHECK(cudaEventRecord(se_2)); CUDA_CHECK(cudaEventRecord(se_2f));
        CUDA_CHECK(cudaEventRecord(se_c1)); CUDA_CHECK(cudaEventRecord(se_c2));
        CUDA_CHECK(cudaEventRecord(se_3)); CUDA_CHECK(cudaEventRecord(se_4));
        CUDA_CHECK(cudaEventRecord(se_5));
    }
    prof.total_funcs = total_funcs;

    if (total_funcs > 1) {
        size_t tb_s = 0;
        CUDA_CHECK(cub::DeviceRadixSort::SortPairsDescending(nullptr, tb_s, d_keys_in, d_keys_out, d_vals_in, d_vals_out, total_funcs));
        d_tmp = P.cub_tmp.ensure<uint8_t>(tb_s + 16);
        CUDA_CHECK(cub::DeviceRadixSort::SortPairsDescending(d_tmp, tb_s, d_keys_in, d_keys_out, d_vals_in, d_vals_out, total_funcs));
    } else if (total_funcs == 1) {
        CUDA_CHECK(cudaMemcpy(d_vals_out, d_vals_in, sizeof(uint32_t), cudaMemcpyDeviceToDevice));
    }
    if (tr) CUDA_CHECK(cudaEventRecord(se_6));
    CUDA_CHECK(cudaEventRecord(P.ev1));
    CUDA_CHECK(cudaEventSynchronize(P.ev1));
    CUDA_CHECK(cudaEventElapsedTime(&fms, P.ev0, P.ev1));
    prof.gpu_func_sort_ms = fms;
    be_dump("2sort", d_jobs, total_funcs, nullptr, nullptr, nullptr);
    if (tr) {
        float m1=0, m2=0, m2f=0, m3=0, m4=0, m5=0, m6=0, mc1=0, mc2=0, mc3=0;
        cudaEventElapsedTime(&m1, se_0, se_1); cudaEventElapsedTime(&m2, se_1, se_2);
        cudaEventElapsedTime(&m2f, se_2, se_2f);
        cudaEventElapsedTime(&m3, se_2f, se_3); cudaEventElapsedTime(&m4, se_3, se_4);
        cudaEventElapsedTime(&m5, se_4, se_5); cudaEventElapsedTime(&m6, se_5, se_6);
        cudaEventElapsedTime(&mc1, se_2f, se_c1); cudaEventElapsedTime(&mc2, se_c1, se_c2);
        cudaEventElapsedTime(&mc3, se_c2, se_3);
        uint32_t st[4] = {};
        CUDA_CHECK(cudaMemcpy(st, d_bumps + 11, sizeof(uint32_t) * 4, cudaMemcpyDeviceToHost));
        char sfn[96] = "-";
        if (st[0] > 0 && st[1] < num_tus && st[2] < MAX_SYMS_TU) {
            SymRec sr{};
            CUDA_CHECK(cudaMemcpy(&sr, h_envs[st[1]].syms + st[2], sizeof(SymRec), cudaMemcpyDeviceToHost));
            uint32_t nl = sr.name_len < 95 ? sr.name_len : 95;
            if (nl > 0 && !(sr.name_off & 0xC0000000u)) {
                CUDA_CHECK(cudaMemcpy(sfn, ts.d_src + sr.name_off, nl, cudaMemcpyDeviceToHost)); sfn[nl] = 0;
            } else if (nl > 0 && (sr.name_off & 0x40000000u) && pch_ts.d_src) {
                CUDA_CHECK(cudaMemcpy(sfn, pch_ts.d_src + (sr.name_off & 0x3FFFFFFFu), nl, cudaMemcpyDeviceToHost)); sfn[nl] = 0;
            }
        }
        fprintf(stderr, "[TRACE] Sort done (%.2fms [comp+seed=%.2f bfs=%.2f(it=%d,vis=%u) lazy3Bf=%.2f(n=%u/%u) cls=%.2f(f=%.2f ev=%.2f i4=%.2f c0=%u fnd=%u slow=%uKclk@tu=%u:%s(t=%u)) prune=%.2f compLive=%.2f rsort=%.2f] raw=%u live=%u)\n",
                fms, m1, m2, bfs_iters, bfs_alive, m2f, n_live_def, h_n_def_pre, m3, mc1, mc2, mc3, n_const_cands, n_const_found, st[0], st[1], sfn, st[3], m4, m5, m6, raw_total, total_funcs);
        fflush(stderr);
        cudaEventDestroy(se_0); cudaEventDestroy(se_1); cudaEventDestroy(se_2); cudaEventDestroy(se_2f);
        cudaEventDestroy(se_3); cudaEventDestroy(se_4); cudaEventDestroy(se_5);
        cudaEventDestroy(se_6); cudaEventDestroy(se_c1); cudaEventDestroy(se_c2);
    }

    // Clear sym_hash_ro right before ParseIR (Sort/ConstEval benefited from L1-cached read-only sym_hash!)
    k_clear_sym_hash_ro<<<(num_tus + 63u) / 64u, 64>>>(d_envs, num_tus);

    // ========================================================
    // Kernel D1: Zero-Divergence 1-Warp-Per-Function Parser -> Compact GPU IR Arena
    // ========================================================
    uint32_t job_alloc = total_funcs ? total_funcs : 1;
    uint64_t exact_ir_need = 0;
    uint64_t exact_rel_need = 0;
    if (total_funcs > 0) {
        uint32_t* d_sum_toks = d_bumps + 10;
        size_t tb_r = 0;
        CUDA_CHECK(cub::DeviceReduce::Sum(nullptr, tb_r, d_keys_in, d_sum_toks, total_funcs));
        d_tmp = P.cub_tmp.ensure<uint8_t>(tb_r + 16);
        CUDA_CHECK(cub::DeviceReduce::Sum(d_tmp, tb_r, d_keys_in, d_sum_toks, total_funcs));
        uint32_t sum_toks = 0;
        CUDA_CHECK(cudaMemcpy(&sum_toks, d_sum_toks, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        exact_ir_need  = (uint64_t)sum_toks * 6ULL + (uint64_t)total_funcs * (1536ULL + O2V_ROOM) + 8ULL * 1024 * 1024;
        // room for inlined callee bodies: the sum of inl5_ir_allow() over all functions, bounded from above
        if (inl5_ir_allow(compile_flags, 1u) != 0u)
            exact_ir_need += (uint64_t)sum_toks * (9ULL * 7ULL) + (uint64_t)total_funcs * (9ULL * INL5_REL_BASE + 384ULL);   // growth factor <= 7
        exact_rel_need = (uint64_t)sum_toks / 2ULL + (uint64_t)total_funcs * 64ULL  + 4096ULL;
    }
    uint64_t max_ir_cap      = (gpu_dev_info().vram_bytes >= (20ULL << 30)) ? (256ULL * 1024 * 1024) : (144ULL * 1024 * 1024);
    uint32_t IR_ARENA_CAP    = (exact_ir_need  < 4ULL * 1024 * 1024) ? (4u * 1024u * 1024u) :
                               ((exact_ir_need  > max_ir_cap) ? (uint32_t)max_ir_cap : (uint32_t)exact_ir_need);
    uint64_t est_code_cap    = (uint64_t)total_funcs * 4096ULL + 16ULL * 1024 * 1024;
    uint32_t CODE_ARENA_CAP  = (est_code_cap < 64ULL * 1024 * 1024) ? (64u * 1024u * 1024u) :
                               ((est_code_cap > 256ULL * 1024 * 1024) ? (256u * 1024u * 1024u) : (uint32_t)est_code_cap);
    uint32_t RELOC_ARENA_CAP = (exact_rel_need < 2ULL * 1024 * 1024) ? (2u * 1024u * 1024u) :
                               ((exact_rel_need > 16ULL * 1024 * 1024) ? (16u * 1024u * 1024u) : (uint32_t)exact_rel_need);

    IrOp*       d_ir_arena = P.ir_arena.ensure<IrOp>(IR_ARENA_CAP);
    IrFuncMeta* d_meta     = P.meta.ensure<IrFuncMeta>(job_alloc);
    // F: front-end facts, one word per op, written by the IR recorder (docs/facts.md). Not with the
    // lean parsers, which do not record them.
    // Nor for an arena beyond FX_MAX_ARENA_OPS (the array would be over 512 MB): a wave that large -
    // the whole kernel in one invocation - is close to the card's memory as it is.
    static constexpr uint32_t FX_MAX_ARENA_OPS = 128u * 1024u * 1024u;
    uint32_t*   d_ir_facts = ((gpucc_fx_knobs() & FXE_RECORD) && !getenv("GPUCC_ENABLE_LEAN") && !getenv("GPUCC_DUAL_LEAN") &&
                              IR_ARENA_CAP <= FX_MAX_ARENA_OPS)
                             ? P.ir_facts.ensure<uint32_t>(IR_ARENA_CAP) : nullptr;
    be_dump_facts = d_ir_facts;
    // F: where the source says `volatile` (the facts about loads and stores depend on it)
    uint32_t* d_fxv = nullptr;
    if (d_ir_facts != nullptr) {
        const size_t wm = FXV_MAP_WORDS(ts.total_tokens), pm = FXV_MAP_WORDS(pch_ts.d_src ? pch_ts.total_tokens : 0u);
        const size_t used = FXV_MAPS + wm + pm;
        d_fxv = P.fx_vol.ensure<uint32_t>(used + FXV_BLOOM_WORDS);
        uint32_t* d_prev = d_fxv + used;      // the set as the round before left it
        CUDA_CHECK(cudaMemsetAsync(d_fxv, 0, sizeof(uint32_t) * used));
        for (uint32_t mode = 0;; mode++) {
            CUDA_CHECK(cudaMemsetAsync(d_fxv + FXV_CHANGED, 0, sizeof(uint32_t)));
            if (mode) CUDA_CHECK(cudaMemcpyAsync(d_prev, d_fxv, sizeof(uint32_t) * FXV_BLOOM_WORDS, cudaMemcpyDeviceToDevice));
            if (ts.total_tokens) k_fx_vol<<<(ts.total_tokens + 255u) / 256u, 256>>>(ts, ts.total_tokens, d_fxv, d_fxv + FXV_MAPS, d_prev, mode ? 1u : 0u);
            if (pch_ts.d_src && pch_ts.total_tokens)
                k_fx_vol<<<(pch_ts.total_tokens + 255u) / 256u, 256>>>(pch_ts, pch_ts.total_tokens, d_fxv, d_fxv + FXV_MAPS + wm, d_prev, mode ? 1u : 0u);
            if (mode) {
                uint32_t changed = 0;
                CUDA_CHECK(cudaMemcpy(&changed, d_fxv + FXV_CHANGED, sizeof(uint32_t), cudaMemcpyDeviceToHost));
                if (!changed) break;
            }
        }
    }
    CUDA_CHECK(cudaMemsetAsync(d_bumps, 0, sizeof(uint32_t) * 6));
    CUDA_CHECK(cudaMemsetAsync(d_bumps + 9, 0, sizeof(uint32_t)));

    // Multi-warp-per-block (2 warps/block x 8-10 blocks/SM = 16-20 warps/SM across 82 SMs!)
    // Always set SMEM carveout >= 50% (64KB SMEM / 64KB L1D) before ParseIR (immune to ArchDPool::release_all() -> init_events() reset!)
    int parse_carveout = 50;
    if (const char* cv_env = getenv("GPUCC_PARSE_CARVEOUT")) {
        int v = atoi(cv_env);
        if (v >= 0 && v <= 100) parse_carveout = v;
    }
    cudaFuncSetAttribute((const void*)k_arch_d_parse_to_ir<true, true>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, parse_carveout);
    uint32_t parse_wps = 20u;
    if (const char* wps_env = getenv("GPUCC_PARSE_WPS")) {
        int v = atoi(wps_env);
        if (v >= 2 && v <= 24) parse_wps = (uint32_t)v;
    }
    uint32_t parse_lpw = 1u;
    if (const char* lpw_env = getenv("GPUCC_PARSE_LPW")) {
        int v = atoi(lpw_env);
        if (v >= 1 && v <= 8) parse_lpw = (uint32_t)v;
    }
    const uint32_t max_parse_w = sm_cnt * parse_wps;
    uint32_t num_workers = (total_funcs < max_parse_w) ? total_funcs : max_parse_w;
    if (num_workers < 1) num_workers = 1;
    uint32_t scratch_cnt = (num_workers < PAR_MAX_FUNCS) ? PAR_MAX_FUNCS : num_workers;
    if (scratch_cnt & 1u) scratch_cnt++;
    FuncScratch* d_scratches = P.scratches.ensure<FuncScratch>(scratch_cnt * parse_lpw);
    uint32_t* d_sm_heavy = P.sm_heavy.ensure<uint32_t>(264);
    CUDA_CHECK(cudaMemsetAsync(d_sm_heavy, 0, sizeof(uint32_t) * 264));
    uint32_t* d_heavy_armed = d_sm_heavy + 128;

    const uint32_t max_warp_blocks = sm_cnt * 8u;
    uint32_t warp_blocks = ((total_funcs + 3u) / 4u < max_warp_blocks) ? ((total_funcs + 3u) / 4u) : max_warp_blocks;
    if (warp_blocks < 1) warp_blocks = 1;

    uint32_t* d_par_ctrl = P.par_ctrl.ensure<uint32_t>(10); // [0]=n_par_funcs [1]=n_par_chunks [2]=sw [3]=if [4]=seq [5]=has_asm [6]=n_fb [7]=n_heavy_unsplit [8]=prune_chg [9]=n_def_static
    CUDA_CHECK(cudaMemsetAsync(d_par_ctrl, 0, sizeof(uint32_t) * 10));
    uint32_t* d_job_par_id = P.job_par_id.ensure<uint32_t>(job_alloc);
    CUDA_CHECK(cudaMemsetAsync(d_job_par_id, 0xFF, sizeof(uint32_t) * job_alloc));
    const uint32_t max_par_chunks = 8192u;
    ParFuncDesc*             d_par_funcs    = nullptr;
    ParChunkResult*          d_par_chunks   = nullptr;
    uint32_t*                d_par_fallback = nullptr;
    uint32_t*                d_solo_ids     = nullptr;
    uint32_t*                d_solo_toks    = nullptr;
    DeferredLocalStaticInit* d_def_static   = nullptr;
    const bool enable_par_split = (getenv("GPUCC_NO_PAR_SPLIT") == nullptr) && (total_funcs > 0);
    {
        uint32_t fb_words = (PAR_MAX_FUNCS + SOLO_MAX_ITEMS * 2u + 3u) & ~3u;
        uint32_t ds_words = (uint32_t)((sizeof(DeferredLocalStaticInit) * DEF_STATIC_CAP + 3u) / 4u);
        d_par_fallback = P.par_fallback.ensure<uint32_t>(fb_words + ds_words);
        d_def_static   = reinterpret_cast<DeferredLocalStaticInit*>(d_par_fallback + fb_words);
        if (enable_par_split) {
            d_par_funcs  = P.par_funcs.ensure<ParFuncDesc>(PAR_MAX_FUNCS);
            d_par_chunks = P.par_chunks.ensure<ParChunkResult>(max_par_chunks);
            d_solo_ids   = d_par_fallback + PAR_MAX_FUNCS;
            d_solo_toks  = d_par_fallback + PAR_MAX_FUNCS + SOLO_MAX_ITEMS;
        }
    }

    uint32_t* d_par_sched = P.par_sched.ensure<uint32_t>(32u + PAR_MAX_FUNCS * 2u);
    CUDA_CHECK(cudaMemset(d_par_sched, 0, sizeof(uint32_t) * (32u + PAR_MAX_FUNCS * 2u)));
    uint32_t* d_skel_order = d_par_sched + 32u + PAR_MAX_FUNCS;

    const bool enable_icf = (getenv("GPUCC_NO_ICF") == nullptr) && (num_tus > 1u) && (total_funcs > 0u);
    IcfHtEntry* d_icf_ht      = nullptr;
    uint64_t*   d_icf_keys    = nullptr;
    uint32_t*   d_icf_canon   = nullptr;
    uint8_t*    d_icf_has_dup = nullptr;
    uint8_t*    d_icf_ok      = nullptr;
    uint32_t*   d_icf_fb      = nullptr;
    uint32_t*   d_icf_stats   = nullptr; // [0]=pch_dups [1]=nonpch_dups [2]=fb_cnt
    if (enable_icf) {
        d_icf_ht      = P.icf_ht.ensure<IcfHtEntry>(ICF_HT_CAP);
        d_icf_keys    = P.icf_keys.ensure<uint64_t>(job_alloc * 2u);
        d_icf_canon   = P.icf_canon.ensure<uint32_t>(job_alloc);
        d_icf_has_dup = P.icf_has_dup.ensure<uint8_t>(job_alloc);
        d_icf_ok      = P.icf_ok.ensure<uint8_t>(job_alloc);
        d_icf_fb      = P.icf_fb.ensure<uint32_t>(job_alloc);
        d_icf_stats   = P.icf_stats.ensure<uint32_t>(4u);
        CUDA_CHECK(cudaMemsetAsync(d_icf_ht,      0, sizeof(IcfHtEntry) * ICF_HT_CAP));
        CUDA_CHECK(cudaMemsetAsync(d_icf_has_dup, 0, sizeof(uint8_t) * job_alloc));
        CUDA_CHECK(cudaMemsetAsync(d_icf_ok,      0, sizeof(uint8_t) * job_alloc));
        CUDA_CHECK(cudaMemsetAsync(d_icf_stats,   0, sizeof(uint32_t) * 4u));
    }

    const bool enable_dual_lean = (getenv("GPUCC_DUAL_LEAN") != nullptr) && (total_funcs >= 256u);
    const bool enable_lean = !enable_dual_lean && (getenv("GPUCC_ENABLE_LEAN") != nullptr) && (total_funcs >= 32u);
    uint32_t lean_lpw = enable_dual_lean ? 4u : 1u;
    if (const char* llpw = getenv("GPUCC_LEAN_LPW")) {
        int v = atoi(llpw);
        if (v >= 1 && v <= 16) lean_lpw = (uint32_t)v;
    }
    uint32_t dual_lean_max_toks = 640u;
    if (const char* dmt = getenv("GPUCC_DUAL_LEAN_TOKS")) {
        int v = atoi(dmt);
        if (v >= 64 && v <= 2048) dual_lean_max_toks = (uint32_t)v;
    }
    LeanWarpBuf* d_lean_bufs  = nullptr;
    uint32_t*    d_lean_stats = nullptr; // [0]=ok, [1]=tried, [2..17]=bails, [18]=next_lean, [19]=dual_bail_cnt
    uint32_t*    d_lean_bail  = nullptr;
    uint32_t     lean_blocks  = 0u;
    if (enable_lean || enable_dual_lean) {
        uint32_t max_lean_w = enable_dual_lean ? (sm_cnt * 8u) : (sm_cnt * 32u);
        if (enable_dual_lean) {
            if (const char* dw = getenv("GPUCC_DUAL_LEAN_WPS")) {
                int v = atoi(dw);
                if (v >= 2 && v <= 32) max_lean_w = sm_cnt * (uint32_t)v;
            }
        }
        uint32_t lean_w = (total_funcs < max_lean_w) ? total_funcs : max_lean_w;
        if (lean_w < 2u) lean_w = 2u;
        lean_blocks = (lean_w + 1u) >> 1; // 64 threads = 2 warps/block!
        d_lean_bufs  = P.lean_buf.ensure<LeanWarpBuf>(lean_blocks * 2u * lean_lpw);
        d_lean_stats = P.lean_stats.ensure<uint32_t>(20u + (enable_dual_lean ? job_alloc : 0u));
        CUDA_CHECK(cudaMemsetAsync(d_lean_stats, 0, sizeof(uint32_t) * 20u));
        if (enable_dual_lean) d_lean_bail = d_lean_stats + 20u;
    }

    ParseTraceRec* d_ptr = tr ? P.parse_trace.ensure<ParseTraceRec>(1) : nullptr;
    if (tr) CUDA_CHECK(cudaMemsetAsync(d_ptr, 0, sizeof(ParseTraceRec)));
    cudaEvent_t pe_plan = nullptr, pe_skel = nullptr, pe_main = nullptr, pe_st = nullptr;
    if (tr) {
        CUDA_CHECK(cudaEventCreate(&pe_plan)); CUDA_CHECK(cudaEventCreate(&pe_skel));
        CUDA_CHECK(cudaEventCreate(&pe_main)); CUDA_CHECK(cudaEventCreate(&pe_st));
    }
    uint32_t h_par_ctrl[10] = {};
    uint32_t h_icf_stats[4] = {};
    uint32_t h_lean_stats[20] = {};
    CUDA_CHECK(cudaEventRecord(P.ev0));
    if (total_funcs > 0) {
        const TuEnv* d_pch_envs_ptr = use_pch ? (const TuEnv*)pch->d_pch_envs : nullptr;
        uint32_t icf_blocks = (total_funcs + 255u) / 256u;

        // 0. Cross-TU GPU ICF (PCH O(1) + Non-PCH static inline 128-bit dedup) BEFORE Lean & match!
        if (enable_icf) {
            k_icf_claim<<<icf_blocks, 256>>>(
                ts, pch_ts, d_envs, d_pch_envs_ptr, d_tu_pch_id, d_jobs, total_funcs, d_icf_ht, d_icf_keys);
            k_icf_assign<<<icf_blocks, 256>>>(
                d_jobs, total_funcs, d_icf_ht, d_icf_keys, d_job_par_id, d_icf_canon, d_icf_has_dup, d_icf_stats);
        }

        // 1. Ultra-Lean L1I-Resident Bulk Pass (32 warps/SM = 2,624 workers in <200KB SASS; zero d_match needed!)
        // Runs BEFORE k_match_func_parens so paren matching skips all Lean-completed functions (~55-65% less match work)!
        if (enable_lean) {
            k_arch_d_parse_lean<<<lean_blocks, 64>>>(
                ts, pch_ts, d_envs, d_jobs, d_vals_out, total_funcs,
                d_lean_stats + 18u, d_job_par_id, d_lean_bufs,
                d_ir_arena, d_bumps + 1, IR_ARENA_CAP, d_meta, lean_lpw, tr ? d_lean_stats : nullptr);
        }
        if (tr) CUDA_CHECK(cudaEventRecord(pe_skel)); // pe_skel times ICF + Lean!

        // 2. Populate `d_match` ONLY for remaining non-Lean, non-ICF-dup functions + detect wave-wide TK_ASM!
        k_match_func_parens<<<warp_blocks, 128>>>(
            ts, pch_ts, d_envs, d_jobs, d_vals_out, d_job_par_id, total_funcs, d_bumps + 9, d_par_ctrl + 5);
        if (bfs_alive > 0u && d_bfs_queue) {
            k_match_inline_helper_parens<<<(bfs_alive + 255u) / 256u, 256>>>(
                ts, pch_ts, d_flat_raw, d_bfs_queue, bfs_alive, d_par_ctrl + 5);
        }
        // 3. Plan intra-function parallel splits & solo-SM candidates for top <= SOLO_MAX_ITEMS (== PAR_MAX_FUNCS) heavy functions!
        uint32_t cand_n = (total_funcs < SOLO_MAX_ITEMS) ? total_funcs : SOLO_MAX_ITEMS;
        if (enable_par_split) {
            uint32_t par_min_toks   = (total_funcs > 4000u) ? 4000u : 1000u;
            uint32_t par_min_region = (total_funcs > 4000u) ? 1200u : 650u;
            k_par_plan_splits<<<cand_n, 1>>>(
                ts, pch_ts, d_jobs, d_vals_out, cand_n, par_min_toks, par_min_region,
                d_par_funcs, d_par_chunks, max_par_chunks, d_job_par_id, d_solo_ids, d_solo_toks, d_skel_order, d_par_ctrl);
        }
        if (tr) CUDA_CHECK(cudaEventRecord(pe_plan));
        CUDA_CHECK(cudaMemcpy(h_par_ctrl, d_par_ctrl, sizeof(uint32_t) * 8, cudaMemcpyDeviceToHost));
        uint32_t n_par_funcs  = (h_par_ctrl[0] < PAR_MAX_FUNCS) ? h_par_ctrl[0] : PAR_MAX_FUNCS;
        uint32_t n_par_chunks = (h_par_ctrl[1] < max_par_chunks) ? h_par_ctrl[1] : max_par_chunks;
        uint32_t n_solo_total = (h_par_ctrl[7] < SOLO_MAX_ITEMS) ? h_par_ctrl[7] : SOLO_MAX_ITEMS;

        // Sort skeleton dispatch order DESCENDING by token length so heaviest skeletons ALWAYS get solo SMs first!
        if (n_par_funcs > 0u) {
            uint32_t h_ptoks[PAR_MAX_FUNCS], pord[PAR_MAX_FUNCS];
            CUDA_CHECK(cudaMemcpy(h_ptoks, d_skel_order, sizeof(uint32_t) * n_par_funcs, cudaMemcpyDeviceToHost));
            for (uint32_t i = 0; i < n_par_funcs; i++) pord[i] = i;
            if (n_par_funcs > 1u) {
                std::sort(pord, pord + n_par_funcs, [&](uint32_t a, uint32_t b) { return h_ptoks[a] > h_ptoks[b]; });
            }
            CUDA_CHECK(cudaMemcpy(d_skel_order, pord, sizeof(uint32_t) * n_par_funcs, cudaMemcpyHostToDevice));
        }

        // Sort solo candidates descending by token length (~0.01ms for <=256 items!)
        if (n_solo_total > 1u) {
            uint32_t h_sids[SOLO_MAX_ITEMS], h_stoks[SOLO_MAX_ITEMS];
            CUDA_CHECK(cudaMemcpy(h_sids,  d_solo_ids,  sizeof(uint32_t) * n_solo_total, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_stoks, d_solo_toks, sizeof(uint32_t) * n_solo_total, cudaMemcpyDeviceToHost));
            uint32_t ord[SOLO_MAX_ITEMS];
            for (uint32_t i = 0; i < n_solo_total; i++) ord[i] = i;
            std::sort(ord, ord + n_solo_total, [&](uint32_t a, uint32_t b) { return h_stoks[a] > h_stoks[b]; });
            uint32_t sorted_ids[SOLO_MAX_ITEMS];
            for (uint32_t i = 0; i < n_solo_total; i++) sorted_ids[i] = h_sids[ord[i]];
            CUDA_CHECK(cudaMemcpy(d_solo_ids, sorted_ids, sizeof(uint32_t) * n_solo_total, cudaMemcpyHostToDevice));
        }

        uint32_t total_w = total_funcs + n_par_chunks;
        uint32_t main_workers = (total_w < max_parse_w) ? total_w : max_parse_w;
        if (main_workers < 2u) main_workers = 2u;
        uint32_t main_blocks = (main_workers + 1u) >> 1;
        uint32_t need_sc = main_blocks * 2u * parse_lpw;
        if (need_sc > scratch_cnt * parse_lpw) {
            d_scratches = P.scratches.ensure<FuncScratch>(need_sc);
        }
        uint32_t max_solo_sms = (sm_cnt > 16u) ? 16u : (sm_cnt / 2u);
        if (const char* ss_env = getenv("GPUCC_SOLO_SMS")) {
            int v = atoi(ss_env);
            if (v >= 0 && v <= (int)sm_cnt) max_solo_sms = (uint32_t)v;
        }
        uint32_t solo_drain_cap = 16u;
        if (const char* sd_env = getenv("GPUCC_SOLO_DRAIN")) {
            int v = atoi(sd_env);
            if (v >= 0 && v <= (int)SOLO_MAX_ITEMS) solo_drain_cap = (uint32_t)v;
        }
        uint32_t drain_lim = (n_solo_total < solo_drain_cap) ? n_solo_total : solo_drain_cap;
        uint32_t skel_need = (n_par_funcs > 0u) ? ((n_par_funcs < (max_solo_sms >> 2)) ? n_par_funcs : (max_solo_sms >> 2)) : 0u;
        if (skel_need == 0u && n_par_funcs > 0u) skel_need = 1u;
        uint32_t want_solo = (drain_lim > skel_need) ? drain_lim : skel_need;
        uint32_t n_solo_cap = (main_blocks >= sm_cnt * 2u && max_solo_sms > 0u)
                              ? ((want_solo < max_solo_sms) ? want_solo : max_solo_sms)
                              : 0u;
        if (n_solo_cap == 0u) drain_lim = 0u;

        auto launch_parse = [&](uint32_t grid_n, uint32_t bdim, uint32_t phase, const uint32_t* fb_ptr, uint32_t n_fb) {
            if (grid_n == 0) return;
            uint32_t p_lpw = (phase == 1u) ? parse_lpw : 1u;
            uint32_t cas_cl = (phase == 1u && enable_dual_lean) ? 1u : 0u;
            k_arch_d_parse_to_ir<true, true><<<grid_n, bdim>>>(
                ts, pch_ts, d_envs, d_jobs, d_vals_out, total_funcs,
                d_bumps, d_scratches, d_ir_arena, d_bumps + 1, IR_ARENA_CAP, d_meta,
                sm_cnt, d_sm_heavy, d_heavy_armed, phase,
                d_par_funcs, n_par_funcs, d_par_chunks, n_par_chunks,
                d_job_par_id, d_solo_ids, n_solo_total, n_solo_cap, drain_lim, fb_ptr, n_fb, d_par_sched,
                d_def_static, d_par_ctrl + 9, p_lpw, cas_cl, d_ptr, d_ir_facts, d_fxv);
        };

        // 4. FUSED Phase 1: Solo-SM Top-16 + Skeletons + Dynamic Parallel Chunks + Bulk!
        // When GPUCC_DUAL_LEAN=1, launch Upgraded Lean bottom-up on a concurrent non-blocking CUDA stream!
        static cudaStream_t s_lean_stream = nullptr;
        static cudaEvent_t  s_lean_done   = nullptr;
        if (enable_dual_lean) {
            if (!s_lean_stream) {
                CUDA_CHECK(cudaStreamCreateWithFlags(&s_lean_stream, cudaStreamNonBlocking));
                CUDA_CHECK(cudaEventCreateWithFlags(&s_lean_done, cudaEventDisableTiming));
            }
            k_arch_d_parse_lean<<<lean_blocks, 64, 0, s_lean_stream>>>(
                ts, pch_ts, d_envs, d_jobs, d_vals_out, total_funcs,
                d_lean_stats + 18u, d_job_par_id, d_lean_bufs,
                d_ir_arena, d_bumps + 1, IR_ARENA_CAP, d_meta, lean_lpw, tr ? d_lean_stats : nullptr,
                dual_lean_max_toks, 1u, d_bumps, d_lean_bail, d_lean_stats + 19u);
            CUDA_CHECK(cudaEventRecord(s_lean_done, s_lean_stream));
        }
        launch_parse(main_blocks, 64u, 1u, d_par_fallback, 0u);
        if (enable_dual_lean) {
            CUDA_CHECK(cudaStreamWaitEvent(0, s_lean_done, 0));
            uint32_t h_lean_bails = 0u;
            CUDA_CHECK(cudaMemcpy(&h_lean_bails, d_lean_stats + 19u, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            if (h_lean_bails > 0u) {
                CUDA_CHECK(cudaMemsetAsync(d_par_sched + 18u, 0, sizeof(uint32_t)));
                uint32_t fb_blks = ((h_lean_bails + 1u) >> 1 < main_blocks) ? ((h_lean_bails + 1u) >> 1) : main_blocks;
                if (fb_blks < 1u) fb_blks = 1u;
                launch_parse(fb_blks, 64u, 2u, d_lean_bail, h_lean_bails);
            }
        }
        if (tr) CUDA_CHECK(cudaEventRecord(pe_main));

        // 5. Parallel 128-Thread-Per-Function IR Stitch + Rare Serial Fallback!
        if (n_par_funcs > 0) {
            k_par_stitch<<<n_par_funcs, 128>>>(
                ts.d_src, d_envs, d_jobs, d_ir_arena, d_bumps + 1, IR_ARENA_CAP, d_meta,
                d_par_funcs, n_par_funcs, d_par_chunks, d_par_fallback, d_par_ctrl + 6, d_ir_facts);
            CUDA_CHECK(cudaMemcpy(&h_par_ctrl[6], d_par_ctrl + 6, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            uint32_t n_fb = (h_par_ctrl[6] < PAR_MAX_FUNCS) ? h_par_ctrl[6] : PAR_MAX_FUNCS;
            if (n_fb > 0) {
                CUDA_CHECK(cudaMemsetAsync(d_par_sched + 18u, 0, sizeof(uint32_t)));
                uint32_t fb_blks = ((n_fb + 1u) >> 1 < main_blocks) ? ((n_fb + 1u) >> 1) : main_blocks;
                if (fb_blks < 1u) fb_blks = 1u;
                launch_parse(fb_blks, 64u, 2u, d_par_fallback, n_fb);
            }
        }

        // 5b. Cross-TU GPU ICF Verification & Rare Fallback (ONLY for canonicals with rodata/asm/mismatched linkage!)
        if (enable_icf) {
            k_icf_verify_canons<<<warp_blocks, 128>>>(
                d_envs, d_pch_envs_ptr, d_tu_pch_id, d_jobs, d_ir_arena, d_meta, d_icf_has_dup, d_icf_ok, total_funcs);
            k_icf_resolve_dups<<<icf_blocks, 256>>>(
                ts.d_src, d_envs, d_pch_envs_ptr, d_tu_pch_id, d_jobs, d_ir_arena, d_meta,
                d_icf_canon, d_icf_ok, d_icf_fb, d_icf_stats + 2u, total_funcs);
            CUDA_CHECK(cudaMemcpy(h_icf_stats, d_icf_stats, sizeof(uint32_t) * 3u, cudaMemcpyDeviceToHost));
            uint32_t n_icf_fb = h_icf_stats[2];
            if (n_icf_fb > 0u) {
                CUDA_CHECK(cudaMemsetAsync(d_par_sched + 18u, 0, sizeof(uint32_t)));
                uint32_t fb_blks = ((n_icf_fb + 1u) >> 1 < main_blocks) ? ((n_icf_fb + 1u) >> 1) : main_blocks;
                if (fb_blks < 1u) fb_blks = 1u;
                launch_parse(fb_blks, 64u, 2u, d_icf_fb, n_icf_fb);
            }
        }
        // 5c. 256-Thread-Per-Array Parallel Deferred Local Static Array Initializer (xbmdec/xpmdec/etc.)!
        {
            uint32_t h_def_static = 0u;
            CUDA_CHECK(cudaMemcpy(&h_def_static, d_par_ctrl + 9, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            uint32_t n_def_s = (h_def_static < DEF_STATIC_CAP) ? h_def_static : DEF_STATIC_CAP;
            if (n_def_s > 0u) {
                k_par_local_static_init<<<n_def_s, 256>>>(ts, pch_ts, d_envs, d_def_static, n_def_s);
            }
        }
        if (tr) CUDA_CHECK(cudaEventRecord(pe_st));

        // 6. Warp-Parallel Global Post-IR Dead `static inline` Pruning across ALL 82 SMs!
        k_post_ir_seed<<<num_tus, 128>>>(ts.d_src, d_tus, d_envs, d_jobs, num_tus);
        uint32_t mark_blocks = (total_funcs + 255u) / 256u;
        for (int iter = 0; iter < 64; iter++) {
            k_post_ir_scan<<<warp_blocks, 128>>>(
                ts.d_src, d_envs, d_pch_envs_ptr, d_tu_pch_id, d_jobs, d_ir_arena, d_meta,
                enable_icf ? d_icf_canon : nullptr, enable_icf ? d_icf_ok : nullptr, total_funcs);
            CUDA_CHECK(cudaMemsetAsync(d_par_ctrl + 8, 0, sizeof(uint32_t)));
            k_post_ir_mark<<<mark_blocks, 256>>>(d_envs, d_jobs, total_funcs, d_par_ctrl + 8);
            uint32_t h_chg = 0;
            CUDA_CHECK(cudaMemcpy(&h_chg, d_par_ctrl + 8, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            if (!h_chg) break;
        }
        if (enable_icf) {
            k_icf_mark_keep<<<icf_blocks, 256>>>(d_jobs, d_icf_canon, total_funcs);
        }
        k_post_ir_finalize<<<num_tus, 128>>>(d_tus, d_envs, d_jobs, d_meta, num_tus);
    }
    CUDA_CHECK(cudaEventRecord(P.ev1));
    CUDA_CHECK(cudaEventSynchronize(P.ev1));
    CUDA_CHECK(cudaEventElapsedTime(&fms, P.ev0, P.ev1));
    prof.gpu_func_parse_ir_ms = fms;
    be_dump("3ir", d_jobs, total_funcs, d_meta, d_ir_arena, nullptr);
    if (tr) {
        float mp = 0, ms = 0, mm = 0, mst = 0, mpr = 0;
        if (total_funcs > 0) {
            CUDA_CHECK(cudaEventElapsedTime(&ms, P.ev0, pe_skel));      // ICF + Lean
            CUDA_CHECK(cudaEventElapsedTime(&mp, pe_skel, pe_plan));    // Match + Plan
            CUDA_CHECK(cudaEventElapsedTime(&mm, pe_plan, pe_main));    // Fused Main
            CUDA_CHECK(cudaEventElapsedTime(&mst, pe_main, pe_st));     // Stitch + ICF verify
            CUDA_CHECK(cudaEventElapsedTime(&mpr, pe_st, P.ev1));       // Post-IR prune
        }
        cudaEventDestroy(pe_plan); cudaEventDestroy(pe_skel);
        cudaEventDestroy(pe_main); cudaEventDestroy(pe_st);
        ParseTraceRec pt{};
        CUDA_CHECK(cudaMemcpy(&pt, d_ptr, sizeof(ParseTraceRec), cudaMemcpyDeviceToHost));
        char fnm[96] = "?";
        if (pt.tu_id < num_tus && pt.sym_id < MAX_SYMS_TU) {
            SymRec sr{};
            CUDA_CHECK(cudaMemcpy(&sr, h_envs[pt.tu_id].syms + pt.sym_id, sizeof(SymRec), cudaMemcpyDeviceToHost));
            uint32_t nl = sr.name_len < 95 ? sr.name_len : 95;
            if (nl > 0 && !(sr.name_off & 0xC0000000u)) {
                CUDA_CHECK(cudaMemcpy(fnm, ts.d_src + sr.name_off, nl, cudaMemcpyDeviceToHost));
                fnm[nl] = 0;
            } else if (nl > 0 && (sr.name_off & 0x40000000u) && pch_ts.d_src) {
                CUDA_CHECK(cudaMemcpy(fnm, pch_ts.d_src + (sr.name_off & 0x3FFFFFFFu), nl, cudaMemcpyDeviceToHost));
                fnm[nl] = 0;
            }
        }
        int occ_blks = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_blks, k_arch_d_parse_to_ir<true, true>, 64, 0);
        fprintf(stderr, "[TRACE] ParseIR done (%.2fms [plan=%.2f skel=%.2f main=%.2f st=%.2f pr=%.2f] par=%u(sw=%u,if=%u,seq=%u) ch=%u fb=%u occ=%d slow_fn=%uKclk@tu=%u:%s(%u toks -> %u ir))\n",
                fms, mp, ms, mm, mst, mpr, h_par_ctrl[0], h_par_ctrl[2], h_par_ctrl[3], h_par_ctrl[4],
                h_par_ctrl[1], h_par_ctrl[6],
                occ_blks, pt.max_kclk, pt.tu_id, fnm, pt.tok_len, pt.ir_len);
        fprintf(stderr, "  [PROF-PARSE] const=%lluK(%u) inval=%lluK(%u,%utoks) inl=%lluK(i1=%u,i4=%u,%utoks) asm=%lluK(%u) rw=%lluK(%u) sym=%lluK(%u) typep=%lluK(%u)\n",
                (unsigned long long)(pt.prof.clk_const >> 10), pt.prof.cnt_const,
                (unsigned long long)(pt.prof.clk_inval >> 10), pt.prof.cnt_inval, pt.prof.toks_inval,
                (unsigned long long)(pt.prof.clk_inline >> 10), pt.prof.cnt_inl1, pt.prof.cnt_inl4, pt.prof.toks_inl,
                (unsigned long long)(pt.prof.clk_asm >> 10), pt.prof.cnt_asm,
                (unsigned long long)(pt.prof.clk_assign_rw >> 10), pt.prof.cnt_assign_rw,
                (unsigned long long)(pt.prof.clk_sym >> 10), pt.prof.cnt_sym,
                (unsigned long long)(pt.prof.clk_type_probe >> 10), pt.prof.cnt_type_probe);
        fprintf(stderr, "[TRACE] inline5 call sites: inlined=%u (%u toks) rejected: arity=%u ir_room=%u budget=%u depth=%u active=%u cold=%u\n",
                pt.inl5[0], pt.inl5[1], pt.inl5[2], pt.inl5[3], pt.inl5[4], pt.inl5[5], pt.inl5[6], pt.inl5[7]);
        if (enable_icf && total_funcs > 0u) {
            uint32_t tot_dup = h_icf_stats[0] + h_icf_stats[1];
            uint32_t net_dup = (tot_dup > h_icf_stats[2]) ? (tot_dup - h_icf_stats[2]) : 0u;
            fprintf(stderr, "  [TRACE-ICF] pch_dup=%u nonpch_dup=%u fb=%u net_saved=%u/%u (%.1f%%)\n",
                    h_icf_stats[0], h_icf_stats[1], h_icf_stats[2], net_dup, total_funcs,
                    100.0 * (double)net_dup / (double)total_funcs);
        }
        if ((enable_lean || enable_dual_lean) && total_funcs > 0u) {
            CUDA_CHECK(cudaMemcpy(h_lean_stats, d_lean_stats, sizeof(uint32_t) * 20u, cudaMemcpyDeviceToHost));
            fprintf(stderr, "  [TRACE-LEAN%s] ok=%u/%u (%.1f%% of total, lean_ms=%.2f, dual_bails=%u) bails: sig=%u tok=%u ty=%u decl=%u lval=%u ovf=%u prim=%u sym=%u call=%u post=%u un=%u bin=%u cnst=%u\n",
                    enable_dual_lean ? "-DUAL" : "",
                    h_lean_stats[0], h_lean_stats[1], 100.0 * (double)h_lean_stats[0] / (double)total_funcs, ms, h_lean_stats[19],
                    h_lean_stats[3], h_lean_stats[4], h_lean_stats[5], h_lean_stats[8], h_lean_stats[9],
                    h_lean_stats[10], h_lean_stats[11], h_lean_stats[12], h_lean_stats[13], h_lean_stats[14],
                    h_lean_stats[15], h_lean_stats[16], h_lean_stats[17]);
        }
        fflush(stderr);
    }

    // ========================================================
    // Kernel D2: 32-Lane Warp-Cooperative Peephole + SMEM RegAlloc!
    // ========================================================
    OptTraceRec* d_otr = tr ? P.opt_trace.ensure<OptTraceRec>(1) : nullptr;
    if (tr) CUDA_CHECK(cudaMemsetAsync(d_otr, 0, sizeof(OptTraceRec)));
    uint32_t ir_used = 0;
    // (the lowering stage reuses FuncJob::error_code, so collect code generation failures here)
    if (total_funcs > 0u) k_check_job_errors<<<(total_funcs + 255u) / 256u, 256>>>(d_jobs, total_funcs, d_envs);
    CUDA_CHECK(cudaMemcpy(&ir_used, d_bumps + 1, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (ir_used > IR_ARENA_CAP) {
        char b[128]; snprintf(b, sizeof(b), "IR arena overflow (%u > %u ops): some functions were not compiled", ir_used, IR_ARENA_CAP);
        out.errors.push_back({UINT32_MAX, b});
        ir_used = IR_ARENA_CAP;
    }
    uint32_t* d_ir_to_byte  = P.ir_to_byte.ensure<uint32_t>(ir_used + 16);
    // GPUCC_OPT2 = pass mask (0 disables); GPUCC_OPT2_LO/HI limit it to a range of functions (debugging).
    static const uint32_t s_opt2 = []() { const char* e = getenv("GPUCC_OPT2"); return e ? (uint32_t)strtoul(e, nullptr, 0) : 0xFFFFFFFFu; }();
    // GPUCC_O2_CHECK=1: the optimiser checks what its stages promise each other (o2_check_live, o2r_check); a broken promise is an error.
    static const int s_o2_check = []() { const char* e = getenv("GPUCC_O2_CHECK"); return e ? atoi(e) : 0; }();
    // GPUCC_DU_SELFCHECK=1: the table behind o2_du() against the function it is derived from, then exit.
    static const int s_du_chk = []() {
        if (!getenv("GPUCC_DU_SELFCHECK")) return 0;
        uint64_t cnt = 0;
        const uint32_t bad = o2_du_selfcheck(true, &cnt);
        fprintf(stderr, "[o2_du selfcheck] %u differences in %llu comparisons\n", bad, (unsigned long long)cnt);
        exit(bad ? 1 : 0);
        return 0;
    }();
    (void)s_du_chk;
    // GPUCC_OPT2B = second pass mask (bits O2B_*); GPUCC_OPT2_ROUNDS = N stops the opt2 driver after N
    // rounds (1..15, debugging: to look at the code in between). Both travel in one kernel argument.
    static const uint32_t s_opt2b = []() {
        const char* e = getenv("GPUCC_OPT2B"); const char* r = getenv("GPUCC_OPT2_ROUNDS");
        // "0x..." is the whole mask; "-0x..." is the default without these bits, "+0x..." the default with them
        // (what a test that switches one pass off should use: it stays right when a pass is added).
        uint32_t m = O2B_DEFAULT;
        if (e && e[0] == '-') m &= ~(uint32_t)strtoul(e + 1, nullptr, 0);
        else if (e && e[0] == '+') m |= (uint32_t)strtoul(e + 1, nullptr, 0);
        else if (e) m = (uint32_t)strtoul(e, nullptr, 0);
        const uint32_t lim = r ? (uint32_t)strtoul(r, nullptr, 0) : 0u;
        return (m & O2B_ALL) | ((lim > 15u ? 15u : lim) << 28);
    }();
    // GPUCC_OPT2C = the switches O2F_* of gpu_ir_latefold.cuh, spelled like GPUCC_OPT2B.
    static const uint32_t s_opt2c = []() {
        const char* e = getenv("GPUCC_OPT2C");
        uint32_t m = O2F_DEFAULT;
        if (e && e[0] == '-') m &= ~(uint32_t)strtoul(e + 1, nullptr, 0);
        else if (e && e[0] == '+') m |= (uint32_t)strtoul(e + 1, nullptr, 0);
        else if (e) m = (uint32_t)strtoul(e, nullptr, 0);
        return m & 0xFFFFu;
    }();
    // GPUCC_OLD_PROM: how many callee-saved registers the use-count promotion (Step 2C of
    // opt_regalloc_warp) may take, 0..5. It pins a register to one local for the whole function; the
    // frame-slot stage of opt2 shares registers between live ranges and does better without it
    // (measured on the five benchmark programs), so the default is 0 while that stage is on.
    static const int s_old_prom = []() {
        const char* e = getenv("GPUCC_OLD_PROM");
        int v = e ? atoi(e) : (((s_opt2 & 4096u) && (s_opt2 & 2u) && (s_opt2 & 4u)) ? 0 : 5);
        return v < 0 ? 0 : (v > 5 ? 5 : v);
    }();
    static const uint32_t s_opt2_lo = []() { const char* e = getenv("GPUCC_OPT2_LO"); return e ? (uint32_t)atoi(e) : 0u; }();
    static const uint32_t s_opt2_hi = []() { const char* e = getenv("GPUCC_OPT2_HI"); return e ? (uint32_t)atoi(e) : 0xFFFFFFFFu; }();
    // GPUCC_OPT2_BIG: 0 = never use k_opt2_big, 1 (default) = when it pays off, N > 1 = whenever the
    // longest function has at least N IR ops.
    static const uint32_t s_opt2_big = []() { const char* e = getenv("GPUCC_OPT2_BIG"); return e ? (uint32_t)atoi(e) : 1u; }();
    CUDA_CHECK(cudaEventRecord(P.ev0));
    if (total_funcs > 0) {
        // d_ir_to_byte doubles as opt2's liveness scratch (one word per IR op) before lowering fills it.
        uint32_t* d_o2_L   = s_opt2 ? d_ir_to_byte : nullptr;
        O2Pre*    d_o2_pre = nullptr;
        uint32_t* d_o2_slot = nullptr;
        uint32_t* d_o2_work = nullptr;
        uint32_t* d_o2_ctl = P.opt2_ctl.ensure<uint32_t>(O2C_LIST + O2C_ENT * O2_BIG_CAP);
        uint32_t  big_min  = 0xFFFFFFFFu;
        if (s_opt2) {
            // Longest function and total IR length of the batch. The IR arena is reserved from an
            // estimate and mostly empty, so the cached transfer functions get a compact buffer of
            // their own: each function takes its part of it when its turn comes.
            uint32_t h_ctl[2] = {0u, 0u};
            CUDA_CHECK(cudaMemsetAsync(d_o2_ctl, 0, O2C_LIST * sizeof(uint32_t)));
            k_opt2_measure<<<(total_funcs + 255u) / 256u, 256>>>(d_meta, d_vals_out, total_funcs, d_o2_ctl);
            CUDA_CHECK(cudaMemcpy(h_ctl, d_o2_ctl, sizeof(h_ctl), cudaMemcpyDeviceToHost));
            const uint32_t n_max = h_ctl[O2C_MAX_LEN];
            d_o2_pre = P.opt2_pre.ensure<O2Pre>((size_t)h_ctl[O2C_SUM_LEN] + (size_t)total_funcs * O2V_PAD + 16);
            // (work areas: one per warp of the main kernel, then one per block of k_opt2_big)
            // (the frame-slot and address-slot stages need the work area; those two, call alignment, the
            //  temporaries stage and the loop stage need the per-op scratch)
            if ((s_opt2 & 4096u) || (s_opt2b & O2B_ADDRSLOT)) d_o2_work = P.opt2_work.ensure<uint32_t>(O2S_WORK * ((size_t)warp_blocks * 4u + O2_BIG_CAP));
            if ((s_opt2 & (4096u | 65536u | 262144u | (1u << 20))) || (s_opt2b & O2B_ADDRSLOT)) d_o2_slot = P.opt2_slot.ensure<uint32_t>(O2S_W * ((size_t)h_ctl[O2C_SUM_LEN] + (size_t)total_funcs * O2V_PAD + 16));
            // A warp runs opt2 on a long function slowly: its passes branch on the op kind, so 32 lanes
            // on 32 different ops take turns (about 1.4 us per op of the function, measured on gfx1100).
            // k_opt2_big gives every chunk its own warp (about 0.53 us per op) but runs after the main
            // kernel, so it only pays off when the main kernel would otherwise wait for one long
            // function. That is the case when the longest function is long relative to the whole batch.
            const uint64_t pays_from = (s_opt2_big > 1u) ? (uint64_t)s_opt2_big : (uint64_t)ir_used / O2_BIG_BATCH_DIV;
            if (s_opt2_big != 0u && n_max >= O2_BIG_MIN && (uint64_t)n_max >= pays_from)
                big_min = (n_max / 8u > O2_BIG_MIN) ? (n_max / 8u) : O2_BIG_MIN;
        }
        // GPUCC_XSLOT=0: floating-point locals stay in the frame (o2_xslot_stage off, the older whole-function promotion on)
        static const uint32_t s_xslot = []() { const char* e = getenv("GPUCC_XSLOT"); return (e && atoi(e) == 0) ? 0u : O2_TGT_XSLOT; }();
        static const uint32_t s_exit = []() { const char* e = getenv("GPUCC_EARLY_EXIT"); return (e && atoi(e) == 0) ? 0u : O2_TGT_EXIT; }();
        // GPUCC_LOOPMEM=0: a loop loads from memory every time (o2p_stage off; gpu_ir_loopmem.cuh)
        static const uint32_t s_lmem = []() { const char* e = getenv("GPUCC_LOOPMEM"); return (e && atoi(e) == 0) ? 0u : O2_TGT_LMEM; }();
        // GPUCC_RANGES=0: no o2_range_stage; 1: whole live ranges only; 2: also parts of them (gpu_ir_ranges.cuh).
        static const uint32_t s_ranges = []() { const char* e = getenv("GPUCC_RANGES"); const int v = e ? atoi(e) : 2; return v <= 0 ? 0u : v == 1 ? O2_TGT_RANGES : (O2_TGT_RANGES | O2_TGT_RSPLIT); }();
        if (s_o2_check && total_funcs) {
            std::vector<IrFuncMeta> hm(total_funcs);
            CUDA_CHECK(cudaMemcpy(hm.data(), d_meta, sizeof(IrFuncMeta) * total_funcs, cudaMemcpyDeviceToHost));
            size_t sum = 0;
            for (const IrFuncMeta& m : hm) if (m.ir_len < (1u << 24)) sum += 3u * (size_t)m.ir_len;
            IrOp* d_keep = P.opt2_keep.ensure<IrOp>(sum + 16);
            sum = 0;
            for (IrFuncMeta& m : hm) { m.chk = m.chk_op = m.chk_regs = m.chk_len = 0; m.chk_ops = nullptr; if (m.ir_len < (1u << 24)) { m.chk_ops = d_keep + sum; m.chk_cap = m.ir_len; sum += 3u * (size_t)m.ir_len; } }
            CUDA_CHECK(cudaMemcpy(d_meta, hm.data(), sizeof(IrFuncMeta) * total_funcs, cudaMemcpyHostToDevice));
        }
        // GPUCC_VREGS: registers for whole functions (docs/vregs.md). Default 1; 0: off, the older stages alone. The value is 1 + the mode bits VR_* << 1.
        static const uint32_t s_vregs = []() { const char* e = getenv("GPUCC_VREGS"); return e ? (uint32_t)strtoul(e, nullptr, 0) : 1u; }();
        const uint32_t prof_use = prof_host().use_file.empty() ? 0u : prof_env_num("GPUCC_PGO", PROF_USE_DEFAULT);
        const uint32_t prof_vr = ((prof_use & PROF_USE_REGS) ? VR_MEAS : 0u) | ((prof_use & PROF_USE_REGS2) ? VR_MEAS | VR_MEAS2 : 0u);
        const bool vregs = (s_vregs & 1u) && s_opt2 && !(compile_flags & CF_KERNEL_MODEL);
        // GPUCC_LATE2: the switches O2H_* (gpu_ir_latefold2.cuh), 1 swap, 2 width, 4 blsr, 8 shift and multiply, 16 copy; 0 = none
        static const uint32_t s_late2 = []() { const char* e = getenv("GPUCC_LATE2"); return ((e ? (uint32_t)strtoul(e, nullptr, 0) : 31u) << 3) & O2H_ALL; }();
        const uint32_t o2_tgt_w = o2_target_word(gpucc_target_cfg_ref()) | s_late2 | s_exit | s_xslot | s_lmem | s_ranges | (s_o2_check ? O2_TGT_CHECK : 0u) | (s_opt2c << 16);
        // GPUCC_VREG_EARLY=1: the stage stands in the place of the frame-slot and ranges stages, the rest of opt2 goes on behind it (k_vreg_rest);
        // 2: and once more behind the loop stage. Default 0: behind the loop stage only.
        static const uint32_t s_vr_early = []() { const char* e = getenv("GPUCC_VREG_EARLY"); return e ? (uint32_t)atoi(e) : 0u; }();
        const uint32_t vr_early = (vregs && d_o2_work && d_o2_slot && (s_opt2 & 4096u)) ? s_vr_early : 0u;
        // GPUCC_INVLOAD=0: loads that give the same value in every iteration stay in the loop (gpu_ir_invload.cuh)
        static const uint32_t s_invld = []() { const char* e = getenv("GPUCC_INVLOAD"); return (e && atoi(e) == 0) ? 0u : O2_SW_INVLD; }();
        // GPUCC_FPFOLD=0 (or -frounding-math): floating-point arithmetic on constants is left to the program (gpu_ir_fpfold.cuh)
        // GPUCC_SEARCH=0: loops that look for an element go one element at a time (gpu_ir_search.cuh)
        static const uint32_t s_srch = []() { const char* e = getenv("GPUCC_SEARCH"); return (!(e && atoi(e) == 0) && !getenv("GPUCC_ENABLE_LEAN") && !getenv("GPUCC_DUAL_LEAN")) ? O2_SW_SEARCH : 0u; }();
        // GPUCC_BLOCKCSE=0: a value computed again in the same straight run of code is computed again (gpu_ir_blockcse.cuh)
        static const uint32_t s_bcse = []() { const char* e = getenv("GPUCC_BLOCKCSE"); return (e && atoi(e) == 0) ? 0u : O2_SW_BCSE; }();
        // GPUCC_SPLITCOPY=0: a small structure is copied 8 bytes at a time even if it is read in parts (gpu_ir_splitcopy.cuh)
        static const uint32_t s_splc = []() { const char* e = getenv("GPUCC_SPLITCOPY"); return (e && atoi(e) == 0) ? 0u : O2_SW_SPLIT; }();
        // GPUCC_GLOBSLOT=0: a global is known along straight code only, not across the arms of an `if` and in front of loops (gpu_ir_globslot.cuh; docs/hunt.md)
        static const uint32_t s_gsl = []() { const char* e = getenv("GPUCC_GLOBSLOT"); return (e && atoi(e) == 0) ? 0u : O2_SW_GSLOT; }();
        // GPUCC_XADDR=1 (off): a floating-point local whose address was taken may leave memory when the address is gone (o2x_unmark; docs/hunt.md)
        static const uint32_t s_xad = []() { const char* e = getenv("GPUCC_XADDR"); return (e && atoi(e) != 0) ? O2_SW_XADDR : 0u; }();
        static const uint32_t s_fpf = []() { const char* e = getenv("GPUCC_FPFOLD"); return (e && atoi(e) == 0) ? 0u : O2_SW_FPFOLD; }();
        // GPUCC_ARGHOME=0: an argument passed in memory is used from the function's own frame (gpu_ir_arghome.cuh)
        static const uint32_t s_home = []() { const char* e = getenv("GPUCC_ARGHOME"); return (e && atoi(e) == 0) ? 0u : O2_SW_HOME; }();
        // GPUCC_FMIN=0: `if (x < best) { best = x; place = p; }` on double / float keeps its branch (gpu_ir_fminmax.cuh)
        static const uint32_t s_fmin = []() { const char* e = getenv("GPUCC_FMIN"); return (e && atoi(e) == 0) ? 0u : O2_SW_FMIN; }();
        // GPUCC_XCALL=0: a floating-point value that lives across a call stays in the frame all its life (gpu_ir_xslot.cuh)
        static const uint32_t s_xcall = []() { const char* e = getenv("GPUCC_XCALL"); return (e && atoi(e) == 0) ? 0u : O2_SW_XCALL; }();
        // GPUCC_XVEC=0: a vector goes through the frame from one statement to the next (gpu_ir_xvec.cuh)
        static const uint32_t s_xvec = []() { const char* e = getenv("GPUCC_XVEC"); return (e && atoi(e) == 0) ? 0u : O2_SW_XVEC | (e && atoi(e) == 3 ? O2_SW_XNAN : 0u); }();
        // GPUCC_XMEM=0: a float / double in a part of the frame that a pointer may reach is loaded again at every use (o2m_stage)
        static const uint32_t s_xmem = []() { const char* e = getenv("GPUCC_XMEM"); return (e && atoi(e) == 0) ? 0u : O2_SW_XMEM; }();
        // GPUCC_P32CMP=0: small pointers are decoded before they are compared (gpu_ir_p32cmp.cuh)
        static const uint32_t s_p32cmp = []() { const char* e = getenv("GPUCC_P32CMP"); return (e && atoi(e) == 0) ? 0u : O2_SW_P32CMP; }();
        // GPUCC_GLOBMEM=0: nothing is remembered of the memory of named objects from one access to the next (o2m_stage, o2p_stage)
        static const uint32_t s_gmem = []() { const char* e = getenv("GPUCC_GLOBMEM"); return (e && atoi(e) == 0) ? 0u : O2_SW_GLOBMEM; }();
        // GPUCC_GVN=0: a value is looked for only in its own run of code; 1 .. 3: how soon one is kept (gpu_ir_gvn.cuh)
        static const uint32_t s_gvn = []() { const char* e = getenv("GPUCC_GVN"); const int v = e ? atoi(e) : 1; return ((v & 1) ? O2_SW_GVN : 0u) | ((v & 2) ? O2_SW_GVN2 : 0u); }();
        // GPUCC_RIPMEM=0: the address of a global is made in a register for every access (gpu_ir_ripmem.cuh)
        static const uint32_t s_ripm = []() { const char* e = getenv("GPUCC_RIPMEM"); return (e && atoi(e) == 0) ? 0u : O2_SW_RIPMEM; }();
        // GPUCC_SHRINK=0: every function makes its frame at the entry (gpu_ir_shrink.cuh)
        static const uint32_t s_shrk = []() { const char* e = getenv("GPUCC_SHRINK"); return (e && atoi(e) == 0) ? 0u : O2_SW_SHRINK; }();
        // GPUCC_BLOCKORDER=0: blocks stay in the order of the source (gpu_ir_blockorder.cuh)
        static const uint32_t s_bord = []() { const char* e = getenv("GPUCC_BLOCKORDER"); const int v = e ? atoi(e) : 2; return v == 0 ? 0u : v == 1 ? O2_SW_BORDER : O2_SW_BORDER | O2_SW_BSWITCH; }();
        // GPUCC_SXDEF=0: an `int` index is sign-extended at every use (gpu_ir_sxdef.cuh)
        static const uint32_t s_sxdef = []() { const char* e = getenv("GPUCC_SXDEF"); return (e && atoi(e) == 0) ? 0u : O2_SW_SXDEF; }();
        // GPUCC_BITSEL=0: `if (code & mask) ++i;` keeps its branch (gpu_ir_bitsel.cuh); so it does when the target wants no conditional moves
        static const uint32_t s_bsel = []() { const char* e = getenv("GPUCC_BITSEL"); return (e && atoi(e) == 0) ? 0u : (e && atoi(e) == 1) ? O2_SW_BITSEL : O2_SW_BITSEL | O2_SW_BITFAR; }();
        // GPUCC_FPCONST=0: floating-point constants are made in general registers (gpu_ir_fpconst.cuh)
        static const uint32_t s_fpconst = []() { const char* e = getenv("GPUCC_FPCONST"); return (e && atoi(e) == 0) ? 0u : O2_SW_FPCONST; }();
        // GPUCC_JUMPS=0: a jump to a question that is settled on the way stops there (gpu_ir_jumps.cuh)
        static const uint32_t s_jumps = []() { const char* e = getenv("GPUCC_JUMPS"); return (e && atoi(e) == 0) ? 0u : O2_SW_JUMPS; }();
        // GPUCC_XCOPY=0: register copies stay although one register could serve both sides (gpu_ir_xcopy.cuh); 1: XMM registers only
        static const uint64_t s_xcopy = []() { const char* e = getenv("GPUCC_XCOPY"); const int v = e ? atoi(e) : 2; return v == 0 ? 0ull : v == 1 ? O2_SW_XCOPY : O2_SW_XCOPY | O2_SW_XCOPYG; }();
        // GPUCC_CMPJMP=0: no compare is saved because the flags are still there, and a jump to a short test stays a jump (gpu_ir_cmpjmp.cuh)
        static const uint64_t s_cmpj = []() { const char* e = getenv("GPUCC_CMPJMP"); return (e && atoi(e) == 0) ? 0ull : O2_SW_CMPJMP; }();
        const uint64_t o2_sw2 = s_xcopy | s_cmpj | s_jumps | ((gpucc_target_cfg_ref().fe_off & FE_NONPIE) ? O2_SW_ABSMEM : 0u) | s_gvn | s_xvec | s_gsl | s_xad | s_shrk | s_bord | s_sxdef | s_fpconst | s_splc | s_gmem | s_ripm | (gpucc_target_cfg_ref().cmov_max_ops >= 2 ? s_bsel : 0u) | (vr_early ? O2_SW_EARLY : vregs ? O2_SW_VREG : 0u) | s_invld | s_fmin | s_home | ((gpucc_target_cfg_ref().fe_off & FE_NO_FP_FOLD) ? 0u : s_fpf) | s_p32cmp | s_xcall | s_xmem | s_bcse |
            ((gpucc_target_cfg_ref().isa & TGT_FMA) ? O2_SW_FMA | ((gpucc_target_cfg_ref().isa & TGT_FP_CONTRACT) ? O2_SW_CONTRACT : 0u) : 0u) |
            ((gpucc_target_cfg_ref().isa & (TGT_AVX2 | TGT_BMI1 | TGT_BMI2)) == (TGT_AVX2 | TGT_BMI1 | TGT_BMI2) ? s_srch : 0u);      // the second word of switches (O2_SW_*)
        if (vregs) k_vreg_clear<<<(total_funcs + 255u) / 256u, 256>>>(d_meta, total_funcs);
        // core1: kernel code has no red zone below RSP and keeps its frame-pointer chain (O2C_HOSTED, see o2c_frame_stage)
        // Target field cmov_max_ops = 0: no if-conversion (bit 9 of the mask). 1 = the one-op arms of
        // o2_ifconv_chunk only; 2 and more = the combiner's arms of up to that many ops as well (at most O2K_IFC_MAX).
        const uint32_t o2_tgt = gpucc_target_cfg_ref().cmov_max_ops ? s_opt2 : (s_opt2 & ~512u);
        const uint32_t o2_passes = cf_red_zone(compile_flags) ? o2_tgt : (o2_tgt & ~O2C_HOSTED);
        k_arch_d_opt_regalloc<<<warp_blocks, 128>>>(
            d_jobs, d_vals_out, d_envs, ts.d_src, total_funcs, d_bumps + 4, d_ir_arena, d_meta, d_otr,
            d_o2_L, o2_passes, s_opt2_lo, s_opt2_hi, d_o2_pre, d_o2_ctl, big_min, O2_BIG_CAP, d_o2_slot, d_o2_work, s_old_prom, s_opt2b, o2_tgt_w,
            d_ir_facts, o2_sw2);
        if (big_min != 0xFFFFFFFFu) {
            uint32_t n_big = 0;   // this copy waits for the kernel above
            CUDA_CHECK(cudaMemcpy(&n_big, d_o2_ctl + O2C_BIG_CNT, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            if (n_big > O2_BIG_CAP) n_big = O2_BIG_CAP;   // the rest were optimised in the kernel above
            if (n_big) k_opt2_big<<<n_big, O2_BIG_THREADS>>>(d_o2_ctl + O2C_LIST, d_ir_arena, d_o2_L, d_o2_pre, o2_passes, d_o2_slot, d_meta,
                                                  d_o2_work ? d_o2_work + O2S_WORK * (size_t)warp_blocks * 4u : nullptr, s_opt2b, o2_tgt_w,
                                                  d_ir_facts, o2_sw2);
        }
        if (vregs) {
            be_dump("4head", d_jobs, total_funcs, d_meta, d_ir_arena, nullptr);
            uint32_t h_sum = 0u;
            CUDA_CHECK(cudaMemcpy(&h_sum, d_o2_ctl + O2C_SUM_LEN, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            uint32_t* d_vc = P.vr_ctl.ensure<uint32_t>(VRC_LIST + VRC_ENT * O2_BIG_CAP);
            VrArgs va{d_ir_arena, d_meta, d_o2_L, d_o2_pre, d_o2_slot, d_ir_facts,
                      P.vr_arena.ensure<uint32_t>(64ull * h_sum + 5120ull * total_funcs + 16ull), d_vc, d_o2_work, warp_blocks * 4u, (o2_sw2 & ~(uint64_t)(O2_SW_EARLY | O2_SW_VREG)) | O2_SW_RESUME | (vr_early == 2u ? O2_SW_VREG : 0u),
                      o2_passes, s_opt2b, o2_tgt_w, (s_vregs >> 1) ^ (VR_BASE_MODE | (vr_early ? VR_EARLY_MODE : 0u) | prof_vr), big_min, total_funcs,
                      getenv("GPUCC_VREGS_LO") ? (uint32_t)atoi(getenv("GPUCC_VREGS_LO")) : 0u, getenv("GPUCC_VREGS_HI") ? (uint32_t)atoi(getenv("GPUCC_VREGS_HI")) : 0xFFFFFFFFu, o2_sw2};
            uint32_t h_st[VRC_LIST];
            const bool vst = getenv("GPUCC_VREGS_STAT") != nullptr;
            auto vt = std::chrono::high_resolution_clock::now();
            auto lap = [&](const char* what) {
                if (!vst) return;
                CUDA_CHECK(cudaDeviceSynchronize());
                const auto t = std::chrono::high_resolution_clock::now();
                fprintf(stderr, "[vregs] %s %.1f ms\n", what, std::chrono::duration<double, std::milli>(t - vt).count()); vt = t;
            };
            lap("before");
            // stage | rest of opt2 from the loop stage on; or stage | opt2 from the frame-slot stage on (| stage | from the loop stage on)
            for (int pass = 0; pass < (vr_early == 2u ? 4 : 2); pass++) {
                const int step = (pass & 1) ? ((vr_early && pass == 1) ? 2 : 1) : 0;
                if (pass == 2) va.mode &= ~(VR_FACTS | VR_SPARE);
                CUDA_CHECK(cudaMemsetAsync(d_vc, 0, VRC_LIST * sizeof(uint32_t)));
                if (step == 0 && (s_vregs & 0x100u)) { continue; }   // testing: the two halves of opt2 without the stage
                // The long functions run beside the short ones, on a stream of their own.
                static cudaStream_t s_vr = nullptr;
                if (!s_vr) CUDA_CHECK(cudaStreamCreateWithFlags(&s_vr, cudaStreamNonBlocking));
                uint32_t n_big = 0u;
                if (big_min != 0xFFFFFFFFu) {
                    k_vreg_list<<<(total_funcs + 255u) / 256u, 256>>>(va, step ? 1u : 0u);
                    CUDA_CHECK(cudaMemcpy(&n_big, d_vc + VRC_BIG, sizeof(uint32_t), cudaMemcpyDeviceToHost));
                    if (n_big > O2_BIG_CAP) n_big = O2_BIG_CAP;
                }
                if (n_big) { if (step == 2) k_vreg_rest_big<<<n_big, O2_BIG_THREADS, 0, s_vr>>>(va); else if (step) k_vreg_tail_big<<<n_big, O2_BIG_THREADS, 0, s_vr>>>(va); else k_vreg_big<<<n_big, O2_BIG_THREADS, 0, s_vr>>>(va); }
                if (step == 2) k_vreg_rest<<<warp_blocks, 128>>>(va); else if (step) k_vreg_tail<<<warp_blocks, 128>>>(va); else k_vreg<<<warp_blocks, 128>>>(va);
                if (vst && getenv("GPUCC_VREGS_STAT")[0] == '2') { CUDA_CHECK(cudaStreamSynchronize(0)); const auto t = std::chrono::high_resolution_clock::now(); fprintf(stderr, "[vregs] (short functions %.1f ms)\n", std::chrono::duration<double, std::milli>(t - vt).count()); }
                if (n_big) CUDA_CHECK(cudaStreamSynchronize(s_vr));
                lap(step == 2 ? "opt2 behind it" : step ? "rest" : "stage");
                if (step == 0 && vst) {
                    CUDA_CHECK(cudaMemcpy(h_st, d_vc, sizeof(h_st), cudaMemcpyDeviceToHost));
                    static const char* const nm[VR_NREASON] = {"done", "nothing", "too long", "ops", "jumps", "room", "liveness", "walk", "CHECK"};
                    fprintf(stderr, "[vregs]");
                    for (int r = 0; r < VR_NREASON; r++) if (h_st[VRC_STAT + r]) fprintf(stderr, " %s %u (%u ops)", nm[r], h_st[VRC_STAT + r], h_st[VRC_STAT + VR_NREASON + r]);
                    fprintf(stderr, "\n");
                    if (h_st[VRC_CLK + 10u]) for (int r = 0; r < 10; r++) fprintf(stderr, "%s%.2f%s", r ? " " : "[vregs] phases of the longest (ms): ", (double)(h_st[VRC_CLK + r + 1] - h_st[VRC_CLK + r]) / 1e5, r == 9 ? "\n" : "");
                }
                if (step == 0) be_dump("4vreg", d_jobs, total_funcs, d_meta, d_ir_arena, nullptr);
            }
        }
    }
    CUDA_CHECK(cudaEventRecord(P.ev1));
    CUDA_CHECK(cudaEventSynchronize(P.ev1));
    CUDA_CHECK(cudaEventElapsedTime(&fms, P.ev0, P.ev1));
    prof.gpu_ir_opt_regalloc_ms = fms;
    if (s_o2_check && total_funcs) {
        static const char* const what[] = { "", "liveness in front of the memory stage", "liveness behind the memory stage", "liveness behind the value pass",
            "liveness behind the ranges stage", "ranges stage: a slot is read from a register nothing wrote", "ranges stage: a register with two values",
            "the check did not come to an end" };
        std::vector<IrFuncMeta> hm(total_funcs);
        CUDA_CHECK(cudaMemcpy(hm.data(), d_meta, sizeof(IrFuncMeta) * total_funcs, cudaMemcpyDeviceToHost));
        if (d_ir_facts == nullptr) out.errors.push_back({UINT32_MAX, "optimiser check: too much in one run for the front-end facts, so the stages that need them (remembered memory, ranges) did not run"});
        for (uint32_t j = 0; j < total_funcs; j++) if (hm[j].chk_len && hm[j].chk_ops) {
            const uint32_t n = hm[j].chk_len;
            std::vector<IrOp> keep(3u * (size_t)n);
            CUDA_CHECK(cudaMemcpy(keep.data(), hm[j].chk_ops, keep.size() * sizeof(IrOp), cudaMemcpyDeviceToHost));
            O2ValueCheck vc{keep.data(), keep.data() + n, (const uint32_t*)(keep.data() + 2u * (size_t)n), n};
            if (vc.ok()) continue;
            if (s_o2_check > 1) for (uint32_t i = vc.bad_op > 250u ? vc.bad_op - 250u : 0u; i <= vc.bad_op; i++) {   // (=2: both codes around the place)
                const IrOp &a = keep[i], &b2 = keep[n + i];
                if (a.op == IR_NOP && b2.op == IR_NOP) continue;
                fprintf(stderr, "%5u  op%-3u %u,%u %lld aux %x fl %x%s", i, a.op, a.r1, a.r2, (long long)a.imm, a.aux, a.flags, memcmp(&a, &b2, sizeof a) ? "   ==> " : "\n");
                if (memcmp(&a, &b2, sizeof a)) fprintf(stderr, "op%u %u,%u %lld aux %x fl %x\n", b2.op, b2.r1, b2.r2, (long long)b2.imm, b2.aux, b2.flags);
            }
            char b[256];
            snprintf(b, sizeof b, "optimiser check: the memory stage changed a value (function %u, op %u of %u, registers %x%s)", j, vc.bad_op, n, vc.bad_regs, vc.bad_regs ? "" : ": memory");
            out.errors.push_back({UINT32_MAX, b});
        }
        for (uint32_t j = 0; j < total_funcs; j++) if (hm[j].chk) {
            char b[256];
            snprintf(b, sizeof b, "optimiser check: %s (code %u, function %u, op %u of %u, registers or slots %x)", what[hm[j].chk < 8u ? hm[j].chk : 0u], hm[j].chk, j, hm[j].chk_op, hm[j].ir_len, hm[j].chk_regs);
            out.errors.push_back({UINT32_MAX, b});
        }
    }
    be_dump("4opt", d_jobs, total_funcs, d_meta, d_ir_arena, nullptr);
    if (tr) {
        OptTraceRec ot{};
        CUDA_CHECK(cudaMemcpy(&ot, d_otr, sizeof(OptTraceRec), cudaMemcpyDeviceToHost));
        fprintf(stderr, "[TRACE] OptRA done (%.2fms slow_opt=%uKclk@tu=%u(%u ir, nc=%u): s0=%uK s1=%uK sj=%uK cand=%uK lea=%uK rew=%uK s3=%uK)\n",
                fms, ot.max_kclk, ot.tu_id, ot.ir_len, ot.nc,
                ot.s0_kclk, ot.s1_kclk, ot.s2_setjmp_kclk, ot.s2_cand_kclk, ot.s2_lea_kclk, ot.s2_rew_kclk, ot.s3_kclk);
        fflush(stderr);
    }

    // ========================================================
    // Kernel D3: Zero-Divergence 32-Warps/SM (1,280 Workers) x86-64 Lowering!
    // ========================================================
    uint8_t*  d_code_arena  = P.code_arena.ensure<uint8_t>(CODE_ARENA_CAP);
    RelocRec* d_reloc_arena = P.reloc_arena.ensure<RelocRec>(RELOC_ARENA_CAP);

    // GPUCC_OPT2B bit 5 (O2B_TSEL) off: the lowering kernel's instruction selection for the target's
    // extensions (ir_target_select) is skipped, whatever the target table says. For bisecting; placement
    // and the code generator's own use of the table (popcnt, memcpy, jump tables) are not affected.
    TargetCfg low_tgt = gpucc_target_cfg_ref();
    if (!(s_opt2b & O2B_TSEL)) low_tgt.isa &= ~(uint32_t)(TGT_BMI1 | TGT_BMI2 | TGT_LZCNT | TGT_MOVBE);
    // The lowering would put a dispatch block in the place of the one jump that leads to it and turn that jump into an IR_NOP (jt_place). The text
    // is written from the same ops in their old order and would lose the jump.
    if (g_obj_opts & 16) low_tgt.isa &= ~(uint32_t)TGT_JTAB_MOVE;
    // GPUCC_NO_COLD_LAYOUT=1: unlikely arms stay where the source has them (docs/cgfix.md)
    if (const char* ncl = getenv("GPUCC_NO_COLD_LAYOUT")) { if (atoi(ncl) == 1) low_tgt.isa |= TGT_NO_COLD_LAYOUT; }
    CUDA_CHECK(cudaEventRecord(P.ev0));
    if (total_funcs > 0) {
        k_arch_d_lower_x86<<<warp_blocks, 128>>>(
            d_jobs, d_vals_out, total_funcs, d_bumps + 5, d_ir_arena, d_meta, d_ir_to_byte,
            d_code_arena, d_bumps + 2, CODE_ARENA_CAP,
            d_reloc_arena, d_bumps + 3, RELOC_ARENA_CAP, low_tgt);
        if (enable_icf) {
            const TuEnv* d_pch_envs_ptr = use_pch ? (const TuEnv*)pch->d_pch_envs : nullptr;
            uint32_t icf_blocks = (total_funcs + 255u) / 256u;
            k_icf_scatter_code<<<icf_blocks, 256>>>(
                ts.d_src, d_envs, d_pch_envs_ptr, d_tu_pch_id, d_jobs, d_meta,
                d_icf_canon, d_icf_ok, d_reloc_arena, d_bumps + 3, RELOC_ARENA_CAP, total_funcs);
            k_icf_clear_dead_canons<<<icf_blocks, 256>>>(d_jobs, d_meta, total_funcs);
        }
    }
    CUDA_CHECK(cudaEventRecord(P.ev1));
    CUDA_CHECK(cudaEventSynchronize(P.ev1));
    CUDA_CHECK(cudaEventElapsedTime(&fms, P.ev0, P.ev1));
    prof.gpu_x86_lower_ms = fms;
    be_dump("5low", d_jobs, total_funcs, d_meta, nullptr, d_code_arena);
    {
        uint32_t h_cr[2] = {0, 0};
        CUDA_CHECK(cudaMemcpy(h_cr, d_bumps + 2, sizeof(uint32_t) * 2, cudaMemcpyDeviceToHost));
        char b[128];
        if (h_cr[0] > CODE_ARENA_CAP)  { snprintf(b, sizeof(b), "code arena overflow (%u > %u bytes): some functions were not emitted", h_cr[0], CODE_ARENA_CAP); out.errors.push_back({UINT32_MAX, b}); }
        if (h_cr[1] > RELOC_ARENA_CAP) { snprintf(b, sizeof(b), "relocation arena overflow (%u > %u): some relocations were dropped", h_cr[1], RELOC_ARENA_CAP); out.errors.push_back({UINT32_MAX, b}); }
    }
    // Strings and static locals are added to the data arenas during code generation, and that is
    // also where unsupported constructs are noticed.
    if (check_tu_limits(true) == 1) return false;

    if (same_object && !(g_obj_opts & 16)) {      // (-S prints the places the code was made with)
        auto l0 = std::chrono::high_resolution_clock::now();
        uint32_t n_rel = 0;
        CUDA_CHECK(cudaMemcpy(&n_rel, d_bumps + 3, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        SecLayout sl{P.lay_refs, P.lay_tu, P.lay_dr, P.lay_sy, P.lay_cd, P.lay_mv, P.lay_tmp, P.lay_ord, P.lay_aat, P.lay_aref};
        const bool done = sl.run(d_envs, num_tus, d_jobs, total_funcs, d_reloc_arena, std::min<uint32_t>(n_rel, RELOC_ARENA_CAP), d_meta, d_ir_arena, d_pieces, d_piece_cnt, piece_cap);
        if (tr) fprintf(stderr, "[TRACE] same object: %s%s %.2f ms\n", done ? "placed" : "nothing placed", *sl.why ? (std::string(" (") + sl.why + ")").c_str() : "",
                        std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - l0).count());
    }

    // Fast 8-byte GPU check for Mini-GAS (1) / Full-GAS (2): skips 945KB h_envs_post D2H on non-kernel builds!
    auto tm_t0 = std::chrono::high_resolution_clock::now();
    CUDA_CHECK(cudaMemsetAsync(d_bumps + 20, 0, sizeof(uint32_t) * 2));
    k_check_real_asm<<<(num_tus + 63u) / 64u, 64>>>(d_envs, num_tus, d_bumps + 20);
    uint32_t h_asm_cnts[2] = {0, 0};
    CUDA_CHECK(cudaMemcpy(h_asm_cnts, d_bumps + 20, sizeof(uint32_t) * 2, cudaMemcpyDeviceToHost));

    std::vector<TuEnv> h_envs_post;
    std::vector<uint32_t> mini_tus;
    std::vector<uint32_t> full_asm_tus;
    const bool asm_text = (g_obj_opts & 16) != 0;      // -S: every unit takes the way through assembly text, which is written as it is
    if (h_asm_cnts[0] > 0u || h_asm_cnts[1] > 0u || asm_text) {
        h_envs_post.resize(num_tus);
        CUDA_CHECK(cudaMemcpy(h_envs_post.data(), d_envs, sizeof(TuEnv) * num_tus, cudaMemcpyDeviceToHost));
        for (uint32_t t = 0; t < num_tus; t++) {
            if (asm_text) full_asm_tus.push_back(t);
            else if (h_envs_post[t].has_real_asm == 1u) mini_tus.push_back(t);
            else if (h_envs_post[t].has_real_asm == 2u) full_asm_tus.push_back(t);
        }
    }

    // Compact Mini-GAS inputs ON GPU (1 full 256-thread block/TU across ALL 82 SMs -> <1.5ms/wave vs 80ms/wave!)
    host_asm::MiniGasWavePack mini_pack;
    if (!mini_tus.empty()) {
        MiniTuCounts* d_mc = P.mini_cnts.ensure<MiniTuCounts>(num_tus);
        k_mini_gas_count<<<num_tus, 256>>>(
            ts.d_src, d_tus, d_envs, d_jobs, d_ir_arena, d_meta, num_tus, d_mc);
        std::vector<MiniTuCounts> h_mc(num_tus), h_mo(num_tus);
        CUDA_CHECK(cudaMemcpy(h_mc.data(), d_mc, sizeof(MiniTuCounts) * num_tus, cudaMemcpyDeviceToHost));

        MiniTuCounts tot{0, 0, 0, 0, 0, 0};
        for (uint32_t t = 0; t < num_tus; t++) {
            h_mo[t] = tot;
            if (h_envs_post[t].has_real_asm == 1u && (h_mc[t].n_funcs > 0 || h_mc[t].n_top_asm_bytes > 0)) {
                mini_pack.tus.push_back(host_asm::MiniTuSlice{
                    t, h_envs_post[t].compile_flags,
                    tot.n_funcs, h_mc[t].n_funcs,
                    tot.n_aliases, h_mc[t].n_aliases,
                    tot.n_asm_bytes, h_mc[t].n_top_asm_bytes
                });
            }
            tot.n_funcs         += h_mc[t].n_funcs;
            tot.n_aliases       += h_mc[t].n_aliases;
            tot.n_ops           += h_mc[t].n_ops;
            tot.n_str_bytes     += h_mc[t].n_str_bytes;
            tot.n_asm_bytes     += h_mc[t].n_asm_bytes;
            tot.n_top_asm_bytes += h_mc[t].n_top_asm_bytes;
        }
        if (tot.n_funcs > 0 || tot.n_top_asm_bytes > 0) {
            MiniTuCounts* d_mo = P.mini_offs.ensure<MiniTuCounts>(num_tus);
            CUDA_CHECK(cudaMemcpyAsync(d_mo, h_mo.data(), sizeof(MiniTuCounts) * num_tus, cudaMemcpyHostToDevice));
            auto* d_mf = P.mini_funcs.ensure<host_asm::MiniFuncDesc>(tot.n_funcs ? tot.n_funcs : 1u);
            auto* d_ma = P.mini_aliases.ensure<host_asm::MiniAliasDesc>(tot.n_aliases ? tot.n_aliases : 1u);
            auto* d_mp = P.mini_ops.ensure<IrOp>(tot.n_ops ? tot.n_ops : 1u);
            auto* d_ms = P.mini_strs.ensure<char>(tot.n_str_bytes ? tot.n_str_bytes : 1u);
            auto* d_mm = P.mini_asms.ensure<char>(tot.n_asm_bytes ? tot.n_asm_bytes : 1u);

            k_mini_gas_pack<<<num_tus, 256>>>(
                ts.d_src, d_tus, d_envs, d_jobs, d_ir_arena, d_meta, num_tus,
                d_mo, d_mf, d_ma, d_mp, d_ms, d_mm);

            mini_pack.funcs.resize(tot.n_funcs);
            mini_pack.aliases.resize(tot.n_aliases);
            mini_pack.ops.resize(tot.n_ops);
            mini_pack.strs.resize(tot.n_str_bytes);
            mini_pack.asms.resize(tot.n_asm_bytes);
            if (tot.n_funcs)     CUDA_CHECK(cudaMemcpyAsync(mini_pack.funcs.data(), d_mf, sizeof(host_asm::MiniFuncDesc) * tot.n_funcs, cudaMemcpyDeviceToHost));
            if (tot.n_aliases)   CUDA_CHECK(cudaMemcpyAsync(mini_pack.aliases.data(), d_ma, sizeof(host_asm::MiniAliasDesc) * tot.n_aliases, cudaMemcpyDeviceToHost));
            if (tot.n_ops)       CUDA_CHECK(cudaMemcpyAsync(mini_pack.ops.data(), d_mp, sizeof(IrOp) * tot.n_ops, cudaMemcpyDeviceToHost));
            if (tot.n_str_bytes) CUDA_CHECK(cudaMemcpyAsync(mini_pack.strs.data(), d_ms, tot.n_str_bytes, cudaMemcpyDeviceToHost));
            if (tot.n_asm_bytes) CUDA_CHECK(cudaMemcpyAsync(mini_pack.asms.data(), d_mm, tot.n_asm_bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaStreamSynchronize(0));
            // the threads took their places in any order: functions in the order of the source, aliases by name
            for (const auto& sl : mini_pack.tus) {
                std::sort(mini_pack.funcs.begin() + sl.func_off, mini_pack.funcs.begin() + sl.func_off + sl.func_cnt, [](const auto& a, const auto& b) { return a.job < b.job; });
                const char* sp = mini_pack.strs.data();
                std::sort(mini_pack.aliases.begin() + sl.alias_off, mini_pack.aliases.begin() + sl.alias_off + sl.alias_cnt, [sp](const auto& a, const auto& b) {
                    return std::string_view(sp + a.name_off, a.name_len) < std::string_view(sp + b.name_off, b.name_len); });
            }
        }
    }
    if (tr && (!mini_tus.empty() || !full_asm_tus.empty())) {
        double mpack_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tm_t0).count();
        fprintf(stderr, "[TRACE] MiniPack done (%.2fms mini=%zu full=%zu)\n", mpack_ms, mini_tus.size(), full_asm_tus.size());
        fflush(stderr);
    }

    // Rare Full-TU GAS fallback ONLY for the <1% TUs with arbitrary non-EXPORT_SYMBOL file-scope asm(...)!
    // Lazily copies pch_ts.d_src ONLY if full_asm_tus is non-empty!
    std::vector<host_asm::TuAsmInput> full_asm_inputs;
    std::shared_ptr<std::vector<char>> lazy_pch_src;
    if (!full_asm_tus.empty()) {
        if (pch && pch->pch_ts.src_size > 0 && pch->pch_ts.d_src) {
            lazy_pch_src = std::make_shared<std::vector<char>>(pch->pch_ts.src_size + 16);
            CUDA_CHECK(cudaMemcpy(lazy_pch_src->data(), pch->pch_ts.d_src, pch->pch_ts.src_size, cudaMemcpyDeviceToHost));
        }
        std::vector<TuDesc> h_tus_post(num_tus);
        CUDA_CHECK(cudaMemcpy(h_tus_post.data(), d_tus, sizeof(TuDesc) * num_tus, cudaMemcpyDeviceToHost));
        full_asm_inputs.resize(full_asm_tus.size());
        for (size_t ai = 0; ai < full_asm_tus.size(); ai++) {
            uint32_t t = full_asm_tus[ai];
            const TuEnv& e = h_envs_post[t];
            const TuDesc& td = h_tus_post[t];
            host_asm::TuAsmInput& inp = full_asm_inputs[ai];
            inp.tu_id = t;
            inp.compile_flags = e.compile_flags;
            inp.pp_off = td.pp_off;
            inp.pch_src = lazy_pch_src ? lazy_pch_src.get() : nullptr;
            inp.src_slice.resize(td.pp_len + 16);
            if (td.pp_len > 0) CUDA_CHECK(cudaMemcpy(inp.src_slice.data(), ts.d_src + td.pp_off, td.pp_len, cudaMemcpyDeviceToHost));
            inp.bss_size = e.bss_size;

            uint32_t nsyms = (e.num_syms <= e.max_syms) ? e.num_syms : e.max_syms;
            inp.syms.resize(nsyms);
            if (nsyms > 0) CUDA_CHECK(cudaMemcpy(inp.syms.data(), e.syms, sizeof(SymRec) * nsyms, cudaMemcpyDeviceToHost));
            uint32_t rsz = (e.rodata_size <= e.rodata_cap) ? e.rodata_size : e.rodata_cap;
            inp.rodata.resize(rsz);
            if (rsz > 0) CUDA_CHECK(cudaMemcpy(inp.rodata.data(), e.rodata, rsz, cudaMemcpyDeviceToHost));
            uint32_t dsz = (e.data_size <= e.data_cap) ? e.data_size : e.data_cap;
            inp.data.resize(dsz);
            if (dsz > 0) CUDA_CHECK(cudaMemcpy(inp.data.data(), e.data, dsz, cudaMemcpyDeviceToHost));
            uint32_t ndr = (e.num_data_relocs <= e.max_data_relocs) ? e.num_data_relocs : e.max_data_relocs;
            inp.data_relocs.resize(ndr);
            if (ndr > 0) CUDA_CHECK(cudaMemcpy(inp.data_relocs.data(), e.data_relocs, sizeof(RelocRec) * ndr, cudaMemcpyDeviceToHost));
            uint32_t ssz = (e.synth_used <= e.synth_cap) ? e.synth_used : e.synth_cap;
            inp.synth_names.resize(ssz);
            if (ssz > 0) CUDA_CHECK(cudaMemcpy(inp.synth_names.data(), e.synth_names, ssz, cudaMemcpyDeviceToHost));
            uint32_t ncs = (e.num_custom_secs <= e.max_custom_secs) ? e.num_custom_secs : e.max_custom_secs;
            inp.custom_secs.resize(ncs);
            if (ncs > 0) CUDA_CHECK(cudaMemcpy(inp.custom_secs.data(), e.custom_secs, sizeof(CustomSecRec) * ncs, cudaMemcpyDeviceToHost));
            uint32_t ncd = (e.num_cdata_items <= e.max_cdata_items) ? e.num_cdata_items : e.max_cdata_items;
            inp.cdata_items.resize(ncd);
            if (ncd > 0) CUDA_CHECK(cudaMemcpy(inp.cdata_items.data(), e.cdata_items, sizeof(CustomDataItem) * ncd, cudaMemcpyDeviceToHost));
            uint32_t asz = (e.asm_text_used <= e.asm_text_cap) ? e.asm_text_used : e.asm_text_cap;
            inp.asm_text.resize(asz);
            if (asz > 0) CUDA_CHECK(cudaMemcpy(inp.asm_text.data(), e.asm_text, asz, cudaMemcpyDeviceToHost));
            for (uint32_t k = 0; k < e.num_top_asms && k < 64; k++) inp.top_asms.push_back({e.top_asm_offs[k], e.top_asm_lens[k]});

            inp.jobs.resize(td.func_count);
            inp.metas.resize(td.func_count);
            inp.func_op_offs.resize(td.func_count);
            if (td.func_count > 0) {
                CUDA_CHECK(cudaMemcpy(inp.jobs.data(), d_jobs + td.func_start, sizeof(FuncJob) * td.func_count, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(inp.metas.data(), d_meta + td.func_start, sizeof(IrFuncMeta) * td.func_count, cudaMemcpyDeviceToHost));
            }
            uint32_t total_fops = 0;
            for (uint32_t j = 0; j < td.func_count; j++) {
                inp.func_op_offs[j] = total_fops;
                total_fops += inp.metas[j].ir_len;
            }
            inp.all_ops.resize(total_fops);
            for (uint32_t j = 0; j < td.func_count; j++) {
                uint32_t ir_n = inp.metas[j].ir_len;
                if (ir_n > 0) {
                    CUDA_CHECK(cudaMemcpy(inp.all_ops.data() + inp.func_op_offs[j],
                                          d_ir_arena + inp.metas[j].ir_off,
                                          sizeof(IrOp) * ir_n, cudaMemcpyDeviceToHost));
                }
            }
        }
    }

    // ========================================================
    // Kernel D4: Parallel GPU ELF64 `.o` Construction
    // ========================================================
    ElfOutputDesc* d_elf_out  = P.elf_out.ensure<ElfOutputDesc>(num_tus);
    uint32_t*      d_elf_szs  = P.elf_szs.ensure<uint32_t>(num_tus + 1);
    uint32_t*      d_elf_offs = P.elf_offs.ensure<uint32_t>(num_tus + 1);
    CUDA_CHECK(cudaMemsetAsync(d_elf_szs, 0, sizeof(uint32_t) * (num_tus + 1)));

    cudaEvent_t ee_0, ee_1, ee_2, ee_3, ee_4;
    if (tr) {
        cudaEventCreate(&ee_0); cudaEventCreate(&ee_1); cudaEventCreate(&ee_2);
        cudaEventCreate(&ee_3); cudaEventCreate(&ee_4);
    }
    CUDA_CHECK(cudaEventRecord(P.ev0));
    if (tr) CUDA_CHECK(cudaEventRecord(ee_0));
    k_elf_layout_tus<<<num_tus, 256>>>(d_tus, num_tus, d_envs, d_jobs, total_funcs, ts.d_src, d_elf_out, d_elf_szs);
    if (tr) CUDA_CHECK(cudaEventRecord(ee_1));
    size_t tb_e = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, tb_e, d_elf_szs, d_elf_offs, num_tus + 1));
    d_tmp = P.cub_tmp.ensure<uint8_t>(tb_e + 16);
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_tmp, tb_e, d_elf_szs, d_elf_offs, num_tus + 1));
    uint32_t total_elf_bytes = 0;
    CUDA_CHECK(cudaMemcpy(&total_elf_bytes, d_elf_offs + num_tus, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    uint8_t* d_elf_buf = P.elf_buf.ensure<uint8_t>(total_elf_bytes + 64);
    if (total_elf_bytes > 0u) CUDA_CHECK(cudaMemsetAsync(d_elf_buf, 0, total_elf_bytes));
    if (tr) CUDA_CHECK(cudaEventRecord(ee_2));
    k_elf_emit_tus<<<num_tus, 256>>>(d_tus, num_tus, d_envs, d_jobs, d_code_arena, d_reloc_arena,
                                     ts.d_src, d_elf_out, d_elf_offs, d_elf_buf, d_sym_map, MAX_SYMS_TU, 0u);
    if (tr) CUDA_CHECK(cudaEventRecord(ee_3));
    if (total_funcs > 0u) {
        uint32_t fg = (total_funcs + 3u) / 4u;
        if (fg > 65535u) fg = 65535u;
        k_elf_emit_funcs<<<fg, 128>>>(d_envs, d_jobs, total_funcs, d_code_arena, d_reloc_arena,
                                      d_elf_out, d_elf_buf, d_sym_map, MAX_SYMS_TU);
    }
    if (tr) CUDA_CHECK(cudaEventRecord(ee_4));
    CUDA_CHECK(cudaEventRecord(P.ev1));
    CUDA_CHECK(cudaEventSynchronize(P.ev1));
    CUDA_CHECK(cudaEventElapsedTime(&fms, P.ev0, P.ev1));
    prof.gpu_elf_build_ms = fms;
    if (tr) {
        float e1=0, e2=0, e3=0, e4=0;
        cudaEventElapsedTime(&e1, ee_0, ee_1);
        cudaEventElapsedTime(&e2, ee_1, ee_2);
        cudaEventElapsedTime(&e3, ee_2, ee_3);
        cudaEventElapsedTime(&e4, ee_3, ee_4);
        fprintf(stderr, "[TRACE] ELF done (%.2fms [layout=%.2f scan+zero=%.2f emitMeta=%.2f emitFuncs=%.2f] elf_bytes=%.2fMB)\n",
                fms, e1, e2, e3, e4, total_elf_bytes / (1024.0 * 1024.0));
        fflush(stderr);
        cudaEventDestroy(ee_0); cudaEventDestroy(ee_1); cudaEventDestroy(ee_2);
        cudaEventDestroy(ee_3); cudaEventDestroy(ee_4);
    }

    // Fast D2H (joins background cudaMallocHost if overlapped with GPU kernels -> 24.9 GB/s PCIe Gen4!)
    auto td0 = std::chrono::high_resolution_clock::now();
    if (out.ensure_pinned_ready) out.ensure_pinned_ready(out.pinned_buf, out.pinned_cap);
    std::vector<ElfOutputDesc> h_elf_out(num_tus);
    out.tu_off.resize(num_tus);
    out.tu_size.resize(num_tus);
    out.tu_text_size.resize(num_tus);
    out.total_bytes = total_elf_bytes;
    CUDA_CHECK(cudaMemcpy(h_elf_out.data(), d_elf_out, sizeof(ElfOutputDesc) * num_tus, cudaMemcpyDeviceToHost));
    bool used_pinned = (out.pinned_buf && total_elf_bytes > 0 && total_elf_bytes <= out.pinned_cap);
    if (total_elf_bytes > 0) {
        if (used_pinned) {
            CUDA_CHECK(cudaMemcpy(out.pinned_buf, d_elf_buf, total_elf_bytes, cudaMemcpyDeviceToHost));
        } else {
            out.elf_buf.resize(total_elf_bytes);
            CUDA_CHECK(cudaMemcpy(out.elf_buf.data(), d_elf_buf, total_elf_bytes, cudaMemcpyDeviceToHost));
        }
    }
    auto td1 = std::chrono::high_resolution_clock::now();
    prof.d2h_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();

    // Unused undefined symbols out, -fcommon (host_elf::tidy_gpu_obj). GPUCC_NO_OBJ_TIDY=1 keeps the raw object.
    if (total_elf_bytes > 0 && !getenv("GPUCC_NO_OBJ_TIDY")) {
        uint8_t* eb = used_pinned ? (uint8_t*)out.pinned_buf : out.elf_buf.data();
        for (uint32_t i = 0; i < num_tus; i++)
            if (h_elf_out[i].out_size > 0)
                host_elf::tidy_gpu_obj(eb + h_elf_out[i].out_off, h_elf_out[i].out_size, (g_obj_opts & 1) != 0);
    }

    uint64_t code_sum = 0;
    for (uint32_t i = 0; i < num_tus; i++) {
        out.tu_off[i] = h_elf_out[i].out_off;
        out.tu_size[i] = h_elf_out[i].out_size;
        out.tu_text_size[i] = h_elf_out[i].text_size;
        code_sum += h_elf_out[i].text_size;
    }

    // If any TU needs Mini-GAS or Full-TU GAS, attach a wave-overlapped async finalizer!
    // Uses Hybrid In-Process x86-64 Mini-GAS Assembler (zero /usr/bin/as for ~65% of TUs / ~80% of funcs!)
    // + True LPT Scheduling (heaviest remaining /usr/bin/as jobs start at t=0!) + fast openat/archive I/O!
    if (!mini_pack.tus.empty() || !full_asm_inputs.empty()) {
        struct WaveFinalizeState {
            uint32_t num_tus;
            bool asm_text = false;
            const uint8_t* pinned_ptr = nullptr;
            std::vector<uint8_t> owned_elf_buf;
            std::vector<uint32_t> tu_off;
            std::vector<uint32_t> tu_size;
            std::vector<uint8_t> tu_mode; // 0=pure GPU, 1=mini-GAS+merge, 2=full GAS
            host_asm::MiniGasWavePack mini_pack;
            std::vector<host_asm::TuAsmInput> full_inputs;
            std::shared_ptr<std::vector<char>> lazy_pch_src;
        };
        auto st = std::make_shared<WaveFinalizeState>();
        st->num_tus = num_tus;
        st->asm_text = asm_text;
        if (used_pinned) st->pinned_ptr = out.pinned_buf;
        else st->owned_elf_buf = std::move(out.elf_buf);
        st->tu_off  = out.tu_off;
        st->tu_size = out.tu_size;
        st->tu_mode.assign(num_tus, 0);
        for (const auto& sl : mini_pack.tus) st->tu_mode[sl.tu_id] = 1;
        for (const auto& fi : full_asm_inputs) st->tu_mode[fi.tu_id] = 2;
        st->mini_pack    = std::move(mini_pack);
        st->full_inputs  = std::move(full_asm_inputs);
        st->lazy_pch_src = std::move(lazy_pch_src);

        out.async_finalize_and_write = [st](const OutputSink& sink, bool append_archive) -> bool {
            const uint8_t* base_elf = st->pinned_ptr ? st->pinned_ptr : st->owned_elf_buf.data();
            const bool to_archive = !sink.archive_path.empty();
            const bool allow_inproc = (getenv("GPUCC_NO_INPROC_ASM") == nullptr);

            std::vector<std::vector<uint8_t>> arch_owned;
            std::vector<const uint8_t*> arch_ptrs;
            std::vector<size_t> arch_sizes;
            if (to_archive) {
                arch_owned.resize(st->num_tus);
                arch_ptrs.resize(st->num_tus, nullptr);
                arch_sizes.resize(st->num_tus, 0);
            }

            auto emit_tu_bytes = [&](uint32_t t, const uint8_t* data, size_t sz, std::vector<uint8_t>* owned_move = nullptr) -> bool {
                if (to_archive) {
                    if (owned_move) {
                        arch_owned[t] = std::move(*owned_move);
                        arch_ptrs[t] = arch_owned[t].data();
                        arch_sizes[t] = arch_owned[t].size();
                    } else {
                        arch_ptrs[t] = data;
                        arch_sizes[t] = sz;
                    }
                    return true;
                }
                int fd = (sink.dir_fd >= 0 && t < sink.rel_names.size())
                             ? ::openat(sink.dir_fd, sink.rel_names[t].c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644)
                             : ::open(sink.paths[t].c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
                if (fd < 0) return false;
                size_t done = 0;
                while (done < sz) {
                    ssize_t w = ::write(fd, data + done, sz - done);
                    if (w <= 0) { ::close(fd); return false; }
                    done += (size_t)w;
                }
                ::close(fd);
                return true;
            };

            // Fast LPT sort of Mini-GAS TUs (top_asm TUs FIRST, then heaviest func_cnt FIRST — ZERO pre-pass double-parsing!)
            const bool do_trace = (getenv("GPUCC_TRACE") != nullptr);
            auto tg_t0 = std::chrono::high_resolution_clock::now();
            size_t n_mini = st->mini_pack.tus.size();
            size_t n_full = st->full_inputs.size();
            std::vector<size_t> mini_order(n_mini);
            for (size_t i = 0; i < n_mini; i++) mini_order[i] = i;
            std::sort(mini_order.begin(), mini_order.end(), [&](size_t a, size_t b) {
                const auto& sa = st->mini_pack.tus[a];
                const auto& sb = st->mini_pack.tus[b];
                uint64_t wa = (sa.top_asm_len > 0 ? 1000000ULL + (uint64_t)sa.top_asm_len : 0ULL) + (uint64_t)sa.func_cnt * 16ULL;
                uint64_t wb = (sb.top_asm_len > 0 ? 1000000ULL + (uint64_t)sb.top_asm_len : 0ULL) + (uint64_t)sb.func_cnt * 16ULL;
                return wa > wb;
            });

            std::vector<uint32_t> pure_tus;
            pure_tus.reserve(st->num_tus);
            for (uint32_t t = 0; t < st->num_tus; t++) {
                if (st->tu_mode[t] == 0) pure_tus.push_back(t);
            }
            size_t n_pure = pure_tus.size();
            size_t total_jobs = n_full + n_mini + n_pure;
            auto tg_t1 = std::chrono::high_resolution_clock::now();

            std::atomic<bool> ok{true};
            std::atomic<size_t> stat_zero_as{0}, stat_hybrid{0}, stat_tot_fns{0}, stat_as_fns{0};
            std::atomic<uint64_t> max_as_us{0}, max_inp_us{0};
            if (total_jobs > 0) {
                std::atomic<size_t> next_idx{0};
                unsigned nthr = std::thread::hardware_concurrency();
                if (nthr < 4) nthr = 4;
                unsigned max_thr = to_archive ? 28u : 20u;
                if (nthr > max_thr) nthr = max_thr;
                if (nthr > total_jobs) nthr = (unsigned)total_jobs;
                std::vector<std::thread> workers;
                workers.reserve(nthr);
                const char* sp = st->mini_pack.strs.data();
                const size_t ssz = st->mini_pack.strs.size();
                for (unsigned th = 0; th < nthr; th++) {
                    workers.emplace_back([&]() {
                        std::vector<uint8_t> inproc_obj, gas_obj, tmp_obj, merged_obj;
                        std::vector<uint32_t> all_fns, inproc_fns, gas_fns, inproc_aliases, gas_aliases;
                        while (true) {
                            size_t idx = next_idx.fetch_add(1);
                            if (idx >= total_jobs) break;
                            if (idx < n_full) {
                                const auto& fi = st->full_inputs[idx];
                                const char* fake_src_base = fi.src_slice.data() - fi.pp_off;
                                std::string gas = host_asm::serialize_tu_to_gas(fi, fake_src_base);
                                gas_obj.clear();
                                if (st->asm_text) { if (!emit_tu_bytes(fi.tu_id, (const uint8_t*)gas.data(), gas.size())) ok = false; continue; }
                                if (!host_asm::assemble_gas_to_obj(gas, fi.tu_id, gas_obj)) { ok = false; continue; }
                                if (!emit_tu_bytes(fi.tu_id, gas_obj.data(), gas_obj.size(), &gas_obj)) ok = false;
                            } else if (idx < n_full + n_mini) {
                                auto tj0 = do_trace ? std::chrono::high_resolution_clock::now() : std::chrono::high_resolution_clock::time_point{};
                                const auto& sl = st->mini_pack.tus[mini_order[idx - n_full]];
                                if (do_trace) stat_tot_fns.fetch_add(sl.func_cnt, std::memory_order_relaxed);

                                bool need_inproc = false;
                                bool need_gas = (sl.top_asm_len > 0);
                                inproc_fns.clear();
                                gas_fns.clear();
                                inproc_aliases.clear();
                                gas_aliases.clear();

                                // Fast 1-pass optimistic in-process assembly (succeeds on 99.1% of TUs with ZERO double-parsing!)
                                if (allow_inproc && sl.func_cnt > 0) {
                                    all_fns.resize(sl.func_cnt);
                                    for (uint32_t fi = 0; fi < sl.func_cnt; fi++) all_fns[fi] = fi;
                                    for (uint32_t ai = 0; ai < sl.alias_cnt; ai++) inproc_aliases.push_back(ai);
                                    inproc_obj.clear();
                                    if (host_asm::assemble_mini_funcs_inproc(
                                            st->mini_pack, sl, all_fns, inproc_aliases, inproc_obj)) {
                                        need_inproc = true;
                                        if (do_trace) {
                                            if (!need_gas) stat_zero_as.fetch_add(1, std::memory_order_relaxed);
                                            else stat_hybrid.fetch_add(1, std::memory_order_relaxed);
                                        }
                                    } else {
                                        // Rare fallback (<1% of TUs): split into inproc_fns vs gas_fns!
                                        inproc_aliases.clear();
                                        for (uint32_t fi = 0; fi < sl.func_cnt; fi++) {
                                            const auto& fd = st->mini_pack.funcs[sl.func_off + fi];
                                            if (host_asm::can_assemble_mini_func_inproc(st->mini_pack, fd))
                                                inproc_fns.push_back(fi);
                                            else
                                                gas_fns.push_back(fi);
                                        }
                                        need_inproc = !inproc_fns.empty();
                                        need_gas = (!gas_fns.empty() || sl.top_asm_len > 0);
                                        if (do_trace) {
                                            stat_as_fns.fetch_add(gas_fns.size(), std::memory_order_relaxed);
                                            if (need_inproc && need_gas) stat_hybrid.fetch_add(1, std::memory_order_relaxed);
                                        }
                                        if (sl.alias_cnt > 0) {
                                            if (!need_inproc) {
                                                for (uint32_t ai = 0; ai < sl.alias_cnt; ai++) gas_aliases.push_back(ai);
                                            } else {
                                                std::unordered_set<std::string_view> inp_names;
                                                for (uint32_t fi : inproc_fns) {
                                                    const auto& fd = st->mini_pack.funcs[sl.func_off + fi];
                                                    if ((size_t)fd.name_off + fd.name_len <= ssz)
                                                        inp_names.emplace(sp + fd.name_off, fd.name_len);
                                                }
                                                for (uint32_t ai = 0; ai < sl.alias_cnt; ai++) {
                                                    const auto& ad = st->mini_pack.aliases[sl.alias_off + ai];
                                                    std::string_view tgt = ((size_t)ad.tgt_off + ad.tgt_len <= ssz)
                                                                               ? std::string_view(sp + ad.tgt_off, ad.tgt_len)
                                                                               : std::string_view();
                                                    if (inp_names.count(tgt)) inproc_aliases.push_back(ai);
                                                    else gas_aliases.push_back(ai);
                                                }
                                            }
                                        }
                                        if (need_inproc) {
                                            inproc_obj.clear();
                                            if (!host_asm::assemble_mini_funcs_inproc(
                                                    st->mini_pack, sl, inproc_fns, inproc_aliases, inproc_obj)) {
                                                need_inproc = false;
                                                need_gas = true;
                                                gas_fns.clear();
                                                for (uint32_t fi = 0; fi < sl.func_cnt; fi++) gas_fns.push_back(fi);
                                                gas_aliases.clear();
                                                for (uint32_t ai = 0; ai < sl.alias_cnt; ai++) gas_aliases.push_back(ai);
                                            }
                                        }
                                    }
                                } else {
                                    for (uint32_t fi = 0; fi < sl.func_cnt; fi++) gas_fns.push_back(fi);
                                    for (uint32_t ai = 0; ai < sl.alias_cnt; ai++) gas_aliases.push_back(ai);
                                    need_gas = (!gas_fns.empty() || sl.top_asm_len > 0);
                                    if (do_trace) stat_as_fns.fetch_add(gas_fns.size(), std::memory_order_relaxed);
                                }

                                std::vector<host_elf::SymVer> symvers;
                                if (need_gas) {
                                    std::string gas = host_asm::serialize_mini_subset_to_gas(
                                        st->mini_pack, sl, gas_fns, gas_aliases, sl.top_asm_len > 0);
                                    symvers = host_elf::take_symvers(gas);
                                    gas_obj.clear();
                                    if (!host_asm::assemble_gas_to_obj(gas, sl.tu_id, gas_obj)) { ok = false; continue; }
                                }

                                merged_obj.clear();
                                const uint8_t* cur_a = base_elf + st->tu_off[sl.tu_id];
                                size_t cur_a_sz = st->tu_size[sl.tu_id];
                                if (need_inproc && need_gas) {
                                    tmp_obj.clear();
                                    if (!host_elf::merge_elf64_objs(cur_a, cur_a_sz, inproc_obj.data(), inproc_obj.size(), tmp_obj) ||
                                        !host_elf::merge_elf64_objs(tmp_obj.data(), tmp_obj.size(), gas_obj.data(), gas_obj.size(), merged_obj)) {
                                        fprintf(stderr, "gpucc: ELF64 hybrid merge failed on tu=%u\n", sl.tu_id);
                                        ok = false; continue;
                                    }
                                } else if (need_inproc) {
                                    if (!host_elf::merge_elf64_objs(cur_a, cur_a_sz, inproc_obj.data(), inproc_obj.size(), merged_obj)) {
                                        fprintf(stderr, "gpucc: ELF64 inproc merge failed on tu=%u\n", sl.tu_id);
                                        ok = false; continue;
                                    }
                                } else {
                                    if (!host_elf::merge_elf64_objs(cur_a, cur_a_sz, gas_obj.data(), gas_obj.size(), merged_obj)) {
                                        fprintf(stderr, "gpucc: ELF64 gas merge failed on tu=%u\n", sl.tu_id);
                                        ok = false; continue;
                                    }
                                }
                                gas_obj.clear();
                                if (!host_elf::add_symvers(merged_obj, symvers)) { ok = false; continue; }
                                if (!emit_tu_bytes(sl.tu_id, merged_obj.data(), merged_obj.size(), &merged_obj)) ok = false;
                                if (do_trace) {
                                    uint64_t us = (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(
                                                      std::chrono::high_resolution_clock::now() - tj0).count();
                                    auto& tgt = need_gas ? max_as_us : max_inp_us;
                                    uint64_t prev = tgt.load(std::memory_order_relaxed);
                                    while (us > prev && !tgt.compare_exchange_weak(prev, us, std::memory_order_relaxed)) {}
                                }
                            } else {
                                uint32_t t = pure_tus[idx - n_full - n_mini];
                                if (!emit_tu_bytes(t, base_elf + st->tu_off[t], st->tu_size[t])) ok = false;
                            }
                        }
                    });
                }
                for (auto& w : workers) w.join();
            }
            if (!ok.load()) return false;
            auto tg_t2 = std::chrono::high_resolution_clock::now();
            bool ret = true;
            if (to_archive) {
                ret = write_gnu_ar_archive(sink.archive_path, sink.rel_names, arch_ptrs, arch_sizes, append_archive);
            }
            if (do_trace) {
                auto tg_t3 = std::chrono::high_resolution_clock::now();
                double cls_ms = std::chrono::duration<double, std::milli>(tg_t1 - tg_t0).count();
                double wrk_ms = std::chrono::duration<double, std::milli>(tg_t2 - tg_t1).count();
                double ar_ms  = std::chrono::duration<double, std::milli>(tg_t3 - tg_t2).count();
                fprintf(stderr, "[TRACE-GAS] wave tus=%u pure=%zu mini=%zu(zero_as=%zu, hybrid=%zu, as_funcs=%zu/%zu) full=%zu\n",
                        st->num_tus, n_pure, n_mini, stat_zero_as.load(), stat_hybrid.load(),
                        stat_as_fns.load(), stat_tot_fns.load(), n_full);
                fprintf(stderr, "[TRACE-GAS-TIME] cls=%.2fms workers=%.2fms(max_as=%.2fms, max_inp=%.2fms) ar=%.2fms\n",
                        cls_ms, wrk_ms, max_as_us.load() / 1000.0, max_inp_us.load() / 1000.0, ar_ms);
                fflush(stderr);
            }
            return ret;
        };
    }
    prof.total_code_bytes = code_sum;
    return true;
}
#endif // GPUCC_PART_HOST

// See gpu_frontend_preload().
__global__ void k_backend_preload() {}
void gpu_backend_arch_d_preload() {
    k_backend_preload<<<1, 1>>>();
}
