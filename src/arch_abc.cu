#include "compiler_api.hpp"
#include "gpu_x86_enc.cuh"
#include "gpu_types.cuh"
#include "gpu_decl_pass.cuh"
#include "gpu_func_codegen.cuh"
#include "gpu_elf.cuh"
#include <cub/cub.cuh>
#include <chrono>

__global__ void k_compact_func_jobs_c(
    const FuncJob* __restrict__ d_raw_jobs,
    const uint32_t* __restrict__ d_tu_counts,
    const uint32_t* __restrict__ d_tu_offsets,
    uint32_t num_tus, uint32_t max_jobs_per_tu,
    TuDesc* __restrict__ d_tus,
    FuncJob* __restrict__ d_flat_jobs,
    uint32_t* __restrict__ d_sort_keys,
    uint32_t* __restrict__ d_sort_vals)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t cnt = d_tu_counts[tu];
    uint32_t dst_base = d_tu_offsets[tu];
    if (threadIdx.x == 0) d_tus[tu].func_start = dst_base;
    const FuncJob* src = d_raw_jobs + (size_t)tu * max_jobs_per_tu;
    for (uint32_t i = threadIdx.x; i < cnt; i += blockDim.x) {
        uint32_t gidx = dst_base + i;
        d_flat_jobs[gidx] = src[i];
        d_sort_keys[gidx] = src[i].tok_len;
        d_sort_vals[gidx] = gidx;
    }
}

// Before the ELF stage: a TU whose data arenas overflowed, or that used a construct gpucc does not
// implement, gets an error (out.errors) instead of a silently wrong object. These back ends do not
// grow the arenas and rerun as arch_d does.
static void abc_check_tu_limits(TuEnv* d_envs, uint32_t num_tus, CompiledObjResult& out) {
    std::vector<TuEnv> he(num_tus);
    CUDA_CHECK(cudaMemcpy(he.data(), d_envs, sizeof(TuEnv) * num_tus, cudaMemcpyDeviceToHost));
    bool clamp = false;
    for (uint32_t t = 0; t < num_tus; t++) {
        TuEnv& e = he[t];
        char b[200];
        if (e.data_size > e.data_cap) {
            snprintf(b, sizeof(b), "per-file limit exceeded: initialized data (bytes): %u, limit %u (the default back end has no such limit)", e.data_size, e.data_cap);
            out.errors.push_back({t, b}); e.data_size = e.data_cap; clamp = true;
        }
        if (e.rodata_size > e.rodata_cap) {
            snprintf(b, sizeof(b), "per-file limit exceeded: read-only data (bytes): %u, limit %u (the default back end has no such limit)", e.rodata_size, e.rodata_cap);
            out.errors.push_back({t, b}); e.rodata_size = e.rodata_cap; clamp = true;
        }
        if (e.num_data_relocs >= e.max_data_relocs) {
            snprintf(b, sizeof(b), "per-file limit exceeded: relocations in initialized data: at least %u, limit %u", e.num_data_relocs, e.max_data_relocs);
            out.errors.push_back({t, b}); e.num_data_relocs = e.max_data_relocs; clamp = true;
        }
        if (e.diag) {
            snprintf(b, sizeof(b), "unsupported construct (code 0x%x; the default back end names it)", e.diag);
            out.errors.push_back({t, b});
        }
    }
    if (clamp) CUDA_CHECK(cudaMemcpy(d_envs, he.data(), sizeof(TuEnv) * num_tus, cudaMemcpyHostToDevice));
}

void gpu_run_backend_arch_c(
    const TokenStreamSoA& ts,
    TuDesc* d_tus, uint32_t num_tus,
    CompileProfile& prof,
    CompiledObjResult& out)
{
    // Dynamic per-TU table sizing: huge single files (like SQLite 294K LOC!) get generous capacities!
    uint32_t avg_tok = ts.total_tokens / (num_tus ? num_tus : 1);
    bool heavy_tu = (avg_tok > 120000) || (num_tus <= 8 && ts.total_tokens > 200000);
    bool single_giant = (num_tus <= 8 && ts.total_tokens > 200000);
    const uint32_t MAX_TYPES_TU   = heavy_tu ? 65536 : 16384;
    const uint32_t MAX_FIELDS_TU  = heavy_tu ? 131072 : 32768;
    const uint32_t MAX_PARAMS_TU  = heavy_tu ? 131072 : 32768;
    const uint32_t MAX_SYMS_TU    = heavy_tu ? 65536 : 16384;
    const uint32_t MAX_RODATA_TU  = single_giant ? (8 * 1024 * 1024) : (2 * 1024 * 1024);
    const uint32_t MAX_DATA_TU    = single_giant ? (8 * 1024 * 1024) : (2 * 1024 * 1024);
    const uint32_t MAX_DRELOC_TU  = heavy_tu ? 65536 : 32768;
    const uint32_t MAX_SYNTH_TU   = single_giant ? (1024 * 1024) : (256 * 1024);
    const uint32_t MAX_JOBS_TU    = heavy_tu ? 16384 : 8192;

    TypeRec*      d_all_types   = nullptr;
    FieldRec*     d_all_fields  = nullptr;
    FuncParamRec* d_all_params  = nullptr;
    SymRec*       d_all_syms    = nullptr;
    int32_t*      d_all_shash   = nullptr;
    int32_t*      d_all_thash   = nullptr;
    uint8_t*      d_all_rodata  = nullptr;
    uint8_t*      d_all_data    = nullptr;
    RelocRec*     d_all_drelocs = nullptr;
    char*         d_all_synth   = nullptr;
    TuEnv*        d_envs        = nullptr;

    CUDA_CHECK(cudaMalloc(&d_all_types,   (size_t)num_tus * MAX_TYPES_TU  * sizeof(TypeRec)));
    CUDA_CHECK(cudaMalloc(&d_all_fields,  (size_t)num_tus * MAX_FIELDS_TU * sizeof(FieldRec)));
    CUDA_CHECK(cudaMalloc(&d_all_params,  (size_t)num_tus * MAX_PARAMS_TU * sizeof(FuncParamRec)));
    CUDA_CHECK(cudaMalloc(&d_all_syms,    (size_t)num_tus * MAX_SYMS_TU   * sizeof(SymRec)));
    CUDA_CHECK(cudaMalloc(&d_all_shash,   (size_t)num_tus * TU_SYM_HASH_CAP * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_all_thash,   (size_t)num_tus * TU_SYM_HASH_CAP * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_all_rodata,  (size_t)num_tus * MAX_RODATA_TU));
    CUDA_CHECK(cudaMalloc(&d_all_data,    (size_t)num_tus * MAX_DATA_TU));
    CUDA_CHECK(cudaMalloc(&d_all_drelocs, (size_t)num_tus * MAX_DRELOC_TU * sizeof(RelocRec)));
    CUDA_CHECK(cudaMalloc(&d_all_synth,   (size_t)num_tus * MAX_SYNTH_TU));
    CUDA_CHECK(cudaMalloc(&d_envs,        (size_t)num_tus * sizeof(TuEnv)));

    CUDA_CHECK(cudaMemset(d_all_shash, 0xFF, (size_t)num_tus * TU_SYM_HASH_CAP * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(d_all_thash, 0xFF, (size_t)num_tus * TU_SYM_HASH_CAP * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(d_all_data,  0x00, (size_t)num_tus * MAX_DATA_TU));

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
        e.rodata          = d_all_rodata  + (size_t)t * MAX_RODATA_TU;  e.rodata_cap      = MAX_RODATA_TU;
        e.data            = d_all_data    + (size_t)t * MAX_DATA_TU;    e.data_cap        = MAX_DATA_TU;
        e.data_relocs     = d_all_drelocs + (size_t)t * MAX_DRELOC_TU;  e.max_data_relocs = MAX_DRELOC_TU;
        e.synth_names     = d_all_synth   + (size_t)t * MAX_SYNTH_TU;   e.synth_cap       = MAX_SYNTH_TU;
        e.single_threaded = 1u;
    }
    CUDA_CHECK(cudaMemcpy(d_envs, h_envs.data(), sizeof(TuEnv) * num_tus, cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    FuncJob*     d_raw_jobs      = nullptr;
    uint32_t*    d_fcnt          = nullptr;
    uint32_t*    d_foff          = nullptr;
    DeclScratch* d_decl_scratches = nullptr;
    CUDA_CHECK(cudaMalloc(&d_raw_jobs,       (size_t)num_tus * MAX_JOBS_TU * sizeof(FuncJob)));
    CUDA_CHECK(cudaMalloc(&d_fcnt,           (num_tus + 1) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_foff,           (num_tus + 1) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_decl_scratches, (size_t)num_tus * sizeof(DeclScratch)));
    CUDA_CHECK(cudaMemset(d_fcnt, 0,         (num_tus + 1) * sizeof(uint32_t)));

    // Phase 3: Launch 1 TU per SM block -> zero inter-TU warp divergence, spreads across all 40 SMs!
    CUDA_CHECK(cudaEventRecord(ev0));
    k_decl_pass<<<num_tus, 1>>>(ts, d_tus, num_tus, d_envs, d_raw_jobs, MAX_JOBS_TU, d_fcnt, d_decl_scratches);

    size_t tb = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, tb, d_fcnt, d_foff, num_tus + 1));
    void* d_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, tb + 16));
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_tmp, tb, d_fcnt, d_foff, num_tus + 1));

    uint32_t total_funcs = 0;
    CUDA_CHECK(cudaMemcpy(&total_funcs, d_foff + num_tus, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    cudaFree(d_tmp);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float fms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&fms, ev0, ev1));
    prof.gpu_decl_pass_ms = fms;
    prof.total_funcs = total_funcs;

    FuncJob*  d_jobs       = nullptr;
    uint32_t* d_keys_in    = nullptr;
    uint32_t* d_keys_out   = nullptr;
    uint32_t* d_vals_in    = nullptr;
    uint32_t* d_vals_out   = nullptr;

    uint32_t job_alloc = total_funcs ? total_funcs : 1;
    CUDA_CHECK(cudaMalloc(&d_jobs,     sizeof(FuncJob)  * job_alloc));
    CUDA_CHECK(cudaMalloc(&d_keys_in,  sizeof(uint32_t) * job_alloc));
    CUDA_CHECK(cudaMalloc(&d_keys_out, sizeof(uint32_t) * job_alloc));
    CUDA_CHECK(cudaMalloc(&d_vals_in,  sizeof(uint32_t) * job_alloc));
    CUDA_CHECK(cudaMalloc(&d_vals_out, sizeof(uint32_t) * job_alloc));

    CUDA_CHECK(cudaEventRecord(ev0));
    k_compact_func_jobs_c<<<num_tus, 128>>>(d_raw_jobs, d_fcnt, d_foff, num_tus, MAX_JOBS_TU, d_tus, d_jobs, d_keys_in, d_vals_in);
    if (total_funcs > 1) {
        size_t tb_s = 0;
        CUDA_CHECK(cub::DeviceRadixSort::SortPairsDescending(nullptr, tb_s, d_keys_in, d_keys_out, d_vals_in, d_vals_out, total_funcs));
        CUDA_CHECK(cudaMalloc(&d_tmp, tb_s + 16));
        CUDA_CHECK(cub::DeviceRadixSort::SortPairsDescending(d_tmp, tb_s, d_keys_in, d_keys_out, d_vals_in, d_vals_out, total_funcs));
        cudaFree(d_tmp);
    } else if (total_funcs == 1) {
        CUDA_CHECK(cudaMemcpy(d_vals_out, d_vals_in, sizeof(uint32_t), cudaMemcpyDeviceToDevice));
    }
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    CUDA_CHECK(cudaEventElapsedTime(&fms, ev0, ev1));
    prof.gpu_func_sort_ms = fms;
    cudaFree(d_raw_jobs); cudaFree(d_fcnt); cudaFree(d_foff); cudaFree(d_decl_scratches);
    cudaFree(d_keys_in); cudaFree(d_keys_out); cudaFree(d_vals_in);

    // Phase 4: Persistent Length-Sorted Function-Parallel GPU Codegen
    const uint32_t CODE_ARENA_CAP  = 192 * 1024 * 1024;
    const uint32_t RELOC_ARENA_CAP = 4 * 1024 * 1024;
    uint8_t*  d_code_arena  = nullptr;
    RelocRec* d_reloc_arena = nullptr;
    uint32_t* d_bumps       = nullptr;
    CUDA_CHECK(cudaMalloc(&d_code_arena,  CODE_ARENA_CAP));
    CUDA_CHECK(cudaMalloc(&d_reloc_arena, sizeof(RelocRec) * RELOC_ARENA_CAP));
    CUDA_CHECK(cudaMalloc(&d_bumps,       sizeof(uint32_t) * 4));
    CUDA_CHECK(cudaMemset(d_bumps, 0,     sizeof(uint32_t) * 4));

    // Zero-divergence 1-warp-per-function launch: up to sm_cnt*16 independent warps across all SMs!
    uint32_t max_w = (uint32_t)gpu_dev_info().sm_count * 16u;
    uint32_t num_workers = (total_funcs < max_w) ? total_funcs : max_w;
    if (num_workers < 1) num_workers = 1;

    FuncScratch* d_scratches = nullptr;
    CUDA_CHECK(cudaMalloc(&d_scratches, (size_t)num_workers * sizeof(FuncScratch)));

    CUDA_CHECK(cudaEventRecord(ev0));
    if (total_funcs > 0) {
        k_arch_c_func_codegen<<<num_workers, 1>>>(
            ts, d_envs, d_jobs, d_vals_out, total_funcs,
            d_bumps, d_scratches,
            d_code_arena, d_bumps + 1, CODE_ARENA_CAP,
            d_reloc_arena, d_bumps + 2, RELOC_ARENA_CAP);
    }
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    CUDA_CHECK(cudaEventElapsedTime(&fms, ev0, ev1));
    prof.gpu_func_parse_ir_ms = fms;
    cudaFree(d_scratches);
    cudaFree(d_vals_out);

    // Phase 5: Parallel GPU ELF64 `.o` Builder
    ElfOutputDesc* d_elf_out  = nullptr;
    uint32_t*      d_elf_szs  = nullptr;
    uint32_t*      d_elf_offs = nullptr;
    uint32_t*      d_sym_map  = nullptr;
    CUDA_CHECK(cudaMalloc(&d_elf_out,  sizeof(ElfOutputDesc) * num_tus));
    CUDA_CHECK(cudaMalloc(&d_elf_szs,  sizeof(uint32_t) * (num_tus + 1)));
    CUDA_CHECK(cudaMalloc(&d_elf_offs, sizeof(uint32_t) * (num_tus + 1)));
    CUDA_CHECK(cudaMalloc(&d_sym_map,  (size_t)num_tus * MAX_SYMS_TU * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_elf_szs, 0, sizeof(uint32_t) * (num_tus + 1)));

    abc_check_tu_limits(d_envs, num_tus, out);
    CUDA_CHECK(cudaEventRecord(ev0));
    k_elf_layout_tus<<<num_tus, 256>>>(d_tus, num_tus, d_envs, d_jobs, total_funcs, ts.d_src, d_elf_out, d_elf_szs);

    size_t tb_e = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, tb_e, d_elf_szs, d_elf_offs, num_tus + 1));
    CUDA_CHECK(cudaMalloc(&d_tmp, tb_e + 16));
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_tmp, tb_e, d_elf_szs, d_elf_offs, num_tus + 1));
    uint32_t total_elf_bytes = 0;
    CUDA_CHECK(cudaMemcpy(&total_elf_bytes, d_elf_offs + num_tus, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    cudaFree(d_tmp);

    uint8_t* d_elf_buf = nullptr;
    CUDA_CHECK(cudaMalloc(&d_elf_buf, total_elf_bytes + 64));
    if (total_elf_bytes > 0) CUDA_CHECK(cudaMemsetAsync(d_elf_buf, 0, total_elf_bytes));
    k_elf_emit_tus<<<num_tus, 256>>>(d_tus, num_tus, d_envs, d_jobs, d_code_arena, d_reloc_arena,
                                     ts.d_src, d_elf_out, d_elf_offs, d_elf_buf, d_sym_map, MAX_SYMS_TU, 0u);
    if (total_funcs > 0) {
        uint32_t fg = (total_funcs + 3u) / 4u;
        if (fg > 65535u) fg = 65535u;
        k_elf_emit_funcs<<<fg, 128>>>(d_envs, d_jobs, total_funcs, d_code_arena, d_reloc_arena,
                                      d_elf_out, d_elf_buf, d_sym_map, MAX_SYMS_TU);
    }
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    CUDA_CHECK(cudaEventElapsedTime(&fms, ev0, ev1));
    prof.gpu_elf_build_ms = fms;

    // D2H
    auto td0 = std::chrono::high_resolution_clock::now();
    std::vector<ElfOutputDesc> h_elf_out(num_tus);
    out.elf_buf.resize(total_elf_bytes);
    out.tu_off.resize(num_tus);
    out.tu_size.resize(num_tus);
    out.tu_text_size.resize(num_tus);
    CUDA_CHECK(cudaMemcpy(h_elf_out.data(), d_elf_out, sizeof(ElfOutputDesc) * num_tus, cudaMemcpyDeviceToHost));
    if (total_elf_bytes > 0) {
        CUDA_CHECK(cudaMemcpy(out.elf_buf.data(), d_elf_buf, total_elf_bytes, cudaMemcpyDeviceToHost));
    }
    auto td1 = std::chrono::high_resolution_clock::now();
    prof.d2h_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();

    uint64_t code_sum = 0;
    for (uint32_t i = 0; i < num_tus; i++) {
        out.tu_off[i]       = h_elf_out[i].out_off;
        out.tu_size[i]      = h_elf_out[i].out_size;
        out.tu_text_size[i] = h_elf_out[i].text_size;
        code_sum += h_elf_out[i].text_size;
    }
    prof.total_code_bytes = code_sum;

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_all_types); cudaFree(d_all_fields); cudaFree(d_all_params);
    cudaFree(d_all_syms); cudaFree(d_all_shash); cudaFree(d_all_thash);
    cudaFree(d_all_rodata); cudaFree(d_all_data); cudaFree(d_all_drelocs); cudaFree(d_all_synth);
    cudaFree(d_envs); cudaFree(d_jobs); cudaFree(d_code_arena); cudaFree(d_reloc_arena);
    cudaFree(d_bumps); cudaFree(d_elf_out); cudaFree(d_elf_szs); cudaFree(d_elf_offs);
    cudaFree(d_sym_map); cudaFree(d_elf_buf);
}
#include <chrono>

// ============================================================
// Arch A: Naive Coarse-Grained SIMT (1 Translation Unit per CUDA Thread)
// ============================================================
// Launches <<<(num_tus+31)/32, 32>>> so 32 different TUs share a warp!
// Each thread runs decl pass + compiles EVERY function in its TU sequentially.
// Demonstrates: (1) severe inter-TU warp divergence, (2) catastrophic tail latency
// on single-giant-file amalgamations like SQLite (1/2560th GPU utilization!).

__global__ void k_arch_a_tu_per_thread(
    TokenStreamSoA ts,
    TuDesc* __restrict__ d_tus,
    uint32_t num_tus,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_raw_jobs,
    uint32_t max_jobs_per_tu,
    FuncScratch* __restrict__ d_scratches,
    uint8_t* __restrict__ d_code_arena,
    uint32_t* __restrict__ d_code_bump,
    uint32_t code_arena_cap,
    RelocRec* __restrict__ d_reloc_arena,
    uint32_t* __restrict__ d_reloc_bump,
    uint32_t reloc_arena_cap)
{
    uint32_t tu = blockIdx.x * blockDim.x + threadIdx.x;
    if (tu >= num_tus) return;

    FuncJob* my_jobs = d_raw_jobs + (size_t)tu * max_jobs_per_tu;
    FuncScratch* my_sc = &d_scratches[tu];
    uint32_t n_jobs = 0;
    run_tu_decl_pass_dev(ts, d_tus[tu], d_envs[tu], my_jobs, max_jobs_per_tu, n_jobs, &my_sc->dscr);
    d_tus[tu].func_start = tu * max_jobs_per_tu;
    d_tus[tu].func_count = n_jobs;

    for (uint32_t j = 0; j < n_jobs; j++) {
        FuncJob& fj = my_jobs[j];
        uint32_t est_code = fj.tok_len * 28u + 4096u;
        if (est_code > 4 * 1024 * 1024u) est_code = 4 * 1024 * 1024u;
        uint32_t est_rel = fj.tok_len / 2u + 256u;

        uint32_t code_off = atomicAdd(d_code_bump, (est_code + 15u) & ~15u);
        uint32_t rel_off  = atomicAdd(d_reloc_bump, est_rel);
        if (code_off + est_code > code_arena_cap || rel_off + est_rel > reloc_arena_cap) {
            fj.error_code = -99;
            continue;
        }
        FuncCompiler fc{};
        fc.cur = {&ts, fj.body_start, fj.body_end + 1, &my_sc->dscr};
        fc.env = &d_envs[tu];
        fc.a   = {d_code_arena + code_off, 0, est_code, d_reloc_arena + rel_off, 0, est_rel, false};
        fc.sc  = my_sc;
        my_sc->dscr.field_sp = 0; my_sc->dscr.param_sp = 0; my_sc->if_jmp_sp = 0;
        my_sc->dscr.func_tag_salt = fj.sym_id + 1u; my_sc->dscr.func_local_tags = 0; my_sc->dscr.fn_num_locals = nullptr;
        fc.func_sym_id  = fj.sym_id;
        fc.func_type_id = fj.type_id;
        fc.compile_function();

        fj.code_off    = code_off;
        fj.code_len    = fc.a.pos;
        fj.reloc_off   = rel_off;
        fj.reloc_count = fc.a.num_relocs;
        fj.error_code  = fc.a.overflow ? -98 : fc.err_code;
    }
}

// ============================================================
// Arch B: Warp-Per-TU Cooperative Pipeline (1 Warp / 32 Threads per TU)
// ============================================================
// Launches <<<num_tus, 32>>>:
// - Eliminates inter-TU warp divergence (each TU gets its own SM warp!)
// - Lane 0 runs TU decl pass; all 32 lanes cooperatively drain that TU's functions via shared work counter!
// - Strong on 32-100+ file projects (32+ SMs busy), still bounded to 1 warp on single-file SQLite!

__global__ void k_arch_b_tu_per_warp(
    TokenStreamSoA ts,
    TuDesc* __restrict__ d_tus,
    uint32_t num_tus,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_raw_jobs,
    uint32_t max_jobs_per_tu,
    FuncScratch* __restrict__ d_scratches, // [num_tus * 32]
    uint8_t* __restrict__ d_code_arena,
    uint32_t* __restrict__ d_code_bump,
    uint32_t code_arena_cap,
    RelocRec* __restrict__ d_reloc_arena,
    uint32_t* __restrict__ d_reloc_bump,
    uint32_t reloc_arena_cap)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t lane = threadIdx.x;

    __shared__ uint32_t s_njobs;
    __shared__ uint32_t s_next_func;

    FuncJob* my_jobs = d_raw_jobs + (size_t)tu * max_jobs_per_tu;
    FuncScratch* my_sc = &d_scratches[(size_t)tu * 32 + lane];
    if (lane == 0) {
        uint32_t n = 0;
        run_tu_decl_pass_dev(ts, d_tus[tu], d_envs[tu], my_jobs, max_jobs_per_tu, n, &my_sc->dscr);
        d_tus[tu].func_start = tu * max_jobs_per_tu;
        d_tus[tu].func_count = n;
        s_njobs = n;
        s_next_func = 0;
    }
    __syncwarp();

    uint32_t n_jobs = s_njobs;
    while (true) {
        uint32_t j = atomicAdd(&s_next_func, 1u);
        if (j >= n_jobs) break;
        FuncJob& fj = my_jobs[j];

        uint32_t est_code = fj.tok_len * 28u + 4096u;
        if (est_code > 4 * 1024 * 1024u) est_code = 4 * 1024 * 1024u;
        uint32_t est_rel = fj.tok_len / 2u + 256u;

        uint32_t code_off = atomicAdd(d_code_bump, (est_code + 15u) & ~15u);
        uint32_t rel_off  = atomicAdd(d_reloc_bump, est_rel);
        if (code_off + est_code > code_arena_cap || rel_off + est_rel > reloc_arena_cap) {
            fj.error_code = -99;
            continue;
        }
        FuncCompiler fc{};
        fc.cur = {&ts, fj.body_start, fj.body_end + 1, &my_sc->dscr};
        fc.env = &d_envs[tu];
        fc.a   = {d_code_arena + code_off, 0, est_code, d_reloc_arena + rel_off, 0, est_rel, false};
        fc.sc  = my_sc;
        my_sc->dscr.field_sp = 0; my_sc->dscr.param_sp = 0; my_sc->if_jmp_sp = 0;
        my_sc->dscr.func_tag_salt = fj.sym_id + 1u; my_sc->dscr.func_local_tags = 0; my_sc->dscr.fn_num_locals = nullptr;
        fc.func_sym_id  = fj.sym_id;
        fc.func_type_id = fj.type_id;
        fc.compile_function();

        fj.code_off    = code_off;
        fj.code_len    = fc.a.pos;
        fj.reloc_off   = rel_off;
        fj.reloc_count = fc.a.num_relocs;
        fj.error_code  = fc.a.overflow ? -98 : fc.err_code;
    }
}

static void run_arch_ab_common(
    bool is_warp_b,
    const TokenStreamSoA& ts,
    TuDesc* d_tus, uint32_t num_tus,
    CompileProfile& prof,
    CompiledObjResult& out)
{
    uint32_t avg_tok = ts.total_tokens / (num_tus ? num_tus : 1);
    bool heavy_tu = (avg_tok > 120000) || (num_tus <= 8 && ts.total_tokens > 200000);
    bool single_giant = (num_tus <= 8 && ts.total_tokens > 200000);
    const uint32_t MAX_TYPES_TU   = heavy_tu ? 65536 : 16384;
    const uint32_t MAX_FIELDS_TU  = heavy_tu ? 131072 : 32768;
    const uint32_t MAX_PARAMS_TU  = heavy_tu ? 131072 : 32768;
    const uint32_t MAX_SYMS_TU    = heavy_tu ? 65536 : 16384;
    const uint32_t MAX_RODATA_TU  = single_giant ? (8 * 1024 * 1024) : (2 * 1024 * 1024);
    const uint32_t MAX_DATA_TU    = single_giant ? (8 * 1024 * 1024) : (2 * 1024 * 1024);
    const uint32_t MAX_DRELOC_TU  = heavy_tu ? 65536 : 32768;
    const uint32_t MAX_SYNTH_TU   = single_giant ? (1024 * 1024) : (256 * 1024);
    const uint32_t MAX_JOBS_TU    = heavy_tu ? 16384 : 8192;

    TypeRec*      d_all_types   = nullptr;
    FieldRec*     d_all_fields  = nullptr;
    FuncParamRec* d_all_params  = nullptr;
    SymRec*       d_all_syms    = nullptr;
    int32_t*      d_all_shash   = nullptr;
    int32_t*      d_all_thash   = nullptr;
    uint8_t*      d_all_rodata  = nullptr;
    uint8_t*      d_all_data    = nullptr;
    RelocRec*     d_all_drelocs = nullptr;
    char*         d_all_synth   = nullptr;
    TuEnv*        d_envs        = nullptr;

    CUDA_CHECK(cudaMalloc(&d_all_types,   (size_t)num_tus * MAX_TYPES_TU  * sizeof(TypeRec)));
    CUDA_CHECK(cudaMalloc(&d_all_fields,  (size_t)num_tus * MAX_FIELDS_TU * sizeof(FieldRec)));
    CUDA_CHECK(cudaMalloc(&d_all_params,  (size_t)num_tus * MAX_PARAMS_TU * sizeof(FuncParamRec)));
    CUDA_CHECK(cudaMalloc(&d_all_syms,    (size_t)num_tus * MAX_SYMS_TU   * sizeof(SymRec)));
    CUDA_CHECK(cudaMalloc(&d_all_shash,   (size_t)num_tus * TU_SYM_HASH_CAP * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_all_thash,   (size_t)num_tus * TU_SYM_HASH_CAP * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_all_rodata,  (size_t)num_tus * MAX_RODATA_TU));
    CUDA_CHECK(cudaMalloc(&d_all_data,    (size_t)num_tus * MAX_DATA_TU));
    CUDA_CHECK(cudaMalloc(&d_all_drelocs, (size_t)num_tus * MAX_DRELOC_TU * sizeof(RelocRec)));
    CUDA_CHECK(cudaMalloc(&d_all_synth,   (size_t)num_tus * MAX_SYNTH_TU));
    CUDA_CHECK(cudaMalloc(&d_envs,        (size_t)num_tus * sizeof(TuEnv)));

    CUDA_CHECK(cudaMemset(d_all_shash, 0xFF, (size_t)num_tus * TU_SYM_HASH_CAP * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(d_all_thash, 0xFF, (size_t)num_tus * TU_SYM_HASH_CAP * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(d_all_data,  0x00, (size_t)num_tus * MAX_DATA_TU));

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
        e.rodata          = d_all_rodata  + (size_t)t * MAX_RODATA_TU;  e.rodata_cap      = MAX_RODATA_TU;
        e.data            = d_all_data    + (size_t)t * MAX_DATA_TU;    e.data_cap        = MAX_DATA_TU;
        e.data_relocs     = d_all_drelocs + (size_t)t * MAX_DRELOC_TU;  e.max_data_relocs = MAX_DRELOC_TU;
        e.synth_names     = d_all_synth   + (size_t)t * MAX_SYNTH_TU;   e.synth_cap       = MAX_SYNTH_TU;
        e.single_threaded = 1u;
    }
    CUDA_CHECK(cudaMemcpy(d_envs, h_envs.data(), sizeof(TuEnv) * num_tus, cudaMemcpyHostToDevice));

    const uint32_t CODE_ARENA_CAP  = 192 * 1024 * 1024;
    const uint32_t RELOC_ARENA_CAP = 4 * 1024 * 1024;
    FuncJob*     d_raw_jobs    = nullptr;
    uint8_t*     d_code_arena  = nullptr;
    RelocRec*    d_reloc_arena = nullptr;
    uint32_t*    d_bumps       = nullptr;
    FuncScratch* d_scratches   = nullptr;

    CUDA_CHECK(cudaMalloc(&d_raw_jobs,    (size_t)num_tus * MAX_JOBS_TU * sizeof(FuncJob)));
    CUDA_CHECK(cudaMalloc(&d_code_arena,  CODE_ARENA_CAP));
    CUDA_CHECK(cudaMalloc(&d_reloc_arena, sizeof(RelocRec) * RELOC_ARENA_CAP));
    CUDA_CHECK(cudaMalloc(&d_bumps,       sizeof(uint32_t) * 4));
    CUDA_CHECK(cudaMemset(d_bumps, 0,     sizeof(uint32_t) * 4));

    size_t n_sc = is_warp_b ? ((size_t)num_tus * 32) : (size_t)num_tus;
    CUDA_CHECK(cudaMalloc(&d_scratches, n_sc * sizeof(FuncScratch)));
    CUDA_CHECK(cudaDeviceSetLimit(cudaLimitStackSize, gpucc_stack_bytes()));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    float fms = 0;

    CUDA_CHECK(cudaEventRecord(ev0));
    if (!is_warp_b) {
        k_arch_a_tu_per_thread<<<(num_tus + 31) / 32, 32>>>(
            ts, d_tus, num_tus, d_envs, d_raw_jobs, MAX_JOBS_TU, d_scratches,
            d_code_arena, d_bumps, CODE_ARENA_CAP, d_reloc_arena, d_bumps + 1, RELOC_ARENA_CAP);
    } else {
        k_arch_b_tu_per_warp<<<num_tus, 32>>>(
            ts, d_tus, num_tus, d_envs, d_raw_jobs, MAX_JOBS_TU, d_scratches,
            d_code_arena, d_bumps, CODE_ARENA_CAP, d_reloc_arena, d_bumps + 1, RELOC_ARENA_CAP);
    }
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    CUDA_CHECK(cudaEventElapsedTime(&fms, ev0, ev1));
    prof.gpu_func_parse_ir_ms = fms;
    cudaFree(d_scratches);

    // Count total functions across TUs
    std::vector<TuDesc> h_tus(num_tus);
    CUDA_CHECK(cudaMemcpy(h_tus.data(), d_tus, sizeof(TuDesc) * num_tus, cudaMemcpyDeviceToHost));
    uint32_t total_funcs = 0;
    for (uint32_t i = 0; i < num_tus; i++) total_funcs += h_tus[i].func_count;
    prof.total_funcs = total_funcs;

    // Parallel ELF emit
    ElfOutputDesc* d_elf_out  = nullptr;
    uint32_t*      d_elf_szs  = nullptr;
    uint32_t*      d_elf_offs = nullptr;
    uint32_t*      d_sym_map  = nullptr;
    CUDA_CHECK(cudaMalloc(&d_elf_out,  sizeof(ElfOutputDesc) * num_tus));
    CUDA_CHECK(cudaMalloc(&d_elf_szs,  sizeof(uint32_t) * (num_tus + 1)));
    CUDA_CHECK(cudaMalloc(&d_elf_offs, sizeof(uint32_t) * (num_tus + 1)));
    CUDA_CHECK(cudaMalloc(&d_sym_map,  (size_t)num_tus * MAX_SYMS_TU * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_elf_szs, 0, sizeof(uint32_t) * (num_tus + 1)));

    abc_check_tu_limits(d_envs, num_tus, out);
    CUDA_CHECK(cudaEventRecord(ev0));
    k_elf_layout_tus<<<num_tus, 256>>>(d_tus, num_tus, d_envs, d_raw_jobs, num_tus * MAX_JOBS_TU, ts.d_src, d_elf_out, d_elf_szs);
    size_t tb_e = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, tb_e, d_elf_szs, d_elf_offs, num_tus + 1));
    void* d_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, tb_e + 16));
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_tmp, tb_e, d_elf_szs, d_elf_offs, num_tus + 1));
    uint32_t total_elf_bytes = 0;
    CUDA_CHECK(cudaMemcpy(&total_elf_bytes, d_elf_offs + num_tus, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    cudaFree(d_tmp);

    uint8_t* d_elf_buf = nullptr;
    CUDA_CHECK(cudaMalloc(&d_elf_buf, total_elf_bytes + 64));
    if (total_elf_bytes > 0) CUDA_CHECK(cudaMemsetAsync(d_elf_buf, 0, total_elf_bytes));
    k_elf_emit_tus<<<num_tus, 256>>>(d_tus, num_tus, d_envs, d_raw_jobs, d_code_arena, d_reloc_arena,
                                     ts.d_src, d_elf_out, d_elf_offs, d_elf_buf, d_sym_map, MAX_SYMS_TU, 1u);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    CUDA_CHECK(cudaEventElapsedTime(&fms, ev0, ev1));
    prof.gpu_elf_build_ms = fms;

    auto td0 = std::chrono::high_resolution_clock::now();
    std::vector<ElfOutputDesc> h_elf_out(num_tus);
    out.elf_buf.resize(total_elf_bytes);
    out.tu_off.resize(num_tus);
    out.tu_size.resize(num_tus);
    out.tu_text_size.resize(num_tus);
    CUDA_CHECK(cudaMemcpy(h_elf_out.data(), d_elf_out, sizeof(ElfOutputDesc) * num_tus, cudaMemcpyDeviceToHost));
    if (total_elf_bytes > 0) CUDA_CHECK(cudaMemcpy(out.elf_buf.data(), d_elf_buf, total_elf_bytes, cudaMemcpyDeviceToHost));
    auto td1 = std::chrono::high_resolution_clock::now();
    prof.d2h_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();

    uint64_t code_sum = 0;
    for (uint32_t i = 0; i < num_tus; i++) {
        out.tu_off[i] = h_elf_out[i].out_off;
        out.tu_size[i] = h_elf_out[i].out_size;
        out.tu_text_size[i] = h_elf_out[i].text_size;
        code_sum += h_elf_out[i].text_size;
    }
    prof.total_code_bytes = code_sum;

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_all_types); cudaFree(d_all_fields); cudaFree(d_all_params);
    cudaFree(d_all_syms); cudaFree(d_all_shash); cudaFree(d_all_thash);
    cudaFree(d_all_rodata); cudaFree(d_all_data); cudaFree(d_all_drelocs); cudaFree(d_all_synth);
    cudaFree(d_envs); cudaFree(d_raw_jobs); cudaFree(d_code_arena); cudaFree(d_reloc_arena);
    cudaFree(d_bumps); cudaFree(d_elf_out); cudaFree(d_elf_szs); cudaFree(d_elf_offs);
    cudaFree(d_sym_map); cudaFree(d_elf_buf);
}

void gpu_run_backend_arch_a(const TokenStreamSoA& ts, TuDesc* d_tus, uint32_t num_tus, CompileProfile& prof, CompiledObjResult& out) {
    run_arch_ab_common(false, ts, d_tus, num_tus, prof, out);
}

void gpu_run_backend_arch_b(const TokenStreamSoA& ts, TuDesc* d_tus, uint32_t num_tus, CompileProfile& prof, CompiledObjResult& out) {
    run_arch_ab_common(true, ts, d_tus, num_tus, prof, out);
}
