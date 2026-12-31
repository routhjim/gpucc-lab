#include "compiler_api.hpp"
#include "gpu_preprocess.cuh"
#if GPUCC_PARTS & GPUCC_PART_HOST  // host side, lexer and structural index: to the end of the file
#include "gpu_lexer.cuh"
#include "gpu_struct_index.cuh"
#include "gpu_offload_rewrite.hpp"
#include "gpu_vec_rewrite.hpp"
#include "ptr32_select.hpp"
#include "gpu_kernel_rewrite.hpp"
#include <algorithm>

static int g_offload_mode = 0;
void gpu_frontend_set_offload(int mode) { g_offload_mode = mode; }

// -fgpu-offload: bring the preprocessed text to the host, wrap the matrix-multiply loop nests found
// in it (gpu_offload_rewrite.hpp), and send it back for the lexer. Nothing is touched when no
// translation unit has such a nest.
static void offload_rewrite_pp(TokenStreamSoA& ts, TuDesc* d_tus, uint32_t num_tus) {
    if (ts.src_size == 0 || num_tus == 0) return;
    std::vector<char> h(ts.src_size);
    std::vector<TuDesc> tus(num_tus);
    CUDA_CHECK(cudaMemcpy(h.data(), ts.d_src, ts.src_size, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(tus.data(), d_tus, sizeof(TuDesc) * num_tus, cudaMemcpyDeviceToHost));
    std::vector<uint32_t> order(num_tus);
    for (uint32_t i = 0; i < num_tus; i++) order[i] = i;
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return tus[a].pp_off < tus[b].pp_off; });
    std::string out, piece;
    uint32_t at = 0, changed = 0;
    for (uint32_t oi = 0; oi < num_tus; oi++) {
        TuDesc& t = tus[order[oi]];
        if (t.pp_off < at || (uint64_t)t.pp_off + t.pp_len > ts.src_size) return;   // not the layout this code expects: leave everything alone
        out.append(h.data() + at, t.pp_off - at);
        std::string_view src(h.data() + t.pp_off, t.pp_len);
        std::vector<std::string> rep;
        int n = (t.error_code == 0 && t.pp_len > 0) ? gpucc_offload::rewrite(src, piece, g_offload_mode >= 2 ? &rep : nullptr) : 0;
        for (auto& r : rep) fprintf(stderr, "gpucc: gpu-offload: input %u: %s\n", t.tu_id, r.c_str());
        at = t.pp_off + t.pp_len;
        t.pp_off = (uint32_t)out.size();
        if (n > 0) { out += piece; changed++; } else out.append(src);
        t.pp_len = (uint32_t)out.size() - t.pp_off;
    }
    if (!changed) return;
    out.append(h.data() + at, ts.src_size - at);
    if (out.size() + 64u > ts.src_cap) {
        if (ts.d_src) cudaFree(ts.d_src);
        ts.src_cap = (uint32_t)out.size() + (uint32_t)(out.size() >> 3) + 65536u;
        CUDA_CHECK(cudaMalloc(&ts.d_src, ts.src_cap));
    }
    ts.src_size = (uint32_t)out.size();
    CUDA_CHECK(cudaMemcpy(ts.d_src, out.data(), out.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tus, tus.data(), sizeof(TuDesc) * num_tus, cudaMemcpyHostToDevice));
}

// ---- -fgpu-kernels: nests with a verified GPU kernel in a sidecar file (gpu_kernel_rewrite.hpp) ----
static std::vector<gpucc_gk::Entry> g_gk_entries;
static int g_gk_mode = 0;   // 1: rewrite, 2: also report, 4: list every function with its hash
void gpu_frontend_set_kernels(const std::vector<gpucc_gk::Entry>* entries, int mode) {
    g_gk_entries.clear();
    if (entries) g_gk_entries = *entries;
    g_gk_mode = mode;
}

// Same scheme as offload_rewrite_pp. Runs first, so that the hash it compares is that of the text
// as the preprocessor left it.
static void kernel_rewrite_pp(TokenStreamSoA& ts, TuDesc* d_tus, uint32_t num_tus) {
    if (ts.src_size == 0 || num_tus == 0) return;
    std::vector<char> h(ts.src_size);
    std::vector<TuDesc> tus(num_tus);
    CUDA_CHECK(cudaMemcpy(h.data(), ts.d_src, ts.src_size, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(tus.data(), d_tus, sizeof(TuDesc) * num_tus, cudaMemcpyDeviceToHost));
    std::vector<uint32_t> order(num_tus);
    for (uint32_t i = 0; i < num_tus; i++) order[i] = i;
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return tus[a].pp_off < tus[b].pp_off; });
    std::string out, piece;
    uint32_t at = 0, changed = 0;
    for (uint32_t oi = 0; oi < num_tus; oi++) {
        TuDesc& t = tus[order[oi]];
        if (t.pp_off < at || (uint64_t)t.pp_off + t.pp_len > ts.src_size) return;   // not the layout this code expects: leave everything alone
        out.append(h.data() + at, t.pp_off - at);
        std::string_view src(h.data() + t.pp_off, t.pp_len);
        std::vector<std::string> rep;
        int n = (t.error_code == 0 && t.pp_len > 0) ? gpucc_gk::rewrite(src, g_gk_entries, piece, (g_gk_mode & 6) ? &rep : nullptr, (g_gk_mode & 4) != 0) : 0;
        for (auto& r : rep) fprintf(stderr, "gpucc: gpu-kernels: input %u: %s\n", t.tu_id, r.c_str());
        at = t.pp_off + t.pp_len;
        t.pp_off = (uint32_t)out.size();
        if (n > 0) { out += piece; changed++; } else out.append(src);
        t.pp_len = (uint32_t)out.size() - t.pp_off;
    }
    if (!changed) return;
    out.append(h.data() + at, ts.src_size - at);
    if (out.size() + 64u > ts.src_cap) {
        if (ts.d_src) cudaFree(ts.d_src);
        ts.src_cap = (uint32_t)out.size() + (uint32_t)(out.size() >> 3) + 65536u;
        CUDA_CHECK(cudaMalloc(&ts.d_src, ts.src_cap));
    }
    ts.src_size = (uint32_t)out.size();
    CUDA_CHECK(cudaMemcpy(ts.d_src, out.data(), out.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tus, tus.data(), sizeof(TuDesc) * num_tus, cudaMemcpyHostToDevice));
}

// ---- loop vectoriser ----
static int g_vectorize_mode = 0;
void gpu_frontend_set_vectorize(int mode) { g_vectorize_mode = mode; }

// Same scheme as offload_rewrite_pp: the preprocessed text comes to the host, every translation unit
// goes through the loop rewriter (gpu_vec_rewrite.hpp), and the text goes back for the lexer.
// Nothing is touched when no loop was recognised.
static void vectorize_rewrite_pp(TokenStreamSoA& ts, TuDesc* d_tus, uint32_t num_tus) {
    if (ts.src_size == 0 || num_tus == 0) return;
    std::vector<char> h(ts.src_size);
    std::vector<TuDesc> tus(num_tus);
    CUDA_CHECK(cudaMemcpy(h.data(), ts.d_src, ts.src_size, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(tus.data(), d_tus, sizeof(TuDesc) * num_tus, cudaMemcpyDeviceToHost));
    std::vector<uint32_t> order(num_tus);
    for (uint32_t i = 0; i < num_tus; i++) order[i] = i;
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return tus[a].pp_off < tus[b].pp_off; });
    gpucc_vec::Options vo;
    vo.fp_reassoc = (g_vectorize_mode & 4) != 0;
    vo.unroll = (g_vectorize_mode >> 4) & 7;
    vo.wide_copy = (g_vectorize_mode & 8) != 0;
    vo.fma = (g_vectorize_mode & 128) == 0;          // target table field `fma`
    vo.interchange = (g_vectorize_mode & 256) == 0;
    std::string out, piece;
    uint32_t at = 0, changed = 0;
    for (uint32_t oi = 0; oi < num_tus; oi++) {
        TuDesc& t = tus[order[oi]];
        if (t.pp_off < at || (uint64_t)t.pp_off + t.pp_len > ts.src_size) return;   // not the layout this code expects: leave everything alone
        out.append(h.data() + at, t.pp_off - at);
        std::string_view src(h.data() + t.pp_off, t.pp_len);
        std::vector<std::string> rep;
        int n = (t.error_code == 0 && t.pp_len > 0) ? gpucc_vec::rewrite(src, piece, vo, (g_vectorize_mode & 2) ? &rep : nullptr) : 0;
        for (auto& r : rep) fprintf(stderr, "gpucc: vectorize: input %u: %s\n", t.tu_id, r.c_str());
        at = t.pp_off + t.pp_len;
        t.pp_off = (uint32_t)out.size();
        if (n > 0) { out += piece; changed++; } else out.append(src);
        t.pp_len = (uint32_t)out.size() - t.pp_off;
    }
    if (!changed) return;
    out.append(h.data() + at, ts.src_size - at);
    if (out.size() + 64u > ts.src_cap) {
        if (ts.d_src) cudaFree(ts.d_src);
        ts.src_cap = (uint32_t)out.size() + (uint32_t)(out.size() >> 3) + 65536u;
        CUDA_CHECK(cudaMalloc(&ts.d_src, ts.src_cap));
    }
    ts.src_size = (uint32_t)out.size();
    CUDA_CHECK(cudaMemcpy(ts.d_src, out.data(), out.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tus, tus.data(), sizeof(TuDesc) * num_tus, cudaMemcpyHostToDevice));
}

// ---- small pointers ----
Ptr32Request& gpu_frontend_ptr32() { static Ptr32Request r; return r; }

// All files of the program at once: gpucc_p32::select() decides, its edits go into the text for the lexer.
static void ptr32_rewrite_pp(TokenStreamSoA& ts, TuDesc* d_tus, uint32_t num_tus) {
    Ptr32Request& rq = gpu_frontend_ptr32();
    if (ts.src_size == 0 || num_tus == 0) return;
    std::vector<char> h(ts.src_size);
    std::vector<TuDesc> tus(num_tus);
    CUDA_CHECK(cudaMemcpy(h.data(), ts.d_src, ts.src_size, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(tus.data(), d_tus, sizeof(TuDesc) * num_tus, cudaMemcpyDeviceToHost));
    std::vector<uint32_t> order(num_tus);
    for (uint32_t i = 0; i < num_tus; i++) order[i] = i;
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return tus[a].pp_off < tus[b].pp_off; });
    std::vector<std::string_view> text(num_tus);
    std::vector<std::string> names(num_tus);
    uint64_t end = 0;
    for (uint32_t oi = 0; oi < num_tus; oi++) {
        const TuDesc& t = tus[order[oi]];
        if (t.error_code != 0 || t.pp_off < end || (uint64_t)t.pp_off + t.pp_len > ts.src_size) return;
        end = (uint64_t)t.pp_off + t.pp_len;
        text[oi] = std::string_view(h.data() + t.pp_off, t.pp_len);
        names[oi] = t.tu_id < rq.names.size() ? rq.names[t.tu_id] : "input " + std::to_string(t.tu_id);
    }
    const gpucc_p32::Result R = gpucc_p32::select(text, names);
    if (rq.report) for (const auto& l : R.report) fprintf(stderr, "gpucc: ptr32: %s\n", l.c_str());
    if (!R.taken) return;
    rq.taken = true; rq.unit4 = R.unit4;
    std::string out;
    uint32_t at = 0;
    for (uint32_t oi = 0; oi < num_tus; oi++) {
        TuDesc& t = tus[order[oi]];
        out.append(h.data() + at, t.pp_off - at);
        const uint32_t b = t.pp_off, off = (uint32_t)out.size();
        at = b;
        for (const auto& e : R.edits[oi]) { out.append(h.data() + at, b + e.at - at); out += e.ins; at = b + e.at + e.del; }
        out.append(h.data() + at, b + t.pp_len - at); at = b + t.pp_len;
        t.pp_off = off; t.pp_len = (uint32_t)out.size() - off;
    }
    out.append(h.data() + at, ts.src_size - at);
    if (out.size() + 64u > ts.src_cap) {
        if (ts.d_src) cudaFree(ts.d_src);
        ts.src_cap = (uint32_t)out.size() + (uint32_t)(out.size() >> 3) + 65536u;
        CUDA_CHECK(cudaMalloc(&ts.d_src, ts.src_cap));
    }
    ts.src_size = (uint32_t)out.size();
    CUDA_CHECK(cudaMemcpy(ts.d_src, out.data(), out.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tus, tus.data(), sizeof(TuDesc) * num_tus, cudaMemcpyHostToDevice));
}

void gpu_run_frontend(
    const GpuVfs& vfs,
    TuDesc* d_tus, uint32_t num_tus,
    TokenStreamSoA& ts,
    CompileProfile& prof,
    const int8_t* d_tu_pch_id)
{
    bool tr = (getenv("GPUCC_TRACE") != nullptr);
    if (tr) { fprintf(stderr, "[TRACE] PP start (tus=%u)\n", num_tus); fflush(stderr); }
    run_gpu_preprocessor(vfs, d_tus, num_tus, ts, prof.gpu_preprocess_ms, false, d_tu_pch_id);
    if (gpu_frontend_ptr32().on) ptr32_rewrite_pp(ts, d_tus, num_tus);
    if (g_gk_mode) kernel_rewrite_pp(ts, d_tus, num_tus);
    if (g_offload_mode) offload_rewrite_pp(ts, d_tus, num_tus);
    if (g_vectorize_mode & 1) vectorize_rewrite_pp(ts, d_tus, num_tus);   // loop vectoriser
    prof.total_pp_bytes = ts.src_size;
    if (tr) { fprintf(stderr, "[TRACE] PP done (%.2fms, pp_bytes=%u)\n", prof.gpu_preprocess_ms, ts.src_size); fflush(stderr); }
    run_gpu_data_parallel_lexer(ts, d_tus, num_tus, prof.gpu_lex_dfa_ms, prof.gpu_lex_tok_ms);
    if (tr) { fprintf(stderr, "[TRACE] Lex done (dfa=%.2fms tok=%.2fms tokens=%u)\n", prof.gpu_lex_dfa_ms, prof.gpu_lex_tok_ms, ts.total_tokens); fflush(stderr); }
    run_gpu_structural_indexer(ts, d_tus, num_tus, prof.gpu_struct_idx_ms);
    prof.total_tokens = ts.total_tokens;
    if (tr) { fprintf(stderr, "[TRACE] Idx done (%.2fms)\n", prof.gpu_struct_idx_ms); fflush(stderr); }
}

void gpu_run_frontend_pchs(
    const GpuVfs& vfs,
    TuDesc* d_pch_tus, uint32_t num_pchs,
    TokenStreamSoA& pch_ts,
    double& out_ms)
{
    double m_pp = 0, m_dfa = 0, m_tok = 0, m_idx = 0;
    run_gpu_preprocessor(vfs, d_pch_tus, num_pchs, pch_ts, m_pp, true, nullptr);
    run_gpu_data_parallel_lexer(pch_ts, d_pch_tus, num_pchs, m_dfa, m_tok);
    run_gpu_structural_indexer(pch_ts, d_pch_tus, num_pchs, m_idx);
    out_ms = m_pp + m_dfa + m_tok + m_idx;
}

void gpu_pp_refresh_pch_states(
    const GpuVfs& vfs,
    const std::vector<int32_t>& synth_pch_fids,
    double& out_ms)
{
    out_ms = 0.0;
    uint32_t K = (uint32_t)synth_pch_fids.size();
    if (K == 0) return;
    std::vector<TuDesc> h_ptus(K);
    for (uint32_t k = 0; k < K; k++) {
        memset(&h_ptus[k], 0, sizeof(TuDesc));
        h_ptus[k].tu_id = k;
        h_ptus[k].vfs_file_id = synth_pch_fids[k];
    }
    TuDesc* d_ptus = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ptus, sizeof(TuDesc) * K));
    CUDA_CHECK(cudaMemcpy(d_ptus, h_ptus.data(), sizeof(TuDesc) * K, cudaMemcpyHostToDevice));
    run_gpu_pp_refresh_pch_states(vfs, d_ptus, K, out_ms);
    cudaFree(d_ptus);
}

void gpu_frontend_invalidate_pp_cache() {
    pp_invalidate_cache();
}

void gpu_frontend_release_cache() {
    pp_release_cache();
    lex_release_cache();
    idx_release_cache();
}

// HIP loads the device code of an object file when the first kernel from it is launched (tens of
// milliseconds for this one). Launching an empty kernel from the start-up thread moves that cost
// off the critical path. A no-op on CUDA builds apart from the launch itself.
__global__ void k_frontend_preload() {}
void gpu_frontend_preload() {
    k_frontend_preload<<<1, 1>>>();
}
#endif // GPUCC_PART_HOST
