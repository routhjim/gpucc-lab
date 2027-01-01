// The checker (check.hpp) in the front end: takes the preprocessed text from the GPU, runs beside the passes that rewrite it, and is
// waited for in front of the lexer, so that text with an error never reaches stages that were written for valid text.
// Part of frontend.cu. docs/diagnostics.md
#pragma once
#include "check.hpp"

CheckRequest& gpu_frontend_check() { static CheckRequest r; return r; }
static std::vector<std::pair<uint32_t, std::string>> g_check_errors;
static std::map<std::pair<uint32_t, std::string>, std::string> g_check_unknown;      // where names that are not declared are used first: file of the wave, name -> place
std::string gpu_frontend_place_of(uint32_t tu, const std::string& name) { auto it = g_check_unknown.find({tu, name}); return it == g_check_unknown.end() ? std::string() : it->second; }

struct CheckJob {
    std::unique_ptr<char[]> h; size_t size = 0; std::vector<TuDesc> tus; std::vector<std::string_view> text; std::vector<const gpucc_chk::Unit*> base;
    std::vector<std::unique_ptr<gpucc_chk::Unit>> units; gpucc_chk::Result R; std::thread thr;
    ~CheckJob() { if (thr.joinable()) thr.join(); }
};
// The header sets of this build (kept like their state on the GPU, in a daemon over many compiles), and what is wrong in each
static std::unique_ptr<CheckJob> g_check_pch;
static std::vector<std::vector<std::string>> g_check_pch_errors;

static std::unique_ptr<CheckJob> check_start(const TokenStreamSoA& ts, const TuDesc* d_tus, uint32_t n, const int8_t* d_pch_id, bool keep, bool late) {
    const CheckRequest& rq = gpu_frontend_check();
    if (!rq.steps || ts.src_size == 0 || n == 0) return nullptr;
    auto j = std::make_unique<CheckJob>(); j->tus.resize(n);
    const char* dump = getenv("GPUCC_CHECK_DUMP"); late &= !dump;
    j->h.reset(new char[ts.src_size]); j->size = ts.src_size;
    if (!late) CUDA_CHECK(cudaMemcpy(j->h.get(), ts.d_src, ts.src_size, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(j->tus.data(), d_tus, sizeof(TuDesc) * n, cudaMemcpyDeviceToHost));
    std::vector<int8_t> id(n, -1);
    if (d_pch_id) CUDA_CHECK(cudaMemcpy(id.data(), d_pch_id, n, cudaMemcpyDeviceToHost));
    for (uint32_t t = 0; t < n; t++) {
        const TuDesc& d = j->tus[t]; const bool ok = d.error_code == 0 && (uint64_t)d.pp_off + d.pp_len <= ts.src_size;
        j->text.push_back(ok ? std::string_view(j->h.get() + d.pp_off, d.pp_len) : std::string_view());
        const gpucc_chk::Unit* b = nullptr;
        if (id[t] >= 0) { if (g_check_pch && (size_t)id[t] < g_check_pch->units.size()) b = g_check_pch->units[id[t]].get(); else j->text.back() = {}; }       // (a header set that was not read: nothing to go on from)
        j->base.push_back(b);
    }
    if (const char* dd = dump) {       // the texts, for scripts/check/chk
        static int run = 0; run++;
        for (uint32_t t = 0; t < n; t++) {
            std::ofstream f(std::string(dd) + "/" + std::to_string(getpid()) + "_" + std::to_string(run) + "_" + std::to_string(t) + ".i", std::ios::binary);
            if (j->base[t]) f << j->base[t]->s << "\n"; f << j->text[t];
        }
    }
    gpucc_chk::Options o; o.steps = rq.steps; o.relax = rq.relax; o.c23 = rq.c23; o.short_enums = gpucc_short_enums(); o.limits = true;
    CheckJob* q = j.get(); const char* src = late ? ts.d_src : nullptr;
    j->thr = std::thread([q, o, keep, src] {
        if (src) {       // on a queue of its own: not behind the work of the back end
            cudaStream_t st; CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
            CUDA_CHECK(cudaMemcpyAsync(q->h.get(), src, q->size, cudaMemcpyDeviceToHost, st)); CUDA_CHECK(cudaStreamSynchronize(st)); cudaStreamDestroy(st);
        }
        q->R = gpucc_chk::check(q->text, q->base, o, q->units, keep);
    });
    return j;
}

// file:line of positions in the text of the last run of the preprocessor: from the pieces it was put together from
static std::vector<std::string> check_places(const GpuVfs& vfs, const char* text, size_t size, const std::vector<uint32_t>& at) {
    std::vector<std::string> out; GpuPpCache& C = g_pp_cache; const uint32_t n = C.last_chunks;
    std::vector<uint32_t> off(n + 1); std::vector<PpChunk> ch(n); std::vector<VfsFileEntry> fe(vfs.num_files);
    if (n) { CUDA_CHECK(cudaMemcpy(off.data(), C.cout_off.ptr, sizeof(uint32_t) * (n + 1), cudaMemcpyDeviceToHost)); CUDA_CHECK(cudaMemcpy(ch.data(), C.flat_chunks.ptr, sizeof(PpChunk) * n, cudaMemcpyDeviceToHost)); }
    if (vfs.num_files) CUDA_CHECK(cudaMemcpy(fe.data(), vfs.d_files, sizeof(VfsFileEntry) * vfs.num_files, cudaMemcpyDeviceToHost));
    char dir[4096]; std::string cwd = getcwd(dir, sizeof dir) ? dir : ""; if (!cwd.empty() && cwd.back() != '/') cwd += '/';
    for (uint32_t p : at) {
        size_t c = (size_t)(std::upper_bound(off.begin(), off.end(), p) - off.begin()); if (c > n) c = n;
        while (c > 0 && (ch[c - 1].flags & CHK_TU_END)) c--;       // (an error at the end of a file: the piece in front)
        if (!c) { out.push_back(""); continue; }
        const PpChunk& k = ch[--c];
        if (k.file_id < 0 || (uint32_t)k.file_id >= vfs.num_files || (k.flags & CHK_TMPL_BLOB)) { out.push_back("(a header of -include): "); continue; }
        uint32_t line = k.line_start; for (uint32_t q = off[c]; q < p && q < off[c + 1] && q < size; q++) line += text[q] == '\n';
        const VfsFileEntry& f = fe[k.file_id]; std::string name(f.path_len, ' '), src(f.data_len, ' ');
        if (f.path_len) CUDA_CHECK(cudaMemcpy(&name[0], vfs.d_paths + f.path_off, f.path_len, cudaMemcpyDeviceToHost));
        if (f.data_len) CUDA_CHECK(cudaMemcpy(&src[0], vfs.d_data + f.data_off, f.data_len, cudaMemcpyDeviceToHost));
        // `# 7 "x.y"` and `#line 7 "x.y"` in the file above this line
        uint32_t l = 1, shown = line; std::string as = name;
        for (size_t q = 0; q < src.size() && l < line; l++) {
            size_t e = src.find('\n', q); if (e == src.npos) e = src.size();
            size_t z = src.find_first_not_of(" \t", q);
            if (z < e && src[z] == '#') {
                z = src.find_first_not_of(" \t", z + 1); if (z < e && src.compare(z, 4, "line") == 0) z = src.find_first_not_of(" \t", z + 4);
                if (z < e && isdigit((unsigned char)src[z])) { shown = (uint32_t)strtoul(&src[z], nullptr, 10) + (line - l - 1); const size_t a = src.find('"', z), b = a < e ? src.find('"', a + 1) : a; if (b < e) as = src.substr(a + 1, b - a - 1); }
            }
            q = e + 1;
        }
        if (!cwd.empty() && as.size() > cwd.size() && as.compare(0, cwd.size(), cwd) == 0) as = as.substr(cwd.size());
        out.push_back(as + ":" + std::to_string(shown) + ": ");
    }
    return out;
}

static void check_trace(const char* what, const gpucc_chk::Result& R, double waited) {
    if (!getenv("GPUCC_CHECK_TRACE") && !getenv("GPUCC_TRACE")) return;
    fprintf(stderr, "[TRACE] check (%s): %zu files, %llu tokens, %.1f ms, waited for %.1f ms", what, R.files.size(), (unsigned long long)R.tokens, R.ms, waited);
    for (const auto& g : R.gave_up) fprintf(stderr, "; %s: %u", g.first.c_str(), g.second);
    fprintf(stderr, "\n");
}
// Waits for the job; its errors by file, with their places
static std::vector<std::vector<std::string>> check_wait(CheckJob& j, const GpuVfs& vfs, const char* what) {
    const auto t0 = std::chrono::steady_clock::now(); if (j.thr.joinable()) j.thr.join();
    check_trace(what, j.R, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    std::vector<std::vector<std::string>> out(j.tus.size()); std::vector<uint32_t> at;
    for (size_t t = 0; t < out.size(); t++) for (const auto& d : j.R.files[t]) at.push_back(j.tus[t].pp_off + d.at);
    const bool names = strcmp(what, "files") == 0;
    if (names) for (size_t t = 0; t < out.size(); t++) for (const auto& x : j.R.unknown[t]) at.push_back(j.tus[t].pp_off + x.second);
    if (at.empty()) return out;
    const auto place = check_places(vfs, j.h.get(), j.size, at); size_t k = 0;
    for (size_t t = 0; t < out.size(); t++) for (const auto& d : j.R.files[t]) out[t].push_back(place[k++] + d.msg);
    if (names) for (size_t t = 0; t < out.size(); t++) for (const auto& x : j.R.unknown[t]) g_check_unknown[{j.tus[t].tu_id, x.first}] = place[k++];
    return out;
}
// The text of a file that is refused becomes blank: the later stages see an empty file. Its last byte, a NUL, stays: the lexer counts the files by it.
static void check_blank(TokenStreamSoA& ts, const TuDesc* d_tus, uint32_t t) {
    TuDesc d; CUDA_CHECK(cudaMemcpy(&d, d_tus + t, sizeof d, cudaMemcpyDeviceToHost));
    if ((uint64_t)d.pp_off + d.pp_len <= ts.src_size && d.pp_len > 1) CUDA_CHECK(cudaMemset(ts.d_src + d.pp_off, ' ', d.pp_len - 1));
}
// Files with _Generic: the values that are not chosen become blank (Parser::generic in check.hpp), before any other stage reads the text.
static void check_generic(CheckJob& j, TokenStreamSoA& ts) {
    bool any = false; for (const auto& x : j.text) any |= memmem(x.data(), x.size(), "_Generic", 8) != nullptr || memmem(x.data(), x.size(), "__builtin_types_compatible_p", 28) != nullptr;
    if (!any) return;
    if (j.thr.joinable()) j.thr.join();
    for (size_t t = 0; t < j.text.size(); t++) {
        const auto& A = j.R.arms[t]; if (A.empty()) continue;
        char* h = j.h.get() + j.tus[t].pp_off; uint32_t lo = UINT32_MAX, hi = 0;
        for (const auto& a : A) {
            if (a.second >= UINT32_MAX - 1u) { if (a.first < j.tus[t].pp_len) h[a.first] = a.second == UINT32_MAX ? '1' : '0'; continue; }       // (an answer: Parser::builtin)
            for (uint32_t p = a.first; p < a.second && p < j.tus[t].pp_len; p++) if (h[p] != '\n') h[p] = ' '; lo = std::min(lo, a.first); hi = std::max(hi, std::min(a.second, j.tus[t].pp_len)); }
        if (lo < hi) CUDA_CHECK(cudaMemcpy(ts.d_src + j.tus[t].pp_off + lo, h + lo, hi - lo, cudaMemcpyHostToDevice));
    }
}
static void check_free(std::unique_ptr<CheckJob> j) {       // letting go of the memory takes as long as reading the text: not in the way of anybody
    if (!j) return; auto* p = j.release(); std::thread([p] { delete p; }).detach();
}
// Of a header set (pch) or of the files of a wave. Errors go to g_check_errors; files with errors are made blank.
static void check_finish_pch(const GpuVfs& vfs, TokenStreamSoA& ts, const TuDesc* d_tus) {
    g_check_pch_errors = check_wait(*g_check_pch, vfs, "shared headers");
    if (gpu_frontend_check().warn) return;
    for (uint32_t t = 0; t < g_check_pch_errors.size(); t++) if (!g_check_pch_errors[t].empty()) check_blank(ts, d_tus, t);
}
static void check_finish(std::unique_ptr<CheckJob> j, const GpuVfs& vfs, TokenStreamSoA* ts, const TuDesc* d_tus, const int8_t* d_pch_id) {
    const auto e = check_wait(*j, vfs, "files"); const uint32_t n = (uint32_t)e.size(); std::vector<int8_t> id(n, -1);
    bool pch_bad = false; for (const auto& x : g_check_pch_errors) pch_bad |= !x.empty();
    if (d_pch_id && pch_bad) CUDA_CHECK(cudaMemcpy(id.data(), d_pch_id, n, cudaMemcpyDeviceToHost));
    for (uint32_t t = 0; t < n; t++) {
        const bool b = id[t] >= 0 && (size_t)id[t] < g_check_pch_errors.size() && !g_check_pch_errors[id[t]].empty();
        if (b) for (const auto& m : g_check_pch_errors[id[t]]) g_check_errors.push_back({t, m});
        else for (const auto& m : e[t]) g_check_errors.push_back({t, m});       // (what follows a broken header is no news)
        if (ts && (b || !e[t].empty()) && !gpu_frontend_check().warn) check_blank(*ts, d_tus, t);
    }
    check_free(std::move(j));
}
// In a wave with much text (a kernel) and no rewriter the check runs beside the back end too, text and all, and is waited for at the end.
// Then a file with an error does go through the back end, as every such file did before there was a checker; its object is not kept.
static std::unique_ptr<CheckJob> g_check_late;
const std::vector<std::pair<uint32_t, std::string>>& gpu_frontend_check_errors(const GpuVfs* vfs, const int8_t* d_tu_pch_id) {
    if (g_check_late && vfs) check_finish(std::move(g_check_late), *vfs, nullptr, nullptr, d_tu_pch_id);
    return g_check_errors;
}
