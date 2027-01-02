#include "compiler_api.hpp"
#include "gpu_preprocess.cuh"
#if GPUCC_PARTS & GPUCC_PART_HOST  // host side, lexer and structural index: to the end of the file
#include "gpu_lexer.cuh"
#include "gpu_struct_index.cuh"
#include "gpu_offload_rewrite.hpp"
#include "gpu_nest_rewrite.hpp"
#include "gpu_vec_rewrite.hpp"
#include "gpu_range_cut.hpp"
#include "gpu_const_array.hpp"
#include "clone_rewrite.hpp"
#include "idle_rewrite.hpp"
#include "onecall_rewrite.hpp"
#include <chrono>
#include "ptr32_select.hpp"
#include <map>
#include <memory>
#include <sys/resource.h>
#include <thread>
#include "gpu_kernel_rewrite.hpp"
#include <algorithm>
#include <dlfcn.h>
#include <fcntl.h>
#include <fstream>
#include <iterator>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

static int g_offload_mode = 0;   // 1: rewrite, 2: also report, 4: sums may be reordered (-ffast-math)
void gpu_frontend_set_offload(int mode) { g_offload_mode = mode; }

// -fgpu-offload: bring the preprocessed text to the host, wrap the matrix-multiply loop nests found
// in it (gpu_offload_rewrite.hpp), and send it back for the lexer. Nothing is touched when no
// translation unit has such a nest.
// The host copy is left in g_pp_host for the vectoriser, which reads the same text next.
static std::vector<char> g_pp_host;
static std::vector<TuDesc> g_pp_tus;
static bool g_pp_host_valid = false;

// The kernels of a file's time loops (gpu_nest_rewrite.hpp), compiled by the ROCm compiler that belongs to
// the HIP library this process runs on, or by GPUCC_OFFLOAD_CLANG. For the architectures in
// GPUCC_OFFLOAD_ARCH, by default that of the GPU gpucc is using. No compiler, or an error: "" and the
// reason, and the loops stay as they are.
static std::string compile_nest_kernels_now(const std::string& text, std::string& why);
static std::map<std::string, std::string> g_nest_done;      // of this compile: the text passes can run twice (small pointers), the kernels are built once
static std::string compile_nest_kernels(const std::string& text, std::string& why) {
    auto it = g_nest_done.find(text); if (it != g_nest_done.end()) return it->second;
    std::string code = compile_nest_kernels_now(text, why); if (!code.empty()) g_nest_done[text] = code;
    return code;
}
static std::string compile_nest_kernels_now(const std::string& text, std::string& why) {
    std::string cxx;
    if (const char* e = getenv("GPUCC_OFFLOAD_CLANG")) cxx = e;
    else {
        Dl_info di;
        if (dladdr((void*)&hipInit, &di) && di.dli_fname) { cxx = di.dli_fname; cxx = cxx.substr(0, cxx.rfind('/') + 1) + "llvm/bin/clang++"; }
    }
    if (cxx.empty() || access(cxx.c_str(), X_OK) != 0) { why = "no ROCm compiler found to build their kernels"; return ""; }
    static const std::string arch = [] {
        if (const char* e = getenv("GPUCC_OFFLOAD_ARCH")) return std::string(e);
        hipDeviceProp_t dp; std::string a;
        if (hipGetDeviceProperties(&dp, 0) == hipSuccess) a = dp.gcnArchName;
        return a.substr(0, a.find(':'));
    }();
    if (arch.empty()) { why = "the GPU architecture is not known"; return ""; }
    const char* td = getenv("TMPDIR");
    std::string dir = std::string(td && *td ? td : "/tmp") + "/gpucc_nest_XXXXXX";
    if (!mkdtemp(&dir[0])) { why = "no temporary directory"; return ""; }
    const std::string in = dir + "/k.cpp", obj = dir + "/k.co", err = dir + "/err";
    std::string code;
    { std::ofstream f(in, std::ios::binary); f << text; }
    // no contraction and no other licence with floating point; the register allocator as in build-hip.sh
    std::vector<std::string> a = {cxx, "-x", "hip", "--cuda-device-only", "--gpu-bundle-output", "-nogpuinc", "-nogpulib", "-fuse-cuid=none", "-std=c++17", "-O3", "-Wno-everything", "-Werror=uninitialized", "-ffp-contract=off",
                                  "-fno-fast-math", "-fwrapv", "-fno-strict-aliasing", "-mllvm", "-sgpr-regalloc=basic"};
    for (size_t i = 0; i < arch.size();) { size_t e = arch.find_first_of(" ,", i); if (e == std::string::npos) e = arch.size(); if (e > i) a.push_back("--offload-arch=" + arch.substr(i, e - i)); i = e + 1; }
    a.insert(a.end(), {"-c", in, "-o", obj});
    std::vector<char*> av; for (auto& x : a) av.push_back(&x[0]);
    av.push_back(nullptr);
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_addopen(&fa, 0, "/dev/null", O_RDONLY, 0);
    posix_spawn_file_actions_addopen(&fa, 1, err.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    posix_spawn_file_actions_adddup2(&fa, 1, 2);
    pid_t pid = 0; int st = -1;
    if (posix_spawn(&pid, cxx.c_str(), &fa, nullptr, av.data(), environ) == 0) {
        int waited = 0;                                       // at most 30 s
        while (waitpid(pid, &st, WNOHANG) == 0) { if (++waited > 15000) { kill(pid, SIGKILL); waitpid(pid, &st, 0); st = -1; break; } usleep(2000); }
    }
    posix_spawn_file_actions_destroy(&fa);
    if (st == 0) { std::ifstream f(obj, std::ios::binary); code.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>()); }
    if (code.empty()) {
        std::ifstream f(err); std::string l; std::getline(f, l);
        why = "the ROCm compiler refused their kernels" + (l.empty() ? "" : " (" + l + ")");
    }
    if (getenv("GPUCC_OFFLOAD_KEEP")) fprintf(stderr, "gpucc: gpu-offload: kernels kept in %s\n", dir.c_str());
    else { unlink(in.c_str()); unlink(obj.c_str()); unlink(err.c_str()); rmdir(dir.c_str()); }
    return code;
}

static void offload_rewrite_pp(TokenStreamSoA& ts, TuDesc* d_tus, uint32_t num_tus) {
    if (ts.src_size == 0 || num_tus == 0) return;
    std::vector<char>& h = g_pp_host;
    std::vector<TuDesc>& tus = g_pp_tus;
    h.resize(ts.src_size);
    tus.resize(num_tus);
    CUDA_CHECK(cudaMemcpy(h.data(), ts.d_src, ts.src_size, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(tus.data(), d_tus, sizeof(TuDesc) * num_tus, cudaMemcpyDeviceToHost));
    std::vector<uint32_t> order(num_tus);
    for (uint32_t i = 0; i < num_tus; i++) order[i] = i;
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return tus[a].pp_off < tus[b].pp_off; });
    gpucc_offload::Options oo;
    oo.relaxed = (g_offload_mode & 4) != 0;
    std::string out, piece;
    uint32_t at = 0, changed = 0;
    for (uint32_t oi = 0; oi < num_tus; oi++) {
        TuDesc& t = tus[order[oi]];
        if (t.pp_off < at || (uint64_t)t.pp_off + t.pp_len > ts.src_size) return;   // not the layout this code expects: leave everything alone
        out.append(h.data() + at, t.pp_off - at);
        std::string_view src(h.data() + t.pp_off, t.pp_len);
        std::vector<std::string> rep;
        int n = 0;
        if (t.error_code == 0 && t.pp_len > 0) {
            // time loops first: a multiply inside one that is taken stays in the program's own loop
            std::string nest;
            const int k = gpucc_nest::rewrite(src, nest, compile_nest_kernels, (g_offload_mode & 2) ? &rep : nullptr, oo);
            n = gpucc_offload::rewrite(k ? std::string_view(nest) : src, piece, (g_offload_mode & 2) ? &rep : nullptr, oo);
            if (k && !n) piece.swap(nest);
            n += k;
        }
        for (auto& r : rep) fprintf(stderr, "gpucc: gpu-offload: input %u: %s\n", t.tu_id, r.c_str());
        at = t.pp_off + t.pp_len;
        t.pp_off = (uint32_t)out.size();
        if (n > 0) { out += piece; changed++; } else out.append(src);
        t.pp_len = (uint32_t)out.size() - t.pp_off;
    }
    if (!changed) { g_pp_host_valid = true; return; }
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
static int g_rangecut_mode = 0;
void gpu_frontend_set_rangecut(int mode) { g_rangecut_mode = mode; }
static int g_vector_near_mode = 0;
void gpu_frontend_set_vector_near(int mode) { g_vector_near_mode = mode; }
void gpu_frontend_set_unsigned_char(bool on) { g_lex_unsigned_char = on; }

// Same scheme as offload_rewrite_pp: the preprocessed text comes to the host, every translation unit
// goes through the loop rewriter (gpu_vec_rewrite.hpp), and the text goes back for the lexer.
// Nothing is touched when no loop was recognised.
static void vectorize_rewrite_pp(TokenStreamSoA& ts, TuDesc* d_tus, uint32_t num_tus) {
    if (ts.src_size == 0 || num_tus == 0) return;
    std::vector<char> h;
    std::vector<TuDesc> tus;
    if (g_pp_host_valid) { h.swap(g_pp_host); tus.swap(g_pp_tus); }
    else {
        h.resize(ts.src_size);
        tus.resize(num_tus);
        CUDA_CHECK(cudaMemcpy(h.data(), ts.d_src, ts.src_size, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(tus.data(), d_tus, sizeof(TuDesc) * num_tus, cudaMemcpyDeviceToHost));
    }
    std::vector<uint32_t> order(num_tus);
    for (uint32_t i = 0; i < num_tus; i++) order[i] = i;
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return tus[a].pp_off < tus[b].pp_off; });
    gpucc_vec::Options vo;
    vo.fp_reassoc = (g_vectorize_mode & 4) != 0;
    vo.unroll = (g_vectorize_mode >> 4) & 7;
    vo.wide_copy = (g_vectorize_mode & 8) != 0;
    vo.fma = (g_vectorize_mode & 128) == 0;          // target table field `fma`
    vo.contract = (g_vectorize_mode & (1 << 20)) != 0;
    vo.sum_fma = vo.contract || (vo.fp_reassoc && !(g_vectorize_mode & (1 << 21)));
    vo.interchange = (g_vectorize_mode & 256) == 0;
    vo.tight = (g_vectorize_mode & 512) == 0;
    vo.block = (g_vectorize_mode & 65536) == 0;
    vo.walk = (g_vectorize_mode & 2048) == 0;
    vo.members = (g_vectorize_mode & 4096) == 0;
    vo.counter = (g_vectorize_mode & 8192) == 0;
    vo.lap = (g_vectorize_mode & 16384) == 0;
    vo.near = (g_vector_near_mode & 1) != 0; vo.restr = (g_vector_near_mode & 2) != 0; vo.rows = (g_vector_near_mode & 8) != 0; vo.unit = (g_vector_near_mode & 16) != 0; vo.reroll = (g_vector_near_mode & 64) != 0; if (g_vector_near_mode & 4) vo.min_vectors = 1;
    vo.ahead = (g_vectorize_mode & 32768) == 0;
    vo.index = (g_vectorize_mode & 131072) == 0;
    vo.down = (g_vectorize_mode & 262144) == 0;
    vo.outer = (g_vectorize_mode & 524288) == 0;
    vo.word = (g_vectorize_mode & (1 << 22)) == 0;
    vo.bytes = (g_vectorize_mode & (1 << 29)) == 0;
    vo.scan = (g_vectorize_mode & (1 << 30)) == 0;
    vo.order = 63 - ((g_vectorize_mode >> 23) & 63);
    std::string out, piece, copies;
    uint32_t at = 0, changed = 0;
    for (uint32_t oi = 0; oi < num_tus; oi++) {
        TuDesc& t = tus[order[oi]];
        if (t.pp_off < at || (uint64_t)t.pp_off + t.pp_len > ts.src_size) return;   // not the layout this code expects: leave everything alone
        out.append(h.data() + at, t.pp_off - at);
        std::string_view src(h.data() + t.pp_off, t.pp_len);
        std::vector<std::string> rep;
        // copies of static functions for constant arguments first (docs/inlining.md): they give loops a constant trip count
        std::vector<gpucc_vec::Tok> toks;
        std::vector<std::string> crep;
        const bool fine = t.error_code == 0 && t.pp_len > 0;
        std::string tabs;      // tables in functions that are only read (GPUCC_VECTOR_NEAR bit 32)
        const int nt = fine && (g_vector_near_mode & 32) ? gpucc_carr::rewrite(src, tabs, nullptr) : 0;
        if (nt > 0) { src = tabs; if (g_vectorize_mode & 2) fprintf(stderr, "gpucc: tables: input %u: %d local array(s) built once\n", t.tu_id, nt); }
        const int nc = fine && !(g_vectorize_mode & 1024) ? gpucc_clone::rewrite(src, copies, gpucc_clone::Options(), (g_vectorize_mode & 2) ? &crep : nullptr, &toks) : 0;
        if (nc > 0) src = copies;
        for (auto& r : crep) fprintf(stderr, "gpucc: clone: input %u: %s\n", t.tu_id, r.c_str());
        // then questions about a loop's counter, asked only where the answer changes (docs/rangecut.md)
        std::string cut; std::vector<std::string> trep; gpucc_cut::Options co; co.edges = g_rangecut_mode & 1; co.groups = g_rangecut_mode & 2; co.still = co.sums = g_rangecut_mode & 4;
        const int nr = fine && (g_rangecut_mode & 7) ? gpucc_cut::rewrite(src, cut, co, (g_vectorize_mode & 2) ? &trep : nullptr, &toks) : 0;
        if (nr > 0) src = cut;
        for (auto& r : trep) fprintf(stderr, "gpucc: rangecut: input %u: %s\n", t.tu_id, r.c_str());
        int n = fine ? gpucc_vec::rewrite(src, piece, vo, (g_vectorize_mode & 2) ? &rep : nullptr, &toks) : 0;
        for (auto& r : rep) fprintf(stderr, "gpucc: vectorize: input %u: %s\n", t.tu_id, r.c_str());
        at = t.pp_off + t.pp_len;
        t.pp_off = (uint32_t)out.size();
        if (n > 0) { out += piece; changed++; } else { out.append(src); changed += nt > 0 || nc > 0 || nr > 0; }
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

// ---- -fidle-cores ----
static int g_idle_mode = 0;
void gpu_frontend_set_idle(int mode) { g_idle_mode = mode; }

// Same scheme as offload_rewrite_pp, with src/idle_rewrite.hpp (docs/idle-cores.md).
static void idle_rewrite_pp(TokenStreamSoA& ts, TuDesc* d_tus, uint32_t num_tus) {
    if (ts.src_size == 0 || num_tus == 0) return;
    std::vector<char> h(ts.src_size);
    std::vector<TuDesc> tus(num_tus);
    CUDA_CHECK(cudaMemcpy(h.data(), ts.d_src, ts.src_size, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(tus.data(), d_tus, sizeof(TuDesc) * num_tus, cudaMemcpyDeviceToHost));
    std::vector<uint32_t> order(num_tus);
    for (uint32_t i = 0; i < num_tus; i++) order[i] = i;
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return tus[a].pp_off < tus[b].pp_off; });
    std::vector<std::string_view> src(num_tus);
    uint32_t at = 0;
    for (uint32_t oi = 0; oi < num_tus; oi++) {
        const TuDesc& t = tus[order[oi]];
        if (t.pp_off < at || (uint64_t)t.pp_off + t.pp_len > ts.src_size) return;   // not the layout this code expects: leave everything alone
        if (t.error_code == 0) src[oi] = std::string_view(h.data() + t.pp_off, t.pp_len);
        at = t.pp_off + t.pp_len;
    }
    std::vector<std::string> piece; std::vector<std::vector<std::string>> rep;
    const int n = gpucc_ic::rewrite_all(src, piece, (g_idle_mode & 2) ? &rep : nullptr, (g_idle_mode & 4) != 0, (g_idle_mode & 8) != 0);
    for (uint32_t oi = 0; oi < rep.size(); oi++) for (auto& r : rep[oi]) fprintf(stderr, "gpucc: idle-cores: input %u: %s\n", tus[order[oi]].tu_id, r.c_str());
    if (n == 0) return;
    g_pp_host_valid = false;      // the vectoriser must read the text again
    std::string out;
    at = 0;
    for (uint32_t oi = 0; oi < num_tus; oi++) {
        TuDesc& t = tus[order[oi]];
        out.append(h.data() + at, t.pp_off - at);
        at = t.pp_off + t.pp_len;
        const uint32_t b = (uint32_t)out.size();
        if (!piece[oi].empty()) out += piece[oi]; else out.append(h.data() + t.pp_off, t.pp_len);
        t.pp_off = b; t.pp_len = (uint32_t)out.size() - b;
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

// ---- small pointers ----
Ptr32Request& gpu_frontend_ptr32() { static Ptr32Request r; return r; }

// All files of the program at once: gpucc_p32::select() decides, its edits go into the text for the lexer.
struct Ptr32Job {
    std::vector<char> h; std::vector<TuDesc> tus; std::vector<uint32_t> order; std::vector<std::string_view> text; std::vector<std::string> names;
    gpucc_p32::Result R; std::thread thr; bool partial = false;
    void run() {
        const char* n = getenv("GPUCC_PTR32_SPLIT"); const bool tr = getenv("GPUCC_TRACE") != nullptr;
        struct rusage a, b; if (tr) getrusage(RUSAGE_SELF, &a);
        R = gpucc_p32::select(text, names, n ? atoi(n) : 0, partial);
        if (!tr) return;
        getrusage(RUSAGE_SELF, &b); size_t bytes = 0; for (auto& t : text) bytes += t.size();
        auto ms = [](const timeval& x, const timeval& y) { return (double)(y.tv_sec - x.tv_sec) * 1e3 + (double)(y.tv_usec - x.tv_usec) / 1e3; };
        fprintf(stderr, "[TRACE] ptr32: %.1f ms of CPU time for %.2f MB%s\n", ms(a.ru_utime, b.ru_utime) + ms(a.ru_stime, b.ru_stime), bytes / 1048576.0, thr.joinable() ? " (with what ran beside it)" : "");
    }      // (for tests: every file read in so many shares)
    ~Ptr32Job() { if (thr.joinable()) thr.join(); }
};
// Reads the text and starts the analysis, on a thread if `beside`.
static std::unique_ptr<Ptr32Job> ptr32_start(const TokenStreamSoA& ts, const TuDesc* d_tus, uint32_t num_tus, bool beside) {
    const Ptr32Request& rq = gpu_frontend_ptr32();
    if (ts.src_size == 0 || num_tus == 0) return nullptr;
    auto j = std::make_unique<Ptr32Job>(); j->partial = rq.partial;
    j->h.resize(ts.src_size); j->tus.resize(num_tus);
    CUDA_CHECK(cudaMemcpy(j->h.data(), ts.d_src, ts.src_size, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(j->tus.data(), d_tus, sizeof(TuDesc) * num_tus, cudaMemcpyDeviceToHost));
    for (uint32_t i = 0; i < num_tus; i++) j->order.push_back(i);
    std::sort(j->order.begin(), j->order.end(), [&](uint32_t a, uint32_t b) { return j->tus[a].pp_off < j->tus[b].pp_off; });
    uint64_t end = 0;
    for (uint32_t oi = 0; oi < num_tus; oi++) {
        const TuDesc& t = j->tus[j->order[oi]];
        if (t.error_code != 0 || t.pp_off < end || (uint64_t)t.pp_off + t.pp_len > ts.src_size) return nullptr;
        end = (uint64_t)t.pp_off + t.pp_len;
        j->text.push_back(std::string_view(j->h.data() + t.pp_off, t.pp_len));
        j->names.push_back(t.tu_id < rq.names.size() ? rq.names[t.tu_id] : "input " + std::to_string(t.tu_id));
    }
    if (beside) { Ptr32Job* q = j.get(); j->thr = std::thread([q] { q->run(); }); } else j->run();
    return j;
}
// Waits for it; true: the text on the device is now the original one with the edits.
static bool ptr32_finish(Ptr32Job& j, TokenStreamSoA& ts, TuDesc* d_tus) {
    Ptr32Request& rq = gpu_frontend_ptr32();
    if (j.thr.joinable()) j.thr.join();
    const gpucc_p32::Result& R = j.R;
    // The memory of the analysis is let go at the next compile of this process (a daemon), on a thread of its own: it takes as long as half the analysis.
    static auto* const last = new std::shared_ptr<void>;
    if (*last) std::thread([p = std::move(*last)]() mutable { p.reset(); }).detach();
    *last = std::move(j.R.rest);
    if (rq.partial) { rq.may = R.may; rq.never = R.never; if (!R.report.empty()) rq.stop = R.report[0]; return false; }
    if (rq.report) for (const auto& l : R.report) fprintf(stderr, "gpucc: ptr32: %s\n", l.c_str());
    if (!R.taken) return false;
    rq.taken = true; rq.unit4 = R.unit4;
    std::string out;
    uint32_t at = 0;
    const uint32_t size = (uint32_t)j.h.size();
    for (size_t oi = 0; oi < j.order.size(); oi++) {
        TuDesc& t = j.tus[j.order[oi]];
        out.append(j.h.data() + at, t.pp_off - at);
        const uint32_t b = t.pp_off, off = (uint32_t)out.size();
        at = b;
        for (const auto& e : R.edits[oi]) { out.append(j.h.data() + at, b + e.at - at); out += e.ins; at = b + e.at + e.del; }
        out.append(j.h.data() + at, b + t.pp_len - at); at = b + t.pp_len;
        t.pp_off = off; t.pp_len = (uint32_t)out.size() - off;
    }
    out.append(j.h.data() + at, size - at);
    if (out.size() + 64u > ts.src_cap) {
        if (ts.d_src) cudaFree(ts.d_src);
        ts.src_cap = (uint32_t)out.size() + (uint32_t)(out.size() >> 3) + 65536u;
        CUDA_CHECK(cudaMalloc(&ts.d_src, ts.src_cap));
    }
    ts.src_size = (uint32_t)out.size();
    CUDA_CHECK(cudaMemcpy(ts.d_src, out.data(), out.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tus, j.tus.data(), sizeof(TuDesc) * j.tus.size(), cudaMemcpyHostToDevice));
    return true;
}

// ---- calls that only read, once per loop (onecall_rewrite.hpp, docs/aocc.md) ----
static int g_once_mode = 0;
void gpu_frontend_set_onecall(int mode) { g_once_mode = mode; }
struct OnceJob {
    std::vector<char> h; std::vector<TuDesc> tus; std::vector<uint32_t> order; std::vector<std::string_view> text;
    std::vector<std::string> out; std::vector<std::vector<std::string>> rep; int n = 0; std::thread thr;
    void run() {
        const auto t0 = std::chrono::steady_clock::now();
        n = gpucc_ic::once_all(text, out, (g_once_mode & 2) ? &rep : nullptr, (g_once_mode & 4) != 0);
        if (getenv("GPUCC_TRACE")) fprintf(stderr, "[TRACE] onecall: %d calls, %.1f ms\n", n, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    ~OnceJob() { if (thr.joinable()) thr.join(); }
};
static std::unique_ptr<OnceJob> once_start(const TokenStreamSoA& ts, const TuDesc* d_tus, uint32_t num_tus, bool beside) {
    if (ts.src_size == 0 || num_tus == 0) return nullptr;
    auto j = std::make_unique<OnceJob>(); j->h.resize(ts.src_size); j->tus.resize(num_tus);
    CUDA_CHECK(cudaMemcpy(j->h.data(), ts.d_src, ts.src_size, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(j->tus.data(), d_tus, sizeof(TuDesc) * num_tus, cudaMemcpyDeviceToHost));
    for (uint32_t i = 0; i < num_tus; i++) j->order.push_back(i);
    std::sort(j->order.begin(), j->order.end(), [&](uint32_t a, uint32_t b) { return j->tus[a].pp_off < j->tus[b].pp_off; });
    uint64_t end = 0;
    for (uint32_t oi : j->order) {
        const TuDesc& t = j->tus[oi];
        if (t.error_code != 0 || t.pp_off < end || (uint64_t)t.pp_off + t.pp_len > ts.src_size) return nullptr;
        end = (uint64_t)t.pp_off + t.pp_len; j->text.push_back(std::string_view(j->h.data() + t.pp_off, t.pp_len));
    }
    if (beside) { OnceJob* q = j.get(); j->thr = std::thread([q] { q->run(); }); } else j->run();
    return j;
}
// Waits for it; true: the text on the device is now the original one with the calls rewritten.
static bool once_finish(OnceJob& j, TokenStreamSoA& ts, TuDesc* d_tus) {
    if (j.thr.joinable()) j.thr.join();
    for (size_t oi = 0; oi < j.rep.size(); oi++) for (auto& r : j.rep[oi]) fprintf(stderr, "gpucc: onecall: input %u: %s\n", j.tus[j.order[oi]].tu_id, r.c_str());
    if (j.n == 0) return false;
    std::string out; size_t at = 0;
    for (size_t oi = 0; oi < j.order.size(); oi++) {
        TuDesc& t = j.tus[j.order[oi]]; out.append(j.h.data() + at, t.pp_off - at); at = (size_t)t.pp_off + t.pp_len;
        const uint32_t b = (uint32_t)out.size(); if (j.out[oi].empty()) out.append(j.text[oi]); else out += j.out[oi];
        t.pp_off = b; t.pp_len = (uint32_t)out.size() - b;
    }
    out.append(j.h.data() + at, j.h.size() - at);
    if (out.size() + 64u > ts.src_cap) {
        if (ts.d_src) cudaFree(ts.d_src);
        ts.src_cap = (uint32_t)out.size() + (uint32_t)(out.size() >> 3) + 65536u;
        CUDA_CHECK(cudaMalloc(&ts.d_src, ts.src_cap));
    }
    ts.src_size = (uint32_t)out.size();
    CUDA_CHECK(cudaMemcpy(ts.d_src, out.data(), out.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tus, j.tus.data(), sizeof(TuDesc) * j.tus.size(), cudaMemcpyHostToDevice));
    return true;
}

// The passes over the preprocessed text in front of the lexer, each text in, text out.
static void rewrite_pp(TokenStreamSoA& ts, TuDesc* d_tus, uint32_t num_tus) {
    if (g_gk_mode) kernel_rewrite_pp(ts, d_tus, num_tus);
    g_pp_host_valid = false;
    if (g_offload_mode) offload_rewrite_pp(ts, d_tus, num_tus);
    if (g_idle_mode) idle_rewrite_pp(ts, d_tus, num_tus);
    if (g_vectorize_mode & 1) vectorize_rewrite_pp(ts, d_tus, num_tus);   // loop vectoriser
}

// What the preprocessor found wrong in the last wave: { file of the wave or UINT32_MAX for all of them, text }
std::vector<std::pair<uint32_t, std::string>> gpu_frontend_errors() {
    std::vector<std::pair<uint32_t, std::string>> e = pp_errors();
    for (const auto* more : { &pp_errors_shared(), &pp_errors_pch() }) e.insert(e.end(), more->begin(), more->end());
    return e;
}

#include "check_run.hpp"

PpOnly& gpu_frontend_pp_only() { static PpOnly p; return p; }
static void pp_only_text(const GpuVfs& vfs, const TokenStreamSoA& ts, const TuDesc* d_tus, uint32_t n) {
    PpOnly& P = gpu_frontend_pp_only(); P.text.assign(n, "");
    std::vector<TuDesc> tus(n); std::string h(ts.src_size, '\0');
    if (n) CUDA_CHECK(cudaMemcpy(tus.data(), d_tus, sizeof(TuDesc) * n, cudaMemcpyDeviceToHost));
    if (ts.src_size) CUDA_CHECK(cudaMemcpy(&h[0], ts.d_src, ts.src_size, cudaMemcpyDeviceToHost));
    // the pieces the text was put together from: file and line of each
    GpuPpCache& C = g_pp_cache; const uint32_t nc = P.markers ? C.last_chunks : 0u; std::vector<uint32_t> off(nc + 1); std::vector<PpChunk> ch(nc); std::vector<VfsFileEntry> fe(nc ? vfs.num_files : 0); std::string paths;
    if (nc) {
        CUDA_CHECK(cudaMemcpy(off.data(), C.cout_off.ptr, sizeof(uint32_t) * (nc + 1), cudaMemcpyDeviceToHost)); CUDA_CHECK(cudaMemcpy(ch.data(), C.flat_chunks.ptr, sizeof(PpChunk) * nc, cudaMemcpyDeviceToHost));
        if (!fe.empty()) CUDA_CHECK(cudaMemcpy(fe.data(), vfs.d_files, sizeof(VfsFileEntry) * fe.size(), cudaMemcpyDeviceToHost));
        size_t pn = 0; for (const auto& f : fe) pn = std::max(pn, (size_t)f.shown_off + f.shown_len); paths.resize(pn); if (pn) CUDA_CHECK(cudaMemcpy(&paths[0], vfs.d_paths, pn, cudaMemcpyDeviceToHost));
    }
    for (uint32_t t = 0; t < n; t++) {
        const size_t b = tus[t].pp_off, e = std::min(b + tus[t].pp_len, h.size()); if (b >= e) continue;
        std::string& o = P.text[t]; size_t at = b; int32_t file = -2;
        for (size_t c = (size_t)(std::lower_bound(off.begin(), off.end(), (uint32_t)b) - off.begin()); nc && c < nc && off[c] < e; c++) {
            const PpChunk& k = ch[c]; if (k.file_id < 0 || (size_t)k.file_id >= fe.size() || k.file_id == file || off[c] < at || (k.flags & (CHK_TMPL_BLOB | CHK_TU_END)) || off[c + 1] == off[c]) continue;
            if (off[c] > b && h[off[c] - 1] != '\n') continue;      // (in the middle of a line)
            o.append(h, at, off[c] - at); at = off[c]; file = k.file_id;
            o += "# " + std::to_string(k.line_start) + " \"" + paths.substr(fe[file].shown_off, fe[file].shown_len) + "\"\n";
        }
        o.append(h, at, e - at); while (!o.empty() && o.back() == '\0') o.pop_back();
        if (!o.empty() && o.back() != '\n') o.push_back('\n');
    }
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
    g_check_errors.clear(); g_check_unknown.clear(); check_free(std::move(g_check_late));
    if (gpu_frontend_pp_only().on) { pp_only_text(vfs, ts, d_tus, num_tus); return; }
    const bool late = ts.src_size > (16u << 20) && !getenv("GPUCC_CHECK_EARLY") && !g_gk_mode && !g_offload_mode && !g_idle_mode && !(g_vectorize_mode & 1) && !gpu_frontend_ptr32().on;
    auto chk = check_start(ts, d_tus, num_tus, d_tu_pch_id, false, late);
    if (chk && !late) check_generic(*chk, ts);
    // Small pointers come first, for their edits go into the original text. The analysis runs beside the other passes: in most programs nothing
    // is taken, and what those made of the original text stands. Else they run again, on the edited text, which takes no longer than
    // if they had waited. (One after the other when one of them reports, so that nothing is reported twice.)
    std::unique_ptr<Ptr32Job> p32; g_nest_done.clear();
    // Calls made once per loop: the same way, and before small pointers. Hardly any program has one: where there is one, the others start again.
    std::unique_ptr<OnceJob> once;
    if (g_once_mode && !d_tu_pch_id) {       // the proof has to see every declaration
        const bool beside = !gpu_frontend_ptr32().none && !gpu_frontend_ptr32().report && !g_gk_mode && !g_idle_mode && !(g_offload_mode & 2) && !(g_vectorize_mode & 2) && (g_offload_mode || (g_vectorize_mode & 1));
        once = once_start(ts, d_tus, num_tus, beside);
        if (once && !beside) { once_finish(*once, ts, d_tus); once.reset(); }
    }
    if (gpu_frontend_ptr32().on) {
        const bool beside = !gpu_frontend_ptr32().none && !g_gk_mode && !g_idle_mode && !(g_offload_mode & 2) && !(g_vectorize_mode & 2) && (g_offload_mode || (g_vectorize_mode & 1));
        p32 = ptr32_start(ts, d_tus, num_tus, beside);
        if (p32 && !beside) { ptr32_finish(*p32, ts, d_tus); p32.reset(); }
        if (gpu_frontend_ptr32().none && !gpu_frontend_ptr32().taken) gpu_frontend_ptr32().none();
    }
    rewrite_pp(ts, d_tus, num_tus);
    if (once && once_finish(*once, ts, d_tus)) {
        if (p32) { p32.reset(); p32 = ptr32_start(ts, d_tus, num_tus, true); }      // (waits for the one on the old text)
        g_nest_done.clear(); rewrite_pp(ts, d_tus, num_tus);
    }
    if (p32 && ptr32_finish(*p32, ts, d_tus)) rewrite_pp(ts, d_tus, num_tus);
    if (late) g_check_late = std::move(chk); else if (chk) check_finish(std::move(chk), vfs, &ts, d_tus, d_tu_pch_id);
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
    check_free(std::move(g_check_pch)); g_check_pch_errors.clear();
    if ((g_check_pch = check_start(pch_ts, d_pch_tus, num_pchs, nullptr, true, false))) check_finish_pch(vfs, pch_ts, d_pch_tus);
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
