#pragma once
#include "common.cuh"
#include <vector>
#include <string>
#include <functional>
#include <fcntl.h>
#include <unistd.h>
#include <sys/uio.h>

// Modular compilation unit API so each GPU architecture builds independently in ~15s!

struct OutputSink {
    std::vector<std::string> paths;     // full output paths
    std::vector<std::string> rel_names; // basenames for openat() and GNU ar member names
    int dir_fd = -1;                    // >= 0 when writing into --outdir via openat()
    std::string archive_path;           // non-empty when --emit-archive <file.a> is used
};

// Fast Zero-Copy GNU `ar` archive writer via writev() (1 sequential pass, ZERO 100MB buffer copy!)
inline bool write_gnu_ar_archive(
    const std::string& path,
    const std::vector<std::string>& names,
    const std::vector<const uint8_t*>& ptrs,
    const std::vector<size_t>& sizes,
    bool append = false)
{
    int flags = O_WRONLY | O_CREAT | (append ? O_APPEND : O_TRUNC);
    int fd = ::open(path.c_str(), flags, 0644);
    if (fd < 0) {
        fprintf(stderr, "gpucc: failed to open archive %s\n", path.c_str());
        return false;
    }
    const size_t n = names.size();
    std::string ext_names;
    std::vector<size_t> ext_off(n, (size_t)-1);
    for (size_t i = 0; i < n; i++) {
        if (names[i].size() > 15) {
            ext_off[i] = ext_names.size();
            ext_names.append(names[i]);
            ext_names.append("/\n", 2);
        }
    }
    if (!ext_names.empty() && (ext_names.size() & 1)) ext_names.push_back('\n');

    // Pre-format all tiny 60-byte headers in one compact buffer (~110 KB for 1,891 files)
    std::vector<char> hdrs;
    hdrs.reserve((n + 2) * 60 + 8);
    auto push_hdr = [&](const char* nm, size_t sz) -> size_t {
        size_t off = hdrs.size();
        char hdr[96];
        snprintf(hdr, sizeof(hdr), "%-16.16s%-12d%-6d%-6d%-8o%-10llu`\n",
                 nm, 0, 0, 0, 0100644, (unsigned long long)sz);
        hdrs.insert(hdrs.end(), hdr, hdr + 60);
        return off;
    };

    size_t magic_off = 0;
    if (!append) {
        const char* mag = "!<arch>\n";
        hdrs.insert(hdrs.end(), mag, mag + 8);
    }
    size_t ext_hdr_off = (size_t)-1;
    if (!ext_names.empty()) ext_hdr_off = push_hdr("//", ext_names.size());
    std::vector<size_t> mem_hdr_off(n);
    for (size_t i = 0; i < n; i++) {
        char mname[32];
        if (ext_off[i] != (size_t)-1) snprintf(mname, sizeof(mname), "/%zu", ext_off[i]);
        else snprintf(mname, sizeof(mname), "%s/", names[i].c_str());
        mem_hdr_off[i] = push_hdr(mname, sizes[i]);
    }

    static const char nl_pad[1] = {'\n'};
    std::vector<struct iovec> iovs;
    iovs.reserve(n * 3 + 4);
    auto add_iov = [&](const void* p, size_t len) {
        if (len > 0) iovs.push_back(iovec{const_cast<void*>(p), len});
    };
    if (!append) add_iov(hdrs.data() + magic_off, 8);
    if (ext_hdr_off != (size_t)-1) {
        add_iov(hdrs.data() + ext_hdr_off, 60);
        add_iov(ext_names.data(), ext_names.size());
    }
    for (size_t i = 0; i < n; i++) {
        add_iov(hdrs.data() + mem_hdr_off[i], 60);
        add_iov(ptrs[i], sizes[i]);
        if (sizes[i] & 1) add_iov(nl_pad, 1);
    }

    size_t idx = 0;
    while (idx < iovs.size()) {
        int cnt = (int)((iovs.size() - idx > 512) ? 512 : (iovs.size() - idx));
        ssize_t w = ::writev(fd, iovs.data() + idx, cnt);
        if (w <= 0) { ::close(fd); return false; }
        size_t rem = (size_t)w;
        while (rem > 0 && idx < iovs.size()) {
            if (rem >= iovs[idx].iov_len) {
                rem -= iovs[idx].iov_len;
                idx++;
            } else {
                iovs[idx].iov_base = (uint8_t*)iovs[idx].iov_base + rem;
                iovs[idx].iov_len -= rem;
                rem = 0;
            }
        }
    }
    ::close(fd);
    return true;
}

struct CompiledObjResult {
    std::vector<uint8_t> elf_buf;
    uint8_t* pinned_buf = nullptr;   // optional caller-owned cudaMallocHost buffer!
    size_t   pinned_cap = 0;
    uint32_t total_bytes = 0;
    std::vector<uint32_t> tu_off;
    std::vector<uint32_t> tu_size;
    std::vector<uint32_t> tu_text_size;
    // Optional callbacks: start_bg_pin invoked AFTER ArchDPool cudaMallocs (zero driver-lock contention!),
    // ensure_pinned_ready invoked right before D2H to join & populate pinned_buf/pinned_cap!
    std::function<void()> start_bg_pin;
    std::function<void(uint8_t*& pinned_buf, size_t& pinned_cap)> ensure_pinned_ready;
    // Optional wave-overlapped async finalizer (runs hybrid in-process + Mini-GAS + ELF64 merge + disk/archive write!)
    std::function<bool(const OutputSink&, bool /*append_archive*/)> async_finalize_and_write;
    // Compile errors: (index of the TU in the wave, or UINT32_MAX for the whole wave; message).
    // The objects of the TUs named here are wrong and must not be kept.
    std::vector<std::pair<uint32_t, std::string>> errors;
    std::vector<std::pair<uint32_t, std::string>> warnings;   // the same, but the objects are good
};

struct GpuPchContext {
    uint32_t num_pchs      = 0;
    uint32_t pch_max_jobs  = 0;
    uint32_t max_pch_syms  = 0;
    TokenStreamSoA pch_ts{};
    void*    d_pch_envs    = nullptr; // TuEnv[num_pchs]
    void*    d_pch_raw_jobs = nullptr; // FuncJob[num_pchs * pch_max_jobs]
    uint32_t* d_pch_fcnt   = nullptr; // uint32_t[num_pchs]
    // Owned backing slabs freed by gpu_release_multi_pch
    void*    d_slab_types  = nullptr;
    void*    d_slab_fields = nullptr;
    void*    d_slab_params = nullptr;
    void*    d_slab_syms   = nullptr;
    void*    d_slab_shash  = nullptr;
    void*    d_slab_thash  = nullptr;
    void*    d_slab_rodata = nullptr;
    void*    d_slab_data   = nullptr;
    void*    d_slab_drelocs = nullptr;
    void*    d_slab_synth  = nullptr;
    void*    d_slab_csecs  = nullptr;
    void*    d_slab_cdata  = nullptr;
    void*    d_slab_asmtxt = nullptr;
    std::vector<char> h_pch_src;      // Host copy of pch_ts.d_src for rare FullGAS fallback
};

void gpu_arch_d_release_pool();
void gpu_frontend_release_cache();
// Launch an empty kernel so the runtime loads this object's device code now (see frontend.cu).
void gpu_frontend_preload();
void gpu_backend_arch_d_preload();
void gpu_frontend_invalidate_pp_cache();

// frontend.cu
void gpu_run_frontend(
    const GpuVfs& vfs,
    TuDesc* d_tus, uint32_t num_tus,
    TokenStreamSoA& ts,
    CompileProfile& prof,
    const int8_t* d_tu_pch_id = nullptr);

// -fgpu-offload (src/gpu_offload_rewrite.hpp): 0 = off, 1 = rewrite matrix-multiply nests in the
// preprocessed text before it is lexed, 2 = also report each nest on stderr. Applies to the
// gpu_run_frontend calls that follow.
void gpu_frontend_set_offload(int mode);
namespace gpucc_gk { struct Entry; }
void gpu_frontend_set_kernels(const std::vector<gpucc_gk::Entry>* entries, int mode);   // -fgpu-kernels (gpu_kernel_rewrite.hpp)

// Loop vectoriser (src/gpu_vec_rewrite.hpp, docs/vectorize.md): bit 0 = rewrite simple array loops in
// the preprocessed text into a guarded AVX2 loop plus the original, bit 1 = report each loop on
// stderr, bit 2 = floating-point reductions allowed, bit 20 = FMA contraction allowed, bit 21 = not even in those reductions, bit 3 = constant-size
// memcpy / memmove calls of 16..64 bytes become 16-byte moves, bits 4..6 = vectors per
// loop pass (1, 2 or 4; 0 = the rewriter chooses), bit 7 = the target has no FMA, bit 8 = no exchange
// of loop nests.
// Applies to the gpu_run_frontend calls that follow.
void gpu_frontend_set_vectorize(int mode);
void gpu_frontend_set_rangecut(int mode);      // gpu_range_cut.hpp: 1 edges, 2 groups, 4 choices that do not change
void gpu_frontend_set_vector_near(int mode);   // gpu_vec_rewrite.hpp: 1 reads ahead of stores, 2 restrict, 4 one vector is enough
void gpu_frontend_set_unsigned_char(bool on);   // before the first file is lexed

// Small pointers chosen by the compiler (src/ptr32_select.hpp, docs/ptr32.md). The driver asks for it when the inputs are the
// whole program (names: for the messages); the front end then edits the preprocessed text and reports
// whether anything was taken, and whether pointers into the middle of blocks were seen.
struct Ptr32Request { bool on = false, report = false; std::vector<std::string> names; bool taken = false, unit4 = false; void (*none)() = nullptr;
    bool partial = false; std::vector<std::string> may, never; std::string stop; };      // partial: one file of a program, for the link step: nothing is edited, the lists are filled (src/ptr32_select.hpp)      // none: called when nothing is taken, before anything is compiled
Ptr32Request& gpu_frontend_ptr32();
// Is the source valid C? (src/check.hpp, docs/diagnostics.md) steps: how much is checked, 0 nothing; warn: errors are only told; relax: what is only a warning
// for gcc too (gpucc_chk::Relax): everything with -std=gnu89 and its like. Errors of the last gpu_run_frontend: { file of the wave, "file:line: text" }; such a file goes on as an empty one.
struct CheckRequest { int steps = 5; bool warn = false, c23 = false; uint32_t relax = 0; };
CheckRequest& gpu_frontend_check();
const std::vector<std::pair<uint32_t, std::string>>& gpu_frontend_check_errors(const GpuVfs* vfs = nullptr, const int8_t* d_tu_pch_id = nullptr);   // vfs: wait for it, after the back end
std::string gpu_frontend_place_of(uint32_t tu, const std::string& name);      // "file:line: " of the first use of an undeclared name, or ""
// -fidle-cores (src/idle_rewrite.hpp): 0 = off, else bit 0 = let proven calls overlap on idle cores, bit 1 = report on
// stderr what was taken and why other calls were not, bit 2 = the files of this compilation are linked into one program by the same
// command (proofs may cross files), bit 3 = strict aliasing. Applies to the gpu_run_frontend calls that follow.
void gpu_frontend_set_idle(int mode);
// Calls that only read memory, once per loop (src/onecall_rewrite.hpp): 0 = off, bit 0 = on, bit 1 = report, bit 2 = as above, one program.
void gpu_frontend_set_onecall(int mode);

// Options for the objects the Arch-D back end writes: bit 0 = -fcommon (tentative definitions become
// common symbols). Applies to the gpu_run_backend_arch_d calls that follow.
void gpu_backend_set_obj_opts(int mode);
void gpu_backend_set_implicit_functions(bool on);
// -E: gpu_run_frontend stops behind the preprocessor and leaves the text of each file of the wave here (markers: `# 12 "x.h"` where the file changes)
struct PpOnly { bool on = false, markers = true; std::vector<std::string> text; };
PpOnly& gpu_frontend_pp_only();
void gpu_backend_set_visibility(uint32_t v);      // -fvisibility=: 0 default, 2 hidden, 3 protected, 4 internal

std::vector<std::pair<uint32_t, std::string>> gpu_frontend_errors();   // of the last gpu_run_frontend: missing include files, #error, limits
void gpu_run_frontend_pchs(
    const GpuVfs& vfs,
    TuDesc* d_pch_tus, uint32_t num_pchs,
    TokenStreamSoA& pch_ts,
    double& out_ms);

void gpu_pp_refresh_pch_states(
    const GpuVfs& vfs,
    const std::vector<int32_t>& synth_pch_fids,
    double& out_ms);

// arch_c.cu (Data-Parallel Frontend + Length-Sorted Function-Parallel Direct x86-64 Codegen)
void gpu_run_backend_arch_c(
    const TokenStreamSoA& ts,
    TuDesc* d_tus, uint32_t num_tus,
    CompileProfile& prof,
    CompiledObjResult& out);

// arch_ab.cu (Arch A: 1-TU-per-thread naive SIMT; Arch B: 1-TU-per-warp cooperative)
void gpu_run_backend_arch_a(
    const TokenStreamSoA& ts,
    TuDesc* d_tus, uint32_t num_tus,
    CompileProfile& prof,
    CompiledObjResult& out);

void gpu_run_backend_arch_b(
    const TokenStreamSoA& ts,
    TuDesc* d_tus, uint32_t num_tus,
    CompileProfile& prof,
    CompiledObjResult& out);

// arch_d.cu (Decoupled Multi-Kernel GPU IR Pipeline: Parse->3AC IR, GPU Opt+RegAlloc, Parallel x86 Lowering, Parallel ELF)
void gpu_build_multi_pch(
    const GpuVfs& vfs,
    const std::vector<int32_t>& synth_pch_fids,
    uint32_t compile_flags,
    GpuPchContext& out_pch,
    double& out_ms);

void gpu_release_multi_pch(GpuPchContext& pch);

void gpu_run_backend_arch_d(
    const TokenStreamSoA& ts,
    TuDesc* d_tus, uint32_t num_tus,
    CompileProfile& prof,
    CompiledObjResult& out,
    uint32_t compile_flags = 0,
    const GpuPchContext* pch = nullptr,
    const int8_t* d_tu_pch_id = nullptr);
