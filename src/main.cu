#include "link_step.hpp"
#include <set>
#include "compiler_api.hpp"
#include "host_vfs.hpp"
#include "prof.hpp"
#include "gpu_vec_ops.hpp"   // --print-vec-insns
#include "gpu_kernel_rewrite.hpp"   // -fgpu-kernels: the sidecar reader
#ifdef GPUCC_HIP
#include "rt_start_guard.hpp"   // (hip-compat/) the HSA runtime's event threads start after its initialisation
#else
struct GpuccRtStart {};
#endif
#include "target_desc.hpp"

// Debug aid for the AMD build (-DGPUCC_WARP_DBG): see hip-compat/cuda_runtime.h.
#ifdef GPUCC_WARP_DBG
#include <sys/mman.h>
#include <signal.h>
static void gpucc_warp_dbg_abort(int) {
    volatile unsigned* d = (volatile unsigned*)0x7e0000000000ull;
    char buf[200];
    int n = snprintf(buf, sizeof(buf), "[warp-dbg] hit=%x file_hash=%08x line=%u active=%08x want=%08x block=%u thread=%u\n",
                     d[0], d[1], d[2], d[3], d[4], d[5], d[6]);
    if (n > 0) { ssize_t w = write(2, buf, (size_t)n); (void)w; }
    _exit(134);
}
static void gpucc_warp_dbg_init() {
    void* p = mmap((void*)0x7e0000000000ull, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    if (p == MAP_FAILED) { fprintf(stderr, "[warp-dbg] mmap failed\n"); return; }
    memset(p, 0, 4096);
    if (cudaHostRegister(p, 4096, cudaHostRegisterDefault) != cudaSuccess) fprintf(stderr, "[warp-dbg] host register failed\n");
    signal(SIGABRT, gpucc_warp_dbg_abort);
}
#else
static inline void gpucc_warp_dbg_init() {}
#endif
#include <chrono>
#include <filesystem>
#include <fstream>
#include <unordered_map>
#include <thread>
#include <atomic>
#include <mutex>
#include <fcntl.h>
#include <unistd.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <errno.h>

static std::string resolve_builtin_inc() {
    if (const char* env_inc = getenv("GPUCC_INCLUDE_DIR")) {
        if (env_inc[0] && std::filesystem::is_directory(env_inc)) return env_inc;
    }
    char exe[4096];
    ssize_t n = ::readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (n > 0) {
        exe[n] = '\0';
        std::filesystem::path dir = std::filesystem::path(exe).parent_path();
        std::error_code ec;
        if (std::filesystem::is_directory(dir / ".." / "include", ec)) {
            return std::filesystem::weakly_canonical(dir / ".." / "include", ec).string();
        }
        if (std::filesystem::is_directory(dir / "include", ec)) {
            return (dir / "include").string();
        }
    }
    return "include";
}

// An inlining limit of the target table, packed into its 8-bit compile_flags field.
static inline uint32_t inl_tune_bits(uint32_t v, uint32_t unit, uint32_t shift) {
    uint32_t q = (v == 0u) ? 1u : (v + unit - 1u) / unit;
    return ((q > 255u) ? 255u : q) << shift;
}

// A name in a makefile
static std::string dep_quote(const std::string& s) { std::string r; for (char c : s) { if (c == ' ' || c == '#') r += '\\'; else if (c == '$') r += '$'; r += c; } return r; }
// The macros that say which instruction sets a program may use through intrinsics: those whose headers are complete (docs/intrinsics.md).
// SSE and SSE2 belong to x86-64; the others follow the target. Not in kernel mode or with -mno-sse (HostVfsBuilder). GPUCC_SSE_MACROS=0: none.
static std::vector<std::string> isa_macros() {
    const char* e = getenv("GPUCC_SSE_MACROS");
    if (e && atoi(e) == 0) return {};
    std::vector<std::string> m = {"__SSE__", "__SSE2__", "__SSE_MATH__", "__SSE2_MATH__"};
    const uint32_t isa = gpucc_target_cfg_ref().isa;
    if (isa & TGT_AVX2) m.insert(m.end(), {"__SSE3__", "__SSSE3__", "__SSE4_1__", "__SSE4_2__", "__CRC32__", "__F16C__"});
    if (isa & TGT_POPCNT) m.push_back("__POPCNT__");
    if (isa & TGT_LZCNT) m.push_back("__LZCNT__");
    if (isa & TGT_BMI1) m.push_back("__BMI__");
    if (isa & TGT_BMI2) m.push_back("__BMI2__");
    const char* av = getenv("GPUCC_AVX_MACROS");      // 0: programs do not see __AVX__, __AVX2__ and __FMA__
    if ((isa & TGT_AVX2) && !(av && atoi(av) == 0)) { m.insert(m.end(), {"__AVX__", "__AVX2__"}); if (isa & TGT_FMA) m.push_back("__FMA__"); }
    if (isa & TGT_AVX512) m.insert(m.end(), {"__AES__", "__PCLMUL__"});       // (the one target with both)
    return m;
}
static std::vector<std::string> g_temps;         // files that go at the end in any case
struct CliOpts {
    std::vector<std::string> inputs;
    std::vector<std::string> link_inputs;
    bool only_if_taken = false;    // --gpucc-only-if-taken, from the link step (docs/link-step.md): exit status 77, and no program, when small pointers take nothing
    std::vector<std::string> link_flags;
    std::vector<std::string> inc_dirs;
    std::vector<std::string> defines;
    std::vector<std::string> force_includes;
    std::string out_file;
    std::string out_dir;
    std::string emit_archive;
    std::string builtin_inc = resolve_builtin_inc();
    GpuArchMode arch = ARCH_D_IR_PIPELINE;
    uint32_t batch_size = 96;
    // GPU offload: matrix-multiply loop nests try the GPU run-time library first. A host-side source
    // rewrite in the front end (docs/gpu-offload.md); the back end never hears of it, so this is not
    // one of the compile_flags bits. On by default for hosted builds (offload_on); -fno-gpu-offload or
    // GPUCC_GPU_OFFLOAD=0 turn it off, -fgpu-offload turns it on at -O0 too.
    int gpu_offload = getenv("GPUCC_GPU_OFFLOAD") ? (getenv("GPUCC_GPU_OFFLOAD")[0] == '0' ? 0 : 1) : -1;   // -1: not given
    bool freestanding = false;     // -ffreestanding, -nostdlib, -nodefaultlibs
    bool opt_level0 = false;       // -O0
    int  opt_given = 0;            // the last -O of the command: 1 any but -O0, 2 -Os, -Oz: __OPTIMIZE__, __OPTIMIZE_SIZE__
    bool offload_report = false;   // -fgpu-offload-report
    // -fidle-cores: calls proven to write nothing outside their frame may run on idle cores (docs/idle-cores.md). A
    // host-side source rewrite too; links runtime/gpucc_idle.c. -fidle-cores-report says what was and was not taken.
    bool onecall = !(getenv("GPUCC_ONECALL") && getenv("GPUCC_ONECALL")[0] == '0'), onecall_report = false;   // calls that only read memory: once per loop (docs/aocc.md)
    bool idle_cores = false, idle_report = false, idle_linked = false;   // idle_linked: this command links what it compiles
    // -fgpu-kernels=<sidecar>: nests with a verified GPU kernel try it first (docs/llm-gpu-kernels.md).
    // Implies -fgpu-offload for the link step. -fgpu-kernels-keys lists every function with the hash
    // a sidecar entry must carry.
    std::vector<std::string> gpu_kernel_files;
    bool gpu_kernel_keys = false;
    // Loop vectoriser (docs/vectorize.md): simple array loops get an AVX2 version behind a run-time
    // guard. A host-side source rewrite like -fgpu-offload. -fvectorize / GPUCC_VECTORIZE=1 turn it on;
    // it is never applied with -mno-sse or -mcmodel=kernel, or when the target has no AVX2
    // (field avx2; GPUCC_VECTOR_ISA=<anything but avx2> clears it).
    // VECTORIZE_DEFAULT: on for hosted builds since 2026-12-31 (-fno-vectorize or GPUCC_VECTORIZE=0 turn it off).
    static constexpr bool VECTORIZE_DEFAULT = true;
    bool vectorize = getenv("GPUCC_VECTORIZE") ? getenv("GPUCC_VECTORIZE")[0] == '1' : VECTORIZE_DEFAULT;
    bool fcommon = false;   // -fcommon: tentative definitions are common symbols (the default is -fno-common, as in gcc 10+)
    bool vectorize_report = false;                                                               // -fvectorize-report
    bool ptr32_check = true;       // -fno-ptr32-check: no range test when a 32-bit pointer is stored (docs/ptr32.md)
    // Small pointers chosen by the compiler when the inputs are the whole program (docs/ptr32.md): only with
    // -fptr32 / GPUCC_PTR32=1. Off by default since 2026-12-31: random programs that look at a structure's layout found wrong choices.
    // 1 = asked for, 0 = off, -1 = not said.
    int  ptr32_auto = getenv("GPUCC_PTR32") ? (getenv("GPUCC_PTR32")[0] == '1' ? 1 : 0) : -1;
    bool ptr32_report = false;
    bool ptr32_whole = false;      // set by run_compile_and_link: these inputs are all of the program
    GpuccP32Form ptr32_form = P32_34G;   // -fptr32[=34g|10g|4g], -fno-ptr32: what the mark on a pointer means
    bool std_c23 = false;          // -std=gnu23 ...
    bool no_warnings = false;      // -w
    std::vector<std::pair<std::string, std::string>> prefix_map;      // -ffile-prefix-map=old=new, -fmacro-prefix-map=
    std::string gnuc = [] { const char* e = getenv("GPUCC_GNUC"); const std::string v = e ? e : "4.2.1"; return v == "0" ? std::string() : v; }();      // -fgnuc-version=4.2.1: the gcc whose extensions programs may count on (docs/real-projects.md); "0" or empty: none
    bool pp_only = false, pp_markers = true;      // -E, without -P
    bool deps = false, deps_only = false, dep_no_sys = false, dep_phony = false;      // -MD; -M; -MM and -MMD; -MP
    std::string dep_file, dep_link; std::vector<std::string> dep_targets, sys_dirs, as_flags;      // -MF; the program, if the same command links it; -MT and -MQ, as they go into the file; -isystem
    uint32_t visibility = 0;       // -fvisibility=: 0 default, 2 hidden, 3 protected, 4 internal
    uint32_t check_relax = 0;      // -std=gnu89, -ansi, -fpermissive, -Wno-error=...: what gcc only warns about then (CheckRequest)
    bool implicit_functions = false;   // -std=gnu89, -ansi, -fpermissive ...: calling an undeclared function is a warning
    bool short_enums = false;      // -fshort-enums
    bool strict_aliasing = true;   // -fno-strict-aliasing: no type-based facts for the optimizer (docs/facts.md)
    bool vector_fp_reassoc = getenv("GPUCC_VECTOR_FP_REASSOC") && getenv("GPUCC_VECTOR_FP_REASSOC")[0] == '1';  // -fvectorize-fp-reassoc, -ffast-math
    int  vector_unroll = getenv("GPUCC_VECTOR_UNROLL") ? atoi(getenv("GPUCC_VECTOR_UNROLL")) : 0;   // vectors per pass: 1, 2, 4; 0 = chosen per loop
    bool vector_interchange = !(getenv("GPUCC_VECTOR_INTERCHANGE") && getenv("GPUCC_VECTOR_INTERCHANGE")[0] == '0');   // exchange loop nests whose inner loop walks down a column
    bool clone = !(getenv("GPUCC_CLONE") && getenv("GPUCC_CLONE")[0] == '0');   // one copy of a static function per set of constant arguments (clone_rewrite.hpp)
    bool vector_lap = !(getenv("GPUCC_VECTOR_LAP") && getenv("GPUCC_VECTOR_LAP")[0] == '0');      // the remainder of a loop as one overlapping vector
    bool vector_ahead = !(getenv("GPUCC_VECTOR_AHEAD") && getenv("GPUCC_VECTOR_AHEAD")[0] == '0');      // `a[i] = a[i + 1]`
    bool vector_index = !(getenv("GPUCC_VECTOR_INDEX") && getenv("GPUCC_VECTOR_INDEX")[0] == '0');  // `k = i + n * j; x[k]`
    bool vector_bytes = !(getenv("GPUCC_VECTOR_BYTES") && getenv("GPUCC_VECTOR_BYTES")[0] == '0');  // counts, flags and conditions over bytes in lanes of their own size
    bool vector_scan = getenv("GPUCC_VECTOR_SCAN") && getenv("GPUCC_VECTOR_SCAN")[0] == '1';       // loops that end at an element run ahead in vectors (no gain in whole programs: off)
    bool vector_word = !(getenv("GPUCC_VECTOR_WORD") && getenv("GPUCC_VECTOR_WORD")[0] == '0');  // lanes of 16 bits where the values fit
    bool vector_outer = !(getenv("GPUCC_VECTOR_OUTER") && getenv("GPUCC_VECTOR_OUTER")[0] == '0');  // vectors over the loop around a sum
    int  rangecut = getenv("GPUCC_RANGECUT") ? atoi(getenv("GPUCC_RANGECUT")) & 7 : 7;   // questions about a counter only where the answer changes (gpu_range_cut.hpp): 1 edges, 2 groups, 4 choices that do not change
    int  vector_near = getenv("GPUCC_VECTOR_NEAR") ? atoi(getenv("GPUCC_VECTOR_NEAR")) & 127 : 127;   // 1: a loop may read ahead of its stores, 2: `restrict`, 4: one vector is enough to enter the vector loop, 8: rows through pointers, 16: a loop of its own for a step of 1, 32: tables in functions built once, 64: statements alike as one vector
    int  vector_order = getenv("GPUCC_VECTOR_ORDER") ? atoi(getenv("GPUCC_VECTOR_ORDER")) & 63 : 63;   // nests over flat matrices, rows, members (gpu_loop_order.hpp): one bit per form
    bool vector_down = !(getenv("GPUCC_VECTOR_DOWN") && getenv("GPUCC_VECTOR_DOWN")[0] == '0');     // loops that count down
    bool vector_counter = !(getenv("GPUCC_VECTOR_COUNTER") && getenv("GPUCC_VECTOR_COUNTER")[0] == '0');      // the loop counter as a value, a plain number as a condition
    bool vector_members = !(getenv("GPUCC_VECTOR_MEMBERS") && getenv("GPUCC_VECTOR_MEMBERS")[0] == '0');      // structure members in loops
    bool vector_walk = !(getenv("GPUCC_VECTOR_WALK") && getenv("GPUCC_VECTOR_WALK")[0] == '0');      // loops that step pointers as loops with subscripts
    bool vector_block = !(getenv("GPUCC_VECTOR_BLOCK") && getenv("GPUCC_VECTOR_BLOCK")[0] == '0');   // straight-line code in vectors (gpu_block_vec.hpp)
    bool vector_tight = !(getenv("GPUCC_VECTOR_TIGHT") && getenv("GPUCC_VECTOR_TIGHT")[0] == '0');   // constant trip counts: no rest loop, registers kept over the enclosing loop
    bool vector_copy = getenv("GPUCC_VECTOR_COPY") && getenv("GPUCC_VECTOR_COPY")[0] == '1';   // 16-byte moves for memcpy(d, s, 16|32|48|64): off unless asked for (no gain measured on zstd)
    bool profile = false;
    bool compile_only = false;
    bool asm_out = false;          // -S: assembly text in place of objects
    bool nostdinc = false;
    bool is_c11 = false;
    bool show_help = false;
    bool prof_instrument = false;   // -fprofile: plant counters (docs/profile.md)
    std::string prof_use;           // -fprofile-use=<file>
    bool prof_use_auto = false;     // -fprofile-use: gpucc.prof in the directory of the output
    std::string prof_dir;           // that directory, where the objects are temporary files (compile and link)
    // CPU the output is tuned for (src/target_desc.hpp). This lab build defaults to znver4: output may
    // use Zen 4 instruction sets. --target=generic, -march=x86-64 or GPUCC_TARGET=generic for portable output.
    // Consumers of the vector fields must still honour -mno-sse / -mcmodel=kernel.
    TargetDesc target = target_preset_znver4();
    bool print_target = false;
    int fp_contract = -1;           // -ffp-contract=: 1 fast, 0 off (and on: see docs/target.md), -1 not given
    bool fast_math = false, cpu_named = false, std_iso = false;   // -ffast-math; -march=znver4, -march=native or -mfma; -std=c11, -ansi and the like (not gnu11)
    // May a*b+c become one fused operation? gcc's rules; without any of these options no, so that results are those of plain x86-64.
    bool contract() const { return target.fma && !opt_level0 && (fp_contract >= 0 ? fp_contract == 1 : fast_math || (cpu_named && !std_iso)); }
    int pie = -1;                    // -fPIC, -fPIE: 1, -fno-pic, -fno-pie: 0, neither: as the system's compiler does
    uint16_t fe_off = 0;             // FeOff bits (common.cuh): GPUCC_FE_OFF, -fPIC
    std::string target_err;
    // Small-helper inlining is on by default (GPUCC_INLINE_SMALL=0 or -fno-inline-small turns it off);
    // it only takes effect in hosted builds, not with -mcmodel=kernel.
    // The limits are fields of the target table (inline_max_toks, inline_cold_toks, inline_budget,
    // inline_growth); GPUCC_INLINE_MAX_TOKS / _COLD_TOKS / _BUDGET / _GROWTH override them.
    // GPUCC_INLINE_LOOPS=1 also inlines larger bodies that contain loops.
    uint32_t compile_flags = ((getenv("GPUCC_INLINE_SMALL") && getenv("GPUCC_INLINE_SMALL")[0] == '0') ? (uint32_t)CF_NONE : (uint32_t)CF_INLINE_SMALL)
        | ((getenv("GPUCC_INLINE_LOOPS") && getenv("GPUCC_INLINE_LOOPS")[0] == '1') ? (uint32_t)CF_INLINE_LOOPS : 0u);
};

static inline std::string fast_stem(const std::string& p) {
    size_t slash = p.find_last_of('/');
    size_t start = (slash == std::string::npos) ? 0 : (slash + 1);
    size_t dot = p.find_last_of('.');
    if (dot != std::string::npos && dot > start) {
        return p.substr(start, dot - start);
    }
    return p.substr(start);
}

static const char* g_obj_ext = ".o";      // .s with -S
static inline void make_obj_names(
    const std::string& src, const std::string& out_dir,
    uint32_t idx, bool has_dup_stem,
    std::string& out_full, std::string& out_rel)
{
    std::string stem = fast_stem(src);
    if (has_dup_stem) {
        char buf[32];
        snprintf(buf, sizeof(buf), "%04u_", idx);
        out_rel = std::string(buf) + stem + g_obj_ext;
    } else {
        out_rel = stem + g_obj_ext;
    }
    if (!out_dir.empty()) {
        out_full.reserve(out_dir.size() + 1 + out_rel.size());
        out_full = out_dir;
        if (out_full.back() != '/') out_full.push_back('/');
        out_full.append(out_rel);
    } else {
        size_t slash = src.find_last_of('/');
        size_t dot = src.find_last_of('.');
        if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) {
            out_full = src.substr(0, dot) + g_obj_ext;
        } else {
            out_full = src + g_obj_ext;
        }
    }
}

// Kernel mode and freestanding code never offload, whatever the flags say.
static bool offload_on(const CliOpts& opt) {
    if (opt.freestanding || !cf_vectorize(opt.compile_flags)) return false;
    return opt.gpu_offload < 0 ? !opt.opt_level0 : opt.gpu_offload != 0;
}
// Does an object or archive on the link line contain a nest that can use the GPU? Such objects define
// the weak symbol gpucc_rt_mm_p or gpucc_rt_region_p (gpu_offload_rewrite.hpp, gpu_nest_rewrite.hpp); a look for the name is enough, since the
// answer only decides whether the run-time library is linked in.
static bool has_offload_nest(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    const std::string data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return memmem(data.data(), data.size(), "gpucc_rt_mm_p", 14) || memmem(data.data(), data.size(), "gpucc_rt_region_p", 18);
}

// Where libgpucc_idle.a lives: GPUCC_IDLE_LIBDIR, else the directory of this executable (runtime/build.sh).
static std::string idle_lib_dir() {
    if (const char* e = getenv("GPUCC_IDLE_LIBDIR")) if (e[0]) return e;
    std::error_code ec;
    return std::filesystem::path(std::filesystem::read_symlink("/proc/self/exe", ec)).parent_path().string();
}

// Where libgpucc_offload.o/.so live: GPUCC_OFFLOAD_LIBDIR, else the directory of this executable.
static std::string offload_lib_dir() {
    if (const char* e = getenv("GPUCC_OFFLOAD_LIBDIR")) if (e[0]) return e;
    char exe[4096];
    ssize_t n = ::readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (n <= 0) return ".";
    exe[n] = '\0';
    return std::filesystem::path(exe).parent_path().string();
}

// Which run-time library for 32-bit pointers do these objects and archives need (none: lib stays empty)?
// include/gpucc_ptr32.h makes every file that includes it name the form it was compiled for.
static bool ptr32_library(const std::vector<std::string>& files, std::string& lib) {
    static const char* const NAME[4] = {"gpucc_ptr32_and_fno_ptr32_files_mixed", "gpucc_ptr32_lib_34g", "gpucc_ptr32_lib_10g", "gpucc_ptr32_lib_4g"};
    std::string who[4];
    for (const auto& f : files) {
        const size_t dot = f.rfind('.');
        if (dot == std::string::npos || (f.compare(dot, std::string::npos, ".o") != 0 && f.compare(dot, std::string::npos, ".a") != 0)) continue;
        FILE* fp = fopen(f.c_str(), "rb");
        if (!fp) continue;
        std::string d; char buf[65536]; size_t n;
        while ((n = fread(buf, 1, sizeof buf, fp)) > 0) d.append(buf, n);
        fclose(fp);
        for (int k = 0; k < 4; k++)
            if (who[k].empty() && memmem(d.data(), d.size(), NAME[k], strlen(NAME[k]) + 1)) who[k] = f;
    }
    int form = 0;
    for (int k = 1; k < 4; k++) if (!who[k].empty()) {
        const int other = form ? form : who[0].empty() ? 0 : -1;
        if (other) {
            fprintf(stderr, "gpucc: error: %s and %s were compiled for different forms of 32-bit pointers (-fptr32=..., -fno-ptr32 or another compiler): "
                            "their structures do not match\n", who[other > 0 ? other : 0].c_str(), who[k].c_str());
            return false;
        }
        form = k;
    }
    if (!form) return true;
    lib = offload_lib_dir() + "/lib" + std::string(NAME[form]).replace(12, 4, "") + ".a";     // libgpucc_ptr32_34g.a
    if (access(lib.c_str(), R_OK) != 0) {
        fprintf(stderr, "gpucc: error: %s is missing (32-bit pointers need it): run runtime/build.sh\n", lib.c_str());
        return false;
    }
    return true;
}

static void print_usage(FILE* fp) {
    fprintf(fp,
        "Usage: gpucc [options] file1.c [file2.c ...] [@filelist.txt]\n"
        "\n"
        "Common options:\n"
        "  -o <file>              Output executable (or object file with -c)\n"
        "  -c                     Compile to .o object file(s) without linking\n"
        "  --outdir <dir>         Write compiled .o files into <dir>\n"
        "  --emit-archive <a.a>   Write compiled objects directly to a GNU ar archive\n"
        "  -I<dir>, -isystem <d>  Add header search path\n"
        "  -D<name[=val]>         Define preprocessor macro\n"
        "  -include <header>      Force-include header before compilation\n"
        "  -l<lib>, -L<dir>       Pass library / search path to linker\n"
        "  --profile              Print per-stage GPU pipeline timings\n"
        "  -fprofile              Count what runs: the program adds its counts to gpucc.prof in the directory of its objects\n"
        "                         ($GPUCC_PROFILE_FILE: to that file)\n"
        "  -fprofile-use[=<file>] Compile with those counts; without a name gpucc.prof in the directory of the output (docs/profile.md)\n"
        "  -fptr32                Store pointers in 4 bytes where that pays (docs/ptr32.md), when all files of the program\n"
        "                         are in one invocation. Experimental: off by default, wrong choices are still being found;\n"
        "                         -fptr32-report says what was taken and why not\n"
        "  -fno-gpu-offload       Do not let matrix multiplies and time-stepped loop nests use the GPU (docs/gpu-offload.md;\n"
        "                         on by default except at -O0 and in kernel mode; -fgpu-offload-report lists the nests)\n"
        "  -fidle-cores           Calls that write no memory may run at the same time on idle cores\n"
        "                         (docs/idle-cores.md); -fidle-cores-report lists what was taken and why not\n"
        "  -fgpu-kernels=<file>   Loop nests listed in the sidecar try their verified GPU kernel first\n"
        "                         (docs/llm-gpu-kernels.md); links the offload run-time library\n"
        "  -fno-vectorize         No AVX2 versions of simple array loops (on by default; docs/vectorize.md);\n"
        "                         -fvectorize-report lists them, -fvectorize-fp-reassoc also reorders FP sums\n"
        "  -fllm-rewrite[=<dir>]  Apply the saved, verified source rewrites of <source>.gpucc-hints; contacts\n"
        "                         no model (docs/llm-flags.md)\n"
        "  -fllm-update=<units>   Ask the configured language model for new rewrites, verify and save them\n"
        "  -h, --help             Show this help message\n"
        "\n"
        "Advanced & daemon options:\n"
        "  --arch=A|B|C|D         Select GPU backend architecture (default: D)\n"
        "  --batch-size <N>       Max translation units per GPU wave (default: 96)\n"
        "  --daemon               Run persistent GPU compiler daemon\n"
        "  --client               Compile via resident daemon (or set GPUCC_DAEMON=1)\n"
        "  --daemon-stop          Stop running daemon\n"
        "  --daemon-sock <path>   Custom Unix socket path for daemon\n"
    );
}

static bool has_suffix(const std::string& s, const char* suf) {
    size_t n = strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

// The C file with the run-time support of -fprofile (linked into instrumented programs).
static std::string resolve_prof_rt() {
    if (const char* e = getenv("GPUCC_PROF_RT")) return e;
    char exe[4096];
    ssize_t n = ::readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (n > 0) {
        exe[n] = '\0';
        std::filesystem::path dir = std::filesystem::path(exe).parent_path();
        std::error_code ec;
        for (const char* rel : {"../src/rt/gpucc_prof_rt.c", "rt/gpucc_prof_rt.c", "../share/gpucc/gpucc_prof_rt.c"})
            if (std::filesystem::exists(dir / rel, ec)) return std::filesystem::weakly_canonical(dir / rel, ec).string();
    }
    return "src/rt/gpucc_prof_rt.c";
}

// Target table of one compile (src/target_desc.hpp). Order: preset default, GPUCC_TARGET, then the
// options in command-line order (parse_cli_opts), then the single-field environment overrides.
static bool cli_target_begin(CliOpts& opt) {
    if (const char* te = getenv("GPUCC_TARGET")) {
        if (!target_parse(opt.target, te, opt.target_err)) { fprintf(stderr, "gpucc: GPUCC_TARGET: %s\n", opt.target_err.c_str()); return false; }
    }
    return true;
}
// Does the system's compiler make position-independent programs when nobody says anything? It links our objects, so its answer is ours. Asked once, then kept
// in a file beside the name, time and size of that compiler. Unknown: yes, such code fits everywhere.
static bool cc_default_pie() {
    static const bool pie = []() {
        std::string cc; struct stat st{};
        const char* path = getenv("PATH"); std::string ps = path ? path : "";
        for (size_t i = 0; i <= ps.size() && cc.empty();) {
            size_t e = ps.find(':', i); if (e == std::string::npos) e = ps.size();
            const std::string c = ps.substr(i, e - i) + "/gcc"; i = e + 1;
            if (access(c.c_str(), X_OK) == 0 && stat(c.c_str(), &st) == 0) cc = c;
        }
        if (cc.empty()) return true;
        const std::string key = cc + " " + std::to_string((long long)st.st_mtime) + " " + std::to_string((long long)st.st_size) + " ";
        const char* xd = getenv("XDG_CACHE_HOME"); const char* hm = getenv("HOME");
        const std::string dir = xd && *xd ? xd : std::string(hm ? hm : "/nonexistent") + "/.cache", file = dir + "/gpucc/default-pie";
        char b[4096];
        if (FILE* f = fopen(file.c_str(), "r")) { const size_t n = fread(b, 1, sizeof b - 1, f); fclose(f); if (std::string(b, n).compare(0, key.size(), key) == 0 && n > key.size()) return b[key.size()] != '0'; }
        FILE* p = popen("gcc -dM -E -x c /dev/null 2>/dev/null", "r"); if (!p) return true;
        std::string t; while (size_t n = fread(b, 1, sizeof b, p)) t.append(b, n);
        if (pclose(p) != 0 || t.empty()) return true;
        const bool r = t.find("__PIE__") != std::string::npos || t.find("__PIC__") != std::string::npos;
        mkdir((dir + "/gpucc").c_str(), 0777);
        const std::string tmp = file + "." + std::to_string((long long)getpid());
        if (FILE* f = fopen(tmp.c_str(), "w")) { const std::string s = key + (r ? "1" : "0"); const bool ok = fwrite(s.data(), 1, s.size(), f) == s.size(); if (fclose(f) != 0 || !ok || rename(tmp.c_str(), file.c_str()) != 0) unlink(tmp.c_str()); }
        return r;
    }();
    return pie;
}
// Is this code for a program that the linker puts at a fixed address below 2 GB (GPUCC_ABSADDR=0: never)? The same conditions as gcc's.
static bool cli_nonpie(const CliOpts& opt) {
    static const bool off = getenv("GPUCC_ABSADDR") && atoi(getenv("GPUCC_ABSADDR")) == 0;
    if (off || (opt.compile_flags & CF_KERNEL_MODEL) || (opt.fe_off & FE_PIC) || opt.pie == 1) return false;
    for (const auto& f : opt.link_flags) if (f == "-shared" || f == "-pie" || f == "-static-pie") return false;
    return opt.pie == 0 || !cc_default_pie();
}
// After the options: makes the table the one every stage reads, and derives what travels packed.
static void cli_target_finish(CliOpts& opt) {
    TargetDesc& t = opt.target;
    target_apply_env(t);
    opt.compile_flags &= ~((7u << CF_INL_GROWTH_SHIFT) | (255u << CF_INL_COLD_SHIFT) | (255u << CF_INL_MAXTOK_SHIFT) | (255u << CF_INL_BUDGET_SHIFT));
    opt.compile_flags |= ((t.inline_growth < 1u ? 1u : t.inline_growth > 7u ? 7u : t.inline_growth) << CF_INL_GROWTH_SHIFT)
        | inl_tune_bits(t.inline_cold_toks, 8u, CF_INL_COLD_SHIFT)
        | inl_tune_bits(t.inline_max_toks, 32u, CF_INL_MAXTOK_SHIFT) | inl_tune_bits(t.inline_budget, 256u, CF_INL_BUDGET_SHIFT);
    gpucc_target() = t;
    gpucc_target_cfg_ref() = target_cfg(t, cf_target_ext(opt.compile_flags));
    if (const char* e = getenv("GPUCC_FE_OFF")) opt.fe_off |= (uint16_t)strtoul(e, nullptr, 0);
    opt.fe_off = (uint16_t)((opt.fe_off & ~FE_NONPIE) | (cli_nonpie(opt) ? FE_NONPIE : 0));
    gpucc_target_cfg_ref().fe_off = opt.fe_off;
    if (opt.contract() && cf_target_ext(opt.compile_flags)) gpucc_target_cfg_ref().isa |= TGT_FP_CONTRACT;
}

static bool parse_cli_opts(int argc, char** argv, CliOpts& opt) {
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") { opt.show_help = true; return false; }
        // What configure scripts ask for. (The name of gcc as in icc's answer: which compiler's language and options this one takes.)
        if (a == "--version" || a == "-V" || (a == "-v" && argc == 2)) { printf("gpucc version 1.0 (gcc version 13.3.0 compatibility)\nTarget: x86_64-pc-linux-gnu\n"); fflush(stdout); _exit(0); }
        if (a == "-dumpversion" || a == "-dumpfullversion") { puts("13.3.0"); fflush(stdout); _exit(0); }
        if (a == "-dumpmachine") { puts("x86_64-pc-linux-gnu"); fflush(stdout); _exit(0); }
        if (a == "--print-prof-rt") { printf("%s\n", resolve_prof_rt().c_str()); exit(0); }
        if (a == "-fprofile") { opt.prof_instrument = true; continue; }
        if (a == "-fprofile-use") { opt.prof_use_auto = true; opt.prof_use.clear(); continue; }
        if (a.rfind("-fprofile-use=", 0) == 0) {
            opt.prof_use = a.substr(14); opt.prof_use_auto = opt.prof_use.empty();
            if (std::filesystem::is_directory(opt.prof_use)) opt.prof_use += "/gpucc.prof";
            continue;
        }
        if (a == "--print-target") { opt.print_target = true; continue; }
        if (a.rfind("--target=", 0) == 0) {   // our own syntax, strict: preset and/or field=value list
            if (!target_parse(opt.target, a.substr(9), opt.target_err)) return false;
            continue;
        }
        if (a.rfind("-march=", 0) == 0 || a.rfind("-mtune=", 0) == 0) {
            // gcc spellings. -march=znver4|native: instruction sets and tuning. -mtune=: tuning only,
            // the instruction sets stay as they were. CPU names we have no table for are ignored.
            const std::string cpu = a.substr(7);
            if (cpu == "znver4" || cpu == "native" || cpu == "x86-64" || cpu == "generic") {
                const TargetDesc old = opt.target; std::string e;
                target_parse(opt.target, cpu, e);
                if (a[2] == 'a') opt.cpu_named = true;
                if (a[2] == 't') {
#define X(n) opt.target.n = old.n;
                    X(bmi1) X(bmi2) X(lzcnt) X(popcnt) X(movbe) X(adx) X(avx2) X(fma) X(avx512) X(sha) X(vaes) X(gfni)
                    X(vec_regs) X(mask_regs) X(vector_bits)
#undef X
                }
            }
            continue;
        }
        if (a == "-mfma") { opt.target.fma = 1; opt.cpu_named = true; continue; }
        if (a == "-mno-avx" || a == "-mno-avx2") { opt.target.avx2 = 0; opt.target.fma = 0; opt.target.avx512 = 0; continue; }
        if (a == "-mno-fma") { opt.target.fma = 0; continue; }
        if (a.rfind("-ffp-contract=", 0) == 0) { opt.fp_contract = a == "-ffp-contract=fast"; continue; }
        if (a == "-ffast-math") opt.fast_math = true;       // (and more below)
        if (a == "-fno-fast-math" || a == "-fno-associative-math") { opt.vector_fp_reassoc = false; if (a[5] == 'f') opt.fast_math = false; continue; }
        if (a.rfind("-std=", 0) == 0) opt.std_iso = a[5] != 'g';
        if (a == "-ansi") opt.std_iso = true;
        if (a == "--client" || a == "--daemon" || a == "--daemon-stop") continue;
        if (a == "--daemon-sock" && i + 1 < argc) { i++; continue; }
        if (a == "-c") { opt.compile_only = true; }
        else if (a == "-S") { opt.compile_only = opt.asm_out = true; }
        else if (a == "-nostdinc") { opt.nostdinc = true; }
        else if (a == "-o" && i + 1 < argc) { opt.out_file = argv[++i]; }
        else if (a == "--outdir" && i + 1 < argc) { opt.out_dir = argv[++i]; }
        else if (a == "--emit-archive" && i + 1 < argc) { opt.emit_archive = argv[++i]; }
        else if (a == "--batch-size" && i + 1 < argc) { opt.batch_size = (uint32_t)atoi(argv[++i]); if (opt.batch_size < 1) opt.batch_size = 1; }
        else if (a == "--profile") { opt.profile = true; }
        else if (a == "--arch=A" || a == "--arch=a") { opt.arch = ARCH_A_TU_THREAD; }
        else if (a == "--arch=B" || a == "--arch=b") { opt.arch = ARCH_B_TU_WARP; }
        else if (a == "--arch=C" || a == "--arch=c") { opt.arch = ARCH_C_FUNC_DIRECT; }
        else if (a == "--arch=D" || a == "--arch=d") { opt.arch = ARCH_D_IR_PIPELINE; }
        else if (a == "-I" && i + 1 < argc) { opt.inc_dirs.push_back(argv[++i]); }
        else if (a.rfind("-I", 0) == 0) { opt.inc_dirs.push_back(a.substr(2)); }
        else if (a == "-isystem" && i + 1 < argc) { opt.sys_dirs.push_back(argv[i + 1]); opt.inc_dirs.push_back(argv[++i]); }
        else if (a == "-D" && i + 1 < argc) { opt.defines.push_back(argv[++i]); }
        else if (a.rfind("-D", 0) == 0) { opt.defines.push_back(a.substr(2)); }
        else if (a == "-U" && i + 1 < argc) { opt.defines.push_back(std::string("#undef ") + argv[++i]); }
        else if (a.rfind("-U", 0) == 0 && a.size() > 2) { opt.defines.push_back("#undef " + a.substr(2)); }
        else if ((a == "-include" || a == "-imacros") && i + 1 < argc) { opt.force_includes.push_back(argv[++i]); }
        else if (a == "-mcmodel=kernel") { opt.compile_flags |= CF_KERNEL_MODEL; }
        else if (a == "-fPIC" || a == "-fpic") { opt.pie = 1; opt.fe_off |= FE_NO_EXTERN_INLINE | FE_PIC; }
        else if (a == "-fPIE" || a == "-fpie" || a == "-fno-PIE" || a == "-fno-pie") {
            opt.pie = a == "-fPIE" || a == "-fpie";
            opt.fe_off &= (uint16_t)~(FE_NO_EXTERN_INLINE | FE_PIC); }
        else if (a.rfind("-fvisibility=", 0) == 0) {
            const std::string v = a.substr(13);
            if (v != "default" && v != "hidden" && v != "protected" && v != "internal") { fprintf(stderr, "gpucc: error: unknown visibility '%s'\n", v.c_str()); return false; }
            opt.visibility = v == "hidden" ? 2u : v == "protected" ? 3u : v == "internal" ? 4u : 0u;
        }
        else if (a == "-fwrapv" || a == "-fno-strict-overflow") { opt.fe_off |= FE_NO_WIDE_INDEX; }
        else if (a == "-fno-wrapv" || a == "-fstrict-overflow") { opt.fe_off &= (uint16_t)~FE_NO_WIDE_INDEX; }
        else if (a == "-fno-optimize-sibling-calls") { opt.fe_off |= FE_NO_TAIL_LOOP; }
        else if (a == "-foptimize-sibling-calls") { opt.fe_off &= (uint16_t)~FE_NO_TAIL_LOOP; }
        else if (a == "-frounding-math") { opt.fe_off |= FE_NO_FP_FOLD; }
        else if (a == "-fno-rounding-math") { opt.fe_off &= (uint16_t)~FE_NO_FP_FOLD; }
        else if (a == "-fno-PIC" || a == "-fno-pic") { opt.pie = 0; opt.fe_off &= (uint16_t)~(FE_NO_EXTERN_INLINE | FE_PIC); }
        else if (a == "-mno-sse" || a == "-mno-sse2") { opt.compile_flags |= CF_NO_SSE; }
        else if (a == "-funsigned-char") { opt.compile_flags |= CF_UNSIGNED_CHAR; }
        else if (a == "-fcommon") { opt.fcommon = true; }
        else if (a == "-fno-common") { opt.fcommon = false; }
        else if (a == "-fsigned-char") { opt.compile_flags &= ~CF_UNSIGNED_CHAR; }
        else if (a == "-finline-small") { opt.compile_flags |= CF_INLINE_SMALL; }
        else if (a == "-fno-inline-small") { opt.compile_flags &= ~CF_INLINE_SMALL; }
        else if (a == "-fptr32") { opt.ptr32_auto = 1; opt.ptr32_form = P32_34G; }
        else if (a == "--gpucc-only-if-taken") { opt.only_if_taken = true; opt.ptr32_auto = 1; }
        else if (a == "-fptr32-report") { opt.ptr32_report = true; if (opt.ptr32_auto < 0) opt.ptr32_auto = 1; }
        else if (a == "-fptr32=34g") { opt.ptr32_form = P32_34G; }
        else if (a == "-fptr32=10g") { opt.ptr32_form = P32_10G; }
        else if (a == "-fptr32=4g") { opt.ptr32_form = P32_4G; }
        else if (a == "-fno-ptr32") { opt.ptr32_form = P32_OFF; opt.ptr32_auto = 0; }
        else if (a == "-fno-ptr32-check") { opt.ptr32_check = false; }
        else if (a == "-fptr32-check") { opt.ptr32_check = true; }
        else if (a == "-fgpu-offload") { opt.gpu_offload = 1; }
        else if (a == "-ffreestanding" || a == "-nostdlib" || a == "-nodefaultlibs") { opt.freestanding = true; }
        else if (a.rfind("-O", 0) == 0) { opt.opt_level0 = a == "-O0"; opt.opt_given = opt.opt_level0 ? 0 : a == "-Os" || a == "-Oz" ? 2 : 1; }
        else if (a == "-fgpu-offload-report") { opt.offload_report = true; }      // (changes nothing in the program)
        else if (a == "-fno-gpu-offload") { opt.gpu_offload = 0; }
        else if (a == "-fonecall") { opt.onecall = true; }
        else if (a == "-fno-onecall") { opt.onecall = false; }
        else if (a == "-fonecall-report") { opt.onecall = opt.onecall_report = true; }
        else if (a == "-fidle-cores") { opt.idle_cores = true; }
        else if (a == "-fidle-cores-report") { opt.idle_cores = true; opt.idle_report = true; }
        else if (a == "-fno-idle-cores") { opt.idle_cores = opt.idle_report = false; }
        else if (a == "-fshort-enums" || a == "-fno-short-enums") { opt.short_enums = a == "-fshort-enums"; }
        else if (a == "-fno-strict-aliasing") { opt.strict_aliasing = false; }
        else if (a == "-fstrict-aliasing") { opt.strict_aliasing = true; }
        else if (a.rfind("-fgpu-kernels=", 0) == 0) { opt.gpu_kernel_files.push_back(a.substr(14)); }
        else if (a == "-fgpu-kernels-keys") { opt.gpu_kernel_keys = true; }
        else if (a == "-fvectorize" || a == "-ftree-vectorize") { opt.vectorize = true; }
        else if (a == "-fvectorize-report") { opt.vectorize = true; opt.vectorize_report = true; }
        else if (a == "-fno-vectorize" || a == "-fno-tree-vectorize") { opt.vectorize = false; }
        else if (a == "-fvectorize-fp-reassoc" || a == "-ffast-math" || a == "-fassociative-math") { opt.vector_fp_reassoc = true; }
        else if (a == "--print-vec-insns") {   // the numbers `__builtin_gpucc_vec` takes, as #defines (for tests)
            for (uint32_t k = 0; k < VI_COUNT; k++) printf("#define VI_%s %u\n", vec_insn_name(k), k);
            printf("#define VI_BCAST %u\n#define VI_OUT %u\n#define VI_ISREG %u\n", (unsigned)VI_BCAST, (unsigned)VI_OUT, (unsigned)VI_ISREG);
            static const char* const vk[] = {"F32", "F64", "I8", "U8", "I16", "U16", "I32", "U32", "I64", "U64"};
            for (uint32_t k = 0; k < 10; k++) printf("#define VK_%s %u\n", vk[k], k);
            exit(0);
        }
        else if (a == "-std=gnu89" || a == "-std=c89" || a == "-std=gnu90" || a == "-std=c90" || a == "-std=iso9899:1990" || a == "-std=iso9899:199409" || a == "-ansi" ||
                 a == "-fpermissive" || a == "-Wno-error=implicit-function-declaration" || a == "-Wno-implicit-function-declaration") {
            opt.implicit_functions = true; if (a[1] != 'W') opt.check_relax = 15;
        }
        else if (a == "-std=gnu23" || a == "-std=c23" || a == "-std=gnu2x" || a == "-std=c2x") opt.std_c23 = true;
        else if (a == "-w") opt.no_warnings = true;
        else if (a == "-Wno-implicit-int" || a == "-Wno-error=implicit-int") opt.check_relax |= 1;
        else if (a == "-Wno-int-conversion" || a == "-Wno-error=int-conversion") opt.check_relax |= 2;
        else if (a == "-Wno-incompatible-pointer-types" || a == "-Wno-error=incompatible-pointer-types") opt.check_relax |= 4;
        else if (a == "-Wno-return-mismatch" || a == "-Wno-error=return-mismatch") opt.check_relax |= 8;
        else if (a == "-std=gnu11" || a == "-std=c11" || a == "-std=gnu17" || a == "-std=c17") { opt.is_c11 = true; }
        else if ((a == "-soname" || a == "-Wl,-soname") && i + 1 < argc) { const std::string n = argv[++i]; opt.link_flags.push_back("-Wl,-soname," + (n.rfind("-Wl,", 0) == 0 ? n.substr(4) : n)); }
        else if ((a == "-l" || a == "-L") && i + 1 < argc) { opt.link_flags.push_back(a + argv[++i]); }
        else if (a.rfind("-l", 0) == 0 || a.rfind("-L", 0) == 0 || a.rfind("-Wl,", 0) == 0 ||
                 a == "-pthread" || a == "-static" || a == "-shared" || a == "-rdynamic" || a == "-pie" || a == "-no-pie" || a == "-static-pie") {
            opt.link_flags.push_back(a);
        }
        else if (a.rfind("-ffile-prefix-map=", 0) == 0 || a.rfind("-fmacro-prefix-map=", 0) == 0) { const size_t e = a.find('='), q = a.find('=', e + 1); if (q != std::string::npos) opt.prefix_map.push_back({a.substr(e + 1, q - e - 1), a.substr(q + 1)}); }
        else if (a.rfind("-fgnuc-version=", 0) == 0) { opt.gnuc = a.substr(15); if (opt.gnuc == "0") opt.gnuc.clear(); }
        else if (a == "-E") { opt.pp_only = true; }
        else if (a == "-P") { opt.pp_markers = false; }
        else if (a == "-") { opt.inputs.push_back("-"); }
        else if (a == "-M" || a == "-MM") { opt.deps_only = true; opt.dep_no_sys = a == "-MM"; }
        else if (a == "-MD" || a == "-MMD") { opt.deps = true; opt.dep_no_sys = a == "-MMD"; }
        else if (a == "-MP") { opt.dep_phony = true; }
        else if (a == "-MG") { }
        else if (a.rfind("-MF", 0) == 0 && (a.size() > 3 || i + 1 < argc)) { opt.dep_file = a.size() > 3 ? a.substr(3) : argv[++i]; }
        else if ((a.rfind("-MT", 0) == 0 || a.rfind("-MQ", 0) == 0) && (a.size() > 3 || i + 1 < argc)) { const std::string t = a.size() > 3 ? a.substr(3) : argv[++i]; opt.dep_targets.push_back(a[2] == 'Q' ? dep_quote(t) : t); }
        else if (a.rfind("-Wp,", 0) == 0) {        // to the preprocessor: -Wp,-MMD,file -Wp,-MT,target -Wp,-DX=1
            std::vector<std::string> w; std::stringstream ss(a.substr(4)); for (std::string x; std::getline(ss, x, ',');) w.push_back(x);
            for (size_t k = 0; k < w.size(); k++) {
                if (w[k] == "-MD" || w[k] == "-MMD") { opt.deps = true; opt.dep_no_sys = w[k] == "-MMD"; if (k + 1 < w.size()) opt.dep_file = w[++k]; }
                else if (w[k] == "-MP") opt.dep_phony = true;
                else if ((w[k] == "-MT" || w[k] == "-MQ") && k + 1 < w.size()) { opt.dep_targets.push_back(w[k] == "-MQ" ? dep_quote(w[k + 1]) : w[k + 1]); k++; }
                else if (w[k].rfind("-D", 0) == 0 && w[k].size() > 2) opt.defines.push_back(w[k].substr(2));
                else if (w[k].rfind("-I", 0) == 0 && w[k].size() > 2) opt.inc_dirs.push_back(w[k].substr(2));
            }
        }
        else if (a.rfind("-Wa,", 0) == 0) { std::stringstream ss(a.substr(4)); for (std::string x; std::getline(ss, x, ',');) opt.as_flags.push_back(x); }
        else if (a == "-x" && i + 1 < argc) { i++; }
        else if (a.size() > 1 && a[0] == '@') {
            std::ifstream ifs(a.substr(1));
            std::string line;
            while (std::getline(ifs, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) line.pop_back();
                if (!line.empty()) opt.inputs.push_back(line);
            }
        } else if (a[0] == '-') {
            // Accept standard GCC/Clang flags cleanly
        } else if (!has_suffix(a, ".c") && !has_suffix(a, ".i") && !has_suffix(a, ".h") && !has_suffix(a, ".s") && !has_suffix(a, ".S") && a.rfind('.') != std::string::npos && a.rfind('.') > (a.rfind('/') == std::string::npos ? 0 : a.rfind('/'))) {
            // .o, .a, .so, .lo, .so.1.2, ...: as gcc does, what is no source is the linker's
            opt.link_inputs.push_back(a);
        } else {
            opt.inputs.push_back(a);
        }
    }
    // __OPTIMIZE__ with -O, where the command asks for _FORTIFY_SOURCE, which does nothing without it. Not always: the definitions that
    // glibc then gives to put in line (tolower, bsearch, atoi, getc_unlocked) gain nothing over 174 programs (docs/real-projects.md).
    bool fort = false; for (const auto& d : opt.defines) fort |= d.compare(0, 15, "_FORTIFY_SOURCE") == 0 && d != "_FORTIFY_SOURCE=0";
    if (fort && opt.opt_given && !opt.gnuc.empty() && cf_hosted(opt.compile_flags)) {
        if (opt.opt_given == 2) opt.defines.insert(opt.defines.begin(), "__OPTIMIZE_SIZE__=1");
        opt.defines.insert(opt.defines.begin(), "__OPTIMIZE__=1");
    }
    if (opt.ptr32_form != P32_34G)      // include/gpucc_ptr32.h asks for these
        opt.defines.push_back(opt.ptr32_form == P32_OFF ? "__GPUCC_NO_PTR32__=1" : opt.ptr32_form == P32_4G ? "__GPUCC_PTR32_4G__=1" : "__GPUCC_PTR32_10G__=1");
    if (opt.pp_only || opt.deps_only) {      // any text can be preprocessed
        for (const auto& x : opt.link_inputs) if (!has_suffix(x, ".o") && !has_suffix(x, ".a") && x.find(".so") == std::string::npos) opt.inputs.push_back(x);
        opt.link_inputs.clear();
    }
    for (auto& x : opt.inputs) if (x == "-" && !opt.show_help) {       // standard input: a file of its own, its #include "x" looked for from here
        static std::string tmp; if (tmp.empty()) {
            char n[] = "/tmp/gpucc_stdin_XXXXXX.c"; const int fd = mkstemps(n, 2); if (fd < 0) return false;
            char b[65536]; for (ssize_t k; (k = read(0, b, sizeof b)) > 0;) if (write(fd, b, (size_t)k) != k) break;
            close(fd); tmp = n; g_temps.push_back(tmp); opt.inc_dirs.insert(opt.inc_dirs.begin(), "."); static const pid_t own = getpid(); atexit([] { if (getpid() == own) unlink(tmp.c_str()); });
        }
        x = tmp;
    }
    // Objects alone are linked (the last step of most makefiles); nothing is compiled then.
    return !opt.inputs.empty() || (!opt.link_inputs.empty() && !opt.show_help && !opt.print_target && !opt.compile_only && opt.out_dir.empty() && opt.emit_archive.empty() && !has_suffix(opt.out_file, ".o"));
}

// ============================================================
// Persistent GPU + Host State for Resident Daemon Mode
// ============================================================
struct DaemonState {
    DaemonVfsCache    vfs_cache;
    PersistentVfsSlab vfs_slab;
    DaemonVfsSnapshot vfs_snap;
    GpuPchContext     cached_pch;
    uint64_t          cached_pch_sig_lo = 0;
    uint64_t          cached_pch_sig_hi = 0;
    bool              cached_pch_valid = false;
    TokenStreamSoA    ts{};
    TuDesc*           d_tus = nullptr;
    size_t            d_tus_cap = 0;
    int8_t*           d_tu_pch_id = nullptr;
    size_t            d_pch_id_cap = 0;
    uint8_t*          h_pinned[2] = {nullptr, nullptr};
    size_t            h_pinned_cap = 0;
    size_t            last_big_tus = 0;

    void invalidate_vram_caches() {
        vfs_snap.invalidate();
        if (cached_pch_valid) {
            gpu_release_multi_pch(cached_pch);
            cached_pch_valid = false;
            cached_pch_sig_lo = 0;
            cached_pch_sig_hi = 0;
        }
    }

    void init_once() {
        { GpuccRtStart rt_start; cudaFree(0); }
        gpucc_warp_dbg_init();
        CUDA_CHECK(cudaDeviceSetLimit(cudaLimitStackSize, gpucc_stack_bytes()));
        (void)gpu_dev_info();
        bool high_vram = (gpu_dev_info().vram_bytes >= (20ULL << 30));
        h_pinned_cap = high_vram ? (160ULL * 1024 * 1024) : (64ULL * 1024 * 1024);
        CUDA_CHECK(cudaMallocHost(&h_pinned[0], h_pinned_cap));
        CUDA_CHECK(cudaMallocHost(&h_pinned[1], h_pinned_cap));
        // Pre-allocate pinned host upload buffer (64MB) for 24 GB/s VFS H2D!
        vfs_cache.ensure_pinned_upload(64ULL * 1024 * 1024);
        // Pre-warm host VFS thread pool
        global_vfs_pool().parallel_for(16, [](size_t){}, 1);
    }

    void release_big_gpu_pools_if_low_vram(size_t num_tus) {
        if (num_tus < 256 && last_big_tus < 256) return;
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return;
        // Keep VRAM pools 100% hot across repeated runs of the same project!
        // Only release pools if switching between different giant projects (or critically low VRAM < 512 MiB).
        bool same_giant = (num_tus >= 256 && num_tus == last_big_tus);
        bool switching_giant = (num_tus >= 256 && last_big_tus >= 256 && num_tus != last_big_tus && free_b < (12ULL << 30));
        bool critical_low = (!same_giant && num_tus >= 256 && free_b < (4ULL << 30)) ||
                            (!same_giant && free_b < (512ULL << 20)) ||
                            (free_b < (64ULL << 20));
        if (switching_giant || critical_low) {
            if (ts.d_src) cudaFree(ts.d_src);
            if (ts.d_kind) {
                cudaFree(ts.d_kind); cudaFree(ts.d_off); cudaFree(ts.d_len); cudaFree(ts.d_val);
                cudaFree(ts.d_flags); cudaFree(ts.d_match); cudaFree(ts.d_depth);
                if (ts.d_line) cudaFree(ts.d_line);
            }
            ts = {}; // zero ALL pointers cleanly (never double-cudaFree!)
            invalidate_vram_caches();
            gpu_arch_d_release_pool();
            gpu_frontend_release_cache();
        }
        if (num_tus >= 256) last_big_tus = num_tus;
    }

    TuDesc* ensure_d_tus(size_t n) {
        if (n > d_tus_cap) {
            if (d_tus) CUDA_CHECK(cudaFree(d_tus));
            CUDA_CHECK(cudaMalloc(&d_tus, sizeof(TuDesc) * n));
            d_tus_cap = n;
        }
        return d_tus;
    }

    int8_t* ensure_d_pch_id(size_t n) {
        if (n > d_pch_id_cap) {
            if (d_tu_pch_id) CUDA_CHECK(cudaFree(d_tu_pch_id));
            CUDA_CHECK(cudaMalloc(&d_tu_pch_id, n));
            d_pch_id_cap = n;
        }
        return d_tu_pch_id;
    }
};

struct WriteJob {
    const uint8_t* base_ptr = nullptr;
    std::vector<uint8_t> fallback_buf;
    std::vector<uint32_t> tu_off;
    std::vector<uint32_t> tu_size;
    OutputSink sink;
    bool append_archive = false;
    bool precreated = false;
};

// ---- a GPU call that fails for good: no object, and never an error that nobody looks at ----
#ifdef GPUCC_HIP
// `kernel<<<...>>>(...)` returns nothing: the stub that the compiler writes for it drops what hipLaunchKernel says, and a
// kernel that was never started left the compile with the data of the stage before. So every launch of the program, those
// inside hipCUB too, comes through here (build-hip.sh links with --wrap=hipLaunchKernel).
extern "C" hipError_t __real_hipLaunchKernel(const void* f, dim3 grid, dim3 block, void** args, size_t shared, hipStream_t stream);
extern "C" hipError_t __wrap_hipLaunchKernel(const void* f, dim3 grid, dim3 block, void** args, size_t shared, hipStream_t stream) {
    static GpuccTestFail test("GPUCC_TEST_FAIL_LAUNCH");
    auto launch = [&]() { return test.now() ? hipErrorOutOfMemory : __real_hipLaunchKernel(f, grid, block, args, shared, stream); };
    CUDA_CHECK(launch());
    return hipSuccess;
}
#endif
static std::vector<std::string> g_doomed;        // the objects of the command that runs, and its directory for them
static std::string g_doomed_dir;
static std::atomic<bool> g_gave_up{false};
static void remove_doomed() {                    // (also from a signal handler: nothing but system calls)
    g_gave_up = true;
    for (const auto& p : g_doomed) { struct stat sb; if (::lstat(p.c_str(), &sb) == 0 && S_ISREG(sb.st_mode)) ::unlink(p.c_str()); }
    for (const auto& p : g_temps) ::unlink(p.c_str());
    if (!g_doomed_dir.empty()) ::rmdir(g_doomed_dir.c_str());
}
// The run-time itself ends the process by abort() when a kernel that it had accepted fails later (no memory for its
// stacks, for example).
static void abort_without_objects(int sig) { remove_doomed(); signal(sig, SIG_DFL); raise(sig); }

static void write_all_parallel(const WriteJob& j, bool& err) {
    if (!j.sink.archive_path.empty()) {
        size_t n = j.tu_off.size();
        std::vector<const uint8_t*> ptrs(n);
        std::vector<size_t> sizes(n);
        for (size_t i = 0; i < n; i++) {
            ptrs[i] = j.base_ptr + j.tu_off[i];
            sizes[i] = j.tu_size[i];
        }
        if (!write_gnu_ar_archive(j.sink.archive_path, j.sink.rel_names, ptrs, sizes, j.append_archive)) {
            err = true;
        }
        return;
    }

    const bool fast_notrunc = (j.precreated && j.sink.dir_fd >= 0);
    auto write_one = [&](size_t i) -> bool {
        if (g_gave_up) return false;
        int fd = -1;
        if (fast_notrunc && i < j.sink.rel_names.size()) {
            fd = ::openat(j.sink.dir_fd, j.sink.rel_names[i].c_str(), O_WRONLY, 0644);
        }
        if (fd < 0) {
            fd = (j.sink.dir_fd >= 0 && i < j.sink.rel_names.size())
                     ? ::openat(j.sink.dir_fd, j.sink.rel_names[i].c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644)
                     : ::open(j.sink.paths[i].c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        }
        if (fd < 0) { fprintf(stderr, "gpucc: failed to write %s\n", j.sink.paths[i].c_str()); return false; }
        const uint8_t* p = j.base_ptr + j.tu_off[i];
        size_t sz = j.tu_size[i], done = 0;
        while (done < sz) {
            ssize_t w = ::write(fd, p + done, sz - done);
            if (w <= 0) { ::close(fd); return false; }
            done += (size_t)w;
        }
        ::close(fd);
        return true;
    };
    size_t n = j.sink.paths.size();
    if (n <= 2) {
        for (size_t i = 0; i < n; i++) if (!write_one(i)) { err = true; return; }
        return;
    }
    if (fast_notrunc || n < 64) {
        // Pre-created 0-byte files have ZERO O_CREAT/O_TRUNC inode lock contention ->
        // scale cleanly across all 16 pre-warmed threads in global_vfs_pool() (130ms -> ~14ms on 1,891 files!)
        std::atomic<bool> ok{true};
        global_vfs_pool().parallel_for(n, [&](size_t i) {
            if (!write_one(i)) ok.store(false, std::memory_order_relaxed);
        }, 2);
        if (!ok.load()) err = true;
        return;
    }
    // Un-precreated fallback: 4-6 threads avoids directory inode lock contention on overlayfs/ext4
    unsigned nthr = std::thread::hardware_concurrency();
    if (nthr > 6) nthr = 6;
    if (nthr < 2) nthr = 2;
    if (nthr > n) nthr = (unsigned)n;
    std::atomic<size_t> next_i{0};
    std::atomic<bool> ok{true};
    std::vector<std::thread> ths;
    ths.reserve(nthr);
    for (unsigned t = 0; t < nthr; t++) {
        ths.emplace_back([&]() {
            while (true) {
                size_t i = next_i.fetch_add(1, std::memory_order_relaxed);
                if (i >= n) break;
                if (!write_one(i)) ok = false;
            }
        });
    }
    for (auto& th : ths) th.join();
    if (!ok.load()) err = true;
}

// ============================================================
// Core Compilation Driver (works identically in Cold-Start AND Daemon Mode!)
// ============================================================
// Start-up guard for a defect of the ROCm run-time (docs/amd-toolchain.md, "The run-time can fail
// while it starts"): about once in several hundred processes the run-time's event thread goes wrong
// when it starts. The process then dies with SIGSEGV, or dies in abort() on an exception thrown in
// that thread, or the thread spins for ever and GPU work never completes. Nothing has been written
// at that point, so the process starts itself again, once, and says so on stderr.
//  - Signals: SIGSEGV and SIGABRT are guarded while the run-time starts (until the first calls into
//    it and a small canary operation have returned).
//  - Time: the start and the first front-end pass over the input (the first GPU work that has to
//    complete; no output exists before it has) must finish within GPUCC_RT_START_MAX_S.
// After that, and in the second start, crashes and hangs are left alone.
//   GPUCC_RT_RESTART=0         guard off
//   GPUCC_RT_START_MAX_S=<s>   the time limit (default 20; 0 = none)
//   GPUCC_TEST_RT_CRASH=<ms>   test: SIGSEGV in another thread that many ms into the start
//   GPUCC_TEST_RT_HANG=1       test: the start never finishes
static char** g_rt_argv = nullptr;
static char** g_rt_envp = nullptr;
static std::atomic<int> g_rt_starting{0};
static std::atomic<int> g_rt_timed{0};           // the time limit runs: until the first front-end pass has returned
static struct sigaction g_rt_old_segv, g_rt_old_abrt;
static void gpucc_rt_restart(const char* msg, size_t len) {
    if (write(2, msg, len)) {}
    alarm(0);                                    // a watchdog set for this start must not hit the next one early
    execve("/proc/self/exe", g_rt_argv, g_rt_envp);
}
static void gpucc_rt_start_crash(int sig) {
    if (g_rt_starting.exchange(0)) {
        static const char msg[] = "gpucc: the GPU run-time crashed while it was starting (ROCm defect, see docs/amd-toolchain.md); starting again, once\n";
        gpucc_rt_restart(msg, sizeof msg - 1);
    }
    // back to what it was: the fault repeats (or abort() raises again) and ends the process as usual
    sigaction(SIGSEGV, &g_rt_old_segv, nullptr);
    sigaction(SIGABRT, &g_rt_old_abrt, nullptr);
}
static void gpucc_rt_start_guard() {
    const char* e = getenv("GPUCC_RT_RESTART");
    if (!g_rt_argv || (e && e[0] == '0')) return;            // off, or this is the second start
    size_t n = 0;
    while (environ[n]) n++;
    static std::vector<char*> envp;
    static char marker[] = "GPUCC_RT_RESTART=0";
    envp.clear();
    for (size_t i = 0; i < n; i++)
        if (strncmp(environ[i], "GPUCC_RT_RESTART=", 17) != 0 && strncmp(environ[i], "GPUCC_TEST_RT_", 14) != 0) envp.push_back(environ[i]);
    envp.push_back(marker);
    envp.push_back(nullptr);
    g_rt_envp = envp.data();
    struct sigaction sa{};
    sa.sa_handler = gpucc_rt_start_crash;
    sigemptyset(&sa.sa_mask);
    if (sigaction(SIGSEGV, &sa, &g_rt_old_segv) != 0) return;
    if (sigaction(SIGABRT, &sa, &g_rt_old_abrt) != 0) { sigaction(SIGSEGV, &g_rt_old_segv, nullptr); return; }
    g_rt_starting = 1;
    const char* m = getenv("GPUCC_RT_START_MAX_S");
    long max_ms = (m ? atol(m) : 20) * 1000;
    if (max_ms <= 0) return;
    g_rt_timed = 1;
    std::thread([max_ms]() {                     // the hang: no answer within the limit
        for (long t = 0; t < max_ms && g_rt_timed.load(); t += 20) usleep(20000);
        if (g_rt_timed.exchange(0)) {
            g_rt_starting = 0;
            static const char msg[] = "gpucc: the GPU run-time did not come up in time (ROCm defect, see docs/amd-toolchain.md); starting again, once\n";
            gpucc_rt_restart(msg, sizeof msg - 1);
        }
    }).detach();
}
static void gpucc_rt_start_done() {              // the run-time is up: the signal guard ends
    if (g_rt_starting.exchange(0)) {
        sigaction(SIGSEGV, &g_rt_old_segv, nullptr);
        sigaction(SIGABRT, &g_rt_old_abrt, nullptr);
    }
#ifndef GPUCC_WARP_DBG
    signal(SIGABRT, abort_without_objects);
#endif
}
static void gpucc_rt_first_pass_done() { g_rt_timed = 0; }   // GPU work completes: the time limit ends

// ---- the link step (docs/link-step.md; GPUCC_LINK_STEP=1) ----
static bool g_link_step = false; static std::vector<std::string> g_read_files; static std::string g_step_dir;
static void nothing_taken() { std::error_code ec; if (!g_step_dir.empty()) std::filesystem::remove_all(g_step_dir, ec); fflush(stderr); _exit(77); }

// ---- -M, -MM, -MD, -MMD, -MF, -MT, -MQ, -MP: what a file depends on, for make ----
// Every header that could be read through the #include lines, whatever the #if around them says (HostVfsBuilder reads exactly those): at worst make builds once too
// often, never too seldom. In the order in which they come up.
static bool write_deps(const CliOpts& opt, const HostVfsBuilder& v, const std::vector<int32_t>& fids) {
    std::string all;
    for (size_t i = 0; i < opt.inputs.size() && i < fids.size(); i++) {
        const std::string& in = opt.inputs[i]; const std::string base = in.substr(in.rfind('/') == std::string::npos ? 0 : in.rfind('/') + 1), stem = base.substr(0, base.rfind('.'));
        std::vector<std::string> list{in}; std::vector<char> seen(v.files.size(), 0); std::vector<int32_t> w;
        auto sys = [&](const std::string& p) { if (p.compare(0, 13, "/usr/include/") == 0 || p.compare(0, 9, "/usr/lib/") == 0 || (!opt.builtin_inc.empty() && p.compare(0, opt.builtin_inc.size(), opt.builtin_inc) == 0)) return true; for (const auto& d0 : opt.sys_dirs) if (const std::string d = v.norm_path(v.make_abs(d0)); p.size() > d.size() && p.compare(0, d.size(), d) == 0 && (d.back() == '/' || p[d.size()] == '/')) return true; return false; };
        if (fids[i] >= 0 && (size_t)fids[i] < seen.size()) { seen[fids[i]] = 1; w.push_back(fids[i]); }
        while (!w.empty()) {
            const int32_t f = w.back(); w.pop_back();
            if (f != fids[i]) {
                const std::string p = v.paths_buf.substr(v.files[f].path_off, v.files[f].path_len); struct stat st;
                if (p.empty() || ::stat(p.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || (opt.dep_no_sys && sys(p))) continue;       // (gpucc's own built-in text is no file; what a system header reads is the system's)
                std::string n = (size_t)f < v.shown.size() ? v.shown[f] : p; if (::stat(n.c_str(), &st) != 0) n = p;
                while (n.compare(0, 2, "./") == 0) n.erase(0, 2);
                list.push_back(n);
            }
            const auto& d = v.file_direct_incs[f]; for (size_t k = d.size(); k-- > 0;) if (d[k] >= 0 && (size_t)d[k] < seen.size() && !seen[d[k]]) { seen[d[k]] = 1; w.push_back(d[k]); }
        }
        std::string t; for (const auto& x : opt.dep_targets) t += (t.empty() ? "" : " ") + x;
        if (t.empty()) t = dep_quote(!opt.dep_link.empty() ? opt.dep_link : !opt.out_file.empty() && opt.compile_only ? opt.out_file : stem + ".o");
        std::string o = t + ":"; size_t col = o.size();
        for (const auto& x : list) { const std::string q = dep_quote(x); if (col + q.size() > 76) { o += " \\\n"; col = 0; } o += " " + q; col += q.size() + 1; }
        o += "\n"; if (opt.dep_phony) for (size_t k = 1; k < list.size(); k++) o += dep_quote(list[k]) + ":\n";
        if (!opt.dep_file.empty() || (opt.deps_only && opt.inputs.size() > 1) || opt.deps_only) { all += o; continue; }
        std::string to = stem + ".d";
        auto cut = [](const std::string& p) { const size_t sl = p.rfind('/'), dt = p.rfind('.'); return dt != std::string::npos && (sl == std::string::npos || dt > sl) ? p.substr(0, dt) : p; };
        if (!opt.dep_link.empty()) to = cut(opt.dep_link) + (opt.inputs.size() > 1 ? "-" + stem : "") + ".d";
        else if (!opt.out_file.empty()) to = cut(opt.out_file) + ".d";
        std::ofstream f(to); f << o; if (!f) { fprintf(stderr, "gpucc: error: cannot write %s\n", to.c_str()); return false; }
    }
    if (all.empty()) return true;
    const std::string to = !opt.dep_file.empty() ? opt.dep_file : opt.deps_only ? opt.out_file : std::string();
    if (to.empty() || to == "-") { fwrite(all.data(), 1, all.size(), stdout); fflush(stdout); return true; }
    std::ofstream f(to); f << all; if (!f) { fprintf(stderr, "gpucc: error: cannot write %s\n", to.c_str()); return false; } return true;
}

static int run_compile(const CliOpts& opt, DaemonState* daemon) {
    if (opt.deps_only) {                     // -M, -MM: no GPU for that
        HostVfsBuilder v; v.prefix_map = opt.prefix_map; v.gnuc = opt.gnuc; v.isa_macros = isa_macros(); const auto f = v.build_host(opt.inputs, opt.inc_dirs, opt.builtin_inc, opt.defines, opt.force_includes, opt.nostdinc, opt.compile_flags, opt.is_c11, nullptr, 0u, nullptr);
        return !f.empty() && write_deps(opt, v, f) ? 0 : 1;
    }
    int out_dir_fd = -1;
    if (!opt.out_dir.empty() && opt.emit_archive.empty()) {
        out_dir_fd = ::open(opt.out_dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (out_dir_fd < 0) {
            std::error_code ec;
            std::filesystem::create_directories(opt.out_dir, ec);
            out_dir_fd = ::open(opt.out_dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        }
    }

    // Detect duplicate basenames across inputs (fast string scan — zero std::filesystem!)
    std::unordered_map<std::string, int> stem_counts;
    stem_counts.reserve(opt.inputs.size() * 2 + 16);
    for (const auto& p : opt.inputs) stem_counts[fast_stem(p)]++;
    {   // what goes when a GPU call fails for good: known before the first one
        std::vector<std::string> out;
        if (opt.emit_archive.empty() && !opt.pp_only) {
            if (opt.inputs.size() == 1 && !opt.out_file.empty()) out.push_back(opt.out_file);
            else for (uint32_t i = 0; i < (uint32_t)opt.inputs.size(); i++) {
                std::string full, rel;
                make_obj_names(opt.inputs[i], opt.out_dir, i, stem_counts[fast_stem(opt.inputs[i])] > 1, full, rel);
                out.push_back(std::move(full));
            }
        }
        g_doomed = std::move(out);
        gpucc_fail_cleanup = remove_doomed;
    }

    // Cold-start overlap: start CUDA context init in background thread IN PARALLEL with HostVfsBuilder!
    std::thread cuda_init_thr;
    // The runtime loads an object file's device code at the first kernel launch from it (HIP on
    // gfx1100: about 55 ms for the frontend object, 33 ms for the backend). Do both loads here, next
    // to the host work, instead of in the middle of the pipeline. The backend load gets its own
    // thread, which is only joined when run_compile returns: it finishes while the frontend runs.
    struct JoinOnExit { std::thread t; ~JoinOnExit() { if (t.joinable()) t.join(); } } be_preload;
    if (!daemon) {
        gpucc_rt_start_guard();
        cuda_init_thr = std::thread([]() {
            if (const char* tc = getenv("GPUCC_TEST_RT_CRASH")) {    // SIGSEGV in another thread, <value> ms into the start
                const int ms = atoi(tc);
                std::thread([ms]() { usleep((useconds_t)ms * 1000u); if (g_rt_starting.load() || getenv("GPUCC_RT_RESTART")) raise(SIGSEGV); }).detach();
            }
            if (getenv("GPUCC_TEST_RT_HANG")) for (;;) pause();
            { GpuccRtStart rt_start; cudaFree(0); }
            gpucc_warp_dbg_init();
            CUDA_CHECK(cudaDeviceSetLimit(cudaLimitStackSize, gpucc_stack_bytes()));
            (void)gpu_dev_info();
            if (g_rt_starting.load()) {
                // the canary: one small GPU operation whose completion the run-time's event thread
                // has to deliver; if that thread is stuck, this is where it shows
                void* canary = nullptr;
                if (cudaMalloc(&canary, 256) == cudaSuccess) {
                    (void)cudaMemset(canary, 0, 256);
                    (void)cudaDeviceSynchronize();
                    (void)cudaFree(canary);
                }
            }
            if (!getenv("GPUCC_NO_PRELOAD")) gpu_frontend_preload();
            gpucc_rt_start_done();
        });
        if (!getenv("GPUCC_NO_PRELOAD") && opt.arch == ARCH_D_IR_PIPELINE && !opt.pp_only)
            be_preload.t = std::thread([]() { { GpuccRtStart rt_start; cudaFree(0); } gpu_backend_arch_d_preload(); });
    }

    gpu_frontend_set_unsigned_char((opt.compile_flags & CF_UNSIGNED_CHAR) != 0u);
    auto wall_t0 = std::chrono::high_resolution_clock::now();
    CompileProfile tot{};
    tot.total_tus = (uint32_t)opt.inputs.size();

    // Phase 0A/0B: Host VFS Discovery + Single-Slab H2D Upload
    // In --daemon mode: 100%-sound Tier-1 VRAM Snapshot (mtime+size+ino+dir validated!) reuses
    // GpuVfs + Pass0 + Template + HeaderCache + Multi-PCH in VRAM in ~2ms (ZERO H2D, ZERO Pass0, ZERO PCH!)
    auto t0 = std::chrono::high_resolution_clock::now();
    HostVfsBuilder vfs_b; vfs_b.prefix_map = opt.prefix_map; vfs_b.gnuc = opt.gnuc; vfs_b.isa_macros = isa_macros(); vfs_b.asm_text = opt.pp_only && std::find(opt.defines.begin(), opt.defines.end(), "__ASSEMBLER__=1") != opt.defines.end();
    GpuVfs vfs{};
    MultiPchPlan pch_plan;
    bool enable_pch = (opt.arch == ARCH_D_IR_PIPELINE && opt.inputs.size() >= 16 && getenv("GPUCC_NO_PCH") == nullptr &&
                       !opt.idle_cores && !opt.ptr32_whole &&   // the proofs of -fidle-cores and -fptr32 have to see every declaration
                       // ... and so do the loop rewriters: with the headers in a shared prefix they do not know the types a
                       // loop uses and leave it alone (mbedTLS, 96 files: 248 instead of 516 vector instructions). Sharing
                       // saved no time on zlib, Lua, zstd or mbedTLS; kernel builds, which have no vectoriser, keep it.
                       (!cf_vectorize(opt.compile_flags) || (!opt.vectorize && !offload_on(opt))));
    uint32_t max_pchs = 0u;
    if (enable_pch) {
        bool high_vram = daemon ? (gpu_dev_info().vram_bytes >= (20ULL << 30)) : true;
        size_t n_in = opt.inputs.size();
        if (n_in >= 400)      max_pchs = high_vram ? 20u : 12u;
        else if (n_in >= 128) max_pchs = 8u;
        else                  max_pchs = 4u;
        if (const char* env_pchs = getenv("GPUCC_MAX_PCHS")) {
            int v = atoi(env_pchs);
            if (v >= 0 && v <= 32) max_pchs = (uint32_t)v;
        }
    }

    std::string env_key, req_key;
    if (daemon) {
        daemon->release_big_gpu_pools_if_low_vram(opt.inputs.size());
        char cwdbuf[4096];
        std::string cwd = ::getcwd(cwdbuf, sizeof(cwdbuf)) ? cwdbuf : ".";
        env_key.reserve(1024);
        env_key.append(cwd); env_key.push_back('\0');
        env_key.append(std::to_string(opt.compile_flags)); env_key.push_back('\0');
        env_key.append(std::to_string(opt.fe_off)); env_key.push_back('\0');
        env_key.append(std::to_string(target_hash(opt.target))); env_key.push_back('\0');
        env_key.push_back(opt.is_c11 ? '1' : '0');
        env_key.push_back(opt.nostdinc ? '1' : '0');
        env_key.push_back('\0');
        env_key.append(opt.builtin_inc); env_key.push_back('\0'); env_key.append(opt.gnuc); env_key.push_back('\0'); for (const auto& m : isa_macros()) { env_key.append(m); env_key.push_back('\0'); } for (const auto& m : opt.prefix_map) { env_key.append(m.first + "=" + m.second); env_key.push_back('\0'); }
        for (const auto& s : opt.inc_dirs) { env_key.append("I:"); env_key.append(s); env_key.push_back('\0'); }
        for (const auto& s : opt.defines) { env_key.append("D:"); env_key.append(s); env_key.push_back('\0'); }
        for (const auto& s : opt.force_includes) { env_key.append("F:"); env_key.append(s); env_key.push_back('\0'); }

        req_key.reserve(env_key.size() + opt.inputs.size() * 64 + 64);
        req_key.append(env_key);
        req_key.push_back(enable_pch ? 'P' : 'N');
        req_key.push_back(getenv("GPUCC_NO_COMP_PCH") ? 'S' : 'C');
        req_key.append(std::to_string(max_pchs)); req_key.push_back('\0');
        for (const auto& s : opt.inputs) { req_key.append(s); req_key.push_back('\0'); }
    }

    std::vector<int32_t> all_tu_fids;
    std::vector<uint64_t> tu_tail_weights;
    bool vfs_tier1_hit = false;
    uint64_t cur_pch_sig_lo = 0, cur_pch_sig_hi = 0;
    bool have_tracking = false;
    std::vector<VfsTrackedFile> tracked_files;
    std::vector<VfsTrackedDir>  tracked_dirs;

    if (daemon && !opt.deps && daemon->vfs_snap.valid && daemon->vfs_snap.req_key == req_key &&
        daemon->vfs_snap.validate_disk_unchanged())
    {
        vfs_tier1_hit   = true;
        vfs             = daemon->vfs_snap.cached_vfs;
        all_tu_fids     = daemon->vfs_snap.cached_tu_fids;
        tu_tail_weights = daemon->vfs_snap.cached_tu_weights;
        pch_plan        = daemon->vfs_snap.cached_pch_plan;
        cur_pch_sig_lo  = daemon->vfs_snap.pch_sig_lo;
        cur_pch_sig_hi  = daemon->vfs_snap.pch_sig_hi;
        if (getenv("GPUCC_TRACE")) {
            fprintf(stderr, "[TRACE-VFS] Daemon Tier-1 VRAM VFS+Pass0 cache HIT (%zu files, %zu dirs validated)\n",
                    daemon->vfs_snap.tracked_files.size(), daemon->vfs_snap.tracked_dirs.size());
            fflush(stderr);
        }
    } else {
        if (daemon) daemon->vfs_snap.invalidate();
        all_tu_fids = vfs_b.build_host(
            opt.inputs, opt.inc_dirs, opt.builtin_inc, opt.defines,
            opt.force_includes, opt.nostdinc, opt.compile_flags, opt.is_c11,
            enable_pch ? &pch_plan : nullptr, max_pchs,
            daemon ? &daemon->vfs_cache : nullptr);
        if (g_link_step) for (const auto& f : vfs_b.files) g_read_files.push_back(vfs_b.paths_buf.substr(f.path_off, f.path_len));
        if (all_tu_fids.empty() && !opt.inputs.empty()) {
            if (cuda_init_thr.joinable()) cuda_init_thr.join();
            if (out_dir_fd >= 0) ::close(out_dir_fd);
            return 1;
        }
        if (opt.deps && !write_deps(opt, vfs_b, all_tu_fids)) { if (cuda_init_thr.joinable()) cuda_init_thr.join(); if (out_dir_fd >= 0) ::close(out_dir_fd); return 1; }
        if (all_tu_fids.size() > opt.batch_size) {
            vfs_b.compute_tu_tail_weights(all_tu_fids, tu_tail_weights);
        }

        // Join background CUDA init thread right before H2D upload!
        if (cuda_init_thr.joinable()) {
            cuda_init_thr.join();
            // Reset wall_t0 to post-CUDA-init (matches baseline wall definition; proc_wall captures true cold start!)
            wall_t0 = std::chrono::high_resolution_clock::now();
            t0 = wall_t0;
        }

        // Phase 0B: Single-Slab Bulk H2D Upload
        if (daemon) {
            gpu_frontend_invalidate_pp_cache();
            have_tracking = vfs_b.collect_tracking_and_pch_sig(
                env_key, pch_plan, tracked_files, tracked_dirs, cur_pch_sig_lo, cur_pch_sig_hi);
        }
        vfs_b.upload_to_gpu(vfs, daemon ? &daemon->vfs_slab : nullptr);
        if (daemon && have_tracking) {
            daemon->vfs_snap.req_key           = req_key;
            daemon->vfs_snap.tracked_files     = std::move(tracked_files);
            daemon->vfs_snap.tracked_dirs      = std::move(tracked_dirs);
            daemon->vfs_snap.cached_vfs        = vfs;
            daemon->vfs_snap.cached_tu_fids    = all_tu_fids;
            daemon->vfs_snap.cached_tu_weights = tu_tail_weights;
            daemon->vfs_snap.cached_pch_plan   = pch_plan;
            daemon->vfs_snap.pch_sig_lo        = cur_pch_sig_lo;
            daemon->vfs_snap.pch_sig_hi        = cur_pch_sig_hi;
            daemon->vfs_snap.valid             = true;
        }
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    tot.host_vfs_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    uint32_t total_tus = (uint32_t)all_tu_fids.size();
    uint32_t num_waves = (total_tus + opt.batch_size - 1) / opt.batch_size;
    const char* arch_name = (opt.arch == ARCH_A_TU_THREAD) ? "A" :
                            (opt.arch == ARCH_B_TU_WARP)   ? "B" :
                            (opt.arch == ARCH_C_FUNC_DIRECT) ? "C" : "D";

    // Tail-Wave Scheduling (multi-wave builds):
    // Wave 0..W-2 CPU Mini-GAS+Disk runs hidden behind Wave 1..W-1 GPU; ONLY the final wave's CPU+Disk
    // adds to wall time! Place the lightest/purest TUs in the FINAL wave and interleave heavier/top_asm
    // TUs across Waves 0..W-2 (balanced VRAM & GPU load), preserving exact original `gidx` filenames!
    std::vector<uint32_t> wave_order(total_tus);
    for (uint32_t i = 0; i < total_tus; i++) wave_order[i] = i;
    if (num_waves > 1 && !getenv("GPUCC_NO_TAIL_SCHED") && tu_tail_weights.size() == total_tus) {
        std::vector<uint32_t> sorted_idx(total_tus);
        for (uint32_t i = 0; i < total_tus; i++) sorted_idx[i] = i;
        std::sort(sorted_idx.begin(), sorted_idx.end(), [&](uint32_t a, uint32_t b) {
            if (tu_tail_weights[a] != tu_tail_weights[b]) return tu_tail_weights[a] > tu_tail_weights[b];
            return a < b;
        });
        uint32_t early_waves = num_waves - 1;
        uint32_t early_cnt   = early_waves * opt.batch_size;
        uint32_t last_cnt    = total_tus - early_cnt;
        // Final wave gets the lightest/purest `last_cnt` TUs
        for (uint32_t i = 0; i < last_cnt; i++) {
            wave_order[early_cnt + i] = sorted_idx[early_cnt + i];
        }
        // Interleave heavier `early_cnt` TUs round-robin across Waves 0..early_waves-1
        std::vector<uint32_t> w_fill(early_waves, 0);
        for (uint32_t r = 0; r < early_cnt; r++) {
            uint32_t w = r % early_waves;
            wave_order[w * opt.batch_size + w_fill[w]++] = sorted_idx[r];
        }
    }

    // Precompute wave-ordered output paths & basenames (using original `orig_idx` for duplicate stems!)
    std::vector<std::string> all_out_paths(total_tus);
    std::vector<std::string> all_rel_names(total_tus);
    for (uint32_t pos = 0; pos < total_tus; pos++) {
        uint32_t orig_idx = wave_order[pos];
        bool dup = stem_counts[fast_stem(opt.inputs[orig_idx])] > 1;
        if (total_tus == 1 && !opt.out_file.empty()) {
            all_out_paths[pos] = opt.out_file;
            all_rel_names[pos] = fast_stem(opt.out_file) + ".o";
        } else {
            make_obj_names(opt.inputs[orig_idx], opt.out_dir, orig_idx, dup,
                           all_out_paths[pos], all_rel_names[pos]);
        }
    }

    // Background --outdir 0-byte Pre-Creator:
    // On overlayfs/ext4, O_CREAT+O_TRUNC for 1,891 files takes ~120ms serially on dir inode lock,
    // while O_WRONLY into already-created 0-byte files scales to 16 threads in ~14ms!
    // Pre-create all empty `.o` files on 4 CPU threads CONCURRENTLY with the GPU compile -> 0ms critical path!
    struct OutdirPrecreator {
        std::vector<std::thread> ths;
        std::unique_ptr<std::atomic<uint32_t>[]> wave_done;
        std::vector<uint32_t> wave_counts;
        bool active = false;

        void start(int dir_fd, const std::vector<std::string>& rel_names, uint32_t batch_size, uint32_t nwaves) {
            if (dir_fd < 0 || rel_names.size() < 32 || nwaves == 0) return;
            active = true;
            wave_done.reset(new std::atomic<uint32_t>[nwaves]);
            wave_counts.resize(nwaves, 0);
            for (uint32_t w = 0; w < nwaves; w++) {
                wave_done[w].store(0, std::memory_order_relaxed);
                uint32_t ws = w * batch_size;
                uint32_t wc = (ws + batch_size <= rel_names.size()) ? batch_size : ((uint32_t)rel_names.size() - ws);
                wave_counts[w] = wc;
            }
            const unsigned nthr = 4;
            ths.reserve(nthr);
            for (unsigned t = 0; t < nthr; t++) {
                ths.emplace_back([this, dir_fd, &rel_names, batch_size, nwaves, t, nthr]() {
                    for (uint32_t w = 0; w < nwaves; w++) {
                        uint32_t ws = w * batch_size;
                        uint32_t wc = wave_counts[w];
                        uint32_t mine = 0;
                        for (uint32_t i = t; i < wc; i += nthr) {
                            int fd = ::openat(dir_fd, rel_names[ws + i].c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
                            if (fd >= 0) ::close(fd);
                            mine++;
                        }
                        if (mine > 0) wave_done[w].fetch_add(mine, std::memory_order_release);
                    }
                });
            }
        }
        bool wait_wave(uint32_t w) {
            if (!active || w >= wave_counts.size()) return false;
            uint32_t target = wave_counts[w];
            while (wave_done[w].load(std::memory_order_acquire) < target) {
                std::this_thread::yield();
            }
            return true;
        }
        void join_all() {
            for (auto& th : ths) if (th.joinable()) th.join();
            ths.clear();
            active = false;
        }
        ~OutdirPrecreator() { join_all(); }
    } precreator;
    if (!opt.out_dir.empty() && opt.emit_archive.empty() && out_dir_fd >= 0 && total_tus >= 32) {
        precreator.start(out_dir_fd, all_rel_names, opt.batch_size, num_waves);
    }

    // Fast D2H host buffers:
    // - In daemon mode: persistent cudaMallocHost buffers stay hot -> 0ms alloc, 24.9 GB/s PCIe Gen4 D2H!
    // - On cold start: allocate mmap + MADV_HUGEPAGE + parallel pre-fault on a pure-CPU background thread!
    //   ZERO CUDA driver calls -> ZERO CUDA mutex contention with PCH/Decl -> 13 GB/s D2H (8-9ms vs 80ms)!
    uint8_t* h_pinned[2] = {nullptr, nullptr};
    size_t   h_pinned_cap = 0;
    bool     h_pinned_is_mmap = false;
    bool     h_pinned_registered = false;
    std::thread bg_pin_thr;
    bool bg_pin_started = false;
    std::thread bg_reg_thr;
    bool bg_reg_started = false;
    auto launch_bg_pin = [&]() {
        if (daemon || bg_pin_started) return;
        bg_pin_started = true;
        bool high_vram = (gpu_dev_info().vram_bytes >= (20ULL << 30));
        size_t cap_hi = high_vram ? (160ULL * 1024 * 1024) : (64ULL * 1024 * 1024);
        size_t est = (total_tus >= 32)
                         ? std::min(cap_hi, std::max<size_t>(16ULL * 1024 * 1024, (size_t)opt.batch_size * 240ULL * 1024ULL))
                         : (8ULL * 1024 * 1024);
        h_pinned_cap = (est + 4095u) & ~size_t(4095u);
        h_pinned_is_mmap = true;
        int n_slots = (num_waves > 1) ? 2 : 1;
        bg_pin_thr = std::thread([&h_pinned, h_pinned_cap, n_slots]() {
            for (int s = 0; s < n_slots; s++) {
                void* p = ::mmap(nullptr, h_pinned_cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if (p != MAP_FAILED) {
                    ::madvise(p, h_pinned_cap, MADV_HUGEPAGE);
                    // Pre-fault pages cleanly on background CPU threads (zero CUDA driver lock!)
                    uint8_t* bp = (uint8_t*)p;
                    size_t n_pages = (h_pinned_cap + 4095u) / 4096u;
                    global_vfs_pool().parallel_for(n_pages, [bp](size_t pg) {
                        bp[pg * 4096u] = 0;
                    }, 1024);
                    h_pinned[s] = bp;
                } else {
                    h_pinned[s] = nullptr;
                }
            }
        });
    };
    auto launch_bg_reg = [&]() {
        if (daemon || bg_reg_started || num_waves <= 1) return;
        launch_bg_pin();
        bg_reg_started = true;
        int n_slots = (num_waves > 1) ? 2 : 1;
        bg_reg_thr = std::thread([&]() {
            if (bg_pin_thr.joinable()) bg_pin_thr.join();
            for (int s = 0; s < n_slots; s++) {
                if (h_pinned[s]) {
                    if (cudaHostRegister(h_pinned[s], h_pinned_cap, cudaHostRegisterDefault) == cudaSuccess) {
                        h_pinned_registered = true;
                    }
                }
            }
        });
    };
    if (daemon) {
        h_pinned[0] = daemon->h_pinned[0];
        h_pinned[1] = daemon->h_pinned[1];
        h_pinned_cap = daemon->h_pinned_cap;
    } else if (total_tus >= 16) {
        // Start pure-CPU THP pre-fault immediately (overlaps with PCH + PP -> 0ms critical path!)
        launch_bg_pin();
    }
    auto join_bg_pin = [&]() {
        if (bg_reg_thr.joinable()) bg_reg_thr.join();
        if (bg_pin_thr.joinable()) bg_pin_thr.join();
    };

    GpuPchContext local_pch_ctx;
    const GpuPchContext* active_pch = nullptr;
    double pch_build_ms = 0.0;
    if (enable_pch && !pch_plan.synth_fids.empty()) {
        if (daemon && (vfs_tier1_hit || have_tracking)) {
            bool pch_sig_match = daemon->cached_pch_valid &&
                                 daemon->cached_pch.num_pchs == pch_plan.synth_fids.size() &&
                                 daemon->cached_pch_sig_lo == cur_pch_sig_lo &&
                                 daemon->cached_pch_sig_hi == cur_pch_sig_hi;
            if (vfs_tier1_hit && pch_sig_match) {
                // Tier-1 HIT: VFS + Pass0 + C.pch_states + GpuPchContext ALL hot in VRAM -> 0.00ms!
                active_pch = &daemon->cached_pch;
                pch_build_ms = 0.0;
                if (getenv("GPUCC_TRACE")) {
                    fprintf(stderr, "[TRACE-PCH] Daemon Tier-1 VRAM PCH cache HIT (%u PCHs, 0.00ms!)\n", active_pch->num_pchs);
                    fflush(stderr);
                }
            } else if (pch_sig_match) {
                // Tier-2 HIT (.c files edited, PCH headers unchanged!):
                // Reuse GpuPchContext (skip PCH Pass2/Lex/Idx/Decl!) and refresh Pass0 + PCH Pass1 states only!
                gpu_pp_refresh_pch_states(vfs, pch_plan.synth_fids, pch_build_ms);
                active_pch = &daemon->cached_pch;
                if (getenv("GPUCC_TRACE")) {
                    fprintf(stderr, "[TRACE-PCH] Daemon Tier-2 VRAM PCH cache HIT (%u PCHs, refresh=%.2fms!)\n",
                            active_pch->num_pchs, pch_build_ms);
                    fflush(stderr);
                }
            } else {
                if (daemon->cached_pch_valid) {
                    gpu_release_multi_pch(daemon->cached_pch);
                    daemon->cached_pch_valid = false;
                }
                gpu_build_multi_pch(vfs, pch_plan.synth_fids, opt.compile_flags, daemon->cached_pch, pch_build_ms);
                daemon->cached_pch_sig_lo = cur_pch_sig_lo;
                daemon->cached_pch_sig_hi = cur_pch_sig_hi;
                daemon->cached_pch_valid  = (daemon->cached_pch.num_pchs > 0);
                if (daemon->cached_pch_valid) active_pch = &daemon->cached_pch;
            }
        } else {
            gpu_build_multi_pch(vfs, pch_plan.synth_fids, opt.compile_flags, local_pch_ctx, pch_build_ms);
            if (local_pch_ctx.num_pchs > 0) active_pch = &local_pch_ctx;
        }
    }

    int8_t* d_tu_pch_id = nullptr;
    if (active_pch && active_pch->num_pchs > 0) {
        if (daemon) d_tu_pch_id = daemon->ensure_d_pch_id(opt.batch_size);
        else CUDA_CHECK(cudaMalloc(&d_tu_pch_id, opt.batch_size));
    }

    std::thread writer_thr;
    bool writer_err = false;
    bool compile_err = false;
    std::vector<uint32_t> failed_outputs;   // positions in all_out_paths
    double async_wait_ms = 0.0;

    TuDesc* d_tus = nullptr;
    if (daemon) d_tus = daemon->ensure_d_tus(opt.batch_size);
    else CUDA_CHECK(cudaMalloc(&d_tus, sizeof(TuDesc) * opt.batch_size));

    TokenStreamSoA local_ts{};
    TokenStreamSoA& ts = daemon ? daemon->ts : local_ts;

    bool do_trace = (getenv("GPUCC_TRACE") != nullptr);
    for (uint32_t w = 0; w < num_waves; w++) {
        auto tw_s0 = std::chrono::high_resolution_clock::now();
        uint32_t w_start = w * opt.batch_size;
        uint32_t w_count = (w_start + opt.batch_size <= total_tus) ? opt.batch_size : (total_tus - w_start);
        int slot = (int)(w & 1);

        std::vector<TuDesc> h_tus(w_count);
        for (uint32_t i = 0; i < w_count; i++) {
            uint32_t orig_idx = wave_order[w_start + i];
            memset(&h_tus[i], 0, sizeof(TuDesc));
            h_tus[i].tu_id = i;
            h_tus[i].vfs_file_id = all_tu_fids[orig_idx];
        }
        CUDA_CHECK(cudaMemcpy(d_tus, h_tus.data(), sizeof(TuDesc) * w_count, cudaMemcpyHostToDevice));
        if (d_tu_pch_id) {
            std::vector<int8_t> h_pch_ids(w_count);
            for (uint32_t i = 0; i < w_count; i++) h_pch_ids[i] = pch_plan.tu_pch_id[wave_order[w_start + i]];
            CUDA_CHECK(cudaMemcpy(d_tu_pch_id, h_pch_ids.data(), w_count, cudaMemcpyHostToDevice));
        }
        auto tw_s1 = std::chrono::high_resolution_clock::now();

        CompileProfile wp{};
        {   // -fprofile / -fprofile-use: what the back end needs to know about this wave (prof.hpp)
            ProfHost& ph = prof_host();
            const bool prof_any = opt.prof_instrument || opt.prof_use_auto;
            const std::string dir = !prof_any ? std::string() : !opt.prof_dir.empty() ? opt.prof_dir : prof_dir_of(!opt.emit_archive.empty() ? opt.emit_archive : all_out_paths[w_start]);
            const std::string use = opt.prof_use_auto ? dir + "/gpucc.prof" : opt.prof_use;
            ph.dir = opt.prof_instrument ? dir : std::string();
            if (ph.use_file != use) { ph.use_file = use; ph.loaded = false; ph.recs.clear(); ph.heat.clear(); }
            ph.instrument = opt.prof_instrument;
            ph.wave_files.clear();
            if (ph.instrument || !ph.use_file.empty())
                for (uint32_t i = 0; i < w_count; i++) ph.wave_files.push_back(prof_basename(opt.inputs[wave_order[w_start + i]]));
        }
        gpu_frontend_set_offload(offload_on(opt) ? 1 | (opt.offload_report ? 2 : 0) | (opt.vector_fp_reassoc ? 4 : 0) : 0);
        {   // -fidle-cores: not for kernel code, and not with -fprofile, whose counters are writes
            const char* no = !cf_vectorize(opt.compile_flags) ? "-mno-sse / kernel mode" : opt.prof_instrument ? "-fprofile" : nullptr;
            if (opt.idle_cores && no && w_start == 0) fprintf(stderr, "gpucc: idle-cores: off for this compile: %s\n", no);
            gpu_frontend_set_idle(opt.idle_cores && !no ? 1 | (opt.idle_report ? 2 : 0) | (opt.idle_linked ? 4 : 0) | (opt.strict_aliasing ? 8 : 0) : 0);
        }
        gpu_frontend_set_onecall(opt.onecall && !opt.opt_level0 && cf_vectorize(opt.compile_flags) && !opt.freestanding && !opt.prof_instrument && !(opt.fe_off & FE_NO_EXTERN_INLINE)
                                     ? 1 | (opt.onecall_report ? 2 : 0) | (opt.idle_linked ? 4 : 0) : 0);
        gpu_backend_set_obj_opts((opt.fcommon ? 1 : 0) | (opt.asm_out ? 16 : 0));
        g_obj_ext = opt.asm_out ? ".s" : ".o";
        {   // GPUCC_CHECK=0: take invalid source as it is, warn: say what is wrong and go on, <n>: only the first n steps (docs/diagnostics.md)
            gpucc_short_enums() = opt.short_enums;
            CheckRequest& rq = gpu_frontend_check(); rq = CheckRequest{}; rq.relax = opt.check_relax; rq.c23 = opt.std_c23;
            if (const char* e = getenv("GPUCC_CHECK")) { if (strcmp(e, "warn") == 0) rq.warn = true; else rq.steps = atoi(e); }
        }
        gpu_backend_set_implicit_functions(opt.implicit_functions); gpu_backend_set_visibility(opt.visibility);
        gpucc_fx_strict(opt.strict_aliasing);
        gpucc_p32_nocheck_ref() = !opt.ptr32_check;
        gpucc_p32_form_ref() = opt.ptr32_form;
        {
            std::vector<gpucc_gk::Entry> gk;
            for (const auto& f : opt.gpu_kernel_files)
                if (!gpucc_gk::load(f, gk)) fprintf(stderr, "gpucc: warning: -fgpu-kernels: cannot read %s\n", f.c_str());
            gpu_frontend_set_kernels(&gk, (gk.empty() ? 0 : (opt.offload_report ? 3 : 1)) | (opt.gpu_kernel_keys ? 4 : 0));
        }
        // -fvectorize with a target that has no 256-bit AVX2 (--target=generic, avx2=0, vector_bits=128), with
        // -mno-sse or in kernel mode compiles the plain loops; the report says so, once.
        if (opt.vectorize && opt.vectorize_report && w_start == 0 &&
            (!opt.target.avx2 || opt.target.vector_bits < 256 || !cf_vectorize(opt.compile_flags)))
            fprintf(stderr, "gpucc: vectorize: off for this compile: %s\n",
                    !cf_vectorize(opt.compile_flags) ? "-mno-sse / kernel mode" : "the target has no 256-bit AVX2 (fields avx2, vector_bits)");
        gpu_frontend_set_rangecut(opt.opt_level0 ? 0 : opt.rangecut);
        gpu_frontend_set_vector_near(opt.vector_near);
        gpu_frontend_set_vectorize((opt.vectorize && opt.target.avx2 && opt.target.vector_bits >= 256 && cf_vectorize(opt.compile_flags))
                                       ? (1 | (opt.vectorize_report ? 2 : 0) | (opt.vector_fp_reassoc ? 4 : 0) | (opt.vector_copy ? 8 : 0) |
                                          ((opt.vector_unroll == 1 || opt.vector_unroll == 2 || opt.vector_unroll == 4) ? opt.vector_unroll << 4 : 0) |
                                          (opt.target.fma ? 0 : 128) | (opt.contract() ? 1 << 20 : 0) | (opt.fp_contract == 0 ? 1 << 21 : 0) | (opt.vector_interchange ? 0 : 256) | (opt.vector_tight ? 0 : 512) | (opt.clone ? 0 : 1024) | (opt.vector_walk ? 0 : 2048) | (opt.vector_members ? 0 : 4096) | (opt.vector_counter ? 0 : 8192) | (opt.vector_lap ? 0 : 16384) | (opt.vector_ahead ? 0 : 32768) | (opt.vector_block ? 0 : 65536) | (opt.vector_index ? 0 : 131072) | (opt.vector_down ? 0 : 262144) | (opt.vector_outer ? 0 : 524288) | (opt.vector_word ? 0 : 1 << 22) | (opt.vector_bytes ? 0 : 1 << 29) | (opt.vector_scan ? 0 : 1 << 30) | ((63 - opt.vector_order) << 23)) : 0);
        {   // small pointers: only with every file of the program in this wave
            Ptr32Request& rq = gpu_frontend_ptr32(); rq = Ptr32Request{};
            if (opt.only_if_taken) rq.none = nothing_taken;
            rq.on = opt.ptr32_whole && num_waves == 1; rq.report = opt.ptr32_report;
            if (g_link_step && num_waves == 1 && w_count == 1) rq.on = rq.partial = true;
            if (rq.on) for (uint32_t i = 0; i < w_count; i++) rq.names.push_back(opt.inputs[wave_order[w_start + i]]);
            else if (opt.ptr32_report && w_start == 0) fprintf(stderr, "gpucc: ptr32: nothing taken: the inputs are not the whole program (one invocation that links, no object files or archives, at most --batch-size files (96), no option it does not go with)\n");
        }
        gpu_frontend_pp_only().on = opt.pp_only; gpu_frontend_pp_only().markers = opt.pp_markers;
        gpu_run_frontend(vfs, d_tus, w_count, ts, wp, d_tu_pch_id);
        if (opt.pp_only) {                   // -E: to -o or standard output, and that is all
            static std::vector<std::string> out; static bool bad = false; out.resize(total_tus);
            for (const auto& x : gpu_frontend_errors()) { bad = true; fprintf(stderr, "gpucc: error: %s: %s\n", x.first < w_count ? opt.inputs[wave_order[w_start + x.first]].c_str() : "?", x.second.c_str()); }
            for (uint32_t i = 0; i < w_count; i++) out[wave_order[w_start + i]] = std::move(gpu_frontend_pp_only().text[i]);
            if (w + 1 < num_waves) continue;
            if (vfs_b.asm_text) for (auto& x : out) std::replace(x.begin(), x.end(), HostVfsBuilder::ASM_DOLLAR, '$');
            FILE* f = opt.out_file.empty() || opt.out_file == "-" ? stdout : fopen(opt.out_file.c_str(), "wb"); if (!f) { fprintf(stderr, "gpucc: error: cannot write %s\n", opt.out_file.c_str()); bad = true; }
            else { for (const auto& x : out) fwrite(x.data(), 1, x.size(), f); if (fflush(f) != 0) bad = true; if (f != stdout) fclose(f); }
            if (!daemon) { for (const auto& x : opt.inputs) if (x.compare(0, 17, "/tmp/gpucc_stdin_") == 0) unlink(x.c_str()); fflush(stderr); _exit(bad ? 1 : 0); }
            const int rc = bad ? 1 : 0; out.clear(); bad = false; return rc;
        }
        if (gpu_frontend_ptr32().taken) gpucc_p32_form_ref() = gpu_frontend_ptr32().unit4 ? P32_10G : P32_34G;
        gpucc_rt_first_pass_done();
        // Debug: GPUCC_DUMP_DIR=<dir> writes the front end's output (preprocessed text and token
        // arrays) for this wave, to compare runs when hunting nondeterminism.
        if (const char* dd = getenv("GPUCC_DUMP_DIR")) {
            // GPUCC_DUMP_TU=<part of an input path> limits the back-end dump to that translation unit
            // (needed for large builds); the back end finds it through GPUCC_DUMP_TU_IDX.
            if (const char* want = getenv("GPUCC_DUMP_TU")) {
                int found = -2;   // -2: not in this wave, dump nothing
                for (uint32_t i = 0; i < w_count && found < 0; i++)
                    if (opt.inputs[wave_order[w_start + i]].find(want) != std::string::npos) found = (int)i;
                setenv("GPUCC_DUMP_TU_IDX", std::to_string(found).c_str(), 1);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            auto dump = [&](const char* name, const void* dptr, size_t bytes) {
                std::vector<char> h(bytes);
                if (bytes) CUDA_CHECK(cudaMemcpy(h.data(), dptr, bytes, cudaMemcpyDeviceToHost));
                std::string path = std::string(dd) + "/" + name;
                FILE* f = fopen(path.c_str(), "wb");
                if (f) { fwrite(h.data(), 1, bytes, f); fclose(f); }
            };
            if (!getenv("GPUCC_DUMP_TU")) {   // the whole wave's front-end output; skipped for a one-TU dump
            dump("pp_src.txt", ts.d_src, ts.src_size);
            dump("tok_kind.bin", ts.d_kind, (size_t)ts.total_tokens * sizeof(uint8_t));
            dump("tok_off.bin", ts.d_off, (size_t)ts.total_tokens * sizeof(uint32_t));
            dump("tok_len.bin", ts.d_len, (size_t)ts.total_tokens * sizeof(uint32_t));
            dump("tok_val.bin", ts.d_val, (size_t)ts.total_tokens * sizeof(uint64_t));
            dump("tus.bin", d_tus, (size_t)w_count * sizeof(TuDesc));
            }
        }
        auto tw_s2 = std::chrono::high_resolution_clock::now();

        CompiledObjResult obj_out;
        if (daemon) {
            obj_out.pinned_buf = h_pinned[slot];
            obj_out.pinned_cap = h_pinned_cap;
        } else {
            obj_out.start_bg_pin = [&]() { launch_bg_reg(); };
            obj_out.ensure_pinned_ready = [&, slot](uint8_t*& pbuf, size_t& pcap) {
                join_bg_pin();
                pbuf = h_pinned[slot];
                pcap = h_pinned[slot] ? h_pinned_cap : 0;
            };
            if (opt.arch != ARCH_D_IR_PIPELINE && num_waves > 1) {
                launch_bg_pin();
                join_bg_pin();
                obj_out.pinned_buf = h_pinned[slot];
                obj_out.pinned_cap = h_pinned[slot] ? h_pinned_cap : 0;
            }
        }

        switch (opt.arch) {
            case ARCH_A_TU_THREAD:   gpu_run_backend_arch_a(ts, d_tus, w_count, wp, obj_out); break;
            case ARCH_B_TU_WARP:     gpu_run_backend_arch_b(ts, d_tus, w_count, wp, obj_out); break;
            case ARCH_C_FUNC_DIRECT: gpu_run_backend_arch_c(ts, d_tus, w_count, wp, obj_out); break;
            case ARCH_D_IR_PIPELINE: gpu_run_backend_arch_d(ts, d_tus, w_count, wp, obj_out, opt.compile_flags,
                                                            (active_pch && active_pch->num_pchs) ? active_pch : nullptr, d_tu_pch_id); break;
        }
        auto tw_s3 = std::chrono::high_resolution_clock::now();
        // Compile errors from the back end: report them by input file; the objects of those TUs are
        // removed once they have been written, and the exit status is non-zero.
        {   // an error of the preprocessor explains what the checker and the back end say about the same file
            const auto fe = gpu_frontend_errors();
            bool all = false; for (const auto& e : fe) all |= e.first >= w_count;
            auto explained = [&](const std::pair<uint32_t, std::string>& x) { for (const auto& e : fe) if (all || e.first == x.first) return true; return false; };
            const auto& ce = gpu_frontend_check_errors(&vfs, d_tu_pch_id); const bool warn = gpu_frontend_check().warn;
            for (const auto& x : ce) {       // what the checker found; such a file went through the back end empty
                if (explained(x)) continue;
                fprintf(stderr, "gpucc: %s: %s\n", warn ? "warning" : "error", x.second.c_str());
                if (!warn) { compile_err = true; if (failed_outputs.empty() || failed_outputs.back() != w_start + x.first) failed_outputs.push_back(w_start + x.first); }
            }
            if (!fe.empty()) {
                auto& b = obj_out.errors;
                b.erase(std::remove_if(b.begin(), b.end(), explained), b.end());
                b.insert(b.begin(), fe.begin(), fe.end());
            }
        }
        // Where: the line for a name that is not declared (the checker saw its first use), else the file
        auto place = [&](const std::pair<uint32_t, std::string>& x) -> std::string {
            if (x.first >= w_count) return "?: ";
            const size_t q = x.second.find('\''), e = q == std::string::npos ? q : x.second.find('\'', q + 1);
            std::string at;
            if (e != std::string::npos && (x.second.find("undeclared") != std::string::npos || x.second.find("implicit declaration") != std::string::npos)) at = gpu_frontend_place_of(x.first, x.second.substr(q + 1, e - q - 1));
            return at.empty() ? opt.inputs[wave_order[w_start + x.first]] + ": " : at;
        };
        if (!opt.no_warnings) for (const auto& w : obj_out.warnings) fprintf(stderr, "gpucc: warning: %s%s\n", place(w).c_str(), w.second.c_str());
        for (const auto& er : obj_out.errors) {
            compile_err = true;
            if (er.first < w_count) {
                fprintf(stderr, "gpucc: error: %s%s\n", place(er).c_str(), er.second.c_str());
                failed_outputs.push_back(w_start + er.first);
            } else {
                fprintf(stderr, "gpucc: error: %s\n", er.second.c_str());
                for (uint32_t i = 0; i < w_count; i++) failed_outputs.push_back(w_start + i);
            }
        }

        double this_join_ms = 0.0;
        if (writer_thr.joinable()) {
            auto twj0 = std::chrono::high_resolution_clock::now();
            writer_thr.join();
            auto twj1 = std::chrono::high_resolution_clock::now();
            this_join_ms = std::chrono::duration<double, std::milli>(twj1 - twj0).count();
            async_wait_ms += this_join_ms;
        }
        if (do_trace) {
            double h2d_ms = std::chrono::duration<double, std::milli>(tw_s1 - tw_s0).count();
            double fe_w   = std::chrono::duration<double, std::milli>(tw_s2 - tw_s1).count();
            double fe_g   = wp.gpu_preprocess_ms + wp.gpu_lex_dfa_ms + wp.gpu_lex_tok_ms + wp.gpu_struct_idx_ms;
            double be_w   = std::chrono::duration<double, std::milli>(tw_s3 - tw_s2).count();
            double be_g   = wp.gpu_decl_pass_ms + wp.gpu_func_sort_ms + wp.gpu_func_parse_ir_ms +
                            wp.gpu_ir_opt_regalloc_ms + wp.gpu_x86_lower_ms + wp.gpu_elf_build_ms + wp.d2h_ms;
            fprintf(stderr, "[TRACE-WAVE %u] tus=%u h2d=%.2fms | FE_wall=%.2f FE_gpu=%.2f (gap=%.2fms) | BE_wall=%.2f BE_gpu+d2h=%.2f (gap=%.2fms) | join=%.2fms\n",
                    w, w_count, h2d_ms, fe_w, fe_g, fe_w - fe_g, be_w, be_g, be_w - be_g, this_join_ms);
            fflush(stderr);
        }

        auto tw0 = std::chrono::high_resolution_clock::now();
        bool wave_precreated = precreator.wait_wave(w);
        OutputSink sink;
        sink.dir_fd = (total_tus == 1 && !opt.out_file.empty()) ? -1 : out_dir_fd;
        sink.archive_path = opt.emit_archive;
        sink.paths.resize(w_count);
        sink.rel_names.resize(w_count);
        for (uint32_t i = 0; i < w_count; i++) {
            sink.paths[i] = all_out_paths[w_start + i];
            sink.rel_names[i] = all_rel_names[w_start + i];
        }
        bool append_ar = (w > 0);

        if (obj_out.async_finalize_and_write) {
            auto fn = std::move(obj_out.async_finalize_and_write);
            if (num_waves > 1) {
                writer_thr = std::thread([fn = std::move(fn), sink = std::move(sink), append_ar, &writer_err]() {
                    if (!fn(sink, append_ar)) writer_err = true;
                });
            } else {
                if (!fn(sink, append_ar)) {
                    precreator.join_all();
                    join_bg_pin();
                    if (out_dir_fd >= 0) ::close(out_dir_fd);
                    return 1;
                }
            }
        } else {
            WriteJob job;
            bool used_pinned = (obj_out.pinned_buf && obj_out.total_bytes > 0 && obj_out.total_bytes <= obj_out.pinned_cap && obj_out.elf_buf.empty());
            if (used_pinned) {
                job.base_ptr = obj_out.pinned_buf;
            } else {
                job.fallback_buf = std::move(obj_out.elf_buf);
                job.base_ptr = job.fallback_buf.data();
            }
            job.tu_off  = std::move(obj_out.tu_off);
            job.tu_size = std::move(obj_out.tu_size);
            job.sink    = std::move(sink);
            job.append_archive = append_ar;
            job.precreated = wave_precreated;

            if (num_waves > 1) {
                writer_thr = std::thread([j = std::move(job), &writer_err]() {
                    write_all_parallel(j, writer_err);
                });
            } else {
                bool e1 = false;
                write_all_parallel(job, e1);
                if (e1) {
                    precreator.join_all();
                    join_bg_pin();
                    if (out_dir_fd >= 0) ::close(out_dir_fd);
                    return 1;
                }
            }
        }
        auto tw1 = std::chrono::high_resolution_clock::now();
        wp.host_write_ms = std::chrono::duration<double, std::milli>(tw1 - tw0).count();

        tot.gpu_preprocess_ms      += wp.gpu_preprocess_ms;
        tot.gpu_lex_dfa_ms         += wp.gpu_lex_dfa_ms;
        tot.gpu_lex_tok_ms         += wp.gpu_lex_tok_ms;
        tot.gpu_struct_idx_ms      += wp.gpu_struct_idx_ms;
        tot.gpu_decl_pass_ms       += wp.gpu_decl_pass_ms;
        tot.gpu_func_sort_ms       += wp.gpu_func_sort_ms;
        tot.gpu_func_parse_ir_ms   += wp.gpu_func_parse_ir_ms;
        tot.gpu_ir_opt_regalloc_ms += wp.gpu_ir_opt_regalloc_ms;
        tot.gpu_x86_lower_ms       += wp.gpu_x86_lower_ms;
        tot.gpu_elf_build_ms       += wp.gpu_elf_build_ms;
        tot.d2h_ms                 += wp.d2h_ms;
        tot.host_write_ms          += wp.host_write_ms;
        tot.total_funcs            += wp.total_funcs;
        tot.total_tokens           += wp.total_tokens;
        tot.total_pp_bytes         += wp.total_pp_bytes;
        tot.total_code_bytes       += wp.total_code_bytes;
    }

    if (writer_thr.joinable()) {
        auto tw0 = std::chrono::high_resolution_clock::now();
        writer_thr.join();
        auto tw1 = std::chrono::high_resolution_clock::now();
        async_wait_ms += std::chrono::duration<double, std::milli>(tw1 - tw0).count();
    }
    precreator.join_all();
    if (compile_err && opt.emit_archive.empty()) {
        for (uint32_t pos : failed_outputs) {
            if (total_tus == 1 && !opt.out_file.empty()) ::unlink(all_out_paths[pos].c_str());
            else if (out_dir_fd >= 0) ::unlinkat(out_dir_fd, all_rel_names[pos].c_str(), 0);
            else ::unlink(all_out_paths[pos].c_str());
        }
    }
    if (out_dir_fd >= 0) ::close(out_dir_fd);
    tot.host_write_ms += async_wait_ms;
    if (writer_err || compile_err) {
        join_bg_pin();
        return 1;
    }

    auto wall_t1 = std::chrono::high_resolution_clock::now();
    tot.total_wall_ms = std::chrono::duration<double, std::milli>(wall_t1 - wall_t0).count();

    if (opt.profile) {
        double gpu_total = pch_build_ms + tot.gpu_preprocess_ms + tot.gpu_lex_dfa_ms + tot.gpu_lex_tok_ms +
                           tot.gpu_struct_idx_ms + tot.gpu_decl_pass_ms + tot.gpu_func_sort_ms +
                           tot.gpu_func_parse_ir_ms + tot.gpu_ir_opt_regalloc_ms +
                           tot.gpu_x86_lower_ms + tot.gpu_elf_build_ms;
        uint32_t npchs = active_pch ? active_pch->num_pchs : 0u;
        printf("[gpucc profile] Arch=%s TUs=%u Waves=%u Funcs=%u Tokens=%u PP=%.2fMB Code=%.1fKB%s%s\n",
               arch_name, tot.total_tus, num_waves, tot.total_funcs, tot.total_tokens,
               tot.total_pp_bytes / 1048576.0, tot.total_code_bytes / 1024.0,
               npchs ? " [Multi-PCH]" : "",
               daemon ? " [Daemon]" : "");
        if (opt.arch == ARCH_D_IR_PIPELINE) {
            if (npchs > 0) {
                printf("  HostVFS+H2D=%.2fms | PCH(%u)=%.2fms | PP=%.2fms | DFA=%.2fms | Tok=%.2fms | Idx=%.2fms | Decl=%.2fms | Sort=%.2fms | ParseIR=%.2fms | OptRA=%.2fms | Lower=%.2fms | ELF=%.2fms | D2H=%.2fms | Disk=%.2fms\n",
                       tot.host_vfs_ms, npchs, pch_build_ms, tot.gpu_preprocess_ms, tot.gpu_lex_dfa_ms, tot.gpu_lex_tok_ms,
                       tot.gpu_struct_idx_ms, tot.gpu_decl_pass_ms, tot.gpu_func_sort_ms,
                       tot.gpu_func_parse_ir_ms, tot.gpu_ir_opt_regalloc_ms, tot.gpu_x86_lower_ms,
                       tot.gpu_elf_build_ms, tot.d2h_ms, tot.host_write_ms);
            } else {
                printf("  HostVFS+H2D=%.2fms | PP=%.2fms | DFA=%.2fms | Tok=%.2fms | Idx=%.2fms | Decl=%.2fms | Sort=%.2fms | ParseIR=%.2fms | OptRA=%.2fms | Lower=%.2fms | ELF=%.2fms | D2H=%.2fms | Disk=%.2fms\n",
                       tot.host_vfs_ms, tot.gpu_preprocess_ms, tot.gpu_lex_dfa_ms, tot.gpu_lex_tok_ms,
                       tot.gpu_struct_idx_ms, tot.gpu_decl_pass_ms, tot.gpu_func_sort_ms,
                       tot.gpu_func_parse_ir_ms, tot.gpu_ir_opt_regalloc_ms, tot.gpu_x86_lower_ms,
                       tot.gpu_elf_build_ms, tot.d2h_ms, tot.host_write_ms);
            }
        } else {
            printf("  HostVFS+H2D=%.2fms | PP=%.2fms | DFA=%.2fms | Tok=%.2fms | Idx=%.2fms | Decl=%.2fms | Sort=%.2fms | Codegen=%.2fms | ELF=%.2fms | D2H=%.2fms | Disk=%.2fms\n",
                   tot.host_vfs_ms, tot.gpu_preprocess_ms, tot.gpu_lex_dfa_ms, tot.gpu_lex_tok_ms,
                   tot.gpu_struct_idx_ms, tot.gpu_decl_pass_ms, tot.gpu_func_sort_ms,
                   tot.gpu_func_parse_ir_ms, tot.gpu_elf_build_ms, tot.d2h_ms, tot.host_write_ms);
        }
        printf("  GPU_Total=%.2fms | Wall_Total=%.2fms\n", gpu_total, tot.total_wall_ms);
    }

    fflush(stdout);
    fflush(stderr);

    if (daemon) {
        // Release any non-cached local PCH; keep daemon->cached_pch, vfs_snap, VRAM pools, TokenStreamSoA, pinned buffers hot!
        if (local_pch_ctx.num_pchs > 0) gpu_release_multi_pch(local_pch_ctx);
        return 0;
    }

    // Fast teardown on cold start (skips ~100-170ms of CUDA context/pool teardown & C++ static destructors!)
    if (!getenv("GPUCC_CLEAN_EXIT")) {
        _exit(0);
    }

    join_bg_pin();
    if (local_ts.d_src) cudaFree(local_ts.d_src);
    if (local_ts.d_kind) {
        cudaFree(local_ts.d_kind); cudaFree(local_ts.d_off); cudaFree(local_ts.d_len); cudaFree(local_ts.d_val);
        cudaFree(local_ts.d_flags); cudaFree(local_ts.d_match); cudaFree(local_ts.d_depth); cudaFree(local_ts.d_line);
    }
    if (d_tu_pch_id) cudaFree(d_tu_pch_id);
    gpu_release_multi_pch(local_pch_ctx);
    cudaFree(d_tus);
    if (h_pinned[0]) { if (h_pinned_registered) cudaHostUnregister(h_pinned[0]); if (h_pinned_is_mmap) ::munmap(h_pinned[0], h_pinned_cap); else cudaFreeHost(h_pinned[0]); }
    if (h_pinned[1]) { if (h_pinned_registered) cudaHostUnregister(h_pinned[1]); if (h_pinned_is_mmap) ::munmap(h_pinned[1], h_pinned_cap); else cudaFreeHost(h_pinned[1]); }
    gpu_arch_d_release_pool();
    gpu_frontend_release_cache();
    HostVfsBuilder::free_gpu(vfs);
    return 0;
}

// ============================================================
// Resident GPU Compiler Daemon & Ultra-Fast Unix-Socket Client
// Turns 400-570ms CUDA startup into <0.5ms IPC!
// ============================================================
static constexpr uint32_t DAEMON_MAGIC = 0x47505543u; // "GPUC"
static constexpr uint32_t DCMD_COMPILE = 1u;
static constexpr uint32_t DCMD_STOP    = 2u;

static std::string default_daemon_sock() {
    if (const char* e = getenv("GPUCC_DAEMON_SOCK")) {
        if (e[0]) return std::string(e);
    }
    char buf[128];
    snprintf(buf, sizeof(buf), "/tmp/gpucc_daemon_%u.sock", (unsigned)getuid());
    return std::string(buf);
}

static bool write_all_fd(int fd, const void* buf, size_t n) {
    const uint8_t* p = (const uint8_t*)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t w = ::write(fd, p + done, n - done);
        if (w < 0) { if (errno == EINTR) continue; return false; }
        if (w == 0) return false;
        done += (size_t)w;
    }
    return true;
}

static bool read_all_fd(int fd, void* buf, size_t n) {
    uint8_t* p = (uint8_t*)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t r = ::read(fd, p + done, n - done);
        if (r < 0) { if (errno == EINTR) continue; return false; }
        if (r == 0) return false;
        done += (size_t)r;
    }
    return true;
}

static void write_u32(std::vector<uint8_t>& b, uint32_t v) {
    uint8_t t[4] = {(uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24)};
    b.insert(b.end(), t, t + 4);
}
static void write_str(std::vector<uint8_t>& b, const std::string& s) {
    write_u32(b, (uint32_t)s.size());
    b.insert(b.end(), s.begin(), s.end());
}

static bool read_u32_fd(int fd, uint32_t& out) {
    uint8_t t[4];
    if (!read_all_fd(fd, t, 4)) return false;
    out = (uint32_t)t[0] | ((uint32_t)t[1] << 8) | ((uint32_t)t[2] << 16) | ((uint32_t)t[3] << 24);
    return true;
}
static bool read_str_fd(int fd, std::string& out) {
    uint32_t len = 0;
    if (!read_u32_fd(fd, len) || len > (64u << 20)) return false;
    out.resize(len);
    if (len > 0 && !read_all_fd(fd, &out[0], len)) return false;
    return true;
}

static int connect_daemon_sock(const std::string& sock_path) {
    int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (sock_path.size() >= sizeof(addr.sun_path)) { ::close(fd); return -1; }
    memcpy(addr.sun_path, sock_path.c_str(), sock_path.size() + 1);
    if (::connect(fd, (struct sockaddr*)&addr, sizeof(addr)) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

// Environment variables that travel from the client to the daemon with every request (the server
// clears them all first, so a request never sees another request's or the server's own values):
// the ones the driver reads per compile, plus everything that changes the target table.
static const std::vector<const char*>& daemon_env_keys() {
    static const std::vector<const char*> keys = []() {
        std::vector<const char*> k = {
            "GPUCC_TRACE", "GPUCC_NO_PCH", "GPUCC_MAX_PCHS", "GPUCC_NO_COMP_PCH",
            "GPUCC_KEEP_ASM", "GPUCC_NO_INPROC_ASM", "GPUCC_NO_TAIL_SCHED", "GPUCC_DISK_THREADS",
            "GPUCC_INLINE_SMALL", "GPUCC_INLINE_LOOPS", "GPUCC_FE_OFF", "GPUCC_VECTORIZE", "GPUCC_VECTOR_FP_REASSOC",
            "GPUCC_VECTOR_UNROLL", "GPUCC_VECTOR_COPY", "GPUCC_ONECALL", "GPUCC_RANGECUT", "GPUCC_PGO", "GPUCC_PGO_COLD_CONF",
        };
        size_t n = 0; const char* const* t = target_env_names(n);
        k.insert(k.end(), t, t + n);
        return k;
    }();
    return keys;
}

static int run_daemon_client(int argc, char** argv, const std::string& sock_path, bool stop_cmd) {
    int fd = connect_daemon_sock(sock_path);
    if (fd < 0 && !stop_cmd) {
        // Auto-spawn detached resident daemon in background!
        char exe_path[4096];
        ssize_t el = ::readlink("/proc/self/exe", exe_path, sizeof(exe_path) - 1);
        if (el > 0) {
            exe_path[el] = '\0';
            pid_t pid = ::fork();
            if (pid == 0) {
                ::setsid();
                int devnull = ::open("/dev/null", O_RDWR);
                if (devnull >= 0) {
                    ::dup2(devnull, STDIN_FILENO);
                    ::dup2(devnull, STDOUT_FILENO);
                    ::dup2(devnull, STDERR_FILENO);
                    if (devnull > 2) ::close(devnull);
                }
                ::unsetenv("GPUCC_DAEMON");
                char* dargv[] = { exe_path, (char*)"--daemon", (char*)"--daemon-sock", (char*)sock_path.c_str(), nullptr };
                ::execv(exe_path, dargv);
                _exit(127);
            }
            // Wait up to 10s for daemon socket to come up
            for (int tries = 0; tries < 2000; tries++) {
                usleep(5000);
                fd = connect_daemon_sock(sock_path);
                if (fd >= 0) break;
            }
        }
    }
    if (fd < 0) {
        if (stop_cmd) return 0; // already stopped
        fprintf(stderr, "gpucc --client: cannot connect to daemon at %s\n", sock_path.c_str());
        return 1;
    }

    std::vector<uint8_t> req;
    req.reserve(1024);
    write_u32(req, DAEMON_MAGIC);
    write_u32(req, stop_cmd ? DCMD_STOP : DCMD_COMPILE);

    if (!stop_cmd) {
        char cwdbuf[4096];
        std::string cwd = ::getcwd(cwdbuf, sizeof(cwdbuf)) ? cwdbuf : ".";
        write_str(req, cwd);

        std::vector<std::pair<std::string, std::string>> envs;
        for (const char* k : daemon_env_keys()) {
            if (const char* v = getenv(k)) envs.emplace_back(k, v);
        }
        write_u32(req, (uint32_t)envs.size());
        for (const auto& kv : envs) { write_str(req, kv.first); write_str(req, kv.second); }

        write_u32(req, (uint32_t)argc);
        for (int i = 0; i < argc; i++) write_str(req, argv[i]);
    }

    if (!write_all_fd(fd, req.data(), req.size())) {
        ::close(fd);
        return 1;
    }

    uint32_t rc_u = 1;
    std::string out_s, err_s;
    if (!read_u32_fd(fd, rc_u) || !read_str_fd(fd, out_s) || !read_str_fd(fd, err_s)) {
        ::close(fd);
        return 1;
    }
    ::close(fd);
    if (!out_s.empty()) write_all_fd(STDOUT_FILENO, out_s.data(), out_s.size());
    if (!err_s.empty()) write_all_fd(STDERR_FILENO, err_s.data(), err_s.size());
    _exit((int)(int32_t)rc_u);
}

static int run_compile_and_link(const CliOpts& opt, DaemonState* daemon);

static int run_daemon_server(const std::string& sock_path) {
    signal(SIGPIPE, SIG_IGN);
    setenv("CUDA_MODULE_LOADING", "LAZY", 0);

    DaemonState daemon;
    daemon.init_once();

    ::unlink(sock_path.c_str());
    int srv = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (srv < 0) { perror("gpucc --daemon socket"); return 1; }
    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (sock_path.size() >= sizeof(addr.sun_path)) {
        fprintf(stderr, "gpucc --daemon: socket path too long\n");
        ::close(srv);
        return 1;
    }
    memcpy(addr.sun_path, sock_path.c_str(), sock_path.size() + 1);
    if (::bind(srv, (struct sockaddr*)&addr, sizeof(addr)) != 0) {
        perror("gpucc --daemon bind");
        ::close(srv);
        return 1;
    }
    if (::listen(srv, 64) != 0) {
        perror("gpucc --daemon listen");
        ::close(srv);
        return 1;
    }

    int orig_out = ::dup(STDOUT_FILENO);
    int orig_err = ::dup(STDERR_FILENO);
    int mf_out = (int)::syscall(SYS_memfd_create, "gpucc_out", 0);
    int mf_err = (int)::syscall(SYS_memfd_create, "gpucc_err", 0);

    while (true) {
        int cfd = ::accept(srv, nullptr, nullptr);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        uint32_t magic = 0, cmd = 0;
        if (!read_u32_fd(cfd, magic) || magic != DAEMON_MAGIC || !read_u32_fd(cfd, cmd)) {
            ::close(cfd);
            continue;
        }
        if (cmd == DCMD_STOP) {
            std::vector<uint8_t> resp;
            write_u32(resp, 0);
            write_str(resp, "");
            write_str(resp, "");
            write_all_fd(cfd, resp.data(), resp.size());
            ::close(cfd);
            break;
        }
        if (cmd != DCMD_COMPILE) { ::close(cfd); continue; }

        std::string cwd;
        uint32_t nenv = 0, rargc = 0;
        if (!read_str_fd(cfd, cwd) || !read_u32_fd(cfd, nenv)) { ::close(cfd); continue; }
        std::vector<std::pair<std::string, std::string>> envs(nenv);
        bool ok = true;
        for (uint32_t i = 0; i < nenv && ok; i++) ok = read_str_fd(cfd, envs[i].first) && read_str_fd(cfd, envs[i].second);
        if (ok) ok = read_u32_fd(cfd, rargc);
        std::vector<std::string> args(rargc);
        for (uint32_t i = 0; i < rargc && ok; i++) ok = read_str_fd(cfd, args[i]);
        if (!ok) { ::close(cfd); continue; }

        // Apply client env & cwd
        for (const char* k : daemon_env_keys()) ::unsetenv(k);
        for (const auto& kv : envs) ::setenv(kv.first.c_str(), kv.second.c_str(), 1);
        if (!cwd.empty()) { int cr = ::chdir(cwd.c_str()); (void)cr; }

        // Capture stdout & stderr into persistent zero-deadlock in-RAM memfds (zero memfd_create per call!)
        if (::ftruncate(mf_out, 0) != 0) {}
        ::lseek(mf_out, 0, SEEK_SET);
        if (::ftruncate(mf_err, 0) != 0) {}
        ::lseek(mf_err, 0, SEEK_SET);
        fflush(stdout); fflush(stderr);
        ::dup2(mf_out, STDOUT_FILENO);
        if (!getenv("GPUCC_DAEMON_DEBUG")) ::dup2(mf_err, STDERR_FILENO);

        std::vector<char*> cargv(rargc);
        for (uint32_t i = 0; i < rargc; i++) cargv[i] = &args[i][0];
        CliOpts opt;
        int rc = 1;
        if (!cli_target_begin(opt)) {
            rc = 1;
        } else if (!parse_cli_opts((int)rargc, cargv.data(), opt)) {
            if (!opt.target_err.empty()) fprintf(stderr, "gpucc: --target: %s\n", opt.target_err.c_str());
            else print_usage(opt.show_help ? stdout : stderr);
            rc = opt.show_help ? 0 : 1;
        } else {
            cli_target_finish(opt);
            if (opt.print_target) { target_print(opt.target, stdout); rc = 0; }
            else rc = run_compile_and_link(opt, &daemon);
        }

        fflush(stdout); fflush(stderr);
        ::dup2(orig_out, STDOUT_FILENO);
        ::dup2(orig_err, STDERR_FILENO);

        auto read_memfd = [](int mfd) -> std::string {
            off_t sz = ::lseek(mfd, 0, SEEK_END);
            std::string s;
            if (sz > 0) {
                s.resize((size_t)sz);
                ::lseek(mfd, 0, SEEK_SET);
                read_all_fd(mfd, &s[0], (size_t)sz);
            }
            return s;
        };
        std::string out_s = read_memfd(mf_out);
        std::string err_s = read_memfd(mf_err);

        std::vector<uint8_t> resp;
        resp.reserve(16 + out_s.size() + err_s.size());
        write_u32(resp, (uint32_t)(int32_t)rc);
        write_str(resp, out_s);
        write_str(resp, err_s);
        write_all_fd(cfd, resp.data(), resp.size());
        ::close(cfd);
    }

    ::close(srv);
    ::unlink(sock_path.c_str());
    _exit(0);
}

// Can small pointers be chosen for this command? Every byte of the program must be in the inputs.
static bool ptr32_whole_program(const CliOpts& opt) {
    if (opt.ptr32_auto == 0 || (opt.ptr32_auto < 0 && opt.opt_level0) || opt.ptr32_form == P32_OFF || !opt.strict_aliasing || opt.arch != ARCH_D_IR_PIPELINE) return false;
    if (!opt.link_inputs.empty() || opt.prof_instrument || !opt.gpu_kernel_files.empty() || opt.idle_cores || opt.freestanding) return false;
    if (opt.inputs.size() > opt.batch_size || !std::filesystem::exists(offload_lib_dir() + "/libgpucc_ptr32_34g.a")) return false;
    for (const auto& i : opt.inputs) if (!has_suffix(i, ".c")) return false;
    for (const auto& f : opt.link_flags) if (f != "-lm" && f != "-lc" && f != "-lpthread" && f != "-pthread" && f != "-no-pie" && f.compare(0, 2, "-L") != 0) return false;
    return true;
}

static int run_compile_and_link(const CliOpts& opt, DaemonState* daemon) {
    if (opt.pp_only || opt.deps_only) return run_compile(opt, daemon);
    bool auto_link = !opt.compile_only && opt.out_dir.empty() && opt.emit_archive.empty() &&
                     !has_suffix(opt.out_file, ".o");
    if (!auto_link) {
        return run_compile(opt, daemon);
    }

    static std::atomic<uint64_t> link_seq{0};
    std::string tmp_dir = "/tmp/gpucc_link_" + std::to_string(::getpid()) + "_" +
                          std::to_string(link_seq.fetch_add(1, std::memory_order_relaxed));
    CliOpts comp_opt = opt;
    comp_opt.compile_only = true;
    comp_opt.idle_linked = std::find(opt.link_flags.begin(), opt.link_flags.end(), "-shared") == opt.link_flags.end();
    comp_opt.out_file.clear(); if (opt.deps) comp_opt.dep_link = opt.out_file.empty() ? "a.out" : opt.out_file;
    comp_opt.out_dir = tmp_dir;
    if (opt.prof_instrument || opt.prof_use_auto) comp_opt.prof_dir = prof_dir_of(opt.out_file);
    g_doomed_dir = tmp_dir;

    // Prevent run_compile from calling _exit(0) before we invoke the linker
    bool had_clean_exit = (getenv("GPUCC_CLEAN_EXIT") != nullptr);
    if (!daemon && !had_clean_exit) setenv("GPUCC_CLEAN_EXIT", "1", 1);
    comp_opt.ptr32_whole = ptr32_whole_program(opt);
    if (opt.only_if_taken) { if (!comp_opt.ptr32_whole) _exit(77); g_step_dir = tmp_dir; }
    int rc = opt.inputs.empty() ? 0 : run_compile(comp_opt, daemon);
    if (rc != 0 && gpu_frontend_ptr32().taken && gpu_frontend_check_errors().empty()) {
        // The selection hands the compiler text it can refuse (a use of a member the selection misjudged): then without it.
        fprintf(stderr, "gpucc: ptr32: compiling again without small pointers\n");
        comp_opt.ptr32_whole = false;
        rc = run_compile(comp_opt, daemon);
    }
    if (!daemon && !had_clean_exit) unsetenv("GPUCC_CLEAN_EXIT");

    if (rc == 0) {
        std::unordered_map<std::string, int> stem_counts;
        for (const auto& p : comp_opt.inputs) stem_counts[fast_stem(p)]++;
        std::vector<std::string> objs;
        objs.reserve(comp_opt.inputs.size());
        for (uint32_t i = 0; i < (uint32_t)comp_opt.inputs.size(); i++) {
            std::string full, rel;
            make_obj_names(comp_opt.inputs[i], tmp_dir, i, stem_counts[fast_stem(comp_opt.inputs[i])] > 1, full, rel);
            objs.push_back(std::move(full));
        }

        std::string exe_out = opt.out_file.empty() ? "a.out" : opt.out_file;
        std::vector<std::string> args = { "cc" };
        for (const auto& o : objs) args.push_back(o);
        for (const auto& li : opt.link_inputs) args.push_back(li);
        if (opt.prof_instrument) args.push_back(resolve_prof_rt());   // cc compiles the profile writer
        args.push_back("-o");
        args.push_back(exe_out);
        for (const auto& lf : opt.link_flags) args.push_back(lf);
        if (opt.idle_cores) {
            args.push_back(idle_lib_dir() + "/libgpucc_idle.a");
            args.push_back("-lpthread");
        }
        {   // 32-bit pointers: the library (it replaces malloc) only for a program with an object that asks for it
            std::vector<std::string> in = objs; in.insert(in.end(), opt.link_inputs.begin(), opt.link_inputs.end());
            std::string lib;
            if (!ptr32_library(in, lib)) return 1;
            if (comp_opt.ptr32_whole && gpu_frontend_ptr32().taken) {
                lib = offload_lib_dir() + (gpu_frontend_ptr32().unit4 ? "/libgpucc_ptr32_10g.a" : "/libgpucc_ptr32_34g.a");
                args.push_back("-Wl,-u,malloc");                 // (the archive comes last; the program may never name malloc itself)
                args.push_back("-no-pie");                       // static objects and functions then lie where a small pointer is the address
            }
            if (!lib.empty()) args.push_back(lib);
        }
        {   // The run-time library goes in only when some object can use it. It is linked statically: the
            // program needs no file of gpucc's to start. Shared objects and static programs do without
            // (a static program cannot load the GPU libraries); their nests run their own loops, or use
            // the library of the program that loads them.
            bool stat = false, shared = false, want = !opt.gpu_kernel_files.empty();
            for (const auto& lf : opt.link_flags) { stat |= lf == "-static" || lf == "-static-pie"; shared |= lf == "-shared"; }
            if (!want && offload_on(opt) && !stat && !shared) {
                for (const auto& o : objs) want = want || has_offload_nest(o);
                for (const auto& li : opt.link_inputs) want = want || (!has_suffix(li, ".so") && has_offload_nest(li));
            }
            const std::string lib = offload_lib_dir() + "/libgpucc_offload.o";
            if (want && ::access(lib.c_str(), R_OK) == 0) {
                args.push_back(lib);
                if (!opt.gpu_kernel_files.empty()) args.push_back(offload_lib_dir() + "/libgpucc_offload_kernel.o");   // their route is a file of its own
                args.push_back("-ldl");
                args.push_back("-lpthread");
            } else if (want && opt.gpu_offload == 1) {
                fprintf(stderr, "gpucc: warning: -fgpu-offload: %s not found (runtime/build.sh makes it); the program will not use the GPU\n", lib.c_str());
            }
        }

        std::vector<char*> argv_c;
        argv_c.reserve(args.size() + 1);
        for (auto& s : args) argv_c.push_back(&s[0]);
        argv_c.push_back(nullptr);

        pid_t pid = ::fork();
        if (pid == 0) {
            ::execvp("cc", argv_c.data());
            perror("gpucc: failed to invoke linker (cc)");
            _exit(127);
        } else if (pid > 0) {
            int status = 0;
            ::waitpid(pid, &status, 0);
            rc = (WIFEXITED(status)) ? WEXITSTATUS(status) : 1;
        } else {
            perror("gpucc: fork failed");
            rc = 1;
        }
    }

    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    g_doomed.clear(); g_doomed_dir.clear();
    if (!daemon && !had_clean_exit) _exit(rc);
    return rc;
}

// -fllm-rewrite[=dir] and -fllm-update=<units.json> (docs/llm-flags.md) are opt-in and handled by
// scripts/llmq/llm_driver.py, which calls gpucc again without them. Nothing of it runs, and no model is
// ever contacted, unless one of the two is on the command line. Returns only when neither is, or on error.
static int run_llm_driver(int argc, char** argv) {
    std::string mode, val; std::vector<std::string> rest;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        std::string m, v;
        if (a == "-fllm-rewrite") m = "rewrite";
        else if (a.rfind("-fllm-rewrite=", 0) == 0) { m = "rewrite"; v = a.substr(14); }
        else if (a.rfind("-fllm-update=", 0) == 0) { m = "update"; v = a.substr(13); }
        else if (a.rfind("-fllm-", 0) == 0) { fprintf(stderr, "gpucc: error: unknown option %s\n", a.c_str()); return 1; }
        else { rest.push_back(a); continue; }
        if (!mode.empty() && mode != m) { fprintf(stderr, "gpucc: error: -fllm-rewrite and -fllm-update are separate steps\n"); return 1; }
        mode = m; val = v;
    }
    if (mode.empty()) return -1;
    char exe[4096]; const ssize_t n = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (n <= 0) { fprintf(stderr, "gpucc: error: cannot find the gpucc executable\n"); return 1; }
    exe[n] = 0;
    const char* td = getenv("GPUCC_LLM_TOOLS");      // default: <directory of gpucc>/../scripts
    std::string tool = td ? std::string(td) : std::string(exe, strrchr(exe, '/') - exe) + "/../scripts";
    tool += "/llmq/llm_driver.py";
    if (access(tool.c_str(), R_OK) != 0) { fprintf(stderr, "gpucc: error: -fllm-*: %s not found (set GPUCC_LLM_TOOLS)\n", tool.c_str()); return 1; }
    std::vector<std::string> cmd = { "python3", tool, mode, exe, val };
    cmd.insert(cmd.end(), rest.begin(), rest.end());
    std::vector<char*> av; for (auto& c : cmd) av.push_back(&c[0]); av.push_back(nullptr);
    alarm(0);                                        // a pending alarm would survive the exec
    execvp(av[0], av.data());
    fprintf(stderr, "gpucc: error: -fllm-*: cannot run python3\n");
    return 1;
}

extern "C" unsigned long getauxval(unsigned long);
// Which gpucc: another one may preprocess or compile differently. Its build id, which a copy keeps; without one there are no recipes.
static std::string step_version(std::string& exe) {
    char p[4096]; const ssize_t n = readlink("/proc/self/exe", p, sizeof p - 1); if (n > 0) exe.assign(p, (size_t)n);
    std::string id;
    struct Phdr { uint32_t type, flags; uint64_t off, vaddr, paddr, filesz, memsz, align; };       // (<elf.h> clashes with names in gpucc)
    const Phdr* ph = (const Phdr*)getauxval(3); const size_t np = (size_t)getauxval(5);          // AT_PHDR, AT_PHNUM: of this program
    uint64_t base = 0; for (size_t i = 0; ph && i < np; i++) if (ph[i].type == 6) base = (uint64_t)ph - ph[i].vaddr;
    for (size_t i = 0; ph && i < np; i++) if (ph[i].type == 4) {                                   // PT_NOTE
        const char *q = (const char*)(base + ph[i].vaddr), *e = q + ph[i].memsz;
        while (q + 12 <= e && id.empty()) {
            uint32_t h[3]; memcpy(h, q, 12); const char *name = q + 12, *data = name + ((h[0] + 3) & ~3u); if (data + h[1] > e) break;
            if (h[2] == 3 && h[0] == 4 && memcmp(name, "GNU", 4) == 0) { char x[3]; for (uint32_t k = 0; k < h[1]; k++) { snprintf(x, sizeof x, "%02x", (unsigned char)data[k]); id += x; } }
            q = data + ((h[1] + 3) & ~3u);
        }
    }
    return exe.empty() ? "" : id;
}
static int link_step_main(int argc, char** argv, const CliOpts& opt) {
    setenv("GPUCC_CLEAN_EXIT", "1", 1);      // (run_compile* come back)
    const bool rep = getenv("GPUCC_LINK_STEP_REPORT") != nullptr;
    auto no = [&](const std::string& why) { if (rep) fprintf(stderr, "gpucc: link step: the plain program stays: %s\n", why.c_str()); return 0; };
    std::string exe; const std::string version = step_version(exe); std::error_code ec;
    const std::string cwd = std::filesystem::current_path(ec).string();
    if (opt.compile_only && opt.inputs.size() == 1 && opt.out_dir.empty() && opt.emit_archive.empty()) {
        // (the same conditions as in ptr32_whole_program)
        const bool off = opt.asm_out || opt.ptr32_auto == 0 || (opt.ptr32_auto < 0 && opt.opt_level0) || opt.ptr32_form != P32_34G || !opt.strict_aliasing || opt.arch != ARCH_D_IR_PIPELINE || opt.prof_instrument || opt.gpu_offload == 1 ||
                         !opt.gpu_kernel_files.empty() || opt.idle_cores || opt.freestanding;
        if (off) return run_compile(opt, nullptr);      // nothing for the link step
        g_link_step = true;
        const int rc = run_compile(opt, nullptr); if (rc != 0) return rc;
        const std::string out = opt.out_file.empty() ? fast_stem(opt.inputs[0]) + ".o" : opt.out_file; std::string o, t;
        gpucc_link::Place at; at.dir = at.norm(std::filesystem::absolute(out, ec).parent_path().string()); at.own = at.norm(std::filesystem::absolute(opt.builtin_inc, ec).string());
        const char* h = getenv("HOME"); const std::string home = h ? h : "";
        gpucc_link::Recipe r; r.version = version; r.may = gpu_frontend_ptr32().may; r.never = gpu_frontend_ptr32().never; r.stop = gpu_frontend_ptr32().stop.empty() ? "" : "a file is not understood"; bool all = !version.empty() && at.out(cwd, r.dir) && at.arg_out(opt.inputs[0], true, home, r.src), path = false;
        for (int i = 1; i < argc; i++) {
            const std::string a = argv[i];
            if (a == "-o" || a == "-MF" || a == "-MT" || a == "-MQ") { i++; continue; }
            if (a == "-c" || a == opt.inputs[0] || a.compare(0, 2, "-M") == 0 || a.compare(0, 2, "-W") == 0) continue;
            all = all && at.arg_out(a, path, home, t); r.opts.push_back(t); path = a == "-I" || a == "-isystem" || a == "-iquote" || a == "-include" || a == "-idirafter";
        }
        for (const auto& f : g_read_files) if (!f.empty() && std::filesystem::is_regular_file(f, ec)) { all = all && at.out(std::filesystem::absolute(f, ec).string(), t); r.files.push_back(t); }      // (gpucc's own built-in text is no file)
        std::sort(r.files.begin(), r.files.end()); r.files.erase(std::unique(r.files.begin(), r.files.end()), r.files.end());      // (found by several threads)
        std::map<std::string, uint64_t> seen; std::string bad; all = all && r.measure(at, seen, r.sum, bad);
        if (all && r.sound() && gpucc_link::read_file(out, o) && gpucc_link::add_section(o, gpucc_link::SECTION, r.text())) {
            const std::string t = out + ".step" + std::to_string(getpid());      // whole or not at all
            std::ofstream f(t, std::ios::binary); f << o; f.close();
            if (!f || rename(t.c_str(), out.c_str()) != 0) unlink(t.c_str());
        } else no("no recipe for " + out);
        return 0;
    }
    const int rc = run_compile_and_link(opt, nullptr);
    if (rc != 0 || opt.compile_only || !opt.inputs.empty() || opt.link_inputs.empty()) return rc;
    // The plain program is there. From here on every way out leaves it as it is.
    for (const auto& f : opt.link_flags) if (f != "-lm" && f != "-lc" && f != "-lpthread" && f != "-pthread" && f != "-no-pie" && f.compare(0, 2, "-L") != 0) return no("the option " + f);
    std::vector<gpucc_link::Recipe> rs; std::vector<gpucc_link::Place> at; std::string why; bool archive = false;
    auto add = [&](const gpucc_link::Recipe& r, const std::string& p) {
        gpucc_link::Place a; a.dir = a.norm(std::filesystem::absolute(p, ec).parent_path().string()); a.own = a.norm(std::filesystem::absolute(opt.builtin_inc, ec).string()); rs.push_back(r); at.push_back(a);
    };
    for (const auto& p : opt.link_inputs) {
        std::string o; if (!gpucc_link::read_file(p, o)) return no(p + " cannot be read");
        gpucc_link::Recipe r;
        if (has_suffix(p, ".a")) { archive = true; continue; }
        if (!gpucc_link::recipe_of(o, r)) return no(p + " has no recipe"); add(r, p);
    }
    if (archive) {                           // does any member have something to gain with? If not, it does not matter which went in.
        bool gain = gpucc_link::born(rs);
        for (const auto& p : opt.link_inputs) if (!gain && has_suffix(p, ".a")) {
            std::string o; gpucc_link::read_file(p, o); std::vector<std::pair<std::string, std::string_view>> M; if (!gpucc_link::members(o, M)) return no(p + " is not understood");
            std::vector<gpucc_link::Recipe> all; for (const auto& m : M) { gpucc_link::Recipe r; if (gpucc_link::recipe_of(m.second, r)) all.push_back(r); }
            gain = gpucc_link::born(all);
        }
        if (!gain) return no("no structure in it can gain");
    }
    if (archive) {                           // which members went in: the linker says so
        std::string cmd = "cc"; auto q = [&](const std::string& s) { cmd += " '"; for (char c : s) if (c == '\'') cmd += "'\\''"; else cmd += c; cmd += "'"; };
        for (const auto& p : opt.link_inputs) q(p); for (const auto& f : opt.link_flags) q(f);
        cmd += " -o /dev/null -Wl,-t,-t 2>/dev/null"; std::string t; char b[4096];
        FILE* f = popen(cmd.c_str(), "r"); if (!f) return no("the linker cannot be asked"); while (size_t n = fread(b, 1, sizeof b, f)) t.append(b, n); if (pclose(f) != 0) return no("the linker cannot be asked");
        for (const auto& p : opt.link_inputs) if (has_suffix(p, ".a")) {
            std::string o; gpucc_link::read_file(p, o); std::vector<std::pair<std::string, std::string_view>> M; if (!gpucc_link::members(o, M)) return no(p + " is not understood");
            for (const auto& m : M) if (("\n" + t).find("\n(" + p + ")" + m.first + "\n") != std::string::npos || ("\n" + t).find("\n" + p + "(" + m.first + ")\n") != std::string::npos) {
                gpucc_link::Recipe r; if (!gpucc_link::recipe_of(m.second, r)) return no(m.first + " in " + p + " has no recipe"); add(r, p);      // (the objects lay where the archive is, or their paths lead nowhere)
            }
        }
    }
    for (const auto& r : rs) if (!r.stop.empty()) return no(r.stop);
    if (!gpucc_link::can_gain(rs)) return no("no structure in it can gain");      // (from the recipes alone: most programs end here)
    std::map<std::string, uint64_t> seen;
    for (size_t i = 0; i < rs.size(); i++) {
        gpucc_link::Recipe& r = rs[i]; const std::string name = r.src.substr(r.src.rfind('/') + 1);
        if (r.version != version) return no(name + " was compiled by another gpucc");
        if (!r.current(at[i], seen, why)) return no(why);
        r.dir = at[i].in(r.dir); r.src = at[i].arg_in(r.src); for (auto& o : r.opts) o = at[i].arg_in(o);      // from here on as they were given
        if (r.opts != rs[0].opts) return no(name + " was compiled with other options than " + rs[0].src);
        if (r.dir != rs[0].dir) return no(name + " was compiled in another directory than " + rs[0].src);
    }
    std::string prog = opt.out_file.empty() ? "a.out" : opt.out_file; if (prog[0] != '/') prog = cwd + "/" + prog;
    const std::string tmp = prog + ".step" + std::to_string(getpid());
    std::vector<std::string> args = {exe, "--gpucc-only-if-taken"}; args.insert(args.end(), rs[0].opts.begin(), rs[0].opts.end());
    for (auto& r : rs) args.push_back(r.src); for (const auto& f : opt.link_flags) args.push_back(f); args.push_back("-o"); args.push_back(tmp);
    std::vector<char*> av; for (auto& s : args) av.push_back(&s[0]); av.push_back(nullptr);
    fflush(stderr); const pid_t pid = fork();
    if (pid == 0) {
        unsetenv("GPUCC_LINK_STEP"); unsetenv("GPUCC_CLEAN_EXIT"); unsetenv("GPUCC_GPU_LOCK");      // (the GPU is ours already: this process waits for the child)
        if (chdir(rs[0].dir.c_str()) != 0) _exit(1);
        if (!rep) { const int z = open("/dev/null", O_WRONLY); if (z >= 0) { dup2(z, 1); dup2(z, 2); } }
        execv(exe.c_str(), av.data()); _exit(127);
    }
    int st = -1; if (pid < 0 || waitpid(pid, &st, 0) != pid) st = -1;
    const int s = st >= 0 && WIFEXITED(st) ? WEXITSTATUS(st) : -1;
    if (s == 0 && rename(tmp.c_str(), prog.c_str()) == 0) { if (rep) fprintf(stderr, "gpucc: link step: %s compiled again as a whole, %zu files\n", prog.c_str(), rs.size()); return 0; }
    unlink(tmp.c_str()); return no(s == 77 ? "nothing to gain in it" : "the compile of the whole did not succeed");
}

// Assembler sources: x.S through the preprocessor (this program with -E), then both to `as`. -1: there is something left to compile or link; else the exit status.
static int run_cmd(const std::vector<std::string>& args) {
    std::vector<char*> av; for (const auto& s : args) av.push_back(const_cast<char*>(s.c_str())); av.push_back(nullptr);
    fflush(stdout); fflush(stderr); const pid_t pid = fork();
    if (pid == 0) { unsetenv("GPUCC_GPU_LOCK"); unsetenv("GPUCC_LINK_STEP"); execvp(av[0], av.data()); _exit(127); }      // (the GPU is ours already: this process waits)
    int st = -1; if (pid < 0 || waitpid(pid, &st, 0) != pid || !WIFEXITED(st)) return 1;
    return WEXITSTATUS(st);
}
static std::vector<std::string> g_asm_objs;      // of this command, for the linker: gone with the process
static int assemble_inputs(CliOpts& opt) {
    std::vector<std::string> rest, src; for (const auto& x : opt.inputs) (has_suffix(x, ".s") || has_suffix(x, ".S") ? src : rest).push_back(x);
    if (src.empty() || opt.pp_only || opt.deps_only) return -1;
    char self[4096]; const ssize_t n = readlink("/proc/self/exe", self, sizeof self - 1); if (n <= 0) return 1; self[n] = 0;
    static const pid_t own = getpid(); atexit([] { if (getpid() == own) for (const auto& x : g_asm_objs) unlink(x.c_str()); });
    for (const auto& x : src) {
        const std::string tmp = "/tmp/gpucc_as_" + std::to_string(getpid()) + "_" + std::to_string(g_asm_objs.size());
        const std::string obj = !opt.compile_only ? tmp + ".o" : !opt.out_file.empty() && opt.inputs.size() == 1 ? opt.out_file : (opt.out_dir.empty() ? "" : opt.out_dir + "/") + fast_stem(x) + ".o";
        std::string text = x; g_asm_objs.push_back(tmp + ".s"); if (!opt.compile_only) g_asm_objs.push_back(obj);
        g_temps.insert(g_temps.end(), g_asm_objs.begin(), g_asm_objs.end());
        if (has_suffix(x, ".S")) {
            std::vector<std::string> a = {self, "-E", "-D__ASSEMBLER__=1", "-o", tmp + ".s"}; text = tmp + ".s";
            for (const auto& d : opt.defines) a.push_back(d.compare(0, 7, "#undef ") == 0 ? "-U" + d.substr(7) : "-D" + d); for (const auto& d : opt.inc_dirs) { a.push_back("-I"); a.push_back(d); } for (const auto& f : opt.force_includes) { a.push_back("-include"); a.push_back(f); }
            if (opt.deps) {
                a.push_back(opt.dep_no_sys ? "-MMD" : "-MD"); a.push_back("-MF"); a.push_back(!opt.dep_file.empty() ? opt.dep_file : obj.substr(0, obj.rfind('.')) + ".d"); if (opt.dep_phony) a.push_back("-MP");
                if (opt.dep_targets.empty()) { a.push_back("-MQ"); a.push_back(obj); } for (const auto& t : opt.dep_targets) { a.push_back("-MT"); a.push_back(t); }
            }
            a.push_back(x); if (const int r = run_cmd(a)) return r;
        }
        std::vector<std::string> a = {"as", "-o", obj}; for (const auto& d : opt.inc_dirs) { a.push_back("-I"); a.push_back(d); } for (const auto& w : opt.as_flags) a.push_back(w); a.push_back(text);
        if (const int r = run_cmd(a)) { fprintf(stderr, "gpucc: error: %s: the assembler refuses it\n", x.c_str()); return r; }
        if (!opt.compile_only) opt.link_inputs.push_back(obj);
    }
    opt.inputs = rest; if (rest.empty() && opt.compile_only) { for (const auto& x : g_asm_objs) unlink(x.c_str()); return 0; }
    return -1;
}

int main(int argc, char** argv) {
    if (const int lr = run_llm_driver(argc, argv); lr >= 0) return lr;
    // Check daemon / client / stop mode BEFORE any CUDA initialization (client takes <0.5ms!)
    bool is_daemon = false, is_client = false, is_stop = false;
    std::string sock_path = default_daemon_sock();
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--daemon") is_daemon = true;
        else if (a == "--client") is_client = true;
        else if (a == "--daemon-stop") is_stop = true;
        else if (a == "--daemon-sock" && i + 1 < argc) sock_path = argv[++i];
    }
    if (!is_daemon && !is_stop && !is_client) {
        const char* env_d = getenv("GPUCC_DAEMON");
        if (env_d && env_d[0] && env_d[0] != '0') is_client = true;
    }

    if (is_stop)   return run_daemon_client(argc, argv, sock_path, true);
    if (is_client) return run_daemon_client(argc, argv, sock_path, false);
    if (is_daemon) return run_daemon_server(sock_path);

    // Enable lazy CUDA module loading BEFORE first CUDA runtime call!
    setenv("CUDA_MODULE_LOADING", "LAZY", 0);
    g_rt_argv = argv;        // for the start-up guard (gpucc_rt_start_guard)

    CliOpts opt;
    if (!cli_target_begin(opt)) return 1;
    if (!parse_cli_opts(argc, argv, opt)) {
        if (!opt.target_err.empty()) { fprintf(stderr, "gpucc: --target: %s\n", opt.target_err.c_str()); return 1; }
        if (opt.print_target) { cli_target_finish(opt); target_print(opt.target, stdout); return 0; }
        print_usage(opt.show_help ? stdout : stderr);
        return opt.show_help ? 0 : 1;
    }
    cli_target_finish(opt);
    if (opt.print_target) { target_print(opt.target, stdout); return 0; }

    if (const int r = assemble_inputs(opt); r >= 0) return r;
    if (!g_asm_objs.empty()) { setenv("GPUCC_CLEAN_EXIT", "1", 1); return run_compile_and_link(opt, nullptr); }      // (so that the objects made for the linker go away)
    if (getenv("GPUCC_LINK_STEP") && getenv("GPUCC_LINK_STEP")[0] == '1' && !opt.only_if_taken) return link_step_main(argc, argv, opt);
    return run_compile_and_link(opt, nullptr);
}
