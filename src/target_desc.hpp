// Target description: one table of the CPU properties that tuning decisions depend on.
//
// Every field is a plain number that can be overridden, so a decision in the compiler reads
// `T.loop_align` or `T.l2_kb` instead of a constant chosen for one processor. Selection:
//
//   --target=<preset>[,field=value,...]   e.g. --target=znver4,l2_kb=512,loop_align=32
//   -march=<cpu> / -mtune=<cpu>           gcc spellings (-mtune leaves the instruction sets alone)
//   GPUCC_TARGET=<same syntax>            environment default; the options win
//   --print-target                        print the resulting table and exit
//
// Older single-purpose environment variables (GPUCC_FUNC_ALIGN, GPUCC_INLINE_MAX_TOKS, ...) are
// overrides of single fields, applied last: see GPUCC_TARGET_ENV below. With the daemon the client
// forwards GPUCC_TARGET and those variables with every request (the options travel in argv).
//
// How a field reaches a decision: host stages read gpucc_target(); GPU stages read the compact
// TargetCfg (src/common.cuh) that target_cfg() derives from it, in TuEnv::tgt or as a kernel argument.
//
// Presets: `znver4` (the default in this lab build), `generic` (baseline x86-64: output runs on any x86-64 CPU),
// `native` (the host's instruction sets and caches from CPUID/sysfs, on top of the preset whose
// family matches, else generic).
//
// The feature fields (bmi2, avx2, ...) say what the generated code MAY use; anything other than
// `generic` can therefore produce a program that does not run on older processors.
//
// The pipeline numbers in the znver4 preset (widths, latencies, window) are from public descriptions
// of the core, not measured here: treat them as starting values for a tuning search.
#pragma once
#include "common.cuh"
#include <cpuid.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

// name, generic, znver4, description
#define GPUCC_TARGET_FIELDS(X)                                                                         \
    /* instruction sets the generated code may use */                                                  \
    X(bmi1,            0,    1, "ANDN, BLSR, TZCNT")                                                   \
    X(bmi2,            0,    1, "SHLX/SHRX/SARX/RORX, MULX, PEXT/PDEP")                                \
    X(lzcnt,           0,    1, "LZCNT")                                                               \
    X(popcnt,          0,    1, "POPCNT")                                                              \
    X(movbe,           0,    1, "MOVBE")                                                               \
    X(adx,             0,    1, "ADCX/ADOX")                                                           \
    X(avx2,            0,    1, "AVX2")                                                                \
    X(fma,             0,    1, "FMA3")                                                                \
    X(avx512,          0,    1, "AVX-512 F/BW/DQ/VL")                                                  \
    X(sha,             0,    1, "SHA-NI")                                                              \
    X(vaes,            0,    1, "VAES / VPCLMULQDQ")                                                   \
    X(gfni,            0,    1, "GFNI")                                                                \
    /* registers the allocator may hand out */                                                         \
    X(int_regs,       16,   16, "general-purpose registers")                                           \
    X(vec_regs,       16,   32, "vector registers (32 with AVX-512)")                                  \
    X(mask_regs,       0,    8, "AVX-512 mask registers")                                              \
    X(vector_bits,   128,  256, "preferred vector width")                                              \
    /* memory hierarchy */                                                                             \
    X(line_bytes,     64,   64, "cache line")                                                          \
    X(l1d_kb,         32,   32, "L1 data cache per core")                                              \
    X(l1i_kb,         32,   32, "L1 instruction cache per core")                                       \
    X(l2_kb,         256, 1024, "L2 cache per core")                                                   \
    X(l3_kb,        8192, 32768, "L3 cache per sharing group")                                         \
    X(l1d_ways,        8,    8, "L1 data associativity")                                               \
    X(page_kb,         4,    4, "base page")                                                           \
    /* front end */                                                                                    \
    X(decode_width,    4,    4, "instructions decoded per cycle")                                      \
    X(uop_cache_width, 4,    9, "ops per cycle from the decoded-op cache")                             \
    X(uop_cache_ops,   0, 6750, "decoded-op cache capacity (0: none assumed)")                         \
    X(rename_width,    4,    6, "ops renamed per cycle")                                               \
    X(func_align,     16,   64, "function start alignment: 16, 32, 64")                                \
    X(func_pad,        0,    0, "functions start this many bytes after an aligned address (measurement)") \
    X(loop_align,      0,   32, "loop head alignment: 16, 32, 64; 1: only loops that would cross a line; 0: none") \
    X(loop_align_max_pad, 255, 15, "leave a loop head that needs more padding than this (line-crossing loops excepted)") \
    X(loop_align_max_ops, 0, 16384, "no loop alignment in functions of more IR ops than this (they compile slower; 0: no limit)") \
    X(jtab_line,       0,    2, "1: keep the code in front of a jump table inside one 64-byte line; 2: and move it to the jump that leads to it (docs/placement.md)") \
    X(fuse_cmp_jcc,    1,    1, "compare/test + branch fuse into one op")                              \
    /* back end */                                                                                     \
    X(int_alus,        3,    4, "integer ALUs")                                                        \
    X(load_ports,      2,    3, "loads per cycle")                                                     \
    X(store_ports,     1,    2, "stores per cycle")                                                    \
    X(rob_size,      200,  320, "reorder window, ops")                                                 \
    X(int_phys_regs, 160,  224, "integer physical register file")                                      \
    X(vec_phys_regs, 140,  192, "vector physical register file")                                       \
    X(move_elim,       1,    1, "register moves removed at rename")                                    \
    X(mem_renaming,    0,    1, "stack store-to-load pairs forwarded at rename")                       \
    /* latencies, cycles */                                                                            \
    X(lat_imul,        3,    3, "64-bit multiply")                                                     \
    X(lat_lea_simple,  1,    1, "LEA base+disp or base+index")                                         \
    X(lat_lea_complex, 3,    2, "LEA base+index*scale+disp")                                           \
    X(lat_cmov,        2,    1, "conditional move")                                                    \
    X(lat_div32,      26,   12, "32-bit divide")                                                       \
    X(lat_div64,      40,   18, "64-bit divide")                                                       \
    X(lat_load,        4,    4, "L1 load to use")                                                      \
    X(lat_store_fwd,   5,    7, "store-to-load forwarding")                                            \
    X(mispredict,     15,   13, "branch mispredict penalty")                                           \
    /* thresholds derived from the above; here so a search can move them */                            \
    X(cmov_max_ops,    4,    4, "if-conversion: ops per arm worth a conditional move (0: none; at most 4 are done)") \
    X(mul_to_shift_add, 2,   2, "replace a constant multiply by at most this many shift/add/LEA ops")  \
    X(memcpy_inline_max, 64,  64, "largest constant-size memcpy / memset expanded in line, bytes")     \
    X(prefetch_dist,   0,    0, "software prefetch distance in lines (0: none)")                       \
    X(jtab_min_cases,  5,    5, "switch: fewest cases that get a jump table (0: never)")               \
    X(jtab_density,    4,    4, "switch: a table may have this many entries per case, plus 8")         \
    X(jtab_max_entries, 1024, 1024, "switch: largest jump table (at most 1024)")                       \
    /* inliner (docs/inlining.md), in tokens of the callee's body */                                   \
    X(inline_max_toks, 96,   96, "largest callee body inlined (rounded up to 32)")                     \
    X(inline_cold_toks, 96,  96, "largest body inlined at a call site outside any loop (rounded up to 8)") \
    X(inline_budget, 4096, 4096, "callee tokens one function may absorb (rounded up to 256)")          \
    X(inline_growth,   4,    4, "that budget is also at most 256 + this x the function's own tokens (1-7)") \
    /* -fprofile-use (docs/profile.md) */                                                              \
    X(inline_hot_max_toks, 384, 384, "profile: largest body of a hot or warm function inlined")        \
    X(inline_hot_budget, 8192, 8192, "profile: callee tokens a hot or warm function may absorb")       \
    X(inline_short_call, 64, 64, "profile: a call doing at most this many counted events is short")    \
    X(inline_heavy_call, 0, 0, "profile: a function doing this many events per call is never inlined (0: no such rule)") \
    X(inline_cold_max_toks, 0, 0, "profile: largest body inlined into or from cold code (0: as elsewhere)") \
    X(hot_loop_align, 16,   16, "profile: alignment of hot loop heads in functions without loop_align")           \
    X(loop_align_min_trip, 4, 4, "profile: a loop is aligned from this many passes per entry on")      \
    X(branch_bias_keep, 95, 95, "profile: an `if` this many percent one-sided stays a branch")

struct TargetDesc {
    char name[24];
#define X(n, g, z, d) uint32_t n;
    GPUCC_TARGET_FIELDS(X)
#undef X
};

inline TargetDesc target_preset_generic() {
    TargetDesc t{}; snprintf(t.name, sizeof t.name, "generic");
#define X(n, g, z, d) t.n = g;
    GPUCC_TARGET_FIELDS(X)
#undef X
    return t;
}
inline TargetDesc target_preset_znver4() {
    TargetDesc t{}; snprintf(t.name, sizeof t.name, "znver4");
#define X(n, g, z, d) t.n = z;
    GPUCC_TARGET_FIELDS(X)
#undef X
    return t;
}

inline bool target_set_field(TargetDesc& t, const std::string& key, uint32_t v) {
#define X(n, g, z, d) if (key == #n) { t.n = v; return true; }
    GPUCC_TARGET_FIELDS(X)
#undef X
    return false;
}

// Single-field overrides from the environment, applied after the preset and --target (so that the
// tuning scripts and old command lines keep working).
#define GPUCC_TARGET_ENV(X)                                                    \
    X("GPUCC_FUNC_ALIGN", func_align) X("GPUCC_FUNC_PAD", func_pad)            \
    X("GPUCC_LOOP_ALIGN", loop_align) X("GPUCC_LOOP_ALIGN_MAX_PAD", loop_align_max_pad) \
    X("GPUCC_LOOP_ALIGN_MAX_OPS", loop_align_max_ops)                          \
    X("GPUCC_JTAB_LINE", jtab_line)                                            \
    X("GPUCC_MEMCPY_INLINE_MAX", memcpy_inline_max)                            \
    X("GPUCC_INLINE_MAX_TOKS", inline_max_toks) X("GPUCC_INLINE_COLD_TOKS", inline_cold_toks) \
    X("GPUCC_INLINE_BUDGET", inline_budget) X("GPUCC_INLINE_GROWTH", inline_growth) \
    X("GPUCC_PGO_INLINE_TOKS", inline_hot_max_toks) X("GPUCC_PGO_INLINE_BUDGET", inline_hot_budget) \
    X("GPUCC_PGO_INLINE_WORK", inline_short_call) X("GPUCC_PGO_HEAVY", inline_heavy_call) \
    X("GPUCC_PGO_COLD_TOKS", inline_cold_max_toks) X("GPUCC_PGO_LOOP_ALIGN", hot_loop_align) \
    X("GPUCC_PGO_ALIGN_MIN_TRIP", loop_align_min_trip) X("GPUCC_PGO_BIAS", branch_bias_keep)
// Every environment variable that changes the table: what a daemon client must forward.
inline const char* const* target_env_names(size_t& n) {
    static const char* const names[] = {
        "GPUCC_TARGET", "GPUCC_VECTOR_ISA",
#define X(e, f) e,
        GPUCC_TARGET_ENV(X)
#undef X
    };
    n = sizeof names / sizeof names[0];
    return names;
}
inline void target_apply_env(TargetDesc& t) {
#define X(e, f) if (const char* v = getenv(e)) t.f = (uint32_t)strtoul(v, nullptr, 0);
    GPUCC_TARGET_ENV(X)
#undef X
    // GPUCC_LOOP_ALIGN used to mean "every loop head, whatever the padding and the function's size"
    if (getenv("GPUCC_LOOP_ALIGN") && !getenv("GPUCC_LOOP_ALIGN_MAX_PAD")) t.loop_align_max_pad = 255;
    if (getenv("GPUCC_LOOP_ALIGN") && !getenv("GPUCC_LOOP_ALIGN_MAX_OPS")) t.loop_align_max_ops = 0;
    // the vectoriser's switch (docs/vectorize.md): anything but avx2 means no vector instruction set
    if (const char* v = getenv("GPUCC_VECTOR_ISA")) { if (strcmp(v, "avx2") != 0) t.avx2 = 0; else t.avx2 = 1; }
}

// The part of the table that GPU stages read (src/common.cuh). `hosted` = not -mcmodel=kernel: kernel
// builds get no instruction-set extension at all, and no alignment padding.
inline TargetCfg target_cfg(const TargetDesc& t, bool hosted) {
    auto cl = [](uint32_t v, uint32_t hi) { return v > hi ? hi : v; };
    TargetCfg c = target_cfg_baseline();
    if (hosted)
        c.isa = (t.bmi1 ? TGT_BMI1 : 0u) | (t.bmi2 ? TGT_BMI2 : 0u) | (t.lzcnt ? TGT_LZCNT : 0u) | (t.popcnt ? TGT_POPCNT : 0u) |
                (t.movbe ? TGT_MOVBE : 0u) | (t.avx2 ? TGT_AVX2 : 0u) | (t.fma ? TGT_FMA : 0u) | (t.avx512 ? TGT_AVX512 : 0u);
    if (t.mem_renaming) c.isa |= TGT_MEM_RENAME;
    if (hosted && t.jtab_line) c.isa |= TGT_JTAB_LINE | (t.jtab_line >= 2u ? TGT_JTAB_MOVE : 0u);
    c.func_align = (uint8_t)((t.func_align == 32u || t.func_align == 64u) ? t.func_align : 16u);
    c.func_pad   = (uint8_t)cl(t.func_pad, 255u);
    c.loop_align = (uint8_t)((t.loop_align == 1u || t.loop_align == 16u || t.loop_align == 32u || t.loop_align == 64u) ? t.loop_align : 0u);
    c.loop_align_max_pad = (uint8_t)cl(t.loop_align_max_pad, 255u);
    c.loop_align_max_ops = t.loop_align_max_ops;
    // Kernel builds ask for their own placement (-falign-loops=1, -fmin-function-alignment=16) and count
    // every byte of text: no padding beyond the 16-byte function alignment.
    if (!hosted) { c.func_align = 16; c.func_pad = 0; c.loop_align = 0; }
    c.memcpy_inline_max  = (uint16_t)cl(t.memcpy_inline_max, 4096u);
    c.jtab_max_entries   = (uint16_t)cl(t.jtab_max_entries, 1024u);
    c.jtab_min_cases     = (uint8_t)cl(t.jtab_min_cases, 255u);
    c.jtab_density       = (uint8_t)cl(t.jtab_density, 255u);
    c.cmov_max_ops       = (uint8_t)cl(t.cmov_max_ops, 255u);
    return c;
}

// The table of the compile in progress (one per process; the daemon sets it per request).
inline TargetDesc& gpucc_target() {
    static TargetDesc t = target_preset_znver4();
    return t;
}
inline TargetCfg& gpucc_target_cfg_ref() { static TargetCfg c = target_cfg_baseline(); return c; }
inline uint64_t target_hash(const TargetDesc& t) {
    uint64_t h = 1469598103934665603ull;
#define X(n, g, z, d) h = (h ^ t.n) * 1099511628211ull;
    GPUCC_TARGET_FIELDS(X)
#undef X
    return h;
}

inline uint32_t target_sysfs_kb(const char* path, uint32_t fallback) {
    FILE* f = fopen(path, "r"); if (!f) return fallback;
    unsigned v = 0; char unit = 0; int n = fscanf(f, "%u%c", &v, &unit); fclose(f);
    if (n < 1 || !v) return fallback;
    return unit == 'M' ? v * 1024u : v;
}

// The host's own instruction sets and cache sizes, on top of the matching preset.
inline TargetDesc target_detect_native() {
    unsigned a = 0, b = 0, c = 0, d = 0;
    __get_cpuid(1, &a, &b, &c, &d);
    const unsigned fam = ((a >> 8) & 0xF) + ((a >> 20) & 0xFF), model = ((a >> 4) & 0xF) | ((a >> 12) & 0xF0);
    char vendor[13] = {0}; unsigned v0 = 0, vb = 0, vc = 0, vd = 0; __get_cpuid(0, &v0, &vb, &vc, &vd);
    memcpy(vendor, &vb, 4); memcpy(vendor + 4, &vd, 4); memcpy(vendor + 8, &vc, 4);
    const bool zen4 = !strcmp(vendor, "AuthenticAMD") && fam == 25 && (model >= 0x10 && model != 0x21 && model != 0x50 && !(model >= 0x40 && model <= 0x4F));
    TargetDesc t = zen4 ? target_preset_znver4() : target_preset_generic();
    snprintf(t.name, sizeof t.name, "native(%s)", zen4 ? "znver4" : "generic");
    t.popcnt = (c >> 23) & 1; t.movbe = (c >> 22) & 1; t.fma = (c >> 12) & 1;
    unsigned a7 = 0, b7 = 0, c7 = 0, d7 = 0;
    if (__get_cpuid_count(7, 0, &a7, &b7, &c7, &d7)) {
        t.bmi1 = (b7 >> 3) & 1; t.avx2 = (b7 >> 5) & 1; t.bmi2 = (b7 >> 8) & 1; t.adx = (b7 >> 19) & 1; t.sha = (b7 >> 29) & 1;
        t.avx512 = ((b7 >> 16) & 1) && ((b7 >> 17) & 1) && ((b7 >> 30) & 1) && ((b7 >> 31) & 1);
        t.vaes = ((c7 >> 9) & 1) && ((c7 >> 10) & 1); t.gfni = (c7 >> 8) & 1;
    }
    unsigned ae = 0, be = 0, ce = 0, de = 0;
    if (__get_cpuid(0x80000001u, &ae, &be, &ce, &de)) t.lzcnt = (ce >> 5) & 1;
    t.vec_regs = t.avx512 ? 32 : 16; t.mask_regs = t.avx512 ? 8 : 0;
    if (!t.avx2) t.vector_bits = 128;
    const char* C = "/sys/devices/system/cpu/cpu0/cache/";
    auto p = [&](const char* s) { return std::string(C) + s; };
    t.l1d_kb = target_sysfs_kb(p("index0/size").c_str(), t.l1d_kb);
    t.l1i_kb = target_sysfs_kb(p("index1/size").c_str(), t.l1i_kb);
    t.l2_kb  = target_sysfs_kb(p("index2/size").c_str(), t.l2_kb);
    t.l3_kb  = target_sysfs_kb(p("index3/size").c_str(), t.l3_kb);
    t.line_bytes = target_sysfs_kb(p("index0/coherency_line_size").c_str(), t.line_bytes);
    t.l1d_ways   = target_sysfs_kb(p("index0/ways_of_associativity").c_str(), t.l1d_ways);
    return t;
}

// "<preset>[,field=value...]" or just "field=value,..." (on top of `t`). Returns false and fills err on a bad spec.
inline bool target_parse(TargetDesc& t, const std::string& spec, std::string& err) {
    size_t pos = 0; bool first = true;
    while (pos <= spec.size()) {
        size_t e = spec.find(',', pos); if (e == std::string::npos) e = spec.size();
        const std::string item = spec.substr(pos, e - pos); pos = e + 1;
        if (item.empty()) { first = false; continue; }
        const size_t eq = item.find('=');
        if (eq == std::string::npos) {
            if (!first) { err = "preset '" + item + "' must come first"; return false; }
            if (item == "generic" || item == "x86-64") t = target_preset_generic();
            else if (item == "znver4") t = target_preset_znver4();
            else if (item == "native") t = target_detect_native();
            else { err = "unknown target preset '" + item + "' (generic, znver4, native)"; return false; }
        } else {
            char* endp = nullptr; const std::string val = item.substr(eq + 1);
            const unsigned long v = strtoul(val.c_str(), &endp, 0);
            if (val.empty() || *endp) { err = "bad value in '" + item + "'"; return false; }
            if (!target_set_field(t, item.substr(0, eq), (uint32_t)v)) { err = "unknown target field '" + item.substr(0, eq) + "'"; return false; }
        }
        first = false;
    }
    return true;
}

inline void target_print(const TargetDesc& t, FILE* out) {
    const TargetDesc g = target_preset_generic();
    fprintf(out, "target %s\n", t.name);
#define X(n, gv, z, d) fprintf(out, "  %-20s %6u%s  %s\n", #n, t.n, t.n != g.n ? " *" : "  ", d);
    GPUCC_TARGET_FIELDS(X)
#undef X
    fprintf(out, "(* differs from generic)\n");
}
