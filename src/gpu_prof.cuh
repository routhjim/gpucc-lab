#pragma once
// ============================================================
// Profile support shared by host and device (docs/profile.md)
//
//   -fprofile            the code generator plants counters (IR_PROF_INC) at function entries, loops
//                        and `if` statements. Each counter site is a self-describing record in the
//                        TU's .data; the run-time support (src/rt/gpucc_prof_rt.c) finds the records
//                        by their magic numbers and writes the profile file when the program ends.
//   -fprofile-use=FILE   the driver reads FILE and hands every TU a table of ProfEnt, sorted by key,
//                        that the code generator searches (prof_find).
//
// A site is identified by: the name of the function whose source text holds it (the callee, when the
// body was inlined), its line counted from the line of that function's opening brace in the
// preprocessed text, its kind, and its sequence number among the sites of the same kind on that line.
// With neither option every field of ProfEnv is zero and no code path below is taken.
// ============================================================
#include <stdint.h>

enum ProfKind : uint32_t {
    PROF_K_FN   = 1,   // c0 = entries
    PROF_K_LOOP = 2,   // c0 = entries (times the loop statement was reached), c1 = iterations (body runs)
    PROF_K_IF   = 3,   // c0 = times the `if` was reached, c1 = times the condition was true
};

// Records in .data, 8-byte aligned. Their first words never occur by accident: two 64-bit constants.
#define PROF_MAGIC_SITE 0x6770636350663153ULL   // "S1fPccpg"
#define PROF_MAGIC_FN   0x6770636350663146ULL   // "F1fPccpg"
#define PROF_MAGIC_2    0x9E3779B97F4A7C15ULL

struct ProfSiteRec {            // 48 bytes
    uint64_t magic;             // PROF_MAGIC_SITE
    uint64_t magic2;            // PROF_MAGIC_2 ^ fn_key
    uint64_t fn_key;            // prof_fn_key(name hash, ProfEnv::salt): names the ProfFnRec
    uint32_t line;              // lines below the function's opening brace
    uint8_t  kind;              // ProfKind
    uint8_t  seq;               // n-th site of this kind on the line
    uint16_t pad;
    uint64_t c0, c1;            // the counters; IR_PROF_INC adds to one of them
};
struct ProfFnRec {              // 32 bytes + file[file_len] + name[name_len], padded to 8
    uint64_t magic;             // PROF_MAGIC_FN
    uint64_t magic2;            // PROF_MAGIC_2 ^ fn_key
    uint64_t fn_key;
    uint32_t file_len;
    uint32_t name_len;
};

// One line of the profile as the code generator sees it.
struct ProfEnt {
    uint64_t key;               // prof_site_key(...)
    uint8_t  heat;              // PROF_HEAT_*
    uint8_t  conf;              // 255 = measured, else confidence of the prediction * 254
    uint16_t bias;              // PROF_K_IF: share of `taken` in 1/1000; PROF_K_FN: counted events per call (saturating)
    uint32_t val;               // PROF_K_LOOP: average trip count * 16 (saturating); PROF_K_FN: entries (saturating)
};
enum ProfHeat : uint8_t {
    PROF_HEAT_NEVER = 1,        // in the profile with a count of zero
    PROF_HEAT_COLD  = 2,        // ran, outside the share that makes up 99 % of all counts
    PROF_HEAT_WARM  = 3,        // within 99 %
    PROF_HEAT_HOT   = 4,        // within 90 %
};

// Switches of -fprofile-use consumers (ProfEnv::use). Each can be measured alone: GPUCC_PGO=<mask>.
enum ProfUse : uint32_t {
    PROF_USE_INLINE = 1u << 0,  // inlining limits by heat
    PROF_USE_ALIGN  = 1u << 1,  // align the heads of hot loops
    PROF_USE_BRANCH = 1u << 2,  // if-conversion by measured bias
};

struct ProfEnv {
    uint32_t       mode;        // bit 0: -fprofile (plant counters), bit 1: -fprofile-use (tab is valid)
    uint32_t       n;           // entries in tab
    const ProfEnt* tab;         // sorted by key; device memory
    uint64_t       salt;        // hash of `file`: static functions of the same name in two files stay apart
    uint32_t       use;         // ProfUse bits
    uint16_t       inl_hot_toks;    // largest callee body inlined where caller and callee are hot (tokens)
    uint16_t       inl_hot_budget;  // callee tokens a hot function may absorb, in units of 256
    uint8_t        loop_align;      // alignment of hot loop heads (16 / 32 / 64), 0 = none
    uint8_t        align_min_trip;  // ... for loops that average at least this many iterations per entry
    uint8_t        inl_cold_toks;   // largest body inlined into, or from, a function that is cold or never ran
    uint8_t        bias_keep;       // an `if` taken at least / at most this share of the time (percent) stays a branch
    uint16_t       inl_heavy;       // a callee that averages at least this many counted events per call is never inlined (0 = off)
    uint16_t       inl_max_work;    // a callee gets the hot limits only up to this many counted events per call (0 = any)
    char           file[40];    // base name of the TU's source file, NUL padded
};

__host__ __device__ inline uint64_t prof_mix64(uint64_t x) {
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27; x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return x;
}
// FNV-1a, the hash the lexer gives identifiers (SymRec::name_hash)
__host__ __device__ inline uint64_t prof_name_hash(const char* s, uint32_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t i = 0; i < len; i++) { h ^= (unsigned char)s[i]; h *= 1099511628211ULL; }
    return h ? h : 1ULL;
}
__host__ __device__ inline uint64_t prof_fn_key(uint64_t name_hash, uint64_t salt) {
    return prof_mix64(name_hash ^ prof_mix64(salt + 0x51ULL));
}
// Key of a table entry. The file is not part of it: each TU gets only the entries of its own file.
__host__ __device__ inline uint64_t prof_site_key(uint64_t name_hash, uint32_t kind, uint32_t line, uint32_t seq) {
    return prof_mix64(name_hash + prof_mix64(((uint64_t)kind << 56) | ((uint64_t)(seq & 255u) << 32) | (uint64_t)line));
}
// PROF_USE_INLINE: does the profile make this function worth inlining beyond the default limits? It must
// rank hot or warm, and a call of it must be short: when one call does thousands of loop iterations the
// call itself costs nothing, and its loops are better off with the registers of a function of their own.
__host__ __device__ inline bool prof_inline_hot(const ProfEnv& p, const ProfEnt* pe) {
    return pe && pe->heat >= PROF_HEAT_WARM && (p.inl_max_work == 0u || pe->bias <= p.inl_max_work);
}
__host__ __device__ inline const ProfEnt* prof_find(const ProfEnv& p, uint64_t key) {
    if (!(p.mode & 2u) || p.n == 0u) return nullptr;
    uint32_t lo = 0u, hi = p.n;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        uint64_t k = p.tab[mid].key;
        if (k == key) return p.tab + mid;
        if (k < key) lo = mid + 1u; else hi = mid;
    }
    return nullptr;
}
