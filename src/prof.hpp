#pragma once
// ============================================================
// Host side of -fprofile / -fprofile-use (docs/profile.md).
//
// The driver (main.cu) fills ProfHost from the command line and, before each wave, the base names of
// the wave's source files. The back end calls prof_fill_envs() when it builds the per-TU environments:
// with -fprofile-use that turns the profile file into one sorted table per TU and uploads it.
// With neither option prof_fill_envs() returns at once and every TuEnv::prof stays zero.
// ============================================================
#include "gpu_x86_enc.cuh"
#include "gpu_types.cuh"
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>

struct ProfRec {
    uint32_t    kind = 0;        // ProfKind
    std::string file, func;
    uint32_t    line = 0, seq = 0;
    uint64_t    c0 = 0, c1 = 0;  // fn: entries; loop: entries, iterations; if: reached, taken
    bool        measured = true;
    double      conf = 1.0;
};

struct ProfHost {
    bool        instrument = false;      // -fprofile
    std::string use_file;                // -fprofile-use=<file>
    std::vector<std::string> wave_files; // base name of each TU of the wave being compiled
    bool        loaded = false;
    std::vector<ProfRec> recs;           // one per key, measured data preferred over predictions
    std::vector<uint8_t> heat;           // per rec
    std::vector<uint64_t> fn_work;       // per rec of kind fn: everything counted in the function
    ProfEnt*    d_tab = nullptr;         // device copy of all per-TU tables, one after the other
    size_t      d_cap = 0;
};
inline ProfHost& prof_host() { static ProfHost h; return h; }

inline std::string prof_basename(const std::string& p) {
    size_t s = p.find_last_of('/');
    return (s == std::string::npos) ? p : p.substr(s + 1);
}

// "key=value" fields of a profile line
inline bool prof_field(const std::vector<std::string>& w, const char* name, std::string& out) {
    const size_t nl = strlen(name);
    for (const std::string& s : w)
        if (s.size() > nl && s[nl] == '=' && s.compare(0, nl, name) == 0) { out = s.substr(nl + 1); return true; }
    return false;
}

// Reads a profile / hints file. Counts of lines with the same key and the same source add up; where a
// key has both measured and predicted lines, the measured ones win. Lines of the [unverified] section
// are skipped: nothing in the compiler may depend on them.
inline bool prof_load(ProfHost& h) {
    if (h.loaded) return true;
    h.loaded = true;
    FILE* f = fopen(h.use_file.c_str(), "r");
    if (!f) { fprintf(stderr, "gpucc: warning: cannot read profile '%s'; compiling without it\n", h.use_file.c_str()); return false; }
    std::unordered_map<std::string, size_t> idx;
    char buf[1024];
    bool unverified = false;
    while (fgets(buf, sizeof buf, f)) {
        std::vector<std::string> w;
        for (char* t = strtok(buf, " \t\r\n"); t; t = strtok(nullptr, " \t\r\n")) w.emplace_back(t);
        if (w.empty() || w[0][0] == '#') continue;
        if (w[0][0] == '[') { unverified = (w[0] == "[unverified]"); continue; }
        if (unverified) continue;
        ProfRec r;
        if (w[0] == "fn") r.kind = PROF_K_FN; else if (w[0] == "loop") r.kind = PROF_K_LOOP; else if (w[0] == "if") r.kind = PROF_K_IF; else continue;
        if (w.size() < (r.kind == PROF_K_FN ? 3u : 4u)) continue;
        r.file = w[1]; r.func = w[2];
        if (r.kind != PROF_K_FN) {
            const char* s = w[3].c_str(); if (*s == '+') s++;
            char* e = nullptr;
            r.line = (uint32_t)strtoul(s, &e, 10);
            if (e && *e == '.') r.seq = (uint32_t)strtoul(e + 1, nullptr, 10);
        }
        std::string v;
        const char* n0 = (r.kind == PROF_K_FN) ? "entries" : (r.kind == PROF_K_LOOP ? "entries" : "reached");
        const char* n1 = (r.kind == PROF_K_LOOP) ? "iters" : "taken";
        if (prof_field(w, n0, v)) r.c0 = strtoull(v.c_str(), nullptr, 10);
        if (r.kind != PROF_K_FN && prof_field(w, n1, v)) r.c1 = strtoull(v.c_str(), nullptr, 10);
        if (prof_field(w, "src", v)) r.measured = (v != "predicted");
        if (prof_field(w, "conf", v)) r.conf = atof(v.c_str());
        if (r.conf < 0.0) r.conf = 0.0; if (r.conf > 1.0) r.conf = 1.0;
        std::string key = w[0] + ' ' + r.file + ' ' + r.func + ' ' + std::to_string(r.line) + '.' + std::to_string(r.seq);
        auto it = idx.find(key);
        if (it == idx.end()) { idx.emplace(key, h.recs.size()); h.recs.push_back(r); continue; }
        ProfRec& o = h.recs[it->second];
        if (o.measured == r.measured) { o.c0 += r.c0; o.c1 += r.c1; if (r.conf < o.conf) o.conf = r.conf; }
        else if (r.measured) o = r;
    }
    fclose(f);

    // Heat. A function's weight is everything counted in it (entries, loop iterations, `if`s reached):
    // a stand-in for the time spent there. Loops are ranked by iterations, `if`s by times reached.
    // Hot = the largest ones that together make up 90 % of the total, warm = up to 99 %.
    const size_t n = h.recs.size();
    h.heat.assign(n, PROF_HEAT_NEVER);
    h.fn_work.assign(n, 0);
    std::unordered_map<std::string, uint64_t> fn_w;
    for (const ProfRec& r : h.recs) fn_w[r.file + ' ' + r.func] += (r.kind == PROF_K_LOOP) ? r.c0 + r.c1 : r.c0;
    for (uint32_t kind = PROF_K_FN; kind <= PROF_K_IF; kind++) {
        std::vector<std::pair<uint64_t, size_t>> v;
        long double total = 0;
        for (size_t i = 0; i < n; i++) {
            const ProfRec& r = h.recs[i];
            if (r.kind != kind) continue;
            const uint64_t wt = (kind == PROF_K_FN) ? fn_w[r.file + ' ' + r.func] : (kind == PROF_K_LOOP ? r.c1 : r.c0);
            if (kind == PROF_K_FN) h.fn_work[i] = wt;
            v.emplace_back(wt, i); total += wt;
        }
        std::sort(v.begin(), v.end(), [](const std::pair<uint64_t, size_t>& a, const std::pair<uint64_t, size_t>& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second; });
        long double acc = 0;
        for (auto& e : v) {
            uint8_t ht = PROF_HEAT_NEVER;
            if (e.first) ht = (acc < 0.90L * total) ? PROF_HEAT_HOT : (acc < 0.99L * total ? PROF_HEAT_WARM : PROF_HEAT_COLD);
            acc += e.first;
            h.heat[e.second] = ht;
        }
    }
    return true;
}

inline uint32_t prof_env_num(const char* name, uint32_t def) {
    const char* e = getenv(name);
    return e ? (uint32_t)strtoul(e, nullptr, 0) : def;
}

// Fills TuEnv::prof of the wave's environments (host copies, before they are uploaded).
// Thresholds come from the environment for now; the target-description field each should become is
// named in docs/profile.md.
inline void prof_fill_envs(TuEnv* envs, uint32_t num_tus) {
    ProfHost& h = prof_host();
    if (!h.instrument && h.use_file.empty()) return;
    const bool use = !h.use_file.empty() && prof_load(h);
    std::vector<ProfEnt> all;
    std::vector<uint32_t> start(num_tus + 1u, 0u);
    for (uint32_t t = 0; t < num_tus; t++) {
        ProfEnv& p = envs[t].prof;
        const std::string file = (t < h.wave_files.size()) ? h.wave_files[t] : std::string("?");
        snprintf(p.file, sizeof p.file, "%s", file.size() > 39 ? file.c_str() + (file.size() - 39) : file.c_str());
        p.salt = prof_name_hash(p.file, (uint32_t)strlen(p.file));
        p.mode = (h.instrument ? 1u : 0u) | (use ? 2u : 0u);
        start[t] = (uint32_t)all.size();
        if (!use) continue;
        p.use            = prof_env_num("GPUCC_PGO", PROF_USE_INLINE | PROF_USE_ALIGN | PROF_USE_BRANCH);
        p.inl_hot_toks   = (uint16_t)std::min(prof_env_num("GPUCC_PGO_INLINE_TOKS", 384u), 8160u);
        p.inl_hot_budget = (uint16_t)std::min((prof_env_num("GPUCC_PGO_INLINE_BUDGET", 8192u) + 255u) / 256u, 255u);
        uint32_t la = prof_env_num("GPUCC_PGO_LOOP_ALIGN", 16u);
        p.loop_align     = (uint8_t)((la == 16u || la == 32u || la == 64u) ? la : 0u);
        p.align_min_trip = (uint8_t)std::min(prof_env_num("GPUCC_PGO_ALIGN_MIN_TRIP", 4u), 255u);
        p.inl_cold_toks  = (uint8_t)std::min(prof_env_num("GPUCC_PGO_COLD_TOKS", 24u), 255u);
        p.inl_max_work   = (uint16_t)std::min(prof_env_num("GPUCC_PGO_INLINE_WORK", 64u), 65535u);
        p.inl_heavy      = (uint16_t)std::min(prof_env_num("GPUCC_PGO_HEAVY", 1024u), 65535u);
        p.bias_keep      = (uint8_t)std::min(std::max(prof_env_num("GPUCC_PGO_BIAS", 95u), 51u), 100u);
        // A prediction is believed only when it is confident enough: "this is hot" from 0.3 on (the cost of
        // being wrong is code size), "this is cold" from 0.9 on (the cost of being wrong is speed).
        const double cold_conf = getenv("GPUCC_PGO_COLD_CONF") ? atof(getenv("GPUCC_PGO_COLD_CONF")) : 0.9;
        for (size_t i = 0; i < h.recs.size(); i++) {
            const ProfRec& r = h.recs[i];
            if (r.file != "*" && r.file != p.file) continue;
            if (!r.measured && r.conf < (h.heat[i] >= PROF_HEAT_WARM ? 0.3 : cold_conf)) continue;
            ProfEnt e{};
            e.key  = prof_site_key(prof_name_hash(r.func.data(), (uint32_t)r.func.size()), r.kind, r.line, r.seq);
            e.heat = h.heat[i];
            e.conf = r.measured ? 255 : (uint8_t)(r.conf * 254.0);
            if (r.kind == PROF_K_FN) {
                e.val  = (uint32_t)std::min<uint64_t>(r.c0, 0xFFFFFFFFull);
                e.bias = (uint16_t)std::min<uint64_t>(h.fn_work[i] / std::max<uint64_t>(r.c0, 1), 0xFFFFull);
            }
            else if (r.kind == PROF_K_LOOP) e.val = r.c0 ? (uint32_t)std::min<uint64_t>(r.c1 * 16u / r.c0, 0xFFFFFFFFull) : 0u;
            else e.bias = r.c0 ? (uint16_t)std::min<uint64_t>(r.c1 * 1000u / r.c0, 1000u) : 500;
            all.push_back(e);
        }
        std::sort(all.begin() + start[t], all.end(), [](const ProfEnt& a, const ProfEnt& b) { return a.key < b.key; });
        // one entry per key: a file-specific line and a "*" line may name the same site; keep the first
        size_t w = start[t];
        for (size_t i = start[t]; i < all.size(); i++) if (i == start[t] || all[i].key != all[w - 1].key) all[w++] = all[i];
        all.resize(w);
    }
    start[num_tus] = (uint32_t)all.size();
    if (!use || all.empty()) return;
    if (all.size() > h.d_cap) {
        if (h.d_tab) cudaFree(h.d_tab);
        h.d_cap = all.size() + all.size() / 2 + 1024;
        CUDA_CHECK(cudaMalloc(&h.d_tab, h.d_cap * sizeof(ProfEnt)));
    }
    CUDA_CHECK(cudaMemcpy(h.d_tab, all.data(), all.size() * sizeof(ProfEnt), cudaMemcpyHostToDevice));
    for (uint32_t t = 0; t < num_tus; t++) {
        envs[t].prof.tab = h.d_tab + start[t];
        envs[t].prof.n   = start[t + 1u] - start[t];
    }
}
