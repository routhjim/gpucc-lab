// -fgpu-kernels=<sidecar>: loop nests for which a verified GPU kernel exists try that kernel first.
//
// Sibling of gpu_offload_rewrite.hpp, and like it plain host C++: preprocessed C text in, text out.
// The difference is where the knowledge comes from. The matrix-multiply rewriter recognises a nest
// and writes its own test. Here nothing is recognised: the sidecar file (section [gpu-kernels],
// written by scripts/llmrw/llmgk.py after it has verified a model's proposal) names a function, a
// hash of that function's preprocessed tokens, the position of a `for` or `do` statement in it, and the
// text to put in front of that statement:
//
//     { int __gk_ok = 0; if (<guard>) { <argument lists>; __gk_ok = gpucc_rt_kernel(...) == 0; }
//       if (__gk_ok) { <loop counters get their final values> } else <the nest, untouched> }
//
// This file only finds the statement and pastes. An entry is used only when the function's tokens
// still hash to the recorded value, so a sidecar that no longer matches the source does nothing.
// docs/llm-gpu-kernels.md has the design.
#pragma once
#include "gpu_offload_rewrite.hpp"
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

namespace gpucc_gk {

using gpucc_offload::Tok;
using gpucc_offload::T_ID;
using gpucc_offload::T_PUNCT;
using gpucc_offload::T_STR;

struct Entry {
    std::string func;       // function name
    uint64_t ppkey = 0;     // hash of the function's preprocessed tokens (fn_hash below)
    int nest = 0;           // which loop of the function: its `for` and `do` keywords counted from 0 in source order
    std::string open;       // text put in front of the statement
    std::string close = " }";   // text put after it (the tool's instrumented builds use another)
    std::string id;         // for reports
};

// One function definition found in a translation unit.
struct Func { std::string name; uint32_t t_name, t_open, t_close; uint64_t key; std::vector<uint32_t> fors; };

inline uint64_t fnv(uint64_t h, std::string_view v) {
    for (unsigned char c : v) { h ^= c; h *= 1099511628211ull; }
    h ^= 0x1f; h *= 1099511628211ull;
    return h;
}

class Scan {
public:
    Scan(std::string_view src, const std::vector<Tok>& toks) : s(src), T(toks) {}
    std::string_view tx(uint32_t i) const { return i < T.size() ? s.substr(T[i].off, T[i].len) : std::string_view(); }
    bool is(uint32_t i, const char* p) const { return i < T.size() && T[i].kind != T_STR && tx(i) == p; }
    // Is token i on a line that starts with '#'? ("#pragma omp for" survives preprocessing.)
    bool in_directive(uint32_t i) const {
        size_t p = T[i].off;
        while (p > 0 && s[p - 1] != '\n') p--;
        while (p < T[i].off && (s[p] == ' ' || s[p] == '\t')) p++;
        return s[p] == '#';
    }
    // index of the token after the bracket that closes the one at i, or 0 when there is none
    uint32_t close(uint32_t i, char o, char c) const {
        int d = 0;
        for (; i < T.size(); i++) {
            if (T[i].kind != T_PUNCT || T[i].len != 1) continue;
            char ch = s[T[i].off];
            if (ch == o) d++;
            else if (ch == c && --d == 0) return i + 1;
        }
        return 0;
    }
    // index of the token after the statement that starts at i, or 0
    uint32_t stmt_end(uint32_t i, int depth = 0) const {
        if (i >= T.size() || depth > 64) return 0;
        if (is(i, "{")) return close(i, '{', '}');
        if (is(i, "for") || is(i, "while") || is(i, "switch") || is(i, "if")) {
            bool cond = is(i, "if");
            if (!is(i + 1, "(")) return 0;
            uint32_t e = close(i + 1, '(', ')');
            if (!e) return 0;
            e = stmt_end(e, depth + 1);
            if (e && cond && is(e, "else")) e = stmt_end(e + 1, depth + 1);
            return e;
        }
        if (is(i, "do")) {
            uint32_t e = stmt_end(i + 1, depth + 1);
            if (!e || !is(e, "while") || !is(e + 1, "(")) return 0;
            e = close(e + 1, '(', ')');
            return (e && is(e, ";")) ? e + 1 : 0;
        }
        int par = 0, br = 0;
        for (; i < T.size(); i++) {
            if (T[i].kind != T_PUNCT || T[i].len != 1) continue;
            char ch = s[T[i].off];
            if (ch == '(' || ch == '[') par++;
            else if (ch == ')' || ch == ']') par--;
            else if (ch == '{') br++;
            else if (ch == '}') { if (--br < 0) return 0; }
            else if (ch == ';' && par == 0 && br == 0) return i + 1;
        }
        return 0;
    }
    // Every "name ( ... ) {" at file level: the function definitions (old-style definitions with
    // declarations between ")" and "{" are not found, and so never rewritten).
    void functions(std::vector<Func>& out) const {
        int depth = 0;
        for (uint32_t i = 0; i < T.size(); i++) {
            if (T[i].kind == T_PUNCT && T[i].len == 1) {
                char c = s[T[i].off];
                if (c == '{') depth++; else if (c == '}') depth--;
                continue;
            }
            if (depth != 0 || T[i].kind != T_ID || !is(i + 1, "(")) continue;
            uint32_t e = close(i + 1, '(', ')');
            if (!e || !is(e, "{")) continue;
            uint32_t z = close(e, '{', '}');
            if (!z) continue;
            Func f;
            f.name = std::string(tx(i)); f.t_name = i; f.t_open = e; f.t_close = z;
            uint64_t h = 1469598103934665603ull;
            for (uint32_t k = i; k < z; k++) {
                h = fnv(h, tx(k));
                if (k > e && T[k].kind == T_ID && (tx(k) == "for" || tx(k) == "do") && !in_directive(k)) f.fors.push_back(k);
            }
            f.key = h;
            out.push_back(std::move(f));
            i = z - 1;
        }
    }
private:
    std::string_view s;
    const std::vector<Tok>& T;
};

inline const char* prologue() {
    return "extern int gpucc_rt_kernel(const char*, double, double, int, void* const*, const long*, const char*, const long*, const double*); "
           "extern long gpucc_rt_kernel_force; ";
}

// Rewrite one translation unit. Returns the number of nests wrapped; `out` is set only when > 0.
// `report` receives one line per entry used or found stale; with `keys` also one line per function
// (name, hash, number of loops), which is how the tool learns the hash to record.
// `any_key`: use an entry whatever the function's hash (the tool's own checks on text preprocessed
// by another compiler; never set inside gpucc).
inline int rewrite(std::string_view src, const std::vector<Entry>& entries, std::string& out,
                   std::vector<std::string>* report = nullptr, bool keys = false, bool any_key = false) {
    if (entries.empty() && !keys) return 0;
    bool named = keys;
    for (const Entry& e : entries) if (src.find(e.func) != std::string_view::npos) { named = true; break; }
    if (!named) return 0;
    std::vector<Tok> toks;
    gpucc_offload::lex(src, toks);
    Scan sc(src, toks);
    std::vector<Func> fns;
    sc.functions(fns);
    struct Cut { uint32_t t0, t1; const Entry* e; };
    std::vector<Cut> cuts;
    char buf[160];
    for (const Func& f : fns) {
        if (keys && report) {
            snprintf(buf, sizeof buf, "fn %s ppkey=%016llx loops=%zu", f.name.c_str(), (unsigned long long)f.key, f.fors.size());
            report->push_back(buf);
        }
        for (const Entry& e : entries) {
            if (e.func != f.name) continue;
            if (e.ppkey != f.key && !any_key) {
                if (report) report->push_back("stale entry " + e.id + " for " + f.name + ": the function's text has changed; nest left alone");
                continue;
            }
            if (e.nest < 0 || (size_t)e.nest >= f.fors.size()) {
                if (report) report->push_back("entry " + e.id + " for " + f.name + ": no such loop; left alone");
                continue;
            }
            uint32_t t0 = f.fors[e.nest], t1 = sc.stmt_end(t0);
            if (!t1 || t1 > f.t_close - 1) {
                if (report) report->push_back("entry " + e.id + " for " + f.name + ": cannot delimit the loop; left alone");
                continue;
            }
            bool clash = false;
            for (const Cut& c : cuts) if (t0 < c.t1 && c.t0 < t1) clash = true;
            if (clash) {
                if (report) report->push_back("entry " + e.id + " for " + f.name + ": overlaps another entry; left alone");
                continue;
            }
            cuts.push_back({t0, t1, &e});
            if (report) report->push_back("kernel " + e.id + " for " + f.name + ", loop " + std::to_string(e.nest));
        }
    }
    if (cuts.empty()) return 0;
    for (size_t i = 1; i < cuts.size(); i++)
        for (size_t j = i; j > 0 && cuts[j].t0 < cuts[j - 1].t0; j--) std::swap(cuts[j], cuts[j - 1]);
    out.clear();
    out.reserve(src.size() + cuts.size() * 2048 + 256);
    out += prologue();
    size_t at = 0;
    for (const Cut& c : cuts) {
        size_t b = toks[c.t0].off, e = toks[c.t1 - 1].off + toks[c.t1 - 1].len;
        out.append(src.substr(at, b - at));
        out += c.e->open;
        out += ' ';
        out.append(src.substr(b, e - b));
        out += c.e->close;
        at = e;
    }
    out.append(src.substr(at));
    return (int)cuts.size();
}

// Read the [gpu-kernels] section of a sidecar file. Lines:
//     gpu-kernel <file> <function> id=<id> ppkey=<16 hex digits> [ppkey=...] nest=<k> ...
//     open <id> <text to the end of the line>
//     close <id> <text>                     (optional; " }" when absent)
// "@GKDIR@" in the text stands for the directory of the sidecar file (where the kernel libraries
// are). Other sections and other record words are skipped. False: the file cannot be read.
inline bool load(const std::string& path, std::vector<Entry>& out) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    std::string all;
    char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) all.append(buf, n);
    fclose(f);
    std::string dir = ".";
    size_t slash = path.rfind('/');
    if (slash != std::string::npos) dir = path.substr(0, slash);
    if (dir.empty()) dir = "/";
    if (dir[0] != '/') {
        if (const char* pwd = getenv("PWD")) dir = std::string(pwd) + "/" + dir;
    }
    bool in = false;
    size_t first = out.size();
    for (size_t at = 0; at < all.size();) {
        size_t e = all.find('\n', at);
        if (e == std::string::npos) e = all.size();
        std::string line = all.substr(at, e - at);
        at = e + 1;
        if (!line.empty() && line[0] == '[') { in = (line.rfind("[gpu-kernels]", 0) == 0); continue; }
        if (!in) continue;
        if (line.rfind("gpu-kernel ", 0) == 0) {
            Entry en;
            std::vector<std::string> w;
            for (size_t i = 0; i < line.size();) {
                size_t j = line.find(' ', i);
                if (j == std::string::npos) j = line.size();
                if (j > i) w.push_back(line.substr(i, j - i));
                i = j + 1;
            }
            if (w.size() < 3) continue;
            en.func = w[2];
            std::vector<uint64_t> keys;   // one per preprocessor configuration the tool verified
            for (size_t i = 3; i < w.size(); i++) {
                if (w[i].rfind("id=", 0) == 0) en.id = w[i].substr(3);
                else if (w[i].rfind("ppkey=", 0) == 0) keys.push_back(strtoull(w[i].c_str() + 6, nullptr, 16));
                else if (w[i].rfind("nest=", 0) == 0) en.nest = atoi(w[i].c_str() + 5);
            }
            if (!en.id.empty()) for (uint64_t k : keys) { en.ppkey = k; out.push_back(en); }
        } else if (line.rfind("open ", 0) == 0) {
            size_t sp = line.find(' ', 5);
            if (sp == std::string::npos) continue;
            std::string id = line.substr(5, sp - 5), text = line.substr(sp + 1);
            std::string lit;   // the directory as it may stand inside a string literal
            for (char c : dir) { if (c == '"' || c == '\\') lit += '\\'; lit += c; }
            for (size_t p = 0; (p = text.find("@GKDIR@", p)) != std::string::npos; p += lit.size()) text.replace(p, 7, lit);
            for (size_t i = first; i < out.size(); i++) if (out[i].id == id) out[i].open = text;
        } else if (line.rfind("close ", 0) == 0) {
            size_t sp = line.find(' ', 6);
            if (sp == std::string::npos) continue;
            std::string id = line.substr(6, sp - 6);
            for (size_t i = first; i < out.size(); i++) if (out[i].id == id) out[i].close = " " + line.substr(sp + 1);
        }
    }
    // an entry without its text is of no use
    size_t k = first;
    for (size_t i = first; i < out.size(); i++) if (!out[i].open.empty()) { if (k != i) out[k] = out[i]; k++; }
    out.resize(k);
    return true;
}

} // namespace gpucc_gk
