// The checker of src/check.hpp without a GPU, for tests on preprocessed text (gcc -E, or GPUCC_CHECK_DUMP):
//     g++ -O2 -std=c++17 -pthread scripts/check/chk.cpp -o .t/chk
//     chk [-s steps] [-j threads] [-v] [-old] [-base header.i] file.i...    (@list: names from a file)
// One line per error; the last line has the sums. Exit status 1: a file was refused.
#include "../../src/check.hpp"
#include <cstdio>
#include <fstream>
#include <iterator>
using namespace gpucc_chk;
int main(int argc, char** argv) {
    Options o; std::vector<std::string> names; std::string base; bool verbose = false; size_t batch = 64;
    for (int a = 1; a < argc; a++) {
        const std::string s = argv[a];
        if (s == "-s") o.steps = atoi(argv[++a]); else if (s == "-j") o.threads = atoi(argv[++a]); else if (s == "-v") verbose = true; else if (s == "-old") o.relax = RELAX_ALL; else if (s == "-base") base = argv[++a];
        else if (s[0] == '@') { std::ifstream f(s.substr(1)); for (std::string l; std::getline(f, l);) if (!l.empty()) names.push_back(l); } else names.push_back(s);
    }
    auto read = [](const std::string& n) { std::ifstream f(n, std::ios::binary); return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>()); };
    std::vector<std::unique_ptr<Unit>> bu; std::string btext; const Unit* B = nullptr;
    if (!base.empty()) { btext = read(base); Result r = check({btext}, {}, o, bu, true); B = bu[0].get(); for (auto& d : r.files[0]) printf("%s: %u: %s\n", base.c_str(), d.at, d.msg.c_str()); }
    std::map<std::string, uint64_t> gave; uint64_t tok = 0, bad = 0, files = 0; double ms = 0;
    for (size_t b = 0; b < names.size(); b += batch) {
        std::vector<std::string> txt; for (size_t f = b; f < names.size() && f < b + batch; f++) txt.push_back(read(names[f]));
        std::vector<std::string_view> tv(txt.begin(), txt.end()); std::vector<std::unique_ptr<Unit>> un;
        Result r = check(tv, std::vector<const Unit*>(tv.size(), B), o, un); tok += r.tokens; ms += r.ms; files += tv.size();
        for (auto& g : r.gave_up) gave[g.first] += g.second;
        for (size_t f = 0; f < tv.size(); f++) {
            bad += !r.files[f].empty();
            for (const Diag& d : r.files[f]) {
                // the place by `# 12 "file"` lines
                size_t line = 1; std::string file = names[b + f]; const std::string& s = txt[f];
                for (size_t p = 0; p < d.at && p < s.size();) { size_t e = s.find('\n', p); if (e == s.npos) e = s.size(); if (s[p] == '#' && p + 2 < s.size() && s[p + 1] == ' ' && isdigit((unsigned char)s[p + 2])) { line = strtoul(&s[p + 2], nullptr, 10); size_t q = s.find('"', p), z = q < e ? s.find('"', q + 1) : q; if (q < e) file = s.substr(q + 1, z - q - 1); } else if (e < d.at) line++; p = e + 1; }
                printf("%s:%zu: error: %s", file.c_str(), line, d.msg.c_str());
                if (verbose) { size_t l = s.rfind('\n', d.at ? d.at - 1 : 0); l = l == s.npos ? 0 : l + 1; if (d.at - l > 100) l = d.at - 100; size_t e = s.find('\n', d.at); if (e == s.npos || e > d.at + 60) e = std::min(s.size(), (size_t)d.at + 60); printf("   [%s] | %s<<*>>%s", names[b + f].c_str(), s.substr(l, d.at - l).c_str(), s.substr(d.at, e - d.at).c_str()); }
                printf("\n");
            }
        }
    }
    printf("%llu files, %llu refused, %llu tokens, %.1f ms", (unsigned long long)files, (unsigned long long)bad, (unsigned long long)tok, ms);
    for (auto& g : gave) printf("; %s: %llu", g.first.c_str(), (unsigned long long)g.second);
    printf("\n"); return bad != 0;
}
