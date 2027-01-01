// For scripts/suites/gpu_survey.py: preprocessed C on stdin; on stdout one line for every loop: file, first and last
// line, first and last token (to see what is inside what), and "taken" or why the GPU offload leaves it on the CPU.
#include "../../../src/gpu_nest_rewrite.hpp"
#include <cstdio>
#include <iostream>
#include <iterator>
using namespace gpucc_nest;

int main() {
    const std::string in((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    const sv src = in;
    std::vector<Tok> toks, all;
    gpucc_offload::lex(src, all);
    struct Mark { size_t off; long line; str file; };
    std::vector<Mark> marks;
    size_t until = 0;
    for (auto& t : all) {
        if (t.off < until) continue;
        if (t.kind == T_PUNCT && src[t.off] == '#') {
            size_t e = src.find('\n', t.off); until = e == sv::npos ? src.size() : e;
            const str l(src.substr(t.off, until - t.off)); long n; char f[1024];
            if (sscanf(l.c_str(), "# %ld \"%1023[^\"]", &n, f) == 2) marks.push_back({until + 1, n, f});
            continue;
        }
        toks.push_back(t);
    }
    std::vector<int> depth(toks.size()); int d = 0;
    for (size_t i = 0; i < toks.size(); i++) { const char c = toks[i].kind == T_PUNCT ? src[toks[i].off] : 0; if (c == '}') d--; depth[i] = d; if (c == '{') d++; }
    const Index index(src, toks, depth);
    const File file(src, toks, depth, index);
    auto line = [&](size_t off, str& f) {
        size_t a = 0, b = marks.size();
        while (a < b) { const size_t m = (a + b) / 2; if (marks[m].off <= off) a = m + 1; else b = m; }
        if (!a) { f = "?"; return 0L; }
        f = marks[a - 1].file;
        return marks[a - 1].line + (long)std::count(src.begin() + (long)marks[a - 1].off, src.begin() + (long)off, '\n');
    };
    auto close = [&](uint32_t i) { int n = 0; for (; i < toks.size(); i++) { if (file.is(i, "(")) n++; if (file.is(i, ")") && --n == 0) return i; } return i; };
    std::function<uint32_t(uint32_t)> end = [&](uint32_t i) -> uint32_t {        // the last token of the statement at i
        const uint32_t n = (uint32_t)toks.size();
        if (i >= n) return n - 1;
        if (file.is(i, "{")) { const int q = depth[i]; for (i++; i < n && !(file.is(i, "}") && depth[i] == q); i++) {} return std::min(i, n - 1); }
        const sv w = file.tx(i);
        if (w == "for" || w == "while") return end(close(i) + 1);
        if (w == "if") { const uint32_t e = end(close(i) + 1); return e + 1 < n && file.tx(e + 1) == "else" ? end(e + 2) : e; }
        if (w == "do") { const uint32_t e = end(i + 1); return close(e + 1) + 1; }
        while (i < n - 1 && !file.is(i, ";")) i++;
        return i;
    };
    uint32_t fn = 0;
    for (uint32_t i = 0; i < toks.size(); i++) {
        if (toks[i].kind == T_PUNCT && src[toks[i].off] == '{' && depth[i] == 0) fn = i;
        if (toks[i].kind != T_ID || depth[i] < 1) continue;
        const sv w = file.tx(i);
        if (w != "for" && w != "while" && w != "do") continue;
        if (w == "while" && i && file.is(i - 1, "}") ) { const uint32_t c = close(i); if (c + 1 < toks.size() && file.is(c + 1, ";")) continue; }
        const uint32_t e = end(i);
        str why, f, g;
        gpucc_offload::Parser mm(src, toks, {}); gpucc_offload::Match m;
        if (w == "for" && mm.match(i, m)) why = "taken (multiply)";
        else {
            const char* const how[] = { "nest: ", " | steps: ", " | waves: " };
            for (int k = 0; k < 3; k++) {
                if (k != 1 && w != "for") continue;
                if (k == 2 && why.find("depend on each other") == str::npos) continue;
                std::unique_ptr<Region> r(new Region(file));
                r->dense = k != 1; r->waves = k == 2;
                if (r->match(i, fn, 0)) { why = "taken"; break; }
                why += how[k] + r->why;
            }
        }
        const long a = line(toks[i].off, f), b = line(toks[e].off, g);
        printf("%s\t%ld\t%ld\t%u\t%u\t%s\n", f.c_str(), a, b, i, e, why.c_str());
    }
}
