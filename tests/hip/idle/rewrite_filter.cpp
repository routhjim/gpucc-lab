// The -fidle-cores rewriter alone. rewrite_filter < in.i > out.c, or rewrite_filter a.i b.i ... for files that are linked
// together (writes a.i.c, b.i.c, ...). Report on stderr.
#include "../../../src/idle_rewrite.hpp"
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
int main(int argc, char** argv) {
    std::vector<std::string> s, o; std::vector<std::vector<std::string>> r;
    if (argc < 2) s.emplace_back(std::istreambuf_iterator<char>(std::cin), std::istreambuf_iterator<char>());
    for (int i = 1; i < argc; i++) { std::ifstream f(argv[i]); s.emplace_back(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()); }
    gpucc_ic::rewrite_all({s.begin(), s.end()}, o, &r, argc > 2, true);
    for (size_t i = 0; i < s.size(); i++) {
        for (auto& l : r[i]) fprintf(stderr, "%s\n", l.c_str());
        const std::string& t = o[i].empty() ? s[i] : o[i];
        if (argc < 2) fputs(t.c_str(), stdout); else std::ofstream(std::string(argv[i + 1]) + ".c") << t;
    }
    return 0;
}
