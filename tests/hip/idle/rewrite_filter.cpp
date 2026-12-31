// The -fidle-cores rewriter alone: preprocessed C on stdin, rewritten C on stdout, report on stderr.
#include "../../../src/idle_rewrite.hpp"
#include <cstdio>
#include <iostream>
#include <iterator>
int main() {
    std::string s((std::istreambuf_iterator<char>(std::cin)), {}), o; std::vector<std::string> r;
    int n = gpucc_ic::rewrite(s, o, &r);
    for (auto& l : r) fprintf(stderr, "%s\n", l.c_str());
    fputs((n ? o : s).c_str(), stdout); return 0;
}
