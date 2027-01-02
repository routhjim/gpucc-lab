// The range cutting of src/gpu_range_cut.hpp as a stand-alone filter: preprocessed C on stdin, rewritten C on stdout, one line per loop on stderr.
//   cut_filter < prog.i > prog.cut.i
#include "../../../src/gpu_range_cut.hpp"
#include <cstdio>
#include <iostream>
#include <iterator>

int main() {
    std::string in((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>()), out; std::vector<std::string> rep;
    const int n = gpucc_cut::rewrite(in, out, gpucc_cut::Options(), &rep);
    for (auto& r : rep) fprintf(stderr, "cut: %s\n", r.c_str());
    fputs(n ? out.c_str() : in.c_str(), stdout);
    return 0;
}
