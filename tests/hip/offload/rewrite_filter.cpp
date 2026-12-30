// The -fgpu-offload source rewrite as a stand-alone filter: preprocessed C on stdin, rewritten C
// on stdout, one line per recognised nest on stderr. Lets any C compiler check the rewrite:
//   gcc -E prog.c | rewrite_filter > prog.i.c && gcc prog.i.c -lgpucc_offload
#include "../../../src/gpu_offload_rewrite.hpp"
#include <cstdio>
#include <iostream>
#include <iterator>

int main() {
    std::string in((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>()), out;
    std::vector<std::string> rep;
    int n = gpucc_offload::rewrite(in, out, &rep);
    for (auto& r : rep) fprintf(stderr, "gpu-offload: %s\n", r.c_str());
    fprintf(stderr, "gpu-offload: %d nest(s)\n", n);
    fputs(n ? out.c_str() : in.c_str(), stdout);
    return 0;
}
