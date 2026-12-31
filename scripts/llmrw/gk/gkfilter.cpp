// The -fgpu-kernels source rewrite (src/gpu_kernel_rewrite.hpp) as a stand-alone program, for
// scripts/llmrw/llmgk.py: preprocessed C on stdin.
//   gkfilter keys                        one line per function: name, token hash, number of loops
//   gkfilter apply ENTRIES [--any-key]   rewritten C on stdout, one line per entry on stderr
// ENTRIES is a file in the sidecar format ([gpu-kernels] section). --any-key uses an entry whatever
// the function's hash: text preprocessed by gcc is not token for token what gpucc's preprocessor
// produces, and the tool's own builds are of a source it has just hashed itself.
#include "../../../src/gpu_kernel_rewrite.hpp"
#include <cstring>
#include <iostream>
#include <iterator>

int main(int argc, char** argv) {
    std::string in((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>()), out;
    std::vector<std::string> rep;
    std::vector<gpucc_gk::Entry> entries;
    if (argc >= 2 && !strcmp(argv[1], "keys")) {
        gpucc_gk::rewrite(in, entries, out, &rep, true);
        for (auto& r : rep) puts(r.c_str());
        return 0;
    }
    if (argc < 3 || strcmp(argv[1], "apply")) { fprintf(stderr, "usage: gkfilter keys | apply ENTRIES [--any-key]\n"); return 2; }
    if (!gpucc_gk::load(argv[2], entries)) { fprintf(stderr, "gkfilter: cannot read %s\n", argv[2]); return 2; }
    bool any = argc > 3 && !strcmp(argv[3], "--any-key");
    int n = gpucc_gk::rewrite(in, entries, out, &rep, false, any);
    for (auto& r : rep) fprintf(stderr, "gpu-kernels: %s\n", r.c_str());
    fprintf(stderr, "gpu-kernels: %d nest(s)\n", n);
    fputs(n ? out.c_str() : in.c_str(), stdout);
    return 0;
}
