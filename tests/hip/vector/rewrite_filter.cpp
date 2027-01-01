// The loop vectoriser's source rewrite as a stand-alone filter: preprocessed C on stdin, rewritten
// C on stdout, one line per vectorised loop on stderr.
//   rewrite_filter [reassoc] [unroll=1|2|4] [copy] < prog.i > prog.vec.i
#include "../../../src/gpu_vec_rewrite.hpp"
#include <cstdio>
#include <iostream>
#include <iterator>

int main(int argc, char** argv) {
    gpucc_vec::Options o;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "reassoc")) o.fp_reassoc = o.sum_fma = true;
        if (!strncmp(argv[i], "unroll=", 7)) o.unroll = atoi(argv[i] + 7);
        if (!strcmp(argv[i], "copy")) o.wide_copy = true;
        if (!strncmp(argv[i], "order=", 6)) o.order = atoi(argv[i] + 6);
    }
    std::string in((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>()), out;
    std::vector<std::string> rep;
    int n = gpucc_vec::rewrite(in, out, o, &rep);
    for (auto& r : rep) fprintf(stderr, "vectorize: %s\n", r.c_str());
    fprintf(stderr, "vectorize: %d loop(s)\n", n);
    fputs(n ? out.c_str() : in.c_str(), stdout);
    return 0;
}
