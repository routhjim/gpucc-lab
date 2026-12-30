// Both loop recognisers as one stand-alone report tool (no GPU, no gpucc): preprocessed C on stdin,
// one line per loop on stdout:
//   vec accept <offset> <function>: <what>
//   vec reject <offset> <function>: <reason>
//   offload accept <offset> <what>
// <offset> is the byte offset of the `for` keyword in the input. With "emit" as an argument the
// rewritten text (vectoriser after offload, as in the compiler) goes to stderr instead of nowhere.
//   recog [reassoc] [emit] < prog.i
#include "../../src/gpu_offload_rewrite.hpp"
#include "../../src/gpu_vec_rewrite.hpp"
#include <cstdio>
#include <iostream>
#include <iterator>

int main(int argc, char** argv) {
    gpucc_vec::Options o;
    o.report_pos = true;
    bool emit = false;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "reassoc")) o.fp_reassoc = true;
        if (!strcmp(argv[i], "emit")) emit = true;
    }
    std::string in((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>()), out;
    std::vector<std::string> rep;
    gpucc_vec::rewrite(in, out, o, &rep);
    for (auto& r : rep) {
        const size_t at = r.rfind(" @");
        if (at == std::string::npos) continue;   // the summary line about memcpy calls
        const std::string body = r.substr(0, at), off = r.substr(at + 2);
        const bool rej = body.find(" not vectorised: ") != std::string::npos;
        printf("vec %s %s %s\n", rej ? "reject" : "accept", off.c_str(), body.c_str());
    }
    // the offload recogniser reports accepted nests only; this is its rewrite() loop, kept in step
    // with src/gpu_offload_rewrite.hpp, so that the nests' positions are known
    std::string out2;
    int n = 0;
    {
        using namespace gpucc_offload;
        std::vector<gpucc_offload::Tok> toks;
        gpucc_offload::lex(in, toks);
        std::vector<Match> ms;
        Parser ps(in, toks);
        int depth = 0;
        for (uint32_t i = 0; i < toks.size(); i++) {
            if (toks[i].kind == gpucc_offload::T_PUNCT) { char c = in[toks[i].off]; if (c == '{') depth++; else if (c == '}') depth--; continue; }
            if (toks[i].kind != gpucc_offload::T_ID || toks[i].len != 3 || depth < 1 || in.compare(toks[i].off, 3, "for") != 0) continue;
            Match m;
            if (!ps.match(i, m)) continue;
            ms.push_back(m);
            i = m.t1 - 1;
        }
        if (!ms.empty()) drop_qualified(in, toks, ms);
        for (const Match& m : ms) printf("offload accept %u %s\n", (unsigned)toks[m.t0].off, m.what.c_str());
        n = gpucc_offload::rewrite(in, out2, nullptr);
    }
    if (emit) {
        std::string t = n > 0 ? out2 : in, t2;
        gpucc_vec::Options o2 = o; o2.report_pos = false;
        int m = gpucc_vec::rewrite(t, t2, o2, nullptr);
        fputs(m ? t2.c_str() : t.c_str(), stderr);
    }
    return 0;
}
