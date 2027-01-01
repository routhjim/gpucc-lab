// The bounds checks of the generated kernels (kernel_prologue() in src/gpu_nest_rewrite.hpp), run on the CPU: ranges that are
// inside, and every way to be outside. Wrong kernels are never run on a GPU for this. First argument "print": the text.
#ifndef CHECKS
#include "../../../src/gpu_nest_rewrite.hpp"
#include <cstdio>
int main() {
    const std::string s = gpucc_nest::kernel_prologue();
    auto cut = [&](const char* a, const char* b) { const size_t i = s.find(a), j = s.find(b, i); return i == std::string::npos || j == std::string::npos ? std::string("#error no such text\n") : s.substr(i, j - i); };
    printf("#define __gk_global\n#define __gk_fn static inline\n%s%s", cut("struct __gk_args", "\n").c_str(), "\n");
    printf("%s", cut("template <class T> __gk_fn __gk_global T* __gk_in", "// the first and the last").c_str());
    printf("%s", cut("template <class F, class I>", "__gk_fn void __gk_pos").c_str());
}
#else
#include CHECKS
#include <cstdio>
#include <cstdlib>
static double mem[64 * 64]; static int bad, n;
static void expect(bool got, bool want, const char* what) { n++; if (got != want) { bad++; printf("wrong: %s\n", what); } }
int main() {
    // the kernel's copy holds rows 8 to 55 of a[64][64]
    __gk_args g = {}; double (*a)[64] = mem ? (double (*)[64])mem : 0; g.buf[1] = mem; g.off[1] = 8 * 64 * 8; g.len[1] = 48 * 64 * 8;
    auto row = [&](long i, int lo, int hi) { return __gk_ends([&](const int j) { return &a[i][j]; }, lo, hi, (long)(hi - lo) * 8, g, 1); };
    auto col = [&](long j, int lo, int hi) { return __gk_ends([&](const int i) { return &a[i][j]; }, lo, hi, (long)(hi - lo) * 64 * 8, g, 1); };
    expect(row(8, 0, 63), true, "first row"); expect(row(55, 0, 63), true, "last row"); expect(row(30, 63, 0), true, "backwards"); expect(row(30, 5, 5), true, "one iteration");
    expect(row(8, -1, 63), false, "one before"); expect(row(55, 0, 64), false, "one past"); expect(row(7, 0, 63), false, "row before"); expect(row(56, 0, 0), false, "row past");
    expect(row(55, 64, 0), false, "backwards from outside"); expect(row(8, 5, -1), false, "backwards to outside");
    expect(col(0, 8, 55), true, "column"); expect(col(63, 8, 55), true, "last column"); expect(col(0, 7, 55), false, "column from before"); expect(col(63, 8, 56), false, "column past");
    for (int k = 0; k < 2000; k++) expect(row((long)(((unsigned long)rand() << 31 ^ (unsigned long)rand()) >> 20) + 56, 0, 63), false, "a counter without a value");
    // both ends inside, but the subscript went around in 32 bits in between
    expect(__gk_ends([&](const int j) { return &a[8][(int)((unsigned)j * 0x40000000u)]; }, 0, 4, 4L * 0x40000000L * 8, g, 1), false, "wrapped around");
    expect(__gk_ends([&](const int j) { return &a[20][j * j]; }, -3, 3, 6L * 8, g, 1), false, "not linear");
    bool b = false; expect(__gk_in(&a[8][0], g, 1, b) == &a[8][0] && !b, true, "one access inside"); __gk_in(&a[55][63], g, 1, b); expect(b, false, "the last element");
    expect(__gk_in(&a[56][0], g, 1, b) == &a[8][0] && b, true, "one access past"); b = false; expect(__gk_in(&a[7][63], g, 1, b) == &a[8][0] && b, true, "one access before");
    printf("%d checks, %d wrong\n", n, bad);
    return bad != 0;
}
#endif
