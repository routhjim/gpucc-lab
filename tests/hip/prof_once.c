// A compile with a profile inlines at least what a plain one does (tests/hip/regress.sh): functions with one call place (longer than
// any other callee, with loops), small helpers that the profile calls cold, and a callee that does all its work in one call.
#include <stdio.h>

static unsigned g[64];

static unsigned cold_once(unsigned x) {            // one call place, runs once
    unsigned s = 1;
    for (int i = 0; i < 64; i++) { g[i] = x * (unsigned)i + 7u; s += g[i] >> 3; }
    for (int i = 1; i < 64; i++) { if (g[i] & 1u) s ^= g[i - 1] << 2; else s += g[i - 1] + 5u; }
    for (int i = 63; i > 0; i--) { if (g[i] > g[i - 1]) s += 3u; else s -= g[i] & 15u; }
    return s;
}
static unsigned heavy_once(unsigned x) {           // one call place, thousands of rounds in one call
    unsigned s = x;
    for (int r = 0; r < 200; r++)
        for (int i = 0; i < 64; i++) { s += g[i] ^ (unsigned)r; if (s & 64u) s = (s << 1) | (s >> 31); else s ^= 0x55u + (unsigned)i; }
    return s;
}
static unsigned small(unsigned a, unsigned b) { if (a > b) return a - b + (a & 3u); return b - a + (b & 7u) * 3u + (a ^ b) % 11u; }
static unsigned never_once(unsigned x) {           // one call place, never runs
    unsigned s = 0;
    for (int i = 0; i < 64; i++) { s += g[i] * x; if (s & 1u) s >>= 1; else s = s * 3u + 1u; s ^= (unsigned)i; g[i] = s; }
    return s + small(s, x);
}
int main(int argc, char** argv) {
    (void)argv;
    unsigned s = cold_once((unsigned)argc);
    s += heavy_once(s);
    for (int i = 0; i < 64; i++) s += small(g[i], s);
    if (argc > 5) s += never_once(s);
    printf("prof_once %u\n", s);
    return 0;
}
