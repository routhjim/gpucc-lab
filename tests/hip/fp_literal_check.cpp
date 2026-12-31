// src/fp_literal.hpp against strtod / strtof: known hard cases, random values, exact half-way points and
// their neighbours, long digit strings, hexadecimal. usage: fp_literal_check [scale in percent]
#include "../../src/fp_literal.hpp"
#include <stdio.h>
#include <stdlib.h>
#include <random>
#include <string>
static long bad, n;
static void ck(const std::string& s) {
    n++;
    const bool h = s.size() > 1 && s[1] == 'x';
    const double d = strtod(s.c_str(), 0); const float g = strtof(s.c_str(), 0); uint64_t a; uint32_t b; memcpy(&a, &d, 8); memcpy(&b, &g, 4);
    const uint64_t x = h ? fpl_hex(s.data(), s.size(), false) : fpl_decimal(s.data(), s.size(), false);
    const uint64_t y = h ? fpl_hex(s.data(), s.size(), true) : fpl_decimal(s.data(), s.size(), true);
    if ((x != a || y != b) && bad++ < 10) printf("%.60s: %lx want %lx | %lx want %x\n", s.c_str(), x, a, y, b);
}
int main(int argc, char** argv) {
    const int pc = argc > 1 ? atoi(argv[1]) : 100; std::mt19937_64 r(7); static char t[4000];
    for (const char* s : {"0", "0.0", "0e5", "1e300", "1e23", "1e50", "1e-30", "2.2250738585072014e-308", "4.9e-324", "2.4703282292062327e-324", "2.4703282292062328e-324",
         "1.7976931348623157e308", "1.7976931348623158e308", "1.7976931348623159e308", "1e309", "1e-400", "3.4028235e38", "3.4028236e38", "1.401298464324817e-45", "7.006492321624085e-46",
         ".5", "5.", "00001.50", "1e+5", "9007199254740993", "9007199254740993.0000000000000000000000001", "0x1p-1074", "0x1p-1075", "0x1.0000000000001p-1075", "0x1.fffffffffffff8p1023",
         "0x1.fffffep127", "0x1.ffffffp127", "0x.8p0", "0x10.p0", "0x123456789abcdef123.8p-3", "0x0p0", "100000000000000000000000000000000000000000000000000000000000000000000000",
         "0.000000000000000000000000000000000000000000000000000000000000001e60"}) ck(s);
    for (int i = 0; i < 15000 * pc; i++) { uint64_t u = r() >> 1; double d; memcpy(&d, &u, 8); if (d - d != 0) continue; snprintf(t, sizeof t, "%.*e", (int)(r() % 20), d); ck(t); }
    for (int i = 0; i < 4000 * pc; i++) { uint32_t u = r() & 0x7fffffff; float g; memcpy(&g, &u, 4); if (g - g != 0) continue; snprintf(t, sizeof t, "%.*g", (int)(1 + r() % 12), g); ck(t); }
    for (int i = 0; i < 400 * pc; i++) {
        uint64_t u = r() % 0x7fefffffffffffffull; if (i % 3 == 0) u &= 0xfffffffffffffull >> (r() % 50);
        double d, e; memcpy(&d, &u, 8); u++; memcpy(&e, &u, 8); snprintf(t, sizeof t, "%.*Lf", 1100, ((long double)d + e) / 2);
        std::string s = t; ck(s); ck(s + "1"); s[s.find_last_not_of("0.")]--; ck(s + "9");
        uint32_t v = r() % 0x7f7fffff; float a, b; memcpy(&a, &v, 4); v++; memcpy(&b, &v, 4); snprintf(t, sizeof t, "%.*f", 170, ((double)a + b) / 2);
        s = t; ck(s); ck(s + "1"); s[s.find_last_not_of("0.")]--; ck(s + "9");
    }
    for (int i = 0; i < 4000 * pc; i++) {
        std::string s = "0x"; const int k = 1 + r() % 22; for (int j = 0; j < k; j++) { if (j && s.find('.') == s.npos && r() % 4 == 0) s += '.'; s += "0123456789abcdef"[r() % 16]; }
        ck(s + "p" + std::to_string((int)(r() % 2300) - 1150));
    }
    for (int i = 0; i < 3000 * pc; i++) {
        std::string s; const int k = 1 + r() % 40; for (int j = 0; j < k; j++) s += (char)('0' + r() % 10);
        if (r() & 1) s.insert(r() % (k + 1), "."); if (r() & 1) s += "e" + std::to_string((int)(r() % 80) - 40); ck(s);
    }
    printf("%ld literals, %ld wrong\n", n, bad); return bad != 0;
}
