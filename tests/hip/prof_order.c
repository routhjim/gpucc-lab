// The order of the blocks with measured counts (tests/hip/regress.sh): every arm that never runs holds a constant 0x5A5A00xx, and with the profile
// none of them may stand in front of the last arm that does run (they hold 0x3C3C00xx). The guess has nothing to go by here.
#include <stdio.h>

unsigned g, h;
int mode = 3;

__attribute__((noinline)) unsigned arms(unsigned x, unsigned n) {
    unsigned s = 0;
    for (unsigned i = 0; i < n; i++) {
        x = x * 1103515245u + 12345u;
        unsigned v = (x >> 16) & 255u;
        if (v > 300u) { g ^= 0x5A5A0001u; s += h * v; } else { g ^= 0x3C3C0001u; s += v; }
        if (v < 200u || (v & 1u)) { h += g ^ 0x3C3C0002u; s ^= v << 3; } else if (v == 999u) { h -= g ^ 0x5A5A0002u; s ^= h; }
        s += (v & 512u) ? g * 0x5A5A0003u + s : g * 0x3C3C0003u + v;
        switch (v & 7u) {
            case 0: s += h ^ 0x3C3C0004u; break;
            case 1: s ^= g + 0x3C3C0005u; g++; break;
            case 2: s += v * 0x3C3C0006u; break;
            case 9: s ^= g + 0x5A5A0004u; h += 3u; break;
            case 10: s -= h ^ 0x5A5A0005u; g += 5u; break;
            case 11: s ^= v * 0x5A5A0006u; h ^= s; break;
            default: s += 0x3C3C0007u ^ v; break;
        }
        if (mode != 3) { s ^= 0x5A5A0007u; h++; }
    }
    return s;
}
// a loop that goes round many times inside one that does not, `while (n--)`, a loop left from the middle
__attribute__((noinline)) unsigned rounds(const unsigned char* p, unsigned n) {
    unsigned s = 1, k = n;
    while (k--) { if (p[k] == 255u) { s = s * 31u + k; continue; } s += p[k]; if (s > 0xFFFFFFF0u) break; }
    do { for (unsigned i = 0; i < n; i++) { if (p[i] == 7u && p[(i + 1u) % n] == 9u) return s ^ i; s = (s << 1) | (s >> 31); } n >>= 1; } while (n > 3u && s != 42u);
    return s;
}
int main(void) {
    unsigned char b[200];
    unsigned s = arms(1u, 20000u);
    for (int i = 0; i < 200; i++) b[i] = (unsigned char)(i * 37 + 1);
    for (int i = 0; i < 50; i++) { b[i] ^= (unsigned char)i; s = s * 7u + rounds(b, 200u); }
    printf("prof_order %u %u %u\n", s, g, h);
    return 0;
}
