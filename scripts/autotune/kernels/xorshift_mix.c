#include "kernels.h"
uint32_t k_xorshift_mix(uint32_t* a, int n) {
    uint32_t h = 2166136261u;
    for (int i = 0; i < n; i++) {
        uint32_t x = a[i];
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        a[i] = x;
        h = (h ^ x) * 16777619u;
    }
    return h;
}
