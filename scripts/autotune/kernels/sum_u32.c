#include "kernels.h"
uint64_t k_sum_u32(const uint32_t* a, int n) {
    uint64_t s = 0;
    for (int i = 0; i < n; i++) s += a[i];
    return s;
}
