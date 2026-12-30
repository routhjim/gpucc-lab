#include "kernels.h"
void k_prefix_sum(uint32_t* a, int n) {
    for (int i = 1; i < n; i++) a[i] += a[i - 1];
}
