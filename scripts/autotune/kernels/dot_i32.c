#include "kernels.h"
int64_t k_dot_i32(const int32_t* a, const int32_t* b, int n) {
    int64_t s = 0;
    for (int i = 0; i < n; i++) s += (int64_t)a[i] * b[i];
    return s;
}
