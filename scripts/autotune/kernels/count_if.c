#include "kernels.h"
int k_count_if(const int32_t* a, int n, int32_t lo, int32_t hi) {
    int c = 0;
    for (int i = 0; i < n; i++) if (a[i] >= lo && a[i] < hi) c++;
    return c;
}
