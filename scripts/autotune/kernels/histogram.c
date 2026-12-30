#include "kernels.h"
void k_histogram(uint32_t* hist, const uint8_t* data, int n) {
    for (int i = 0; i < n; i++) hist[data[i]]++;
}
