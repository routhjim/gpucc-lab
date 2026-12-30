#include "kernels.h"
void k_byte_scale(uint8_t* dst, const uint8_t* src, int n, int num, int shift) {
    for (int i = 0; i < n; i++) {
        int v = (src[i] * num) >> shift;
        dst[i] = (uint8_t)(v > 255 ? 255 : v);
    }
}
