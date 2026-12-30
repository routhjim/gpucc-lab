#include "kernels.h"
void k_stencil(float* out, const float* in, int w, int h) {
    for (int y = 1; y < h - 1; y++)
        for (int x = 1; x < w - 1; x++)
            out[y * w + x] = 0.2f * (in[y * w + x] + in[y * w + x - 1] + in[y * w + x + 1] +
                                     in[(y - 1) * w + x] + in[(y + 1) * w + x]);
}
