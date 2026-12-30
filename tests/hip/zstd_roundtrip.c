
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include "zstd.h"
int main(void) {
    size_t N = 4 * 1024 * 1024;
    unsigned char *src = malloc(N), *dst = malloc(N + 65536), *chk = malloc(N);
    for (size_t i = 0; i < N; i++) src[i] = (unsigned char)((i * 31 + (i >> 7)) & 0x3F);
    size_t csz = 0, dsz = 0;
    for (int rep = 0; rep < 60; rep++) {
    csz = ZSTD_compress(dst, N + 65536, src, N, 3);
    assert(!ZSTD_isError(csz));
    dsz = ZSTD_decompress(chk, N, dst, csz);
    }
    assert(dsz == N && memcmp(src, chk, N) == 0);
    printf("zstd 4MB->%zu OK\n", csz);
    return 0;
}
