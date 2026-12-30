
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include "zlib.h"
int main(void) {
    size_t N = 4 * 1024 * 1024;
    unsigned char *src = malloc(N), *dst = malloc(N + 65536), *chk = malloc(N);
    for (size_t i = 0; i < N; i++) src[i] = (unsigned char)((i * 31 + (i >> 7)) & 0x3F);
    uLongf dlen = (uLongf)(N + 65536), clen = (uLongf)N;
    for (int rep = 0; rep < 20; rep++) {
    dlen = (uLongf)(N + 65536); clen = (uLongf)N;
    assert(compress2(dst, &dlen, src, (uLong)N, 6) == Z_OK);
    assert(uncompress(chk, &clen, dst, dlen) == Z_OK);
    }
    assert(clen == N && memcmp(src, chk, N) == 0);
    printf("zlib 4MB->%lu OK\n", (unsigned long)dlen);
    return 0;
}
