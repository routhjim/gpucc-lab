// SHA-256 of 16 MB with mbedTLS (tests/hip/regress.sh: correctness against a gcc build and the
// "perf sha256" speed guard). The compression function keeps its working variables in a local
// struct of arrays, which makes it a test of how local aggregates are compiled.
#include <stdio.h>
#include <stdlib.h>
#include "mbedtls/sha256.h"
int main(void) {
    size_t N = 16 * 1024 * 1024;
    unsigned char *buf = malloc(N), out[32];
    if (!buf) return 1;
    for (size_t i = 0; i < N; i++) buf[i] = (unsigned char)((i * 131 + (i >> 9)) & 0xFF);
    if (mbedtls_sha256_ret(buf, N, out, 0) != 0) return 1;
    if (mbedtls_sha256_ret(buf + 1, N - 3, out, 1) != 0) return 1;   /* SHA-224, unaligned, odd length */
    for (int i = 0; i < 28; i++) printf("%02x", out[i]);
    printf("\n");
    return 0;
}
