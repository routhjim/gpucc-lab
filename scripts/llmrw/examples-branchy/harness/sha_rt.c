/* SHA-256 / SHA-224 (mbedTLS) on generated data: prints digests (MIT, this repository).
   sha_rt bench | mixed | adversarial */
#include "datagen.h"
#include "mbedtls/sha256.h"

static void hex(const char* what, size_t n, const unsigned char* d, int len) {
    printf("%s n=%zu ", what, n);
    for (int i = 0; i < len; i++) printf("%02x", d[i]);
    printf("\n");
}
int main(int argc, char** argv) {
    const char* set = argc > 1 ? argv[1] : "bench";
    unsigned char out[32];
    if (!strcmp(set, "bench")) {
        size_t N = 64 * 1024 * 1024;
        unsigned char* buf = malloc(N);
        for (size_t i = 0; i < N; i++) buf[i] = (unsigned char)(i & 0xFF);
        if (mbedtls_sha256_ret(buf, N, out, 0)) return 1;
        hex("sha256 counter", N, out, 32);
        return 0;
    }
    size_t N = 3 * 1024 * 1024 + 5;
    unsigned char* buf = malloc(N);
    if (!strcmp(set, "mixed")) {
        static const char* ks[] = { "text", "random", "binary", "mixed", "zeros" };
        for (int k = 0; k < 5; k++) { dg_fill(ks[k], buf, N, k); mbedtls_sha256_ret(buf, N - k * 1001, out, k & 1); hex(ks[k], N - k * 1001, out, (k & 1) ? 28 : 32); }
        static const size_t chunks[] = { 1, 7, 55, 56, 63, 64, 65, 119, 120, 128, 1000, 4096, 100003 };
        dg_fill("mixed", buf, N, 99);
        for (int c = 0; c < 13; c++) {
            mbedtls_sha256_context ctx; mbedtls_sha256_init(&ctx); mbedtls_sha256_starts_ret(&ctx, c % 3 == 2);
            size_t total = 200000 + chunks[c] * 3 + c, i = 0, step = chunks[c];
            while (i < total) { size_t k = total - i < step ? total - i : step; mbedtls_sha256_update_ret(&ctx, buf + i, k); i += k; if (c % 4 == 1) step = step % 97 + 1; }
            mbedtls_sha256_context copy; mbedtls_sha256_init(&copy); mbedtls_sha256_clone(&copy, &ctx);
            mbedtls_sha256_finish_ret(&ctx, out); hex("chunked", total, out, 32);
            mbedtls_sha256_update_ret(&copy, buf, c); mbedtls_sha256_finish_ret(&copy, out); hex("clone+", total + c, out, 32);
            mbedtls_sha256_free(&ctx); mbedtls_sha256_free(&copy);
        }
    } else {
        dg_fill("random", buf, 4096, 7);
        for (size_t n = 0; n <= 300; n++) { mbedtls_sha256_ret(buf + (n % 5), n, out, 0); hex("len", n, out, 32); }
        for (size_t n = 0; n <= 130; n += 3) { mbedtls_sha256_ret(buf + 1, n, out, 1); hex("len224", n, out, 28); }
        memset(buf, 0xFF, 1 << 20); mbedtls_sha256_ret(buf, 1 << 20, out, 0); hex("ones", 1 << 20, out, 32);
        memset(buf, 0, 1 << 20); mbedtls_sha256_ret(buf, (1 << 20) - 9, out, 0); hex("zeros", (1 << 20) - 9, out, 32);
        mbedtls_sha256_ret((const unsigned char*)"abc", 3, out, 0); hex("abc", 3, out, 32);
        /* mbedtls_sha256_self_test() is left out: it fails when built by gpucc at 36a772a, because the
           compiler drops brace-enclosed string initialisers (examples-branchy/found/brace_str.c) */
    }
    return 0;
}
