/* zstd round trip on generated data: prints sizes and a hash of the compressed bytes (MIT, this repository).
   zstd_rt bench | mixed | adversarial */
#include "datagen.h"
#include "zstd.h"

static unsigned char *src, *dst, *chk;
static void one(const char* kind, size_t n, int level, int reps, uint64_t seed) {
    dg_fill(kind, src, n, seed);
    size_t csz = 0, dsz = 0;
    for (int r = 0; r < reps; r++) {
        csz = ZSTD_compress(dst, ZSTD_compressBound(n), src, n, level);
        if (ZSTD_isError(csz)) { printf("%s %zu L%d compress error %s\n", kind, n, level, ZSTD_getErrorName(csz)); return; }
        dsz = ZSTD_decompress(chk, n, dst, csz);
        if (ZSTD_isError(dsz)) { printf("%s %zu L%d decompress error %s\n", kind, n, level, ZSTD_getErrorName(dsz)); return; }
    }
    printf("%s n=%zu L%d -> %zu hash %016llx %s\n", kind, n, level, csz, (unsigned long long)dg_hash(dst, csz), dsz == n && memcmp(src, chk, n) == 0 ? "OK" : "MISMATCH");
}
static void stream(const char* kind, size_t n, int level, size_t chunk, int checksum) {
    dg_fill(kind, src, n, 55);
    ZSTD_CCtx* c = ZSTD_createCCtx();
    ZSTD_CCtx_setParameter(c, ZSTD_c_compressionLevel, level); ZSTD_CCtx_setParameter(c, ZSTD_c_checksumFlag, checksum);
    ZSTD_outBuffer o = { dst, ZSTD_compressBound(n) + 4096, 0 };
    size_t in = 0;
    do { size_t k = n - in < chunk ? n - in : chunk; ZSTD_inBuffer ib = { src + in, k, 0 }; int last = in + k == n; size_t rem;
         do { rem = ZSTD_compressStream2(c, &o, &ib, last ? ZSTD_e_end : (in / chunk % 4 == 3 ? ZSTD_e_flush : ZSTD_e_continue)); } while (!ZSTD_isError(rem) && (last ? rem != 0 : ib.pos < ib.size));
         in += k; } while (in < n);
    ZSTD_freeCCtx(c);
    ZSTD_DCtx* d = ZSTD_createDCtx();
    ZSTD_inBuffer ib = { dst, o.pos, 0 }; size_t total = 0, rc = 1; int bad = 0;
    while (ib.pos < ib.size && !bad) { ZSTD_inBuffer part = { dst, ib.pos + 777 < o.pos ? ib.pos + 777 : o.pos, ib.pos }; ZSTD_outBuffer ob = { chk + total, n - total + 16, 0 };
        rc = ZSTD_decompressStream(d, &ob, &part); if (ZSTD_isError(rc)) bad = 1; total += ob.pos; ib.pos = part.pos; }
    ZSTD_freeDCtx(d);
    printf("stream %s n=%zu L%d chunk=%zu -> %zu hash %016llx %s\n", kind, n, level, chunk, o.pos, (unsigned long long)dg_hash(dst, o.pos),
           !bad && total == n && memcmp(src, chk, n) == 0 ? "OK" : "MISMATCH");
}
int main(int argc, char** argv) {
    const char* set = argc > 1 ? argv[1] : "bench";
    size_t N = 4 * 1024 * 1024;
    src = malloc(N + 1); dst = malloc(ZSTD_compressBound(N) + 65536); chk = malloc(N + 4096);
    if (!strcmp(set, "bench")) one("pattern", N, 3, 60, 0);
    else if (!strcmp(set, "mixed")) {
        static const char* ks[] = { "text", "runs", "binary", "mixed" };
        static const int lv[] = { 1, 3, 3, 5, 9 };
        for (int k = 0; k < 4; k++) for (int j = 0; j < 5; j++) one(ks[k], 1200000 + 4099 * k + (j == 2 ? 2000000 : 0), lv[j], 1, k + j);
        one("mixed", 4000000, 3, 2, 21); one("text", 4000000, 3, 2, 22); one("text", 300000, 15, 1, 5); one("mixed", 200000, 19, 1, 6); one("binary", 700000, -3, 1, 7);
        stream("mixed", 2500000, 3, 100000, 1); stream("text", 900000, 3, 3000, 0); stream("runs", 600000, 6, 131072, 1);
    } else {
        for (size_t n = 0; n <= 24; n++) one("text", n, 3, 1, n);
        static const size_t edge[] = { 255, 256, 257, 1023, 65535, 65536, 131071, 131072, 131073, 262144, 262145 };
        for (int k = 0; k < 11; k++) { one("random", edge[k], 3, 1, k); one("zeros", edge[k], 3, 1, k); one("runs", edge[k], 3, 1, k); one("text", edge[k], 1, 1, k); }
        one("random", 2000000, 3, 1, 3); one("zeros", 4000000, 3, 1, 5); one("random", 400000, 1, 1, 6); one("random", 150000, 12, 1, 8); one("runs", 4000000, 3, 1, 9);
        one("random", 100000, -5, 1, 10); one("pattern", 131072 * 3 + 1, 3, 1, 0);
        stream("random", 300000, 3, 1000, 1); stream("zeros", 0, 3, 10, 1); stream("text", 1, 3, 1, 0);
        /* damaged input must be refused, never crash */
        dg_fill("text", src, 50000, 1); size_t csz = ZSTD_compress(dst, ZSTD_compressBound(50000), src, 50000, 3);
        for (int t = 0; t < 40; t++) { unsigned char keep = dst[(t * 97) % csz]; dst[(t * 97) % csz] ^= (unsigned char)(1 << (t % 8)); size_t r = ZSTD_decompress(chk, 50000, dst, csz);
            printf("damaged %d: %s\n", t, ZSTD_isError(r) ? ZSTD_getErrorName(r) : (r == 50000 && !memcmp(src, chk, r) ? "same" : "different")); dst[(t * 97) % csz] = keep; }
        for (size_t cut = 1; cut < csz; cut += csz / 13 + 1) { size_t r = ZSTD_decompress(chk, 50000, dst, cut); printf("truncated %zu: %s\n", cut, ZSTD_isError(r) ? ZSTD_getErrorName(r) : "ok?"); }
    }
    return 0;
}
