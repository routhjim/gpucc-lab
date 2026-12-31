/* zlib round trip on generated data: prints sizes and a hash of the compressed bytes (MIT, this repository).
   zlib_rt bench                the benchmark workload of scripts/bench_runtime_hip.py
   zlib_rt mixed | adversarial  other data, levels and sizes */
#include "datagen.h"
#include "zlib.h"

static unsigned char *src, *dst, *chk;
static void one(const char* kind, size_t n, int level, int reps, uint64_t seed) {
    dg_fill(kind, src, n, seed);
    uLongf dlen = 0, clen = 0;
    for (int r = 0; r < reps; r++) {
        dlen = compressBound(n); clen = n ? n : 1;
        int e = compress2(dst, &dlen, src, (uLong)n, level);
        if (e != Z_OK) { printf("%s %zu L%d compress error %d\n", kind, n, level, e); return; }
        e = uncompress(chk, &clen, dst, dlen);
        if (e != Z_OK) { printf("%s %zu L%d uncompress error %d\n", kind, n, level, e); return; }
    }
    printf("%s n=%zu L%d -> %lu hash %016llx crc %08lx adler %08lx %s\n", kind, n, level, (unsigned long)dlen, (unsigned long long)dg_hash(dst, dlen),
           crc32(0, src, (uInt)n), adler32(1, src, (uInt)n), clen == n && memcmp(src, chk, n) == 0 ? "OK" : "MISMATCH");
}
static void stream(const char* kind, size_t n, int level, int strategy, int wbits, size_t chunk) {
    dg_fill(kind, src, n, 77);
    z_stream s; memset(&s, 0, sizeof s);
    if (deflateInit2(&s, level, Z_DEFLATED, wbits, 8, strategy) != Z_OK) { printf("init error\n"); return; }
    size_t cap = compressBound(n) + 4096, in = 0; s.next_out = dst; s.avail_out = (uInt)cap;
    while (in < n) { size_t c = n - in < chunk ? n - in : chunk; s.next_in = src + in; s.avail_in = (uInt)c; deflate(&s, in + c == n ? Z_FINISH : (in / chunk % 997 == 996 ? Z_SYNC_FLUSH : Z_NO_FLUSH)); in += c; }
    if (!n) deflate(&s, Z_FINISH);
    size_t csz = s.total_out; deflateEnd(&s);
    z_stream d; memset(&d, 0, sizeof d); inflateInit2(&d, wbits);
    d.next_in = dst; d.next_out = chk; size_t ci = 0; int e = Z_OK;
    while (e == Z_OK) { size_t c = csz - ci < 1000 ? csz - ci : 1000; d.avail_in = (uInt)c; d.avail_out = 4096; uLong before = d.total_in; e = inflate(&d, Z_NO_FLUSH); ci += d.total_in - before; if (c == 0 && e == Z_BUF_ERROR) break; }
    printf("stream %s n=%zu L%d S%d W%d chunk=%zu -> %zu hash %016llx %s\n", kind, n, level, strategy, wbits, chunk, csz, (unsigned long long)dg_hash(dst, csz),
           e == Z_STREAM_END && d.total_out == n && memcmp(src, chk, n) == 0 ? "OK" : "MISMATCH");
    inflateEnd(&d);
}
int main(int argc, char** argv) {
    const char* set = argc > 1 ? argv[1] : "bench";
    size_t N = 4 * 1024 * 1024;
    src = malloc(N + 1); dst = malloc(compressBound(N) + 65536); chk = malloc(N + 4096);
    if (!strcmp(set, "bench")) one("pattern", N, 6, 20, 0);
    else if (!strcmp(set, "mixed")) {
        static const char* ks[] = { "text", "runs", "binary", "mixed" };
        for (int k = 0; k < 4; k++) for (int lv = 1; lv <= 9; lv += (lv == 1 ? 3 : lv == 4 ? 2 : 3)) one(ks[k], 1500000 + 777 * k, lv, 1, k);
        one("mixed", 3000001, 6, 1, 9);
        stream("text", 700000, 6, Z_DEFAULT_STRATEGY, 15, 4096); stream("mixed", 900001, 9, Z_FILTERED, 15, 65536);
        stream("runs", 500000, 5, Z_HUFFMAN_ONLY, -15, 1); stream("binary", 400000, 4, Z_RLE, 31, 333); stream("text", 300000, 8, Z_FIXED, 9, 70000);
    } else {
        for (size_t n = 0; n <= 20; n++) one("text", n, 6, 1, n);
        for (size_t n = 250; n <= 270; n += 4) one("zeros", n, 9, 1, n);
        static const size_t edge[] = { 32767, 32768, 32769, 65535, 65536, 65537, 131071, 262144 + 258 };
        for (int k = 0; k < 8; k++) { one("random", edge[k], 1, 1, k); one("zeros", edge[k], 6, 1, k); one("runs", edge[k], 9, 1, k); }
        one("random", 1000000, 6, 1, 3); one("random", 300000, 0, 1, 4); one("zeros", 4000000, 6, 1, 5); one("random", 100000, 9, 1, 6);
        stream("random", 70000, 6, Z_DEFAULT_STRATEGY, 15, 1); stream("zeros", 0, 6, Z_DEFAULT_STRATEGY, 15, 10); stream("zeros", 1, 9, Z_DEFAULT_STRATEGY, -9, 1);
    }
    return 0;
}
