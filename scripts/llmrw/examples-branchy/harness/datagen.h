/* Deterministic test data for the round-trip harnesses of scripts/llmrw/examples-branchy (MIT, this repository). */
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t dg_s;
static uint64_t dg_r(void) { dg_s ^= dg_s << 13; dg_s ^= dg_s >> 7; dg_s ^= dg_s << 17; return dg_s; }

static uint64_t dg_hash(const unsigned char* p, size_t n) {      /* FNV-1a, 64 bit */
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

/* kinds: pattern (the benchmark's own data), random (incompressible), text (word soup, skewed),
   runs (long runs and far repeats), binary (records with counters), zeros, mixed (all of them in pieces) */
static void dg_fill(const char* kind, unsigned char* b, size_t n, uint64_t seed) {
    dg_s = 0x9E3779B97F4A7C15ULL ^ (seed * 0x2545F4914F6CDD1DULL + 1);
    if (!strcmp(kind, "pattern")) { for (size_t i = 0; i < n; i++) b[i] = (unsigned char)((i * 31 + (i >> 7)) & 0x3F); }
    else if (!strcmp(kind, "random")) { for (size_t i = 0; i < n; i++) b[i] = (unsigned char)(dg_r() >> 24); }
    else if (!strcmp(kind, "zeros")) { memset(b, 0, n); }
    else if (!strcmp(kind, "text")) {
        static char vocab[512][12];
        for (int w = 0; w < 512; w++) { int l = 2 + (int)(dg_r() % 9); for (int j = 0; j < l; j++) vocab[w][j] = (char)('a' + dg_r() % 26); vocab[w][l] = 0; }
        size_t i = 0;
        while (i < n) {
            uint64_t r = dg_r();
            const char* w = vocab[(r & 1) ? (r >> 8) % 512 : (r >> 8) % 24];
            for (; *w && i < n; w++) b[i++] = (unsigned char)*w;
            if (i < n) b[i++] = (r >> 40) % 23 == 0 ? '\n' : ' ';
        }
    } else if (!strcmp(kind, "runs")) {
        size_t i = 0;
        while (i < n) {
            uint64_t r = dg_r();
            size_t len = 1 + (size_t)(r % ((r >> 60) ? 40 : 70000));
            if ((r >> 32) % 3 == 0 && i > 8) {          /* a repeat of something earlier, near or far */
                size_t dist = 1 + (size_t)((r >> 20) % (i < 300000 ? i : 300000));
                for (; len && i < n; len--, i++) b[i] = b[i - dist];
            } else { unsigned char c = (unsigned char)(r >> 12); for (; len && i < n; len--, i++) b[i] = c; }
        }
    } else if (!strcmp(kind, "binary")) {
        for (size_t i = 0; i < n; i++) { size_t k = i / 16, f = i % 16; uint64_t v = f < 4 ? k : f < 8 ? 1000000 + k * 37 : f < 10 ? (k * 2654435761u) >> 29 : 0; b[i] = (unsigned char)(v >> (8 * (f & 3))); }
    } else {  /* mixed */
        static const char* ks[] = { "text", "random", "runs", "binary", "pattern", "zeros" };
        size_t i = 0; int k = 0;
        while (i < n) {
            size_t len = 1000 + (size_t)((seed * 7919 + (uint64_t)k * 104729) % 90000);
            if (len > n - i) len = n - i;
            uint64_t keep = seed + (uint64_t)k;
            dg_fill(ks[k % 6], b + i, len, keep);
            i += len; k++;
        }
    }
}
