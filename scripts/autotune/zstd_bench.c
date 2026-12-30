// zstd round trip for the inlining-knob search (zstd_tune.py). Built with gcc; the zstd library
// objects under test are linked in.
// Usage: zstd_bench <input file | "synthetic"> <bytes> <level> <repetitions>
// Prints: compressed size, checksum of the decompressed data, compress Mcycles, decompress Mcycles,
// compress ms, decompress ms (cycles are user-mode CPU cycles, 0 when not permitted).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <linux/perf_event.h>
#include "zstd.h"

static int cyc_fd = -1;
static double mcyc(void) {
    uint64_t v = 0;
    if (cyc_fd < 0 || read(cyc_fd, &v, sizeof v) != (ssize_t)sizeof v) return 0.0;
    return (double)v / 1e6;
}
static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1000.0 + (double)t.tv_nsec / 1e6;
}

int main(int argc, char** argv) {
    if (argc < 5) { fprintf(stderr, "usage: zstd_bench <file|synthetic> <bytes> <level> <reps>\n"); return 2; }
    size_t N = (size_t)atol(argv[2]);
    int level = atoi(argv[3]), reps = atoi(argv[4]);
    unsigned char *src = malloc(N), *dst = malloc(N + 65536), *chk = malloc(N);
    if (strcmp(argv[1], "synthetic") == 0) {
        for (size_t i = 0; i < N; i++) src[i] = (unsigned char)((i * 31 + (i >> 7)) & 0x3F);   // as scripts/bench_runtime_hip.py
    } else {
        FILE* f = fopen(argv[1], "rb");
        if (!f) { perror(argv[1]); return 2; }
        size_t got = fread(src, 1, N, f);
        fclose(f);
        if (got == 0) return 2;
        N = got;
    }
    struct perf_event_attr a;
    memset(&a, 0, sizeof a);
    a.type = PERF_TYPE_HARDWARE; a.size = sizeof a; a.config = PERF_COUNT_HW_CPU_CYCLES;
    a.exclude_kernel = 1; a.exclude_hv = 1;
    cyc_fd = (int)syscall(SYS_perf_event_open, &a, 0, -1, -1, 0);

    size_t csz = 0, dsz = 0;
    double cc = 0, dc = 0, cm = 0, dm = 0;
    for (int r = 0; r < reps; r++) {
        double t = now_ms(), c = mcyc();
        csz = ZSTD_compress(dst, N + 65536, src, N, level);
        cc += mcyc() - c; cm += now_ms() - t;
        if (ZSTD_isError(csz)) { printf("compress error\n"); return 1; }
        t = now_ms(); c = mcyc();
        dsz = ZSTD_decompress(chk, N, dst, csz);
        dc += mcyc() - c; dm += now_ms() - t;
    }
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < dsz && i < N; i++) h = (h ^ chk[i]) * 1099511628211ull;
    if (dsz != N || memcmp(src, chk, N) != 0) { printf("round trip mismatch\n"); return 1; }
    printf("%zu %016llx %.2f %.2f %.2f %.2f\n", csz, (unsigned long long)h, cc, dc, cm, dm);
    return 0;
}
