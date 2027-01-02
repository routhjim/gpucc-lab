/* The function as it was written (measure.py): n seed reps; the time of the best run, and the hash of every array before and after. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
int gd_arrays(void); void gd_sizes(long n, long* count, long* size, long* align, int* kind); void gd_fill(long n, unsigned long seed, void** p); void gd_call(long n, void** p); unsigned long gd_hash(long n, void** p, int which); long gd_rounds(long);
static double ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
int main(int c, char** v) {
    if (c < 4) return 2;
    long n = atol(v[1]), count[40], size[40], al[40], bytes = 0; unsigned long seed = strtoul(v[2], 0, 10); int kind[40], reps = atoi(v[3]), na = gd_arrays(); void* p[40]; double best = 1e30;
    gd_sizes(n, count, size, al, kind);
    for (int k = 0; k < na; k++) { if (count[k] < 1 || count[k] > (256l << 20) / size[k]) { printf("{\"error\": \"array size\"}\n"); return 0; } bytes += count[k] * size[k]; }
    if (bytes > 192l << 20) { printf("{\"error\": \"too large\"}\n"); return 0; }
    for (int k = 0; k < na; k++) { p[k] = aligned_alloc(64, (count[k] * size[k] + 63) / 64 * 64); if (!p[k]) return 3;
#ifdef GD_SAN
        void gd_block(void*, size_t); gd_block(p[k], count[k] * size[k]);
#endif
    }
    printf("{\"before\": ["); 
    for (int q = 0; q < (reps ? reps : 1); q++) {
        gd_fill(n, seed, p);
        if (!q) for (int k = 0; k < na; k++) printf("%s\"%lx\"", k ? ", " : "", kind[k] ? 0ul : gd_hash(n, p, k));
        double t = ms(); gd_call(n, p); t = ms() - t; if (t < best) best = t;
        if (best > 250 && q >= 1) break;
    }
    printf("], \"hash\": ["); for (int k = 0; k < na; k++) printf("%s\"%lx\"", k ? ", " : "", kind[k] ? 0ul : gd_hash(n, p, k));
    printf("], \"bytes\": %ld, \"rounds\": %ld, \"ms\": %.4f}\n", bytes, gd_rounds(n), best); return 0;
}
