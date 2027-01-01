// The GPU side (measure.py puts the kernels in front): n seed fuel in out reps <wanted hashes, comma separated>
#include <time.h>
static double ms() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
#define H(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { printf("{\"error\": \"%s\"}\n", hipGetErrorString(e_)); fflush(stdout); return 4; } } while (0)
int main(int c, char** v) {
    if (c < 8) return 2;
    const long n = atol(v[1]), fuel = atol(v[3]); const unsigned long seed = strtoul(v[2], 0, 10), in = strtoul(v[4], 0, 10), out = strtoul(v[5], 0, 10); const int reps = atoi(v[6]);
    long cnt[GD_MAX], size[GD_MAX], al[GD_MAX]; int kind[GD_MAX]; void *h[GD_MAX], *d[GD_MAX]; const int NA = gd_arrays(); gd_sizes(n, cnt, size, al, kind); size_t need = 0;
    for (int k = 0; k < NA; k++) if (kind[k] != 2) need += cnt[k] * size[k];
    const double t0 = ms(); size_t fr = 0, all = 0; H(hipMemGetInfo(&fr, &all)); const double start = ms() - t0;
    if (need > (900ul << 20) || fr < need + (3ul << 30)) { printf("{\"error\": \"GPU memory\"}\n"); return 0; }
    Ctx C; memset(&C, 0, sizeof C); C.fuel = fuel; int* err; H(hipMalloc((void**)&err, 4)); H(hipMemset(err, 0, 4)); C.err = err;
    for (int k = 0; k < NA; k++) { h[k] = malloc(cnt[k] * size[k]); d[k] = 0; if (kind[k] == 2) continue; H(hipMalloc(&d[k], cnt[k] * size[k])); C.p[k] = d[k]; C.c[k] = cnt[k]; }
    const long R = gd_rounds(n); double best = 1e30, b[4] = {0}; bool same = true; char got[GD_MAX * 20] = "";
    for (int q = 0; q <= reps; q++) {                            // the first round with checks; the others only if it was clean and right
        gd_fill(n, seed, h); for (int k = 0; k < NA; k++) if (d[k]) H(hipMemset(d[k], 0, cnt[k] * size[k])); H(hipDeviceSynchronize());
        const double a0 = ms(); for (int k = 0; k < NA; k++) if (d[k] && (in >> k & 1)) H(hipMemcpy(d[k], h[k], cnt[k] * size[k], hipMemcpyHostToDevice));
        const double a1 = ms();
        for (long r = 0; r < R; r++) for (int s = 0; s < gd_nsteps; s++) { const long m = gd_items(s, r, n); if (m > 0) launch(q == 0, s, m, r, n, C); if (q == 0 && r % 64 == 63) H(hipDeviceSynchronize()); }
        H(hipDeviceSynchronize()); H(hipGetLastError()); const double a2 = ms();
        if (!q) { int e = 0; H(hipMemcpy(&e, err, 4, hipMemcpyDeviceToHost)); if (e) { printf("{\"error\": \"the GPU run left an array or its step limit\"}\n"); return 0; } }
        const double a3 = ms(); for (int k = 0; k < NA; k++) if (d[k] && (out >> k & 1)) H(hipMemcpy(h[k], d[k], cnt[k] * size[k], hipMemcpyDeviceToHost));
        gd_finish(n, h); const double a4 = ms(); got[0] = 0;
        for (int k = 0; k < NA; k++) sprintf(got + strlen(got), "%s%lx", k ? "," : "", kind[k] ? 0ul : gd_hash(n, h, k));
        if (strcmp(got, v[7])) { same = false; break; }
        const double x = a2 - a0 + a4 - a3; if (q && x < best) { best = x; b[0] = a1 - a0; b[1] = a2 - a1; b[2] = a4 - a3; }
    }
    printf("{\"same\": %s, \"ms\": %.4f, \"copy_in\": %.4f, \"kernels\": %.4f, \"back\": %.4f, \"start\": %.1f, \"got\": \"%s\"}\n", same ? "true" : "false", same ? best : 0, b[0], b[1], b[2], start, got); return 0;
}
