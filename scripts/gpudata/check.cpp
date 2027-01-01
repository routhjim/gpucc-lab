// The CPU side of a unit's steps (measure.py): runs the items in several orders. With GD_CHECK every load and store (the compiler's thread sanitizer
// puts the calls in, the functions are here) is looked up: outside the arrays and the program's own data ends the run; an element that one item of a step
// writes and another item of the same step reads or writes is a conflict. Arguments: n seed order reps; order 0 forward, 1 backward, 2 shuffled, 3 in lanes.
#include "rt.h"
#include <sys/mman.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>
extern "C" { int gd_steps(void); long gd_items(int s, long r, long n); void gd_step(int s, long i, long r, long n, const Ctx*); extern char __executable_start, _end; }
static int NA; static long cnt[GD_MAX], size[GD_MAX], align_[GD_MAX]; static int kind[GD_MAX]; static void* arr[GD_MAX];
static unsigned long ticks, loops, maxticks, maxkernel, maxloops, total, conflicts, outside; static char first[200];
static uint32_t base = 1, item, room; static bool on;
struct Sh { char *a, *e; int g; uint32_t *w, *r, *t; bool early, written; } sh[GD_MAX];
static char* stacktop;
extern "C" void gd_die(const char* m) { printf("{\"error\": \"%s\"}\n", m); fflush(stdout); _exit(70); }
extern "C" void gd_tick(void) { if (++loops > 4000000000ul) gd_die("too many steps"); }
static void conflict(const Sh& s, const char* what, uint32_t other) {
    if (!conflicts++) snprintf(first, sizeof first, "%s of %s by items %u and %u", what, gd_name((int)(&s - sh)), other - base, item - base);
}
static inline void access(void* p, long n, int what) {         // what: 1 read, 2 write, 3 both, 4 atomic
    if (!on) return;
    ticks++; char* a = (char*)p; static int last; int k = last;
    if (a < sh[k].a || a >= sh[k].e) { for (k = 0; k < NA; k++) if (a >= sh[k].a && a < sh[k].e) break; }
    if (k == NA) {
        if (((unsigned long)a > (unsigned long)__builtin_frame_address(0) - 65536 && a < stacktop) || (a >= &__executable_start && a < &_end)) return;
        gd_die("access outside the arrays");
    }
    last = k; Sh& s = sh[k]; if (a + n > s.e) gd_die("access over the end of an array");
    const uint32_t many = base + room;
    for (long j = (a - s.a) / s.g, e = (a + n - 1 - s.a) / s.g; j <= e; j++) {
        uint32_t &w = s.w[j], &r = s.r[j], &t = s.t[j];
        if (what == 4) { if (!w) s.early = true; if ((r >= base && r != item) || (w >= base && w != item && t != w)) conflict(s, "atomic and plain use", r >= base ? r : w); t = w = item; continue; }
        if (what & 1) { if (!w) s.early = true; if (w >= base && w != item) conflict(s, "read after write", w); r = r >= base && r != item ? many : item; }
        if (what & 2) { if (w >= base && w != item) conflict(s, "two writes", w); if (r >= base && r != item) conflict(s, "write after read", r); w = item; }
    }
    if (what != 1) s.written = true;
}
extern "C" {
void gd_note_atomic(void* p, long n) { access(p, n, 4); }
#define A(n) void __tsan_read##n(void* p) { access(p, n, 1); } void __tsan_write##n(void* p) { access(p, n, 2); } void __tsan_read_write##n(void* p) { access(p, n, 3); } \
  void __tsan_unaligned_read##n(void* p) { access(p, n, 1); } void __tsan_unaligned_write##n(void* p) { access(p, n, 2); } void __tsan_unaligned_read_write##n(void* p) { access(p, n, 3); }
A(1) A(2) A(4) A(8) A(16)
void __tsan_read_range(void* p, unsigned long n) { if (n) access(p, n, 1); }
void __tsan_write_range(void* p, unsigned long n) { if (n) access(p, n, 2); }
void* __tsan_memcpy(void* d, const void* s, unsigned long n) { if (n) { access((void*)s, n, 1); access(d, n, 2); } return memcpy(d, s, n); }
void* __tsan_memmove(void* d, const void* s, unsigned long n) { if (n) { access((void*)s, n, 1); access(d, n, 2); } return memmove(d, s, n); }
void* __tsan_memset(void* d, int c, unsigned long n) { if (n) access(d, n, 2); return memset(d, c, n); }
void __tsan_init(void) {} void __tsan_func_entry(void*) {} void __tsan_func_exit(void) {} void __tsan_vptr_update(void**, void*) {} void __tsan_vptr_read(void**) {}
}
static double ms() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
int main(int c, char** v) {
    if (c < 5) return 2;
    const long n = atol(v[1]); const unsigned long seed = strtoul(v[2], 0, 10); const int order = atoi(v[3]), reps = atoi(v[4]); stacktop = (char*)((unsigned long)__builtin_frame_address(0) + 65536);
    NA = gd_arrays(); gd_sizes(n, cnt, size, align_, kind); const long R = gd_rounds(n); const int S = gd_steps(); Ctx C; memset(&C, 0, sizeof C);
    for (int k = 0; k < NA; k++) {
        const size_t b = ((size_t)cnt[k] * size[k] + 4095) / 4096 * 4096; char* p = (char*)mmap(0, b + 2 * (64 << 20), PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p == MAP_FAILED || mprotect(p + (64 << 20), b, PROT_READ | PROT_WRITE)) gd_die("no memory");
        arr[k] = p + (64 << 20); C.p[k] = arr[k]; C.c[k] = cnt[k];
#ifdef GD_CHECK
        const long g = align_[k], m = cnt[k] * size[k] / g; sh[k] = { (char*)arr[k], (char*)arr[k] + cnt[k] * size[k], (int)g, (uint32_t*)calloc(m, 4), (uint32_t*)calloc(m, 4), (uint32_t*)calloc(m, 4), false, false };
        if (!sh[k].w || !sh[k].r || !sh[k].t) gd_die("no memory");
#endif
    }
    double best = 1e30; uint32_t* perm = 0;
    for (int q = 0; q < reps; q++) {
        gd_fill(n, seed, arr); const double t = ms();
        for (long r = 0; r < R; r++) for (int s = 0; s < S; s++) {
            const long m = gd_items(s, r, n); if (m <= 0) continue;
            if (!order && reps > 1) { for (long i = 0; i < m; i++) gd_step(s, i, r, n, &C); continue; }
            if (m > 1000000000) gd_die("too many items");
            if ((unsigned long)base + m + 2 >= 0xffffffffu) gd_die("too many items in all");
            room = (uint32_t)m; const unsigned long t0 = ticks + loops;
            if (order == 2) { perm = (uint32_t*)realloc(perm, m * 4); if (!perm) gd_die("no memory"); for (long i = 0; i < m; i++) perm[i] = (uint32_t)i; unsigned long x = 88172645463325252ul + r; for (long i = m - 1; i > 0; i--) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; const long j = x % (i + 1); const uint32_t y = perm[i]; perm[i] = perm[j]; perm[j] = y; } }
            long lanes = 1; while (lanes * lanes < m) lanes++;
            long l = 0, pos = 0;
            for (long k = 0; k < m; k++) {
                long i = k; if (order == 1) i = m - 1 - k; else if (order == 2) i = perm[k];
                else if (order == 3) { i = pos; pos += lanes; if (pos >= m) pos = ++l; }
                item = base + (uint32_t)i; const unsigned long a = ticks + loops, b = loops; on = true; gd_step(s, i, r, n, &C); on = false;
                if (ticks + loops - a > maxticks) maxticks = ticks + loops - a;
                if (loops - b > maxloops) maxloops = loops - b;
            }
            if (ticks + loops - t0 > maxkernel) maxkernel = ticks + loops - t0;
            total += m; base += room + 1;
        }
        gd_finish(n, arr); const double x = ms() - t; if (x < best) best = x;
    }
    printf("{\"ms\": %.4f, \"items\": %lu, \"ticks\": %lu, \"maxitem\": %lu, \"maxkernel\": %lu, \"maxloops\": %lu, \"conflicts\": %lu, \"first\": \"%s\", \"hash\": [", best, total, ticks + loops, maxticks, maxkernel, maxloops, conflicts, first);
    for (int k = 0; k < NA; k++) printf("%s\"%lx\"", k ? ", " : "", kind[k] ? 0ul : gd_hash(n, arr, k));
    printf("], \"in\": ["); unsigned long in = 0, out = 0;
#ifdef GD_CHECK
    for (int k = 0; k < NA; k++) { Sh& s = sh[k]; bool full = true; for (long j = 0, m = cnt[k] * size[k] / s.g; j < m && full; j++) full = s.w[j]; if (s.early || (s.written && !full)) in |= 1ul << k; if (s.written) out |= 1ul << k; }
#endif
    printf("%lu, %lu]}\n", in, out); return 0;
}
