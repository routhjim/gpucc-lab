// LD_PRELOAD shim: turns a program's own timer calls into hardware-counter sample points.
// Every clock_gettime(CLOCK_MONOTONIC) / gettimeofday call records user-mode instructions and cycles
// of this process; at exit the deltas between calls 2k and 2k+1 are printed as "KCLK k instr cycles"
// on stderr. A benchmark that brackets each kernel with two timer calls thus reports per-kernel counters.
#define _GNU_SOURCE
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>

#define MAXS 256
static int fd_i = -1, fd_c = -1, ns, inited;
static uint64_t si[MAXS], sc[MAXS];

static int ev(uint64_t cfg) {
    struct perf_event_attr a;
    memset(&a, 0, sizeof a);
    a.type = PERF_TYPE_HARDWARE; a.size = sizeof a; a.config = cfg; a.exclude_kernel = 1; a.exclude_hv = 1;
    return (int)syscall(SYS_perf_event_open, &a, 0, -1, -1, 0);
}
static void sample(void) {
    if (!inited) { inited = 1; fd_i = ev(PERF_COUNT_HW_INSTRUCTIONS); fd_c = ev(PERF_COUNT_HW_CPU_CYCLES); }
    if (ns >= MAXS || fd_i < 0) return;
    uint64_t a = 0, b = 0;
    if (read(fd_i, &a, 8) != 8) a = 0;
    if (fd_c < 0 || read(fd_c, &b, 8) != 8) b = 0;
    si[ns] = a; sc[ns] = b; ns++;
}
int clock_gettime(clockid_t id, struct timespec* ts) {
    if (id == CLOCK_MONOTONIC) sample();
    return (int)syscall(SYS_clock_gettime, id, ts);
}
int gettimeofday(struct timeval* restrict tv, void* restrict tz) {
    sample();
    return (int)syscall(SYS_gettimeofday, tv, tz);
}
__attribute__((destructor)) static void fini(void) {
    for (int k = 0; 2 * k + 1 < ns; k++)
        fprintf(stderr, "KCLK %d %llu %llu\n", k, (unsigned long long)(si[2 * k + 1] - si[2 * k]),
                (unsigned long long)(sc[2 * k + 1] - sc[2 * k]));
}
