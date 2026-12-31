/* What it costs to find out whether a core is idle. usage: coreprobe CPU     (starts at most 1 extra thread) */
#define _GNU_SOURCE
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e9 + t.tv_nsec; }
static void pin(int c) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(c, &s); sched_setaffinity(0, sizeof s, &s); }
static volatile int mode, stop;
/* 12 one-cycle additions on 6 registers: limited by the execution ports, which a busy sibling shares */
static double burst(void) { double t = now(); uint64_t r[6] = { 1, 2, 3, 4, 5, 6 }; for (int i = 0; i < 1000; i++) __asm__ volatile("add $1,%0\n add $1,%1\n add $1,%2\n add $1,%3\n add $1,%4\n add $1,%5\n add $3,%0\n add $3,%1\n add $3,%2\n add $3,%3\n add $3,%4\n add $3,%5\n" : "+r"(r[0]), "+r"(r[1]), "+r"(r[2]), "+r"(r[3]), "+r"(r[4]), "+r"(r[5])); return now() - t; }
static void *other(void *x) { pin((int)(long)x); while (!stop) { if (mode == 1) __builtin_ia32_pause(); else if (mode == 2) burst(); else usleep(1000); } return 0; }
#define BEST(what, code) do { double b_ = 1e30, s_ = 0; for (int r_ = 0; r_ < 300; r_++) { double t_ = now(); code; t_ = now() - t_; s_ += t_; if (t_ < b_) b_ = t_; } printf("%-52s best %8.0f ns  mean %8.0f ns\n", what, b_, s_ / 300); } while (0)
int main(int c, char **v)
{
    int cpu = atoi(v[1]), sib = 0; pin(cpu); char p[128], b[65536]; snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu);
    int f = open(p, O_RDONLY); long n = read(f, b, 99); b[n] = 0; close(f); { int x, y; char ch; if (sscanf(b, "%d%c%d", &x, &ch, &y) == 3) sib = x == cpu ? y : x; else return puts("no SMT sibling"), 1; }
    int fs = open("/proc/stat", O_RDONLY), fl = open("/proc/loadavg", O_RDONLY); volatile long k = 0; (void)k; struct rusage u;
    BEST("sched_getcpu", k += sched_getcpu()); BEST("getrusage(RUSAGE_THREAD) (was I descheduled?)", getrusage(RUSAGE_THREAD, &u));
    BEST("/proc/loadavg, file kept open", k += pread(fl, b, sizeof b, 0)); BEST("/proc/stat, file kept open", k += pread(fs, b, sizeof b, 0));
    pthread_t t; pthread_create(&t, 0, other, (void *)(long)sib);
    const char *nm[] = { "sleeping", "spinning with pause", "computing" };
    for (int r = 0; r < 2; r++) for (int m = 0; m < 3; m++) { double x[1001]; mode = m; usleep(20000); for (int i = 0; i < 1001; i++) x[i] = burst(); for (int i = 0; i < 1001; i++) for (int j = i + 1; j < 1001; j++) if (x[j] < x[i]) { double q = x[i]; x[i] = x[j]; x[j] = q; }
        printf("burst on CPU %d, sibling %d %-20s p10 %6.0f  median %6.0f  p90 %6.0f ns\n", cpu, sib, nm[m], x[100], x[500], x[900]); }
    stop = 1; pthread_join(t, 0); return 0;
}
