// Precise sampler: opsamp <period> <out-file> <cmd> [args]
// Every <period> micro-operations (a multiple of 16) the processor marks one and reports the address of its instruction when it retires (AMD
// instruction-based sampling, counted in operations, user mode only). Unlike a counter overflow (isamp.c) the address is exact, so a sample belongs
// to the right block. Last line of stderr: retired instructions of the whole run. Output: one address per line.
#define _GNU_SOURCE
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <poll.h>
#define PAGES 256
static struct perf_event_mmap_page* mp; static char* data; static uint64_t dsize, tailp; static FILE* out;
static void drain(void) {
    uint64_t head = __atomic_load_n(&mp->data_head, __ATOMIC_ACQUIRE);
    while (tailp < head) {
        struct perf_event_header h; uint64_t ip = 0;
        for (unsigned i = 0; i < sizeof h; i++) ((char*)&h)[i] = data[(tailp + i) % dsize];
        if (h.type == PERF_RECORD_SAMPLE) {
            for (unsigned i = 0; i < 8; i++) ((char*)&ip)[i] = data[(tailp + sizeof h + i) % dsize];
            fprintf(out, "%llx\n", (unsigned long long)ip);
        }
        tailp += h.size ? h.size : sizeof h;
    }
    __atomic_store_n(&mp->data_tail, tailp, __ATOMIC_RELEASE);
}
int main(int argc, char** argv) {
    if (argc < 4 || !(out = fopen(argv[2], "w"))) return 2;
    int p[2], st = 0, type = 0; if (pipe(p)) return 2;
    FILE* t = fopen("/sys/bus/event_source/devices/ibs_op/type", "r"); if (!t || fscanf(t, "%d", &type) != 1) return 2;
    pid_t pid = fork();
    if (!pid) { char b; close(p[1]); if (read(p[0], &b, 1) != 1) _exit(126); close(p[0]); execvp(argv[3], argv + 3); _exit(127); }
    struct perf_event_attr a; memset(&a, 0, sizeof a);
    a.type = type; a.size = sizeof a; a.config = 1ull << 19; a.config2 = 1; a.sample_period = strtoull(argv[1], 0, 0) & ~15ull; a.sample_type = PERF_SAMPLE_IP;
    a.disabled = 1; a.exclude_kernel = 1; a.exclude_hv = 1; a.enable_on_exec = 1; a.wakeup_events = 1024;
    int fd = (int)syscall(SYS_perf_event_open, &a, pid, -1, -1, 0); if (fd < 0) { perror("ibs_op"); return 2; }
    struct perf_event_attr c; memset(&c, 0, sizeof c);
    c.type = PERF_TYPE_HARDWARE; c.size = sizeof c; c.config = PERF_COUNT_HW_INSTRUCTIONS; c.disabled = 1; c.exclude_kernel = 1; c.exclude_hv = 1; c.enable_on_exec = 1; c.inherit = 1;
    int fc = (int)syscall(SYS_perf_event_open, &c, pid, -1, -1, 0);
    long ps = sysconf(_SC_PAGESIZE); dsize = (uint64_t)PAGES * ps;
    mp = mmap(0, (PAGES + 1) * ps, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0); if (mp == MAP_FAILED) { perror("mmap"); return 2; }
    data = (char*)mp + ps; close(p[0]); if (write(p[1], "x", 1) != 1) return 2;
    for (;;) { struct pollfd pf = { fd, POLLIN, 0 }; poll(&pf, 1, 20); drain(); if (waitpid(pid, &st, WNOHANG) == pid) break; }
    drain(); fclose(out);
    uint64_t n = 0; if (fc < 0 || read(fc, &n, 8) != 8) n = 0;
    fprintf(stderr, "\n%llu\n", (unsigned long long)n);
    return WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
}
