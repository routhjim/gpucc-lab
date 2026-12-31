// ev cnt <cmd...>                       run cmd; last line of stderr: "<cycles> <instructions> <mispredicted branches>" (user mode)
// ev cycles|misses <period> <out> <cmd...>   run cmd; one instruction address (hex) per <period> events, written to <out>
// Hardware counters through perf_event_open. Without precise events an address is that of the instruction at
// which the interrupt was taken: a few instructions late, for a mispredicted branch usually its target.
#define _GNU_SOURCE
#include <fcntl.h>
#include <linux/perf_event.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>
static int ev(pid_t pid, uint64_t what, uint64_t period) {
    struct perf_event_attr a;
    memset(&a, 0, sizeof a);
    a.type = PERF_TYPE_HARDWARE; a.size = sizeof a; a.config = what;
    a.disabled = 1; a.exclude_kernel = 1; a.exclude_hv = 1; a.enable_on_exec = 1;
    if (period) { a.sample_period = period; a.sample_type = PERF_SAMPLE_IP; a.wakeup_events = 32; }
    int f = (int)syscall(SYS_perf_event_open, &a, pid, -1, -1, 0);
    if (f < 0) { perror("perf_event_open"); exit(3); }
    return f;
}
int main(int c, char **v) {
    if (c < 3) return 2;
    const int cnt = !strcmp(v[1], "cnt");
    char **cmd = v + (cnt ? 2 : 4);
    if (!cnt && c < 5) return 2;
    int p[2];
    if (pipe2(p, O_CLOEXEC)) return 2;
    pid_t k = fork();
    if (!k) { char b; if (read(p[0], &b, 1) != 1) _exit(126); execvp(cmd[0], cmd); _exit(127); }
    int st = 0;
    if (cnt) {
        int f[3] = {ev(k, PERF_COUNT_HW_CPU_CYCLES, 0), ev(k, PERF_COUNT_HW_INSTRUCTIONS, 0), ev(k, PERF_COUNT_HW_BRANCH_MISSES, 0)};
        uint64_t n[3] = {0, 0, 0};
        if (write(p[1], "x", 1) != 1) return 2;
        waitpid(k, &st, 0);
        for (int i = 0; i < 3; i++) if (read(f[i], &n[i], 8) != 8) n[i] = 0;
        fprintf(stderr, "%llu %llu %llu\n", (unsigned long long)n[0], (unsigned long long)n[1], (unsigned long long)n[2]);
        return WIFEXITED(st) ? WEXITSTATUS(st) : 1;
    }
    int f = ev(k, strcmp(v[1], "misses") ? PERF_COUNT_HW_CPU_CYCLES : PERF_COUNT_HW_BRANCH_MISSES, strtoull(v[2], 0, 0));
    const size_t N = 128 * 4096;
    char *m = mmap(0, N + 4096, PROT_READ | PROT_WRITE, MAP_SHARED, f, 0), *d = m + 4096;
    if (m == MAP_FAILED) { perror("mmap"); kill(k, 9); return 3; }
    struct perf_event_mmap_page *h = (void *)m;
    FILE *o = fopen(v[3], "w");
    if (!o) return 3;
    if (write(p[1], "x", 1) != 1) return 2;
    uint64_t t = 0;
    for (int done = 0;;) {
        struct pollfd q = {f, POLLIN, 0};
        poll(&q, 1, 20);
        uint64_t e = __atomic_load_n(&h->data_head, __ATOMIC_ACQUIRE);
        while (t < e) {
            uint64_t w[2];
            for (int i = 0; i < 16; i++) ((char *)w)[i] = d[(t + i) % N];
            struct perf_event_header x;
            memcpy(&x, w, sizeof x);
            if (x.type == PERF_RECORD_SAMPLE) fprintf(o, "%llx\n", (unsigned long long)w[1]);
            t += x.size;
        }
        __atomic_store_n(&h->data_tail, t, __ATOMIC_RELEASE);
        if (done) break;
        if (waitpid(k, &st, WNOHANG) == k) done = 1;
    }
    fclose(o);
    return WIFEXITED(st) ? WEXITSTATUS(st) : 1;
}
