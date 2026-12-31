// icount <cmd> [args]: run a command and print the number of user-mode instructions it executed
// (hardware counter through perf_event_open, child processes included). Prints 0 if counters are
// not available. Instruction counts do not depend on machine load, unlike wall time.
// icount -c <cmd> [args]: "<user-mode cycles> <instructions>" of the same run (scripts/bench_cycles.py).
#define _GNU_SOURCE
#include <linux/perf_event.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>
static int counter(pid_t pid, uint64_t event) {
    struct perf_event_attr a;
    memset(&a, 0, sizeof a);
    a.type = PERF_TYPE_HARDWARE; a.size = sizeof a; a.config = event;
    a.disabled = 1; a.exclude_kernel = 1; a.exclude_hv = 1; a.inherit = 1; a.enable_on_exec = 1;
    return (int)syscall(SYS_perf_event_open, &a, pid, -1, -1, 0);
}
int main(int argc, char **argv) {
    const int cyc = argc > 2 && !strcmp(argv[1], "-c");
    if (cyc) { argv++; argc--; }
    if (argc < 2) return 2;
    int p[2];
    if (pipe(p)) return 2;
    pid_t pid = fork();
    if (!pid) { char b; close(p[1]); if (read(p[0], &b, 1) != 1) _exit(126); execvp(argv[1], argv + 1); _exit(127); }
    int fd = counter(pid, PERF_COUNT_HW_INSTRUCTIONS), fc = cyc ? counter(pid, PERF_COUNT_HW_CPU_CYCLES) : -1;
    close(p[0]);
    if (write(p[1], "x", 1) != 1) return 2;
    int st = 0; waitpid(pid, &st, 0);
    uint64_t n = 0, c = 0;
    if (fd >= 0 && read(fd, &n, 8) != 8) n = 0;
    if (fc >= 0 && read(fc, &c, 8) != 8) c = 0;
    if (cyc) fprintf(stderr, "%llu ", (unsigned long long)c);
    fprintf(stderr, "%llu\n", (unsigned long long)n);
    return WIFEXITED(st) ? WEXITSTATUS(st) : 1;
}
