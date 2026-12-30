// icount <cmd> [args]: run a command and print the number of user-mode instructions it executed
// (hardware counter through perf_event_open, child processes included). Prints 0 if counters are
// not available. Instruction counts do not depend on machine load, unlike wall time.
#define _GNU_SOURCE
#include <linux/perf_event.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>
int main(int argc, char **argv) {
    if (argc < 2) return 2;
    int p[2];
    if (pipe(p)) return 2;
    pid_t pid = fork();
    if (!pid) { char b; close(p[1]); if (read(p[0], &b, 1) != 1) _exit(126); execvp(argv[1], argv + 1); _exit(127); }
    struct perf_event_attr a;
    memset(&a, 0, sizeof a);
    a.type = PERF_TYPE_HARDWARE; a.size = sizeof a; a.config = PERF_COUNT_HW_INSTRUCTIONS;
    a.disabled = 1; a.exclude_kernel = 1; a.exclude_hv = 1; a.inherit = 1; a.enable_on_exec = 1;
    int fd = (int)syscall(SYS_perf_event_open, &a, pid, -1, -1, 0);
    close(p[0]);
    if (write(p[1], "x", 1) != 1) return 2;
    int st = 0; waitpid(pid, &st, 0);
    uint64_t n = 0;
    if (fd >= 0 && read(fd, &n, 8) != 8) n = 0;
    fprintf(stderr, "%llu\n", (unsigned long long)n);
    return WIFEXITED(st) ? WEXITSTATUS(st) : 1;
}
