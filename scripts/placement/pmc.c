// pmc <ev,ev,...> <cmd> [args]: user-mode counts of up to 6 raw events (hex, perf config layout: cmask<<24|umask<<8|event,
// bits 8-11 of the event at 32) of one command, in one group, printed in order on stderr.
#define _GNU_SOURCE
#include <linux/perf_event.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>
int main(int argc, char **argv) {
    if (argc < 3) return 2;
    int p[2], fd[16], n = 0, st = 0;
    if (pipe(p)) return 2;
    pid_t pid = fork();
    if (!pid) { char b; close(p[1]); if (read(p[0], &b, 1) != 1) _exit(126); execvp(argv[2], argv + 2); _exit(127); }
    for (char *s = strtok(argv[1], ","); s && n < 16; s = strtok(0, ",")) {
        struct perf_event_attr a;
        memset(&a, 0, sizeof a);
        a.type = PERF_TYPE_RAW; a.size = sizeof a; a.config = strtoull(s, 0, 16);
        a.disabled = 1; a.exclude_kernel = 1; a.exclude_hv = 1; a.enable_on_exec = 1;
        a.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
        fd[n] = (int)syscall(SYS_perf_event_open, &a, pid, -1, -1, 0);
        if (fd[n] < 0) perror("perf_event_open");
        n++;
    }
    close(p[0]);
    if (write(p[1], "x", 1) != 1) return 2;
    waitpid(pid, &st, 0);
    for (int i = 0; i < n; i++) {
        uint64_t v[3] = {0, 0, 0};
        if (read(fd[i], v, sizeof v) != sizeof v) v[0] = 0;
        fprintf(stderr, "%s%llu%s", i ? " " : "", (unsigned long long)v[0], v[1] != v[2] ? "*" : "");
    }
    fprintf(stderr, "\n");
    return WIFEXITED(st) ? WEXITSTATUS(st) : 1;
}
