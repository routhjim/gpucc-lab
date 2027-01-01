// evcnt <ev,ev,...> <cmd> [args]: user-mode counts of raw Zen events (hex, umask in bits 8-15, event bits 8-11 in bits 32-35 as the kernel wants them), one line on stderr.
#define _GNU_SOURCE
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
int main(int argc, char** argv) {
    int fd[6], n = 0, p[2]; if (argc < 3 || pipe(p)) return 2;
    pid_t pid = fork(); if (!pid) { char b; close(p[1]); if (read(p[0], &b, 1) != 1) _exit(126); execvp(argv[2], argv + 2); _exit(127); }
    for (char* s = strtok(argv[1], ","); s && n < 6; s = strtok(0, ",")) {
        struct perf_event_attr a; memset(&a, 0, sizeof a); a.type = PERF_TYPE_RAW; a.size = sizeof a; a.config = strtoull(s, 0, 16);
        a.disabled = 1; a.exclude_kernel = 1; a.exclude_hv = 1; a.enable_on_exec = 1; a.inherit = 1;
        if ((fd[n++] = (int)syscall(SYS_perf_event_open, &a, pid, -1, -1, 0)) < 0) { perror("perf_event_open"); return 2; }
    }
    close(p[0]); if (write(p[1], "x", 1) != 1) return 2;
    int st = 0; waitpid(pid, &st, 0);
    for (int i = 0; i < n; i++) { uint64_t v = 0; if (read(fd[i], &v, 8) != 8) v = 0; fprintf(stderr, "%s%llu", i ? " " : "", (unsigned long long)v); }
    fputc('\n', stderr); return WIFEXITED(st) ? WEXITSTATUS(st) : 128;
}
