/* step.c: exact execution counts of every instruction of a small run, by single steps.   step <out> <program> [args]   (about 1 M instructions a second)
   Writes `address count` (hex, decimal) for the program's own code, and `0 count` for everything outside. Not for programs at random addresses: link with -no-pie. */
#include <stdio.h>
#include <stdlib.h>
#include <sys/ptrace.h>
#include <sys/user.h>
#include <sys/wait.h>
#include <unistd.h>
#include <signal.h>
#include <stddef.h>
#define LO 0x400000ul
#define N (64ul << 20)
int main(int c, char **v) {
    unsigned *t = calloc(N, sizeof *t), *u; unsigned long other = 0; int st; (void)u;
    pid_t p = fork();
    if (!p) { ptrace(PTRACE_TRACEME, 0, 0, 0); execv(v[2], v + 2); _exit(127); }
    waitpid(p, &st, 0);
    while (!WIFEXITED(st) && !WIFSIGNALED(st)) {
        unsigned long ip = ptrace(PTRACE_PEEKUSER, p, offsetof(struct user_regs_struct, rip), 0);
        if (ip - LO < N) t[ip - LO]++; else other++;
        int s = WSTOPSIG(st); if (s == SIGTRAP) s = 0;
        if (ptrace(PTRACE_SINGLESTEP, p, 0, (void *)(long)s) < 0) break;
        if (waitpid(p, &st, 0) < 0) break;
    }
    FILE *o = fopen(v[1], "w"); fprintf(o, "0 %lu\n", other);
    for (unsigned long i = 0; i < N; i++) if (t[i]) fprintf(o, "%lx %u\n", i + LO, t[i]);
    fclose(o); return 0;
}
