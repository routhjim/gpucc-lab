// step <lo> <hi> <skip> <n> <cmd> [args]: single-steps a command (no address randomisation) and prints n instruction addresses in [lo,hi) after the
// first <skip> of them
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <sys/personality.h>
#include <sys/ptrace.h>
#include <sys/user.h>
#include <sys/wait.h>
#include <unistd.h>
#include <signal.h>
int main(int c, char **v) {
    unsigned long lo = strtoul(v[1], 0, 16), hi = strtoul(v[2], 0, 16), sk = strtoul(v[3], 0, 0), n = strtoul(v[4], 0, 0);
    pid_t p = fork();
    if (!p) { personality(ADDR_NO_RANDOMIZE); freopen("/dev/null", "w", stdout); ptrace(PTRACE_TRACEME, 0, 0, 0); execvp(v[5], v + 5); _exit(127); }
    int st; waitpid(p, &st, 0);
    while (n && WIFSTOPPED(st)) {
        struct user_regs_struct r;
        ptrace(PTRACE_GETREGS, p, 0, &r);
        if (r.rip >= lo && r.rip < hi) { if (sk) sk--; else { printf("%llx\n", r.rip); n--; } }
        ptrace(PTRACE_SINGLESTEP, p, 0, 0);
        waitpid(p, &st, 0);
    }
    kill(p, SIGKILL);
}
