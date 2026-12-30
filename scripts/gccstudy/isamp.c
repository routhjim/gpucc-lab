// Instruction-pointer sampler: isamp <period> <out-file> <cmd> [args]
// Takes one sample of the user-mode instruction pointer every <period> executed instructions of the
// child and writes the addresses, one hex number per line. With address-space randomisation off
// (setarch -R) the addresses map onto the disassembly, so every sample can be classified by the kind
// of instruction it hit: an instruction-weighted profile without perf or valgrind.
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
static struct perf_event_mmap_page* mp;
static char* data;
static uint64_t dsize, tail_pos;
static FILE* out;

static void drain(void) {
    uint64_t head = __atomic_load_n(&mp->data_head, __ATOMIC_ACQUIRE);
    while (tail_pos < head) {
        struct perf_event_header h;
        for (unsigned i = 0; i < sizeof h; i++) ((char*)&h)[i] = data[(tail_pos + i) % dsize];
        if (h.type == PERF_RECORD_SAMPLE && h.size >= sizeof h + 8) {
            uint64_t ip = 0;
            for (unsigned i = 0; i < 8; i++) ((char*)&ip)[i] = data[(tail_pos + sizeof h + i) % dsize];
            fprintf(out, "%llx\n", (unsigned long long)ip);
        }
        tail_pos += h.size ? h.size : sizeof h;
    }
    __atomic_store_n(&mp->data_tail, tail_pos, __ATOMIC_RELEASE);
}

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    out = fopen(argv[2], "w");
    if (!out) return 2;
    int p[2];
    if (pipe(p)) return 2;
    pid_t pid = fork();
    if (!pid) { char b; close(p[1]); if (read(p[0], &b, 1) != 1) _exit(126); execvp(argv[3], argv + 3); _exit(127); }
    struct perf_event_attr a;
    memset(&a, 0, sizeof a);
    a.type = PERF_TYPE_HARDWARE; a.size = sizeof a; a.config = PERF_COUNT_HW_INSTRUCTIONS;
    a.sample_period = strtoull(argv[1], 0, 0); a.sample_type = PERF_SAMPLE_IP;
    a.disabled = 1; a.exclude_kernel = 1; a.exclude_hv = 1; a.enable_on_exec = 1; a.wakeup_events = 1024;
    int fd = (int)syscall(SYS_perf_event_open, &a, pid, -1, -1, 0);
    if (fd < 0) { perror("perf_event_open"); return 2; }
    long ps = sysconf(_SC_PAGESIZE);
    dsize = (uint64_t)PAGES * ps;
    mp = mmap(0, (PAGES + 1) * ps, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (mp == MAP_FAILED) { perror("mmap"); return 2; }
    data = (char*)mp + ps;
    close(p[0]);
    if (write(p[1], "x", 1) != 1) return 2;
    int st = 0;
    for (;;) {
        struct pollfd pf = { fd, POLLIN, 0 };
        poll(&pf, 1, 20);
        drain();
        if (waitpid(pid, &st, WNOHANG) == pid) break;
    }
    drain();
    fclose(out);
    return WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
}
