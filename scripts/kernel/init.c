/* Minimal init for the kernel boot check: no libc, static.
 * Prints a marker, exercises system calls across the kernel (processes, memory, files on
 * ramfs and tmpfs, procfs/sysfs/devtmpfs text, signals, Unix and UDP sockets, timers,
 * eventfd/epoll, the random driver) so that more than the boot path is run, then powers off.
 * Every check prints "ok" or "FAIL"; values that are printed are the same on every boot.
 * Build: gcc -O1 -static -nostdlib -ffreestanding -fno-stack-protector -o init init.c */
static long sys(long n, long a, long b, long c, long d, long e, long f)
{
    long r;
    register long r10 __asm__("r10") = d;
    register long r8 __asm__("r8") = e;
    register long r9 __asm__("r9") = f;
    __asm__ volatile("syscall" : "=a"(r) : "a"(n), "D"(a), "S"(b), "d"(c), "r"(r10), "r"(r8), "r"(r9)
                     : "rcx", "r11", "memory");
    return r;
}
#define SYS_read 0
#define SYS_write 1
#define SYS_close 3
#define SYS_mmap 9
#define SYS_munmap 11
#define SYS_pipe 22
#define SYS_getpid 39
#define SYS_fork 57
#define SYS_exit 60
#define SYS_wait4 61
#define SYS_uname 63
#define SYS_reboot 169
#define SYS_open 2
#define SYS_fstat 5
#define SYS_poll 7
#define SYS_lseek 8
#define SYS_mprotect 10
#define SYS_brk 12
#define SYS_rt_sigaction 13
#define SYS_ioctl 16
#define SYS_nanosleep 35
#define SYS_socket 41
#define SYS_sendto 44
#define SYS_recvfrom 45
#define SYS_bind 49
#define SYS_socketpair 53
#define SYS_kill 62
#define SYS_rename 82
#define SYS_mkdir 83
#define SYS_rmdir 84
#define SYS_unlink 87
#define SYS_mount 165
#define SYS_getdents64 217
#define SYS_clock_gettime 228
#define SYS_epoll_wait 232
#define SYS_epoll_ctl 233
#define SYS_eventfd2 290
#define SYS_epoll_create1 291
#define S1(n, a) sys(n, (long)(a), 0, 0, 0, 0, 0)
#define S2(n, a, b) sys(n, (long)(a), (long)(b), 0, 0, 0, 0)
#define S3(n, a, b, c) sys(n, (long)(a), (long)(b), (long)(c), 0, 0, 0)

static unsigned long slen(const char *s) { unsigned long n = 0; while (s[n]) n++; return n; }
static void put(const char *s) { sys(SYS_write, 1, (long)s, (long)slen(s), 0, 0, 0); }
static void check(const char *what, int ok) { put(ok ? "  ok   " : "  FAIL "); put(what); put("\n"); }

static int failed;
static void t(const char *what, int ok) { if (!ok) failed = 1; check(what, ok); }

static int has(const char *hay, long n, const char *needle)
{
    long i, j, m = (long)slen(needle);
    for (i = 0; i + m <= n; i++) {
        for (j = 0; j < m && hay[i + j] == needle[j]; j++) ;
        if (j == m) return 1;
    }
    return 0;
}
static long slurp(const char *path, char *buf, long cap)
{
    long fd = S2(SYS_open, path, 0), n = -1;
    if (fd >= 0) { n = S3(SYS_read, fd, buf, cap - 1); S1(SYS_close, fd); }
    if (n >= 0) buf[n] = 0;
    return n;
}
static volatile int got_signal;
static void on_signal(int sig) { got_signal = sig; }
void sig_return(void);
__asm__(".globl sig_return\nsig_return:\n\tmov $15, %eax\n\tsyscall\n");
static char big[65536];

static void more_checks(void)
{
    long fd, r, i, n;
    unsigned long sum = 0, sum2 = 0;
    char *m;

    /* files on the root ramfs */
    t("mkdir", S2(SYS_mkdir, "/t", 0755) == 0);
    fd = S3(SYS_open, "/t/f", 0102 /*O_CREAT|O_RDWR*/, 0644);
    t("create file", fd >= 0);
    for (i = 0; i < (long)sizeof big; i++) { big[i] = (char)(i * 7 + (i >> 8)); sum += (unsigned char)big[i]; }
    t("write 64 KB", S3(SYS_write, fd, big, sizeof big) == (long)sizeof big);
    { long st[18]; r = S2(SYS_fstat, fd, st); t("fstat size", r == 0 && st[6] == (long)sizeof big); }
    t("lseek", S3(SYS_lseek, fd, 0, 0) == 0);
    for (i = 0; i < (long)sizeof big; i++) big[i] = 0;
    r = S3(SYS_read, fd, big, sizeof big);
    for (i = 0; i < (long)sizeof big; i++) sum2 += (unsigned char)big[i];
    t("read back", r == (long)sizeof big && sum == sum2);
    m = (char *)sys(SYS_mmap, 0, sizeof big, 1 /*R*/, 2 /*PRIVATE*/, fd, 0);
    t("mmap file", (long)m > 0 && m[4099] == big[4099] && m[65535] == big[65535]);
    if ((long)m > 0) {
        t("mprotect", S3(SYS_mprotect, m, 4096, 3) == 0 && (m[1] = 5, m[1] == 5));
        S2(SYS_munmap, m, sizeof big);
    }
    S1(SYS_close, fd);
    t("rename", S2(SYS_rename, "/t/f", "/t/g") == 0 && S2(SYS_open, "/t/f", 0) < 0);
    fd = S2(SYS_open, "/t", 0200000 /*O_DIRECTORY*/);
    n = S3(SYS_getdents64, fd, big, 4096);
    t("getdents64", n > 0 && has(big, n, "g"));
    S1(SYS_close, fd);
    t("unlink, rmdir", S1(SYS_unlink, "/t/g") == 0 && S1(SYS_rmdir, "/t") == 0);
    r = S1(SYS_brk, 0);
    t("brk", r > 0 && S1(SYS_brk, r + 8192) == r + 8192 && (((char *)r)[8191] = 1, 1));

    /* text interfaces: formatting, seq_file, sysfs attributes */
    S2(SYS_mkdir, "/proc", 0755); S2(SYS_mkdir, "/sys", 0755); S2(SYS_mkdir, "/dev", 0755); S2(SYS_mkdir, "/tmp", 01777);
    t("mount proc", sys(SYS_mount, (long)"proc", (long)"/proc", (long)"proc", 0, 0, 0) == 0);
    n = slurp("/proc/meminfo", big, 4096);
    t("/proc/meminfo", n > 0 && has(big, 9, "MemTotal:") && has(big, n, "kB"));
    n = slurp("/proc/self/stat", big, 4096);
    t("/proc/self/stat", n > 0 && has(big, 8, "1 (init)"));
    n = slurp("/proc/cpuinfo", big, sizeof big);
    t("/proc/cpuinfo", n > 0 && has(big, n, "processor\t: 1") && has(big, n, "flags"));
    n = slurp("/proc/self/maps", big, 4096);
    t("/proc/self/maps", n > 0 && has(big, n, "[stack]"));
    n = slurp("/proc/filesystems", big, 4096);
    t("/proc/filesystems", n > 0 && has(big, n, "tmpfs") && has(big, n, "ext4"));
    t("mount sysfs", sys(SYS_mount, (long)"sysfs", (long)"/sys", (long)"sysfs", 0, 0, 0) == 0);
    n = slurp("/sys/devices/system/cpu/online", big, 64);
    t("cpus online 0-1", n == 4 && has(big, n, "0-1"));
    t("mount tmpfs", sys(SYS_mount, (long)"tmpfs", (long)"/tmp", (long)"tmpfs", 0, (long)"size=1m", 0) == 0);
    fd = S3(SYS_open, "/tmp/x", 0102, 0600);
    t("tmpfs write", fd >= 0 && S3(SYS_write, fd, "hello", 5) == 5);
    S1(SYS_close, fd);
    n = slurp("/tmp/x", big, 64);
    t("tmpfs read", n == 5 && has(big, n, "hello"));
    t("mount devtmpfs", sys(SYS_mount, (long)"devtmpfs", (long)"/dev", (long)"devtmpfs", 0, 0, 0) == 0);
    fd = S2(SYS_open, "/dev/zero", 0);
    big[0] = big[99] = 1; r = S3(SYS_read, fd, big, 100); S1(SYS_close, fd);
    t("/dev/zero", r == 100 && big[0] == 0 && big[99] == 0);
    fd = S2(SYS_open, "/dev/urandom", 0);
    for (i = 0; i < 64; i++) big[i] = 0;
    r = S3(SYS_read, fd, big, 64); S1(SYS_close, fd);
    for (i = 0, n = 0; i < 64; i++) n += big[i] != 0;
    t("/dev/urandom", r == 64 && n > 40);

    /* signals, sockets, timers, event notification */
    {
        struct { void (*h)(int); unsigned long flags; void (*restorer)(void); unsigned long mask; } sa = { on_signal, 0x04000000 /*SA_RESTORER*/, sig_return, 0 };
        r = sys(SYS_rt_sigaction, 10 /*SIGUSR1*/, (long)&sa, 0, 8, 0, 0);
        S2(SYS_kill, 1, 10);
        t("signal delivery", r == 0 && got_signal == 10);
    }
    {
        int sv[2]; char c[8];
        r = sys(SYS_socketpair, 1 /*AF_UNIX*/, 1 /*STREAM*/, 0, (long)sv, 0, 0);
        t("unix socketpair", r == 0 && S3(SYS_write, sv[0], "ping", 4) == 4 && S3(SYS_read, sv[1], c, 8) == 4 && c[3] == 'g');
    }
    {
        struct { char name[16]; short flags; char pad[22]; } ifr = { "lo", 0, { 0 } };
        struct { unsigned short fam; unsigned short port; unsigned int addr; char z[8]; } sa = { 2, 0x3930 /*12345 n.o.*/, 0x0100007f, { 0 } }, from;
        int fl = sizeof from; char c[8];
        long a = sys(SYS_socket, 2 /*AF_INET*/, 2 /*DGRAM*/, 0, 0, 0, 0), b = sys(SYS_socket, 2, 2, 0, 0, 0, 0);
        r = S3(SYS_ioctl, a, 0x8913 /*SIOCGIFFLAGS*/, &ifr);
        ifr.flags |= 1;
        t("loopback up", r == 0 && S3(SYS_ioctl, a, 0x8914 /*SIOCSIFFLAGS*/, &ifr) == 0);
        t("udp bind", S3(SYS_bind, a, &sa, sizeof sa) == 0);
        r = sys(SYS_sendto, b, (long)"dgram", 5, 0, (long)&sa, sizeof sa);
        n = sys(SYS_recvfrom, a, (long)c, 8, 0, (long)&from, (long)&fl);
        t("udp over loopback", r == 5 && n == 5 && c[4] == 'm' && from.addr == 0x0100007f);
    }
    {
        long t0[2], t1[2], req[2] = { 0, 20 * 1000 * 1000 };
        S2(SYS_clock_gettime, 1 /*MONOTONIC*/, t0);
        r = S2(SYS_nanosleep, req, 0);
        S2(SYS_clock_gettime, 1, t1);
        n = (t1[0] - t0[0]) * 1000000000 + (t1[1] - t0[1]);
        t("nanosleep 20 ms", r == 0 && n >= 20 * 1000 * 1000 && n < 2000L * 1000 * 1000);
    }
    {
        long ev = S2(SYS_eventfd2, 0, 0), ep = S1(SYS_epoll_create1, 0);
        struct { unsigned int events; unsigned long data; } __attribute__((packed)) e = { 1 /*EPOLLIN*/, 77 }, out = { 0, 0 };
        unsigned long one = 3, got = 0;
        r = sys(SYS_epoll_ctl, ep, 1 /*ADD*/, ev, (long)&e, 0, 0);
        t("epoll empty", r == 0 && sys(SYS_epoll_wait, ep, (long)&out, 1, 0, 0, 0) == 0);
        S3(SYS_write, ev, &one, 8);
        t("eventfd + epoll", sys(SYS_epoll_wait, ep, (long)&out, 1, 100, 0, 0) == 1 && out.data == 77 && S3(SYS_read, ev, &got, 8) == 8 && got == 3);
    }
    {
        /* many short-lived processes: scheduler, page tables, exit paths */
        long k, st = 0, good = 0;
        for (k = 0; k < 50; k++) {
            long pid = S1(SYS_fork, 0);
            if (pid == 0) S1(SYS_exit, (int)(k & 0x7f));
            if (pid > 0 && sys(SYS_wait4, pid, (long)&st, 0, 0, 0, 0) == pid && ((st >> 8) & 0xff) == (k & 0x7f)) good++;
        }
        t("50 x fork/exit/wait", good == 50);
    }
}

void _start_c(void)
{
    char un[6 * 65];
    int fd[2];
    char buf[16];
    long pid, st = 0, r;
    char *m;

    put("GPUCC_INIT_START\n");
    t("getpid == 1", sys(SYS_getpid, 0, 0, 0, 0, 0, 0) == 1);
    r = sys(SYS_uname, (long)un, 0, 0, 0, 0, 0);
    t("uname", r == 0);
    if (r == 0) { put("  release "); put(un + 2 * 65); put("\n"); }

    m = (char *)sys(SYS_mmap, 0, 1 << 20, 3 /*RW*/, 0x22 /*PRIVATE|ANON*/, -1, 0);
    r = (long)m > 0;
    if (r) {
        unsigned long i, s = 0;
        for (i = 0; i < (1 << 20); i += 4096) m[i] = (char)(i >> 12);
        for (i = 0; i < (1 << 20); i += 4096) s += (unsigned char)m[i];
        r = s == 32640;
        sys(SYS_munmap, (long)m, 1 << 20, 0, 0, 0, 0);
    }
    t("mmap 1 MB, touch, munmap", (int)r);

    r = sys(SYS_pipe, (long)fd, 0, 0, 0, 0, 0);
    t("pipe", r == 0);
    pid = sys(SYS_fork, 0, 0, 0, 0, 0, 0);
    if (pid == 0) {
        sys(SYS_write, fd[1], (long)"child", 5, 0, 0, 0);
        sys(SYS_exit, 7, 0, 0, 0, 0, 0);
    }
    t("fork", pid > 0);
    r = sys(SYS_wait4, pid, (long)&st, 0, 0, 0, 0);
    t("wait4 exit status 7", r == pid && ((st >> 8) & 0xff) == 7);
    r = sys(SYS_read, fd[0], (long)buf, sizeof buf, 0, 0, 0);
    t("read from pipe", r == 5 && buf[0] == 'c' && buf[4] == 'd');

    more_checks();

    put(failed ? "GPUCC_VM_BOOT_FAILED_CHECKS\n" : "GPUCC_VM_BOOT_OK\n");
    sys(SYS_reboot, 0xfee1dead, 672274793, 0x4321fedc /*POWER_OFF*/, 0, 0, 0);
    for (;;) ;
}
__asm__(".globl _start\n_start:\n\txor %ebp,%ebp\n\tand $-16,%rsp\n\tcall _start_c\n");
