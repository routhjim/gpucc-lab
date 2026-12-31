/* Minimal init for the kernel boot check: no libc, static.
 * Prints a marker, exercises a few system calls (fork/wait, pipe, mmap, uname)
 * so that more than the boot path of the kernel is run, then powers off.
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

static unsigned long slen(const char *s) { unsigned long n = 0; while (s[n]) n++; return n; }
static void put(const char *s) { sys(SYS_write, 1, (long)s, (long)slen(s), 0, 0, 0); }
static void check(const char *what, int ok) { put(ok ? "  ok   " : "  FAIL "); put(what); put("\n"); }

static int failed;
static void t(const char *what, int ok) { if (!ok) failed = 1; check(what, ok); }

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

    put(failed ? "GPUCC_VM_BOOT_FAILED_CHECKS\n" : "GPUCC_VM_BOOT_OK\n");
    sys(SYS_reboot, 0xfee1dead, 672274793, 0x4321fedc /*POWER_OFF*/, 0, 0, 0);
    for (;;) ;
}
__asm__(".globl _start\n_start:\n\txor %ebp,%ebp\n\tand $-16,%rsp\n\tcall _start_c\n");
