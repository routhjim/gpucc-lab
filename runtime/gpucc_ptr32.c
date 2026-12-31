// Run-time library for 32-bit pointers (docs/ptr32.md). gpucc links it into a program with marked pointers:
//   - malloc and its relatives, with addresses below 4 GB and no header in front of a block, so that a
//     12-byte node takes 16 bytes and not 32;
//   - the message for a pointer that did not fit (the compiler emits `ud2`, "P32" and a register number).
//
// Memory below a limit is reserved once and cut into spans of 64 KB. A span holds blocks of one size class,
// or belongs to a large block; info[] says which. Requests above 16 KB take whole spans; when no area has
// room for them they are placed elsewhere, where only the test on a store of a 32-bit pointer can object.
// Small requests then fail with NULL. One lock for everything: programs that allocate from many threads
// at once will wait for each other.
//
// Compiled once per form of the stored pointer (GpuccP32Form in src/common.cuh), P32_FORM = 34, 10 or 4.
// 4: the area ends at 4 GB. 34 and 10: it ends at 2 GB, and a second one, used once the first is full, is the
// window that stored values from 2^31 on stand for: address = value << P32_SHIFT.
//
// GPUCC_PTR32_STATS=1 in the environment prints at exit how much of the reach was used.
// GPUCC_PTR32_LOW_MB=<n> in the environment makes the first area n MB small (0: nothing in it): what happens when it is
// full can then be tested without using gigabytes.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>

#ifndef MAP_FIXED_NOREPLACE
#define MAP_FIXED_NOREPLACE 0x100000
#endif
#if P32_FORM == 4
#define LIMIT 0x100000000ull
#define NAREA 1
#define NAME  gpucc_ptr32_lib_4g
#define REACH "3.5 GB"
#else
#if P32_FORM == 34
#define P32_SHIFT 4
#define NAME  gpucc_ptr32_lib_34g
#define REACH "33.5 GB"
#define UNITS "16"
#elif P32_FORM == 10
#define P32_SHIFT 2
#define NAME  gpucc_ptr32_lib_10g
#define REACH "9.5 GB"
#define UNITS "4"
#else
#error P32_FORM
#endif
#define LIMIT  0x80000000ull
#define NAREA  2
#define WIN_LO (0x80000000ull << P32_SHIFT)
#define WIN_HI (0x100000000ull << P32_SHIFT)
#endif
#define SPAN  65536ull
#define SMALL 16384u
#define NCLS  52
#define LARGE 0x80000000u
#define PAGE  4096ull

// Files compiled for marked pointers refer to this name (include/gpucc_ptr32.h).
const char NAME[] = "libgpucc_ptr32";
// Files with ordinary pointers in the same structures (-fno-ptr32, another compiler) define this name as
// an ordinary object. Here it is thread-local, so that the two do not link.
__thread char gpucc_ptr32_and_fno_ptr32_files_mixed;

static struct area {
    char *lo, *top, *committed, *end;
    size_t used, peak;                 // spans in use
    uint32_t *info;                    // per span: class + 1, or LARGE | number of spans (first span only)
} areas[NAREA];
static void *freel[NCLS];
static char *bump[NCLS], *blim[NCLS];
struct run { struct run *next; size_t n; };   // free spans, by address, neighbours merged
static struct run *runs;
static size_t high_used, high_peak;     // bytes in blocks outside the areas
static int lk;

static void lock(void) { while (__atomic_exchange_n(&lk, 1, __ATOMIC_ACQUIRE)) sched_yield(); }
static void unlock(void) { __atomic_store_n(&lk, 0, __ATOMIC_RELEASE); }

static void say(const char *m) { ssize_t r = write(2, m, strlen(m)); (void)r; }
static void die(const char *m) { say(m); abort(); }

static struct area *area_of(const void *q) {
    const char *p = q;
    for (int i = 0; i < NAREA; i++) if (p >= areas[i].lo && p < areas[i].top) return &areas[i];
    return 0;
}
static uint32_t *info_of(const struct area *a, const char *p) { return &a->info[(p - a->lo) / SPAN]; }

static int reserve(struct area *a, uint64_t from, uint64_t to) {
    void *want = (void *)(uintptr_t)from;
    char *p = mmap(want, to - from, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE, -1, 0);
    if (p == MAP_FAILED) return 0;
    if (p != want) { munmap(p, to - from); return 0; }       // a kernel that does not know the flag
    a->info = mmap(0, (to - from) / SPAN * sizeof *a->info, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (a->info == MAP_FAILED) die("gpucc_ptr32: out of memory\n");
    a->lo = a->top = a->committed = p; a->end = p + (to - from);
    return 1;
}
static void init(void) {
    static const uint64_t starts[] = {0x20000000, 0x40000000, 0x60000000, 0x80000000, 0xC0000000, 0};
    int ok = 0;
    for (int i = 0; !ok && starts[i] && starts[i] < LIMIT; i++) ok = reserve(&areas[0], starts[i], LIMIT);
    if (!ok) die("gpucc_ptr32: no free address range below 4 GB\n");
#if NAREA > 1
    if (!reserve(&areas[1], WIN_LO, WIN_HI)) die("gpucc_ptr32: the address range of the overflow area is not free\n");
#endif
    const char *e = getenv("GPUCC_PTR32_LOW_MB");
    uint64_t mb = 0;
    const int set = e && *e >= '0' && *e <= '9';
    while (e && *e >= '0' && *e <= '9' && mb < 4096) mb = mb * 10 + (uint64_t)(*e++ - '0');
    if (set && mb << 20 < (uint64_t)(areas[0].end - areas[0].lo)) areas[0].end = areas[0].lo + (mb << 20);
}

static void count(struct area *a, size_t n) { a->used += n; if (a->used > a->peak) a->peak = a->used; }

// n spans; *fresh: they were never used, so they read as zero.
static char *spans_get(size_t n, int *fresh) {
    *fresh = 0;
    for (struct run **r = &runs; *r; r = &(*r)->next) {
        struct run *x = *r;
        if (x->n < n) continue;
        if (x->n == n) *r = x->next;
        else {
            struct run *y = (struct run *)((char *)x + n * SPAN);
            y->n = x->n - n; y->next = x->next; *r = y;
        }
        count(area_of(x), n);
        return (char *)x;
    }
    for (struct area *a = areas; a < areas + NAREA; a++) {
        if ((size_t)(a->end - a->top) / SPAN < n) continue;
        char *p = a->top, *t = p + n * SPAN;
        if (t > a->committed) {
            size_t g = (size_t)(a->committed - a->lo) / 8 / SPAN * SPAN;
            if (g < 16 * SPAN) g = 16 * SPAN;
            char *c = (size_t)(a->end - t) < g ? a->end : t + g;
            if (mprotect(a->committed, (size_t)(c - a->committed), PROT_READ | PROT_WRITE)) continue;
            a->committed = c;
        }
        a->top = t; *fresh = 1; count(a, n);
        return p;
    }
    return 0;
}

static void spans_put(char *p, size_t n) {
    area_of(p)->used -= n;
    if (n >= 16) madvise(p, n * SPAN, MADV_DONTNEED);
    struct run *x = (struct run *)p, *prev = 0, *next = runs;
    while (next && next < x) { prev = next; next = next->next; }
    x->n = n; x->next = next;
    if (next && p + n * SPAN == (char *)next) { x->n += next->n; x->next = next->next; }
    if (prev && (char *)prev + prev->n * SPAN == p) { prev->n += x->n; prev->next = x->next; }
    else if (prev) prev->next = x;
    else runs = x;
}

// Classes: every 16 bytes up to 512, then four per power of two up to 16 KB.
static int cls(size_t n) {
    if (n <= 512) return (int)((n + 15) / 16) - 1;
    int b = 63 - __builtin_clzl(n - 1);
    return 32 + (b - 9) * 4 + (int)(((n - 1) >> (b - 2)) & 3);
}
static size_t csize(int c) {
    if (c < 32) return (size_t)(c + 1) * 16;
    return (size_t)(5 + (c - 32) % 4) << ((c - 32) / 4 + 7);
}

// Blocks outside the areas: a page in front of the block holds the mapping's address and length.
struct high { char *map; size_t len, usable; struct high *next, **prev; };
static struct high *highs;             // all of them, for the message
static struct high *high_of(void *p) { return (struct high *)((char *)p - PAGE); }
static void *high_get(size_t align, size_t n) {
    if (align < PAGE) align = PAGE;
    if (n > SIZE_MAX / 2 || align > SIZE_MAX / 4) return 0;
    n = (n + PAGE - 1) & ~(PAGE - 1);
    size_t len = n + align + PAGE;
    char *m = mmap(0, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) return 0;
    char *p = (char *)(((uintptr_t)m + PAGE + align - 1) & ~(uintptr_t)(align - 1));
    struct high *h = high_of(p);
    h->map = m; h->len = len; h->usable = n;
    lock();
    h->next = highs; h->prev = &highs; if (highs) highs->prev = &h->next; highs = h;
    high_used += n; if (high_used > high_peak) high_peak = high_used;
    unlock();
    return p;
}

static void *get(size_t n, int *fresh) {
    char *p;
    *fresh = 0;
    if (!n) n = 1;
    lock();
    if (!areas[0].lo) init();
    if (n <= SMALL) {
        int c = cls(n);
        if (freel[c]) { p = freel[c]; freel[c] = *(void **)p; }
        else {
            size_t s = csize(c);
            if ((size_t)(blim[c] - bump[c]) < s) {
                int f;
                char *q = spans_get(1, &f);
                if (!q) { unlock(); errno = ENOMEM; return 0; }
                *info_of(area_of(q), q) = (uint32_t)c + 1;
                bump[c] = q; blim[c] = q + SPAN;
            }
            p = bump[c]; bump[c] += s;
        }
        unlock();
        return p;
    }
    p = 0;
    if (n < SIZE_MAX / 2) {
        size_t k = (n + SPAN - 1) / SPAN;
        p = spans_get(k, fresh);
        if (p) *info_of(area_of(p), p) = LARGE | (uint32_t)k;
    }
    unlock();
    if (!p) { p = high_get(PAGE, n); *fresh = 1; }
    if (!p) errno = ENOMEM;
    return p;
}

void *malloc(size_t n) { int f; return get(n, &f); }

void free(void *q) {
    char *p = q;
    if (!p) return;
    int e = errno;
    struct area *a = area_of(p);
    if (!a) {
        if ((uintptr_t)p < 0x100000000ull) die("gpucc_ptr32: free() of an address that malloc() did not return\n");
        struct high *h = high_of(p);
        lock();
        *h->prev = h->next; if (h->next) h->next->prev = h->prev;
        high_used -= h->usable;
        unlock();
        munmap(h->map, h->len); errno = e; return;
    }
    lock();
    uint32_t i = *info_of(a, p);
    if (i & LARGE) spans_put(p, i & ~LARGE);
    else { *(void **)p = freel[i - 1]; freel[i - 1] = p; }
    unlock();
    errno = e;
}

size_t malloc_usable_size(void *q) {
    char *p = q;
    if (!p) return 0;
    const struct area *a = area_of(p);
    if (!a) return high_of(p)->usable;
    uint32_t i = *info_of(a, p);
    return (i & LARGE) ? (size_t)(i & ~LARGE) * SPAN : csize((int)i - 1);
}

void *calloc(size_t a, size_t b) {
    size_t n; int f;
    if (__builtin_mul_overflow(a, b, &n)) { errno = ENOMEM; return 0; }
    void *p = get(n, &f);
    if (p && !f) memset(p, 0, n);
    return p;
}

void *realloc(void *p, size_t n) {
    if (!p) return malloc(n);
    if (!n) { free(p); return 0; }
    size_t have = malloc_usable_size(p);
    if (n <= have && n >= have / 2) return p;
    void *q = malloc(n);
    if (!q) return 0;
    memcpy(q, p, n < have ? n : have);
    free(p);
    return q;
}

static void *aligned(size_t a, size_t n) {
    if (a <= 16) return malloc(n);
    if (a > SPAN) { void *p = high_get(a, n); if (!p) errno = ENOMEM; return p; }
    if (n < a) n = a;
    if (n > SMALL) return malloc(n);            // whole spans
    size_t s = 32;                              // a power of two is a class, aligned to itself
    while (s < n) s *= 2;
    return malloc(s);
}
void *memalign(size_t a, size_t n) {
    if (!a || (a & (a - 1))) { errno = EINVAL; return 0; }
    return aligned(a, n);
}
void *aligned_alloc(size_t a, size_t n) { return memalign(a, n); }
int posix_memalign(void **out, size_t a, size_t n) {
    if (a < sizeof(void *) || (a & (a - 1))) return EINVAL;
    int e = errno;
    void *p = aligned(a, n);
    errno = e;
    if (!p) return ENOMEM;
    *out = p;
    return 0;
}
void *valloc(size_t n) { return aligned(PAGE, n); }
void *pvalloc(size_t n) { return aligned(PAGE, (n + PAGE - 1) & ~(PAGE - 1)); }

// ---- the message ----
extern const char __executable_start[] __attribute__((weak)), _end[] __attribute__((weak));

// The entry of /proc/self/maps that covers p: 0 = none, 1 = no name (mmap, stack of a thread), 2 = "[stack]", 3 = a file.
// Only system calls: this runs in a signal handler, perhaps with the lock held.
static int mapped_as(uintptr_t p) {
    int fd = open("/proc/self/maps", O_RDONLY | O_CLOEXEC), res = 0;
    if (fd < 0) return 1;
    char buf[1024]; ssize_t n;
    uintptr_t v[2] = {0, 0}; int field = 0, name = 1, hit = 0, seen = 0;
    while (!res && (n = read(fd, buf, sizeof buf)) > 0)
        for (ssize_t i = 0; i < n && !res; i++) {
            const char c = buf[i];
            if (c == '\n') { if (hit) res = name; v[0] = v[1] = 0; field = 0; name = 1; hit = seen = 0; continue; }
            if (field < 2) {
                if (c >= '0' && c <= '9') v[field] = v[field] * 16 + (uintptr_t)(c - '0');
                else if (c >= 'a' && c <= 'f') v[field] = v[field] * 16 + (uintptr_t)(c - 'a' + 10);
                else if (++field == 2) hit = p >= v[0] && p < v[1];
            } else if (c == '/' || c == '[') { if (name == 1) name = c == '/' ? 3 : 2; }
            else if (name == 2 && !seen) { seen = 1; if (c != 's') name = 1; }     // [heap], [vdso], ...
        }
    close(fd);
    return res;
}

static const char *cause(uintptr_t p, uintptr_t sp) {
#if NAREA > 1
    if (p >= WIN_LO && p < WIN_HI)
        return "it points into the middle of a block in the overflow area, to an address that is not a multiple of " UNITS
#if P32_FORM == 34
               ". Ways out: -fptr32=10g (multiples of 4, 9.5 GB) or -fno-ptr32";
#else
               ". Way out: -fno-ptr32";
#endif
#endif
    for (const struct high *h = highs; h; h = h->next)
        if (p >= (uintptr_t)h + PAGE && p <= (uintptr_t)h + PAGE + h->usable)
            return "the memory 32-bit pointers can reach (" REACH ") is full. Way out: "
#if P32_FORM == 34
                   "-fno-ptr32";
#else
                   "-fptr32 (33.5 GB) or -fno-ptr32";
#endif
    if (p >= (uintptr_t)__executable_start && p < (uintptr_t)_end) return "it points to static data or code of the program. Ways out: link with -no-pie, or -fno-ptr32";
    const int m = mapped_as(p);
    if (m == 2 || (m == 1 && p + 65536 > sp && p - sp < (8u << 20))) return "it points to a local variable (stack). Way out: -fno-ptr32";
    if (m == 3) return "it points into a mapped file or to static data or code of a shared library. Way out: -fno-ptr32";
    if (m == 1) return "it points to memory that did not come from malloc, such as mmap. Way out: -fno-ptr32";
    return "it is not the address of anything (an uninitialised or damaged pointer?)";
}

static void hex(uint64_t v) {
    char d[19] = "0x"; int n = 2, sh = 60;
    while (sh && !(v >> sh)) sh -= 4;
    for (; sh >= 0; sh -= 4) d[n++] = "0123456789abcdef"[(v >> sh) & 15];
    d[n] = 0; say(d);
}

static struct sigaction old_ill;
static void on_ill(int sig, siginfo_t *si, void *uc_) {
    static const int regs[16] = {REG_RAX, REG_RCX, REG_RDX, REG_RBX, REG_RSP, REG_RBP, REG_RSI, REG_RDI,
                                 REG_R8, REG_R9, REG_R10, REG_R11, REG_R12, REG_R13, REG_R14, REG_R15};
    ucontext_t *uc = uc_;
    const unsigned char *pc = (const unsigned char *)uc->uc_mcontext.gregs[REG_RIP];
    (void)si;
    if (pc[0] == 0x0f && pc[1] == 0x0b && pc[2] == 'P' && pc[3] == '3' && pc[4] == '2') {
        const uintptr_t p = (uintptr_t)uc->uc_mcontext.gregs[regs[pc[5] & 15]];
        say("gpucc_ptr32: "); hex(p); say(" does not fit in a 32-bit pointer (stored at code address "); hex((uintptr_t)pc);
        say("): "); say(cause(p, (uintptr_t)uc->uc_mcontext.gregs[REG_RSP])); say(".\n");
        abort();
    }
    sigaction(sig, &old_ill, 0);                // not ours: the instruction runs again under the old action
}
static void mb(const char *what, uint64_t bytes) {
    char d[24]; int n = sizeof d; uint64_t v = (bytes + (1u << 20) - 1) >> 20;
    d[--n] = 0;
    do d[--n] = (char)('0' + v % 10); while (v /= 10);
    say(what); say(d + n); say(" MB");
}
static void stats(void) {
    mb("gpucc_ptr32: peak in the low area ", areas[0].peak * SPAN);
    mb(" of ", (uint64_t)(areas[0].end - areas[0].lo));
#if NAREA > 1
    mb(", in the overflow area ", areas[1].peak * SPAN);
    mb(" of ", (uint64_t)(areas[1].end - areas[1].lo));
#endif
    mb(", out of reach ", high_peak); say("\n");
}
__attribute__((constructor)) static void start(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = on_ill;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGILL, &sa, &old_ill);
    pthread_atfork(lock, unlock, unlock);
    const char *e = getenv("GPUCC_PTR32_STATS");
    if (e && *e && *e != '0') atexit(stats);
}
