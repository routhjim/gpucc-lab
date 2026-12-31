// Run-time library for 32-bit pointers (docs/ptr32.md), linked by `gpucc -fptr32`:
//   - malloc and its relatives, with addresses below 4 GB and no header in front of a block, so that a
//     12-byte node takes 16 bytes and not 32;
//   - the message for a pointer that did not fit (the compiler emits `ud2` followed by "P32").
//
// Memory below 4 GB is reserved once and cut into spans of 64 KB. A span holds blocks of one size class,
// or belongs to a large block; info[] says which. Requests above 16 KB take whole spans; when the area is
// full they are placed above 4 GB, where only the test on a store of a 32-bit pointer can object to them.
// Small requests then fail with NULL. One lock for everything: programs that allocate from many threads
// at once will wait for each other.
#define _GNU_SOURCE
#include <errno.h>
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
#define LIMIT 0x100000000ull
#define SPAN  65536ull
#define SMALL 16384u
#define NCLS  52
#define LARGE 0x80000000u
#define PAGE  4096ull

const char gpucc_ptr32_link_with_fptr32[] = "libgpucc_ptr32";

static char *lo, *top, *committed, *end;
static uint32_t *info;                 // per span: class + 1, or LARGE | number of spans (first span only)
static void *freel[NCLS];
static char *bump[NCLS], *blim[NCLS];
struct run { struct run *next; size_t n; };   // free spans, by address, neighbours merged
static struct run *runs;
static int lk;

static void lock(void) { while (__atomic_exchange_n(&lk, 1, __ATOMIC_ACQUIRE)) sched_yield(); }
static void unlock(void) { __atomic_store_n(&lk, 0, __ATOMIC_RELEASE); }

static void say(const char *m) { ssize_t r = write(2, m, strlen(m)); (void)r; }
static void die(const char *m) { say(m); abort(); }

static void init(void) {
    static const uint64_t starts[] = {0x20000000, 0x40000000, 0x60000000, 0x80000000, 0xC0000000, 0};
    char *p = MAP_FAILED;
    for (int i = 0; starts[i]; i++) {
        void *want = (void *)(uintptr_t)starts[i];
        p = mmap(want, LIMIT - starts[i], PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE, -1, 0);
        if (p == want) break;
        if (p != MAP_FAILED) munmap(p, LIMIT - starts[i]);   // a kernel that does not know the flag
        p = MAP_FAILED;
    }
    if (p == MAP_FAILED) die("gpucc_ptr32: no free address range below 4 GB\n");
    size_t isz = (LIMIT - (uintptr_t)p) / SPAN * sizeof *info;
    info = mmap(0, isz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (info == MAP_FAILED) die("gpucc_ptr32: out of memory\n");
    top = committed = p; end = (char *)LIMIT; lo = p;
}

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
        return (char *)x;
    }
    if ((size_t)(end - top) / SPAN < n) return 0;
    char *p = top, *t = top + n * SPAN;
    if (t > committed) {
        size_t g = (size_t)(committed - lo) / 8 / SPAN * SPAN;
        if (g < 16 * SPAN) g = 16 * SPAN;
        char *c = (size_t)(end - t) < g ? end : t + g;
        if (mprotect(committed, (size_t)(c - committed), PROT_READ | PROT_WRITE)) return 0;
        committed = c;
    }
    top = t; *fresh = 1;
    return p;
}

static void spans_put(char *p, size_t n) {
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

// Blocks above 4 GB: a page in front of the block holds the mapping's address and length.
struct high { char *map; size_t len, usable; };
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
    return p;
}

static void *get(size_t n, int *fresh) {
    char *p;
    *fresh = 0;
    if (!n) n = 1;
    lock();
    if (!lo) init();
    if (n <= SMALL) {
        int c = cls(n);
        if (freel[c]) { p = freel[c]; freel[c] = *(void **)p; }
        else {
            size_t s = csize(c);
            if ((size_t)(blim[c] - bump[c]) < s) {
                int f;
                char *q = spans_get(1, &f);
                if (!q) { unlock(); errno = ENOMEM; return 0; }
                info[(q - lo) / SPAN] = (uint32_t)c + 1;
                bump[c] = q; blim[c] = q + SPAN;
            }
            p = bump[c]; bump[c] += s;
        }
        unlock();
        return p;
    }
    p = 0;
    if (n < LIMIT) {
        size_t k = (n + SPAN - 1) / SPAN;
        p = spans_get(k, fresh);
        if (p) info[(p - lo) / SPAN] = LARGE | (uint32_t)k;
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
    if ((uintptr_t)p >= LIMIT) { struct high *h = high_of(p); munmap(h->map, h->len); errno = e; return; }
    if (p < lo || p >= top) die("gpucc_ptr32: free() of an address that malloc() did not return\n");
    lock();
    uint32_t i = info[(p - lo) / SPAN];
    if (i & LARGE) spans_put(p, i & ~LARGE);
    else { *(void **)p = freel[i - 1]; freel[i - 1] = p; }
    unlock();
    errno = e;
}

size_t malloc_usable_size(void *q) {
    char *p = q;
    if (!p) return 0;
    if ((uintptr_t)p >= LIMIT) return high_of(p)->usable;
    uint32_t i = info[(p - lo) / SPAN];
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

static struct sigaction old_ill;
static void on_ill(int sig, siginfo_t *si, void *uc_) {
    ucontext_t *uc = uc_;
    const unsigned char *pc = (const unsigned char *)uc->uc_mcontext.gregs[REG_RIP];
    (void)si;
    if (pc[0] == 0x0f && pc[1] == 0x0b && pc[2] == 'P' && pc[3] == '3' && pc[4] == '2') {
        char m[] = "gpucc_ptr32: a pointer above 4 GB was stored in a 32-bit pointer (at code address 0x0000000000000000)\n";
        char *d = strstr(m, "0x") + 2;
        for (int i = 0; i < 16; i++) d[i] = "0123456789abcdef"[((uintptr_t)pc >> (60 - 4 * i)) & 15];
        die(m);
    }
    sigaction(sig, &old_ill, 0);                // not ours: the instruction runs again under the old action
}
__attribute__((constructor)) static void start(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = on_ill;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGILL, &sa, &old_ill);
    pthread_atfork(lock, unlock, unlock);
}
