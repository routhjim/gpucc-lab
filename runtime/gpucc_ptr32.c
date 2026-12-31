// Run-time library for 32-bit pointers (docs/ptr32.md). gpucc links it into a program with marked pointers:
//   - malloc and its relatives, with addresses below 4 GB and no header in front of a block, so that a
//     12-byte node takes 16 bytes and not 32;
//   - the message for a pointer that did not fit (the compiler emits `ud2`, "P32" and a register number).
//
// Layout. An area is an address range reserved once and used from its start; info[] has a word per page of 4 KB. Memory is
// handed out in runs of pages: to a size class (blocks up to 32 KB, no header in front of a block), or as one large
// block. Free runs are kept by address, neighbours merged, and reused first.
//
// Threads. Each thread has, per class, two lists of free blocks (cur, full) and a piece of a run to cut new blocks from,
// so that nearly every malloc and free touches no lock. Lists move to and from a shared store in whole batches,
// under a lock per class. A thread that ends gives its lists back.
//
// Areas beyond their first 4 MB ask for huge pages (MADV_HUGEPAGE; the system decides): small nodes in one place are of
// little use when every step needs a page walk.
//
// Compiled once per form of the stored pointer (GpuccP32Form in src/common.cuh), P32_FORM = 34, 10 or 4.
// 4: the area ends at 4 GB. 34 and 10: it ends at 2 GB, and a second one, used once the first is full, is the
// window that stored values from 2^31 on stand for: address = value << P32_SHIFT.
// A pointer that has neither form (stack, mmap, the middle of a block in the window, memory past the window) gets
// a number: codes from TAB on index a table of full addresses. An address has one number for good, so equal
// pointers have equal codes. Only a full table (64 M different addresses) stops the program.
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
#define NAREA  3
#define TAB    0xFC000000ull                    // codes from here on number pointers that have no other form
#define TAB_N  (0x100000000ull - TAB)
#define TABLE  ((uint64_t *)(uintptr_t)(TAB * 8))   // indexed by code - TAB
#define ENC    0x1FFF0000ull                    // the compiler's code calls through this address
#define WIN_LO (0x80000000ull << P32_SHIFT)
#define WIN_HI (TAB << P32_SHIFT)
#define FAR_LO 0x10000000000ull                 // the third area: every pointer into it is numbered
#define FAR_HI 0x20000000000ull
#endif
#define PAGE  4096ull
#define SMALL 32768u
#define NCLS  56
#define LARGE 0x80000000u
#define HUGE  (2ull << 20)

// Files compiled for marked pointers refer to this name (include/gpucc_ptr32.h).
const char NAME[] = "libgpucc_ptr32";
// Files with ordinary pointers in the same structures (-fno-ptr32, another compiler) define this name as
// an ordinary object. Here it is thread-local, so that the two do not link.
__thread char gpucc_ptr32_and_fno_ptr32_files_mixed;

static struct area {
    char *lo, *top, *committed, *end;
    size_t used, peak;                 // pages in use
    uint32_t *info;                    // per page: class + 1, or LARGE | number of pages (first page only)
} areas[NAREA];
struct run { struct run *next; size_t n; };   // free pages, by address, neighbours merged
static struct run *runs;
static size_t high_used, high_peak;    // bytes in blocks outside the areas
static int lk;                         // areas, runs, high blocks

struct batch { void *next; struct batch *more; };      // the first block of a list, while the list is in the shared store
static struct central { int lk; struct batch *store; char *at, *lim; } central[NCLS];
static __thread struct cache {
    void *cur[NCLS], *full[NCLS];
    char *at[NCLS], *lim[NCLS];
    int room[NCLS];                    // how many more blocks cur takes (at most; a list from the store may be shorter)
    int known;                         // its end is watched
} tc;
static pthread_key_t tc_key;
static int tc_key_ok;

static void take(int *l) { while (__atomic_exchange_n(l, 1, __ATOMIC_ACQUIRE)) sched_yield(); }
static void drop(int *l) { __atomic_store_n(l, 0, __ATOMIC_RELEASE); }
static void lock(void) { take(&lk); }
static void unlock(void) { drop(&lk); }

static void say(const char *m) { ssize_t r = write(2, m, strlen(m)); (void)r; }
static void die(const char *m) { say(m); abort(); }

static struct area *area_of(const void *q) {
    const char *p = q;
    if (__builtin_expect(p < areas[0].top && p >= areas[0].lo, 1)) return &areas[0];
    for (int i = 1; i < NAREA; i++) if (p >= areas[i].lo && p < areas[i].top) return &areas[i];
    return 0;
}
static uint32_t *info_of(const struct area *a, const char *p) { return &a->info[(p - a->lo) / PAGE]; }

static int reserve(struct area *a, uint64_t from, uint64_t to) {
    void *want = (void *)(uintptr_t)from;
    char *p = mmap(want, to - from, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE, -1, 0);
    if (p == MAP_FAILED) return 0;
    if (p != want) { munmap(p, to - from); return 0; }       // a kernel that does not know the flag
    a->info = mmap(0, (to - from) / PAGE * sizeof *a->info, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (a->info == MAP_FAILED) die("gpucc_ptr32: out of memory\n");
    a->lo = a->top = a->committed = p; a->end = p + (to - from);
    return 1;
}
#if NAREA > 1
static void table_init(void);
#endif
static void init(void) {
    static const uint64_t starts[] = {0x20000000, 0x40000000, 0x60000000, 0x80000000, 0xC0000000, 0};
    int ok = 0;
    for (int i = 0; !ok && starts[i] && starts[i] < LIMIT; i++) ok = reserve(&areas[0], starts[i], LIMIT);
    if (!ok) die("gpucc_ptr32: no free address range below 4 GB\n");
#if NAREA > 1
    if (!reserve(&areas[1], WIN_LO, WIN_HI) || !reserve(&areas[2], FAR_LO, FAR_HI)) die("gpucc_ptr32: the address range of the overflow area is not free\n");
#endif
#if NAREA > 1
    table_init();
#endif
    const char *e = getenv("GPUCC_PTR32_LOW_MB");
    uint64_t mb = 0;
    const int set = e && *e >= '0' && *e <= '9';
    while (e && *e >= '0' && *e <= '9' && mb < 4096) mb = mb * 10 + (uint64_t)(*e++ - '0');
    if (set && mb << 20 < (uint64_t)(areas[0].end - areas[0].lo)) areas[0].end = areas[0].lo + (mb << 20);
}

#if NAREA > 1
// ---- numbers for pointers that have no other form ----
// The hash table holds codes; it doubles when it is half full. Its own lock: a store of a pointer may happen anywhere.
static uint32_t *hash_tab, tab_n;
static uint64_t hash_size;                                         // a power of two
static int tab_lk;
static uint64_t hash_at(uint64_t p) { return (p * 0x9E3779B97F4A7C15ull >> 20) & (hash_size - 1); }
static uint32_t *hash_new(uint64_t n) {
    uint32_t *h = mmap(0, n * sizeof *h, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (h == MAP_FAILED) die("gpucc_ptr32: out of memory\n");
    return h;
}
static uint64_t number(uint64_t p) {
    take(&tab_lk);
    uint64_t i = hash_at(p);
    for (; hash_tab[i]; i = (i + 1) & (hash_size - 1))
        if (TABLE[hash_tab[i] - TAB] == p) { uint32_t c = hash_tab[i]; drop(&tab_lk); return c; }
    if (tab_n >= TAB_N) die("gpucc_ptr32: more than 67 million different pointers that do not fit in 32 bits (docs/ptr32.md). Way out: -fno-ptr32\n");
    const uint32_t c = (uint32_t)TAB + tab_n;
    TABLE[tab_n++] = p;
    hash_tab[i] = c;
    if (tab_n * 2ull >= hash_size) {
        uint32_t *old = hash_tab; const uint64_t n = hash_size;
        hash_size = n * 2; hash_tab = hash_new(hash_size);
        for (uint32_t k = 0; k < tab_n; k++) {
            uint64_t j = hash_at(TABLE[k]);
            while (hash_tab[j]) j = (j + 1) & (hash_size - 1);
            hash_tab[j] = (uint32_t)TAB + k;
        }
        munmap(old, n * sizeof *old);
    }
    drop(&tab_lk);
    return c;
}
// The stub of a store calls this with the numbers of two registers: reg[code >> 4] = the stored form of reg[code & 15].
__attribute__((used)) void gpucc_p32_store(uint64_t *reg, uint64_t code) {
    const uint64_t p = reg[code & 15], v = p >> P32_SHIFT;
    reg[code >> 4 & 15] = p < 0x80000000ull ? p : v >= 0x80000000ull && v < TAB && v << P32_SHIFT == p ? v : number(p);
}
// Above the return address lies `code`. All registers but the one asked for are as before, whatever the stack's alignment
// (this file is compiled without vector registers); they are saved in the order of their numbers.
extern const char gpucc_p32_enc[];
__asm__(".text\n.globl gpucc_p32_enc\n.hidden gpucc_p32_enc\n.type gpucc_p32_enc,@function\ngpucc_p32_enc:\n"
        "push %r15\npush %r14\npush %r13\npush %r12\npush %r11\npush %r10\npush %r9\npush %r8\n"
        "push %rdi\npush %rsi\npush %rbp\npush %rsp\npush %rbx\npush %rdx\npush %rcx\npush %rax\n"
        "mov %rsp,%rdi\nmovzbl 136(%rsp),%esi\nmov %rsp,%rbx\nand $-16,%rsp\ncall gpucc_p32_store\nmov %rbx,%rsp\n"
        "pop %rax\npop %rcx\npop %rdx\npop %rbx\nlea 8(%rsp),%rsp\npop %rbp\npop %rsi\npop %rdi\n"
        "pop %r8\npop %r9\npop %r10\npop %r11\npop %r12\npop %r13\npop %r14\npop %r15\nret\n"
        ".size gpucc_p32_enc,.-gpucc_p32_enc\n");
static void table_init(void) {
    const int f = MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE;
    void *t = mmap(TABLE, TAB_N * 8, PROT_READ | PROT_WRITE, f, -1, 0), *e = mmap((void *)ENC, PAGE, PROT_READ | PROT_WRITE, f, -1, 0);
    if (t != (void *)TABLE || e != (void *)ENC) die("gpucc_ptr32: the address range of the pointer table is not free\n");
    *(const char **)ENC = gpucc_p32_enc;
    mprotect(e, PAGE, PROT_READ);
    hash_size = 1024; hash_tab = hash_new(hash_size);
}
#endif

static void count(struct area *a, size_t n) { a->used += n; if (a->used > a->peak) a->peak = a->used; }

static int commit(struct area *a, char *t) {        // memory up to t can be used
    if (t <= a->committed) return 1;
    const size_t have = (size_t)(a->committed - a->lo);
    size_t g = have / 8;
    if (g < (1u << 20)) g = 1u << 20;
    if (have >= 2 * HUGE && g < HUGE) g = HUGE;
    uintptr_t c = ((uintptr_t)t + g + HUGE - 1) & ~(uintptr_t)(HUGE - 1);
    if (have < HUGE) c = ((uintptr_t)t + g) & ~(uintptr_t)(PAGE - 1);
    if (c > (uintptr_t)a->end) c = (uintptr_t)a->end;
    if (mprotect(a->committed, c - (uintptr_t)a->committed, PROT_READ | PROT_WRITE)) return 0;
    uintptr_t h = (uintptr_t)a->lo + 2 * HUGE;
    if (h < (uintptr_t)a->committed) h = (uintptr_t)a->committed;
    if (h < c) madvise((void *)h, c - h, MADV_HUGEPAGE);
    a->committed = (char *)c;
    return 1;
}

// n pages; *fresh: they were never used, so they read as zero. Under the lock.
static char *pages_get(size_t n, int *fresh) {
    *fresh = 0;
    for (struct run **r = &runs; *r; r = &(*r)->next) {
        struct run *x = *r;
        if (x->n < n) continue;
        if (x->n == n) *r = x->next;
        else {
            struct run *y = (struct run *)((char *)x + n * PAGE);
            y->n = x->n - n; y->next = x->next; *r = y;
        }
        count(area_of(x), n);
        return (char *)x;
    }
    for (struct area *a = areas; a < areas + NAREA; a++) {
        if ((size_t)(a->end - a->top) / PAGE < n) continue;
        char *p = a->top;
        if (!commit(a, p + n * PAGE)) continue;
        a->top = p + n * PAGE; *fresh = 1; count(a, n);
        return p;
    }
    return 0;
}

static void pages_put(char *p, size_t n) {
    area_of(p)->used -= n;
    if (n >= 256) madvise(p, n * PAGE, MADV_DONTNEED);
    struct run *x = (struct run *)p, *prev = 0, *next = runs;
    while (next && next < x) { prev = next; next = next->next; }
    x->n = n; x->next = next;
    if (next && p + n * PAGE == (char *)next) { x->n += next->n; x->next = next->next; }
    if (prev && (char *)prev + prev->n * PAGE == p) { prev->n += x->n; prev->next = x->next; }
    else if (prev) prev->next = x;
    else runs = x;
}

// Classes: every 16 bytes up to 512, then four per power of two up to 32 KB.
static inline int cls(size_t n) {
    if (n <= 512) return (int)((n + 15) / 16) - 1;
    int b = 63 - __builtin_clzl(n - 1);
    return 32 + (b - 9) * 4 + (int)(((n - 1) >> (b - 2)) & 3);
}
static size_t csize(int c) {
    if (c < 32) return (size_t)(c + 1) * 16;
    return (size_t)(5 + (c - 32) % 4) << ((c - 32) / 4 + 7);
}
static unsigned batch_of(size_t s) { return s <= 64 ? 128 : s >= 4096 ? 2 : (unsigned)(8192 / s); }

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

static void give(int c, void *list) {               // a list to the shared store
    struct central *k = &central[c]; struct batch *b = list;
    take(&k->lk);
    b->more = k->store; __atomic_store_n(&k->store, b, __ATOMIC_RELAXED);
    drop(&k->lk);
}
static void tc_end(void *x) {                        // a thread ends
    (void)x;
    tc.known = 0;
    for (int c = 0; c < NCLS; c++) {
        if (tc.cur[c]) give(c, tc.cur[c]);
        if (tc.full[c]) give(c, tc.full[c]);
        tc.cur[c] = tc.full[c] = 0; tc.room[c] = 0;
        const size_t s = csize(c);
        void *l = 0;
        while ((size_t)(tc.lim[c] - tc.at[c]) >= s) { *(void **)tc.at[c] = l; l = tc.at[c]; tc.at[c] += s; }
        if (l) give(c, l);
        tc.at[c] = tc.lim[c] = 0;
    }
}

// No block in cur: the other list, a batch from the store, the thread's piece of a run, or a new piece.
static __attribute__((noinline)) void *small_slow(int c) {
    if (!tc.known && tc_key_ok) { tc.known = 1; pthread_setspecific(tc_key, &tc); }
    struct central *k = &central[c];
    const size_t s = csize(c);
    void *p = tc.full[c];
    tc.room[c] = (int)batch_of(s);
    if (p) tc.full[c] = 0;
    else if (__atomic_load_n(&k->store, __ATOMIC_RELAXED)) {
        take(&k->lk);
        struct batch *b = k->store;
        if (b) __atomic_store_n(&k->store, b->more, __ATOMIC_RELAXED);
        drop(&k->lk);
        p = b;
    }
    if (p) { tc.cur[c] = *(void **)p; tc.room[c] = 1; return p; }
    if ((size_t)(tc.lim[c] - tc.at[c]) < s) {
        size_t piece = s * batch_of(s);
        take(&k->lk);
        if ((size_t)(k->lim - k->at) < s) {
            size_t n = (s * 8 > 65536 ? s * 8 : 65536) / PAGE; int f;
            lock();
            if (!areas[0].lo) init();
            char *q = pages_get(n, &f);
            if (q) { uint32_t *i = info_of(area_of(q), q); for (size_t j = 0; j < n; j++) i[j] = (uint32_t)c + 1; }
            unlock();
            if (!q) { drop(&k->lk); errno = ENOMEM; return 0; }
            k->at = q; k->lim = q + n * PAGE;
        }
        size_t left = (size_t)(k->lim - k->at) / s * s;
        if (piece > left) piece = left;
        tc.at[c] = k->at; tc.lim[c] = k->at + piece; k->at += piece;
        drop(&k->lk);
    }
    p = tc.at[c]; tc.at[c] += s;
    return p;
}

static void *large(size_t n, size_t align, int *fresh) {   // align: pages
    char *p = 0;
    if (n < SIZE_MAX / 2) {
        const size_t k = (n + PAGE - 1) / PAGE;
        lock();
        if (!areas[0].lo) init();
        p = pages_get(k + align - 1, fresh);
        if (p) {
            const size_t head = align > 1 ? (size_t)(-((uintptr_t)p / PAGE) & (align - 1)) : 0, tail = align - 1 - head;
            if (head) pages_put(p, head);
            p += head * PAGE;
            if (tail) pages_put(p + k * PAGE, tail);
            *info_of(area_of(p), p) = LARGE | (uint32_t)k;
        }
        unlock();
    }
    if (!p) { p = high_get(align * PAGE, n); *fresh = 1; }
    if (!p) errno = ENOMEM;
    return p;
}

void *malloc(size_t n) {
    if (n <= SMALL) {
        const int c = n ? cls(n) : 0;
        void *p = tc.cur[c];
        if (p) { tc.cur[c] = *(void **)p; tc.room[c]++; return p; }
        return small_slow(c);
    }
    int f;
    return large(n, 1, &f);
}

static __attribute__((noinline)) void small_full(int c) {   // cur takes no more: it becomes the full one, which goes to the store
    if (!tc.known && tc_key_ok) { tc.known = 1; pthread_setspecific(tc_key, &tc); }
    if (tc.full[c]) give(c, tc.full[c]);
    tc.full[c] = tc.cur[c]; tc.cur[c] = 0; tc.room[c] = (int)batch_of(csize(c)) - 1;
}

void free(void *q) {
    char *p = q;
    if (!p) return;
    struct area *a = area_of(p);
    if (!a) {
        const int e = errno;
        if ((uintptr_t)p < 0x100000000ull) die("gpucc_ptr32: free() of an address that malloc() did not return\n");
        struct high *h = high_of(p);
        lock();
        *h->prev = h->next; if (h->next) h->next->prev = h->prev;
        high_used -= h->usable;
        unlock();
        munmap(h->map, h->len); errno = e;
        return;
    }
    const uint32_t i = *info_of(a, p);
    if (i & LARGE) {
        const int e = errno;
        lock(); pages_put(p, i & ~LARGE); unlock();
        errno = e;
        return;
    }
    const int c = (int)i - 1;
    if (__builtin_expect(--tc.room[c] < 0, 0)) small_full(c);
    *(void **)p = tc.cur[c]; tc.cur[c] = p;
}

size_t malloc_usable_size(void *q) {
    char *p = q;
    if (!p) return 0;
    const struct area *a = area_of(p);
    if (!a) return high_of(p)->usable;
    uint32_t i = *info_of(a, p);
    return (i & LARGE) ? (size_t)(i & ~LARGE) * PAGE : csize((int)i - 1);
}

void *calloc(size_t a, size_t b) {
    size_t n; int f = 0;
    if (__builtin_mul_overflow(a, b, &n)) { errno = ENOMEM; return 0; }
    void *p = n <= SMALL ? malloc(n) : large(n, 1, &f);
    if (p && !f) memset(p, 0, n);
    return p;
}

// A large block at the end of its area grows where it is.
static int grow(char *p, size_t n) {
    struct area *a = area_of(p);
    if (!a || n <= SMALL || n >= SIZE_MAX / 2) return 0;
    const size_t k = (n + PAGE - 1) / PAGE; int ok = 0;
    lock();
    uint32_t *i = info_of(a, p);
    const size_t have = *i & ~LARGE;
    if ((*i & LARGE) && p + have * PAGE == a->top && (size_t)(a->end - p) / PAGE >= k && commit(a, p + k * PAGE)) {
        a->top = p + k * PAGE; count(a, k - have); *i = LARGE | (uint32_t)k; ok = 1;
    }
    unlock();
    return ok;
}

void *realloc(void *p, size_t n) {
    if (!p) return malloc(n);
    if (!n) { free(p); return 0; }
    size_t have = malloc_usable_size(p);
    if ((n <= have && n >= have / 2) || (n > have && grow(p, n))) return p;
    void *q = malloc(n);
    if (!q) return 0;
    memcpy(q, p, n < have ? n : have);
    free(p);
    return q;
}

static void *aligned(size_t a, size_t n) {
    int f;
    if (a <= 16) return malloc(n);
    if (a > PAGE) return large(n ? n : 1, a / PAGE, &f);
    if (n < a) n = a;
    if (n > SMALL) return large(n, 1, &f);
    size_t s = 32;                              // a power of two is a class, aligned to itself up to a page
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
    for (const struct high *h = highs; h; h = h->next)
        if (p >= (uintptr_t)h + PAGE && p <= (uintptr_t)h + PAGE + h->usable)
            return "the memory 32-bit pointers can reach (" REACH ") is full. Way out: -fptr32 (33.5 GB) or -fno-ptr32";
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
    mb("gpucc_ptr32: peak in the low area ", areas[0].peak * PAGE);
    mb(" of ", (uint64_t)(areas[0].end - areas[0].lo));
#if NAREA > 1
    mb(", in the overflow area ", areas[1].peak * PAGE);
    mb(" of ", (uint64_t)(areas[1].end - areas[1].lo));
#endif
#if NAREA > 1
    mb(", past it ", areas[2].peak * PAGE);
#endif
    mb(", elsewhere ", high_peak);
#if NAREA > 1
    say("; numbered pointers "); hex(tab_n);
#endif
    say("\n");
}
static void both_lock(void) {                        // fork: in the order in which they nest
    for (int c = 0; c < NCLS; c++) take(&central[c].lk);
    lock();
#if NAREA > 1
    take(&tab_lk);
#endif
}
static void both_unlock(void) {
#if NAREA > 1
    drop(&tab_lk);
#endif
    unlock();
    for (int c = 0; c < NCLS; c++) drop(&central[c].lk);
}
__attribute__((constructor(101))) static void start(void) {
    lock(); if (!areas[0].lo) init(); unlock();          // before any code of the program can store a pointer
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = on_ill;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGILL, &sa, &old_ill);
    tc_key_ok = pthread_key_create(&tc_key, tc_end) == 0;
    pthread_atfork(both_lock, both_unlock, both_unlock);
    const char *e = getenv("GPUCC_PTR32_STATS");
    if (e && *e && *e != '0') atexit(stats);
}
