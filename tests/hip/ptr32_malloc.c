// The allocator of runtime/gpucc_ptr32.c under load: every function, sizes from 0 to megabytes, blocks freed by other threads,
// threads that come and go, fork while others allocate. Each block carries a pattern that must survive.
// gcc -O2 tests/hip/ptr32_malloc.c libgpucc_ptr32_34g.a -lpthread
#include <malloc.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>
#define SLOTS 4096
struct slot { pthread_mutex_t m; unsigned char *p; size_t n; unsigned char v; };
static struct slot shared[SLOTS];
static int bad;
#define BAD(...) do { printf(__VA_ARGS__); __atomic_store_n(&bad, 1, __ATOMIC_RELAXED); } while (0)
static unsigned rnd(unsigned *s) { *s = *s * 1103515245u + 12345u; return *s >> 8; }
static size_t size(unsigned *s) { unsigned k = rnd(s) % 100; return k < 70 ? rnd(s) % 200 : k < 90 ? rnd(s) % 5000 : k < 99 ? rnd(s) % 70000 : rnd(s) % 900000; }
static void check(const unsigned char *p, size_t n, unsigned char v) { size_t i; for (i = 0; i < n; i += i < 64 || i + 80 > n ? 1 : 61) if (p[i] != v) { BAD("byte %zu of %zu changed\n", i, n); return; } }
static unsigned char *get(unsigned *s, size_t n) {
    unsigned char *p; unsigned k = rnd(s) % 8;
    if (k == 0) { p = calloc(n ? n : 1, 1); for (size_t i = 0; p && i < n; i++) if (p[i]) { BAD("calloc: not zero\n"); break; } }
    else if (k == 1) { size_t a = (size_t)16 << rnd(s) % 12; void *q = 0; if (posix_memalign(&q, a, n) || (unsigned long)q % a) BAD("alignment %zu\n", a); p = q; }
    else if (k == 2) { p = malloc(n / 2 + 1); memset(p, 0x5a, n / 2 + 1); p = realloc(p, n + 1); check(p, n / 2 + 1 < n + 1 ? n / 2 + 1 : n + 1, 0x5a); }
    else p = malloc(n);
    if (!p || (unsigned long)p % 16 || malloc_usable_size(p) < n) BAD("block %p for %zu\n", (void *)p, n);
    return p;
}
static void *work(void *arg) {
    unsigned s = (unsigned)(unsigned long)arg * 7919u + 1u; int i;
    for (i = 0; i < 60000; i++) {
        struct slot *k = &shared[rnd(&s) % SLOTS]; size_t n = size(&s); unsigned char v = (unsigned char)rnd(&s), ov; unsigned char *p = get(&s, n), *o; size_t on;
        memset(p, v, n);
        pthread_mutex_lock(&k->m); o = k->p; on = k->n; ov = k->v; k->p = p; k->n = n; k->v = v; pthread_mutex_unlock(&k->m);
        if (o) { check(o, on, ov); free(o); }
        if (i % 20000 == 7777) { pid_t c = fork(); if (!c) { void *q[300]; int j; for (j = 0; j < 300; j++) q[j] = malloc(j * 40); for (j = 0; j < 300; j++) free(q[j]); _exit(0); } int st = 1; if (c < 0 || waitpid(c, &st, 0) != c || st) BAD("fork: %d\n", st); }
    }
    return 0;
}
int main(void) {
    int r, i;
    for (i = 0; i < SLOTS; i++) pthread_mutex_init(&shared[i].m, 0);
    for (r = 0; r < 3; r++) { pthread_t t[6]; for (i = 0; i < 6; i++) pthread_create(&t[i], 0, work, (void *)(long)(r * 6 + i)); for (i = 0; i < 6; i++) pthread_join(t[i], 0); }
    for (i = 0; i < SLOTS; i++) if (shared[i].p) { check(shared[i].p, shared[i].n, shared[i].v); free(shared[i].p); }
    { unsigned char *p = malloc(100000); size_t n; for (n = 100000; n < 60000000; n = n * 3 / 2) { memset(p, 1, n); p = realloc(p, n * 3 / 2); check(p, n, 1); } free(p); }
    { char *p = malloc(10); if (malloc(((size_t)-1) / 2 + 9) || calloc((size_t)1 << 40, (size_t)1 << 40)) BAD("impossible request met\n"); free(0); free(p); }
    if (!bad) puts("malloc ok");
    return bad;
}
