// Globals in registers (GPUCC_GLOBSLOT) beside everything that looks at memory from outside the straight flow: signal handlers, setjmp / longjmp,
// atomics and fences, other threads, asm, calls through pointers, exit handlers. Prints the same with every compiler.
#include <stdio.h>
#include <stdlib.h>
#include <signal.h>
#include <setjmp.h>
#include <pthread.h>
#define NI __attribute__((noinline))
int g, h, k; unsigned short us; static int sg, sh; long acc; volatile sig_atomic_t vs, seen; volatile int vg; jmp_buf jb; static jmp_buf sjb;
static void on(int s) { seen = vs * 10 + vg; vg = vg + 1; signal(s, on); }
NI int sig(int n) { int i, r = 0; for (i = 0; i < n; i++) { vs = i; if (i & 1) vg = i * 2; raise(SIGUSR1); r = r * 7 + seen + vg; g = i; if (i & 2) g = g + vg; } return r + g; }
NI void thrower(int x) { h += g * 3; if (x & 1) longjmp(jb, x); }
NI int jump(int n) { volatile int i = 0; g = 1; h = 0; int c = setjmp(jb); if (c) { h = h * 5 + g + c; g = g + 2; }
    while (i < n) { i++; g = i; if (i % 3) g = g * 2 + h; thrower(i); g = 7; if (h & 1) g = h; } return g * 1000 + h; }
NI int jump2(int n) { volatile int round = 0; sg = n; if (setjmp(sjb)) { round++; } sg = sg + 1; if (round < 4) { if (round & 1) sg = sg * 3; longjmp(sjb, 1); } sg += 5; return sg; }
int ready, data, more, back;
NI void *reader(void *p) { int i, *s = p; for (i = 1; i <= 2000; i++) { while (__atomic_load_n(&ready, __ATOMIC_ACQUIRE) != i) ; *s = *s * 31 + data * 3 + more; data = -1; __atomic_store_n(&back, i, __ATOMIC_RELEASE); } return 0; }
NI int writer(int n) { int i, r = 0; for (i = 1; i <= n; i++) { data = i; if (i & 1) data = i * 5; more = data; if (i & 4) more = more + 1;
    __atomic_store_n(&ready, i, __ATOMIC_RELEASE); while (__atomic_load_n(&back, __ATOMIC_ACQUIRE) != i) ; r += data; data = 0; more = 0; } return r; }
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER; int shared, other;
NI void *adder(void *p) { int i, w = *(int *)p; for (i = 0; i < 20000; i++) { pthread_mutex_lock(&m); shared = shared + 1; if (i & w) shared = shared + 2; other = shared; pthread_mutex_unlock(&m); } return 0; }
// only reads unless the condition holds: another thread may own the object, so no store may appear
int owned = 3; NI int onlyread(int n) { int i, r = 0; for (i = 0; i < n; i++) { r += owned; if (r < 0) owned = r; } return r; }
NI int fence(int n) { int r = 0; for (int i = 0; i < n; i++) { k = i; __atomic_thread_fence(__ATOMIC_SEQ_CST); if (i & 1) k = k + 3; r += __atomic_fetch_add(&k, 2, __ATOMIC_SEQ_CST); r += k; k = 9; r ^= __sync_add_and_fetch(&k, 1); if (r & 1) k = r; r += __sync_lock_test_and_set(&k, 5) + k; } return r; }
NI int asmm(int n) { int r = 0; for (int i = 0; i < n; i++) { g = i; if (i & 1) g = g * 3; __asm__ volatile("addl $5, %0" : "+m"(g)); r += g; g = r; __asm__ volatile("" ::: "memory"); if (i & 2) h = g; r += h; } return r; }
static void bump(void) { g += 11; } static void nothing(void) { } void (*fp[2])(void) = {bump, nothing};
NI int ptrcall(int n) { int r = 0; for (int i = 0; i < n; i++) { g = i; if (i & 1) g += 2; fp[i & 1](); r = r * 3 + g; g = 100; } return r; }
NI int early(int n) { g = 1; if (n > 3) { g = 2; return g + h; } us = us + 1; if (us & 1) { us = us + 65535; } g = us; return g; }
NI int spin(int n) { g = 42; if (n) { g = 43; vs = 0; while (!vs) { vs = 1; } } return g; }
static void bye(void) { printf("at exit: %d %d\n", g, h); fflush(stdout); }
NI void leave(int n) { g = 5; if (n) { g = g + n; h = g * 2; exit(0); } g = 6; h = 7; }
int main(void) {
    signal(SIGUSR1, on); atexit(bye); printf("sig %d\n", sig(20)); int j = jump(30); printf("jump %d %d\n", j, g); j = jump2(3); printf("jump2 %d %d\n", j, sg);
    int s = 0, one = 1, two = 2; pthread_t a, b; pthread_create(&a, 0, reader, &s); int w = writer(2000); pthread_join(a, 0); printf("pass %u %d\n", (unsigned)s, w);
    pthread_create(&a, 0, adder, &one); pthread_create(&b, 0, adder, &two); pthread_join(a, 0); pthread_join(b, 0); printf("lock %d %d\n", shared, other);
    printf("read %d\n", onlyread(1000)); j = fence(50); printf("fence %d %d\n", j, k); j = asmm(20); printf("asm %d %d %d\n", j, g, h); printf("call %d\n", ptrcall(12));
    int e = 0; for (int i = 0; i < 8; i++) e = e * 3 + early(i) + us; printf("early %d %d\n", e, us); printf("spin %d\n", spin(1)); leave(w & 15 | 1); return 1; }
