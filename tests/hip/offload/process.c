/* What a program can see of the GPU apart from the results: errno, the signal mask, the environment,
 * inherited files, signals, threads, a child after fork. Prints the same lines on every path. */
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>
enum { N = 200 };
static double A[N][N], B[N][N];
extern char** environ;
static void mul(double (*c)[N]) { for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) for (int k = 0; k < N; k++) c[i][j] += A[i][k] * B[k][j]; }
static unsigned long long hash(const void* p, size_t n) {
    unsigned long long h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) { h ^= ((const unsigned char*)p)[i]; h *= 1099511628211ull; }
    return h;
}
static pthread_t main_thread;
static volatile int ticks, elsewhere;
static void tick(int sig) { (void)sig; ticks++; if (!pthread_equal(pthread_self(), main_thread)) elsewhere++; }
static void* worker(void* p) { double (*c)[N] = p; for (int r = 0; r < 5; r++) mul(c); return NULL; }
static void bye(void) { printf("atexit in the parent or the child\n"); fflush(stdout); }

int main(void) {
    static double C[N][N], T[4][N][N];
    main_thread = pthread_self();
    for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) { A[i][j] = (i * 37 + j) % 101 * 0.01; B[i][j] = (i + j * 53) % 97 * 0.03; }
    int nenv = 0, nenv2 = 0;
    for (char** e = environ; *e; e++) nenv++;
    static sigset_t a, b;
    sigprocmask(SIG_SETMASK, NULL, &a);
    signal(SIGALRM, tick);
    struct itimerval it = { { 0, 2000 }, { 0, 2000 } }, off = { { 0, 0 }, { 0, 0 } };
    setitimer(ITIMER_REAL, &it, NULL);
    errno = 77;
    for (int r = 0; r < 60; r++) mul(C);
    int e = errno;
    setitimer(ITIMER_REAL, &off, NULL);
    sigprocmask(SIG_SETMASK, NULL, &b);
    for (char** q = environ; *q; q++) nenv2++;
    int leaked = 0;
    for (int fd = 3; fd < 1024; fd++) { int fl = fcntl(fd, F_GETFD); if (fl != -1 && !(fl & FD_CLOEXEC)) leaked++; }
    printf("errno %d, environment %s, signal mask %s, files a child would inherit %d, signals on other threads %d\n", e, nenv == nenv2 ? "same" : "changed",
           !memcmp(&a, &b, 8) ? "same" : "changed", leaked, elsewhere);
    printf("result %016llx\n", hash(C, sizeof C));
    pthread_t t[4];
    for (int i = 0; i < 4; i++) pthread_create(&t[i], NULL, worker, T[i]);
    for (int i = 0; i < 4; i++) { pthread_join(t[i], NULL); printf("thread %016llx\n", hash(T[i], sizeof T[i])); }
    atexit(bye);
    fflush(stdout);
    pid_t p = fork();
    if (p == 0) { mul(C); printf("child %016llx\n", hash(C, sizeof C)); exit(5); }
    int st;
    waitpid(p, &st, 0);
    mul(C);
    printf("child exit %d, parent %016llx\n", WIFEXITED(st) ? WEXITSTATUS(st) : -1, hash(C, sizeof C));
    return 0;
}
