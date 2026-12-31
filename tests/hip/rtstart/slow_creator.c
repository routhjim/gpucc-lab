/* Test aid for tests/hip/rtstart/run.sh (docs/amd-toolchain.md, "A start-up race in the HSA runtime").
 * Loaded with LD_PRELOAD: whoever creates a thread sleeps right after pthread_create returns, so the
 * new thread always runs before its creator continues. SLOW_CREATOR_MS sets the sleep (default 10). */
#define _GNU_SOURCE
#include <pthread.h>
#include <dlfcn.h>
#include <stdlib.h>
#include <unistd.h>

int pthread_create(pthread_t* t, const pthread_attr_t* attr, void* (*fn)(void*), void* arg) {
    static int (*real)(pthread_t*, const pthread_attr_t*, void* (*)(void*), void*);
    if (!real) real = (int (*)(pthread_t*, const pthread_attr_t*, void* (*)(void*), void*))dlsym(RTLD_NEXT, "pthread_create");
    const int r = real(t, attr, fn, arg);
    const char* ms = getenv("SLOW_CREATOR_MS");
    usleep((useconds_t)(ms ? atoi(ms) : 10) * 1000u);
    return r;
}
