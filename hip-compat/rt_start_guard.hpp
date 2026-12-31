// Guard against a start-up race in the ROCm 7.10 HSA runtime (libhsa-runtime64.so.1.18.0).
// See docs/amd-toolchain.md, "A start-up race in the HSA runtime".
//
// While the runtime initialises (inside the first HIP call of the process) it builds two "async
// events" control blocks. The constructor of such a block starts the thread that serves it BEFORE it
// has built the block's list of signals and put the thread's own wake-up signal on it. A thread that
// gets to its first look at the list before its creator has filled it either
//   - finds a list of length zero and waits on it for ever: the length is read once, into a register,
//     and the wait polls in user mode. This is the thread that grows a queue's scratch memory, so the
//     first kernel that needs a stack never starts and the compile hangs with two busy threads; or
//   - (the thread that watches for GPU exceptions) reads through the list's null data pointer and
//     the process dies with SIGSEGV inside libhsa-runtime64.
// Both happened about once in a few hundred compiles on an idle machine, more often on a busy one.
//
// The guard: gpucc defines pthread_create. A thread created by a thread that is inside the runtime's
// initialisation (GpuccRtStart, around the first HIP call) starts with a wait for that call to return.
// By then every constructor has finished. Nothing in the initialisation waits for the threads it
// starts, so this costs no time. The wait gives up after two seconds, in case a later runtime does.
#pragma once
#include <pthread.h>
#include <dlfcn.h>
#include <time.h>

namespace gpucc_rt_guard {
struct State {
    pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t cv = PTHREAD_COND_INITIALIZER;
    bool started = false;   // the first HIP call of the process has returned
};
inline State& state() { static State s; return s; }
inline bool& in_start() { static thread_local bool v = false; return v; }
struct Held { void* (*fn)(void*); void* arg; };
inline void* held_thread(void* p) {
    const Held h = *(Held*)p;
    delete (Held*)p;
    State& s = state();
    timespec until;
    clock_gettime(CLOCK_REALTIME, &until);
    until.tv_sec += 2;
    pthread_mutex_lock(&s.mu);
    while (!s.started && pthread_cond_timedwait(&s.cv, &s.mu, &until) == 0) {}
    pthread_mutex_unlock(&s.mu);
    return h.fn(h.arg);
}
}   // namespace gpucc_rt_guard

// Put one of these around every call that may be the first HIP call of the process.
struct GpuccRtStart {
    GpuccRtStart() { gpucc_rt_guard::in_start() = true; }
    ~GpuccRtStart() {
        gpucc_rt_guard::in_start() = false;
        gpucc_rt_guard::State& s = gpucc_rt_guard::state();
        pthread_mutex_lock(&s.mu);
        s.started = true;
        pthread_cond_broadcast(&s.cv);
        pthread_mutex_unlock(&s.mu);
    }
};

// Found before libc's by every object of the process (build-hip.sh exports it from the executable).
extern "C" int pthread_create(pthread_t* t, const pthread_attr_t* attr, void* (*fn)(void*), void* arg) {
    typedef int (*create_fn)(pthread_t*, const pthread_attr_t*, void* (*)(void*), void*);
    static const create_fn real = (create_fn)dlsym(RTLD_NEXT, "pthread_create");
    if (!gpucc_rt_guard::in_start()) return real(t, attr, fn, arg);
    gpucc_rt_guard::Held* h = new gpucc_rt_guard::Held{fn, arg};
    const int r = real(t, attr, gpucc_rt_guard::held_thread, h);
    if (r != 0) delete h;
    return r;
}
