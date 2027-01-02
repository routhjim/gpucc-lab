// What the steps of a unit see (measure.py): arrays with or without checks, ADD/MIN/MAX, and the names C code expects. One text for the CPU and the GPU.
#pragma once
#include <math.h>
#include <limits.h>
#include <float.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __HIP__
#include <hip/hip_runtime.h>
#define HD __host__ __device__
#else
#define HD
#endif
#define restrict __restrict
#define _Bool bool
enum { GD_MAX = 40 };
struct Ctx { void* p[GD_MAX]; long c[GD_MAX]; long fuel; int* err; };
extern "C" {                                                    // unit.c (the C side) and check.cpp
int gd_arrays(void); long gd_rounds(long n); void gd_sizes(long n, long* count, long* size, long* align, int* kind);
void gd_fill(long n, unsigned long seed, void** p); void gd_call(long n, void** p); void gd_finish(long n, void** p); unsigned long gd_hash(long n, void** p, int which); const char* gd_name(int);
void gd_tick(void); void gd_die(const char*); void gd_note_atomic(void*, long);
}
// an index outside: the CPU ends with a message; the GPU reads element 0, sets a flag and the run does not count
HD inline void gd_bad(int* err) {
#ifdef __HIP_DEVICE_COMPILE__
    *err = 1;
#else
    (void)err; gd_die("index outside an array");
#endif
}
template <class T> struct Pc {
    T* p; long c; int* err;
    HD T& operator[](long i) const { if ((unsigned long)i >= (unsigned long)c) { gd_bad(err); return p[0]; } return p[i]; }
    HD T& operator*() const { return p[0]; }
    HD T* operator->() const { return p; }
};
#ifdef GD_CHECK
#define GD_NOTE(a) gd_note_atomic((void*)(a), sizeof *(a))
#define GD_ATTR __attribute__((no_sanitize("thread", "undefined"), noinline))
#else
#define GD_NOTE(a)
#define GD_ATTR
#endif
template <class T, class V> HD GD_ATTR void gd_add(T* a, V v) {
#ifdef __HIP_DEVICE_COMPILE__
    __atomic_fetch_add(a, (T)v, __ATOMIC_RELAXED);
#else
    GD_NOTE(a); *a = (T)(*a + (T)v);
#endif
}
template <class T, class V> HD GD_ATTR void gd_min(T* a, V v) {
#ifdef __HIP_DEVICE_COMPILE__
    T o = *(volatile T*)a; while ((T)v < o && !__atomic_compare_exchange_n(a, &o, (T)v, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
#else
    GD_NOTE(a); if ((T)v < *a) *a = (T)v;
#endif
}
template <class T, class V> HD GD_ATTR void gd_max(T* a, V v) {
#ifdef __HIP_DEVICE_COMPILE__
    T o = *(volatile T*)a; while ((T)v > o && !__atomic_compare_exchange_n(a, &o, (T)v, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
#else
    GD_NOTE(a); if ((T)v > *a) *a = (T)v;
#endif
}
