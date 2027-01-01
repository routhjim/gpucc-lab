#ifndef _GPUCC_MM_MALLOC_H
#define _GPUCC_MM_MALLOC_H
#include <stdlib.h>
#include <errno.h>

extern int posix_memalign(void **, size_t, size_t);

static __inline__ void *_mm_malloc(size_t __n, size_t __al) {
    void *__p;
    if (__al < sizeof(void *)) __al = sizeof(void *);
    return posix_memalign(&__p, __al, __n) == 0 ? __p : (void *)0;
}
#define _mm_free(p) free(p)

#endif
