/* Which calls are long enough to be handed to another core? Link a program built with -finstrument-functions
   to this file: for each (callee, call site) it writes the number of calls, the inclusive time and the time of
   the calls that took 1 us or longer, to $CALLS_OUT. Time spent in here is taken out. Single thread only. */
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <x86intrin.h>
#define NO __attribute__((no_instrument_function))
typedef struct { void *fn, *site; uint64_t n, t, nl, tl, tmin2; } rec;
enum { HN = 1 << 16, DEPTH = 1 << 16 };
static rec H[HN]; static struct { uint64_t t0, ovh; int r; } st[DEPTH]; static int sp; static uint64_t ovh, start, cyc_us;
static NO int find(void *f, void *s) { uint64_t h = ((uintptr_t)f * 31 + (uintptr_t)s) * 0x9E3779B97F4A7C15ull >> 48; while (H[h].fn && (H[h].fn != f || H[h].site != s)) h = (h + 1) & (HN - 1); H[h].fn = f; H[h].site = s; return h; }
extern char __executable_start;
static NO __attribute__((destructor)) void dump(void)
{
    char *o = getenv("CALLS_OUT"); FILE *f = o ? fopen(o, "a") : stderr; uint64_t tot = __rdtsc() - start - ovh;   /* what remains of the hooks makes short functions look longer: the lists err on the long side */ if (!f) return;
    fprintf(f, "total %lu\n", tot);
    for (int i = 0; i < HN; i++) if (H[i].tl) fprintf(f, "%lx %lx %lu %lu %lu %lu\n", (char *)H[i].fn - &__executable_start, (char *)H[i].site - &__executable_start - 1, H[i].n, H[i].t, H[i].nl, H[i].tl);
    fclose(f);
}
static NO __attribute__((constructor)) void init(void) { start = __rdtsc(); cyc_us = 2500; }   /* TSC ticks per us on this machine */
NO void __cyg_profile_func_enter(void *f, void *s)
{
    uint64_t a = __rdtsc(); if (sp >= DEPTH) { sp++; return; }
    st[sp].r = find(f, s); st[sp].ovh = ovh; st[sp].t0 = a; sp++; uint64_t b = __rdtsc(); ovh += b - a;
}
NO void __cyg_profile_func_exit(void *f, void *s)
{
    uint64_t a = __rdtsc(); if (--sp >= DEPTH) return; if (sp < 0) { sp = 0; return; }
    uint64_t d = a - st[sp].t0 - (ovh - st[sp].ovh); if ((int64_t)d < 0) d = 0; rec *r = &H[st[sp].r]; r->n++; r->t += d; if (d >= cyc_us) { r->nl++; r->tl += d; } uint64_t b = __rdtsc(); ovh += b - a;
}
