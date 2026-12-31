/* Experimental runtime: hand a call to another idle core, take it back if nobody started it.
   Nothing here is used by the compiler. See docs/idle-cores.md. */
#ifndef IH_RT_H
#define IH_RT_H
typedef void ih_fn(void *);
extern int ih_n;                      /* helper threads running; 0 = plain program */
void ih_init(void);                   /* IH_HELPERS=n, IH_CPUS=main,h1,h2,h3 (or IH_AUTO=1), IH_SPIN=us */
int  ih_fork(ih_fn *f, void *a);      /* -1: no helper free, the caller does the work itself */
int  ih_join(int slot);               /* 1: the helper has done it. 0: taken back untouched, the caller must do it */
void ih_for(int n, void (*f)(void *, int), void *ctx);   /* items claimed one by one, the caller takes part */
int  ih_tid(void);                    /* 0 = main thread, 1.. = helpers */
long ih_claim(long *next, long at_least);           /* next item, skipping what the main thread has passed */
long ih_claim_by(long *next, long at_least, long n);
void ih_pause(void);
void ih_mark(const char *name);       /* prints the seconds since the previous mark on stderr */
/* call f(a) on a helper around the statement `here`; run it here if the helper did not take it */
#define IH_PAIR(f, a, here) do { int s_ = ih_fork((ih_fn *)(f), (a)); here; if (s_ < 0 || !ih_join(s_)) (f)(a); } while (0)
/* long progress counter shared with a read-ahead helper; plain moves on x86 */
#ifdef IH_VOLATILE                    /* gpucc has no __atomic builtins for this */
#define IH_PUB(v, x) (*(volatile long *)&(v) = (x))
#define IH_GET(v) (*(volatile long *)&(v))
#else
#define IH_PUB(v, x) __atomic_store_n(&(v), (x), __ATOMIC_RELAXED)
#define IH_GET(v) __atomic_load_n(&(v), __ATOMIC_RELAXED)
#endif
#endif
