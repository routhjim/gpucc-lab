/* -fidle-cores: look-alikes that must stay as they are. Each function r_* is called twice side by side; run.sh wants the reason
   behind "WANT" in the report for it, no "at the same time" anywhere, and the object equal to one compiled without the flag. */
#include <errno.h>
#include <math.h>
#include <setjmp.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
typedef struct node { struct node *l, *r; int v; } node;
typedef volatile int vint; struct dev { vint reg; int x; }; typedef struct { struct dev d; } board;
int g_count; extern int ext_fn(int); int (*fp)(int); jmp_buf jb; _Atomic int g_atomic; volatile int g_vol; const int limit = 20;

static int r_global(node *t) { if (!t) return 0; g_count++; return r_global(t->l) + r_global(t->r); }                 /* WANT r_global: writes the global `g_count++` */
static int r_store(node *t) { if (!t) return 0; t->v = 1; return r_store(t->l) + r_store(t->r); }                     /* WANT r_store: writes through a pointer: `t->v = 1` */
static int r_param(int *a, int n) { int s = 0; for (int i = 0; i < n; i++) { a[i] += i; s += a[i]; } return s; }      /* WANT r_param: writes through a pointer: `a[i] += i` */
static int r_addr(node *t) { int x = 0, *p = &x; if (!t) return *p; return r_addr(t->l) + r_addr(t->r); }             /* WANT r_addr: takes the address of a local variable */
static int r_decay(int n) { int a[4] = { 1, 2 }; int *p = a; while (n--) a[n & 3] += p[1]; return a[0]; }             /* WANT r_decay: the address of the local array `a` is used */
static int r_print(node *t) { if (!t) return 0; if (t->v == 12345) puts("x"); return r_print(t->l) + r_print(t->r); } /* WANT r_print: calls puts, which is not defined in this file */
static int r_malloc(int n) { void *p = malloc(8); int r = p != 0; while (n--) r += n; return r; }                     /* WANT r_malloc: calls malloc */
static int r_exit(node *t) { if (!t) return 0; if (t->v < -99999) exit(3); return r_exit(t->l) + r_exit(t->r); }      /* WANT r_exit: calls exit */
static int r_jump(node *t) { if (!t) return 0; if (t->v < -99999) longjmp(jb, 1); return r_jump(t->l) + r_jump(t->r); } /* WANT r_jump: calls longjmp */
static int r_ext(int n) { int s = 0; while (n--) s += ext_fn(n); return s; }                                          /* WANT r_ext: calls ext_fn */
static int r_ptr(int n) { int s = 0; while (n--) s += fp(n); return s; }                                              /* WANT r_ptr: calls fp, which is not defined in this file */
static int r_ptr2(int (*f)(int), int n) { int s = 0; while (n--) s += f(n); return s; }                               /* WANT r_ptr2: a parameter this pass does not handle */
static int r_volatile(int n) { int s = 0; while (n--) s += g_vol; return s; }                                         /* WANT r_volatile: uses `g_vol`, which is declared volatile */
static int r_member(struct dev *d, int n) { int s = 0; while (n--) s += d->reg; return s; }                           /* WANT r_member: uses `dev`, which is declared volatile */
static int r_copy(board *b, int n) { int s = 0; while (n--) { board c = *b; s += c.d.x; } return s; }                 /* WANT r_copy: uses `board`, which is declared volatile */
static int r_atomic(int n) { int s = 0; while (n--) s += g_atomic; return s; }                                        /* WANT r_atomic: uses `g_atomic`, which is declared volatile, atomic */
static int r_static(int n) { static int k; while (n--) k += n; return k; }                                            /* WANT r_static: a static local variable */
static int r_errno(int n) { int s = 0; while (n--) s += errno; return s; }                                            /* WANT r_errno: calls __errno_location */
static int r_asm(int n) { int s = 0; while (n--) { __asm__ volatile("nop"); s += n; } return s; }                     /* WANT r_asm: inline assembly */
static int r_rand(int n) { int s = 0; while (n--) s += rand(); return s; }                                            /* WANT r_rand: calls rand */
static int r_clock(int n) { int s = 0; while (n--) s += (int)clock(); return s; }                                     /* WANT r_clock: calls clock */
static int r_varg(int n, ...) { va_list a; int s = 0; va_start(a, n); while (n--) s += va_arg(a, int); va_end(a); return s; } /* WANT r_varg: a variable number of arguments */
static int r_memcpy(int n) { char b[16]; int s = 0; while (n--) { memcpy(b, "abc", 4); s += b[n & 3]; } return s; }   /* WANT r_memcpy: calls memcpy */
static int r_old(n) int n; { int s = 0; while (n--) s += n; return s; }                                               /* WANT r_old: an old-style definition */
static int r_stexpr(int n) { int s = 0; while (n--) s += ({ int q = n; q * 2; }); return s; }                         /* WANT r_stexpr: a statement expression */
static int r_vla(int n) { int s = 0; for (int i = 1; i < n; i++) { int a[i]; a[0] = i; s += a[0]; } return s; }       /* WANT r_vla: an array of variable length */
static int r_via(node *t) { int s = 0; for (; t; t = t->l) s += r_global(t); return s; }                              /* WANT r_via: calls r_global, which is not proven */
__attribute__((weak)) int r_weak(int n) { int s = 0; while (n--) s += n; return s; }                                  /* WANT r_weak: attribute weak */
static int r_ptrvol(const volatile int *p, int n) { int s = 0; while (n--) s += p[n]; return s; }                     /* WANT r_ptrvol: a parameter this pass does not handle */
static int r_nested(node *t) { int s = 0; for (; t; t = t->l) { struct { int a[2]; } u = { { 1, 2 } }; s += u.a[1]; } return s; } /* WANT r_nested: a type defined inside the function */
static int small(int a) { return a * 3 + 1; }                                                                        /* WANT small not taken: too small */
/* fine by itself, but the calls depend on each other or are not both certain */
static int ok(int n) { int s = 0; while (n--) s += n ^ s; return s; }

int calls(node *t, int *a, struct dev *d, board *b)
{
    int s = 0, x, y;
    s += r_global(t) + r_global(t); s += r_store(t) + r_store(t); s += r_param(a, 4) + r_param(a, 4); s += r_addr(t) + r_addr(t); s += r_decay(3) + r_decay(4); s += r_print(t) + r_print(t);
    s += r_malloc(1) + r_malloc(2); s += r_exit(t) + r_exit(t); s += r_jump(t) + r_jump(t); s += r_ext(1) + r_ext(2); s += r_ptr(1) + r_ptr(2); s += r_ptr2(fp, 1) + r_ptr2(fp, 2);
    s += r_volatile(1) + r_volatile(2); s += r_member(d, 1) + r_member(d, 2); s += r_copy(b, 1) + r_copy(b, 2); s += r_atomic(1) + r_atomic(2); s += r_static(1) + r_static(2); s += r_errno(1) + r_errno(2);
    s += r_asm(1) + r_asm(2); s += r_rand(1) + r_rand(2); s += r_clock(1) + r_clock(2); s += r_varg(1, 2) + r_varg(1, 3); s += r_memcpy(1) + r_memcpy(2); s += r_old(1) + r_old(2);
    s += r_stexpr(1) + r_stexpr(2); s += r_vla(1) + r_vla(2); s += r_via(t) + r_via(t); s += r_weak(1) + r_weak(2); s += r_ptrvol(a, 1) + r_ptrvol(a, 2); s += r_nested(t) + r_nested(t); s += small(1) + small(2);
    { x = ok(s); y = ok(x); s += x + y; }                 /* the second needs the first */
    { x = ok(s); s += x; y = ok(s); s ^= y; }             /* through another variable */
    { x = ok(ok(s & 7)); s += x; }                        /* one inside the other */
    { s += ok(3) && ok(4); } { s += ok(5) ? ok(6) : ok(7); } { s += (s & 1) ? ok(6) : ok(7); }   /* the second may not happen */
    { x = ok(8); a[1] = x; y = ok(9); s += x + y; }       /* a store between them */
    { x = ok(10); if (x) s++; y = ok(11); s += y; }       /* a branch between them */
    { x = ok(12); g_count = 5; y = ok(13); s += x + y; }  /* a global between them */
    { x = ok(12); small(3); g_vol; y = ok(13); s += x; }  /* a volatile read between them */
    { x = ok(1); other: y = ok(2); if (y < 0) goto other; s += x; }   /* a label between them */
    { g_vol = ok(1); g_atomic = ok(2); }                  /* results that go to memory */
    { int q = ok(1); { int q2 = q; s += q2; } }
    { int z = 1, *pz = &z; z = ok(14); *pz += 1; s += z; x = ok(15); s += x; }
    { volatile int v; v = ok(16); x = ok(17); s += v + x; }
    return s;
}
int main(void) { return 0; }
