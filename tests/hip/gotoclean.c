// goto runs the cleanup functions of the blocks it leaves: those of every variable in whose region - from its declaration to the end
// of its block - the label does not stand, the innermost first. Compared with gcc.
#include <stdio.h>
#define C(f) __attribute__((cleanup(f)))
static int depth; static void fin(int *p) { printf("fin%d ", *p); } static void unlock(int **p) { if (*p) { --**p; printf("unlock%d ", **p); } }
typedef struct { int *l; } guard_t; static guard_t lock(int *l) { ++*l; return (guard_t){ l }; } static void gfin(guard_t *g) { if (g->l) { --*g->l; printf("g%d ", *g->l); } }
#define guard(l) guard_t C(gfin) __attribute__((unused)) g_ = lock(l)
#define scoped(l) for (guard_t s_ C(gfin) = lock(l), *once = &s_; once; once = 0)
static int fwd(int a) { { int x C(fin) = 1; if (a == 1) goto out; puts("no"); } puts("mid"); out: puts("o"); return 0; }
static int nest(int a) { int k C(fin) = 9; { int x C(fin) = 1, y C(fin) = 2; { int z C(fin) = 3; if (a == 1) goto in; if (a == 2) goto mid; if (a == 3) goto out; printf("end "); } in: printf("in "); } mid: printf("mid "); out: puts("out"); return a; }
static int back(int n) { int i = 0; again: { int x C(fin) = i; if (++i < n) goto again; } puts("b"); return i; }
static int back2(int n) { int i = 0; { again: printf("l "); int x C(fin) = i; if (++i < n) goto again; printf("e "); } puts("b2"); return i; }
static int same(int a) { int x C(fin) = 5; if (a) goto skip; printf("not "); skip: puts("same"); return 1; }
static int loop(int n) { for (int i = 0; i < 4; i++) { int x C(fin) = i; for (int j = 0; j < 4; j++) { int y C(fin) = 10 + j; if (j == 1 && i == n) goto done; if (j == 2) goto next; } next:; } done: puts("L"); return 0; }
static int se(int a) { int r = ({ int x C(fin) = 7; if (a) goto bad; x + 1; }); printf("r%d\n", r); return r; bad: puts("bad"); return -1; }
static int sw(int a) { switch (a) { case 1: { int x C(fin) = 4; goto two; } case 2: two: { int y C(fin) = 6; if (a == 1) goto out; } break; default: goto out; } puts("brk"); return 0; out: puts("swout"); return 1; }
static int locked(int a) { int *p C(unlock) = &depth; depth++; { guard(&depth); if (a == 1) goto err; scoped(&depth) { if (a == 2) goto err; if (a == 3) goto inner; printf("in%d ", depth); } inner: printf("d%d ", depth); } puts("ok"); return 0; err: printf("err%d\n", depth); return -1; }
static inline int helper(int a) { int h C(fin) = 20; if (a) goto x; { int h2 C(fin) = 21; if (!a) goto x; } puts("never"); x: printf("h "); return a; }
static int inl(int a) { int o C(fin) = 30; { int o2 C(fin) = 31; if (helper(a)) goto e; printf("n "); } e: puts("inl"); return 0; }
#define TRY(v) ({ __label__ fail; int q C(fin) = (v); int ok_ = 1; if ((v) < 0) { int w C(fin) = 50; goto fail; } if (0) { fail: ok_ = 0; } ok_; })
static int loc(void) { int a = TRY(3) + TRY(-3); { int z C(fin) = 8; if (a == 1) goto fail; } puts("nofail"); return 0; fail: puts("fail"); return a; }
static int retafter(int a) { { int x C(fin) = 1; if (a) goto r; } return 1; r: { int y C(fin) = 2; return 2; } }
static int cond(int fail) { int x = 3; { int y C(fin) = 60; int z = x ? fail : 2; if (z) goto fail; } puts("c"); return 0; fail: puts("cf"); return 1; }
static int cgo(int a) { void *t[] = { &&l0, &&l1 }; { int x C(fin) = 70; if (a == 2) goto l1; goto *t[a]; } l0: puts("l0"); return 0; l1: puts("l1"); return 1; }
static int ag(int a) { { int x C(fin) = 80; __asm__ goto("test %0,%0; jnz %l[far]; test %1,%1; jz %l[near]" : : "r"(a == 1), "r"(a) : "cc" : near, far); printf("fall "); if (0) { near: printf("near "); } } puts("-"); return 0; far: puts("far"); return 1; }
static int arg(int a) { { int x C(fin) = 90; helper(({ int q C(fin) = 91; if (a) goto out; q; })); } puts("noarg"); return 0; out: puts("arg"); return 1; }
int main(void) {
    for (int i = 0; i < 3; i++) ag(i); arg(1);
    fwd(1); fwd(2); for (int i = 0; i < 4; i++) nest(i); back(3); back2(3); same(0); same(1); loop(2); loop(9); se(0); se(1); for (int i = 1; i < 4; i++) sw(i);
    for (int i = 0; i < 4; i++) { locked(i); printf("depth %d\n", depth); } inl(0); inl(1); loc(); printf("%d\n", retafter(0)); printf("%d\n", retafter(1)); cond(0); cond(1); cgo(0); cgo(1); cgo(2); return 0;
}
