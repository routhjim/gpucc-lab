// Type punning through pointers: defined only with -fno-strict-aliasing, which is how this file is
// compiled (by gpucc and by gcc; tests/hip/regress.sh). The optimizer's type-based rules must be off:
// every function is called with pointers of different types to the same bytes.
#include <stdio.h>
#include <string.h>
struct A { int x; int x2; long l; };
struct Bq { int y; int y2; long l; };
struct C { int z; };
int pun_if(int *ip, float *fp) { *ip = 0x3f800000; *fp = 2.0f; return *ip; }
long pun_ld(long *lp, double *dp) { long x = *lp; *dp = 1.0; return x + *lp; }
int pun_struct(struct A *a, struct Bq *b) { a->x = 1; b->y = 2; return a->x; }
int pun_struct2(struct A *a, struct Bq *b) { int v = a->x2; b->y2 = v + 5; return v * 10 + a->x2; }
int pun_shift(struct A *a, struct C *c) { int v = a->x2; c->z = v + 7; return v * 10 + a->x2; }
int pun_short(int *ip, short *sp) { *ip = 0x11223344; *sp = 0x5566; return *ip; }
int pun_load_short(int *ip, short *sp) { int v = *sp; *ip = 0x01020304; return v * 3 + *sp; }
long pun_ptr(long *lp, char **pp) { long v = *lp; *pp = (char *)0; return v + *lp; }
double pun_dl(double *dp, long *lp) { double v = *dp; *lp = 0x4000000000000000L; return v + *dp; }
int pun_dead(int *ip, float *fp) { *ip = 5; float f = *fp; *ip = 6; return (f != 0.0f) * 100 + *ip; }
int main(void) {
    union { int i; float f; short s; long l; double d; char *p; struct A a; struct Bq b; } u;
    memset(&u, 0, sizeof u);
    printf("pun_if %d\n", pun_if(&u.i, &u.f));
    u.l = 77; printf("pun_ld %ld\n", pun_ld(&u.l, &u.d));
    printf("pun_struct %d\n", pun_struct(&u.a, &u.b));
    u.a.x2 = 3; printf("pun_struct2 %d\n", pun_struct2(&u.a, &u.b));
    u.a.x2 = 4; printf("pun_shift %d\n", pun_shift(&u.a, (struct C *)&u.a.x2));
    printf("pun_short %d\n", pun_short(&u.i, &u.s));
    u.i = 0x7777; printf("pun_load_short %d\n", pun_load_short(&u.i, &u.s));
    u.l = 1234; printf("pun_ptr %ld\n", pun_ptr(&u.l, &u.p));
    u.d = 1.5; printf("pun_dl %ld\n", (long)(pun_dl(&u.d, &u.l) * 4));
    printf("pun_dead %d\n", pun_dead(&u.i, &u.f));
    return 0;
}
