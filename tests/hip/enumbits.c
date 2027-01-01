// Bit-fields of enumerations without a negative value keep their top bit as a value, not as a sign
#include <stdio.h>
#include <stdbool.h>
enum E { A, B, C, D }; typedef enum E TE; enum N { M = -1, P = 1 }; enum big { B0, B200 = 200 };
struct S { unsigned a : 4; enum E e : 2; TE t : 2; enum N n : 2; enum big b : 8; bool c : 1; int i : 1; } s; struct T { union { struct { unsigned x : 3; TE p : 2; } f; int w; }; } t; struct C { void *a, *b; enum big code : 8; unsigned q : 1; };
__attribute__((noinline)) int sw(struct S *p) { switch (p->t) { case D: return 3; case C: return 2; default: return -9; } }
__attribute__((noinline)) int sc(struct C *c) { switch (((enum big)(c)->code)) { case B200: return 1; default: return 0; } }
__attribute__((noinline)) int tm(struct T *p) { TE x; x = p->f.p; switch (x) { case C: case D: return 7; default: return 1; } }
int main(void) { s.e = D; s.t = D; s.n = M; s.b = B200; s.c = true; s.i = 1; t.f.p = D; struct C c; c.code = B200; printf("%d %d %d %d %d %d | %d %d %d %d\n", s.e, s.t, s.n, s.b, s.c, s.i, sw(&s), sc(&c), tm(&t), s.e == D); return 0; }
