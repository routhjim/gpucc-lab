// A macro name met inside its own expansion is marked and never expanded again, also when its token goes into the argument of another macro
// and is looked at again there (C11 6.10.3.4). Each of these was expanded again before, and the surplus text was dropped silently.
#include <stdio.h>
#include <string.h>
struct e { int lo, hi, mid; };
#define lo (p->lo)
#define hi (p->hi)
#define A(b) { B(b); B(!(b)); C((b) + 1, lo); }
#define B(b) { hi = hi * 2 + (b); if (hi > 1000) hi = 7; }
#define C(x, y) D(x, y, hi)
#define D(x, y, z) E(E(z = (z) + (x) * (y)))
#define E(x) x
static int nested(struct e *p) { A((lo >> 1) & 1); B(E(E(lo))); return hi; }

// mutual recursion: aa -> bb -> aa
static int mutual(int va, int vb)
{
    int aa = va, bb = vb;
#define aa (bb + 1)
#define bb (aa * 2)
#define B2(x, y) E(x - y)
    return E(aa) * 100 + E(E(bb)) * 10 + B2(aa, bb);
#undef aa
#undef bb
}

// function-like, calling itself
static int f(int x) { return x + 1; }
#define f(x) f((x) * 2)
static int self_call(int v) { return E(f(v)) + f(f(v)) + E(E(f)(v)); }

// # and ##: the spelling has no mark, the result of ## is a new token
#define STR(x) #x
#define XSTR(x) STR(x)
#define CAT(x, y) x##y
#define XCAT(x, y) CAT(x, y)
#define loX 77
#define Xlo 78
#define VA(f, ...) snprintf(buf, sizeof buf, f, ##__VA_ARGS__)
#define hilo 5
int main(void)
{
    struct e x = { 6, 3, 1 }, *p = &x;
    char buf[100];
    printf("%d\n", nested(p)); printf("%d\n", hi);
    printf("%d %d\n", mutual(3, 4), self_call(5));
    printf("[%s] [%s] [%s]\n", XSTR(lo), XSTR(E(hi)), XSTR(E(E(f)(3))));
    { int foo = 1, fooX = 2, Xfoo = 3, r;
#define foo foo
#define fooX (fooX + 10)
#define Xfoo (Xfoo + 20)
      r = XCAT(foo, X) * 1000 + XCAT(X, foo) * 10 + XCAT(foo, ) + XCAT(, foo) + E(foo); printf("%d\n", r); }
    VA("%d %d", E(lo), E(hi)); puts(buf);
    printf("%d\n", E(XCAT(h, ilo)));
#define SELF SELF
#define HAS(x) defined(x)
#if E(SELF) || SELF + 1 != 1 || !HAS(SELF)
    puts("wrong #if");
#else
    puts("right #if");
#endif
    return 0;
}
