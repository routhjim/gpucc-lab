// A value parked in a register that held the address of a named object before: a load through the value is no access to that object.
#include <stdio.h>
#define NI __attribute__((noinline))
struct N { struct N* next; long v; long w; };
static struct N g = {0, 100, 200}, h = {0, 300, 400}, pool[4]; long a1, a2, a3;
NI long f(struct N** pp, long k, long m) { g.v = k; a1 = k + 1; long s = g.v; struct N* p = *pp; h.w = m; a2 = s * m; s += p->v * 3; s ^= k * m; a3 = s + a2; p = *pp; s += p->v; s += g.v + h.w; p = *pp; return s * 7 + p->w - g.w; }
NI long l(struct N** pp, int n) { long s = 0; for (int i = 0; i < n; i++) { g.v += i; a1 = g.v; struct N* q = *pp; s += q->v; a2 = s + h.v; h.w = i; q = *pp; s += q->v * a1 + q->w; *pp = (*pp)->next; } return s + g.v; }
int main(void) { struct N* p; for (int i = 0; i < 4; i++) { pool[i].next = &pool[(i + 1) & 3]; pool[i].v = i * 11 + 5; pool[i].w = i * 7 + 2; } p = &pool[1]; long x = f(&p, 3, 4), y = f(&p, 9, 2), z = l(&p, 9); printf("%ld %ld %ld %ld %ld %ld %ld\n", x, y, z, a1, a2, a3, h.w); return 0; }
