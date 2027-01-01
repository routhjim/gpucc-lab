// (noinline would keep a function from being copied into itself as well, so the three that should be are plain static.)
// Recursive functions copied into themselves (docs/inlining.md): one call of itself inside a loop and a body of 100 to 256 tokens, with what such a copy could get wrong:
// parameters changed behind the call, structures passed and returned by value, arrays and addresses of locals, break, continue and return inside the loop, switch, and
// look-alikes that stay out of line (two calls, its own address, static state, mutual recursion). Compared with gcc.
#include <stdio.h>
#include <string.h>
#define NI __attribute__((noinline))
struct node { int v, n; struct node *c[5]; double w; };
struct acc { double s, m; long k; int d, path; };
static struct node pool[4000]; static int used, visits;
static struct node *mk(int depth, unsigned *r) {
  struct node *p = &pool[used++]; *r = *r * 1103515245u + 12345u; p->v = (int)(*r >> 16 & 1023) - 300; p->w = p->v * 0.125; p->n = depth ? (int)(*r >> 8 & 7) % 6 : 0;
  for (int i = 0; i < p->n; i++) p->c[i] = (used < 3900) ? mk(depth - 1, r) : 0;
  return p;
}
static struct acc walk(const struct node *p, double q, struct acc a, int level) {          // the shape of bh's walksub
  if (p->v > -200 && q < 900.0) {
    a.d = level > a.d ? level : a.d;
    for (int i = 0; i < p->n; i++) {
      const struct node *r = p->c[i];
      if (r == 0) continue;
      a = walk(r, q * 1.25 + r->w, a, level + 1);
      if (a.k > 3000) break;
      a.path = a.path * 31 + i;
    }
  } else { a.s += p->w * q; a.m = a.m > p->w ? a.m : p->w; a.k++; }
  return a;
}
static int count(struct node *p, int lim, int *out) {                                       // early returns, a pointer to the caller's local, parameters changed
  int here = 0, loc[4] = {1, 2, 3, 4};
  if (!p || lim <= 0) return -1;
  for (int i = p->n - 1; i >= 0; i--) {
    int sub = 7; loc[i & 3] += i;
    int r = count(p->c[i], lim - 1, &sub);
    if (r < 0) { here += sub; continue; }
    here += r + sub * loc[(i + 1) & 3]; lim -= r & 1;
    if (here > 100000) { *out = here; return here % 1000; }
  }
  *out += here + loc[0] - loc[3]; visits++;
  switch (p->v & 3) { case 0: return here & 255; case 1: here += 3; /* fall */ case 2: return (here * 7) & 511; default: break; }
  return lim & 127;
}
static long chain(long n, long a, long b, char *buf) {                                      // no loop, one call, a buffer of its own in every level
  char t[16]; if (n == 0) { memcpy(buf, "end", 4); return a ^ b; }
  long r = chain(n - 1, b, a + n * 3, t); for (int i = 0; i < 3; i++) buf[i] = (char)(t[i] + (n + i) % 2); buf[3] = 0;
  return r * 3 + t[0] - (a & 15) + (b >> 2);
}
NI static int twice(const struct node *p, int k) { int s = p->v; for (int i = 0; i < p->n; i++) if (p->c[i]) s += (i & 1) ? twice(p->c[i], k + 1) : twice(p->c[i], k - 1) * 2; return s ^ k; }
NI static int state(const struct node *p) { static int seen; int s = ++seen; for (int i = 0; i < p->n; i++) if (p->c[i]) s += state(p->c[i]); return s & 0xffff; }
static int pong(int n, int a); static int ping(int n, int a) { for (int i = 0; i < 2; i++) { if (n <= 0) return a; a = pong(n - 1, a * 2 + i); } return a & 0xfffff; }
static int pong(int n, int a) { return n <= 0 ? a - 1 : ping(n - 1, a + n); }
int main(void) {
  for (unsigned seed = 1; seed < 9; seed++) {
    unsigned r = seed * 77; used = 0; struct node *t = mk(7, &r); struct acc a = {0, -1e9, 0, 0, 1}; int o = 0; char b[8] = "";
    a = walk(t, seed * 1.5, a, 0); printf("%u: %d nodes %.17g %g %ld %d %d", seed, used, a.s, a.m, a.k, a.d, a.path);
    int c = count(t, 9, &o); printf(" | %d %d %d | %ld", c, o, visits, chain(seed * 5, seed, 9, b)); printf(" %s | %d %d %d\n", b, twice(t, 0), state(t), ping(6, (int)seed));
  }
  return 0;
}
