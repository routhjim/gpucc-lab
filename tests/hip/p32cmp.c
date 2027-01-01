/* Small pointers compared in loops: searched for in arrays, lists and fields, by a value that stays the same or does not. */
#include <stdio.h>
#include <stdlib.h>
#define NI __attribute__((noinline))
typedef struct node node; struct node { node *next, *o; node **v; int k; };
NI int in_array(node *c, node *x, int n) { int k; for (k = 0; k < n; k++) if (x == c->v[k]) break; return k; }
NI int not_in(node *c, node *x, int n) { int k = 0; while (k < n && c->v[k] != x) k++; return k; }
NI int count(node **v, node *x, int n) { int s = 0; for (int k = 0; k < n; k++) s += v[k] == x; return s; }
NI int last(node **v, node *x, int n) { while (n-- > 0) if (v[n] == x) return n; return -1; }
NI int in_list(node *l, node *x) { int s = 0; for (; l; l = l->next) { if (l->o == x) return s; s++; } return -1; }
NI int until(node *l, node *end) { int s = 0; while (l && l->next != end) { s += l->k; l = l->next; } return s; }
NI int changes(node **v, node *x, int n) { int s = 0; for (int k = 0; k < n; k++) if (v[k] == x) { s += k; x = x->next; } return s; }
NI int two(node **v, node *x, node *y, int n) { int k; for (k = 0; k < n; k++) if (v[k] == x || y == v[k]) break; return k; }
NI int both(node **v, node **w, int n) { int s = 0; for (int k = 0; k < n; k++) if (v[k] == w[n - 1 - k]) s++; return s; }
NI int used(node **v, node *x, int n) { int s = 0; for (int k = 0; k < n; k++) { node *p = v[k]; if (p == x) break; s += p ? p->k : 1; } return s; }
NI int after(node **v, node *x, int n) { node *p = 0; for (int k = 0; k < n; k++) { p = v[k]; if (p == x) break; } return p ? p->k : -1; }
NI int nested(node **v, node *x, int n) { int s = 0; for (int i = 0; i < n; i++) for (int k = i; k < n; k++) if (v[k] == x) { s += i * k; break; } return s; }
NI int less(node **v, node *x, int n) { int s = 0; for (int k = 0; k < n; k++) s += (v[k] < x) | (v[k] >= x) << 1; return s; }
NI int set(node **v, node *x, int n, int *cnt) { int k; for (k = 0; k < n; k++) { if (v[k] == x) break; if (!v[k]) { v[k] = x; (*cnt)++; break; } } return k; }
NI int pairs(node *c, int n) { int s = 0; for (int i = 0; i < n; i++) for (int k = 0; k < i; k++) if (c->v[i] == c->v[k]) s++; return s; }
NI int member(node *c, node *t, int n) { int k; for (k = 0; k < n; k++) if (c->v[k] == t->o) break; return k; }
int main(void) {
  node *l = 0, *a[40]; node here = {0, 0, 0, 99};
  for (int i = 0; i < 40; i++) { node *q = malloc(sizeof *q); q->next = l; q->o = i ? a[i * 7 % i] : q; q->k = i; q->v = malloc(40 * sizeof *q->v); for (int j = 0; j < 40; j++) q->v[j] = j <= i ? (j < i ? a[j] : q) : 0; a[i] = l = q; }
  here.next = l; here.v = a[5]->v; node *out = &here; a[39]->v[30] = out;
  for (int i = 0; i < 40; i += 3) { node **v = a[39]->v, *x = i == 30 ? out : a[i];
    printf("%d %d %d %d %d ", in_array(a[39], x, 40), not_in(a[39], x, 40), count(v, x, 40), last(v, x, 40), in_list(l, x));
    printf("%d %d %d %d ", until(l, a[i]), changes(v, x, 40), two(v, x, a[20], 40), both(v, a[38]->v, 40));
    printf("%d %d %d %d %d %d\n", used(v, x, 40), after(v, x, 40), nested(v, x, 20), less(v, x, 30), pairs(a[i], 40), member(a[39], a[i], 40)); }
  int c = 0, c1 = set(a[10]->v, a[30], 40, &c), c2 = set(a[10]->v, a[30], 40, &c); printf("%d %d %d\n", c1, c2, c); printf("%d %d %d\n", in_array(a[39], out, 40), in_array(a[39], 0, 0), count(a[20]->v, 0, 40)); return 0; }
