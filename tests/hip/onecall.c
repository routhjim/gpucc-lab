// Calls that only read memory, made once per loop (src/onecall_rewrite.hpp). The functions count nothing themselves: whether a call was taken is in the
// report (onecall.sh); here only results are checked, above all of the look-alikes that must not be taken.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
typedef struct node { int v; struct node *l, *r; } node;
static int G = 3; static int A[16];
int sum(const node *t) { if (!t) return 0; return sum(t->l) + sum(t->r) + t->v; }
static int fib(int n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }
static int total(const int *p, int n) { int s = 0; for (int i = 0; i < n; i++) s += p[i]; return s + G; }
static const node *last(const node *t) { while (t->r) t = t->r; return t; }
static short narrow(int n) { short s = 0; while (n-- > 0) s += 1000; return s; }
static int writes(node *t) { int n = 0; for (; t; t = t->r) n += ++t->v; return n; }
static node *tree(int d) { if (!d) return 0; node *t = malloc(sizeof *t); t->v = d * 7 % 5; t->l = tree(d - 1); t->r = tree(d - 1); return t; }
// taken
int y_tree(const node *t) { int r = 0; for (int i = 0; i < 50; i++) r = r * 3 + sum(t); return r; }
int y_len(const char *s) { int n = 0; for (int i = 0; i < strlen(s); i++) n += s[i] == 'x'; return n; }
void y_store(int *p, int k) { for (int i = 0; i < 16; i++) p[i] = fib(k) + i; }                  // the loop writes, fib() does not read
int y_nest(const node *t) { int r = 0, i = 0, j; while (i < 4) { for (j = 0; j < 5; j++) r += sum(t) ^ (fib(i) + j); i++; } return r; }
int y_short(int n) { int r = 0, i = 0; do r += narrow(n) * i; while (++i < 6); return r; }
int y_ptr(const node *t) { int r = 0; for (int i = 0; i < 6; i++) r += last(t)->v + i; return r; }
int y_cond(const int *p, int n) { int r = 0; for (int i = 0; i < 9; i++) if (i > 5) r += total(p, n); else if (n < 0) r += total(p + 1000000000, 1000); return r; }   // the second call never runs
double y_pow(double x) { double r = 0; for (int i = 0; i < 5; i++) { r += pow(x, 2.5); printf("%d ", i); } return r; }
int y_arg(const node *t, int k) { int r = 0; for (int i = 0; i < 5; i++) r += total(A + k, 16 - k) * i + sum(k ? t->l : t->r); return r; }
// not taken
void n_len(char *s) { for (int i = 0; i < strlen(s); i++) if (s[i] == 'q') s[i] = 0; else s[i] ^= 1; }
int n_global(void) { int r = 0; for (int i = 0; i < 9; i++) { G += i; r += total(A, 16); } return r; }
int n_member(node *t) { int r = 0; for (int i = 0; i < 9; i++) { t->v = i; r += sum(t); } return r; }
int n_arg(int n) { int r = 0; for (int i = 0; i < 9; i++) { n += i & 1; r += fib(n); } return r; }
int n_wr(node *t) { int r = 0; for (int i = 0; i < 9; i++) r += writes(t) + sum(t); return r; }
int n_local(void) { int a[4] = {1, 2, 3, 4}, r = 0; for (int i = 0; i < 4; i++) { a[i] += 5; r += total(a, 4); } return r; }
int n_addr(void) { int x = 1, *p = &x, r = 0; for (int i = 0; i < 5; i++) { x += i; r += total(p, 1); } return r; }
int n_unknown(const node *t) { int r = 0; char b[20]; for (int i = 0; i < 5; i++) { sprintf(b, "%d", i); r += sum(t) + atoi(b); } return r; }
int n_shadow(const node *t, int k) { int r = 0; for (int i = 0; i < 5; i++) { int k = i; r += fib(k); } return r + k; }
int n_vol(void) { extern volatile int V; int r = 0; for (int i = 0; i < 5; i++) { V; r += fib(6); } return r; }
volatile int V;
int n_label(int n) { int i = 0, r = 0; if (n) goto in; for (; i < 5; i++) { r += 1; in: r += fib(7); } return r; }
int n_case(int n) { int i = 0, r = 0; switch (n) { case 0: for (; i < 5; i++) { r += 1; case 1: r += fib(7); } } return r; }
int n_percent(const node *t) { int n = 0, r = 0; for (int i = 0; i < 3; i++) { printf("ab%n\n", &n); r += total(&n, 1); n = 0; } return r; }
int n_size(void) { int r = 0; for (int i = 0; i < 4; i++) r += sizeof(narrow(i & 0)); return r; }
int main(void)
{
    node *t = tree(9); char s[40] = "xaxbxqxx"; int p[16]; for (int i = 0; i < 16; i++) A[i] = i * i;
    y_store(p, 9); printf("%d %d %d %d\n", y_tree(t), y_len(s), p[3], y_nest(t)); printf("%d %d %d\n", y_short(40), y_ptr(t), y_cond(A, 16));
    printf("%.6f\n", y_pow(1.5)); printf("%d\n", y_arg(t, 2));
    n_len(s); puts(s);
    printf("%d\n", n_global()); printf("%d\n", n_member(t)); printf("%d\n", n_arg(3)); printf("%d\n", n_wr(t)); printf("%d\n", n_local()); printf("%d\n", n_addr()); printf("%d\n", n_unknown(t)); printf("%d\n", n_shadow(t, 4)); printf("%d\n", n_vol()); printf("%d\n", n_label(0)); printf("%d\n", n_label(1)); printf("%d\n", n_case(0)); printf("%d\n", n_case(1)); printf("%d\n", n_percent(t)); printf("%d\n", n_size());
    return 0;
}
