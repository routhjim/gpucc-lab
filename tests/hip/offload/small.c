/* Small pointers (docs/ptr32.md) and GPU offload in one program. The nodes are linked, so their pointers become
   4 bytes; the arrays of the loops that go to the GPU are reached through those same nodes. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
enum { N = 160, M = (N - 16), T = 60 };      /* (loop bounds and dimensions that are enum constants) */
struct grid { struct grid *next; double *a, *b; double (*m)[M]; float *f; int *idx; int n, id; };
struct item { struct item *left, *right; struct grid *g; long key; };

static struct grid *push(struct grid *head, int id) {
    struct grid *g = malloc(sizeof *g);
    g->a = malloc(N * M * sizeof *g->a); g->b = malloc(N * M * sizeof *g->b); g->m = malloc(N * sizeof *g->m);
    g->f = malloc(N * M * sizeof *g->f); g->idx = malloc(N * sizeof *g->idx); g->n = N; g->id = id; g->next = head;
    for (int i = 0; i < N; i++) { g->idx[i] = (i * 7 + id) % N; for (int j = 0; j < M; j++) { g->a[i * M + j] = (i * 31 + j * 17 + id) % 101 * 0.25; g->b[i * M + j] = 0; g->m[i][j] = (i + j * id) % 13; g->f[i * M + j] = (i ^ j) % 9 * 0.5f; } }
    return g;
}
static struct item *insert(struct item *t, long key, struct grid *g) {
    if (!t) { t = malloc(sizeof *t); t->left = t->right = 0; t->g = g; t->key = key; return t; }
    if (key < t->key) t->left = insert(t->left, key, g); else t->right = insert(t->right, key, g);
    return t;
}
static long walk(const struct item *t, int d) { return t ? t->key * d + t->g->id + walk(t->left, d + 1) + walk(t->right, d + 2) : 0; }

/* 1. members as arguments */
static void jac(double *a, double *b, int n) {
    for (int t = 0; t < T; t++) {
        for (int i = 1; i < n - 1; i++) for (int j = 1; j < M - 1; j++) b[i * M + j] = 0.25 * (a[(i - 1) * M + j] + a[(i + 1) * M + j] + a[i * M + j - 1] + a[i * M + j + 1]);
        for (int i = 1; i < n - 1; i++) for (int j = 1; j < M - 1; j++) a[i * M + j] = b[i * M + j];
    }
}
static void s_arg(struct grid *g) { jac(g->a, g->b, g->n); }
/* 2. members copied into locals; a pointer to rows */
static void s_local(struct grid *g) {
    double (*rows)[M] = g->m; float *f = g->f; const int n = g->n;
    for (int t = 0; t < T; t++) for (int i = 0; i < n; i++) for (int j = 0; j < M; j++) { rows[i][j] = rows[i][j] * 0.5 + 1.25; f[i * M + j] = f[i * M + j] * 0.75f + 0.5f; }
}
/* 3. two nodes of the list in one loop, then their pointers change places */
static void step(double *restrict d, const double *restrict s) {
    for (int t = 0; t < 20 * T; t++) for (int i = 0; i < N; i++) for (int j = 1; j < M - 1; j++) d[i * M + j] = d[i * M + j] * 0.5 + s[i * M + j - 1] * 0.25;
}
static void s_pair(struct grid *g) { step(g->a, g->next->b); double *x = g->a; g->a = g->b; g->b = x; }
/* 4. two members that are one array: the test at run time has to see it */
static void s_alias(struct grid *g) { double *keep = g->b; g->b = g->a + M; jac(g->a, g->b, N - 1); g->b = keep; }
/* 5. an index array in a node */
static void s_index(struct grid *g) {
    double *a = g->a, *b = g->b; const int *ix = g->idx;
    for (int t = 0; t < 10 * T; t++) for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) b[i * M + j] += a[ix[i] * M + j] * 0.125 - a[i * M + j] * 0.0625;
}
/* 6. the members written out in the loop */
static void s_member(struct grid *g) { for (int t = 0; t < 10 * T; t++) for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) g->a[i * M + j] = g->a[i * M + j] * 0.5 + g->b[i * M + j]; }
/* a parameter with the name of an enum constant: the parameter counts */
static void s_shadow(double *a, int N) { for (int t = 0; t < 4 * T; t++) for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) a[i * M + j] = a[i * M + j] * 0.5 + 0.75; }
/* 7. stores to the nodes themselves during the steps: never taken, the layout of a node is the compiler's affair */
static void n_nodes(struct grid **v, int n) { for (int t = 0; t < T; t++) for (int i = 0; i < n; i++) v[i]->id = v[i]->id * 3 + t; }

int main(void) {
    struct grid *head = 0, *v[6]; struct item *tree = 0;
    for (int i = 0; i < 6; i++) { head = push(head, i); v[i] = head; tree = insert(tree, (i * 5) % 7, head); }
    for (struct grid *g = head; g; g = g->next) { s_arg(g); s_local(g); s_index(g); s_member(g); s_shadow(g->b, 97 + g->id); }
    s_pair(head); s_pair(head->next); s_alias(head->next->next); n_nodes(v, 6);
    for (struct grid *g = head; g; g = g->next) {
        unsigned long h = 0, w;
        for (int i = 0; i < N * M; i++) { memcpy(&w, g->a + i, 8); h = h * 31 + w; memcpy(&w, g->b + i, 8); h = h * 31 + w; memcpy(&w, &g->m[i / M][i % M], 8); h = h * 31 + w; unsigned u; memcpy(&u, g->f + i, 4); h = h * 31 + u; }
        printf("%d %016lx %g\n", g->id, h, g->a[5 * M + 5]);
    }
    printf("%ld\n", walk(tree, 1));
    for (struct grid *g = head, *x; g; g = x) { x = g->next; free(g->a); free(g->b); free(g->m); free(g->f); free(g->idx); free(g); }
    return 0;
}
