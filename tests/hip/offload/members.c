/* Arrays and bounds that are members of structures, written out in the loop. g_: taken and run on the GPU; c_: taken, and the
   test at run time has to send it to the program's own loop; n_: not taken. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define N 120
#define M 112
typedef struct inner { int pad; double *d; int rows, cols; } inner_t;
struct grid { struct grid *next; double *a, *b; double (*m)[M]; float *f; int *idx; int n, w; long count; inner_t *in; inner_t own; unsigned char *c; };
typedef struct { char tag; double x[N][M], y[N][M]; int n; } fixed;
typedef struct bytes { long n; double *d; unsigned char *c; long *l; unsigned char room[N * M]; } bytes;
static fixed G;
static unsigned long hash(const void* p, size_t n) { const unsigned char* c = p; unsigned long h = 7; while (n--) h = h * 31 + *c++; return h; }

static struct grid* make(int id) {
    struct grid* g = calloc(1, sizeof *g); g->a = malloc(N * M * 8); g->b = malloc(N * M * 8); g->m = malloc(N * M * 8); g->f = malloc(N * M * 4); g->idx = malloc(N * 4); g->c = malloc(N * M); g->n = N; g->w = M;
    g->in = calloc(1, sizeof *g->in); g->in->d = malloc(N * M * 8); g->in->rows = N; g->in->cols = M; g->own = *g->in; g->own.d = malloc(N * M * 8);
    for (int i = 0; i < N * M; i++) { g->a[i] = (i * 37 + id) % 101 * 0.25; g->b[i] = i % 7; g->m[i / M][i % M] = i % 13; g->f[i] = i % 9 * 0.5f; g->in->d[i] = i % 17; g->own.d[i] = i % 19; g->c[i] = i % 251; }
    for (int i = 0; i < N; i++) g->idx[i] = (i * 7) % N;
    return g;
}
static void show(const char* n, struct grid* g) { const size_t z = N * M; printf("%s %016lx %016lx %016lx %016lx %016lx %016lx %016lx %ld\n", n, hash(g->a, z * 8), hash(g->b, z * 8), hash(g->m, z * 8), hash(g->f, z * 4), hash(g->in->d, z * 8), hash(g->own.d, z * 8), hash(&G, sizeof G), g->count); }

static void g_direct(struct grid* g, int T) { for (int t = 0; t < T; t++) for (int i = 0; i < N; i++) for (int j = 1; j < M - 1; j++) g->b[i * M + j] = 0.5 * g->b[i * M + j] + g->a[i * M + j + 1] * 0.25; }
static void g_bounds(struct grid* g, int T) { for (int t = 0; t < T; t++) { for (int i = 1; i < g->n - 1; i++) for (int j = 1; j < g->w - 1; j++) g->b[i * g->w + j] = 0.25 * (g->a[(i - 1) * g->w + j] + g->a[(i + 1) * g->w + j] + g->a[i * g->w + j - 1] + g->a[i * g->w + j + 1]); for (int i = 1; i < g->n - 1; i++) for (int j = 1; j < g->w - 1; j++) g->a[i * g->w + j] = g->b[i * g->w + j]; } }
static void g_nested(struct grid* g, int T) { for (int t = 0; t < T; t++) for (int i = 0; i < g->in->rows; i++) for (int j = 0; j < g->in->cols; j++) g->in->d[i * g->in->cols + j] = g->in->d[i * g->in->cols + j] * 0.5 + g->own.d[i * g->own.cols + j]; }
static void g_rows(const struct grid* const g, int T) { for (int t = 0; t < T; t++) for (int i = 0; i < g->n; i++) for (int j = 0; j < M; j++) { g->m[i][j] = g->m[i][j] * 0.5 + 1.25; g->f[i * M + j] = g->f[i * M + j] * 0.75f + 0.5f; } }
static void g_fixed(int T) { for (int t = 0; t < T; t++) for (int i = 1; i < G.n; i++) for (int j = 0; j < M; j++) G.y[i][j] = G.y[i][j] * 0.5 + G.x[i - 1][j]; }
static void g_syrk(fixed* p, int n) { for (int i = 0; i < n; i++) for (int j = 0; j <= i; j++) for (int k = 0; k < M; k++) p->y[i][j] += p->x[i][k] * p->x[j][k]; }
static void g_sweep(struct grid* g, int T) { for (int t = 0; t < T; t++) for (int i = 1; i < g->n - 1; i++) for (int j = 1; j < M - 1; j++) g->a[i * M + j] = 0.2 * (g->a[(i - 1) * M + j] + g->a[(i + 1) * M + j] + g->a[i * M + j - 1] + g->a[i * M + j + 1] + g->b[i * M + j]); }
static void g_pair(struct grid* g, struct grid* h, int T) { for (int t = 0; t < T; t++) for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) g->a[i * M + j] = g->a[i * M + j] * 0.5 + h->a[i * M + j] * 0.25; }
/* (used twice: once the stores are far from the structure, once they go over it and lower the bound on the way) */
static void g_bytes(bytes* p, int T, int x) { for (int t = 0; t < T; t++) for (int i = 0; i < p->n; i++) for (int j = 0; j < 64; j++) p->c[i * 64 + j] = i * 64 + j == 0 ? 50 : p->c[i * 64 + j] ^ (x & ((i * 64 + j) % 5 == t % 3)); }
static void c_longs(bytes* p, int T) { for (int t = 0; t < T; t++) for (int i = 0; i < p->n; i++) for (int j = 0; j < 16; j++) p->l[i * 16 + j] = p->l[i * 16 + j] + (p->l[i * 16 + j] == 40 ? -8 : 0); }
/* what the loop changes, or follows only under a condition */
static void n_count(struct grid* g, int T) { for (int t = 0; t < T; t++) for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) { g->a[i * M + j] = g->a[i * M + j] * 0.5; g->count++; } }
static void n_list(struct grid* g, int T) { for (int t = 0; t < T; t++) { for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) g->a[i * M + j] = g->a[i * M + j] * 0.5; if (g->next) g = g->next; } }
static void n_maybe(struct grid* g, double* x, int T, int on) { for (int t = 0; t < T; t++) for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) { if (on) x[i * M + j] = x[i * M + j] * 0.5 + g->a[i * M + j]; else x[i * M + j] = x[i * M + j] * 0.5; } }
static void n_volatile(int T, volatile struct grid* g) { for (int t = 0; t < T; t++) for (int i = 0; i < g->n; i++) for (int j = 0; j < M; j++) g->a[i * M + j] = g->a[i * M + j] * 0.5; }

int main(int argc, char** argv) {
    const int T = 1500 + argc; struct grid *g = make(1), *h = make(2); g->next = h;
    G.n = N; for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) { G.x[i][j] = (i * 3 + j) % 11 * 0.5; G.y[i][j] = i - j; }
    g_direct(g, T); show("g_direct", g); g_bounds(g, T); show("g_bounds", g); g_nested(g, T); show("g_nested", g); g_rows(g, T); show("g_rows", g); g_fixed(T); show("g_fixed", g); g_syrk(&G, 110); show("g_syrk", g);
    g_sweep(g, T); show("g_sweep", g); g_pair(g, h, T); show("g_pair", g); g_pair(g, g, T); show("g_pair, one array", g);
    /* no iteration: the pointer must not be followed */
    g_direct(0, 0); g_sweep(0, 0); g_pair(0, 0, 0); g_syrk(0, 0); g_rows(0, 0); g_bounds(0, -3); g_bytes(0, 0, 1); puts("nothing to do, nothing followed");
    { struct grid e = {0}; g_bounds(&e, 3); g_rows(&e, 3); g_nested((e.in = &e.own, &e), 3); puts("empty"); }
    /* stores of bytes: into an array of the structure, into a far one, and over the members themselves */
    bytes* p = calloc(1, sizeof *p); for (int i = 0; i < N * M; i++) p->room[i] = i % 200;
    p->n = 100; p->c = p->room; g_bytes(p, T, 1); printf("g_bytes %ld %016lx\n", p->n, hash(p->room, N * M));
    p->n = 65; p->c = (unsigned char*)p; g_bytes(p, 3, 0); printf("c_bytes, the bound %ld %016lx\n", p->n, hash(p->room, 4000));
    p->n = 40; p->l = (long*)p; p->c = 0; p->d = 0; c_longs(p, 9); printf("c_longs %ld %016lx\n", p->n, hash(p->room, 4000));
    n_count(g, 50); show("n_count", g); n_list(g, 50); show("n_list", h); { double* x = calloc(N * M, 8); n_maybe(0, x, 50, 0); n_maybe(g, x, 50, 1); printf("n_maybe %016lx\n", hash(x, N * M * 8)); } n_volatile(20, g); show("n_volatile", g);
    return 0;
}
