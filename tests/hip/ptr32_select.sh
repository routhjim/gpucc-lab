#!/bin/bash
# Small pointers chosen by the compiler (docs/ptr32.md): programs where a structure must be taken, look-alikes where it must
# not be (or one member must stay wide), all with gcc's output.   tests/hip/ptr32_select.sh [path-to-gpucc]
ulimit -c 0
cd "$(dirname "$0")/../.."
G=${1:-$PWD/build-hip/gpucc}; R=$PWD/tests/hip/grun.sh
T0=$(mktemp -d) && [ -d "$T0" ] || { echo 'FAIL  no work directory'; exit 1; }
trap 'rm -rf "${T0:?}"' EXIT; W=$T0; fail=0; nr=0
ok() { echo "ok    $1"; }; bad() { echo "FAIL  $1"; fail=1; }
H='#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <stddef.h>
struct node { struct node *next; struct node *other; int key; };
struct node *cons(int k, struct node *n) { struct node *p = malloc(sizeof(struct node)); p->next = n; p->other = 0; p->key = k; return p; }
long sum(struct node *p) { long s = 0; for (; p; p = p->next) s = s * 3 + p->key; return s; }
'
M='int main(void) { struct node *l = 0; int i; for (i = 0; i < 10; i++) l = cons(i, l);'
# case_ name, expected report (regular expression, or "-": the whole program refused), files...
case_() {
  local n=$1 want=$2; shift 2; local i=0 fs=
  nr=$((nr + 1)); W=$T0/$nr; mkdir "$W" || exit 1      # a directory of its own for every case
  for t in "$@"; do printf '%s\n' "$t" > $W/f$i.c; fs="$fs $W/f$i.c"; i=$((i + 1)); done
  gcc -w -O1 $fs -o $W/ref -lm 2>$W/gcc.log || { bad "$n (gcc: $(head -1 $W/gcc.log))"; return; }
  $R 60 $G -fptr32-report $fs $X -o $W/t >$W/log 2>&1
  [ -x $W/t ] || { bad "$n (build)"; grep -v "ptr32: struct" $W/log | head -8; return; }
  grep -qE "$want" $W/log || { bad "$n (report)"; grep "node:\|nothing\|again" $W/log | head -8; return; }
  grep -q "compiling again" $W/log && { bad "$n (the compiler refused the edited text)"; grep error $W/log | head -2; return; }
  local a; a=$($W/ref 2>&1; echo $?)
  for mb in - 0; do [ "$(GPUCC_PTR32_LOW_MB=${mb#-} $W/t 2>&1; echo $?)" = "$a" ] || { bad "$n (output, low area [$mb])"; return; }; done
  ok "$n"
}
T="struct node: taken, 24 -> 12 bytes"; N="struct node: not taken: .*"

# ---- taken ----
case_ "plain list" "$T" "$H$M printf(\"%ld\\n\", sum(l)); return 0; }"
case_ "two files, one header" "$T" "$H int far(struct node *p); $M printf(\"%ld\\n\", sum(l) + far(l)); return 0; }" "struct node { struct node *next; struct node *other; int key; }; int far(struct node *p) { return p->next->key; }" 
case_ "typedef of an unnamed structure" "struct N \(typedef\): taken, 16 -> 8" "#include <stdio.h>
#include <stdlib.h>
typedef struct { void *link; int k; } N; int main(void) { N *l = 0; int i; for (i = 0; i < 9; i++) { N *p = malloc(sizeof *p); p->link = l; p->k = i; l = p; } i = 0; while (l) { i = i * 3 + l->k; l = l->link; } printf(\"%d\\n\", i); return 0; }"
case_ "stack and static memory, null, equality" "$T" "$H struct node st, su; void set(struct node *p, struct node *v) { p->other = v; } $M { struct node a[3]; struct node *q; a[0].key = 1; a[1].key = 2; a[2].key = 3; st.key = 5; su.key = 77;
q = l; set(q, a); q = q->next; set(q, a + 1); q = q->next; set(q, &a[2]); q = q->next; set(q, &st); q = q->next; q->other = &su; set(q->next, a + 1);
printf(\"%d %d %d %d %d %d\\n\", l->other->key, l->next->other->key, l->next->next->other->key, l->next->next->next->other->key, q->other->key, q->next->other == l->next->other); 
printf(\"%d %d\\n\", l->other == a, l->next->other == l->other); } return 0; }"
case_ "a hundred thousand foreign pointers" "$T" "$H void set(struct node *p, struct node *v) { p->other = v; } $M { static struct node *keep[100000]; struct node big[1000]; long s = 0; int r; for (i = 0; i < 100000; i++) { keep[i] = cons(i, 0); set(keep[i], big + i % 1000); } for (i = 0; i < 1000; i++) big[i].key = i; for (r = 0; r < 100000; r++) { s += keep[r]->other->key; s += keep[r]->other == big + r % 1000; } printf(\"%ld\\n\", s); } return 0; }"
case_ "function pointers and strings in it" "struct cmd: taken" "#include <stdio.h>
#include <stdlib.h>
struct cmd { struct cmd *next; int (*f)(int); const char *name; int n; }; int dbl(int x) { return 2 * x; } int neg(int x) { return -x; }
int main(void) { struct cmd *l = 0, *p; int i; for (i = 0; i < 6; i++) { p = malloc(sizeof *p); p->next = l; p->f = i % 2 ? dbl : neg; p->name = i % 3 ? \"odd\" : \"triple\" + i / 3; p->n = i; l = p; } for (p = l; p; p = p->next) printf(\"%s %d\\n\", p->name, p->f(p->n)); return 0; }"
case_ "release function with a void * parameter" "$T" "$H void done(void *p) { if (p) free(p); } $M printf(\"%ld\\n\", sum(l)); while (l) { struct node *n = l->next; done(l); l = n; } return 0; }"
case_ "own allocation function returning char *" "$T" "$H static char *pool; static int left; char *get(int n) { char *r; if (left < n) { pool = malloc(4096); left = 4096; } r = pool; pool += n; left -= n; return r; }
$M l = (struct node *)get(sizeof(struct node)); l->key = 4; l->next = (struct node *)get(sizeof *l); l->next->key = 5; l->next->next = 0; printf(\"%ld\\n\", sum(l)); return 0; }"
case_ "growing array, elements linked" "$T" "$H$M { struct node *a = malloc(4 * sizeof *a); int n = 4; a = realloc(a, 64 * sizeof *a); for (i = 0; i < 64; i++) { a[i].key = i; a[i].next = i ? &a[i - 1] : 0; } printf(\"%ld %d\\n\", sum(a + 63), (int)(a[9].next - a)); } return 0; }"
case_ "structure copies and values" "$T" "$H struct node sw(struct node a) { struct node *t = a.next; a.next = a.other; a.other = t; return a; } $M { struct node a = *l, b; b = sw(a); b.key = 3; memcpy(l->next, &b, sizeof b); memset(&a, 0, sizeof a); printf(\"%d %d %d\\n\", l->next->other == l->next, a.next == 0, b.other == a.next); } return 0; }"
case_ "generic container, one type in and out" "struct item: taken" "#include <stdio.h>
#include <stdlib.h>
struct cell { struct cell *next; void *data; }; struct item { struct item *up; int v; }; void push(struct cell **l, void *d) { struct cell *c = malloc(sizeof *c); c->next = *l; c->data = d; *l = c; }
int main(void) { struct cell *l = 0; struct item *u = 0; int i; for (i = 0; i < 8; i++) { struct item *t = malloc(sizeof *t); t->up = u; t->v = i; u = t; push(&l, t); } for (i = 0; l; l = l->next) { struct item *t = l->data; i = i * 2 + t->v + (t->up ? t->up->v : 0); } printf(\"%d\\n\", i); return 0; }"
case_ "sorted, by a comparison function of its own" "$T" "$H int cmp(const void *a, const void *b) { return ((const struct node *)a)->key - ((const struct node *)b)->key; } $M { struct node *a = malloc(9 * sizeof *a); for (i = 0; i < 9; i++) { a[i] = *l; a[i].key = i * 5 % 9; } qsort(a, 9, sizeof *a, cmp); for (i = 0; i < 9; i++) printf(\"%d \", a[i].key); } return 0; }"
case_ "K&R definitions" "$T" "$H int len(p, k) struct node *p; int k; { return p ? 1 + len(p->next, k) : k; } $M printf(\"%d\\n\", len(l, 3)); return 0; }"

# ---- one member stays wide ----
case_ "address of a member and of a local pointer" "taken, 24 -> 16 bytes \(stay 8 bytes: next: address of a local pointer\)" "$H$M { struct node **q = &l; while (*q) q = &(*q)->next; *q = cons(99, 0); printf(\"%ld\\n\", sum(l)); } return 0; }"
Q='struct q { struct q *a, *b, *c; int k; }; struct q *mkq(struct q *n, int k) { struct q *p = calloc(1, sizeof *p); p->a = n; p->b = n ? n->a : 0; p->k = k; return p; } int sq(struct q *p) { int s = 0; for (; p; p = p->a) s = s * 3 + p->k + (p->b ? p->b->k : 0) + (p->c != 0); return s; }'
case_ "static initializer" "struct q: taken, 32 -> 24 bytes \(stay 8 bytes: c: static initializer\)" "$H$Q struct q s1 = {0, 0, 0, 5}; struct q s2 = {0, 0, &s1, 6}; $M printf(\"%d %d\\n\", s2.c->k, sq(mkq(mkq(mkq(&s2, 1), 2), 3))); return 0; }"
case_ "static initializer by name" "struct q: taken, 32 -> 24 bytes \(stay 8 bytes: c: static initializer\)" "$H$Q struct q s1 = {0, 0, 0, 5}; struct q s2[2] = {{0, 0, 0, 1}, {.k = 3, .c = &s1}}; $M printf(\"%d %d\\n\", s2[1].c->k, sq(mkq(mkq(s2 + 1, 2), 3))); return 0; }"
case_ "member passed to a function that is not here" "$N" "$H$M { char *e; l->other = 0; e = (char *)0; strtol(\"12x\", (char **)&l->other, 10); printf(\"%s %ld\\n\", (char *)l->other, sum(l->next)); } return 0; }"

# ---- arrays of pointers, and pointers to pointers: a whole class in 4 bytes, or in 8 ----
A='struct node **arr(int n) { struct node **a = (struct node **)malloc(n * sizeof(struct node *)); int i; for (i = 0; i < n; i++) a[i] = cons(i * 3, i ? a[i - 1] : 0); return a; } long sa(struct node **a, int n) { long s = 0; while (n--) s = s * 5 + (*a++)->key; return s; }'
case_ "member address walked through a member array" "taken, 48 -> 24" "#include <stdio.h>
#include <stdlib.h>
struct t { struct t *kid[2]; struct t *a, *b, *c; int k; }; int n(struct t **v) { return v[0] ? v[0]->k + v[1]->k : 0; } int main(void) { struct t *x = calloc(1, sizeof *x), *y = calloc(1, sizeof *y), *z = calloc(1, sizeof *z); y->k = 3; z->k = 4; x->kid[0] = y; x->kid[1] = z; x->a = y; printf(\"%d %d %d\\n\", n(x->kid), n(y->kid), x->a->k); return 0; }"
case_ "array on the heap" "$T" "$H$A $M { struct node **a = arr(50), **b = &a[7]; a = realloc(a, 90 * sizeof(struct node *)); a[70] = l; b = a + 70; printf(\"%ld %d %d\\n\", sa(a, 50), (int)(b - a), (*b)->key); } return 0; }"
case_ "array, sized by sizeof *a, cleared and copied by it" "$T" "$H$M { struct node **a, **b; a = calloc(20, sizeof *a); b = malloc(20 * sizeof *b); memset(b, 0, 20 * sizeof *b); for (i = 0; i < 20; i++) a[i] = i % 3 ? l : 0; memcpy(b, a, 20 * sizeof *b); for (i = 0; i < 20; i++) printf(\"%d\", b[i] == l); puts(\"\"); } return 0; }"
case_ "array cleared by a number of bytes" "$T" "$H$M { struct node **a = malloc(20 * sizeof *a), **g = malloc(8); g[0] = l; memset(a, 0, 160); a[19] = l; printf(\"%d %d %ld\\n\", a[3] == 0, a[19] == g[0], sum(*g)); } return 0; }"
case_ "array copied by a size kept in a variable" "$T" "$H$M { int z = 20 * sizeof(struct node *); struct node **a = malloc(z), **b = malloc(z), **g = malloc(16); g[0] = g[1] = l; for (i = 0; i < 20; i++) a[i] = l; memcpy(b, a, z); printf(\"%d %d\\n\", b[19] == l, g[1] == l); } return 0; }"
case_ "array sized by sizeof(void *)" "$T" "$H$M { struct node **a = malloc(20 * sizeof(void *)), **b = malloc(20 * sizeof(void *)); for (i = 0; i < 20; i++) a[i] = l; memcpy(b, a, 20 * sizeof(void *)); printf(\"%d\\n\", b[19] == l); } return 0; }"
case_ "array sorted" "$T" "$H int cmp(const void *a, const void *b) { struct node *x = *(struct node *const *)a, *y = *(struct node *const *)b; return x->key - y->key; } $M { struct node **a = malloc(12 * sizeof *a); for (i = 0; i < 12; i++) a[i] = cons(i * 5 % 12, 0); qsort(a, 12, sizeof *a, cmp); for (i = 0; i < 12; i++) printf(\"%d \", a[i]->key); } return 0; }"
case_ "array sorted by a size in numbers" "$T" "$H int cmp(const void *a, const void *b) { struct node *x = *(struct node **)a, *y = *(struct node **)b; return x->key - y->key; } $M { struct node **a = malloc(12 * sizeof *a); for (i = 0; i < 12; i++) a[i] = cons(i * 5 % 12, 0); qsort(a, 12, 8, cmp); for (i = 0; i < 12; i++) printf(\"%d \", a[i]->key); } return 0; }"
case_ "array read as numbers" "$N" "$H$M { struct node **a = malloc(8 * sizeof *a); long *w; for (i = 0; i < 8; i++) a[i] = i == 5 ? l : 0; w = (long *)a; for (i = 0; i < 8; i++) printf(\"%d\", w[i] != 0); puts(\"\"); } return 0; }"
case_ "array read as numbers behind a void *" "$N" "$H int c(void *v, int n) { long *w = v; int s = 0; while (n--) s += w[n] != 0; return s; } $M { struct node **a = calloc(8, sizeof *a); a[5] = l; printf(\"%d\\n\", c(a, 8)); } return 0; }"
case_ "size of a pointer printed" "$T" "$H$M { struct node **a = malloc(8 * sizeof *a); a[1] = l; printf(\"%d %d %d\\n\", (int)sizeof *a, (int)sizeof(struct node *), a[1]->key); } return 0; }"
case_ "arrays of arrays" "$T" "$H$M { struct node ***t = malloc(5 * sizeof *t); int j; for (i = 0; i < 5; i++) { t[i] = malloc(4 * sizeof *t[i]); for (j = 0; j < 4; j++) t[i][j] = cons(i * 10 + j, l); } printf(\"%d %d\\n\", t[4][3]->key, (*t[2]++)->key + t[2][0]->key); } return 0; }"
case_ "array handed to another file" "$T" "$H$A long far(struct node **, int); $M { struct node **a = arr(30); printf(\"%ld %ld\\n\", far(a, 30), far(a + 4, 3)); } return 0; }" "struct node { struct node *next; struct node *other; int key; }; long far(struct node **v, int n) { long s = 0; int i; for (i = 0; i < n; i++) s = s * 2 + v[i]->key + (v[i]->next == v[i ? i - 1 : 0]); return s; }"
case_ "swap through pointers to members" "$T" "$H void sw(struct node **a, struct node **b) { struct node *t = *a; *a = *b; *b = t; } $M { l->other = l->next->next; sw(&l->next, &l->other); sw(&l->next->next, &l->other->other); printf(\"%d %d %d\\n\", l->next->key, l->other->key, l->next->next == 0); } return 0; }"
case_ "arguments of main beside it" "$T" "#include <stddef.h>
$H int main(int argc, char **argv) { struct node *l = 0; char **names = malloc(4 * sizeof *names); int i; for (i = 0; i < 4; i++) names[i] = i < argc ? argv[0] : \"none\"; for (i = 0; i < 9; i++) l = cons(i, l); printf(\"%s %d %ld\\n\", names[3], names[0] == argv[0], sum(l)); return 0; }"
case_ "typedef of a pointer, member and array" "struct ent: taken, 24 -> 12" "#include <stdio.h>
#include <stdlib.h>
typedef struct ent { struct ent *next; int k; char *s; } *Ent; typedef struct tab { int n; Ent *a; } *Tab;
int main(void) { Tab t = malloc(sizeof *t); int i, s = 0; t->n = 7; t->a = (Ent *)malloc(7 * sizeof(Ent)); for (i = 0; i < 7; i++) t->a[i] = 0; for (i = 0; i < 40; i++) { Ent e = malloc(sizeof *e), *h = &t->a[i % 7]; while (*h && (*h)->k < 20) h = &(*h)->next; e->k = i; e->s = \"q\"; e->next = *h; *h = e; } for (i = 0; i < 7; i++) { Ent e; for (e = t->a[i]; e; e = e->next) s = (s * 3 + e->k) % 10007; } printf(\"%d\\n\", s); return 0; }"

# ---- refused ----
case_ "bytes read through char *" "$N" "$H$M { char *c = (char *)l; int z = 0; for (i = 0; i < (int)sizeof *l; i++) z += c[i] == 9; printf(\"%d %ld\\n\", z > 0, sum(l)); } return 0; }"
case_ "bytes read behind a void * parameter" "$N" "$H int h(void *p, int n) { unsigned char *c = p; int z = 0; while (n--) z += *c++ != 0; return z; } $M l->next = l->other = 0; l->key = 1; printf(\"%d\\n\", h(l, sizeof *l)); return 0; }"
case_ "bytes read two calls away" "$N" "$H int h(const void *p) { return ((const int *)p)[4]; } int g(void *q) { void *z = q; return h(z); } $M printf(\"%d\\n\", g(l)); return 0; }"
case_ "written to a file" "$N" "$H$M { FILE *f = tmpfile(); l->next = l->other = 0; fwrite(l, sizeof *l, 1, f); printf(\"%ld\\n\", ftell(f)); } return 0; }"
case_ "read from a file into raw memory" "$N" "$H$M { FILE *f = tmpfile(); char z[64] = {0}; void *b = malloc(64); struct node *q; z[16] = 7; fwrite(z, 1, 64, f); rewind(f); fread(b, 1, 64, f); q = b; printf(\"%d %d\\n\", q->key, q->next == 0); } return 0; }"
case_ "copied into a byte buffer" "$N" "$H$M { char b[64]; int k; memcpy(b, l, sizeof *l); memcpy(&k, b + 16, 4); printf(\"%d\\n\", k); } return 0; }"
case_ "copied into a buffer behind a void * parameter" "$N" "$H int rd(const void *v) { long b[8]; memcpy(b, v, sizeof(struct node)); return ((int *)b)[4]; } $M printf(\"%d\\n\", rd(l)); return 0; }"
case_ "copied behind void * parameters" "$N" "$H void cp(void *d, void *s, int n) { char *a = d, *b = s; while (n--) *a++ = *b++; } $M { long b[8]; cp(b, l, sizeof *l); printf(\"%d\\n\", ((int *)b)[4]); } return 0; }"
case_ "offsetof" "$N" "$H$M printf(\"%d %ld\\n\", (int)offsetof(struct node, key), sum(l)); return 0; }"
case_ "offset by hand" "$N" "$H$M printf(\"%d %ld\\n\", (int)(long)&((struct node *)0)->key, sum(l)); return 0; }"
case_ "filled with bytes" "$N" "$H$M memset(l, 255, sizeof *l); printf(\"%d\\n\", l->next == l->other); return 0; }"
case_ "size printed" "$N" "$H$M printf(\"%d %ld\\n\", (int)sizeof(struct node), sum(l)); return 0; }"
case_ "size printed by way of a variable" "$N" "$H$M { int z = sizeof(struct node), y; y = z * 2; printf(\"%d %ld\\n\", y, sum(l)); } return 0; }"
case_ "size printed by another function" "$N" "$H void show(int a, unsigned long z) { long k = z; printf(\"%ld\\n\", k + a); } $M show(1, sizeof *l); printf(\"%ld\\n\", sum(l)); return 0; }"
case_ "size kept in a member, printed later" "$N" "$H struct info { int n; long z; } in; $M { struct info *q = &in; q->z = sizeof(struct node); q->n = 1; printf(\"%ld\\n\", in.z); } return 0; }"
case_ "distance of two elements in bytes" "$N" "$H$M { struct node *a = malloc(5 * sizeof *a); char *e = (char *)(a + 3); a[3].key = 1; printf(\"%d %ld\\n\", (int)(e - (char *)a), sum(l)); } return 0; }"
case_ "distance of two array elements in bytes" "$T" "$H$M { struct node **a = malloc(5 * sizeof *a); char *e = (char *)(a + 3); a[3] = l; printf(\"%d %ld\\n\", (int)(e - (char *)a), sum(a[3])); } return 0; }"
case_ "distance in elements" "$T" "$H$M { struct node *a = malloc(5 * sizeof *a), *e = a + 3, **b = malloc(9 * sizeof *b), **g = b + 7; *g = l; printf(\"%d %d %ld\\n\", (int)(e - a), (int)(g - b), sum(*g)); } return 0; }"
case_ "size as a subscript" "$N" "$H int t[64]; $M { int z = sizeof(struct node); for (i = 0; i < 64; i++) t[i] = i * i; printf(\"%d %ld\\n\", t[z], sum(l)); } return 0; }"
case_ "size returned, then compared" "$N" "$H int zs(void) { return sizeof(struct node); } $M if (zs() == 24) puts(\"24\"); printf(\"%ld\\n\", sum(l)); return 0; }"
case_ "size through a pointer to an integer" "$N" "$H void put(int *p, int v) { *p = v; } $M { int z; put(&z, sizeof *l); printf(\"%d %ld\\n\", z, sum(l)); } return 0; }"
case_ "size used for memory only" "$T" "$H static long used; void *more(size_t n, int k) { size_t t = n * k; used += k; return calloc(1, t); } $M { struct node *a = more(sizeof *a, 5); int z = 5 * sizeof(struct node); memset(a, 0, z); a[4].next = l; printf(\"%ld %ld\\n\", used, sum(a + 4)); } return 0; }"
case_ "size compared" "$N" "$H$M if (sizeof(struct node) > 20) puts(\"big\"); printf(\"%ld\\n\", sum(l)); return 0; }"
case_ "pointer made from an integer" "$N" "$H$M { unsigned long a = (unsigned long)l; struct node *q = (struct node *)(a & ~7UL); printf(\"%ld\\n\", sum(q)); } return 0; }"
case_ "address computed as an integer, read as int" "$N" "$H int rd(unsigned long a) { unsigned long b = a + 16; int *p = (int *)b; return *p; } $M printf(\"%d %ld\\n\", rd((unsigned long)l), sum(l)); return 0; }"
case_ "address only hashed and printed as equal" "$T" "$H$M { unsigned long a = (unsigned long)l, b = (unsigned long)l->next; printf(\"%d %d %ld\\n\", a % 7 < 7, a != b, sum(l)); } return 0; }"
case_ "memory filled as integers, used as a structure" "$N" "$H$M { void *b = calloc(1, 64); struct node *q; ((int *)b)[4] = 77; q = b; printf(\"%d %ld\\n\", q->key, sum(l)); } return 0; }"
case_ "the same, filled in the allocation function" "$N" "$H void *mk(void) { int *b = calloc(1, 64); void *v; b[4] = 77; v = b; return v; } $M { struct node *q = mk(); printf(\"%d %ld\\n\", q->key, sum(l)); } return 0; }"
case_ "in a union" "$N" "$H union u { struct node n; long w[3]; }; $M { union u x; x.n = *l; x.w[2] = 5; printf(\"%d\\n\", x.n.key); } return 0; }"
case_ "cast to another structure" "$N" "$H struct look { long a, b; int k; }; $M printf(\"%d\\n\", ((struct look *)l)->k); return 0; }"
case_ "another structure through a void *" "$N" "$H struct look { long a, b; int k; }; int k(void *p) { struct look *q = p; return q->k; } $M printf(\"%d\\n\", k(l)); return 0; }"
case_ "member of another type through a void *" "$N" "$H$M { void *v = l; long *w = v; l->next = 0; printf(\"%ld\\n\", w[0]); } return 0; }"
case_ "requested packing" "$N" "$H struct __attribute__((packed)) pk { struct node n; char c; }; $M { struct pk *q = malloc(sizeof *q); q->n = *l; q->c = 1; printf(\"%d\\n\", q->n.key); } return 0; }"
case_ "volatile member" "struct v: not taken" "$H struct v { struct v *next; void *volatile x; }; $M { struct v *q = malloc(sizeof *q); q->next = q; q->x = l; printf(\"%d\\n\", q->next == q); } return 0; }"
case_ "variable arguments" "$N" "$H int f(int n, ...) { va_list a; struct node *p; va_start(a, n); p = va_arg(a, struct node *); va_end(a); return p->key; } $M printf(\"%d\\n\", f(1, l)); return 0; }"
case_ "different definitions in two files" "$N" "$H int other(void); $M printf(\"%ld %d\\n\", sum(l), other()); return 0; }" "#include <stdlib.h>
struct node { struct node *next; char c[40]; }; int other(void) { struct node *p = malloc(sizeof *p); p->next = 0; p->c[3] = 4; return p->c[3]; }"
case_ "the same memory under another name in another file" "$N" "$H int far(struct node *p); $M printf(\"%d\\n\", far(l)); return 0; }" "struct twin { struct twin *a, *b; int k; }; int far(struct twin *p) { return p->k; }"
case_ "function pointer cast" "$N" "$H int cmp(struct node *a, struct node *b) { return a->key - b->key; } $M { int (*f)(const void *, const void *) = (int (*)(const void *, const void *))cmp; printf(\"%d\\n\", f(l, l->next)); } return 0; }"
case_ "goes to code that is not here" "$N" "$H extern int puts(const char *); $M { setvbuf(stdout, 0, 2, 0); struct node *q = l; fputs((char *)\"x\", stdout); fwrite(&q->key, 4, 0, stdout); qsort(l, 1, sizeof *l, (int (*)(const void *, const void *))strcmp); printf(\"%ld\\n\", sum(l)); } return 0; }"
case_ "own malloc" "nothing taken: the program has its own" "$H static char a[100000]; static int u; void *malloc(size_t n) { void *p = a + u; u += (n + 15) / 16 * 16; return p; } void free(void *p) {} $M printf(\"%ld\\n\", sum(l)); return 0; }"
X=-lpthread; case_ "threads that build, pass on and free lists" "$T" "$H#include <pthread.h>
static struct node *box[4]; static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER; struct job { int n; struct node *got; long s; };
void *work(void *x) { struct job *j = x; struct node *l = 0, *o; int i, r; for (r = 0; r < 40; r++) { for (i = 0; i < 500; i++) l = cons(i, l); pthread_mutex_lock(&mu); o = box[r & 3]; box[r & 3] = l; pthread_mutex_unlock(&mu); l = 0; while (o) { struct node *t = o->next; j->s += o->key; free(o); o = t; } } j->got = cons(j->n, 0); return 0; }
$M { pthread_t t[4]; struct job jb[4]; long s = 0; memset(jb, 0, sizeof jb); for (i = 0; i < 4; i++) { jb[i].n = i; pthread_create(t + i, 0, work, jb + i); } for (i = 0; i < 4; i++) { pthread_join(t[i], 0); s += jb[i].s + jb[i].got->key; } for (i = 0; i < 4; i++) for (l = box[i]; l; l = l->next) s += l->key; printf(\"%ld\\n\", s); } return 0; }"
case_ "a thread's argument is another structure" "$N" "$H#include <pthread.h>
struct twin { long a, b; int k; }; void *t(void *x) { struct twin *w = x; w->k++; return 0; } $M { pthread_t h; pthread_create(&h, 0, t, l); pthread_join(h, 0); printf(\"%d\\n\", l->key); } return 0; }"
X="-fno-strict-aliasing"; case_ "-fno-strict-aliasing" "nothing taken: the inputs are not" "$H$M printf(\"%ld\\n\", sum(l)); return 0; }"; X=
case_ "nothing linked" "no linked data" "#include <stdio.h>
#include <stdlib.h>
struct s { char *a, *b; int k; }; int main(void) { struct s *p = malloc(sizeof *p); p->a = \"x\"; p->b = p->a; p->k = 2; printf(\"%s %d\\n\", p->b, p->k); return 0; }"

# ---- own allocation functions, calls through pointers, families, totals ----
P='printf("%ld\n", sum(l));'
case_ "own malloc with a check, also used for text" "$T" "$H long total; void *xm(size_t n) { void *p = malloc(n); if (!p) { puts(\"no memory\"); exit(1); } return p; }
int main(void) { struct node *l = 0, *q; char *s = xm(20); int i; strcpy(s, \"abc\"); for (i = 0; s[i]; i++) { q = xm(sizeof *q); q->next = l; q->other = q; q->key = s[i]; l = q; } $P printf(\"%d\\n\", l->other == l); return 0; }"
case_ "allocation through a function pointer, realloc style" "$T" "$H typedef void *(*Al)(void *ud, void *p, size_t o, size_t n); struct st { Al f; void *ud; long debt; }; static void *al(void *ud, void *p, size_t o, size_t n) { if (n == 0) { free(p); return 0; } return realloc(p, n); }
void *re(struct st *S, void *b, size_t o, size_t n) { void *nb = S->f(S->ud, b, o, n); if (nb == NULL && n > 0) { nb = S->f(S->ud, b, o, n); if (nb == NULL) return NULL; } S->debt = (S->debt + n) - o; return nb; }
int main(void) { struct st s = {al, 0, 0}; struct node *l = 0, *a; char *t = re(&s, 0, 0, 9); int i; strcpy(t, \"12345\"); for (i = 0; t[i]; i++) { struct node *q = re(&s, 0, 0, sizeof *q); q->next = l; q->other = 0; q->key = t[i]; l = q; }
a = re(&s, 0, 0, 2 * sizeof *a); a[0] = *l; a = re(&s, a, 2 * sizeof *a, 50 * sizeof *a); a[49] = a[0]; $P printf(\"%d %d\\n\", a[49].key, s.debt > 0); while (l) { a = l->next; re(&s, l, sizeof *l, 0); l = a; } re(&s, t, 9, 0); return 0; }"
case_ "own allocation function that looks at the bytes" "$N" "$H unsigned h; void *xm(size_t n) { unsigned char *p = malloc(n); return p; } void put(void *p) { unsigned char *c = p; h = h * 31 + c[8]; free(p); } $M l->next->other = 0; h = 0; put(l->next->next->next); printf(\"%u\\n\", h != 1); return 0; }"
case_ "allocation function that may return static memory" "struct node: " "$H static long pool[100]; long peek(void) { return pool[2]; } void *xm(size_t n, int c) { void *p = pool; if (c) p = malloc(n); return p; }
int main(void) { struct node *a = xm(sizeof *a, 0), *l = xm(sizeof *l, 1); a->next = 0; a->other = 0; a->key = 7; l->next = a; l->other = a; l->key = 1; $P printf(\"%d\\n\", (int)peek()); return 0; }"
case_ "static memory read as numbers behind an allocation function" "$N" "$H static long pool[100]; long peek(void) { return pool[1] == 0; } void *xm(size_t n, int c) { void *p = pool; if (c) p = malloc(n); return p; }
int main(void) { struct node *a = xm(sizeof *a, 0), *l = xm(sizeof *l, 1); a->next = 0; a->other = 0; a->key = 7; l->next = a; l->other = a; l->key = 1; $P printf(\"%ld\\n\", peek()); return 0; }"
case_ "choice between a new block and a kept one" "struct node: " "$H void *keep; void *pick(void *a, void *b, int c) { return c ? a : b; } $M keep = pick(l, l->next, 0); l->next->next->other = keep; printf(\"%d\\n\", l->next->next->other->key); return 0; }"
case_ "functions by type: each void * its own structure" "struct item: taken" "$H struct item { struct item *up; int v; }; typedef int (*F1)(void *); typedef long (*F2)(void *); int f1(void *p) { return ((struct item *)p)->up->v; } long f2(void *p) { return ((struct node *)p)->next->key; }
$M { struct item *a = malloc(sizeof *a), *b = malloc(sizeof *b); F1 g = f1; F2 h = f2; b->v = 3; b->up = 0; a->v = 1; a->up = b; if (l->key == 3) { g = 0; h = 0; } printf(\"%d %ld\\n\", g(a), h(l)); } return 0; }"
case_ "functions by type: the wrong structure" "$N" "$H struct twin { long a, b; int k; }; typedef int (*F1)(void *); int f1(void *p) { return ((struct twin *)p)->k; } $M { F1 g = f1; printf(\"%d\\n\", g(l)); } return 0; }"
case_ "function called through another type" "$N" "$H struct twin { long a, b; int k; }; typedef int (*F1)(void *); int f1(char *p) { return ((struct twin *)(void *)p)->k; } $M { F1 g = (F1)f1; printf(\"%d\\n\", g(l)); } return 0; }"
case_ "function kept as a void *" "$N" "$H struct twin { long a, b; int k; }; typedef int (*F1)(void *); int f1(char *p) { return ((struct twin *)(void *)p)->k; } $M { void *v = (void *)f1; F1 g = (F1)v; printf(\"%d\\n\", g(l)); } return 0; }"
case_ "variable arguments as void *" "$T" "$H int f(int n, ...) { va_list a; struct node *p; va_start(a, n); p = va_arg(a, void *); va_end(a); return p->next->key; } $M printf(\"%d\\n\", f(1, (void *)l)); return 0; }"
case_ "variable arguments as void *, another structure" "$N" "$H struct twin { long a, b; int k; }; int f(int n, ...) { va_list a; struct twin *p; va_start(a, n); p = va_arg(a, void *); va_end(a); return p->k; } $M printf(\"%d\\n\", f(1, (void *)l)); return 0; }"
K='struct obj { struct obj *next; int kind; }; struct num { struct obj *next; int kind; double v; }; struct pair { struct obj *next; int kind; struct obj *a, *b; }; struct obj *all;
struct obj *mk(int k, size_t n) { struct obj *o = malloc(n); o->next = all; o->kind = k; all = o; return o; }
int walk(void) { int s = 0; struct obj *o; for (o = all; o; o = o->next) { if (o->kind == 1) s = s * 3 + (int)((struct num *)o)->v; else s = s * 5 + ((struct pair *)o)->a->kind + ((struct pair *)o)->b->kind; } return s; }
void fill(void) { int i; for (i = 0; i < 6; i++) { struct num *n = (struct num *)mk(1, sizeof *n); struct pair *p; n->v = i; p = (struct pair *)mk(2, sizeof *p); p->a = (struct obj *)n; p->b = (struct obj *)p; } }'
case_ "common beginning, joined by a union" "struct pair: taken, 32 -> 1[26]" "$H$K union any { struct obj o; struct num n; struct pair p; }; int peek(union any *u) { return u->p.b->kind; } int main(void) { fill(); printf(\"%d %d\\n\", walk(), peek((union any *)all)); return 0; }"
case_ "a union object of a common beginning" "struct pair: not taken" "$H$K union any { struct obj o; struct num n; struct pair p; }; int main(void) { union any u; fill(); u.p.a = all; u.p.kind = 4; printf(\"%d %d\\n\", walk(), u.o.kind); return 0; }"
case_ "common beginning, only casts" "struct obj: taken, 16 -> 8" "$H$K int main(void) { fill(); printf(\"%d\\n\", walk()); return 0; }"
case_ "casts, but more alike behind the beginning" "struct aa: not taken" "$H struct aa { struct aa *x, *y; float f; struct aa *z; }; struct bb { struct aa *x, *y; int f; struct aa *z; }; int main(void) { struct aa *a = malloc(sizeof *a); struct bb *b = (struct bb *)a; a->x = a->y = a->z = a; printf(\"%d %d\\n\", b->z == a, b->x == a); return 0; }"
case_ "casts without a common beginning" "$N" "$H struct twin { long a, b; int k; }; $M printf(\"%d\\n\", ((struct twin *)l)->k); return 0; }"
case_ "list link inside, container by offsetof" "struct link: taken, 16 -> 8" "$H struct link { struct link *next, *prev; }; struct item { struct link k; int v; struct item *self; }; struct link h; int main(void) { struct link *p; int i, s = 0; h.next = h.prev = &h; for (i = 0; i < 7; i++) { struct item *t = malloc(sizeof *t); t->v = i; t->self = t; t->k.next = h.next; t->k.prev = &h; h.next->prev = &t->k; h.next = &t->k; }
for (p = h.next; p != &h; p = p->next) { struct item *t = (struct item *)((char *)p - offsetof(struct item, k)); s = s * 3 + t->self->v; } printf(\"%d\\n\", s); return 0; }"
case_ "offsetof printed" "$N" "$H$M printf(\"%d %ld\\n\", (int)offsetof(struct node, key), sum(l)); return 0; }"
case_ "text behind the last member" "struct str: taken" "$H struct str { struct str *next, *alt; int n; char t[1]; }; int main(void) { struct str *l = 0, *q; int i; for (i = 0; i < 8; i++) { q = malloc(offsetof(struct str, t) + 10); sprintf(q->t, \"s%d\", i); q->n = i; q->next = q->alt = l; l = q; } for (i = 0; l; l = l->alt) i = i * 3 + l->t[1] + l->n; printf(\"%d\\n\", i); return 0; }"
case_ "text behind the structure, not by offsetof" "struct str: not taken" "$H struct str { struct str *next, *alt; int n; }; int main(void) { struct str *l = 0, *q; int i; for (i = 0; i < 8; i++) { q = malloc(sizeof *q + 10); sprintf((char *)(q + 1), \"s%d\", i); q->n = i; q->next = q->alt = l; l = q; } for (i = 0; l; l = l->alt) i = i * 3 + ((char *)(l + 1))[1] + l->n; printf(\"%d\\n\", i); return 0; }"
case_ "running total of sizes" "$T" "$H struct st { size_t total, debt; } G; void *xm(size_t n) { G.total += n; return malloc(n); } void done(void *p, size_t n) { G.total -= n; free(p); } $M { struct node *q = xm(sizeof *q); q->next = l; q->other = l; q->key = 9; l = q; if (G.total > 100000) puts(\"much\"); $P l = l->next; done(q, sizeof *q); printf(\"%d\\n\", (int)G.total); } return 0; }"
case_ "running total used as an offset" "$N" "$H static long pos; long at[9]; static char buf[4000]; $M { for (i = 0; i < 3; i++) { memcpy(buf + pos, &l->key, 4); at[i] = pos; pos += sizeof(struct node); } printf(\"%ld %ld\\n\", at[2], sum(l)); } return 0; }"
case_ "running total in a file header" "$N" "$H struct hd { long total; int n; } h; $M { unsigned char *c = (unsigned char *)&h; int s = 0; h.total += sizeof(struct node); h.n = 1; for (i = 0; i < (int)sizeof h; i++) s = s * 7 + c[i]; printf(\"%d %ld\\n\", s, sum(l)); } return 0; }"
case_ "size in a hash" "$N" "$H static unsigned long hv; $M hv = hv * 31 + sizeof(struct node); hv = hv * 31 + sizeof(struct node); printf(\"%lu %ld\\n\", hv, sum(l)); return 0; }"
case_ "total modulo something" "$N" "$H static unsigned long t; $M t += sizeof(struct node); t += sizeof(struct node); printf(\"%lu %ld\\n\", t % 7, sum(l)); return 0; }"
case_ "stepping from one member to the next structure" "$N" "$H$M { struct node *a = calloc(4, sizeof *a); int *k = &a[0].key, *q = k; a[2].key = 6; printf(\"%d %ld\\n\", q[12], sum(l)); } return 0; }"
case_ "address of a member, used as it is" "$T" "$H void up(int *k) { *k += 2; } $M { int *k = &l->key; up(k); up(&l->next->key); *k = *k * 2; printf(\"%ld\\n\", sum(l)); } return 0; }"
case_ "address through a union, as a number" "$N" "$H$M { union { struct node *p; long v; } u; u.p = l; printf(\"%d\\n\", *(int *)(u.v + 16)); } return 0; }"
case_ "number into a union, out as a pointer" "$N" "$H struct twin { long a, b; int k; }; $M { union { struct twin *p; long v; } u; u.v = (long)l; printf(\"%d\\n\", u.p->k); } return 0; }"
case_ "tagged value with a pointer and a number" "$T" "$H struct val { int tag; union { struct node *p; void *q; long v; } u; }; struct val st[4]; int top; void pn(long v) { st[top].tag = 1; st[top++].u.v = v; } void pp(struct node *p) { st[top].tag = 2; st[top++].u.p = p; }
$M pn((long)l & 0); pp(l); pn(7); printf(\"%ld %d %ld\\n\", st[0].u.v, st[1].u.p->key, st[2].u.v); return 0; }"
case_ "a slot for anything, read as a type that is never made" "$N" "$H struct twin { long a, b; int k; }; struct slot { int tag; void *p; }; struct slot *S; int rd(void) { struct twin *t = S->p; return t->k; } $M S = malloc(sizeof *S); S->p = l; printf(\"%d\\n\", rd()); return 0; }"
case_ "pointer type with a name, arrays of it, old-style parameters" "$T" "$H typedef struct node *NP; struct two { NP *v; int n; struct two *next; }; int far(a, k) NP a; int k; { NP b = a; return b->key + a->next->key * k; }
NP back(a) register NP a; { return a; } $M { struct two *t = malloc(sizeof *t); t->next = 0; t->n = 10; t->v = malloc(10 * sizeof(NP)); for (i = 0; i < 10; i++, l = l->next) t->v[i] = l; printf(\"%d %d %ld\\n\", far(t->v[2], 3), back(t->v[4])->key, sum(t->v[0])); } return 0; }"
case_ "table walked by a size written as a number" "$N" "$H$M { struct node *a = calloc(3, sizeof *a); char *e = (char *)a; a[2].key = 9; printf(\"%d\\n\", ((struct node *)(e + 24 * 2))->key); } return 0; }"
case_ "the same through a variable" "$N" "$H$M { struct node *a = calloc(3, sizeof *a); char *e = (char *)a; int es = 24; a[2].key = 9; for (i = 0; i < 2; i++) e += es; printf(\"%d\\n\", ((struct node *)e)->key); } return 0; }"
case_ "table walked by sizeof, in a general function" "$T" "$H void *at(void *b, int i, unsigned long es) { return (char *)b + i * es; } $M { struct node *a = calloc(3, sizeof *a); a[2].key = 9; a[2].next = l; printf(\"%d %ld\\n\", ((struct node *)at(a, 2, sizeof *a))->key, sum(a + 2)); } return 0; }"
case_ "type name small for an array, wide in a refused structure" "struct tab: taken" "$H struct keep { struct keep *next; int k; }; struct tab { struct keep *v[3]; struct tab *next; }; int far(struct keep *p); int main(void) { struct keep *a = calloc(1, sizeof *a), *b = calloc(1, sizeof *b); struct tab *t = calloc(1, sizeof *t); a->next = b; b->k = 4; t->v[0] = t->v[1] = t->v[2] = a; t->next = t; printf(\"%d %d %d\\n\", far(t->next->v[2]), ((unsigned char *)a)[0] != 1, (int)sizeof(struct keep)); return 0; }" "typedef struct keep *KP; struct keep { KP next; int k; }; struct tab { KP v[3]; struct tab *next; }; int far(KP p) { return p->next->k; } int far2(struct tab *t) { return t->v[1]->k; }"
case_ "_Generic" "$T" "$H#define KEY(x) _Generic((x), struct node *: ((struct node *)(x))->key, long: 5, default: 7)
#define SAME(p, c) _Generic(0 ? (p) : (void *)1, const void *: (const char *)(c), default: c)
$M { char b[9] = \"abc\"; const char *q = \"xbc\"; printf(\"%d %d %s %s %ld\\n\", KEY(l), KEY((long)i), SAME(b, strchr(b, 98)), SAME(q, strchr(q, 99)), sum(l)); } return 0; }"
case_ "a layout looked at inside _Generic" "$N" "$H#define AT4(x) _Generic((x), struct node *: ((int *)(x))[4], default: 7)
$M printf(\"%d\\n\", AT4(l)); return 0; }"
case_ "nested designators" "$T" "$H struct box { int a[3]; struct { struct node *p; int k; } in[2]; struct node n; }; $M { struct box b = { .a[1] = 4, .in[1].p = l, .in[0].k = 2, .n.key = 9, .n.next = l }; struct box c[2] = { [1].in[0].p = l->next, [0].n.other = l, };
printf(\"%d %d %d %d %d %d %ld\\n\", b.a[1], b.in[1].p->key, b.in[0].k, b.n.next->key + b.n.key, c[1].in[0].p->key, c[0].n.other == l, sum(l)); } return 0; }"
case_ "volatile number in it" "struct v: taken" "$H struct v { struct v *next, *o; volatile int k; }; $M { struct v *q = malloc(sizeof *q); q->next = q; q->o = q; q->k = 3; printf(\"%d\\n\", q->next->o->k); } return 0; }"
case_ "a slot for anything: kept, compared, not read" "$T" "$H struct slot { int tag; void *p; }; struct file { long h; int k; }; struct slot *S; void push(int t, void *p) { S->tag = t; S->p = p; } int fk(void) { return S->tag == 2 ? ((struct file *)S->p)->k : -1; }
$M { struct file f; S = malloc(sizeof *S); f.k = 8; push(1, l); printf(\"%d %d\\n\", fk(), S->p == (void *)l); push(2, &f); printf(\"%d %ld\\n\", fk(), sum(l)); } return 0; }"

# ---- an 8-byte array of pointers (on the stack) gets past the types into a place whose arrays are on the heap elsewhere ----
MT='struct mat { int n; struct node **v; struct mat *next; }; struct other3 { int n; struct node **w; long z; };
struct mat *mk(struct node *l, int n) { struct mat *m = malloc(sizeof *m); int i; m->n = n; m->next = m; m->v = malloc(n * sizeof *m->v); for (i = 0; i < n; i++) m->v[i] = l; return m; }
long all(struct mat *m) { long s = 0; int i; for (i = 0; i < m->n; i++) s = s * 5 + m->v[i]->key; return s; }'
arr() { case_ "a stack array into a member: $1" "struct mat: $2" "$H$MT $3 $M { struct mat *m = mk(l, 5), *k = mk(l, 3); struct node *st[3] = {l, l, l}, **sp = st; int j; printf(\"%ld \", all(m)); m->n = 3; $4 printf(\"%ld %ld\\n\", all(m), all(k)); } return 0; }"; }
arr "byte by byte" "" "" 'char *w = (char *)&m->v, *r = (char *)&sp; for (j = 0; j < (int)sizeof sp; j++) w[j] = r[j];'
arr "memcpy of the pointer" "" "" 'memcpy(&m->v, &sp, sizeof sp);'
arr "memcpy in a function" "" 'void put(void *to, const void *from, unsigned long n) { memcpy(to, from, n); }' 'put(&m->v, &sp, sizeof sp);'
arr "through a char buffer" "" "" '{ char b[8]; memcpy(b, &sp, 8); memcpy(&m->v, b, 8); }'
arr "two members of a union" "taken" 'union u2 { struct node **p, **q; };' '{ union u2 x; x.p = sp; m->v = x.q; }'
arr "structures in a union" "taken" 'union u3 { struct { struct node **a; } x; struct { struct node **b; } y; };' '{ union u3 x; x.x.a = sp; m->v = x.y.b; }'
arr "written as another structure" "" 'void set(void *p, struct node **v) { struct other3 *t = p; t->n = 3; t->w = v; }' 'set(m, sp);'
# (and the array itself, copied as what it is, stays small)
case_ "arrays copied by memcpy" "struct mat: taken" "$H$MT $M { struct mat *m = mk(l, 5); struct node **z = malloc(3 * sizeof *z); memcpy(z, m->v, 3 * sizeof *z); m->v = z; m->n = 3; printf(\"%ld\\n\", all(m)); } return 0; }"

# ---- off means off ----
W=$T0
printf '%s%s printf("%%ld\\n", sum(l)); return 0; }\n' "$H" "$M" > $W/a.c
$R 60 $G $W/a.c -o $W/d >/dev/null 2>&1; [ -x $W/d ] && nm $W/d | grep -q gpucc_p32 && ok "on by default" || bad "on by default"
$R 60 $G -fptr32 $W/a.c -o $W/d >/dev/null 2>&1; nm $W/d | grep -q gpucc_p32 && ok "-fptr32: on" || bad "-fptr32: on"
$R 60 $G -O0 $W/a.c -o $W/d0 >/dev/null 2>&1; [ -x $W/d0 ] && ! nm $W/d0 | grep -q gpucc_p32 && ok "-O0: off" || bad "-O0: off"
$R 60 $G -fno-ptr32 $W/a.c -o $W/n >/dev/null 2>&1; $R 60 $G -c $W/a.c -o $W/c.o >/dev/null 2>&1; $R 60 $G -fno-ptr32 -c $W/a.c -o $W/c0.o >/dev/null 2>&1
! nm $W/n | grep -q gpucc_p32 && ok "-fno-ptr32: ordinary malloc" || bad "-fno-ptr32"
cmp -s $W/c.o $W/c0.o && ok "-c: not the whole program, same object" || bad "-c"
$R 60 $G $W/c0.o $W/a.c -o $W/o >/dev/null 2>&1; [ ! -x $W/o ] || ! nm $W/o | grep -q gpucc_p32 && ok "with an object file: nothing taken" || bad "with an object file"
exit $fail
