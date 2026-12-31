"""The hand-written variants of the Olden programs: text replacements applied to copies of the sources
(benchmarks/ is not part of the repository). Every `old` must occur exactly once.

base  as shipped, plus a checksum of the results where the program does not print them
pf    software prefetching on one core
ra    a helper that only reads ahead (warms the shared L3), 1..3 helpers
par   independent calls or iterations at the same time, 2..4 threads
"""
RT = '#include "rt.h"\n'
V = {}

# ------------------------------------------------------------------ treeadd
TA = ("node.c", "    result = TreeAdd (root);", "    result = %s;")
def end(t): return t
V["treeadd"] = dict(args=["24"], small=["18"], common=[
    ("node.c", '#include "tree.h"', '#include "tree.h"\n' + RT + "static int ta_top(tree_t *);"),
    ("node.c", "    result = TreeAdd (root);\n}", '    result = ta_top (root);\n}\nih_mark("main");'),
    ("node.c", "{ int i; for (i = 0; i < 100; ++i)", 'ih_mark("build"); { int i; for (i = 0; i < 20; ++i)')],
  base="static int ta_top(tree_t *t) { return TreeAdd(t); }\n",
  pf="""static int walk(tree_t *t) { tree_t *l, *r; int s; if (!t) return 0; l = t->left; r = t->right;
  __builtin_prefetch(r); __builtin_prefetch((char *)t + 512); s = walk(l); s += walk(r); return s + t->val; }
static int ta_top(tree_t *t) { return walk(t); }
""",
  ra="""static tree_t *ch[1 << 14]; static int nch; static long cur, claim, sink[8 * 16];
static void split(tree_t *t, int d) { if (!d) { ch[nch++] = t; return; } split(t->left, d - 1); split(t->right, d - 1); }
static int upper(tree_t *t, int d) { if (!d) return 0; return t->val + upper(t->left, d - 1) + upper(t->right, d - 1); }
static int warm1(tree_t *t) { return t ? warm1(t->left) + warm1(t->right) + 1 : 0; }
static void warm(void *x) { long i, c; for (;;) { c = IH_GET(cur); if (c >= nch) return; i = ih_claim(&claim, c + 1); if (i >= nch) return;
  while (i > IH_GET(cur) + 12) ih_pause(); if (i > IH_GET(cur)) sink[16 * ih_tid()] += warm1(ch[i]); } }
static int ta_top(tree_t *t) { int s = 0, i, h[3], k; if (!nch) split(t, 11); IH_PUB(cur, 0); IH_PUB(claim, 1);
  for (k = 0; k < ih_n; k++) h[k] = ih_fork(warm, 0);
  for (i = 0; i < nch; i++) { IH_PUB(cur, i); s += TreeAdd(ch[i]); }
  IH_PUB(cur, nch); for (k = 0; k < ih_n; k++) if (h[k] >= 0) ih_join(h[k]); return s + upper(t, 11); }
""",
  par="""typedef struct { tree_t *t; int d, r; } ta_job; static int tap(tree_t *, int);
static void ta_run(void *p) { ta_job *j = p; j->r = tap(j->t, j->d); }
static int tap(tree_t *t, int d) { ta_job j; int l; if (!d || !t) return TreeAdd(t); j.t = t->right; j.d = d - 1;
  IH_PAIR(ta_run, &j, l = tap(t->left, d - 1)); return l + j.r + t->val; }
static int ta_top(tree_t *t) { return tap(t, 6); }
""", tail="node.c")

# ------------------------------------------------------------------ perimeter
V["perimeter"] = dict(args=["11"], small=["9"], common=[
    ("main.c", "extern int dealwithargs(int argc, char * argv[]);", RT + "static int pe_top(QuadTree, int); static int ct_top(QuadTree);\nextern int dealwithargs(int argc, char * argv[]);"),
    ("main.c", "  count=CountTree(tree);", '  ih_mark("build"); count=ct_top(tree);'),
    ("main.c", "#else\n  count=perimeter(tree,4096);\n#endif", '#else\n  count=pe_top(tree,4096); ih_mark("main");\n#endif')],
  base="static int pe_top(QuadTree t, int s) { return perimeter(t, s); }\nstatic int ct_top(QuadTree t) { return CountTree(t); }\n",
  pf="""static int ct(QuadTree t) { QuadTree a = t->nw, b = t->ne, c = t->sw, d = t->se; if (!a && !b && !c && !d) return 1;
  __builtin_prefetch(b); __builtin_prefetch(c); __builtin_prefetch(d); return ct(a) + ct(b) + ct(c) + ct(d); }
static int pe(QuadTree t, int s) { if (t->color != grey) return perimeter(t, s); __builtin_prefetch(t->sw); __builtin_prefetch(t->se); __builtin_prefetch(t->ne); __builtin_prefetch(t->nw);
  { int r = pe(t->sw, s / 2); r += pe(t->se, s / 2); r += pe(t->ne, s / 2); return r + pe(t->nw, s / 2); } }
static int pe_top(QuadTree t, int s) { return pe(t, s); }
static int ct_top(QuadTree t) { return ct(t); }
""",
  ra="""static struct { QuadTree t; int s; } ch[1 << 15]; static int nch; static long cur, claim, sink[8 * 16];
static void split(QuadTree t, int s, int d) { if (!d || t->color != grey) { ch[nch].t = t; ch[nch++].s = s; return; }
  split(t->sw, s / 2, d - 1); split(t->se, s / 2, d - 1); split(t->ne, s / 2, d - 1); split(t->nw, s / 2, d - 1); }
static int warm1(QuadTree t) { return t->color == grey ? warm1(t->sw) + warm1(t->se) + warm1(t->ne) + warm1(t->nw) : 1; }
static void warm(void *x) { long i, c; for (;;) { c = IH_GET(cur); if (c >= nch) return; i = ih_claim(&claim, c + 1); if (i >= nch) return;
  while (i > IH_GET(cur) + 12) ih_pause(); if (i > IH_GET(cur)) sink[16 * ih_tid()] += warm1(ch[i].t); } }
static int go(QuadTree t, int s, int what) { int r = 0, i, h[3], k; nch = 0; split(t, s, 6); IH_PUB(cur, 0); IH_PUB(claim, 1);
  for (k = 0; k < ih_n; k++) h[k] = ih_fork(warm, 0);
  for (i = 0; i < nch; i++) { IH_PUB(cur, i); r += what ? CountTree(ch[i].t) : perimeter(ch[i].t, ch[i].s); }
  IH_PUB(cur, nch); for (k = 0; k < ih_n; k++) if (h[k] >= 0) ih_join(h[k]); return r; }
static int pe_top(QuadTree t, int s) { return go(t, s, 0); }
static int ct_top(QuadTree t) { return go(t, 0, 1); }
""",
  par="""typedef struct { QuadTree t; int s, d, r; } pe_job; static int pep(QuadTree, int, int); static int ctp(QuadTree, int);
static void pe_run(void *p) { pe_job *j = p; j->r = pep(j->t, j->s, j->d); } static void ct_run(void *p) { pe_job *j = p; j->r = ctp(j->t, j->d); }
#define FOUR(run, self) { pe_job a, b, c; int r; a.s = b.s = c.s = s / 2; a.d = b.d = c.d = d - 1; a.t = t->se; b.t = t->ne; c.t = t->nw; \\
  IH_PAIR(run, &a, IH_PAIR(run, &b, IH_PAIR(run, &c, r = self))); return r + a.r + b.r + c.r; }
static int pep(QuadTree t, int s, int d) { if (!d || t->color != grey) return perimeter(t, s); FOUR(pe_run, pep(t->sw, s / 2, d - 1)) }
static int ctp(QuadTree t, int d) { int s = 0; if (!d || t->color != grey) return CountTree(t); FOUR(ct_run, ctp(t->sw, d - 1)) }
static int pe_top(QuadTree t, int s) { return pep(t, s, 6); }
static int ct_top(QuadTree t) { return ctp(t, 6); }
""", tail="main.c")

# ------------------------------------------------------------------ bisort
V["bisort"] = dict(args=["3000000"], small=["250000"], common=[
    ("bitonic.c", '#include "proc.h"', '#include "proc.h"\n' + RT + "static int bs_top(HANDLE *, int, int); static int hgt(HANDLE *h) { int n = 0; for (; h; h = h->left) n++; return n; }\n"),
    ("bitonic.c", "  sval=Bisort(h,sval,0);", '  ih_mark("build"); sval=bs_top(h,sval,0); ih_mark("main");'),
    ("bitonic.c", "  sval=Bisort(h,sval,1);", '  ih_mark("out"); sval=bs_top(h,sval,1); ih_mark("main");')],
  base="static int bs_top(HANDLE *h, int s, int d) { return Bisort(h, s, d); }\n",
  pf="static int bs_top(HANDLE *h, int s, int d) { return Bisort(h, s, d); }\n",
  pf_edits=[("bitonic.c", "      elementexchange = ((lv > rv) ^ dir);", "      __builtin_prefetch(pll); __builtin_prefetch(plr); __builtin_prefetch(prl); __builtin_prefetch(prr);\n      elementexchange = ((lv > rv) ^ dir);")],
  ra="""static long stop, sink[8 * 16]; static int warm1(HANDLE *h) { return h && !IH_GET(stop) ? warm1(h->left) + warm1(h->right) + 1 : 0; }
static void warm(void *x) { sink[16 * ih_tid()] += warm1(x); }
static int bsr(HANDLE *root, int spr, int dir, int h, HANDLE *nxt) {
  if (h == 14) { int s; IH_PUB(stop, 0); s = nxt ? ih_fork(warm, nxt) : -1; spr = Bisort(root, spr, dir); if (s >= 0) { IH_PUB(stop, 1); ih_join(s); } return spr; }
  if (h < 14) return Bisort(root, spr, dir);
  root->value = bsr(root->left, root->value, dir, h - 1, root->right); spr = bsr(root->right, spr, !dir, h - 1, nxt ? nxt->left : 0); return Bimerge(root, spr, dir); }
static int bs_top(HANDLE *h, int s, int d) { return bsr(h, s, d, hgt(h), 0); }
""",
  par="""typedef struct { HANDLE *h; int s, d, n, r; } bs_job; static int bsp(HANDLE *, int, int, int); static int bmp(HANDLE *, int, int, int);
static void bs_run(void *p) { bs_job *j = p; j->r = bsp(j->h, j->s, j->d, j->n); } static void bm_run(void *p) { bs_job *j = p; j->r = bmp(j->h, j->s, j->d, j->n); }
static int bmp(HANDLE *root, int spr, int dir, int n) { bs_job j; if (n < 12) return Bimerge(root, spr, dir);
  spr = BimergeTop(root, spr, dir); j.h = root->right; j.s = spr; j.d = dir; j.n = n - 1;
  IH_PAIR(bm_run, &j, root->value = bmp(root->left, root->value, dir, n - 1)); return j.r; }
static int bsp(HANDLE *root, int spr, int dir, int n) { bs_job j; if (n < 10) return Bisort(root, spr, dir);
  j.h = root->right; j.s = spr; j.d = !dir; j.n = n - 1; IH_PAIR(bs_run, &j, root->value = bsp(root->left, root->value, dir, n - 1)); return bmp(root, j.r, dir, n); }
static int bs_top(HANDLE *h, int s, int d) { return bsp(h, s, d, hgt(h)); }
""", top_split=True, tail="bitonic.c")

# ------------------------------------------------------------------ health
V["health"] = dict(args=["10", "40", "1"], small=["6", "60", "1"], common=[
    ("health.c", '#include "health.h"', '#include "health.h"\n' + RT + "static void si_top(struct Village *);\n"),
    ("health.c", "  for (i = 0; i < max_time; i++) {", '  ih_mark("build");\n  for (i = 0; i < max_time; i++) {'),
    ("health.c", "    sim(top);\n  }", '    si_top(top);\n  } ih_mark("main");')],
  base="static void si_top(struct Village *v) { sim(v); }\n",
  pf="static void si_top(struct Village *v) { sim(v); }\n",
  pf_edits=[("health.c", "  val[0] = sim(village->forward[0]);\n  h = &village->hosp;", """  val[0] = sim(village->forward[0]);
  h = &village->hosp; __builtin_prefetch(h->inside.forward); __builtin_prefetch(h->assess.forward); __builtin_prefetch(h->waiting.forward);"""),
    ("health.c", "    p = list->patient;\n    t = p->time_left;\n    p->time_left = t - 1;\n    if (p->time_left == 0) {\n      t = village->hosp.free_personnel;", "    p = list->patient; __builtin_prefetch(list->forward); if (list->forward) __builtin_prefetch(list->forward->patient);\n    t = p->time_left;\n    p->time_left = t - 1;\n    if (p->time_left == 0) {\n      t = village->hosp.free_personnel;"),
    ("health.c", "    i = village->hosp.free_personnel;\n    p = list->patient;", "    i = village->hosp.free_personnel;\n    p = list->patient; if (list->forward) { __builtin_prefetch(list->forward->forward); __builtin_prefetch(list->forward->patient); }")],
  ra="""static struct Village **vs; static long nv, cur, claim, sink[8 * 16];
static void coll(struct Village *v) { int i; if (!v) return; for (i = 3; i >= 0; i--) coll(v->forward[i]); vs[nv++] = v; }
static long wl(struct List *l) { long s = 0; for (; l; l = l->forward) s += l->patient->time_left; return s; }
static void warm(void *x) { long i, c; for (;;) { c = IH_GET(cur); if (c >= nv - 8) return; i = ih_claim_by(&claim, c + 8, 8); if (i >= nv) return;
  while (i > IH_GET(cur) + 4000) ih_pause(); for (c = i + 8; i < c && i < nv; i++) { struct Hosp *h = &vs[i]->hosp; if (i > IH_GET(cur)) sink[16 * ih_tid()] += wl(h->inside.forward) + wl(h->assess.forward) + wl(h->waiting.forward); } } }
static void si_top(struct Village *v) { int h[3], k; if (!vs) { vs = malloc(sizeof *vs * 3000000); coll(v); } IH_PUB(cur, 0); IH_PUB(claim, 1);
  for (k = 0; k < ih_n; k++) h[k] = ih_fork(warm, 0);
  sim(v); IH_PUB(cur, nv); for (k = 0; k < ih_n; k++) if (h[k] >= 0) ih_join(h[k]); }
""", ra_edits=[("health.c", "  val[0] = sim(village->forward[0]);\n  h = &village->hosp;", "  val[0] = sim(village->forward[0]);\n  h = &village->hosp; IH_PUB(cur, cur + 1);"),
    ("health.c", "static void si_top(struct Village *);", "static void si_top(struct Village *); static long cur;")],
  par="""typedef struct { struct Village *v; struct List *r; int d; } si_job;
static void si_run(void *p) { si_job *j = p; j->r = simp(j->v, j->d); }
static struct List *simp(struct Village *v, int d) { si_job a, b, c; struct List *val[4]; if (!d || !v) return sim(v);
  a.d = b.d = c.d = d - 1; a.v = v->forward[3]; b.v = v->forward[2]; c.v = v->forward[1];
  IH_PAIR(si_run, &a, IH_PAIR(si_run, &b, IH_PAIR(si_run, &c, val[0] = simp(v->forward[0], d - 1)))); val[3] = a.r; val[2] = b.r; val[1] = c.r; return sim_rest(v, val); }
static void si_top(struct Village *v) { simp(v, 4); }
""", par_edits=[("health.c", "static void si_top(struct Village *);", "static void si_top(struct Village *); static struct List *simp(struct Village *, int), *sim_rest(struct Village *, struct List **);"),
    ("health.c", "  val[0] = sim(village->forward[0]);\n  h = &village->hosp;", """  val[0] = sim(village->forward[0]);
  return sim_rest(village, val);
}
static struct List *sim_rest(struct Village *village, struct List **val)
{
  int i, label; struct Patient *patient; struct List *l, *up; struct Hosp *h;
  h = &village->hosp;""")], tail="health.c")

# ------------------------------------------------------------------ mst
GROUP = """#define G 16
static BlueReturn BlueRule(Vertex inserted, Vertex vlist) {   /* 16 look-ups at a time, one pointer hop of each per round */
  BlueReturn rv; Vertex tmp, prev = 0, g[G]; HashEntry e[G]; int j[G], k, n, live, first = 1; unsigned key = (unsigned)inserted;
  rv.dist = 999999; if (!vlist) return rv;
  for (tmp = vlist; tmp;) {
    for (n = 0; tmp && n < G; prev = tmp, tmp = tmp->next) { if (tmp == inserted) { prev->next = tmp->next; tmp = prev; continue; } g[n++] = tmp; __builtin_prefetch(tmp->edgehash); }
    for (k = 0; k < n; k++) { Hash h = g[k]->edgehash; j[k] = h->mapfunc(key); __builtin_prefetch(&h->array[j[k]]); }
    for (k = 0; k < n; k++) { e[k] = g[k]->edgehash->array[j[k]]; __builtin_prefetch(e[k]); }
    do for (live = k = 0; k < n; k++) if (e[k] && e[k]->key != key) { e[k] = e[k]->next; __builtin_prefetch(e[k]); live = 1; } while (live);
    for (k = 0; k < n; k++) { int d = e[k] ? (int)e[k]->entry : 0, d2 = g[k]->mindist; if (!d) printf("Not found\\n"); else if (d < d2) g[k]->mindist = d2 = d;
      if (first || d2 < rv.dist) { rv.vert = g[k]; rv.dist = d2; first = 0; } }
  }
  return rv; }
"""
V["mst"] = dict(args=["4000"], small=["600"], common=[
    ("main.c", '#include "mst.h"', '#include "mst.h"\n' + RT),
    ("main.c", "  dist = ComputeMst(graph,NumNodes,size);", '  ih_mark("build"); dist = ComputeMst(graph,NumNodes,size); ih_mark("main");')],
  base="", pf="", ra="", par="",
  pf_edits=[("main.c", "static BlueReturn BlueRule(Vertex inserted, Vertex vlist) \n", GROUP + "static BlueReturn BlueRule_old(Vertex inserted, Vertex vlist) \n")],
  ra_edits=[("main.c", "static BlueReturn BlueRule(Vertex inserted, Vertex vlist) \n", """static long cur, claim, sink[8 * 16]; static Vertex va[8192]; static int nva; static Vertex ins;
static void warm(void *x) { long i, c; for (;;) { c = IH_GET(cur); if (c >= nva) return; i = ih_claim_by(&claim, c + 8, 8); if (i >= nva) return;
  while (i > IH_GET(cur) + 1000) ih_pause(); for (c = i + 8; i < c && i < nva; i++) if (i > IH_GET(cur)) sink[16 * ih_tid()] += (long)HashLookup((unsigned)ins, va[i]->edgehash); } }
static BlueReturn BlueRule_old(Vertex, Vertex);
static BlueReturn BlueRule(Vertex inserted, Vertex vlist) { BlueReturn r; int h[3], k; Vertex t; if (!ih_n) return BlueRule_old(inserted, vlist);
  for (nva = 0, t = vlist; t; t = t->next) va[nva++] = t; ins = inserted; IH_PUB(cur, 0); IH_PUB(claim, 1);
  for (k = 0; k < ih_n; k++) h[k] = ih_fork(warm, 0); r = BlueRule_old(inserted, vlist); IH_PUB(cur, nva); for (k = 0; k < ih_n; k++) if (h[k] >= 0) ih_join(h[k]); return r; }
static BlueReturn BlueRule_old(Vertex inserted, Vertex vlist) 
"""), ("main.c", "      count++;", "      count++; IH_PUB(cur, count);")],
  par_edits=[("main.c", "static BlueReturn BlueRule(Vertex inserted, Vertex vlist) \n", """static Vertex va[8192]; static int nva; static Vertex ins; static BlueReturn part[256];
static void chunk(void *x, int c) { int i = c * 64, e = i + 64 < nva ? i + 64 : nva; BlueReturn r; r.dist = 0x7fffffff; r.vert = 0;
  for (; i < e; i++) { Vertex t = va[i]; int d2 = t->mindist, d = (int)HashLookup((unsigned)ins, t->edgehash); if (!d) printf("Not found\\n"); else if (d < d2) t->mindist = d2 = d;
    if (d2 < r.dist) { r.dist = d2; r.vert = t; } } part[c] = r; }
static BlueReturn BlueRule(Vertex inserted, Vertex vlist) { BlueReturn r; Vertex t, p = 0; int c, n; r.dist = 999999; if (!vlist) return r;
  for (nva = 0, t = vlist; t; t = t->next) if (t == inserted) p->next = t->next; else { va[nva++] = t; p = t; }
  ins = inserted; n = (nva + 63) / 64; ih_for(n, chunk, 0); r = part[0]; for (c = 1; c < n; c++) if (part[c].dist < r.dist) r = part[c]; return r; }
static BlueReturn BlueRule_old(Vertex inserted, Vertex vlist) 
""")], tail="main.c")

# ------------------------------------------------------------------ em3d (compute_nodes only: the rest is a search that nothing here helps)
SUM = """static double chk(node_t *n) { double s = 0; for (; n; n = n->next) s += *n->value; return s; }
"""
V["em3d"] = dict(args=["2048", "1000", "125"], small=["256", "100", "125"], common=[
    ("main.c", '#include "make_graph.h"', '#include "make_graph.h"\n' + RT + SUM),
    ("main.c", "  compute_nodes(graph->e_nodes[0]);\n  compute_nodes(graph->h_nodes[0]);", '  ih_mark("build"); for (i = 0; i < 20; i++) { compute_nodes(graph->e_nodes[0]);\n  compute_nodes(graph->h_nodes[0]); } ih_mark("main"); printf("%a %a\\n", chk(graph->e_nodes[0]), chk(graph->h_nodes[0]));')],
  base="", pf="", ra="", par="",
  pf_edits=[("em3d.c", "      other_value = localnode->from_values[i];\n      coeff = localnode->coeffs[i];\n\n", "      other_value = localnode->from_values[i]; __builtin_prefetch(localnode->from_values[i + 24]); __builtin_prefetch(localnode->from_values[i + 25]);\n      coeff = localnode->coeffs[i];\n\n")],
  ra_edits=[("em3d.c", "void compute_nodes(nodelist)", """#include "rt.h"
static long cur; static double sink[8 * 16];
static void warm(void *x) { node_t *n = x; long i = 0; for (; n; n = n->next, i++) { int k; double s = 0; if (i <= IH_GET(cur)) continue; while (i > IH_GET(cur) + 64) ih_pause();
  if (i % ih_n != ih_tid() - 1) continue; for (k = 0; k < n->from_count; k++) if (n->from_values[k]) s += *n->from_values[k]; for (k = 0; k < n->from_count; k += 8) s += n->coeffs[k]; sink[16 * ih_tid()] += s; } }
static void compute_old(node_t *);
void compute_nodes(node_t *n) { int h[3], k; IH_PUB(cur, 0); for (k = 0; k < ih_n; k++) h[k] = ih_fork(warm, n); compute_old(n); IH_PUB(cur, 1L << 40); for (k = 0; k < ih_n; k++) if (h[k] >= 0) ih_join(h[k]); }
static void compute_old(nodelist)"""), ("em3d.c", "    localnode = nodelist;", "    localnode = nodelist; IH_PUB(cur, cur + 1);")],
  par_edits=[("em3d.c", "void compute_nodes(nodelist)", """#include "rt.h"
static node_t *va[65536]; static void compute_old(node_t *);
static void one(void *x, int c) { int i = c * 16, e = i + 16 < *(int *)x ? i + 16 : *(int *)x; for (; i < e; i++) { node_t t = *va[i]; t.next = 0; compute_old(&t); } }
void compute_nodes(node_t *n) { int m = 0; for (; n; n = n->next) va[m++] = n; ih_for((m + 15) / 16, one, &m); }
static void compute_old(nodelist)""")], tail="main.c")

# ------------------------------------------------------------------ bh
V["bh"] = dict(args=["40000", "30"], small=["3000", "4"], common=[
    ("newbh.c", "nodeptr cp_free_list = NULL;", RT + "nodeptr cp_free_list = NULL;"),
    ("newbh.c", "extern int EventCount;", "extern int EventCount; void ih_mark(const char *);"),
    ("newbh.c", "  computegrav(t, nstep);\n", '  ih_mark("tree"); computegrav(t, nstep); ih_mark("main");\n'),
    ("newbh.c", "  /* t2 = mclock(); */", '  { bodyptr b; double s = 0, w = 1; for (b = t->bodytab[0]; b; b = Next(b)) { s += w * (Pos(b)[0] + 3 * Pos(b)[1] + 7 * Pos(b)[2]) + Phi(b); w = w * 1.0001 > 9 ? 1 : w * 1.0001; } printf("%a\\n", s); }')],
  base="", par="",
  par_edits=[("newbh.c", "  while (q!=NULL) {\n    gravstep(rsize, rt, q, nstep, dthf);\n    q=Proc_Next(q);\n    i++;\n  }", """  { static bodyptr va[1 << 20]; gv_job j; for (; q; q = Proc_Next(q)) va[i++] = q;
    j.rs = rsize; j.rt = rt; j.n = i; j.va = va; ih_for((i + 63) / 64, gv_chunk, &j); }"""),
    ("newbh.c", "void grav(real rsize, nodeptr rt, bodyptr bodies, int nstep, real dthf)\n", """typedef struct { real rs; nodeptr rt; bodyptr *va; int n; } gv_job;
static void gv_chunk(void *x, int c) { gv_job *j = x; int i = c * 64, e = i + 64 < j->n ? i + 64 : j->n; for (; i < e; i++) hackgrav(j->va[i], j->rs, j->rt); }
void grav(real rsize, nodeptr rt, bodyptr bodies, int nstep, real dthf)
""")], tail="newbh.c")

# ------------------------------------------------------------------ power: P and Q are file-scope scratch variables, one compiled copy per thread
V["power"] = dict(args=[], small=[], common=[
    ("main.c", '#include "power.h"', '#include "power.h"\n' + RT),
    ("main.c", "  while (!finished) {", '  ih_mark("build");\n  while (!finished) {'),
    ("main.c", "  } /* while */", '  } ih_mark("main"); printf("%a %a\\n", r->D.P, r->D.Q);')],
  base="", par="",
  par_edits=[("compute.c", "void Compute_Tree(Root r) {", """#ifndef CLONE
typedef Demand cl_fn(Lateral, double, double, double, double); extern cl_fn Compute_Lateral_1, Compute_Lateral_2, Compute_Lateral_3;
static cl_fn *cl[4] = { Compute_Lateral, Compute_Lateral_1, Compute_Lateral_2, Compute_Lateral_3 };
typedef struct { Root r; Demand a[NUM_FEEDERS]; } pw_job;
#include "rt.h"
static void pw(void *x, int i) { pw_job *j = x; double tr = j->r->theta_R, ti = j->r->theta_I; j->a[i] = cl[ih_tid()](j->r->feeders[i], tr, ti, tr, ti); }
void Compute_Tree(Root r) { pw_job j; Demand t; int i; j.r = r; ih_for(NUM_FEEDERS, pw, &j); t.P = t.Q = 0; for (i = 0; i < NUM_FEEDERS; i++) { t.P += j.a[i].P; t.Q += j.a[i].Q; } r->D = t; }
#endif
void Compute_Tree_old(Root r) {""")], clones=("compute.c", ["Compute_Lateral", "Compute_Branch", "Compute_Leaf", "Compute_Tree_old", "optimize_node", "find_g", "find_h", "find_gradient_f",
    "find_gradient_g", "find_gradient_h", "find_dd_grad_f", "make_orthogonal"]), tail="main.c")

# ------------------------------------------------------------------ tsp
V["tsp"] = dict(args=["2048000"], small=["30000", "4", "1"], common=[
    ("main.c", '#include "tsp.h"', '#include "tsp.h"\n' + RT),
    ("main.c", "  tsp(t,conquer_thresold, NumNodes);", '  ih_mark("build"); t = tsp(t,conquer_thresold, NumNodes); ih_mark("main"); { Tree u = t; double s = 0, w = 1; int k = 0; do { s += w * u->x + u->y; w = w > 9 ? 1 : w * 1.0001; k++; u = u->next; } while (u != t); printf("%d %a\\n", k, s); }')],
  base="", par="",
  par_edits=[("tsp.c", "/* Compute TSP for the tree t -- use conquer for problems <= sz */\nTree tsp(", """#include "rt.h"
typedef struct { Tree t, r; int sz, np; } ts_job; static void ts_run(void *p) { ts_job *j = p; j->r = tsp(j->t, j->sz, j->np); }
Tree tsp("""), ("tsp.c", "  leftval = tsp(left,sz,nproc_2);\n", ""),
    ("tsp.c", "  rightval = tsp(right,sz,nproc_2);", """  if (t->sz < 5000) { leftval = tsp(left,sz,nproc_2); rightval = tsp(right,sz,nproc_2); }
  else { ts_job j; j.t = right; j.sz = sz; j.np = nproc_2; IH_PAIR(ts_run, &j, leftval = tsp(left,sz,nproc_2)); rightval = j.r; }""")], tail="main.c")

# ------------------------------------------------------------------ voronoi: the free list of edges becomes one list per thread
V["voronoi"] = dict(args=["1000000", "20", "32", "7"], small=["20000", "20", "32", "7"], common=[
    ("newvor.c", '#include "defines.h"', '#include "defines.h"\n' + RT),
    ("newvor.c", "    edge=build_delaunay_triangulation(point.v,extra.v);", '    ih_mark("build"); edge=build_delaunay_triangulation(point.v,extra.v); ih_mark("main");')],
  base="", par="",
  par_edits=[("newvor.c", "EDGE_PAIR build_delaunay(VERTEX_PTR tree, VERTEX_PTR extra)\n", """EDGE_PAIR build_delaunay(VERTEX_PTR tree, VERTEX_PTR extra);
typedef struct { VERTEX_PTR t, x; EDGE_PAIR r; } vo_job; static void vo_run(void *p) { vo_job *j = p; j->r = build_delaunay(j->t, j->x); }
static int big(VERTEX_PTR t) { int n = 0; for (; t; t = t->left) n++; return n >= 9; }
EDGE_PAIR build_delaunay(VERTEX_PTR tree, VERTEX_PTR extra)
"""), ("newvor.c", "	delright = build_delaunay(tree->right,extra);\n	delleft = build_delaunay(tree->left, tree);\n", """	if (!big(tree)) { delright = build_delaunay(tree->right,extra); delleft = build_delaunay(tree->left, tree); }
	else { vo_job j; j.t = tree->right; j.x = extra; IH_PAIR(vo_run, &j, delleft = build_delaunay(tree->left, tree)); delright = j.r; }
"""), ("newvor.c", "QUAD_EDGE next_edge, avail_edge;", "QUAD_EDGE next_edge, avail_[8 * 16];\n#define avail_edge avail_[16 * ih_tid()]")], tail="newvor.c")


def sources(prog, variant):
    """{file: text} edits for a variant; `tail` text is appended to the main file."""
    d = V[prog]
    ed = list(d["common"]) + list(d.get(variant + "_edits", []))
    if prog == "bisort" and variant == "par":        # split Bimerge into its walk and its two recursive calls
        ed.append(("bitonic.c", "  if ((root->left != NIL))\n    { \n      int value;", "  return spr_val;\n}\nint Bimerge(HANDLE *root, int spr_val, int dir)\n{ HANDLE *rl, *rr; spr_val = BimergeTop(root, spr_val, dir);\n  if ((root->left != NIL))\n    { \n      int value;"))
        ed.append(("bitonic.c", "/********************/\nBimerge(root,spr_val,dir)", "/********************/\nBimergeTop(root,spr_val,dir)"))
    return ed, (d["tail"], d[variant])

# treeadd again with its nodes scattered over the heap, as after a long life of the program: as shipped, malloc hands
# them out in the order of the walk and the hardware prefetcher does everything
_t = V["treeadd"]
V["treeadd-sc"] = dict(_t, dir="treeadd", args=["21"], common=_t["common"] + [
    ("par-alloc.c", "tree_t *TreeAlloc (int level, int lo, int proc) {", """static tree_t *pool; static unsigned used, mask;
static void *scattered(int level) { if (!pool) { pool = (tree_t *)calloc(1u << level, 32); mask = (1u << level) - 1; } return (char *)pool + 32 * (size_t)(used++ * 0x9E3779B1u & mask); }
tree_t *TreeAlloc (int level, int lo, int proc) {"""), ("par-alloc.c", "malloc(sizeof(tree_t))", "scattered(level)"), ("par-alloc.c", '#include "tree.h"', '#include "tree.h"\nextern void *calloc(unsigned long, unsigned long);')])
