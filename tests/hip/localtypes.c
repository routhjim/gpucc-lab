#include <stdio.h>
#include <stddef.h>
/* Names of types made in blocks: typedefs, tags and enumerators, used by structures of the block and hiding outer ones. */
#define NI __attribute__((noinline))
#define P(n, e) printf("%s %ld\n", n, (long)(e))
typedef int T; typedef short Sh; struct s { int a; };
NI int sib(void) { int r = 0; { struct s { char a[9]; }; r = sizeof(struct s); } { struct s { long a; }; r = r * 10 + sizeof(struct s); } struct s v; { struct q { struct s t, *n; }; r = r * 100 + sizeof(struct q); } return r * 10 + sizeof v; }
NI int nest(void) { struct s { short a; }; int r; { struct s { char a[9]; }; r = sizeof(struct s); } struct s v; return r * 10 + sizeof v; }
NI int fwd(void) { struct s; struct p { struct s *q; }; struct s { char a[9]; } v; struct p w = {&v}; v.a[8] = 3; return sizeof *w.q * 10 + w.q->a[8]; }
enum e { A = 1 }; NI int enu(void) { int r; { enum e { A = 5, B }; r = A * 10 + B; } return r * 10 + A; }
NI int id(long x) { return (int)x; }
NI int par(void) { typedef long W; typedef int (*G)(W); int (*h)(W, W *) = 0; struct s { int (*f)(W); G g; } v = {id, id}; W y = 7; return v.f(y) * 100 + v.g(y + 1) * 10 + (h == 0) + (int)sizeof v; }
NI long f1(void) { typedef long T; struct s { T a, b; }; struct s v = {1, 1L << 40}; return sizeof v + (v.b >> 36); }
NI long f2(void) { typedef char T; struct s { T a, b; }; struct s v = {1, 2}; return sizeof v * 10 + v.b; }
NI long f3(void) { struct s { T a, b; }; struct s v = {1, 2}; return sizeof v * 10 + v.b; }
NI long f4(int n) { typedef struct { long x; } Q; struct s { Q q[2]; int n; }; struct s v[3]; v[n].q[1].x = 5; v[n].n = 6; return (char *)&v[n].n - (char *)v; }
NI long f5(long T) { struct s { long a; } v = {T}; return v.a + sizeof T; }
NI long f6(int n) { int s = 0; switch (n) { case 1: { typedef long Z; struct s { Z z; char c; }; s = sizeof(struct s); break; } default: { typedef short Z; struct s { Z z; char c; }; s = sizeof(struct s); } } return s; }
NI long f7(void) { typedef long W; int r = ({ typedef short W; struct s { W a, b; }; sizeof(struct s); }); struct s { W a, b; }; return r * 100 + sizeof(struct s); }
NI long f8(void) { typedef long Sh; static struct s { Sh a; char c; } v = {1L << 33, 2}; return (v.a >> 32) + sizeof v; }
NI long f9(void) { typedef struct { int a, b; } Pair; struct list { Pair p; struct list *n; } a = {{1, 2}, 0}, b = {{3, 4}, &a}; long s = 0; for (struct list *l = &b; l; l = l->n) s = s * 10 + l->p.a * l->p.b; return s; }
NI long g1(void) { typedef float V[4]; typedef union { V v; long l[2]; } U; struct s { U u; V w; int k; } x; x.u.v[3] = 2; x.w[1] = 3; x.k = 4; return sizeof x + x.u.v[3] + x.w[1] + x.k; }
NI long g2(void *p) { typedef struct { char tag; double d; } R; struct s { R r[2]; }; return ((struct s *)p)->r[1].d; }
NI long g4(void) { typedef int (*Cmp)(long, long); struct ops { Cmp c; const char *nm; }; struct ops o = {0, "x"}; return sizeof o + o.nm[0]; }
NI long g5(void) { struct T { T T; } x = {3}; typedef struct T T; struct k { T a, b; } y; y.b = x; return y.b.T + sizeof y; }
NI long g6(void) { int x = 2; { typedef long x; struct s { x a; }; return sizeof(struct s) + sizeof(x); } }
NI long g7(void) { typedef struct fw Fw; struct fw { long a, b, c; }; struct s { Fw f; }; return sizeof(struct s); }
typedef short O; typedef struct { char c[3]; } OS; struct tag { int a; };
static void blocks(void) {
  { typedef long W; struct l2 { W a, b; }; P("long", sizeof(struct l2)); struct l2 v = {1L << 40, 2}; P("longval", v.a >> 38); }
  { typedef char C; struct s { C a, b; C c[5]; }; P("char", sizeof(struct s)); struct s v; v.a = 300; P("charval", v.a); }
  { typedef double D; struct s { D a; float f; }; struct s v = {1.5, 2.5f}; P("dbl", v.a * 2 + v.f * 2); P("dbls", sizeof v); }
  { typedef struct { int k; char c[5]; } T; struct s { T t; long l; }; struct s v; v.t.k = 4; v.t.c[4] = 7; v.l = 9; P("st", sizeof v); P("stv", v.t.k + v.t.c[4] + v.l); P("sto", offsetof(struct s, l)); }
  { typedef struct { int k; } T; typedef T *TP; struct s { TP p; T **q; }; T t = {5}; TP x = &t; struct s v = {x, &x}; P("ptr", v.p->k + (*v.q)->k); P("ptrs", sizeof v); }
  { typedef int A[3]; struct s { A a; char c; }; struct s v = {{1, 2, 3}, 4}; P("arr", sizeof v); P("arrv", v.a[2] + v.c); typedef A AA[2]; struct q { AA m; }; struct q w; w.m[1][2] = 8; P("arr2", sizeof w); P("arr2v", w.m[1][2]); }
  { typedef int F(int); typedef int (*FP)(const char *); struct s { F *f; FP g; }; struct s v; v.g = puts; P("fn", sizeof v); v.g("called"); }
  { typedef unsigned char U; union u { U b[4]; unsigned w; }; union u v; v.w = 0x01020384; P("un", v.b[0]); P("uns", sizeof v); }
  { typedef long O; struct s { O a; }; P("hide", sizeof(struct s)); { typedef char O; struct s2 { O a; }; P("hide2", sizeof(struct s2)); } struct s3 { O a; }; P("hide3", sizeof(struct s3)); }
  { struct s { O a; }; P("outer", sizeof(struct s)); }
  { typedef long OS; struct s { OS a; }; P("hides", sizeof(struct s)); P("cast", (OS)3); P("sz", sizeof(OS)); P("sz2", sizeof(OS[3])); P("szp", sizeof(OS *)); }
  { struct s { OS a; }; P("outers", sizeof(struct s)); }
  { struct tag { char a; }; struct s { struct tag t; }; P("tag", sizeof(struct s)); typedef struct tag G; struct s2 { G t; }; P("tag2", sizeof(struct s2)); }
  { typedef struct tag G; struct s { G t, *n; }; P("tago", sizeof(struct s)); }
  { typedef long W; W x = (struct { W a; W b; }){1, 1L << 35}.b; P("cl", x >> 33); P("cls", sizeof(struct { W a; char c; })); P("inl", sizeof(struct { struct { W a; } i; W b; })); }
  { typedef unsigned W; struct s { W a : 3, b : 30; W c; }; struct s v = {7, 1, 2}; P("bf", sizeof v); P("bfv", v.a); }
  { typedef enum { X = 4, Y } E; struct s { E e; char c; }; struct s v = {Y, 1}; P("en", v.e + sizeof v); }
  { typedef struct n { struct n *nx; long v; } N; struct l { N a, *h; }; N q = {0, 3}; struct l v; v.a = q; v.h = &q; P("rec", sizeof v); P("recv", v.a.v + v.h->v); }
  { typedef struct { union { int i; char c[12]; }; } T; struct s { T t; char z; }; struct s v; v.t.c[11] = 6; P("anon", sizeof v); P("anonv", v.t.c[11]); }
  { typedef const volatile long CL; struct s { CL a; volatile CL *p; }; P("cv", sizeof(struct s)); typedef __typeof__(1.0) TD; struct s2 { TD d; char c; }; P("tof", sizeof(struct s2)); }
  for (int i = 0; i < 1; i++) { typedef long long L; struct s { char c; L l; }; P("for", sizeof(struct s)); }
  }
int main(void) {
  blocks(); P("sib", sib()); P("nest", nest()); P("fwd", fwd()); P("enu", enu()); P("par", par());
  P("f1", f1()); P("f2", f2()); P("f3", f3()); P("f4", f4(1)); P("f5", f5(4)); P("f6", f6(1)); P("f6b", f6(2)); P("f7", f7()); P("f8", f8()); P("f9", f9()); P("g1", g1()); double d[4] = {1, 2, 3, 4}; P("g2", g2(d)); P("g4", g4()); P("g5", g5()); P("g6", g6()); P("g7", g7()); return 0; }
