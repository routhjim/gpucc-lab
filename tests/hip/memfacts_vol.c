// `volatile` (docs/facts.md): every read and write of a volatile object stays. Checked on the object
// code by tests/hip/memfacts_vol.py: the functions named v<N>_... must contain exactly N instructions
// with a memory operand outside the frame, and p<N>_... show that the same code without the qualifier
// does lose its repeated accesses. o<N>_...: N accesses whose displacements grow (the source reads them in
// that order). c<N>_...: N accesses with a conditional jump between the first and the last one.
struct V { int x; volatile int y; };
typedef volatile int vint;
typedef vint vint2;
struct W { vint2 w; int plain; };
extern volatile int vg;
extern int *volatile vgp;
int v2_ptr(volatile int *p) { int a = *p; int b = *p; return a + b; }
int v2_field(struct V *v) { int a = v->y; int b = v->y; return a + b; }
int v2_typedef(vint *p) { return *p + *p; }
int v2_typedef2(struct W *q) { return q->w + q->w; }
int v2_cast(int *p) { return *(volatile int *)p + *(volatile int *)p; }
void v2_store(volatile int *p) { *p = 1; *p = 2; }
void v2_store_field(struct V *v) { v->y = 1; v->y = 2; }
int v3_store_load(volatile int *p, int a) { *p = a; int b = *p; return b + *p; }
int v3_wait(volatile int *p) { int n = 0; while (*p == 0) n += *p; return n; }   // (the loop test is emitted twice)
int v2_typeof(int *q) { __typeof__(vg) *p = (__typeof__(vg) *)q; return *p + *p; }
int v2_global(void) { return vg + vg; }
int v2_global_ptr(void) { return *vgp + 1; }   // the pointer is volatile: read it; what it points to is read once
int v3_member_then_plain(struct V *v) { int a = v->y; int b = v->x; int c = v->x; return a + v->y + b + c; }
int v2_auto(struct V *v) { __auto_type q = &v->y; return *q + *q; }
// may_alias types: no type class, so a store through another type may change what they read
typedef int __attribute__((may_alias)) aint;
typedef float afloat __attribute__((__may_alias__));
struct __attribute__((may_alias)) MA { int ma_x; };
int v3_may_alias(aint *q, float *f) { int a = *q; *f = 1.0f; return a + *q; }
float v3_may_alias_behind(afloat *q, int *i) { float a = *q; *i = 1; return a + *q; }
int v3_may_alias_struct(struct MA *m, float *f) { int a = m->ma_x; *f = 1.0f; return a + m->ma_x; }
int p2_no_may_alias(int *q, float *f) { int a = *q; *f = 1.0f; return a + *q; }
int p1_ptr(int *p) { int a = *p; int b = *p; return a + b; }
void p1_store(int *p) { *p = 1; *p = 2; }
int p1_store_load(int *p, int a) { *p = a; int b = *p; return b + *p; }
int p1_member(struct V *v) { int a = v->x; int b = v->x; return a + b; }
int p1_same_names(struct W *q) { return q->plain + q->plain; }
extern int spacer1(int, int, int, int);   // (places are marked in blocks of 8 tokens: keep the next one away from the p functions)
// the combiner (docs/combiner.md): a volatile read may become an operand, but two do not change places, ...
struct R { volatile int st, data, ctl; volatile unsigned short h; volatile unsigned char b; };
int o2_cmp(volatile int *p) { int a = p[0]; int b = p[1]; return a < b; }
int o2_branch(struct R *r, int x) { int a = r->st; int b = r->data; if (a == b) x += 3; return x; }
int o3_sum(struct R *r) { int a = r->st, b = r->data, c = r->ctl; return (a - b) ^ c; }
int o2_test(struct R *r) { int s = r->st; int d = r->data; return (s & 4) ? d : -d; }
// ... none is run where the source does not run it, ...
int c2_and(volatile int *p, int r) { if (*p >= 3 && *p < 9) r = r + 1; return r; }
int c2_member(struct R *r, int n) { if (r->st > 1 && r->st < n) n = n * 2 + 1; return n; }
// ... each keeps its width (checked by the count of the accesses at that width), and none is merged with its neighbours
unsigned v4_bytes(volatile unsigned char *p) { return ((unsigned)p[0] << 24) | ((unsigned)p[1] << 16) | ((unsigned)p[2] << 8) | ((unsigned)p[3]); }
extern int spacer2(int, int, int, int);
unsigned p1_bytes(unsigned char *p) { return ((unsigned)p[0] << 24) | ((unsigned)p[1] << 16) | ((unsigned)p[2] << 8) | ((unsigned)p[3]); }
extern int spacer3(int, int, int, int);
int w32_flag(volatile int *p) { return (*p & 1) != 0; }
int w32_low(volatile unsigned *p) { return (unsigned char)*p; }
int w16_test(struct R *r) { return (r->h & 0x80) ? 5 : 9; }
int w8_eq(struct R *r) { return r->b == 7; }
void w32_put(volatile int *p) { *p = 0; }
// constants through a stepped volatile pointer: every store stays, in order
void o4_steps(volatile int *p) { *p++ = 1; *p++ = 0; *p++ = 7; *p++ = 1; }
