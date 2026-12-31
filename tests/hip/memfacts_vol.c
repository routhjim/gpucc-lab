// `volatile` (docs/facts.md): every read and write of a volatile object stays. Checked on the object
// code by tests/hip/memfacts_vol.py: the functions named v<N>_... must contain exactly N instructions
// with a memory operand outside the frame, and p<N>_... show that the same code without the qualifier
// does lose its repeated accesses.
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
