"""Random functions that operate on linked lists, for the fuzzers (fuzz_ranges.py, fuzz_mem.py): insert, unlink, `p = p->next->next`,
reverse, splice, move, pointers to the link itself, free behind the unlink; every list is walked and its nodes are added up after
a few steps and at the end. A freed node is overwritten first, so a link that still leads to it is found."""
HEAD = """#include <stdlib.h>
struct L { struct L *next; int key; struct L *prev; unsigned long v; };
struct M { unsigned long v; unsigned short h; struct M *next; int key; };
static unsigned long lsum; static long lnodes;
#define LGEN(T) \\
__attribute__((noinline)) static struct T *new##T(int k, struct T *n) { struct T *p = calloc(1, sizeof *p); p->key = k; p->v = k * 77ul; p->next = n; lnodes++; return p; } \\
__attribute__((noinline)) static void rel##T(struct T *p) { lnodes--; lsum = lsum * 3 + p->key; memset(p, 0x5a, sizeof *p); free(p); } \\
__attribute__((noinline)) static void chk##T(const struct T *p) { int n = 0; for (; p; p = p->next) { lsum = lsum * 31 + p->key + p->v; if (++n > 5000) { puts("a list without end"); exit(3); } } lsum += n; } \\
static struct T *cut##T(struct T **w) { struct T *q = *w; if (q) *w = q->next; return q; } \\
static void push##T(struct T **w, struct T *q) { q->next = *w; *w = q; } \\
static struct T *last##T(struct T *p) { while (p && p->next) p = p->next; return p; }
LGEN(L) LGEN(M)"""
def func(R, name):
    T = R.choice("LM"); nh = R.choice([1, 2, 4, 7, 10]); H = [f"h{i}" for i in range(nh)]; o = []
    o.append(f"__attribute__((noinline)) static void {name}(unsigned long a) {{\n    struct {T} *q, *p, *r, **w; int i;")
    for i, h in enumerate(H): o.append(f"    struct {T} *{h} = 0; for (i = 0; i < {R.choice([0, 1, 2, 3, 5, 9])} + (int)(a >> ({i} & 3) & 3); i++) {h} = new{T}(i * {R.randrange(1, 9)} + {i}, {h});")
    for x in range(R.choice([6, 15, 40, 80])):
        h, g = R.choice(H), R.choice(H); k = R.randrange(21); c = R.randrange(2, 6); d = R.randrange(c)
        o.append("    " + {
            0: f"if ({h} && {h}->next) {{ q = {h}->next; {h}->next = q->next; rel{T}(q); }}",
            1: f"if ({h}) {{ q = {h}; {h} = {h}->next; rel{T}(q); }}",
            2: f"for (w = &{h}; *w && (*w)->key % {c} != {d};) w = &(*w)->next; if (*w) {{ q = *w; *w = q->next; rel{T}(q); }}",
            3: f"{h} = new{T}({R.randrange(99)}, {h});",
            4: f"if ({h}) {h}->next = new{T}({R.randrange(99)}, {h}->next);",
            5: f"{{ w = &{h}; while (*w) w = &(*w)->next; *w = new{T}({R.randrange(99)}, 0); }}",
            6: f"for (r = 0, p = {h}; p; p = q) {{ q = p->next; p->next = r; r = p; }} {h} = r;",
            7: f"if ({h} && {h}->next && {h}->next->next) {{ q = {h}->next; {h}->next = {h}->next->next; rel{T}(q); }}",
            8: f"if ({h} && {h}->next) {{ q = {h}; {h} = {h}->next; q->next = 0; p = last{T}({h}); p->next = q; }}",
            9: f"if ({h} != {g}) {{ if ({h}) {{ last{T}({h})->next = {g}; {g} = 0; }} }}",
            10: f"q = {h}; {h} = {g}; {g} = q;",
            11: f"if ({h} && {h} != {g}) {{ q = {h}; {h} = q->next; q->next = {g}; {g} = q; }}",
            12: f"for (p = {h}; p; p = p->next) {{ p->v = p->v * 3 + p->key; p->key ^= {c}; }}",
            13: f"if ({h} && {h}->next) {{ q = {h}->next; {h}->next = q->next; q->next = {h}; {h} = q; }}",
            14: f"for (p = {h}; p && p->next; p = p->next) if (p->next->key % {c} == {d}) {{ q = p->next; p->next = q->next; rel{T}(q); if (!p->next) break; }}",
            15: f"q = cut{T}(&{h}); if (q) {{ q->key += {c}; push{T}(&{g}, q); }}",
            16: f"for (p = {h}; p && p->next; p = p->next->next) {{ i = p->key; p->key = p->next->key; p->next->key = i; }}",
            17: f"for (i = 0, p = {h}; p; p = p->next ? p->next->next : 0) i += p->key; lsum += i;",
            18: f"chk{T}({h});",
            19: f"if ({h} && (q = {h}->next) && q->next) {{ {h}->next = q->next; q->next = q->next->next; {h}->next->next = q; }}",
            20: f"for (w = &{h}; (q = *w);) if (q->key & 1) {{ *w = q->next; rel{T}(q); }} else w = &q->next;"}[k])
    for h in H: o.append(f"    chk{T}({h}); while ({h}) {{ q = {h}->next; rel{T}({h}); {h} = q; }}")
    return "\n".join(o) + "\n}"
def call(name): return f'    lsum = 1; for (int i = 0; i < 8; i++) {name}(i * 5); printf("{name} %lx %ld\\n", lsum, lnodes);'
