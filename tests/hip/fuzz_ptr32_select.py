#!/usr/bin/env python3
"""Random whole programs against the selection of small pointers (docs/ptr32.md, src/ptr32_select.hpp).
Each program has a few structures that point to each other and does ordinary things with them. Some programs also look at the
layout of a structure: bytes, offsets, sizes, another type for the same memory, hidden behind variables, parameters, members,
results, function pointers or a second file. gcc says what each must print; a structure taken wrongly prints
something else. Every program runs with data low and with all of it in the overflow window.
    tests/hip/fuzz_ptr32_select.py [--seeds N] [--start S] [--keep DIR] [gpucc]"""
import argparse, os, random, re, subprocess, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SC = {"int": (4, 4), "char": (1, 1), "long": (8, 8), "short": (2, 2), "double": (8, 8), "unsigned": (4, 4)}

class St:
    def __init__(s, r, i, n):
        s.name = f"S{i}"; s.f = []; s.ptr = []                         # (name, kind, target, count)
        s.f.append(("next", "p", i, 0)); s.f.append(("key", "int", 0, 0))
        for k in range(r.randint(1, 5)):
            c = r.random()
            if c < .5: s.f.append((f"p{k}", "p", r.randrange(n), 0))
            elif c < .6: s.f.append((f"v{k}", "v", 0, 0))
            elif c < .7: s.f.append((f"a{k}", "a", r.randrange(n), r.randint(2, 3)))
            elif c < .75: s.f.append((f"c{k}", "s", 0, 0))
            else: s.f.append((f"x{k}", r.choice(list(SC)), 0, 0))
        r.shuffle(s.f)
    def text(s):
        o = []
        for n, k, t, c in s.f: o.append(f"struct S{t} *{n};" if k == "p" else f"void *{n};" if k == "v" else f"const char *{n};" if k == "s" else f"struct S{t} *{n}[{c}];" if k == "a" else f"{k} {n};")
        return f"struct {s.name} {{ {' '.join(o)} }};"
    def off(s, want=None):                                              # layout with 8-byte pointers
        at = 0; al = 1
        for n, k, t, c in s.f:
            z, a = SC.get(k, (8 * max(c, 1), 8)); at = (at + a - 1) // a * a
            if n == want: return at
            at += z; al = max(al, a)
        return (at + al - 1) // al * al
    def ptrs(s): return [x for x in s.f if x[1] == "p"]

class Gen:
    def __init__(g, seed):
        g.r = random.Random(seed); r = g.r; g.n = r.randint(1, 4); g.S = [St(r, i, g.n) for i in range(g.n)]; g.fn = []; g.main = []; g.id = 0; g.two = r.random() < .3; g.far = []; g.traps = []
    def new(g, p): g.id += 1; return f"{p}{g.id}"
    def base(g):
        r = g.r
        for i, s in enumerate(g.S):
            N = s.name; al = r.choice([f"malloc(sizeof(struct {N}))", f"calloc(1, sizeof *p)", f"get(sizeof(struct {N}))", f"malloc(sizeof *p)", f"xget(sizeof *p)", f"xget(sizeof *p)", f"re(0, 0, sizeof *p)", f"re(0, 0, sizeof *p)", f"grow(xget(4), sizeof *p)", f"last(xget(sizeof *p))"])
            g.fn.append(f"struct {N} *mk{i}(int k, struct {N} *n) {{ struct {N} *p = {al}; memset(p, 0, sizeof *p); p->key = k; p->next = n; return p; }}")
            links = [x for x in s.ptrs() if x[0] != "next"]
            body = "".join(f" if (p->{n}) s = s * 7 + p->{n}->key;" for n, k, t, c in links)
            for n, k, t, c in s.f:
                if k == "v": body += f" if (p->{n}) s = s * 3 + ((struct {N} *)p->{n})->key;"
                if k == "s": body += f" if (p->{n}) s = s * 3 + p->{n}[0];"
                if k == "a": body += "".join(f" if (p->{n}[{q}]) s = s * 5 + p->{n}[{q}]->key;" for q in range(c))
                if k in SC and n != "key": body += f" s += (long)p->{n};"
            (g.far if g.two and r.random() < .5 else g.fn).append(f"long sum{i}(struct {N} *p) {{ long s = {i}; for (; p; p = p->next) {{ s = s * 3 + p->key;{body} }} return s; }}")
            g.main.append(f"struct {N} *l{i} = 0, *q{i}, *t{i}; for (i = 0; i < {r.randint(3, 40)}; i++) l{i} = mk{i}(i * {r.randint(1, 9)}, l{i});")
    def op(g):
        r = g.r; i = r.randrange(g.n); s = g.S[i]; N = s.name; l = f"l{i}"; q = f"q{i}"; t = f"t{i}"; f = r.choice(s.f); j = r.randrange(g.n)
        c = r.randrange(40)
        if c == 0: return f"for ({t} = 0; {l}; {l} = {q}) {{ {q} = {l}->next; {l}->next = {t}; {t} = {l}; }} {l} = {t};"
        if c == 1:
            for n, k, T, cnt in s.f:
                if k == "p" and n != "next": return f"for ({q} = {l}; {q}; {q} = {q}->next) {q}->{n} = l{T};" if T != i else f"for ({q} = {l}; {q}; {q} = {q}->next) {q}->{n} = {q}->next ? {q}->next : {l};"
        if c == 2: return f"if ({l} && {l}->next) {{ {q} = {l}->next; {l}->next = {q}->next; free({q}); " + "}" if not any(k in "pva" for n, k, *_ in s.f if n != "next") else f"if ({l}) {l}->key ^= {r.randint(1, 99)};"
        if c == 3: return f"{{ struct {N} z = *{l}, y; y = z; y.key += {r.randint(1, 9)}; *{l} = y; }}"
        if c == 4: return f"{{ struct {N} *a = malloc({r.randint(2, 9)} * sizeof *a); int n = 2; memset(a, 0, 2 * sizeof *a); a = realloc(a, 20 * sizeof *a); for (i = 0; i < 20; i++) {{ if (i >= n) memset(a + i, 0, sizeof *a); a[i].key = i; a[i].next = i ? &a[i - 1] : {l}; }} {l} = a + 19; printf(\"%ld \", (long)({l} - a)); }}"
        if c == 5:
            nm = g.new("own"); g.fn.append(f"static struct {N} {nm}[3]; void set{nm}(struct {N} *p, struct {N} *v) {{ p->next = v; }}")
            return f"{{ struct {N} loc; memset(&loc, 0, sizeof loc); loc.key = 5; {nm}[1].key = 9; set{nm}({nm} + 1, {l}); set{nm}(&loc, {nm} + 1); {q} = mk{i}(3, 0); set{nm}({q}, &loc); printf(\"%ld %d \", sum{i}({q}), {q}->next == &loc); {l} = {nm} + 1; }}"
        if c == 6:
            for n, k, T, cnt in s.f:
                if k == "v": return f"{{ void *w = {l}; for ({q} = {l}; {q}; {q} = {q}->next) {{ {q}->{n} = w; w = {q}; }} }}"
        if c == 7:
            for n, k, T, cnt in s.f:
                if k == "a": return f"{l}->{n}[{r.randrange(cnt)}] = l{T}; if ({l}->{n}[0] == {l}->{n}[1]) printf(\"eq \");"
        if c == 8:
            nm = g.new("walk"); g.fn.append(f"int {nm}(struct {N} *p) {{ return p ? p->key + {nm}(p->next) % 1000 : {r.randint(0, 9)}; }}"); return f"printf(\"%d \", {nm}({l}));"
        if c == 9: return f"{{ struct {N} **w = &{l}; while (*w) w = &(*w)->next; *w = mk{i}({r.randint(1, 50)}, 0); }}"
        if c == 10:
            nm = g.new("cmp"); g.fn.append(f"int {nm}(const void *a, const void *b) {{ const struct {N} *x = a, *y = b; return x->key < y->key ? -1 : x->key > y->key; }}")
            return f"{{ struct {N} *a = calloc(12, sizeof *a); for (i = 0; i < 12; i++) a[i].key = i * 5 % 12; qsort(a, 12, sizeof *a, {nm}); for (i = 0; i < 12; i++) a[i].next = i ? a + i - 1 : 0; printf(\"%ld \", sum{i}(a + 11)); }}"
        if c == 11:
            for n, k, T, cnt in s.f:
                if k == "s": return f"for (i = 0, {q} = {l}; {q}; {q} = {q}->next, i++) {q}->{n} = \"abcdefgh\" + i % 8;"
        if c >= 19:                                                      # shapes whose layout is looked at in the ways that are fine
            mem = lambda q: f"struct S{q[2]} *{q[0]}" if q[1] == "p" else f"void *{q[0]}" if q[1] == "v" else f"const char *{q[0]}" if q[1] == "s" else f"struct S{q[2]} *{q[0]}[{q[3]}]" if q[1] == "a" else f"{q[1]} {q[0]}"
            nm = g.new("X"); al = r.choice(["malloc(sizeof *d)", "xget(sizeof *d)", "re(0, 0, sizeof *d)", "calloc(1, sizeof *d)"])
            if c == 19:                                                  # a longer structure with the same beginning
                g.fn.append(f"struct {nm} {{ {'; '.join(mem(q) for q in s.f)}; long more; struct {nm} *twin; }};")
                return f"{{ struct {nm} *d = {al}; memset(d, 0, sizeof *d); d->key = 31; d->next = {l}; d->more = 12; d->twin = d; {l} = (struct {N} *)d; printf(\"%ld %d \", ((struct {nm} *){l})->twin->more, {l}->key); }}"
            if c == 20:                                                  # inside another one, found by offsetof
                g.fn.append(f"struct {nm} {{ long h; struct {nm} *up; struct {N} in; }};")
                return f"{{ struct {nm} *d = {al}, *e; memset(d, 0, sizeof *d); d->h = 7; d->up = d; d->in.key = 3; d->in.next = {l}; {l} = &d->in; e = (struct {nm} *)((char *){l} - offsetof(struct {nm}, in)); printf(\"%ld %d \", e->up->h, e == d); }}"
            if c == 21:                                                  # tagged values
                g.fn.append(f"struct {nm} {{ int tag; union {{ struct {N} *p; void *q; long v; double x; }} u; }}; long rd{nm}(struct {nm} *a) {{ return a->tag == 0 ? a->u.v : a->tag == 1 ? a->u.p->key : a->tag == 2 ? ((struct {N} *)a->u.q)->key : (long)a->u.x; }}")
                return f"{{ struct {nm} *d = calloc(4, sizeof *d); d[0].u.v = 5; d[1].tag = 1; d[1].u.p = {l}; d[2].tag = 2; d[2].u.q = {l}; d[3].tag = 3; d[3].u.x = 2.5; for (i = 0; i < 4; i++) printf(\"%ld \", rd{nm}(d + i)); }}"
            if c >= 29:                                                  # what real programs write beside plain pointers
                A = lambda z="*d": r.choice([f"malloc(sizeof {z})", f"xget(sizeof {z})", f"calloc(1, sizeof {z})"]); X = f"struct {nm}"
                if c == 29:                                              # bit-fields between pointers
                    g.fn.append(f"{X} {{ unsigned a : 3, b : 13; struct {N} *p; int c : 5; {X} *next; unsigned char d : 7; }};")
                    return f"{{ {X} *h = 0, *d; for (i = 0; i < 6; i++) {{ d = {A()}; memset(d, 0, sizeof *d); d->a = i; d->b = i * 999; d->c = i - 3; d->d = i * 20; d->p = {l}; d->next = h; h = d; }} for (d = h; d; d = d->next) {{ d->b += 5; printf(\"%d \", d->a + d->b * 3 + d->c * 7 + d->d + d->p->key); }} }}"
                if c == 30:                                              # an array without a size at the end
                    z = r.choice([f"sizeof(struct {N} *)", "sizeof *d->v", "sizeof d->v[0]"]); B = r.choice(["sizeof *d", f"sizeof({X})", f"offsetof({X}, v)"])
                    g.fn.append(f"{X} {{ int n; {X} *next; struct {N} *v[]; }};")
                    return f"{{ {X} *h = 0, *d; int j; for (i = 1; i < 5; i++) {{ d = {r.choice(['malloc', 'xget'])}({B} + i * {z}); d->n = i; d->next = h; h = d; for (j = 0; j < i; j++) d->v[j] = {r.choice([l, f'mk{i}(j, {l})'])}; }} for (d = h; d; d = d->next) for (j = 0; j < d->n; j++) printf(\"%d \", d->v[j]->key + j); }}"
                if c == 31:                                              # members without a name, structures in structures
                    g.fn.append(f"{X} {{ int tag; union {{ struct {N} *p; int num; }}; struct {{ struct {N} *r; short w; }}; struct {{ struct {N} *z; int y; }} in; {X} *next; }};")
                    return f"{{ {X} *h = 0, *d; for (i = 0; i < 5; i++) {{ d = {A()}; d->tag = i % 2; if (i % 2) d->p = {l}; else d->num = i; d->r = {l}; d->w = i; d->in.z = {l}->next; d->in.y = 4; d->next = h; h = d; }} for (d = h; d; d = d->next) printf(\"%d %d \", d->tag ? d->p->key : d->num, d->r->key + d->w + d->in.y + (d->in.z ? d->in.z->key : 1)); }}"
                if c == 32:                                              # an array of structures in a structure, copied whole
                    g.fn.append(f"struct I{nm} {{ struct {N} *a; int k; }}; {X} {{ struct I{nm} in[3]; {X} *next; }};")
                    return f"{{ {X} *d = {A()}, *e; for (i = 0; i < 3; i++) {{ d->in[i].a = {l}; d->in[i].k = i; }} d->next = d; e = {A('*e')}; *e = *d; e->in[1] = d->in[2]; e->next = d; printf(\"%d %d \", e->in[1].k + e->in[1].a->key, e->next->in[1].k); }}"
                if c == 33:                                              # static tables: names, functions, addresses of statics
                    g.fn.append(f"int a{nm}(struct {N} *p) {{ return p->key + 1; }} int b{nm}(struct {N} *p) {{ return p->key * 2; }} static struct {N} s{nm}[2]; typedef int (*F{nm})(struct {N} *); {X} {{ const char *name; F{nm} f; struct {N} *dflt; }}; static {r.choice(['const ', ''])}{X} t{nm}[] = {{ {{ \"one\", a{nm}, &s{nm}[1] }}, {{ \"two\", b{nm}, 0 }}, {{ 0, 0, 0 }} }};")
                    return f"{{ s{nm}[1].key = 77; s{nm}[1].next = {l}; for (i = 0; t{nm}[i].name; i++) printf(\"%s %d \", t{nm}[i].name, t{nm}[i].f(t{nm}[i].dflt ? t{nm}[i].dflt : {l})); }}"
                if c == 34:                                              # function pointers with a type name, kept on the heap
                    g.fn.append(f"typedef int (*F{nm})(struct {N} *, int); int a{nm}(struct {N} *p, int k) {{ return p->key + k; }} int b{nm}(struct {N} *p, int k) {{ return p->next ? p->next->key - k : k; }} {X} {{ F{nm} f; struct {N} *arg; {X} *next; }}; F{nm} pick{nm}(int i) {{ return i ? a{nm} : b{nm}; }}")
                    return f"{{ {X} *h = 0, *d; for (i = 0; i < 6; i++) {{ d = {A()}; d->f = pick{nm}(i % 2); d->arg = {l}; d->next = h; h = d; }} for (d = h; d; d = d->next) printf(\"%d \", d->f(d->arg, 4) + (d->f == a{nm})); }}"
                if c == 35:                                              # macros that hide casts
                    g.fn.append(f"#define AS{nm}(T, p) ((T *)(void *)(p))\n#define NEW{nm}(T) ((T *)malloc(sizeof(T)))\n#define OF{nm}(p, T, m) ((T *)((char *)(p) - offsetof(T, m)))\n{X} {{ int h; struct {N} *p; struct {{ struct {N} *q; }} k; {X} *next; }};")
                    return f"{{ {X} *d = NEW{nm}({X}); void *v; d->p = {l}; d->k.q = {l}; d->h = 3; d->next = 0; v = d; printf(\"%d %d \", AS{nm}({X}, v)->p->key, OF{nm}(&d->next, {X}, next)->h); }}"
                if c == 36:                                              # variable arguments of its own type, ended by null
                    g.fn.append(f"int v{nm}(int n, ...) {{ va_list a; struct {N} *p; int s = n; va_start(a, n); while ((p = va_arg(a, struct {N} *))) s = s * 3 + p->key; va_end(a); return s; }}")
                    return f"printf(\"%d \", v{nm}(2, {l}, {l}->next ? {l}->next : {l}, (struct {N} *)0));"
                if c == 38:                                              # a general table: the size of an element is an argument
                    g.fn.append(f"{X} {{ char *base; unsigned long es; int n; }}; void *at{nm}({X} *t, int i) {{ return t->base + i * t->es; }} void *up{nm}({X} *t) {{ t->base = realloc(t->base, ++t->n * t->es); return memset(at{nm}(t, t->n - 1), 0, t->es); }}")
                    return f"{{ {X} t = {{ 0, sizeof(struct {N}), 0 }}; struct {N} *z; for (i = 0; i < 7; i++) {{ z = up{nm}(&t); z->key = i * 3; z->next = {l}; }} for (i = 0; i < t.n; i++) {{ z = at{nm}(&t, i); printf(\"%d \", z->key + z->next->key); }} }}"
                if c == 37:                                              # pointers to members, two levels, swapped and compared
                    g.fn.append(f"{X} {{ struct {N} *lo, *hi; {X} *next; }}; struct {N} **w{nm}({X} *d, int k) {{ return k ? &d->hi : &d->lo; }}")
                    return f"{{ {X} *d = {A()}; *w{nm}(d, 0) = {l}; *w{nm}(d, 1) = {l}->next; d->next = d; {{ struct {N} *t = *w{nm}(d, 0); *w{nm}(d, 0) = *w{nm}(d->next, 1); *w{nm}(d, 1) = t; }} printf(\"%d %d \", d->hi->key, d->lo == {l}->next); }}"
                g.fn.append(f"enum E{nm} {{ U{nm}, W{nm} = 5 }}; {X} {{ enum E{nm} e; const struct {N} *const *tab; struct {N} *volatile vp; {X} *next; float f; }};")      # const, volatile, enum
                return f"{{ static struct {N} *two[2]; {X} *d = {A()}; two[0] = two[1] = {l}; d->e = W{nm}; d->tab = (const struct {N} *const *)two; d->vp = {l}; d->next = d; d->f = 1.5f; printf(\"%d %d %d \", d->tab[1]->key, d->vp->key, d->e + (int)(d->next->f * 2)); }}"
            if c >= 26:                                                  # the pointer type has a name; functions of the old style
                g.fn.append(f"typedef struct {N} *{nm}; struct H{nm} {{ {nm} *v; int n; }}; int o{nm}(a, k) {nm} a; int k; {{ int z = a->key + k; return a->next ? z + a->next->key : z; }} {nm} i{nm}(k, a) int k; register {nm} a; {{ {nm} b = a; if (k) b = {r.choice(["a", "a", f"({nm})((unsigned long)a ^ 0)"])}; return b; }}")
                al2 = r.choice([f"malloc(6 * sizeof({nm}))", f"xget(6 * sizeof({nm}))", f"calloc(6, sizeof *d.v)"])
                return f"{{ struct H{nm} d; {nm} z = {l}; d.v = {al2}; d.n = 6; for (i = 0; i < 6; i++) {{ d.v[i] = i{nm}(i % 2, z); if (z->next) z = z->next; }} for (i = 0; i < 6; i++) printf(\"%d \", o{nm}(d.v[i], i)); d.v[2] = i{nm}(1, d.v[3]); printf(\"%d \", d.v[2] == d.v[3]); }}"
            if c == 22:                                                  # text behind the last member
                g.fn.append(f"struct {nm} {{ struct {N} *p; struct {nm} *next; int n; char t[1]; }};")
                return f"{{ struct {nm} *d = 0, *e; for (i = 0; i < 9; i++) {{ e = {r.choice(['malloc', 'xget'])}(offsetof(struct {nm}, t) + 12); sprintf(e->t, \"t%d\", i * 77); e->p = {l}; e->next = d; e->n = i; d = e; }} for (; d; d = d->next) printf(\"%s%d \", d->t, d->n + d->p->key); }}"
            if c == 23:                                                  # a structure and its size handed to a function that keeps count
                return f"{{ long o = inuse; {q} = xget(sizeof *{q}); memset({q}, 0, sizeof *{q}); {q}->next = {l}; {q}->key = 8; {l} = {q}; printf(\"%d \", inuse > o); }}"
            if c == 24:                                                  # through functions of its own type, by pointer and by table
                g.fn.append(f"typedef long (*F{nm})(void *, long); long a{nm}(void *p, long x) {{ struct {N} *z = p; return z->key + x; }} long b{nm}(void *p, long x) {{ struct {N} *z = p; return z->next ? z->next->key * x : x; }} static const F{nm} t{nm}[2] = {{ a{nm}, b{nm} }};")
                return f"for (i = 0; i < 2; i++) printf(\"%ld \", t{nm}[i]({l}, 3));"
            g.fn.append(f"void *copy{nm}(const void *p, unsigned long n) {{ void *q = xget(n); memcpy(q, p, n); return q; }}")
            return f"{{ struct {N} *d = copy{nm}({l}, sizeof *{l}); d->next = {l}; {l} = d; printf(\"%d \", {l}->key == {l}->next->key); }}"
        if c >= 13:                                                      # arrays of pointers on the heap, pointers to pointers
            z = r.choice(["sizeof *a", f"sizeof(struct {N} *)", f"sizeof(struct {N} *)", "sizeof a[0]", "sizeof(void *)", "8"] if r.random() < .4 else ["sizeof *a", f"sizeof(struct {N} *)"]); m = r.randint(3, 30)
            al = r.choice([f"malloc({m} * {z})", f"calloc({m}, {z})", f"(struct {N} **)malloc({z} * {m})", f"get({m} * {z})"]); fill = f"for (i = 0; i < {m}; i++) a[i] = mk{i}(i * 7 % {m}, i ? a[i - 1] : 0);"
            if c == 13: return f"{{ struct {N} **a = {al}; {fill} printf(\"%ld %ld \", sum{i}(a[{m - 1}]), sum{i}(a[{r.randrange(m)}])); {l} = a[{m // 2}]; }}"
            if c == 14: return f"{{ struct {N} **a = {al}, **b = malloc({m} * {z}), **e; {r.choice([f'memset(b, 0, {m} * {z});', ''])} {fill} memcpy(b, a, {m} * {z}); for (e = b + {m}; b < e; b++) printf(\"%d\", (*b)->key); }}"
            if c == 15: nm = g.new("pc"); g.fn.append(f"int {nm}(const void *a, const void *b) {{ struct {N} *x = *(struct {N} *const *)a, *y = *(struct {N} **)b; return x->key - y->key; }}"); return f"{{ struct {N} **a = {al}; {fill} qsort(a, {m}, {z}, {nm}); for (i = 0; i < {m}; i++) printf(\"%d \", a[i]->key); }}"
            if c == 16: nm = g.new("sw"); g.fn.append(f"void {nm}(struct {N} **a, struct {N} **b) {{ struct {N} *t = *a; *a = *b; *b = t; }}"); p = r.choice([x[0] for x in s.ptrs() if x[2] == i]); return f"{{ struct {N} **a = {al}; {fill} {nm}(a, a + {r.randrange(m)}); {nm}(&a[0]->{p}, &a[1]->{p}); if (a[0]->{p}) printf(\"%d \", a[0]->{p}->key); a[0]->{p} = 0; a[1]->{p} = a[0]; printf(\"%ld \", sum{i}(a[1])); }}"
            if c == 17: nm = g.new("tab"); g.fn.append(f"struct {N} **{nm}(int n) {{ struct {N} **a = {al.replace(str(m) + ' *', '(n + ' + str(m) + ') *') if 'malloc(' + str(m) in al else f'calloc(n + {m}, sizeof *a)'}; int i; for (i = 0; i < n; i++) a[i] = mk{i}(i, 0); return a; }}"); return f"{{ struct {N} **a = {nm}({m}), **b = a; a = realloc(a, {2 * m} * sizeof *a); (void)b; a[{2 * m - 1}] = {l}; printf(\"%d %d \", a[{r.randrange(m)}]->key, a[{2 * m - 1}] == {l}); }}"
            return f"{{ struct {N} ***t = malloc(4 * sizeof *t); int j; for (i = 0; i < 4; i++) {{ struct {N} **a = {al}; t[i] = a; for (j = 0; j < 3; j++) t[i][j] = mk{i}(i * 9 + j, {l}); }} printf(\"%d %d \", t[3][2]->key, (*t[1])->key); {l} = t[2][1]; }}"
        return f"printf(\"%ld \", sum{i}({l}));"
    def hide(g, i, use, ret="long"):                                     # `use` looks at `void *v`; reached in a roundabout way
        r = g.r; N = g.S[i].name; nm = g.new("look"); g.fn.append(f"{ret} {nm}(const void *v) {{ {use} }}"); a = f"l{i}"
        for _ in range(r.randint(0, 3)):
            k = r.randrange(10); n2 = g.new("via")
            if k == 0: g.fn.append(f"{ret} {n2}(const void *w) {{ const void *u = w; return {nm}(u); }}")
            elif k == 1: g.fn.append(f"static const void *box{n2}; {ret} {n2}(const void *w) {{ box{n2} = w; return {nm}(box{n2}); }}")
            elif k == 2: g.fn.append(f"struct B{n2} {{ int z; const void *d; }}; {ret} {n2}(const void *w) {{ struct B{n2} b, *c = &b; b.d = w; return {nm}(c->d); }}")
            elif k == 3: g.fn.append(f"{ret} {n2}(const void *w) {{ {ret} (*f)(const void *) = {nm}; return f(w); }}")
            elif k == 5: g.fn.append(f"{ret} {n2}(const void *w) {{ {ret} (*f)(const char *) = ({ret} (*)(const char *)){nm}; return f(w); }}")
            elif k == 6: g.fn.append(f"{ret} {n2}v(int n, ...) {{ va_list a; void *p; va_start(a, n); p = va_arg(a, void *); va_end(a); return {nm}(p); }} {ret} {n2}(const void *w) {{ return {n2}v(1, (void *)w); }}")
            elif k == 7: g.fn.append(f"void *or{n2}(void *a, int c) {{ void *x = malloc(8); if (c) {{ free(x); x = a; }} return x; }} {ret} {n2}(const void *w) {{ return {nm}(or{n2}((void *)w, 1)); }}")
            elif k == 8: g.fn.append(f"static void *old{n2}; void *mem{n2}(unsigned long n) {{ void *x = old{n2}; if (!x) x = malloc(n); return x; }} {ret} {n2}(const void *w) {{ old{n2} = (void *)w; return {nm}(mem{n2}(8)); }}")
            elif k == 9: g.fn.append(f"typedef {ret} (*T{n2})(const void *); struct V{n2} {{ int n; T{n2} f; }}; static const struct V{n2} tab{n2}[2] = {{{{1, 0}}, {{2, {nm}}}}}; {ret} {n2}(const void *w) {{ return tab{n2}[1].f(w); }}")
            else: g.fn.append(f"const void *id{n2}(const void *w) {{ return w; }} {ret} {n2}(const void *w) {{ return {nm}(id{n2}(w)); }}")
            nm = n2
        return f"printf(\"%ld \", (long){nm}({a}));"
    force = None
    def trap(g):
        r = g.r; i = r.randrange(g.n); s = g.S[i]; N = s.name; o = s.off("key"); c = r.randrange(44) if g.force is None else g.force; g.traps.append(c)
        if c == 43:                                                      # an array of pointers on the stack gets into a place that has heap arrays elsewhere, past the types
            q, v = g.new("Mt"), g.new("put"); k = r.randrange(9); P = f"struct {N} **"
            g.fn.append(f"struct {q} {{ int n; {P}v; struct {q} *next; }}; struct {q} *mk{q}(struct {N} *l, int n) {{ struct {q} *m = malloc(sizeof *m); int i; m->n = n; m->next = 0; m->v = malloc(n * sizeof *m->v); for (i = 0; i < n; i++) m->v[i] = l; return m; }} long sum{q}(struct {q} *m) {{ long t = 0; int i; for (; m; m = m->next) for (i = 0; i < m->n; i++) t = t * 3 + m->v[i]->key; return t; }}")
            how = ["{ char *w = (char *)&m->v, *x = (char *)&sp; for (i = 0; i < (int)sizeof sp; i++) w[i] = x[i]; }", "memcpy(&m->v, &sp, sizeof sp);", f"{v}(&m->v, &sp, sizeof sp);", f"{{ union {{ {P}p; char b[8]; }} x, y; x.p = sp; for (i = 0; i < 8; i++) y.b[i] = x.b[i]; m->v = y.p; }}",
                   f"{{ union {{ {P}p; {P}q; }} x; x.p = sp; m->v = x.q; }}", "{ char b[8]; memcpy(b, &sp, 8); memcpy(&m->v, b, 8); }", f"{{ struct {q} x = *m; x.v = sp; memcpy(m, &x, sizeof x); }}", f"{{ struct {q} x = *m; char *w = (char *)m, *y = (char *)&x; x.v = sp; for (i = 0; i < (int)sizeof x; i++) w[i] = y[i]; }}", "{ long z = (long)sp; " + f"m->v = ({P})z; }}"][k]
            if k == 2: g.fn.append(f"void {v}(void *to, const void *from, unsigned long n) {{ {r.choice(['memcpy(to, from, n);', 'char *a = to; const char *b = from; while (n--) *a++ = *b++;'])} }}")
            return f"{{ struct {N} *st[3], *l = l{i}; {P}sp = st; struct {q} *m = mk{q}(l, 4), *o = mk{q}(l, 3); m->next = o; o->v[1] = l->next ? l->next : l; printf(\"%ld \", sum{q}(m)); st[0] = st[2] = l; st[1] = o->v[1]; m->n = 3; {how} printf(\"%ld %d \", sum{q}(m), m->v[1] == o->v[1]); }}"
        if c == 0: return g.hide(i, f"return *(const int *)((const char *)v + {o});")
        if c == 1: return g.hide(i, f"const unsigned char *c = v; return c[{o}] + 256 * c[{o + 1}];")
        if c == 2: return g.hide(i, f"long b[40]; memcpy(b, v, {s.off()}); return ((int *)b)[{o // 4}];")
        if c == 3: tw = g.new("Twin"); g.fn.append(f"struct {tw} {{ " + " ".join(f"{k} {n};" if k in SC else f"long {n}{'[%d]' % cnt if cnt else ''};" for n, k, t, cnt in s.f) + " };"); return g.hide(i, f"const struct {tw} *t = v; return t->key;")
        if c == 4: return f"printf(\"%d \", (int)offsetof(struct {N}, key));"
        if c == 5: return f"{{ int z = sizeof(struct {N}), y = z + 1; printf(\"%d \", y); }}"
        if c == 6: u = g.new("U"); g.fn.append(f"union {u} {{ struct {N} s; int w[60]; }};"); return f"{{ union {u} u; memset(&u, 0, sizeof u); u.s = *l{i}; printf(\"%d \", u.w[{o // 4}]); }}"
        if c == 7: return f"{{ FILE *f = tmpfile(); char b[400]; int k; fwrite(l{i}, sizeof *l{i}, 1, f); rewind(f); printf(\"%d \", (int)fread(b, 1, 400, f)); memcpy(&k, b + {o}, 4); printf(\"%d \", k); fclose(f); }}"
        if c == 8: return f"{{ int *k = &l{i}->key; struct {N} *b = (struct {N} *)((char *)k - {o}); printf(\"%d \", b == l{i}); }}"
        if c == 9: v = g.new("va"); g.fn.append(f"int {v}(int n, ...) {{ va_list a; long *w; va_start(a, n); w = va_arg(a, long *); va_end(a); return ((int *)w)[{o // 4}]; }}"); return f"printf(\"%d \", {v}(1, (void *)l{i}));"
        if c == 10: v = g.new("sz"); g.fn.append(f"int {v}(unsigned long z) {{ return z == {s.off()}; }}"); return f"printf(\"%d \", {v}(sizeof(struct {N})));"
        if c == 11: return f"{{ unsigned long a = (unsigned long)l{i} + {o}; printf(\"%d \", *(int *)a); }}"
        if c == 12: return f"{{ int t[400], z = sizeof(struct {N}); for (i = 0; i < 400; i++) t[i] = i * 3; printf(\"%d \", t[z]); }}"
        if c == 14: return f"{{ struct {N} **a = calloc(9, sizeof *a); long *w; a[4] = l{i}; w = (void *)a; for (i = 0; i < 9; i++) printf(\"%d\", w[i] != 0); }}"
        if c == 15: v = g.new("rd"); g.fn.append(f"int {v}(void *v, int n) {{ unsigned long *w = v; return *(int *)(w[n] + {o}); }}"); return f"{{ struct {N} **a = calloc(9, sizeof *a); a[6] = l{i}; printf(\"%d \", {v}(a, 6)); }}"
        if c == 16: return f"{{ struct {N} **a = malloc(6 * sizeof *a), **g = malloc(16); g[0] = g[1] = l{i}; memset(a, 0, 48); a[5] = g[0]; printf(\"%d %d %d \", (int)sizeof *a, g[1] == a[5], a[2] == 0); }}"
        if c == 24: return f"{{ struct {N} a, b; memset(&a, 0, sizeof a); memset(&b, 0, sizeof b); a.key = 1; b.key = 1; ((char *)&b)[{o}] = 9; printf(\"%d %d \", memcmp(&a, &b, sizeof a) != 0, b.key); }}"
        if c == 25: q = g.new("Box"); g.fn.append(f"struct {q} {{ long h; struct {N} in; }};"); return f"{{ struct {q} *b = calloc(1, sizeof *b); unsigned char *e; int z = 0; b->in.key = 258; e = (unsigned char *)b; for (i = 0; i < {8 + s.off()}; i++) if (e[i]) z = z * 31 + i; printf(\"%d \", z); }}"
        if c == 26: return f"{{ union {{ struct {N} *p; long v; }} u; u.p = l{i}; printf(\"%d \", *(int *)(u.v + {o})); }}"
        if c == 27: return f"{{ struct {N} **a = calloc(4, sizeof *a), *p; a[1] = l{i}; memcpy(&p, (char *)a + 8, 8); printf(\"%d \", p->key); }}"
        if c == 28: return f"{{ long d = (char *)&l{i}->key - (char *)l{i}; printf(\"%ld \", d); }}"
        if c == 29: v = g.new("out"); g.fn.append(f"void {v}(void **o, void *p) {{ *o = p; }}"); return f"{{ void *o; {v}(&o, l{i}); printf(\"%d \", ((int *)o)[{o // 4}]); }}"
        if c == 30: return f"{{ struct {N} *a = calloc(5, sizeof *a); int *k = &a[0].key; a[3].key = 41; printf(\"%d \", k[{3 * s.off() // 4}]); }}"
        if c == 31: v = g.new("sl"); g.fn.append(f"struct Slot{v} {{ int tag; void *p; }}; static struct Slot{v} *{v}; int rd{v}(void) {{ char *c = {v}->p; return *(int *)(c + {o}); }}"); return f"{v} = malloc(sizeof *{v}); {v}->tag = 1; {v}->p = l{i}; printf(\"%d \", rd{v}());"
        if c == 32: v = g.new("cb"); g.fn.append(f"typedef int (*T{v})(void *, int); int {v}(void *p, int at) {{ return *(int *)((char *)p + at); }} int do{v}(T{v} f, void *p) {{ return f(p, {o}); }}"); return f"printf(\"%d \", do{v}({v}, l{i}));"
        if c == 33: return f"{{ struct {N} *a = malloc(3 * {s.off()}); memset(a, 0, 3 * {s.off()}); *(int *)((char *)a + {2 * s.off() + o}) = 17; printf(\"%d \", a[2].key); }}"
        if c == 34: v = g.new("hd"); g.fn.append(f"struct {v} {{ {'; '.join('struct S%d *%s' % (t, n) if k == 'p' else 'void *%s' % n if k == 'v' else 'const char *%s' % n if k == 's' else 'struct S%d *%s[%d]' % (t, n, cn) if k == 'a' else '%s %s' % (k, n) for n, k, t, cn in s.f)}; int more; }};"); return f"{{ struct {v} *h = calloc(1, sizeof *h); struct {N} *b = (struct {N} *)h; h->key = 23; h->more = 5; b->next = l{i}; printf(\"%d %d %d \", b->key, h->next == l{i}, h->more); }}"
        if c == 35: q = g.new("B"); g.fn.append(f"struct {q} {{ unsigned a : 4; struct {N} *p; unsigned b : 9; struct {q} *next; }};"); return f"{{ struct {q} *d = calloc(1, sizeof *d); d->p = l{i}; d->next = d; d->b = 300; printf(\"%d \", ((unsigned char *)d)[16] | ((unsigned char *)d)[17] << 8); }}"
        if c == 36: q = g.new("B"); g.fn.append(f"struct {q} {{ int n; struct {N} *v[]; }};"); return f"{{ struct {q} *d = calloc(1, 64); d->v[2] = l{i}; printf(\"%d %d \", *(struct {N} **)((char *)d + 24) == l{i}, (int)sizeof(struct {q})); }}"
        if c == 37: q = g.new("FLD"); g.fn.append(f"#define {q}(p, o, T) (*(T *)((char *)(p) + (o)))"); return f"printf(\"%d \", {q}(l{i}, {o}, int));"
        if c == 38: q = g.new("B"); g.fn.append(f"struct I{q} {{ struct {N} *a, *b; }}; struct {q} {{ struct I{q} in; struct {q} *next; }};"); return f"{{ struct {q} *d = calloc(1, sizeof *d); long *w = (long *)&d->in; d->next = d; d->in.b = l{i}; printf(\"%d \", w[1] == (long)l{i}); }}"
        if c == 39: q = g.new("B"); g.fn.append(f"struct {q} {{ struct {N} *p; struct {q} *next; int k; }};"); return f"{{ struct {q} *d = calloc(3, sizeof *d); char *e = (char *)d; for (i = 0; i < 3; i++) {{ d[i].p = l{i}; d[i].next = d; d[i].k = i * 5; }} for (i = 0; i < 3; i++) printf(\"%d \", ((struct {q} *)(e + 24 * i))->k); }}"
        if c == 40: v = g.new("cs"); g.fn.append(f"unsigned {v}(const void *p, int n) {{ const unsigned *w = p; unsigned h = 7; while (n-- > 0) h = h * 31 + (*w++ != 0); return h; }}"); return f"{{ struct {N} z; memset(&z, 0, sizeof z); z.key = 1; printf(\"%u \", {v}(&z, sizeof z / 4)); }}"
        if c == 42: return f"{{ struct {N} *a = calloc(4, sizeof *a); char *e = (char *)a; int es = {s.off()}; a[3].key = 55; for (i = 0; i < 3; i++) e += es; printf(\"%d \", ((struct {N} *)e)->key); }}"
        if c == 41: v = g.new("ar"); return f"{{ struct {N} {v}[4]; printf(\"%d \", (int)(sizeof {v} / sizeof {v}[0]) * 100 + (int)((char *)&{v}[1] - (char *){v}) % 97); }}"
        if c == 18: v = g.new("pos"); g.fn.append(f"static long {v};"); return f"{{ static char b[4000]; for (i = 0; i < 3; i++) {{ b[{v}] = 1; {v} += sizeof(struct {N}); }} for (i = 0; i < 4000; i++) if (b[i]) printf(\"%d \", i); }}"
        if c == 19: v = g.new("hv"); g.fn.append(f"static unsigned long {v};"); return f"for (i = 0; i < 3; i++) {v} = {v} * 31 + sizeof(struct {N}); printf(\"%lu \", {v});"
        if c == 20: v = g.new("H"); g.fn.append(f"struct {v} {{ long total; int n; }}; static struct {v} h{v};"); return f"{{ unsigned char *c = (unsigned char *)&h{v}; int z = 0; h{v}.total += sizeof(struct {N}); for (i = 0; i < 16; i++) z = z * 7 + c[i]; printf(\"%d \", z); }}"
        if c == 21: v = g.new("al"); g.fn.append(f"void *{v}(unsigned long n) {{ unsigned char *p = calloc(1, 500); p[{o}] = 7; return n ? p : 0; }}"); return f"{{ struct {N} *a = {v}(sizeof *a); printf(\"%d \", a->key); }}"
        if c == 22: tw = g.new("Tail"); g.fn.append(f"struct {tw} {{ long w[{o // 8 + 1}]; }};"); return f"{{ struct {tw} *w = (struct {tw} *)l{i}; printf(\"%d \", ((int *)&w->w[{o // 8}])[{o % 8 // 4}]); }}"
        if c == 23: v = g.new("tot"); g.fn.append(f"static unsigned long {v};"); return f"{v} += sizeof(struct {N}); {v} += sizeof *l{i}; printf(\"%lu \", {v} % 1009);"
        if c == 17: return f"{{ struct {N} **a = malloc(5 * sizeof *a); char *e; a[3] = l{i}; e = (char *)(a + 3); printf(\"%d %d \", (int)(e - (char *)a), *(struct {N} **)e == l{i}); }}"
        return f"{{ void *b = calloc(1, 400); struct {N} *a; ((int *)b)[{o // 4}] = 77; a = b; printf(\"%d \", a->key); }}"
    def program(g):
        r = g.r; g.base()
        for _ in range(r.randint(3, 12)): x = g.op(); g.main.append(x)
        if r.random() < .5 or g.force is not None:
            for _ in range(r.randint(1, 2)): g.main.insert(r.randint(g.n, len(g.main)), g.trap())
        g.main += [f"printf(\"%ld \", sum{i}(l{i}));" for i in range(g.n)]
        head = "#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n#include <stdarg.h>\n#include <stddef.h>\n" + "".join(f"struct S{i};\n" for i in range(g.n)) + "\n".join(s.text() for s in g.S) + "\n" + "".join(f"long sum{i}(struct S{i} *p);\n" for i in range(g.n)) + "void *get(unsigned long n);\n"
        get = "static char *pool; static unsigned long left; void *get(unsigned long n) { void *p; n = (n + 15) & ~15UL; if (left < n) { pool = malloc(4000); left = 4000; } p = pool; pool += n; left -= n; return p; }" if r.random() < .3 else "void *get(unsigned long n) { void *p = malloc(n); if (!p) exit(3); return p; }"
        get += "static long inuse; void *xget(unsigned long n) { void *p = malloc(n); if (!p) { puts(\"no memory\"); exit(3); } inuse += n; return p; }\n"
        get += "typedef void *(*Al)(void *u, void *p, unsigned long n); static void *al(void *u, void *p, unsigned long n) { if (!n) { free(p); return 0; } return realloc(p, n); } static Al alp = al;\n"
        get += "void *re(void *p, unsigned long o, unsigned long n) { void *q = alp(0, p, n); if (!q && n > 0) { q = alp(0, p, n); if (!q) return 0; } inuse = (inuse + n) - o; return q; }\n"
        get += "void *grow(void *p, unsigned long n) { void *q; if (n < 2) return p; q = realloc(p, n); return q; } void *last(void *p) { void *q = p; return q; }\n"
        a = head + get + "\n" + "\n".join(g.fn) + "\nint main(void) {\n int i;\n " + "\n ".join(g.main) + "\n puts(\"\"); return 0;\n}\n"
        if g.far and r.random() < .6:                                        # the other file writes the same types differently
            h2 = head.split("struct S0 {")[0] + "".join(f"typedef struct S{i} T{i}; typedef struct S{i} *R{i}; " for i in range(g.n)) + "typedef const char *Str; typedef int Int;\n"
            for s in g.S: h2 += f"struct {s.name} {{ " + " ".join((f"T{t} *{n};" if (t + len(n)) % 2 else f"R{t} {n};") if k == "p" else f"void *{n};" if k == "v" else f"Str {n};" if k == "s" else f"R{t} {n}[{c}];" if k == "a" else f"{'Int' if k == 'int' else k} {n};" for n, k, t, c in s.f) + " };\n"
            return [a, h2 + "".join(f"long sum{i}(R{i});\n" for i in range(g.n)) + "\n".join(g.far) + "\n"]
        return [a] + ([head + "\n".join(g.far) + "\n"] if g.far else [])

def pad(seed, text, kb, k):
    """The same program inside a large file: about kb KB of other code before, between and behind its functions (which are on lines of their own)."""
    r = random.Random(seed * 7 + k); o = []; n = 0
    def piece():
        nonlocal n; n += 1; i = f"{k}_{n}"; c = r.randrange(6)
        if c == 0: return f"typedef struct Pad{i} *PP{i}; struct Pad{i} {{ PP{i} next; PP{i} v[{r.randint(1, 4)}]; const char *s; int k; }}; static int pad{i}(PP{i} p, int n) {{ int s = 0; for (; p; p = p->next) {{ s += p->k * n; if (p->v[0]) s ^= p->v[0]->k; if (p->s && p->s[0] == '{{') s--; }} return s; }}"
        if c == 1: return f"static const char *const padt{i}[] = {{ \"{{ {{\", \"}}\", \"/* \\\" {{ */\", \"n{i}\", \"'\" }}; static int pad{i}(int n) {{ const char *p = padt{i}[n & 3]; int d = 0; while (*p) {{ if (*p == '{{') d++; else if (*p == '}}' || *p == '\\'' || *p == '\"') d--; p++; }} return d; }}"
        if c == 2: return f"struct Pq{i} {{ struct Pq{i} *l, *r; long k; }}; struct Pq{i} *padi{i}(struct Pq{i} *t, long k) {{ if (!t) {{ t = calloc(1, sizeof *t); t->k = k; }} else if (k < t->k) t->l = padi{i}(t->l, k); else t->r = padi{i}(t->r, k); return t; }} long pad{i}(struct Pq{i} *t) {{ return t ? t->k + pad{i}(t->l) * 3 + pad{i}(t->r) : 0; }}"
        if c == 3: return f"static int pad{i}(int a, int b) {{ int i, s = {r.randint(1, 99)}; for (i = 0; i < a; i++) switch ((s + i) % {r.randint(3, 9)}) {{ case 0: s += b; break; case 1: s ^= i; /* fall */ case 2: s *= 3; break; default: if (s > 1000) {{ s -= 999; }} else {{ s++; }} }} return s; }}"
        if c == 4: return f"enum PadE{i} {{ PA{i}, PB{i} = {r.randint(2, 50)} }}; static struct {{ int k; const char *n; int (*f)(int, int); }} padx{i}[] = {{ {{ PA{i}, \"a\", 0 }}, {{ .k = PB{i}, .n = \"{{\" }} }}; static int pad{i}(int n) {{ unsigned q; for (q = 0; q < sizeof padx{i} / sizeof padx{i}[0]; q++) if (padx{i}[q].k == n) return (int)q; return -1; }}"
        return f"extern int padq{i}(int, char **); static unsigned pad{i}(const unsigned char *p, unsigned n) {{ unsigned h = {r.randint(1, 9999)}; while (n--) h = h * 31 + *p++; return h; }}"
    L = text.split("\n"); at = [q for q, l in enumerate(L) if l == "int main(void) {"]; end = at[0] if at else len(L); body = [q for q in range(end) if L[q].startswith(("struct ", "long ", "void ", "int ", "static ")) and L[q].endswith("}")]
    first = 1 + max([q for q in range(end) if L[q].startswith("#")] + [-1]); places = [first] + [q + 1 for q in body if q >= first]; per = max(1, kb * 1024 // len(places)); extra = {}
    for q in places:
        t = ""
        while len(t) < per: t += piece() + "\n"
        extra[q] = t
    for q, l in enumerate(L):
        if q in extra: o.append(extra[q].rstrip("\n"))
        o.append(l)
    return "\n".join(o) + (extra.get(len(L), "") if len(L) in extra else "")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("gpucc", nargs="?", default=os.path.join(ROOT, "build-hip/gpucc"))
    ap.add_argument("--trap", type=int, help="only this trap, in every program")
    ap.add_argument("--seeds", type=int, default=40); ap.add_argument("--start", type=int, default=1); ap.add_argument("--keep"); ap.add_argument("--pad", type=int, default=0, help="KB of other code around each file's functions: above 400 a file is read in shares")
    o = ap.parse_args(); bad = took = trapped = skipped = 0
    with tempfile.TemporaryDirectory() as W:
        for s in range(o.start, o.start + o.seeds):
            g = Gen(s); g.force = o.trap; fs = []
            for k, t in enumerate(g.program()):
                if o.pad: t = pad(s, t, o.pad, k)
                fs.append(f"{W}/s{s}_{k}.c"); open(fs[-1], "w").write(t)
            c = subprocess.run(["gcc", "-w", "-O1", *fs, "-o", f"{W}/r{s}"], capture_output=True, text=True)
            if c.returncode: print(f"seed {s}: gcc: {c.stderr[:300]}"); bad += 1; continue
            run = lambda exe, env={}: (lambda p: (p.returncode, p.stdout))(subprocess.run([exe], capture_output=True, text=True, errors="replace", timeout=60, env={**os.environ, **env}))
            want = run(f"{W}/r{s}")
            if want[0]: skipped += 1; continue                                          # the program itself is at fault
            c = subprocess.run([os.path.join(ROOT, "tests/hip/grun.sh"), "60", o.gpucc, "-fptr32", "-fptr32-report", *fs, "-o", f"{W}/g{s}"], capture_output=True, text=True)
            taken = re.findall(r"struct (S\d+): taken", c.stderr); took += bool(taken); trapped += bool(g.traps)
            why = "does not compile" if not os.path.exists(f"{W}/g{s}") else "compiled again" if "compiling again" in c.stderr else "not understood" if "nothing taken: /" in c.stderr else ""
            if not why:
                for env in ({}, {"GPUCC_PTR32_LOW_MB": "0"}, {"GPUCC_PTR32_LOW_MB": "1"}):
                    if run(f"{W}/g{s}", env) != want: why = f"wrong output {env}"
            if why:
                subprocess.run([os.path.join(ROOT, "tests/hip/grun.sh"), "60", o.gpucc, "-fno-ptr32", *fs, "-o", f"{W}/n{s}"], capture_output=True)
                if not os.path.exists(f"{W}/n{s}") or run(f"{W}/n{s}") != want: why += " (and with -fno-ptr32)"
                bad += 1; print(f"seed {s}: {why}; taken {taken}; traps {g.traps}; {[l for l in c.stderr.splitlines() if 'nothing taken' in l or 'error' in l][:2]}")
                if o.keep: os.makedirs(o.keep, exist_ok=True); [open(os.path.join(o.keep, os.path.basename(f)), "w").write(open(f).read()) for f in fs]
    print(f"fuzz_ptr32_select: {o.seeds} programs, {took} with something taken, {trapped} that look at a layout, {skipped} left out, {bad} bad"); return bad != 0
sys.exit(main())
