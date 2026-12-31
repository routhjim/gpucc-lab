// Computed goto (GNU C labels as values): &&label, goto *expr, tables of label addresses.
#include <stdio.h>
#include <string.h>

/* 1. a bytecode interpreter with a static dispatch table (threaded code: one `goto *` per handler) */
enum { OP_PUSH, OP_ADD, OP_MUL, OP_DUP, OP_JNZ, OP_DEC, OP_SWAP, OP_HALT };
static long run(const signed char *pc) {
    static void *const tab[] = { &&do_push, &&do_add, &&do_mul, &&do_dup, &&do_jnz, &&do_dec, &&do_swap, &&do_halt };
    long st[16]; int sp = 0; const signed char *base = pc;
#define NEXT goto *tab[*pc++]
    NEXT;
do_push: st[sp++] = *pc++; NEXT;
do_add:  sp--; st[sp - 1] += st[sp]; NEXT;
do_mul:  sp--; st[sp - 1] *= st[sp]; NEXT;
do_dup:  st[sp] = st[sp - 1]; sp++; NEXT;
do_jnz:  { int off = *pc++; if (st[sp - 1] != 0) pc = base + off; } NEXT;
do_dec:  st[sp - 1]--; NEXT;
do_swap: { long t = st[sp - 1]; st[sp - 1] = st[sp - 2]; st[sp - 2] = t; } NEXT;
do_halt: return st[sp - 2] * 1000 + st[sp - 1];
#undef NEXT
}

/* 2. labels in nested blocks, an address stored in a variable and jumped to later, backward jumps */
static int nested(int n) {
    void *resume = &&first; int acc = 0, guard = 0;
again:
    if (++guard > 20) return -1;
    goto *resume;
first:
    acc += 1; resume = &&second; goto again;
    {
        int inner;
second:
        inner = n * 2; acc += inner;
        if (n > 0) { n--; resume = &&second; goto again; }
        { third: acc += 100; resume = &&out; if (acc < 250) goto *(&&third); }
    }
    goto again;
out:
    return acc;
}

/* 3. a table of offsets (label differences), a designated table with a range, a local non-static table */
static int offsets(int k) {
    static const int off[] = { &&l0 - &&l0, &&l1 - &&l0, &&l2 - &&l0 };
    goto *(&&l0 + off[k]);
l0: return 10;
l1: return 20;
l2: return 30;
}
static int ranged(unsigned char c) {
    static const void *const jt[256] = { [0 ... 255] = &&other, ['0' ... '9'] = &&digit, ['a'] = &&letter, ['z'] = &&letter };
    goto *jt[c];
digit:  return 1;
letter: return 2;
other:  return 0;
}
static int local_table(int i, int x) {
    void *t[3] = { &&neg, &&zero, &&pos };
    const void *p = (void *)&&zero;            /* a cast in front of && */
    if ((x) && i == 99) return -5;              /* (x) && i is not a label */
    if (p != t[1] || !p) return -6;
    goto *t[i];
neg:  return -x;
zero: return 0;
pos:  return x;
}

/* 4. many dispatch sites in one function: later ones share a dispatcher */
static int many(const char *s) {
    static void *tab[4] = { &&a, &&b, &&c, &&end };
    int v = 0;
#define STEP goto *tab[*s ? (*s++ - 'a') % 3 : 3]
    STEP;
a: v = v * 3 + 1; STEP;
b: v = v * 3 + 2; STEP;
c: v = v * 3; STEP;
end: return v;
#undef STEP
}

/* 5. 48 labels and 49 dispatch sites: more tables than the compiler gives one function, so the later
      sites go through its shared dispatcher */
#define L8(m, b) m(b##0) m(b##1) m(b##2) m(b##3) m(b##4) m(b##5) m(b##6) m(b##7)
#define ALL(m) L8(m, 0) L8(m, 1) L8(m, 2) L8(m, 3) L8(m, 4) L8(m, 5)
#define ADDR(i) &&w##i,
#define HANDLER(i) w##i: acc = acc * 31u + 0##i##u + (unsigned)(pc - start); if (pc == stop) return acc; goto *tab[*pc++ % 48];
static unsigned wide(const unsigned char *pc, int n) {
    static void *const tab[48] = { ALL(ADDR) };
    const unsigned char *start = pc, *stop = pc + n;
    unsigned acc = 7;
    goto *tab[*pc++ % 48];
    ALL(HANDLER)
}

int main(void) {
    /* 5 4 3 2 1 product with a loop: push 1, push 5, loop { dup, rot-mul, dec, jnz } */
    static const signed char prog[] = { OP_PUSH, 1, OP_PUSH, 5, /*4:*/ OP_DUP, OP_SWAP, OP_PUSH, 0, OP_ADD, OP_SWAP, OP_DEC, OP_JNZ, 4, OP_HALT };
    static const signed char prog2[] = { OP_PUSH, 6, OP_PUSH, 7, OP_MUL, OP_PUSH, 2, OP_ADD, OP_DUP, OP_HALT };
    printf("%ld %ld\n", run(prog), run(prog2));
    printf("%d %d %d\n", nested(0), nested(2), nested(5));
    printf("%d %d %d | %d %d %d %d\n", offsets(0), offsets(1), offsets(2), ranged('7'), ranged('a'), ranged('q'), ranged(200));
    printf("%d %d %d %d\n", local_table(0, 4), local_table(1, 4), local_table(2, 4), many("abcabca"));
    {
        unsigned char buf[600]; unsigned seed = 99;
        for (int i = 0; i < 600; i++) { seed = seed * 1103515245u + 12345u; buf[i] = (unsigned char)(seed >> 16); }
        printf("%u\n", wide(buf, 600));
    }
    return 0;
}
