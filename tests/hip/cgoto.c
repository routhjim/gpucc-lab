// Computed goto against every pass that walks control flow. Each address-taken label is a possible
// target of each `goto *`, so: a loop that holds such a label has a second entry (nothing may be
// hoisted in front of it, inverted, or vectorised), an `if` arm that holds one cannot become a
// conditional move, an object of a block that holds one is alive whenever the label is reached, and
// a jump table of label numbers sits beside the jump table of a dense switch.
// Output is compared with gcc's, plain, with -fprofile, with opt2 off, through both host back ends,
// with -fvectorize and with the compare-chain dispatch of -mcmodel=kernel (tests/hip/regress.sh).
#include <stdio.h>
#include <string.h>

#define NOINL __attribute__((noinline))
enum { OP_ADD, OP_SUB, OP_MUL, OP_LOADK, OP_JNZ, OP_SWITCH, OP_SCALE, OP_HALT, OP_N };

// An interpreter: threaded dispatch, an invariant product in every handler, a dense switch inside a
// handler, a block-local array at a label.
NOINL static long interp(const unsigned char *code, const int *k, int n, int scale, int bias) {
    static void *const tab[OP_N] = { &&do_add, &&do_sub, &&do_mul, &&do_loadk, &&do_jnz, &&do_switch, &&do_scale, &&do_halt };
    long acc = 1, reg = 0;
    int pc = 0, steps = 0;
    goto *tab[code[pc]];
do_add:
    acc += k[code[pc + 1] % n] + scale * bias;
    pc += 2;
    if (++steps > 5000) return -1;
    goto *tab[code[pc]];
do_sub:
    acc -= k[code[pc + 1] % n] - scale * bias;
    pc += 2;
    if (++steps > 5000) return -2;
    goto *tab[code[pc]];
do_mul:
    acc = acc * (k[code[pc + 1] % n] | 1) % 1000003;
    pc += 2;
    goto *tab[code[pc]];
do_loadk:
    reg = k[code[pc + 1] % n] + scale * bias;
    pc += 2;
    goto *tab[code[pc]];
do_jnz:
    if (reg > 0) { reg--; pc -= code[pc + 1]; } else pc += 2;
    if (++steps > 5000) return -3;
    goto *tab[code[pc]];
do_switch:
    switch (code[pc + 1] & 7) {
        case 0: acc += 3; break;
        case 1: acc ^= 0x55; break;
        case 2: acc += reg * 7; break;
        case 3: acc -= scale; break;
        case 4: acc = acc * 3 + 1; break;
        case 5: acc += bias * 2; break;
        case 6: acc ^= acc >> 3; break;
        default: acc += 11; break;
    }
    pc += 2;
    goto *tab[code[pc]];
do_scale: {
        int tmp[6];
        for (int i = 0; i < 6; i++) tmp[i] = k[(i + code[pc + 1]) % n] * scale;
        for (int i = 0; i < 6; i++) acc += tmp[i] ^ i;
    }
    pc += 2;
    goto *tab[code[pc]];
do_halt:
    return acc * 31 + steps;
}

// A counted loop with a label in its body that is entered from outside. `n * m` and `&a[0]` are
// invariant in the loop, but code put in front of the loop does not run when it is entered at
// `inside`; the loop is a vector loop but for the label.
NOINL static int midloop(int *a, const int *b, int n, int m, int entry) {
    void *e = entry ? &&inside : &&top;
    int i = 1, s = 0;
    goto *e;
top:
    for (i = 0; i < n; i++) {
        a[i] += b[i] * m;
inside:
        s += a[i] + n * m;
    }
    return s;
}

// The same with a while loop (loop inversion) and a second label behind the loop.
NOINL static long midwhile(const long *v, int n, int k, int entry) {
    static void *const where[3] = { &&head, &&body, &&out };
    long s = 0;
    int i = 0;
    if (entry == 1) i = 2;
    if (entry == 2) s = 1000;
    goto *where[entry];
head:
    while (i < n) {
        s += v[i] * k;
body:
        s ^= (long)k * k + i;
        i++;
    }
out:
    return s + i;
}

// A loop whose only label is its head: `goto *` is the back edge.
NOINL static unsigned backedge(const unsigned *p, int n, unsigned mul) {
    void *again = &&loop;
    unsigned h = 2166136261u;
    int i = 0;
loop:
    h = (h ^ p[i]) * (mul * 16777619u);
    i++;
    if (i < n) goto *again;
    return h;
}

// Arms of an `if` that hold a label: not a conditional move. `skip` is a join that is also entered
// from the dispatch.
NOINL static int arms(int x, int y, int sel) {
    static void *const t[4] = { &&start, &&in_arm, &&skip, &&in_else };
    int r = 100;
    goto *t[sel & 3];
start:
    if (x > y) {
in_arm:
        r = x;
    } else {
in_else:
        r = y + 1;
    }
skip:
    r += y;
    return r;
}

// Jump chains: a label that only jumps on, a conditional jump over a `goto *`.
NOINL static int chains(int v, int sel) {
    void *t = sel ? &&hop : &&land;
    int r = v;
    if (v & 1) goto *t;
    r += 5;
    goto fin;
hop:
    goto land;
land:
    r = r * 3 + sel;
fin:
    return r;
}

// Blocks with their own objects, left and re-entered through the dispatch: the objects of a block
// that has ended must not share bytes with what is alive at the label jumped to.
NOINL static long scopes(int n) {
    void *next = &&first;
    long total = 0;
    int round = 0;
again:
    goto *next;
first: {
        int a[8];
        for (int i = 0; i < 8; i++) a[i] = i * n + round;
        total += a[3] + a[7];
        next = &&second;
        goto again;
    }
second: {
        long b[4];
        for (int i = 0; i < 4; i++) b[i] = total + i;
        total += b[2] - b[1] + b[3];
        next = round++ < 3 ? &&first : &&third;
        goto again;
    }
third: {
        char c[16];
        memset(c, round, sizeof c);
        total += c[5] * 2;
        if (total & 1) { next = &&done; goto again; }
    }
done:
    return total;
}

// A block-local object that is alive at a label inside its block, reached again by a backward `goto *`.
NOINL static int backlive(int n) {
    int out = 0;
    {
        int x[4] = { n, n + 1, n + 2, n + 3 };
        void *l = &&back;
        int c = 0;
back:
        out += x[c & 3];
        { int y[4] = { c, c, c, c }; out += y[2]; }
        if (++c < 6) goto *l;
    }
    { int z[4] = { 9, 9, 9, 9 }; out += z[1]; }
    return out;
}

// A leaf without calls and with a table of label differences: a state machine over a string.
NOINL static int fsm(const char *s) {
    static const int off[] = { &&st_a - &&st_a, &&st_b - &&st_a, &&st_c - &&st_a, &&st_end - &&st_a };
    int n = 0, st = 0;
    goto *(&&st_a + off[st]);
st_a:
    if (!*s) goto *(&&st_a + off[3]);
    st = (*s++ == 'x') ? 1 : 0; n += 1;
    goto *(&&st_a + off[st]);
st_b:
    if (!*s) goto *(&&st_a + off[3]);
    st = (*s++ == 'y') ? 2 : 0; n += 10;
    goto *(&&st_a + off[st]);
st_c:
    if (!*s) goto *(&&st_a + off[3]);
    st = (*s++ == 'x') ? 1 : 0; n += 100;
    goto *(&&st_a + off[st]);
st_end:
    return n * 4 + st;
}

// Two loops nested, the inner one entered at a label from a dispatch in the outer one.
NOINL static long nest(const int *m, int rows, int cols, int w) {
    long s = 0;
    for (int r = 0; r < rows; r++) {
        void *t = (r & 1) ? &&odd : &&even;
        int c = 0;
        goto *t;
even:
        for (c = 0; c < cols; c++) {
            s += m[r * cols + c] * w;
odd:
            s += (long)w * cols - c;
        }
    }
    return s;
}

int main(void) {
    static const unsigned char prog[] = {
        OP_LOADK, 2, OP_ADD, 1, OP_SWITCH, 0, OP_SWITCH, 1, OP_SWITCH, 2, OP_SWITCH, 3, OP_SCALE, 4, OP_MUL, 3,
        OP_SWITCH, 4, OP_SWITCH, 5, OP_SUB, 5, OP_SWITCH, 6, OP_SWITCH, 7, OP_JNZ, 24, OP_ADD, 6, OP_HALT, 0 };
    static const int k[7] = { 3, 17, 9, 40, 5, 11, 2 };
    printf("interp %ld\n", interp(prog, k, 7, 3, 5));
    printf("interp2 %ld\n", interp(prog, k, 5, -2, 7));
    int a[40], b[40];
    for (int i = 0; i < 40; i++) { a[i] = i * 3 - 7; b[i] = 40 - i; }
    printf("midloop0 %d\n", midloop(a, b, 40, 3, 0));
    printf("midloop1 %d\n", midloop(a, b, 40, 5, 1));
    printf("midloop2 %d\n", midloop(a, b, 1, 5, 1));
    long v[16];
    for (int i = 0; i < 16; i++) v[i] = i * i - 20;
    for (int e = 0; e < 3; e++) printf("midwhile%d %ld\n", e, midwhile(v, 16, 7 + e, e));
    unsigned u[9] = { 1, 2, 3, 0xdeadbeef, 5, 6, 7, 8, 9 };
    printf("backedge %u\n", backedge(u, 9, 3) ^ backedge(u, 1, 5));
    int r = 0;
    for (int s = 0; s < 4; s++) r = r * 7 + arms(s + 2, 4, s) + arms(9, s, s);
    printf("arms %d\n", r);
    printf("chains %d\n", chains(4, 0) + 10 * chains(7, 1) + 1000 * chains(9, 0) + 100000 * chains(6, 1));
    printf("scopes %ld\n", scopes(5) * 1000 + scopes(8));
    printf("backlive %d\n", backlive(3) + backlive(40));
    printf("fsm %d\n", fsm("xyxyxxyzxy") + 100000 * fsm(""));
    int m[35];
    for (int i = 0; i < 35; i++) m[i] = (i * 37) % 23;
    printf("nest %ld\n", nest(m, 5, 7, 3));
    return 0;
}
