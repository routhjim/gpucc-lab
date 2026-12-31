// The three opt2 stages that change the frame layout, all at work in one function: expression
// temporaries that become frame slots (o2_tmpslot_stage: a value held across a call inside an
// expression), slots that only hold one frame address (o2_addrslot_stage: the parameter of an inlined
// helper that is handed `&local`), and loop-invariant values that get a frame slot of their own when no
// register is free (the loop stage). Their slots must not overlap each other, the locals or the saved
// callee-saved registers; the order of the stages is described at opt2_run in src/gpu_ir_opt2.cuh.
// tests/hip/regress.sh compares the output with gcc's, with all passes on and with each of these
// stages (and the frame-slot stage) switched off in turn, which moves the others' slots.
#include <stdio.h>

typedef unsigned long ul;
struct acc { ul sum; ul cnt; int tag; unsigned char lo; short mid; };
static inline void acc_add(struct acc* a, ul v) { a->sum += v; a->cnt++; a->lo = (unsigned char)(a->lo + v); }
static inline ul acc_get(const struct acc* a) { return a->sum * 3 + a->cnt + a->tag + a->lo + a->mid; }
static inline void acc_fwd(struct acc* a, ul v) { acc_add(a, v ^ 1); }   // the address goes on to a nested helper

ul ext_calls;
ul ext(ul x) { ext_calls++; return (x >> 3) ^ (x << 2); }
double extd(double x) { ext_calls++; return x * 0.5 + 1.0; }

// integer temporaries across calls, one address slot, invariants with every register taken
ul st_int(const ul* p, int n, ul a, ul b, ul c, ul d, ul e, ul f) {
    struct acc A = {0, 0, 7, 3, -2};
    ul r = 0;
    for (int i = 0; i < n; i++) {
        ul inv = (a * b + c) * (d - e) + (f ^ a);
        ul inv2 = (b * c - d) * (e + f) + (a ^ c);
        r += p[i] * inv + ext(p[i] + inv2) * (p[i] ^ inv) + (ext(r) ^ ext(inv2 - p[i]));
        acc_add(&A, r ^ inv2);
    }
    return r + acc_get(&A);
}

// two loop levels (hoisted values of the inner and of the outer loop), temporaries inside both
ul st_nest(const ul* p, int n, int m, ul a, ul b, ul c, ul d) {
    struct acc A = {1, 2, 3, 4, 5}, B = {0, 0, 0, 0, 0};
    ul r = 0;
    for (int i = 0; i < n; i++) {
        ul oi = (a * b - c) * (d + a) + i * (b ^ d);
        for (int j = 0; j < m; j++) {
            ul ij = (oi * c + a) * (b - d) + (c ^ a) * oi;
            r += (p[j] + ij) * ext(p[j] ^ oi) + ext(ij + r) * (a + p[j]);
            acc_fwd(&A, r + ij);
        }
        acc_add(&B, ext(oi) + r * (c - i));
    }
    return r ^ acc_get(&A) ^ (acc_get(&B) << 1);
}

// floating-point temporaries (their own row of slots) next to integer ones
double st_fp(const double* p, int n, double a, double b, double c, ul k) {
    struct acc A = {0, 0, 1, 0, 0};
    double r = 0.0;
    for (int i = 0; i < n; i++) {
        double inv = (a * b + c) * (a - c) + b;
        ul ki = (k * 7 + 3) * (k - 5) + (k ^ 9);
        r += p[i] * inv + extd(p[i] + inv) * (p[i] - inv) + extd(r) * (double)(ext(ki + (ul)i) & 15);
        acc_add(&A, ki + (ul)(long)p[i]);
    }
    return r + (double)(acc_get(&A) & 0xFFFFF);
}

// no loop at all, and a loop without a call: each stage alone
ul st_plain(ul a, ul b, ul c) {
    struct acc A = {a, b, 9, 1, 1};
    acc_fwd(&A, c);
    return (a + ext(b)) * (b + ext(c)) + (c + ext(a)) * acc_get(&A);
}
ul st_loop(const ul* p, int n, ul a, ul b, ul c, ul d, ul e, ul f, ul g, ul h) {
    ul r = 0, s = 1, t = 2, u = 3;
    for (int i = 0; i < n; i++) {
        ul inv = (a * b + c) * (d - e) + (f ^ g) * (h + a);
        ul inv2 = (h * g - f) * (e + d) + (c ^ b) * (a - h);
        r += p[i] * inv; s ^= p[i] + inv2; t += (r ^ s) * inv2; u -= (t + inv) ^ p[i];
    }
    return r + s * 3 + t * 5 + u * 7 + a + b + c + d + e + f + g + h;
}

int main(void) {
    ul p[12]; double q[12];
    for (int i = 0; i < 12; i++) { p[i] = (ul)((i * 37 + 11) % 23 - 9); q[i] = (double)((i * 37 + 11) % 23 - 9) * 0.25; }
    ul h = 0;
    for (int n = 0; n <= 12; n += 3) for (int vi = -3; vi <= 9; vi += 4) { ul v = (ul)(long)vi;
        h = h * 1000003ul + (ul)st_int(p, n, v, v + 1, 3 - v, v * 5, 7, v ^ 6);
        h = h * 1000003ul + (ul)st_nest(p, n / 3, n, v, 2 - v, v + 4, 9);
        h = h * 1000003ul + (ul)(long)(st_fp(q, n, (double)vi, 1.5, (double)(vi - 2), v) * 8.0);
        h = h * 1000003ul + (ul)st_plain(v, v + n, n - v);
        h = h * 1000003ul + (ul)st_loop(p, n, v, 1, 2 + v, 3, 4 - v, 5, 6, 7 * v);
        printf("n=%d v=%d %016lx calls=%lu\n", n, vi, h, ext_calls);
    }
    return 0;
}
