#!/usr/bin/env python3
"""fuzz_bitsel.py <seed> [functions]: a random C program whose loops choose by a bit of data: `if (x & m) <arm>` and if/else with short arms, in all integer
types, with arms that read their old value, share temporaries, load from memory or a local array behind a limit, change the tested value or the mask
(GPUCC_BITSEL, src/gpu_ir_bitsel.cuh; tests/hip/bitsel.c). Defined C: any two compilers print the same."""
import random, sys
R = random.Random(int(sys.argv[1])); NF = int(sys.argv[2]) if len(sys.argv) > 2 else 24
U = ["unsigned char", "unsigned short", "unsigned", "unsigned long"]; T = U + ["signed char", "short", "int", "long"]
print("#include <stdio.h>\n#define NI __attribute__((noinline))\nstatic unsigned char d1[512]; static unsigned short d2[512]; static unsigned d4[512]; static unsigned long d8[512];")
print("NI void fill(unsigned long *a, unsigned long k) { for (int i = 0; i < 8; i++) a[i] = i * k + 3; }")
def c(): return str(R.choice([1, 2, 3, 5, 7, 0x1021, 255, 128, 0xEDB88320, R.randrange(1 << 31)])) + "ul"
def cond(vs):
    x = R.choice(["d1[(i >> 3) & 511]", "d1[i & 511]", "d2[i & 511]", "d4[i & 511]", "d8[i & 511]", "w", "w", "i"] + vs)
    m = R.choice(["m", "m", "(1ul << (i & 7))", "%dul" % (1 << R.randrange(8)), "%dul" % (1 << R.randrange(8)), "%dul" % (1 << R.randrange(64)), "6ul", "1ul"])
    e = "(unsigned long)%s & %s" % (x, m) if R.random() < 0.75 else "(unsigned long)%s >> (i & 7) & 1" % x
    return R.choice(["%s", "%s", "!(%s)", "(%s) == 0"]) % e
def step(v, vs):
    o = R.choice([v, v, v, "w", "q", "i"] + vs); k = R.random()
    if k < 0.15: return "%s += %s;" % (v, c())
    if k < 0.25: return "%s |= %s;" % (v, c())
    if k < 0.35: return "%s ^= (unsigned long)%s;" % (v, o)
    if k < 0.45: return "%s = (unsigned long)%s * 2 + %d;" % (v, v, R.randrange(3))
    if k < 0.55: return "%s = ((unsigned long)%s >> 1) ^ %s;" % (v, v, c())
    if k < 0.62: return "%s = -(unsigned long)%s;" % (v, o)
    if k < 0.69: return "%s = ~(unsigned long)%s;" % (v, o)
    if k < 0.76: return "%s = (unsigned long)%s - %s;" % (v, o, c())
    if k < 0.82: return "%s = (unsigned long)%s << %d;" % (v, o, R.randrange(1, 5))
    if k < 0.88: return "%s = %s;" % (v, R.choice([o, c(), "0", "1"]))
    if k < 0.92: return "%s += d4[w & 511];" % v
    if k < 0.96: return "if (q < 8) %s += a[q];" % v
    return "d4[w & 511] ^= %s;" % c()
for f in range(NF):
    vs = ["v%d" % j for j in range(R.randrange(1, 4))]
    print("NI unsigned long f%d(unsigned long w, unsigned long m, long n) {\n  unsigned long s = 0, q = w, a[8]; %s\n  fill(a, w);" % (f, " ".join("%s %s = %d;" % (R.choice(T), v, R.randrange(200)) for v in vs)))
    print("  for (long i = 0; i < n; i++) {")
    for _ in range(R.randrange(1, 5)):
        v = R.choice(vs); k = R.random()
        arm = lambda: " ".join(step(v if R.random() < 0.85 else R.choice(vs), vs) for _ in range(R.choice([1, 1, 1, 2, 3])))
        if k < 0.5: print("    if (%s) { %s }" % (cond(vs), arm()))
        elif k < 0.9: print("    if (%s) { %s } else { %s }" % (cond(vs), arm(), arm()))
        else: print("    %s = (%s) ? (unsigned long)%s + 1 : (unsigned long)%s * 2;" % (v, cond(vs), R.choice(vs), R.choice(vs)))
        if R.random() < 0.3: print("    %s" % step(R.choice(vs), vs))
    print("    %s\n    %s s = s * 31 + %s;" % (R.choice(["m >>= 1; if (!m) m = 128;", "m = m << 1 | m >> 63;", "", ""]), R.choice(["w = (w >> 1) ^ (w << 63);", "w = w * 6364136223846793005ul + 1;", "q = w >> 50;"]), " + ".join("(unsigned long)%s * %d" % (v, 2 * j + 1) for j, v in enumerate(vs))))
    print("  }\n  return s + %s;\n}" % " + ".join("(unsigned long)%s" % v for v in vs))
print("int main(void) {\n  unsigned long r = 88172645463325252ul;\n  for (int i = 0; i < 512; i++) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; d1[i] = r; d2[i] = r >> 8; d4[i] = r >> 16; d8[i] = r; }")
for f in range(NF): print('  printf("%d %%lx", f%d(r, 128, 700)); printf(" %%lx\\n", f%d(%dul, 1, 65));' % (f, f, f, R.randrange(1 << 62)))
print("  return 0;\n}")
