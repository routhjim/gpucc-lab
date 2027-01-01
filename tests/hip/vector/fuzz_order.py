# random nests over flat matrices, rows, members, sums; prints one C program
import random, sys
r = random.Random(int(sys.argv[1])); F = []; C = []
T = r.choice(["int", "double", "float", "unsigned char", "short", "long"])
for f in range(12):
    t = r.choice(["int", "double", "float", "unsigned char", "short", "long"]); ct = r.choice(["int", "int", "long", "unsigned", "unsigned long"]); shape = r.choice(["flat", "flat", "rows", "img"])
    jlo, ilo = r.choice([0, 0, 1, 2]), r.choice([0, 1, 1, 2]); neg = ct in ("int", "long") and r.random() < .2
    def el(a, di=0, dj=0):
        i = "i" if not di else "i %s %d" % ("-" if di < 0 else "+", abs(di)); j = "j" if not dj else "j %s %d" % ("-" if dj < 0 else "+", abs(dj))
        if shape == "rows": return "%s[%s][%s]" % (a, i, j)
        w = {"flat": "w", "img": a + "->w"}[shape]; b = a if shape == "flat" else a + "->p"
        e = "(%s) * %s" % (i, w) if di else "i * " + w
        return "%s[%s]" % (b, r.choice(["%s + %s" % (e, j), "%s + %s" % (j, e)]))
    off = lambda: el(r.choice("ab"), r.choice([0, 0, -1, -ilo if ilo else 0, 1]) if ilo else r.choice([0, 1]), r.choice([0, 0, 0, 0, -1 if jlo else 0, 1]))
    term = lambda: r.choice([off, off, lambda: "c[i]", lambda: "d[j]", lambda: str(r.randint(1, 9)), lambda: "k"])()
    ex = lambda: r.choice(["%s + %s", "%s * 3 + %s", "%s - %s", "%s"]) .replace("%s", "\0").replace("\0", "%s")
    def e():
        x = ex(); return x % tuple(term() for _ in range(x.count("%s")))
    st = []; red = ""; kind = r.random()
    if kind < .2: st.append("s %s %s;" % (r.choice(["+=", "-=", "^=" if t not in ("double", "float") else "+="]), el("a")))
    else:
        for _ in range(r.choice([1, 1, 2])): st.append("%s %s %s;" % (el("a", 0, 0), r.choice(["=", "+=", "-="]), e()))
        if r.random() < .2: st.append("s += i;" if r.random() < .5 else "s = s + " + el("b") + ";")
    pre = r.random() < .25; P = "d[j] = %d; " % r.randint(0, 5) if pre else ""; tmp = ""
    if r.random() < .2: P += "%s x = 0; " % t; st.append("x += %s;" % el("b")); tmp = " d[j] = x;"
    hdr = "for (i = %d; i < n; i++)" % ilo if not neg else "for (i = n - 1; i >= %d; i--)" % ilo
    arg = {"flat": "{t}* a, {t}* b", "rows": "{t}** a, {t}** b", "img": "struct M{f}* a, struct M{f}* b"}[shape].replace("{t}", t).replace("{f}", str(f))
    if shape == "img": F.append("struct M%d { %s w; %s* p; };" % (f, ct, t))
    F.append("NI long f%d(%s, %s* c, %s* d, %s n, %s m, %s w, int k) { %s i = 0, j; long s = 0; for (j = %d; j < m; j++) { %s%s { %s }%s } return s * 31 + i + j; }" % (f, arg, t, t, ct, ct, ct, ct, jlo, P, hdr, " ".join(st), tmp))
    C.append("  for (int q = 0; q < 14; q++) { static %s A[9000], B[9000], c[200], d[200], *ra[60], *rb[60]; for (int i = 0; i < 9000; i++) A[i] = (i * 37) %% 101, B[i] = (i * 53) %% 89; for (int i = 0; i < 200; i++) c[i] = i %% 7, d[i] = i %% 5; int n = N[q], m = M[q], w = W[q], o = O[q]; %s* a = A + 400, *b = o == 99999 ? B + 400 : A + 400 + o; for (int i = 0; i < 60; i++) { ra[i] = a + (q %% 3 == 1 ? 59 - i : q == 5 ? i * 7 %% 60 : q == 8 ? i / 2 : i) * w; rb[i] = b + (q %% 4 == 2 ? 59 - i : i) * w; }" % (t, t))
    args = {"flat": "a, b", "rows": "ra + 2, rb + 2", "img": "&ma, &mb"}[shape]
    if shape == "img": C.append("  struct M%d ma = {w, a}, mb = {w + (q == 6), b};" % f)
    C.append("  long z = f%d(%s, c, d, n, m, w, 3); h(&z, 8); h(A, sizeof A); h(B, sizeof B); h(d, sizeof d); printf(\"%d %%d %%lx\\n\", q, H); }" % (f, args, f))
print("#include <stdio.h>\n#include <stddef.h>\n#define NI __attribute__((noinline))\nstatic unsigned long H = 5; static void h(const void* p, size_t n) { const unsigned char* c = p; while (n--) H = (H ^ *c++) * 1099511628211ul; }")
print("static const int N[] = {40, 40, 50, 9, 5, 50, 50, 50, 30, 0, 3, 50, 50, 50}, M[] = {50, 100, 40, 33, 99, 60, 64, 48, 70, 60, 0, 90, 70, 50}, W[] = {60, 110, 60, 50, 101, 61, 66, 30, 72, 66, 66, 100, 71, 1}, O[] = {99999, 99999, 99999, 99999, 1, 99999, 99999, 0, 99999, 99999, 99999, 100, 35, 2};")
print("\n".join(F)); print("int main(void) {"); print("\n".join(C)); print("  return 0; }")
