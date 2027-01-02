#!/usr/bin/env python3
"""declimits.py <gpucc> <work directory>: programs at and past the sizes of the compiler's fixed tables. Each must give what gcc's program gives or
be refused with an error that names a limit; never a program that does something else."""
import os, subprocess, sys
G, W = sys.argv[1], sys.argv[2]
J = "".join
P = {}
for n in (8, 9, 16, 24, 40):
    P[f"anonymous{n}"] = ("struct s {" + J((f"int a{i}; struct {{" if i % 2 else f"union {{ long u{i}; struct {{ int q{i};") for i in range(n)) + "int x;" +
        J(("};" if i % 2 else "}; };") + f"int b{i};" for i in reversed(range(n))) + '}; int main(void) { struct s v; v.x = 3; printf("%zu %zu %d\\n", sizeof v, __builtin_offsetof(struct s, x), v.x); }')
for n in (12, 20, 30, 60):
    P[f"structs{n}"] = "struct s {" + J(f"int a{i}; struct {{" for i in range(n)) + "int x;" + J(f"}} s{i}; int b{i};" for i in reversed(range(n))) + '}; int main(void) { printf("%zu\\n", sizeof(struct s)); }'
    P[f"blocks{n}"] = "int main(void) { int r = 1;" + J(f"{{ int r{i} = r + {i}; if (r{i}) {{ r += r{i};" for i in range(n)) + "}}" * n + 'printf("%d\\n", r > 0); }'
    P[f"init{n}"] = "struct s0 { int a; };" + J(f"struct s{i} {{ int b; struct s{i-1} p; int e; }};" for i in range(1, n + 1)) + f"struct s{n} g = " + "{1," * n + "{9}" + ",2}" * n + \
        ';int main(void) { unsigned s = 0; for (unsigned i = 0; i < sizeof g / 4; i++) s = s * 3 + ((int *)&g)[i]; printf("%u\\n", s); }'
    P[f"product{n}"] = "unsigned g = 4, h = 3; int main(void) { printf(\"%u\\n\", " + "(h * " * n + "g" + " + 1)" * n + "); }"
    P[f"index{n}"] = "int a[4] = {1, 2, 3, 0}; int main(void) { printf(\"%d\\n\", " + "a[" * n + "0" + "]" * n + "); }"
for n in (11, 12, 13, 16):
    P[f"dimensions{n}"] = "char g" + "[2]" * n + '; int main(void) { printf("%zu %zu\\n", sizeof g, sizeof g[0]); }'
for n in (250, 256, 257, 1000):
    P[f"parameters{n}"] = "__attribute__((noinline)) int f(" + ",".join(f"int a{i}" for i in range(n)) + ") { unsigned s = 0;" + J(f"s = s * 3 + a{i};" for i in range(n)) + "return s; } int main(void) { printf(\"%d\\n\", f(" + ",".join(map(str, range(n))) + ")); }"
for n in (64, 200):
    P[f"calls{n}"] = "static int f(int x) { return x + 1; } int main(void) { printf(\"%d\\n\", " + "f(" * n + "0" + ")" * n + "); }"
bad = refused = 0
for name, text in P.items():
    b = f"{W}/lim_{name}"
    open(b + ".c", "w").write("#include <stdio.h>\n" + text + "\n")
    subprocess.run(["gcc", "-w", "-O0", b + ".c", "-o", b + ".g"], check=True)
    want = subprocess.run([b + ".g"], capture_output=True, timeout=60).stdout
    if os.path.exists(b + ".n"): os.remove(b + ".n")
    r = subprocess.run([G, "-w", b + ".c", "-o", b + ".n"], capture_output=True, text=True, timeout=300)
    if r.returncode == 0 and os.path.exists(b + ".n"):
        got = subprocess.run([b + ".n"], capture_output=True, timeout=60).stdout
        if got != want: bad += 1; print(f"WRONG {name}: {got!r}, gcc {want!r}")
    elif any(w in r.stderr for w in ("limit", "too large", "than gpucc can handle")): refused += 1
    else: bad += 1; print(f"{name}: no clear error: {r.stderr[:200]}")
print(f"limits: {len(P)} programs, {refused} refused, {bad} wrong"); sys.exit(bad != 0)
