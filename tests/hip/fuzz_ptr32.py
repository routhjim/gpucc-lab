#!/usr/bin/env python3
"""32-bit pointers against ordinary C: random structures whose members are written in many declaration
styles, some of them marked, and a program that fills, copies, walks and prints them.
The reference is gcc on the same program with `unsigned` in place of each marked pointer (layout), and
the values stored must come back.   tests/hip/fuzz_ptr32.py [--seeds N] [--start S] [--per-file K] [gpucc]"""
import argparse, os, random, subprocess, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
A = "__attribute__((gpucc_ptr32))"
SCALARS = ["char", "short", "int", "long", "unsigned char", "double", "float", "unsigned long long", "_Bool"]

def struct(r, tag, prev, wide):
    """One structure. wide=False: gpucc text; wide=True: the reference with unsigned members."""
    out, names, n = [], [], r.randint(1, 7)
    for i in range(n):
        k = r.random(); nm = f"m{i}"
        targets = [f"struct {tag}", "char", "void", "double", "const char", "struct undefd", "unsigned int"] + [f"struct {p}" for p in prev] + [f"T{p}" for p in prev]
        if k < 0.30:
            out.append(f"{r.choice(SCALARS)} {nm};"); names.append((nm, "s"))
        elif k < 0.60:
            t = r.choice(targets); m = r.choice([A + " ", A, " " + A + " ", "\n" + A + "\n"])
            q = r.choice(["", "const ", "volatile "])
            sp = r.choice(["", " "])
            out.append(f"unsigned {nm};" if wide else f"{t} *{sp}{m}{q or ' '}{nm};"); names.append((nm, "c" if q == "const " else "p"))      # c: a const member, written through a cast
        elif k < 0.70:
            t = r.choice(targets)
            out.append(f"unsigned {nm}, {nm}b; long *{nm}c;" if wide else f"{t} *{A} {nm}, *{A} {nm}b; long *{nm}c;")
            names += [(nm, "p"), (nm + "b", "p"), (nm + "c", "w")]
        elif k < 0.78:
            t = r.choice(["char", "int", f"struct {tag}"])
            out.append(f"unsigned {nm}; {t} *{nm}b;" if wide else f"{t} * {A} {nm}, *{nm}b;"); names += [(nm, "p"), (nm + "b", "w")]
        elif k < 0.86:
            d = r.randint(1, 5); t = r.choice(targets)
            out.append(f"unsigned {nm}[{d}];" if wide else f"{t} * {A} {nm}[{d}];"); names.append((nm + f"[{d-1}]", "p"))
        elif k < 0.90:
            out.append(f"unsigned {nm};" if wide else f"int (*{A} {nm})(int, char *);"); names.append((nm, "f"))
        elif k < 0.95:
            t = r.choice(targets)
            out.append(f"union {{ unsigned {nm}; char {nm}b; }};" if wide else f"union {{ {t} *{A} {nm}; char {nm}b; }};"); names.append((nm, "p"))
        else:
            out.append(f"struct {{ short a; unsigned p; }} {nm};" if wide else f"struct {{ short a; char *{A} p; }} {nm};"); names.append((nm + ".p", "p"))
    body = " ".join(out)
    style = r.random()
    if style < 0.6: txt = f"struct {tag} {{ {body} }}; typedef struct {tag} T{tag};"
    elif style < 0.8: txt = f"typedef struct {tag} {{ {body} }} T{tag};"
    else: txt = f"struct {tag};\ntypedef struct {tag} T{tag};\nstruct {tag}\n{{\n" + body.replace("; ", ";\n") + "\n};"
    return txt, names

def program(seed, per, wide, ovf):
    r = random.Random(seed); r2 = random.Random(seed + 1); prev, decl, body = [], [], []
    for i in range(per):
        tag = f"S{i}"; txt, names = struct(r, tag, prev[-3:], wide); prev.append(tag); decl.append(txt)
        plain = names
        body.append(f'printf("{tag} %d %d", (int)sizeof(struct {tag}), (int)_Alignof(struct {tag}));')
        for n, _ in plain: body.append(f'printf(" %d", (int)((char *)&a{i}.{n} - (char *)&a{i}));')
        for j, (n, k) in enumerate(plain):
            v = 0x1000 + 0x01234560 * (j + 1) % 0xfffff000
            if k == "s": body.append(f"a{i}.{n} = {j + 1};")
            elif k == "w": body.append(f"a{i}.{n} = (void *)0x7f00{v & 0xffffffff:08x}UL;")
            else:
                v &= 0x7fffffff
                if ovf and r2.random() < 0.6: v |= 0x80000000          # a value of the overflow window: address = v << sh
                to = f"*(void *{A} *)&a{i}.{n}" if k == "c" else f"a{i}.{n}"
                body.append(f"a{i}.{n} = {v}UL;" if wide else f"{to} = (void *){v << ovf if v >> 31 else v}UL;")
        body.append((f"memcpy(&b{i}, &a{i}, sizeof b{i});" if any(k == "c" for _, k in plain) else f"b{i} = a{i};") + f" pb{i} = &b{i};")      # (no assignment to a structure with a const member)
        for n, k in plain:
            if k == "s": body.append(f'printf(" %d", (int)pb{i}->{n});')
            elif k == "w": body.append(f'printf(" %lx", (unsigned long)pb{i}->{n});')
            else: body.append(f'printf(" %lx", {"DEC" if wide and ovf else ""}((unsigned long)pb{i}->{n}));')
        body.append('printf("\\n");')
    g = [f"static struct S{i} a{i}, b{i}, *pb{i};" if i % 2 else f"struct S{i} a{i}, b{i}; struct S{i} *pb{i};" for i in range(per)]
    return "#include <stdio.h>\n#include <string.h>\n#define DEC(x) ((x) >> 31 ? (x) << " + str(ovf) + " : (x))\n" + "\n".join(decl) + "\n" + "\n".join(g) + "\nint main(void) {\n" + "\n".join(body) + "\nreturn 0; }\n"

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("gpucc", nargs="?", default=os.path.join(ROOT, "build-hip/gpucc"))
    ap.add_argument("--seeds", type=int, default=20); ap.add_argument("--start", type=int, default=1); ap.add_argument("--per-file", type=int, default=40)
    ap.add_argument("--form", default="34g", choices=["34g", "10g", "4g"], help="-fptr32=; with 34g and 10g most values lie in the overflow window")
    o = ap.parse_args(); bad = 0
    with tempfile.TemporaryDirectory() as W:
        for s in range(o.start, o.start + o.seeds):
            open(f"{W}/g.c", "w").write(program(s, o.per_file, False, {'34g': 4, '10g': 2, '4g': 0}[o.form])); open(f"{W}/r.c", "w").write(program(s, o.per_file, True, {'34g': 4, '10g': 2, '4g': 0}[o.form]))
            subprocess.run(["gcc", "-w", "-O1", f"{W}/r.c", "-o", f"{W}/r"], check=True)
            for e in ("g", "g.o"):
                if os.path.exists(f"{W}/{e}"): os.remove(f"{W}/{e}")
            c = subprocess.run([os.path.join(ROOT, "tests/hip/grun.sh"), "60", o.gpucc, f"-fptr32={o.form}", f"{W}/g.c", "-o", f"{W}/g"], capture_output=True, text=True)
            want = subprocess.run([f"{W}/r"], capture_output=True, text=True).stdout
            got = subprocess.run([f"{W}/g"], capture_output=True, text=True).stdout if os.path.exists(f"{W}/g") else "did not compile: " + c.stderr[-300:]
            if got != want:
                bad += 1; d = [(x, y) for x, y in zip(want.splitlines(), got.splitlines()) if x != y][:2]
                print(f"seed {s}: DIFFERS {d or got[:300]}")
    print(f"fuzz_ptr32: {o.seeds} seeds, {o.seeds * o.per_file} structures, {bad} bad"); return bad != 0
sys.exit(main())
