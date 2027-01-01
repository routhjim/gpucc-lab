#!/usr/bin/env python3
"""Random macros that name themselves and each other, for the preprocessor: gen_selfmacro.py <seed>. The text is no C program: compare
what the preprocessor makes of it with gcc -E, token by token (tests/hip/pp_tokens.py)."""
import random, sys

r = random.Random(int(sys.argv[1]))
OBJ = ["lo", "hi", "aa", "bb", "foo"]
FUN = ["F", "G", "H", "P"]
PLAIN = ["x", "p", "q1", "7", "+", "-", "->", "2", "zz"]
npar = {f: r.choice([1, 1, 2, 3]) for f in FUN}
out = []


def call(f, arg, depth):
    return "%s(%s)" % (f, ", ".join(arg(depth - 1) for _ in range(npar[f])))


def text(par, depth, funs):
    """replacement list: names, parameters, calls"""
    w = []
    for _ in range(r.randint(1, 5)):
        k = r.randrange(10)
        if k < 3 and par:
            w.append(r.choice(par))
        elif k < 6:
            w.append(r.choice(OBJ))
        elif k < 8 and depth and funs:
            w.append(call(r.choice(funs), lambda d: text(par, d, funs), depth))
        else:
            w.append(r.choice(PLAIN))
    return " ".join(w)


for o in OBJ:
    if r.randrange(5):
        out.append("#define %s (%s)" % (o, text([], 1, FUN if r.randrange(3) == 0 else [])))
for f in FUN:
    par = ["a", "b", "c"][:npar[f]]
    k = r.randrange(6)
    if k == 0:
        body = "#" + par[0] + " " + text(par, 0, [])
    elif k == 1:
        body = "%s##%s %s" % (r.choice(["l", "h", "x", "fo"]), par[0], par[-1])
    elif k == 2:
        body = "%s##_t %s" % (par[0], par[-1])
    else:
        body = "{ %s }" % text(par, 1, FUN)
    out.append("#define %s(%s) %s" % (f, ", ".join(par), body))


def use(depth):
    k = r.randrange(6)
    if k < 2 and depth > 0:
        return call(r.choice(FUN), use, depth)
    return r.choice(OBJ + ["x", "o", "i", "9"])


for i in range(40):
    out.append("t%d: %s ;" % (i, call(r.choice(FUN), use, 3)))
print("\n".join(out))
