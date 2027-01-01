#!/usr/bin/env python3
"""One error put into valid programs, with gcc as the judge: does the checker (src/check.hpp) refuse what gcc refuses, and only that?

    spoil.py --chk <checker> --work <dir> [--count N] [--seed S] [--steps N] [--std gnu17] [--show K] <list of valid preprocessed files>

Every program is a valid preprocessed file with one token of its own text (not of its headers) removed, doubled, exchanged or put in. What gcc then says sorts it:
    missed    gcc refuses, the checker does not (by gcc's message)
    wrong     gcc takes it, the checker refuses: must be none
"""
import argparse, collections, concurrent.futures as cf, os, random, re, subprocess

TOK = re.compile(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|[A-Za-z_$][\w$]*|\.?\d(?:[eEpP][-+]|[\w.])*|\.\.\.|<<=|>>=|->|\+\+|--|<<|>>|[-+*/%&|^<>=!]=|&&|\|\||[^\s\w]')
PUT = [";", ")", "(", "}", "{", ",", "]", "[", "int", "else", "break;", "continue;", "case 1:", "=", "*", "&", "x", "5", "struct", "return", ":", "?", "static", "->", ".", "const", "1.5", "++", "\"s\"", "goto", "void", "!", "-"]


def own_part(s):
    """offset behind the last piece of a header: what follows the last marker that goes back to the file itself"""
    first = re.match(r'# \d+ "([^"]*)"', s)
    at = 0
    if first:
        for m in re.finditer(r'(?m)^# \d+ "([^"]*)"( \d)*.*\n', s):
            at = m.end() if m.group(1) == first.group(1) else len(s)
    return at


def spoil(s, r):
    a = own_part(s)
    t = list(TOK.finditer(s, a))
    t = [m for m in t if m.group(0) != "#"]
    if len(t) < 20:
        return None
    m = r.choice(t)
    w = r.randrange(10)
    if w < 5:
        # removing matters most for the small signs
        for _ in range(4):
            if re.match(r"\w", m.group(0)):
                m = r.choice(t)
        return "without " + m.group(0), s[:m.start()] + " " + s[m.end():]
    if w < 6:
        return "twice " + m.group(0), s[:m.end()] + " " + s[m.start():]
    if w < 8:
        p = r.choice(PUT)
        return "put in " + p, s[:m.start()] + " " + p + " " + s[m.start():]
    if w < 9:
        n = r.choice(t)
        return "%s for %s" % (n.group(0), m.group(0)), s[:m.start()] + " " + n.group(0) + " " + s[m.end():]
    n = t[min(t.index(m) + 1, len(t) - 1)]
    return "exchanged", s[:m.start()] + n.group(0) + " " + m.group(0) + s[n.end():] if n is not m else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--chk", required=True); p.add_argument("--work", required=True); p.add_argument("--count", type=int, default=1000); p.add_argument("--seed", type=int, default=1)
    p.add_argument("--steps", default="1"); p.add_argument("--std", default="gnu17"); p.add_argument("--show", type=int, default=2); p.add_argument("--max", type=int, default=400000); p.add_argument("list")
    a = p.parse_args()
    files = [l.strip() for l in open(a.list)]
    files = [f for f in files if os.path.getsize(f) < a.max]
    os.makedirs(a.work, exist_ok=True)

    def one(n):
        r = random.Random(a.seed * 1000003 + n)
        k = spoil(open(r.choice(files), errors="surrogateescape").read(), r)
        if not k or k[1] is None:
            return None
        f = "%s/s%06d.i" % (a.work, n)
        open(f, "w", errors="surrogateescape").write(k[1])
        g = subprocess.run(["gcc", "-std=" + a.std, "-w", "-fmax-errors=1", "-fsyntax-only", f], capture_output=True, text=True, errors="replace")
        e = [l for l in g.stderr.split("\n") if "error: " in l]
        return f, k[0], g.returncode != 0, e[0].split("error: ", 1)[1] if e else ""

    with cf.ThreadPoolExecutor(2) as ex:
        res = [x for x in ex.map(one, range(a.count)) if x]
    lst = a.work + "/list"
    open(lst, "w").write("".join(x[0] + "\n" for x in res))
    out = subprocess.run([a.chk, "-v", "-s", a.steps, "@" + lst], capture_output=True, text=True, errors="replace").stdout
    said = {}
    for l in out.split("\n"):
        m = re.search(r"\[(\S+?/s\d+\.i)\]", l)
        if m:
            said.setdefault(m.group(1), l)
    missed, wrong, ok, fine = collections.defaultdict(list), [], 0, 0
    for f, what, refused, msg in res:
        if refused and f in said:
            ok += 1
        elif refused:
            missed[re.sub(r"[‘'][^’']*[’']", "X", msg)].append((f, what, msg))
        elif f in said:
            wrong.append((f, what, said[f]))
        else:
            fine += 1
        if (refused and f in said) or (not refused and f not in said):
            os.unlink(f)
    for k, v in sorted(missed.items(), key=lambda x: -len(x[1])):
        print("missed %4d  %s" % (len(v), k))
        for f, what, msg in v[:a.show]:
            print("             %s (%s) %s" % (f, what, msg[:150]))
    for w in wrong:
        print("WRONG", *w)
    print("%d programs: gcc refuses %d, of these refused %d, missed %d; gcc takes %d, of these wrongly refused %d" % (len(res), ok + sum(map(len, missed.values())), ok, sum(map(len, missed.values())), fine + len(wrong), len(wrong)))


main()
