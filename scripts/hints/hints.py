#!/usr/bin/env python3
"""Predicted profiles ("hints") from a language model, in the format of docs/profile.md.

  hints.py sites   PROG                 list every function, loop and `if` of the program with its key
  hints.py prompts PROG --workload "what the program will be run on" [--entry main] [--top 24] [--overview 150]
  hints.py ask     PROG --endpoint http://host:port/v1 --model NAME      (optional, see below)
  hints.py merge   PROG [--out FILE]    check the replies and write the hints file

PROG is one of the benchmark programs of scripts/profile/pgo_bench.py, or `--files a.c b.c --flag -I...`
with any name. Files live in $GPUCC_HINTS_WORK/PROG (default scripts/hints/work/PROG):
  sites.json            what gpucc sees: functions, their preprocessed text, the sites and their nesting
  prompts/*.txt         one overview prompt, then one prompt per function chosen by a static ranking
  replies/*.txt         the model's answers, same file names
  PROG.hints            the result: `src=predicted` lines

The script is model-agnostic: it writes prompts and reads replies. Whoever answers (a person, a chat
model through `ask`, an agent reading the files) writes one line per prediction:

  fn <function> calls=<N>               times the function runs in the workload described (0 = never)
  loop <function> +<line> trip=<T>      average iterations each time the loop is reached
  if <function> +<line> p=<P>           probability that the condition is true
  cold <function> <function> ...        shorthand for calls=0
  cold-rest                             calls=0 for every function without a `fn` line in any reply (honoured in the overview reply only)
  show <function> ...                   in the overview reply: functions to prompt for in the second round
  noalias <function> +<line> a=<expr> b=<expr>     an unchecked claim; goes to the [unverified] section
each optionally followed by conf=<0..1>. A loop or if line may add x=<N>: the times the statement is reached
per call of the function, for the cases the nesting does not explain (a loop re-entered through `goto`,
a `switch` arm that is taken almost always). Lines the script cannot match to a site are reported and dropped.
`merge` turns the local quantities into the counts of the file format: a site is reached
calls x (trip counts of the loops around it) x (probabilities of the `if` arms around it) times;
loops and ifs the model did not mention take part in that product with trip=4 and p=0.5 and are
not written to the file.

`ask` posts each prompt to an OpenAI-compatible chat endpoint (POST <endpoint>/chat/completions) and
stores the answer as the reply. Nothing else in this script uses the network.
"""
import argparse, json, math, os, re, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "scripts", "profile"))
WORKROOT = os.environ.get("GPUCC_HINTS_WORK", os.path.join(HERE, "work"))
DEF_TRIP, DEF_P, DEF_SWITCH = 4.0, 0.5, 0.25
KW = {"if", "for", "while", "do", "else", "switch", "case", "default", "return", "goto", "break", "continue", "sizeof"}
NOT_FN = KW | {"__attribute__", "__asm__", "asm", "__extension__", "_Static_assert", "__typeof__", "typeof", "__declspec"}

LIT = re.compile(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'')
TOK = re.compile(r'[A-Za-z_$][A-Za-z0-9_$]*|[0-9][A-Za-z0-9_.]*|\S')


def preprocessed(gpucc, flags, src):
    """The text gpucc compiles for one source file (GPUCC_DUMP_DIR is the compiler's own debug dump)."""
    with tempfile.TemporaryDirectory() as d:
        env = dict(os.environ, GPUCC_DUMP_DIR=d)
        r = subprocess.run(["timeout", "300", gpucc, "-c"] + flags + [src, "-o", os.path.join(d, "x.o")],
                           env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        p = os.path.join(d, "pp_src.txt")
        if not os.path.exists(p):
            sys.exit(f"gpucc gave no preprocessed text for {src}: {r.stderr.decode(errors='replace')[-300:]}")
        return open(p, "rb").read().replace(b"\0", b" ").decode("latin-1")


def blank_literals(text):
    return LIT.sub(lambda m: m.group(0)[0] + " " * (len(m.group(0)) - 2) + m.group(0)[-1] if len(m.group(0)) > 1 else m.group(0), text)


def find_functions(text):
    """(name, offset of '{', offset of matching '}') of every function definition in preprocessed text."""
    out, depth, start = [], 0, -1
    name = None
    for m in re.finditer(r"[{}]", text):
        c, o = m.group(0), m.start()
        if c == "{":
            if depth == 0:
                start, name = o, None
                j = o - 1
                while j >= 0 and text[j].isspace():
                    j -= 1
                # skip trailing attribute lists / K&R is not handled: walk back over ( ... ) groups
                while j >= 0 and text[j] == ")":
                    d = 0
                    while j >= 0:
                        if text[j] == ")": d += 1
                        elif text[j] == "(":
                            d -= 1
                            if d == 0: break
                        j -= 1
                    k = j - 1
                    while k >= 0 and text[k].isspace(): k -= 1
                    e = k + 1
                    while k >= 0 and (text[k].isalnum() or text[k] in "_$"): k -= 1
                    ident = text[k + 1:e]
                    if ident and ident not in NOT_FN and not ident[0].isdigit():
                        name = ident
                        break
                    if not ident:
                        break
                    j = k
                    while j >= 0 and text[j].isspace(): j -= 1
            depth += 1
        else:
            depth -= 1
            if depth == 0 and name:
                out.append((name, start, o))
            if depth < 0:
                depth = 0
    return out


class Fn:
    pass


def analyse_function(name, text, clean, b0, b1):
    """Sites of one function with their nesting. `clean` is `text` with literals blanked."""
    f = Fn()
    f.name = name
    ls = text.rfind("\n", 0, b0) + 1                      # start of the brace line
    body = text[ls:b1 + 1]
    lines = body.split("\n")
    # code-line number of each physical line: lines with code above it, the brace line being 0
    num, n, offs, o = [], 0, [], ls
    for i, l in enumerate(lines):
        num.append(n)
        offs.append(o)
        o += len(l) + 1
        seg = l if i else text[b0:ls + len(l)]           # on the brace line only what follows the brace counts
        if seg.strip():
            n += 1
    f.text = [(num[i], l) for i, l in enumerate(lines) if l.strip()]
    f.nlines = n
    toks = [(m.group(0), m.start()) for m in TOK.finditer(clean, b0, b1 + 1)]

    def line_of(off):
        lo, hi = 0, len(offs) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if offs[mid] <= off: lo = mid
            else: hi = mid - 1
        return lo

    def key(ti):
        t, off = toks[ti]
        li = line_of(off)
        same = ("if",) if t == "if" else ("for", "while", "do")
        seq = 0
        k = ti - 1
        while k >= 0 and toks[k][1] >= max(offs[li], b0):
            if toks[k][0] in same: seq += 1
            k -= 1
        return num[li], seq, lines[li].strip()

    f.sites = []      # dicts: kind, line, seq, text, parent (index or -1), arm ('body'|'then'|'else'|'switch'), depth
    f.calls = []      # (callee name, loop depth)
    n_tok = len(toks)

    def skip_parens(i):            # toks[i] is '(' -> index after the matching ')'
        d = 0
        while i < n_tok:
            t = toks[i][0]
            if t == "(": d += 1
            elif t == ")":
                d -= 1
                if d == 0: return i + 1
            i += 1
        return i

    def note_calls(a, b, ctx):
        depth = sum(1 for p in chain(ctx) if p[0] != "sw" and f.sites[p[0]]["kind"] == "loop")
        for i in range(a, min(b, n_tok) - 1):
            t = toks[i][0]
            if toks[i + 1][0] == "(" and (t[0].isalpha() or t[0] == "_") and t not in KW:
                f.calls.append((t, depth))

    def chain(ctx):
        out = []
        while ctx is not None:
            out.append(ctx[:2]); ctx = ctx[2]
        return out

    def stmt(i, ctx):              # ctx = (site index, arm, outer ctx) or None
        if i >= n_tok: return i
        t = toks[i][0]
        if t == "{":
            i += 1
            while i < n_tok and toks[i][0] != "}":
                j = stmt(i, ctx)
                i = j if j > i else i + 1
            return i + 1
        if t in ("if", "for", "while", "switch") and i + 1 < n_tok and toks[i + 1][0] == "(":
            e = skip_parens(i + 1)
            if t == "switch":
                note_calls(i, e, ctx)
                return stmt(e, ("sw", "switch", ctx))
            line, seq, txt = key(i)
            s = dict(kind="if" if t == "if" else "loop", line=line, seq=seq, text=txt, ctx=chain(ctx))
            f.sites.append(s); si = len(f.sites) - 1
            note_calls(i, e, (si, "body", ctx) if t != "if" else ctx)
            if t != "if":
                return stmt(e, (si, "body", ctx))
            j = stmt(e, (si, "then", ctx))
            if j < n_tok and toks[j][0] == "else":
                return stmt(j + 1, (si, "else", ctx))
            return j
        if t == "do":
            line, seq, txt = key(i)
            s = dict(kind="loop", line=line, seq=seq, text=txt, ctx=chain(ctx))
            f.sites.append(s); si = len(f.sites) - 1
            j = stmt(i + 1, (si, "body", ctx))
            if j < n_tok and toks[j][0] == "while":
                e = skip_parens(j + 1)
                note_calls(j, e, (si, "body", ctx))
                j = e
            if j < n_tok and toks[j][0] == ";": j += 1
            return j
        if t in ("case", "default"):
            while i < n_tok and toks[i][0] != ":":
                if toks[i][0] == "?":           # case a ? b : c
                    i += 1
                i += 1
            return i + 1
        if t == "else":            # stray
            return i + 1
        if i + 1 < n_tok and toks[i + 1][0] == ":" and (t[0].isalpha() or t[0] == "_"):
            return i + 2           # label
        # expression or declaration statement: up to ';' outside brackets; ({ ... }) blocks are parsed
        a, d = i, 0
        while i < n_tok:
            x = toks[i][0]
            if x in "([": d += 1
            elif x in ")]": d -= 1
            elif x == "{":
                if i and toks[i - 1][0] == "(":
                    note_calls(a, i, ctx)
                    i = stmt(i, ctx); a = i
                    continue
                d += 1
            elif x == "}":
                if d == 0: break
                d -= 1
            elif x == ";" and d <= 0:
                i += 1
                break
            i += 1
        note_calls(a, i, ctx)
        return i

    def fix(c):                    # switch contexts carry no site
        return [(p if p != "sw" else -1, arm) for p, arm in c]

    # the function body is a compound statement starting at its brace
    start = 0
    while start < n_tok and toks[start][1] < b0: start += 1
    sys.setrecursionlimit(20000)
    stmt(start, None)
    for s in f.sites:
        s["ctx"] = fix(s["ctx"])
    f.nloops = sum(1 for s in f.sites if s["kind"] == "loop")
    return f


def load_prog(a):
    if a.files:
        return dict(files=a.files, flags=a.flag or [])
    import pgo_bench
    p = pgo_bench.progs().get(a.prog)
    if not p:
        sys.exit(f"unknown program {a.prog}: give --files")
    return p


def cmd_sites(a):
    p = load_prog(a)
    out, idents = [], {}
    for src in p["files"]:
        text = preprocessed(a.gpucc, p["flags"], src)
        clean = blank_literals(text)
        base = os.path.basename(src)
        # names used other than in a call or definition: candidates for calls through pointers
        for m in re.finditer(r"([A-Za-z_$][A-Za-z0-9_$]*)\s*([^\sA-Za-z0-9_$(]|$)", clean):
            idents[m.group(1)] = 1
        for name, b0, b1 in find_functions(clean):
            f = analyse_function(name, text, clean, b0, b1)
            out.append(dict(file=base, name=name, text=f.text, nlines=f.nlines, nloops=f.nloops, sites=f.sites, calls=f.calls))
    # a function defined in a header shows up once per file that includes it: keep each (file, name)
    seen, uniq = set(), []
    for f in out:
        if (f["file"], f["name"]) not in seen:
            seen.add((f["file"], f["name"])); uniq.append(f)
    os.makedirs(workdir(a), exist_ok=True)
    names = {f["name"] for f in uniq}
    for f in uniq:
        f["addr_taken"] = f["name"] in idents
    json.dump(uniq, open(os.path.join(workdir(a), "sites.json"), "w"))
    ns = sum(len(f["sites"]) for f in uniq)
    print(f"{a.prog}: {len(uniq)} functions, {ns} loops and ifs -> {workdir(a)}/sites.json")
    if a.list:
        for f in uniq:
            print(f"fn {f['file']} {f['name']}")
            for s in f["sites"]:
                print(f"{s['kind']} {f['file']} {f['name']} +{s['line']}.{s['seq']}    | {s['text'][:90]}")


def workdir(a):
    return os.path.join(WORKROOT, a.prog)


def load_sites(a):
    p = os.path.join(workdir(a), "sites.json")
    if not os.path.exists(p):
        cmd_sites(a)
    return json.load(open(p))


def rank(fns, entries):
    """Static ranking: where would time go if every loop ran a few times? Own loop nests, and heat
    flowing down the call graph from the workload's entry functions (default `main`), more through
    calls inside loops. Calls through pointers are not seen; a function whose address is taken
    anywhere starts with a thousandth of an entry function's heat. One entry per function name."""
    by = {}
    for f in fns:
        by.setdefault(f["name"], []).append(f)
    own = {}
    for f in fns:
        w = 1.0 + 0.02 * f["nlines"]
        for s in f["sites"]:
            if s["kind"] == "loop":
                d = sum(1 for p, arm in s["ctx"] if p >= 0 and f["sites"][p]["kind"] == "loop")
                w += 8.0 ** min(d + 1, 3)
        own[(f["file"], f["name"])] = w
    callers = {}
    for f in fns:
        for callee, depth in f["calls"]:
            if callee in by and callee != f["name"]:
                callers.setdefault(callee, []).append(((f["file"], f["name"]), 6.0 ** min(depth, 3)))
    # entry functions, and a little for every function whose address is taken somewhere
    taken = {(f["file"], f["name"]) for f in fns if f.get("addr_taken")}
    seed = {k: (1.0 if k[1] in entries else (0.001 if k in taken else 0.0)) for k in own}
    # heat of a function = best product of call weights along one path from a seed (each function is
    # settled once, hottest first, so recursion cannot feed on itself)
    import heapq
    callees = {}
    for callee, cl in callers.items():
        for c, w in cl:
            callees.setdefault(c, []).append((callee, w))
    heat = {k: 0.0 for k in own}
    pq = [(-v, k) for k, v in seed.items() if v > 0]
    heapq.heapify(pq)
    while pq:
        v, k = heapq.heappop(pq)
        if heat[k] > 0:
            continue
        heat[k] = -v
        for callee, w in callees.get(k, []):
            for g in by[callee]:
                gk = (g["file"], g["name"])
                if heat[gk] == 0:
                    heapq.heappush(pq, (v * w, gk))
    score = {k: (math.log10(1.0 + 1e6 * heat[k]) + 0.5) * math.log10(1.0 + own[k]) for k in own}
    seen, out = set(), []
    for f in sorted(fns, key=lambda f: -score[(f["file"], f["name"])]):
        if f["name"] not in seen:
            seen.add(f["name"]); out.append(f)
    return out, callers


RULES = """Answer with one prediction per line, nothing else:
  fn <function> calls=<N>             how many times the function runs in the workload (0 = never)
  loop <function> +<line> trip=<T>    average iterations each time the loop statement is reached
  if <function> +<line> p=<P>         probability that the condition is true
  cold <function> <function> ...      functions that do not run in the workload
  cold-rest                           every function of the program you gave no `fn` line for does not run
  show <function> <function> ...      (overview only) the functions you want to see next, most important first
  noalias <function> +<line> a=<expr> b=<expr>    only if you believe two pointers never overlap; never trusted
Add x=<N> to a loop or if line when the statement is reached N times per call for a reason the nesting
does not show (re-entered by goto, a switch case that is nearly always taken). Add conf=<0..1> when unsure. +<line> is the number printed at the left of the code line;
when a line holds two loops (or two ifs) write +<line>.1 for the second. Order of magnitude is what
counts for calls; skip sites you have no opinion about."""


def cmd_prompts(a):
    fns = load_sites(a)
    ranked, callers = rank(fns, set(a.entry.split(",")))
    d = os.path.join(workdir(a), "prompts")
    os.makedirs(d, exist_ok=True)
    for old in os.listdir(d):
        os.remove(os.path.join(d, old))
    os.makedirs(os.path.join(workdir(a), "replies"), exist_ok=True)
    # Second round: once the overview has been answered, the functions the model expects to run most
    # get their own prompts first; the static ranking fills the rest of --top.
    ov = os.path.join(workdir(a), "replies", "00_overview.txt")
    if os.path.exists(ov):
        want, show = {}, []
        for raw in open(ov):
            w = raw.split()
            if w and w[0] == "show":
                show += [x for x in w[1:] if x not in show]
            if len(w) >= 3 and w[0] == "fn":
                for x in w[2:]:
                    if x.startswith("calls="):
                        try: want[w[1].split(":")[-1]] = float(x[6:])
                        except ValueError: pass
        first = [f for f in ranked if want.get(f["name"], 0) > 0]
        # most expected work first: calls x (size and loops of the function)
        first.sort(key=lambda f: -want[f["name"]] * (1.0 + 0.05 * f["nlines"] + 8.0 * f["nloops"]))
        byname = {f["name"]: f for f in ranked}
        first = [byname[n] for n in show if n in byname] + [f for f in first if f["name"] not in show]
        ranked = first + [f for f in ranked if want.get(f["name"], 0) <= 0 and f["name"] not in want and f["name"] not in show] + \
                 [f for f in ranked if f["name"] in want and want[f["name"]] <= 0]
    overview_list, _ = rank(fns, set(a.entry.split(",")))
    head = (f"You are predicting an execution profile for the C program `{a.prog}` before it is run, to guide an\n"
            f"optimizing compiler.\nWorkload: {a.workload}\n\n")
    with open(os.path.join(d, "00_overview.txt"), "w") as o:
        o.write(head + f"Below are the {min(a.overview, len(ranked))} functions a static ranking (loop nests, position in the call graph)\n"
                "puts first, of " + str(len(ranked)) + " in the program. For every function you expect to matter give its call count\n"
                "(also functions of this program that are not listed); name the ones that will not run at all with `cold`.\n"
                "The functions you give the highest counts are shown to you next, one by one.\n\n" + RULES + "\n\n")
        for f in overview_list[:a.overview]:
            cs = sorted({c[0][1] for c in callers.get(f["name"], [])})[:6]
            o.write(f"{f['file']}: {f['name']}  lines={f['nlines']} loops={f['nloops']} called_from={','.join(cs) or '-'}\n")
    for i, f in enumerate(ranked[:a.top]):
        cs = sorted({c[0][1] for c in callers.get(f["name"], [])})[:10]
        callees = sorted({c for c, _ in f["calls"]})[:25]
        with open(os.path.join(d, f"{i + 1:02d}_{f['name']}.txt"), "w") as o:
            o.write(head + f"Function `{f['name']}` in {f['file']} (preprocessed, comments removed).\n"
                    f"Called from: {', '.join(cs) or 'unknown'}\nCalls: {', '.join(callees) or 'nothing'}\n\n" + RULES + "\n\n"
                    "L marks a line with a loop, I a line with an `if`.\n\n")
            marks = {}
            for s in f["sites"]:
                marks.setdefault(s["line"], set()).add("L" if s["kind"] == "loop" else "I")
            shown = 0
            for n, l in f["text"]:
                if shown >= a.maxlines:
                    o.write(f"... ({f['nlines'] - shown} more lines not shown; loops on them:\n")
                    for s in f["sites"]:
                        if s["kind"] == "loop" and s["line"] >= n:
                            o.write(f"+{s['line']:<5} L| {s['text'][:100]}\n")
                    o.write(")\n")
                    break
                o.write(f"+{n:<5}{''.join(sorted(marks.get(n, ' '))):>2}| {l.rstrip()[:160]}\n")
                shown += 1
    print(f"{a.prog}: {1 + min(a.top, len(ranked))} prompts in {d}; write the answers to {workdir(a)}/replies/<same name>")


def cmd_ask(a):
    import urllib.request
    d = os.path.join(workdir(a), "prompts")
    done = 0
    for n in sorted(os.listdir(d)):
        rp = os.path.join(workdir(a), "replies", n)
        if not n.endswith(".txt") or os.path.exists(rp):
            continue
        if a.limit and done >= a.limit:
            break
        done += 1
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "llmq"))
        import llm_client
        text, info = llm_client.chat(a.endpoint, a.model, open(os.path.join(d, n)).read(), temperature=0.2)
        os.makedirs(os.path.dirname(rp), exist_ok=True)
        open(rp, "w").write(text)
        # seconds, token counts and the model's reasoning go to a directory of their own: `merge` reads every file in replies/
        md = os.path.join(workdir(a), "replies-meta")
        os.makedirs(md, exist_ok=True)
        open(os.path.join(md, n + ".meta.json"), "w").write(json.dumps({k: info[k] for k in ("seconds", "usage", "finish_reason", "settings", "reasoning_tokens_est", "thinking_truncated") if k in info}))
        if info["reasoning"]:
            open(os.path.join(md, n + ".reasoning"), "w").write(info["reasoning"])
        print("answered %s in %.0f s" % (n, info["seconds"]), flush=True)


def cmd_merge(a):
    fns = load_sites(a)
    by = {}
    for f in fns:
        by.setdefault(f["name"], []).append(f)
    calls, trip, prob, conf, unver, bad = {}, {}, {}, {}, [], []
    reachx = {}
    cold_rest = None
    rd = os.path.join(workdir(a), "replies")

    def resolve(name):
        file = None
        if ":" in name:
            file, name = name.split(":", 1)
        c = [f for f in by.get(name, []) if file in (None, f["file"])]
        return c

    for n in sorted(os.listdir(rd)):
        for raw in open(os.path.join(rd, n)):
            w = raw.split()
            if not w or w[0].startswith("#"):
                continue
            kv = dict(x.split("=", 1) for x in w[1:] if "=" in x)
            try:
                cf = min(1.0, max(0.0, float(kv.get("conf", 0.6))))
                if w[0] == "show":
                    continue
                if w[0] == "cold-rest":
                    # only the overview reply has seen the whole program; in the reply about one function
                    # the line would declare everything that reply did not mention as never run
                    if n.startswith("00_") or os.environ.get("GPUCC_HINTS_COLD_REST_ANYWHERE") == "1":
                        cold_rest = cf
                    else:
                        bad.append(f"{n}: cold-rest outside the overview reply (ignored)")
                    continue
                if w[0] == "cold":
                    for nm in w[1:]:
                        if "=" in nm: continue
                        for f in resolve(nm) or bad.append(f"{n}: unknown function {nm}") or []:
                            calls.setdefault((f["file"], f["name"]), 0.0); conf[("fn", f["file"], f["name"])] = cf
                    continue
                fl = resolve(w[1]) if len(w) > 1 else []
                if not fl:
                    bad.append(f"{n}: unknown function: {raw.strip()}"); continue
                if w[0] == "fn":
                    v = float(kv["calls"])
                    if v < 0 or v > 1e15: raise ValueError
                    for f in fl:
                        calls[(f["file"], f["name"])] = v; conf[("fn", f["file"], f["name"])] = cf
                    continue
                pos = w[2].lstrip("+").split(".")
                line, seq = int(pos[0]), int(pos[1]) if len(pos) > 1 else 0
                kind = {"loop": "loop", "if": "if"}.get(w[0])
                hit = False
                for f in fl:
                    for si, s in enumerate(f["sites"]):
                        if s["line"] == line and s["seq"] == seq and (kind is None or s["kind"] == kind):
                            hit = True
                            k = (f["file"], f["name"], si)
                            if "x" in kv:
                                reachx[k] = float(kv["x"])
                            if w[0] == "loop":
                                v = float(kv["trip"])
                                if v < 0 or v > 1e12: raise ValueError
                                trip[k] = v; conf[k] = cf
                            elif w[0] == "if":
                                v = float(kv["p"])
                                if v < 0 or v > 1: raise ValueError
                                prob[k] = v; conf[k] = cf
                            break
                    if w[0] not in ("loop", "if"):
                        hit = True
                        unver.append(f"{w[0]} {f['file']} {f['name']} +{line} " +
                                     " ".join(x for x in w[3:] if not x.startswith("conf=")) + f" conf={cf:g} src=predicted")
                if not hit:
                    bad.append(f"{n}: no such {w[0]} site: {raw.strip()}")
            except (ValueError, KeyError, IndexError):
                bad.append(f"{n}: cannot read: {raw.strip()}")
    if cold_rest is not None:
        for f in fns:
            if (f["file"], f["name"]) not in calls:
                calls[(f["file"], f["name"])] = 0.0; conf[("fn", f["file"], f["name"])] = cold_rest
    out = ["gpucc-profile 1", f"# predicted by: {a.by}; program {a.prog}; scripts/hints/hints.py merge"]
    nf = nl = ni = 0
    for f in fns:
        fk = (f["file"], f["name"])
        if fk not in calls:
            continue
        c = calls[fk]
        out.append(f"fn {f['file']} {f['name']} entries={round(c)} src=predicted conf={conf[('fn',) + fk]:g}")
        nf += 1
        for si, s in enumerate(f["sites"]):
            k = fk + (si,)
            if k not in trip and k not in prob:
                continue
            reach = c
            if k in reachx:
                reach *= reachx[k]
            else:
                for p, arm in s["ctx"]:          # innermost first
                    if p < 0:
                        reach *= DEF_SWITCH; continue
                    pk = fk + (p,)
                    if arm == "body": reach *= trip.get(pk, DEF_TRIP)
                    elif arm == "then": reach *= prob.get(pk, DEF_P)
                    else: reach *= 1.0 - prob.get(pk, DEF_P)
                    if pk in reachx:
                        reach *= reachx[pk]
                        break
            if s["kind"] == "loop":
                out.append(f"loop {f['file']} {f['name']} +{s['line']}.{s['seq']} entries={round(reach)} "
                           f"iters={round(reach * trip[k])} src=predicted conf={conf[k]:g}")
                nl += 1
            else:
                out.append(f"if {f['file']} {f['name']} +{s['line']}.{s['seq']} reached={round(reach)} "
                           f"taken={round(reach * prob[k])} src=predicted conf={conf[k]:g}")
                ni += 1
    if unver:
        out.append("[unverified]")
        out += unver
    dst = a.out or os.path.join(workdir(a), a.prog + ".hints")
    open(dst, "w").write("\n".join(out) + "\n")
    print(f"{a.prog}: {nf} functions, {nl} loops, {ni} ifs, {len(unver)} unverified claims -> {dst}")
    for b in bad:
        print("  dropped:", b)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["sites", "prompts", "ask", "merge"])
    ap.add_argument("prog")
    ap.add_argument("--gpucc", default=os.environ.get("GPUCC", os.path.join(ROOT, "build-hip/gpucc")))
    ap.add_argument("--files", nargs="*")
    ap.add_argument("--flag", action="append")
    ap.add_argument("--list", action="store_true", help="sites: print every key with the text of its line")
    ap.add_argument("--workload", default="(not described)")
    ap.add_argument("--entry", default="main", help="prompts: functions the workload enters the program through (a,b,c)")
    ap.add_argument("--top", type=int, default=24)
    ap.add_argument("--overview", type=int, default=150)
    ap.add_argument("--maxlines", type=int, default=120)
    ap.add_argument("--endpoint")
    ap.add_argument("--limit", type=int, default=0, help="ask: answer at most this many prompts in this call (0 = all)")
    ap.add_argument("--model", default="default")
    ap.add_argument("--by", default="unnamed model")
    ap.add_argument("--out")
    a = ap.parse_args()
    {"sites": cmd_sites, "prompts": cmd_prompts, "ask": cmd_ask, "merge": cmd_merge}[a.cmd](a)


if __name__ == "__main__":
    main()
