#!/usr/bin/env python3
"""LLM pre-compile step for gpucc's loop recognisers: the model proposes, the tool verifies.

  llmrw.py inventory UNITS.json [unit ...]     every loop of each unit: accepted by a recogniser, or why not
  llmrw.py prompts   UNITS.json [unit ...]     one prompt file per function that has a rejected innermost loop
  llmrw.py ask       UNITS.json [unit ...] --endpoint http://host:port/v1 --model NAME      (optional)
  llmrw.py check     UNITS.json [unit ...]     read the replies, verify, write <source>.gpucc-hints
  llmrw.py apply     SRC --hints FILE [-o OUT] [-- preprocessor flags]     the rewritten source
  llmrw.py cc        [--hints-dir DIR] -- gpucc arguments...                compile with rewrites applied

A unit (one entry of UNITS.json) is one C file to look at plus what is needed to build and run the
program it belongs to; README.md describes the fields. Files of a unit live in
<directory of UNITS.json>/<unit name>/:

  inventory.json           loops and their status
  prompts/<fn>.txt         the prompt; prompts/<fn>.retryN.txt after a rejected attempt
  replies/<fn>.N.txt       the model's Nth answer (N = 1..3)
  replies/<fn>.N.verdict   what the tool made of it: accepted, or rejected and by which check
  <source>.gpucc-hints     the sidecar: accepted rewrites keyed by a hash of the original function

The tool is model-agnostic: it writes prompts and reads replies. `ask` posts each prompt without
a reply to an OpenAI-compatible endpoint (POST <endpoint>/chat/completions); nothing else here
uses the network.

Environment: GPUCC (default build-hip/gpucc), GCC (gcc), SAN_CC (gcc with sanitizer libraries; default GCC), HOSTCXX (C++17 compiler for the report
tool; default c++), GPUCC_BENCH (benchmarks root; default <repo>/benchmarks), LLMRW_TMP (scratch).
"""
import argparse, fcntl, json, os, re, shlex, shutil, subprocess, sys, tempfile, time
import ctext as CT

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
BENCH = os.path.abspath(os.environ.get("GPUCC_BENCH", os.path.join(ROOT, "benchmarks")))
GPUCC = os.path.abspath(os.environ.get("GPUCC", os.path.join(ROOT, "build-hip", "gpucc")))
GCC = os.environ.get("GCC", "gcc")
SAN_CC = os.environ.get("SAN_CC", GCC)       # a gcc that has the sanitizer run-time libraries
TMP = os.environ.get("LLMRW_TMP") or tempfile.mkdtemp(prefix="llmrw-")
os.makedirs(TMP, exist_ok=True)
MAX_ATTEMPTS = 3
FP_TOL = 1e-9            # relative tolerance for fp-reassoc rewrites compared under the reassociation switch
SAN = ["-fsanitize=address,undefined", "-fno-sanitize-recover=undefined", "-fno-omit-frame-pointer", "-g"]


# ----------------------------------------------------------------------------- running things
def run(cmd, timeout=600, cwd=None, env=None, stdin=None):
    try:
        p = subprocess.run(cmd, cwd=cwd, env=env, input=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        return 124, e.stdout or b"", e.stderr or b""
    except OSError as e:
        return 127, b"", str(e).encode()


def clean_env():
    """Environment for programs that are not gpucc: without the GPU lock preload."""
    env = dict(os.environ)
    pre = [p for p in env.get("LD_PRELOAD", "").split(":") if p and "gpulock" not in os.path.basename(p)]
    if pre:
        env["LD_PRELOAD"] = ":".join(pre)
    else:
        env.pop("LD_PRELOAD", None)
    return env


def gpucc_run(args, cwd=None, timeout=180):
    """One gpucc process under the GPU lock convention (GPUCC_GPU_LOCK names the lock file)."""
    cmd = ["timeout", str(timeout), GPUCC] + args
    lock = os.environ.get("GPUCC_GPU_LOCK")
    if lock and "gpulock" not in os.environ.get("LD_PRELOAD", ""):
        with open(lock, "a") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            return run(cmd, timeout + 10, cwd=cwd)
    # a set-up that preloads a lock library into gpucc: gpucc takes the lock itself and is never run
    # without that library; the wait for the lock is then allowed on top of the time limit
    if lock:
        cmd = [GPUCC] + args
        return run(cmd, timeout + 3600, cwd=cwd)
    return run(cmd, timeout + 10, cwd=cwd)


_recog = None


def recog_bin():
    """The two recognisers as a host program (recog.cpp), built on first use."""
    global _recog
    if _recog:
        return _recog
    exe = os.path.join(TMP, "recog")
    deps = [os.path.join(HERE, "recog.cpp"), os.path.join(ROOT, "src", "gpu_vec_rewrite.hpp"),
            os.path.join(ROOT, "src", "gpu_vec_ops.hpp"), os.path.join(ROOT, "src", "gpu_offload_rewrite.hpp")]
    if not os.path.exists(exe) or any(os.path.getmtime(d) > os.path.getmtime(exe) for d in deps):
        cxx = os.environ.get("HOSTCXX", "c++")
        # built under another name and moved into place: several `check` processes may share the scratch directory,
        # and one of them must never run a half-written program
        tmp = "%s.%d" % (exe, os.getpid())
        rc, _, err = run([cxx, "-O1", "-std=c++17", deps[0], "-o", tmp], env=clean_env())
        if rc != 0:
            sys.exit("cannot build the report tool with %s (set HOSTCXX): %s" % (cxx, err.decode(errors="replace")[-400:]))
        os.replace(tmp, exe)
    _recog = exe
    return exe


# ----------------------------------------------------------------------------- units
class Unit:
    def __init__(self, d, base):
        self.d = d
        self.name = d["name"]
        self.dir = os.path.join(base, self.name)
        root = d.get("root", "")
        self.cwd = ROOT if root == "@repo" else os.path.join(BENCH, root)
        self.src = d["src"]                                  # relative to cwd
        self.others = d.get("others", [])
        suites = os.path.join(ROOT, "scripts", "suites")
        self.flags = [x.replace("@suites", suites) for x in d.get("flags", [])]
        self.std = d.get("std", [])
        self.libs = d.get("libs", ["-lm"])
        for st in d.get("stubs", []):      # helper C files of scripts/suites, compiled by the system compiler
            o = os.path.join(TMP, os.path.basename(st)[:-2] + ".o")
            if not os.path.exists(o):
                run([GCC, "-O2", "-c", os.path.join(suites, st), "-o", o], env=clean_env())
            self.libs = [o] + self.libs
        self.strip = re.compile(d["strip"].encode(), re.M) if d.get("strip") else None
        self.inputs = d.get("inputs", [{"name": "default"}])
        self.focus = d.get("focus")                          # functions to prompt for (default: all with rejected loops)
        self.skip = set(d.get("skip", []))
        self.ignore = re.compile(d["ignore"].encode()) if d.get("ignore") else None
        self.licence = d.get("licence", "")

    def path(self, *p):
        os.makedirs(self.dir, exist_ok=True)
        return os.path.join(self.dir, *p)

    def abs_src(self):
        return os.path.join(self.cwd, self.src)

    def scratch(self, *p):
        d = os.path.join(TMP, self.name.replace("/", "_"))
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, *p)

    def iflags(self, inp=None):
        """Preprocessor flags: the unit's, the input's, and the source's own directory (a patched copy lives elsewhere)."""
        return self.flags + ((inp or {}).get("flags", [])) + ["-I", os.path.dirname(self.abs_src())]


def load_units(path, names):
    base = os.path.dirname(os.path.abspath(path))
    us = [Unit(d, base) for d in json.load(open(path))]
    if names:
        us = [u for u in us if u.name in names or any(u.name.startswith(n.rstrip("/") + "/") for n in names)]
    return us


# ----------------------------------------------------------------------------- analysis
def preprocess(u, src_path, inp=None):
    rc, out, err = run([GCC, "-E"] + u.std + u.iflags(inp) + [src_path], cwd=u.cwd, env=clean_env())
    if rc != 0:
        raise RuntimeError("preprocessing failed: " + err.decode(errors="replace")[-500:])
    return out.decode("latin-1")


def recognise(pp_blank, reassoc):
    """{offset of `for`: (recogniser, accepted, text)} and the list of offload nests."""
    rc, out, err = run([recog_bin()] + (["reassoc"] if reassoc else []), stdin=pp_blank.encode("latin-1"), env=clean_env())
    if rc != 0:
        raise RuntimeError("the recogniser program failed (exit %d): %s" % (rc, err.decode(errors="replace")[-200:]))
    vec, off = {}, []
    for line in out.decode("latin-1").split("\n"):
        w = line.split(" ", 3)
        if len(w) < 4:
            continue
        if w[0] == "vec":
            vec[int(w[2])] = (w[1] == "accept", w[3].split(": ", 1)[-1])
        elif w[0] == "offload":
            off.append((int(w[2]), w[3]))
    return vec, off


def analyse(pp_text, main_file, only=None):
    """Functions of the main file (or those named in `only`) with their loops and each loop's status."""
    markers = []
    b = CT.blank(pp_text, markers)
    pp_clean = "".join(" " if (c != "\n" and bb == " " and c == "#") else c for c, bb in zip(pp_text, b))
    # blank the directive lines only (keep literals): the recognisers get what the compiler would see
    lines = pp_text.split("\n")
    pp_clean = "\n".join((" " * len(l)) if l.lstrip().startswith("#") else l for l in lines)
    v0, o0 = recognise(pp_clean, False)
    v1, _ = recognise(pp_clean, True)
    fns = CT.functions(b)
    out = []
    mi = 0
    for fn in fns:
        while mi + 1 < len(markers) and markers[mi + 1][0] < fn.lb:
            mi += 1
        infile = bool(markers) and markers[mi][0] < fn.lb and os.path.basename(markers[mi][1]) == os.path.basename(main_file) \
            if markers else True
        if only is not None:
            if fn.name not in only:
                continue
        elif not infile:
            continue
        ls = CT.loops(b, fn)
        nests = [(o, w) for (o, w) in o0 if fn.lb <= o < fn.rb]
        recs = []
        seq = {}
        for lp in ls:
            line = CT.code_line_in_fn(b, fn, lp.off)
            k = seq.get(line, 0); seq[line] = k + 1
            st, why = "rejected", ""
            nest = [w for (o, w) in nests if any(x.off == o and x.off <= lp.off < x.end for x in ls)]
            if nest:
                st, why = "offload", nest[0]
            elif lp.kind != "for":
                why = "not a `for` statement (%s loop)" % lp.kind
            elif lp.off in v0 and v0[lp.off][0]:
                st, why = "vec", v0[lp.off][1]
            elif lp.off in v1 and v1[lp.off][0]:
                st, why = "vec-reassoc", v1[lp.off][1]
            elif lp.off in v0:
                why = v0[lp.off][1].split("not vectorised: ", 1)[-1]
            else:
                why = "inside a vectorised loop" if any(p.off in v0 and v0[p.off][0] for p in _parents(lp)) else "not reached by the recogniser"
            recs.append(dict(key="+%d" % line + (".%d" % k if k else ""), kind=lp.kind, depth=lp.depth, innermost=lp.innermost,
                             var=lp.var, header=lp.header[:100], status=st, why=why))
        out.append(dict(name=fn.name, text=pp_text[fn.start:fn.end], hash=CT.fhash(pp_text[fn.start:fn.end]), loops=recs))
    return out


def _parents(lp):
    while lp.parent:
        lp = lp.parent
        yield lp


def accepted(fn_rec, with_reassoc=True):
    ok = ("vec", "offload", "vec-reassoc") if with_reassoc else ("vec", "offload")
    return sum(1 for l in fn_rec["loops"] if l["innermost"] and l["status"] in ok)


def innermost(fn_rec):
    return [l for l in fn_rec["loops"] if l["innermost"]]


def cmd_inventory(a):
    tot = [0, 0, 0, 0]
    rows = []
    for u in load_units(a.units, a.names):
        try:
            fns = analyse(preprocess(u, u.src, u.inputs[0] if u.d.get("pp_input") else None), u.src)
        except RuntimeError as e:
            print("%s: %s" % (u.name, e), file=sys.stderr); continue
        fns = [f for f in fns if f["name"] not in u.skip]
        json.dump([{k: v for k, v in f.items() if k != "text"} for f in fns], open(u.path("inventory.json"), "w"), indent=1)
        n = sum(len(innermost(f)) for f in fns)
        acc = sum(accepted(f, False) for f in fns)
        accr = sum(accepted(f, True) for f in fns)
        foc = [f for f in fns if u.focus is None or f["name"] in u.focus]
        nf = sum(len(innermost(f)) for f in foc); af = sum(accepted(f, False) for f in foc); arf = sum(accepted(f, True) for f in foc)
        why = {}
        for f in foc:
            for l in innermost(f):
                if l["status"] == "rejected":
                    why[l["why"]] = why.get(l["why"], 0) + 1
        rows.append((u.name, n, acc, accr, nf, af, arf, why))
        tot = [tot[0] + nf, tot[1] + af, tot[2] + arf, tot[3] + n]
    print("| unit | innermost loops (file) | accepted | hot functions: innermost loops | accepted as is | + with -fvectorize-fp-reassoc | rejected: reasons |")
    print("|---|---:|---:|---:|---:|---:|---|")
    for (name, n, acc, accr, nf, af, arf, why) in rows:
        print("| %s | %d | %d | %d | %d | %d | %s |" % (name, n, acc, nf, af, arf - af,
              "; ".join("%s (%d)" % (k, v) for k, v in sorted(why.items(), key=lambda kv: -kv[1]))))
    print("| **total** | %d | | %d | %d | %d | |" % (tot[3], tot[0], tot[1], tot[2] - tot[1]))


# ----------------------------------------------------------------------------- prompts
def catalogue():
    return open(os.path.join(HERE, "catalogue.md")).read()


def system_file():
    """The system message sent with every prompt."""
    return os.path.join(HERE, "system.txt")


# what a rejection usually means, by check: one line added to a retry prompt
RETRY_ADVICE = {
    "parse": "The reply did not have the required shape. Start with `function:`, use only the keys of the template, put the complete function after `code:` and nothing after it.",
    "unguarded-fact": "A fact marked `needed: yes` must say `covered: guard` and a `guard:` line must test it, or `covered: recogniser-guard`. If the rewrite is safe without the fact, mark it `needed: no`.",
    "compile": "The file did not compile with your function in it. The usual causes: the parameter list was changed or its macros were replaced by numbers, a `guard:` uses a name that is not a parameter, a variable is not declared, or the text after `code:` is not exactly one function definition.",
    "recogniser": "Your function compiled, but no additional innermost loop has an accepted form. Read the reasons given for the loops still rejected, look each one up in the table of step 2, and change exactly that. If the reason cannot be removed, the right answer is `verdict: none`.",
    "diff-gcc": "Your function changes the program's output: it is not equivalent. Look for a changed order of floating-point operations, a wrong index, a changed bound, or an iteration that was dropped or added.",
    "diff-gpucc": "Your function changes the program's output when compiled by gpucc: it is not equivalent (or it reads a value the vector loop overwrites).",
    "diff-gpucc-reassoc": "Your function changes the program's output beyond rounding: it is not equivalent.",
    "sanitizer": "Your function reads or writes outside an array, or overflows, on an input where the original does not. Check the first and last iteration of every loop you changed and every load you moved out of a loop.",
    "fuzz": "Called alone with random arguments, your function gives another result than the original. Some trials pass overlapping arrays on purpose: that is the usual cause. Add the `guard:` (DISJOINT for every pair of arrays the rewrite must keep apart, or a trip-count test) or undo the move that needs it.",
    "fuzz-spec": "The `fuzz:` line is wrong, not necessarily the code: one binding per parameter, named as the parameter; `arr(type, count)` only for pointers to numbers; sizes for which the ORIGINAL stays inside its arrays and does not overflow. If a parameter is a pointer to a struct or to pointers, or the function uses global arrays, leave the `fuzz:` line out.",
    "fuzz-sanitizer": "Under the sanitizers the random-argument test failed inside your function or in the harness: an access outside an array for some sizes (check 0 and 1), or a `fuzz:` line whose array counts are smaller than what the function touches.",
}


def function_section(u, f, plain):
    t = ["## Your function", "",
         "File `%s`, function `%s`." % (os.path.basename(u.src), f["name"]), "",
         "### As written in the file", "",
         "Write your code against THIS text: copy its first lines (everything up to the opening brace) unchanged and keep",
         "every macro it uses. Your `code:` section replaces exactly this text in the file.", "", "```c", plain.strip("\n"), "```", ""]
    if CT.norm(plain) != CT.norm(f["text"]):
        t += ["### After preprocessing (for reading only)", "",
              "The same function with its macros expanded for ONE configuration: this is what the recogniser sees, and it shows",
              "what each macro stands for. The numbers and type names in it change from build to build: never copy them into",
              "your answer.", "", "```c", f["text"].strip("\n"), "```", ""]
    rej = [l for l in f["loops"] if l["innermost"] and l["status"] == "rejected"]
    t += ["### Loop table", "",
          "One line per loop: position (code line below the opening brace of the preprocessed text), the loop header, `(outer)` for a",
          "loop that contains another loop, and the recogniser's decision with its reason. Only the %d innermost loop(s) marked" % len(rej),
          "REJECTED are your job; a REJECTED `(outer)` loop is normal and needs nothing.", "",
          "```", loop_table(f), "```", ""]
    return t


def prompt_text(u, f, plain, retry=None, prev_reply=None, check=None):
    t = [catalogue(), ""] + function_section(u, f, plain)
    if retry:
        t += ["## Your previous answer was rejected", ""]
        if prev_reply:
            t += ["This was your reply:", "", "```", prev_reply.strip("\n")[:6000], "```", ""]
        t += ["The checker's message:", "", retry.strip(), ""]
        if RETRY_ADVICE.get(check):
            t += ["What that usually means: " + RETRY_ADVICE[check], ""]
        t += ["Answer again with the complete reply in the same format (not a patch to the previous one). Fix the cause named",
              "above; do not start a different rewrite unless the message shows the idea itself cannot work. If you now see that",
              "no correct rewrite gets another loop accepted, answer `verdict: none`.", ""]
    return "\n".join(t)


def plain_function(u, name):
    """(text of the whole file, Fn) for function `name` in the unit's source as written, or (text, None)."""
    text = open(u.abs_src(), errors="replace").read()
    b = CT.blank(text)
    for fn in CT.functions(b):
        if fn.name == name:
            return text, fn
    return text, None


def loop_table(f):
    out = []
    deep = max((l["depth"] for l in f["loops"] if l["innermost"]), default=0)
    for l in f["loops"]:
        tag = {"vec": "ACCEPTED (vectoriser)", "vec-reassoc": "ACCEPTED only with -fvectorize-fp-reassoc", "offload": "ACCEPTED (GPU offload)",
               "rejected": "REJECTED"}[l["status"]]
        out.append("  %-7s %s%s %s %s -- %s: %s" % (l["key"], "  " * l["depth"], l["kind"], l["header"], "" if l["innermost"] else "(outer)", tag, l["why"])
                   + ("   <== MOST WORK" if l["innermost"] and l["depth"] == deep else ""))
    return "\n".join(out)


def cmd_prompts(a):
    for u in load_units(a.units, a.names):
        fns = analyse(preprocess(u, u.src), u.src)
        os.makedirs(u.path("prompts"), exist_ok=True)
        n = 0
        for f in fns:
            if f["name"] in u.skip or (u.focus is not None and f["name"] not in u.focus):
                continue
            if not any(l["status"] == "rejected" for l in innermost(f)):
                continue
            _, pf = plain_function(u, f["name"])
            if pf is None:
                continue        # generated by a macro: nothing in the file to replace
            text = open(u.abs_src(), errors="replace").read()
            open(u.path("prompts", f["name"] + ".txt"), "w").write(prompt_text(u, f, text[pf.start:pf.end]))
            n += 1
        print("%s: %d prompt(s)" % (u.name, n))


def ask_dir(pd, rdir, label, a, system=None):
    """Post every prompt of directory pd that has no reply yet; replies go to rdir."""
    os.makedirs(rdir, exist_ok=True)
    for p in sorted(os.listdir(pd)) if os.path.isdir(pd) else []:
        m = re.match(r"(.+?)(?:\.retry(\d))?\.txt$", p)
        if not m:
            continue
        rp = os.path.join(rdir, "%s.%d.txt" % (m.group(1), int(m.group(2) or 0) + 1))
        if os.path.exists(rp):
            continue
        if a.limit and getattr(a, "asked", 0) >= a.limit:
            return
        a.asked = getattr(a, "asked", 0) + 1
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "llmq"))
        import llm_client
        text, info = llm_client.chat(a.endpoint, a.model, open(os.path.join(pd, p)).read(), temperature=0, system_file=system)
        open(rp, "w").write(text)
        keep = ("seconds", "usage", "finish_reason", "settings", "reasoning_tokens_est", "thinking_truncated")
        open(rp + ".meta.json", "w").write(json.dumps({k: info[k] for k in keep if k in info}))
        if info["reasoning"]:
            open(rp + ".reasoning", "w").write(info["reasoning"])
        print("%s: %s answered in %.0f s" % (label, p, info["seconds"]), flush=True)


def cmd_ask(a):
    a.asked = 0
    for u in load_units(a.units, a.names):
        ask_dir(u.path("prompts"), u.path("replies"), u.name, a, system_file())


# ----------------------------------------------------------------------------- replies
class Reply:
    pass


def parse_reply(text):
    """Header lines `key: value`, then `code:` and the function text. Raises ValueError."""
    r = Reply()
    r.verdict, r.kinds, r.guards, r.facts, r.fuzz, r.notes, r.code, r.reasoning = "", [], [], [], "", [], "", ""
    r.also, r.patch = [], None          # branchy replies: other functions redefined; search/replace hunks per function
    # a model may wrap everything in a ``` fence or add prose before the first header
    lines = text.replace("\r", "").split("\n")
    i = 0
    while i < len(lines) and not re.match(r"\s*(function|verdict)\s*:", lines[i]):
        i += 1
    if i == len(lines):
        raise ValueError("no `verdict:` line")
    while i < len(lines):
        ln = lines[i].strip()
        i += 1
        if not ln or ln.startswith("```"):
            continue
        m = re.match(r"([a-z-]+)\s*:\s*(.*)$", ln)
        if not m:
            raise ValueError("line is not `key: value`: " + ln[:80])
        k, v = m.group(1), m.group(2).strip()
        if k == "code":
            body = lines[i:]
            while body and (not body[-1].strip() or body[-1].strip().startswith("```") or body[-1].strip() == "end"):
                body.pop()
            while body and (not body[0].strip() or body[0].strip().startswith("```")):
                body.pop(0)
            r.code = "\n".join(body) + "\n"
            break
        elif k == "patch":
            r.patch = parse_patch(lines[i:])
            break
        elif k == "also": r.also += [x.strip() for x in v.split(",") if x.strip()]
        elif k == "function": r.function = v
        elif k == "verdict": r.verdict = v.split()[0] if v else ""
        elif k == "kinds": r.kinds = [x.strip() for x in v.split(",") if x.strip()]
        elif k == "reasoning": r.reasoning = v
        elif k == "guard":
            if v.strip() and v.strip().lower() not in ("none", "(none)", "-", "n/a", "true", "1"):
                r.guards.append(v)
        elif k == "fuzz": r.fuzz = (r.fuzz + "; " + v) if r.fuzz else v
        elif k == "note": r.notes.append(v)
        elif k == "fp-reassoc": pass     # the tool decides this itself from the recogniser's report
        elif k == "fact":
            parts = [x.strip() for x in v.split("|")]
            fact = {"text": parts[0], "needed": None, "covered": "none"}
            for x in parts[1:]:
                mm = re.match(r"(needed|covered)\s*:\s*(\S+)", x)
                if not mm:
                    raise ValueError("fact field is not `needed: yes|no` or `covered: guard|recogniser-guard|none`: " + x[:60])
                fact[mm.group(1)] = mm.group(2)
            if fact["needed"] not in ("yes", "no"):
                fact["needed"] = "yes"      # not stated: treated as needed, so it must be covered
            r.facts.append(fact)
        else:
            raise ValueError("unknown key `%s`" % k)
    if r.verdict not in ("rewrite", "none"):
        raise ValueError("verdict must be `rewrite` or `none`")
    if r.verdict == "rewrite" and not r.code.strip() and not r.patch:
        raise ValueError("verdict is rewrite but there is no `code:` (or `patch:`) section")
    return r


def parse_patch(lines):
    """`@@ <function>` (or `@@ new`), then hunks `<<<<` old `====` new `>>>>`. Returns {function: [(old, new)]}."""
    out, cur, state, old, new = {}, None, "", [], []
    for ln in lines:
        s = ln.strip()
        if state == "" and (not s or s.startswith("```")):
            continue
        if state == "" and s.startswith("@@"):
            cur = s[2:].strip()
            if not cur:
                raise ValueError("patch: `@@` without a function name")
            out.setdefault(cur, [])
        elif state == "" and s.startswith("<<<<"):
            if cur is None:
                raise ValueError("patch: a hunk before the first `@@ <function>` line")
            state, old, new = "old", [], []
        elif state == "old" and s.startswith("===="):
            state = "new"
        elif state == "new" and s.startswith(">>>>"):
            out[cur].append(("\n".join(old), "\n".join(new)))
            state = ""
        elif state == "old":
            old.append(ln)
        elif state == "new":
            new.append(ln)
        else:
            raise ValueError("patch: unexpected line outside a hunk: " + s[:80])
    if state:
        raise ValueError("patch: unterminated hunk")
    if not any(out.values()):
        raise ValueError("patch: no hunks")
    return out


def params_of(sig):
    """Parameter names of a function signature text `... name ( params )`."""
    lp = sig.find("(", sig.find(sig_name(sig)))
    rp = CT.match_close(sig, lp)
    inner = sig[lp + 1:rp]
    parts, d, cur = [], 0, ""
    for c in inner:
        if c in "([":
            d += 1
        elif c in ")]":
            d -= 1
        if c == "," and d == 0:
            parts.append(cur); cur = ""
        else:
            cur += c
    parts.append(cur)
    names = []
    for p in parts:
        p = p.strip()
        if not p or p == "void":
            continue
        q = re.sub(r"\[[^\]]*\]", " ", p)
        while "[" in q:
            q2 = re.sub(r"\[[^\[\]]*\]", " ", q)
            if q2 == q:
                break
            q = q2
        ids = [x for x in re.findall(r"[A-Za-z_]\w*", q) if x not in ("const", "restrict", "__restrict", "volatile", "register")]
        if not ids:
            raise ValueError("parameter without a name: " + p)
        names.append(ids[-1])
    return names


def sig_name(sig):
    b = CT.blank(sig)
    j = len(b) - 1
    while j >= 0 and b[j] != ")":
        j -= 1
    # the outermost parameter list is the last top-level group
    d = 0
    while j >= 0:
        if b[j] == ")":
            d += 1
        elif b[j] == "(":
            d -= 1
            if d == 0:
                break
        j -= 1
    k = j - 1
    while k >= 0 and b[k].isspace():
        k -= 1
    e = k + 1
    while k >= 0 and (b[k].isalnum() or b[k] == "_"):
        k -= 1
    return b[k + 1:e]


def expand_guard(g):
    """`DISJOINT(p, n, q, k)`: the n elements at p and the k elements at q do not overlap."""
    while True:
        i = g.find("DISJOINT(")
        if i < 0:
            return g
        e = CT.match_close(g, i + 8)
        parts, d, cur = [], 0, ""
        for c in g[i + 9:e]:
            if c in "([":
                d += 1
            elif c in ")]":
                d -= 1
            if c == "," and d == 0:
                parts.append(cur.strip()); cur = ""
            else:
                cur += c
        parts.append(cur.strip())
        if len(parts) != 4:
            raise ValueError("DISJOINT takes four arguments: " + g[i:e + 1])
        P, n, q, k = parts
        g = g[:i] + ("((unsigned long)(%s) + (unsigned long)(%s) * sizeof *(%s) <= (unsigned long)(%s) || "
                     "(unsigned long)(%s) + (unsigned long)(%s) * sizeof *(%s) <= (unsigned long)(%s))" % (P, n, P, q, q, k, q, P)) + g[e + 1:]


def rename_def(text, name, new):
    """The function definition `text` with its own name (at the definition and in recursive calls) replaced."""
    return re.sub(r"\b%s\b" % re.escape(name), new, text)


def replacement(name, orig_text, r, pp_text=None):
    """What replaces the original function: the rewrite itself, or with guards
    `orig clone + fast clone + a function of the original name that tests the guards`."""
    code = r.code.strip("\n") + "\n"
    b = CT.blank(code)
    fns = CT.functions(b)
    if not fns or fns[-1].name != name:
        raise ValueError("the code must end with the definition of `%s`" % name)
    if not r.guards:
        return code, name
    ob = CT.blank(orig_text)
    of = CT.functions(ob)[-1]
    sig = orig_text[:of.lb - 0].rstrip()
    sig = sig[of.start:] if of.start else sig
    # parameter names come from the preprocessed definition (the signature may be written with macros)
    if pp_text:
        pb = CT.blank(pp_text)
        pfn = CT.functions(pb)[-1]
        names = params_of(pp_text[pfn.start:pfn.lb])
    else:
        names = params_of(sig)
    void = re.search(r"\bvoid\s+%s\s*\($" % re.escape(name), sig[:sig.find("(", sig.find(name)) + 1].replace("\n", " ")) is not None
    on, fn_ = name + "__llmrw_orig", name + "__llmrw_fast"

    def static(t):
        return t if re.match(r"\s*static\b", t) else "static " + t
    guard = " && ".join("(%s)" % expand_guard(g) for g in r.guards)
    call = lambda f: "%s(%s)" % (f, ", ".join(names))
    if void:
        body = "{ if (%s) { %s; return; } %s; }" % (guard, call(fn_), call(on))
    else:
        body = "{ if (%s) return %s; return %s; }" % (guard, call(fn_), call(on))
    return (static(rename_def(orig_text.strip("\n"), name, on)) + "\n" + static(rename_def(code, name, fn_)) + sig + "\n" + body + "\n"), fn_


# ----------------------------------------------------------------------------- building and running
def build(u, kind, src_path, inp, exe, extra=()):
    """kind: gcc | san | gpucc | gpucc-reassoc. Returns "" or an error text."""
    srcs = [src_path] + u.others
    fl = u.iflags(inp) + list(extra)
    if kind in ("gcc", "san"):
        cmd = [SAN_CC if kind == "san" else GCC, "-O1", "-w", "-ffp-contract=off"] + u.std + (SAN if kind == "san" else []) + fl + srcs + ["-o", exe] + u.libs
        rc, _, err = run(cmd, cwd=u.cwd, env=clean_env())
        return "" if rc == 0 else "gcc: " + err.decode(errors="replace")[-800:]
    objs = []
    od = exe + ".objs"
    os.makedirs(od, exist_ok=True)
    for i, s in enumerate(srcs):
        o = os.path.join(od, "%d.o" % i)
        vf = ["-fvectorize"] + (["-fvectorize-fp-reassoc"] if kind == "gpucc-reassoc" else [])
        for attempt in (1, 2, 3):
            rc, out, err = gpucc_run(["-c"] + (vf if i == 0 else []) + fl + [s, "-o", o], cwd=u.cwd)
            # a time-out or an abort of the compiler process (seen sporadically when several jobs share the GPU) is tried again:
            # only a failure that repeats says something about the source
            if rc in (0, 1) or not (rc == 124 or rc < 0 or rc > 128):
                break
            time.sleep(5 * attempt)
        if rc != 0 or not os.path.exists(o):
            return "gpucc rc=%d: %s" % (rc, (err + out).decode(errors="replace")[-800:])
        objs.append(o)
    rc, _, err = run([GCC] + objs + ["-o", exe] + u.libs, cwd=u.cwd, env=clean_env())
    return "" if rc == 0 else "link: " + err.decode(errors="replace")[-800:]


def execute(u, exe, inp, tag):
    """Run one input in a fresh directory. Returns (rc, comparable bytes, stderr tail)."""
    top = u.scratch("run." + tag)
    shutil.rmtree(top, ignore_errors=True)
    cwd = os.path.join(top, inp.get("rundir", u.d.get("rundir", ".")))
    os.makedirs(cwd)
    for name, target in u.d.get("links", {}).items():
        if target == "@rodinia-data":
            d1 = os.environ.get("RODINIA_DATA") or os.path.join(BENCH, "gpu-rodinia", "data")
            target = d1 if os.path.isdir(d1) and [x for x in os.listdir(d1) if not x.startswith(".")] else os.path.join(BENCH, "rodinia-data")
        os.symlink(os.path.join(BENCH, target), os.path.join(top, name))
    for f in u.d.get("copy", []):
        shutil.copy(os.path.join(u.cwd, f), cwd)
    env = clean_env()
    env["ASAN_OPTIONS"] = "detect_leaks=0:abort_on_error=0"
    env["UBSAN_OPTIONS"] = "print_stacktrace=0"
    rc, out, err = run([exe] + inp.get("args", u.d.get("args", [])), inp.get("timeout", 600), cwd=cwd, env=env)
    keep = out + b"\n--stderr--\n" + err
    if u.ignore:
        keep = b"\n".join(l for l in keep.split(b"\n") if not u.ignore.search(l))
    if u.strip:
        keep = u.strip.sub(b"", keep)
    for f in sorted(os.listdir(cwd)):
        if f not in [os.path.basename(c) for c in u.d.get("copy", [])] and os.path.isfile(os.path.join(cwd, f)):
            keep += b"\n--file " + f.encode() + b"--\n" + open(os.path.join(cwd, f), "rb").read()
    shutil.rmtree(top, ignore_errors=True)
    return rc, keep, err[-600:].decode(errors="replace")


NUM = re.compile(rb"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


def close_enough(a, b, tol):
    """Same text apart from numbers, which agree to a relative tolerance plus one unit of the last printed digit."""
    if a == b:
        return True
    if NUM.sub(b"#", a) != NUM.sub(b"#", b):
        return False
    for x, y in zip(NUM.finditer(a), NUM.finditer(b)):
        if x.group(0) == y.group(0):
            continue
        fx, fy = float(x.group(0)), float(y.group(0))
        # one unit of the last printed digit is allowed on top: a value that sits on a rounding
        # boundary of the program's own print format (PolyBench: %0.2lf) flips with any change in rounding
        tx = x.group(0).decode()
        m = re.search(r"\.(\d*)", tx)
        unit = 10.0 ** -len(m.group(1)) if m and "e" not in tx.lower() else (1.0 if "e" not in tx.lower() else 0.0)
        if abs(fx - fy) > tol * max(1.0, abs(fx), abs(fy)) + unit * 1.0000001:
            return False
    return True


def san_report(err):
    return "ERROR: AddressSanitizer" in err or "runtime error:" in err or "ERROR: LeakSanitizer" in err


# ----------------------------------------------------------------------------- the fuzz harness
FUZZ_C = r'''
static unsigned long long llmrw_s = 0x9E3779B97F4A7C15ULL;
static unsigned long long llmrw_r(void) { llmrw_s ^= llmrw_s << 13; llmrw_s ^= llmrw_s >> 7; llmrw_s ^= llmrw_s << 17; return llmrw_s; }
static long llmrw_rnd(long lo, long hi) { return hi < lo ? lo : lo + (long)(llmrw_r() % (unsigned long long)(hi - lo + 1)); }
/* floating-point test values: full mantissas in (-8, 8), so that any change in the order of operations rounds differently */
static double llmrw_frnd(void) { return ((double)(llmrw_r() >> 11) * (1.0 / 9007199254740992.0) - 0.5) * 16.0; }
#define LLMRW_FILL(T, p, n) do { T* q_ = (T*)(p); long n_ = (n); for (long i_ = 0; i_ < n_; i_++) q_[i_] = \
    _Generic((T)0, float: (T)llmrw_frnd(), double: (T)llmrw_frnd(), signed char: (T)llmrw_r(), unsigned char: (T)llmrw_r(), \
             short: (T)llmrw_r(), unsigned short: (T)llmrw_r(), unsigned: (T)llmrw_r(), unsigned long: (T)llmrw_r(), \
             unsigned long long: (T)llmrw_r(), default: (T)llmrw_rnd(-1000, 1000)); } while (0)
/* Place array k (bytes sz, element size es) in the arena: after everything so far, exactly on an
   earlier array, or partly over one. */
static long llmrw_place(long* offs, long* szs, int k, long sz, long es, long* top) {
    long mode = k > 0 ? llmrw_rnd(0, 9) : 0, o;
    int j = k > 0 ? (int)llmrw_rnd(0, k - 1) : 0;
    if (mode >= 8 && szs[j] > 0) o = offs[j];                                               /* same start */
    else if (mode >= 6 && szs[j] >= es) o = offs[j] + es * llmrw_rnd(-(sz / es), szs[j] / es);  /* partial overlap */
    else o = *top + es * llmrw_rnd(0, 3);                                                   /* disjoint */
    if (o < 0) o = 0;
    o = (o + 63) / 64 * 64 + (o % es ? 0 : 0);
    if (mode >= 6 && mode < 8) o = offs[j] + (o - offs[j]) / es * es;   /* keep element alignment relative to j */
    if (o < 0) o = 0;
    offs[k] = o; szs[k] = sz;
    if (o + sz > *top) *top = o + sz;
    return o;
}
'''


def fuzz_program(src_text, name, new_name, new_code, spec, void, trials=1000, params=None):
    """C text: the unit's source (its main renamed), the rewritten function under another name, and
    a main that calls both on the same random arguments (pointers into two copies of one arena,
    some of them overlapping on purpose) and compares return value and arena."""
    binds = [x.strip() for x in spec.split(";") if x.strip()]
    if params:
        # bindings are matched to the parameters by name, so their order in the reply does not matter
        by = {}
        for bnd in binds:
            m = re.match(r"(\w+)\s*=", bnd)
            if not m:
                raise ValueError("fuzz binding is not `name = ...`: " + bnd)
            by[m.group(1)] = bnd
        missing = [x for x in params if x not in by]
        if missing:
            raise ValueError("no fuzz binding for parameter(s) " + ", ".join(missing))
        extra = [b for n, b in by.items() if n not in params]
        if extra:
            raise ValueError("fuzz binding for a name that is not a parameter: " + extra[0])
        # scalars first (array counts may use them), arguments in parameter order
        binds = [by[x] for x in params]
    decl, place, args_o, args_n, fill = [], [], [], [], []
    k = 0
    arrs = []
    for bnd in binds:
        m = re.match(r"(\w+)\s*=\s*(.*)$", bnd)
        if not m:
            raise ValueError("fuzz binding is not `name = ...`: " + bnd)
        nm, e = m.group(1), m.group(2).strip()
        ma = re.match(r"(arr|raw)\(\s*([^,]+?)\s*,\s*(.+)\)$", e)
        if ma:
            ty, cnt, rng = ma.group(2), ma.group(3), ("raw" if ma.group(1) == "raw" else None)
            mr = re.match(r"(.+),\s*(-?\d+)\s*,\s*(-?\d+)\s*$", cnt)     # arr(type, count, lo, hi)
            if mr and rng is None:
                cnt, rng = mr.group(1), (mr.group(2), mr.group(3))
            arrs.append((nm, ty, cnt, rng))
            args_o.append("(void*)(A + off[%d])" % k); args_n.append("(void*)(B + off[%d])" % k)
            k += 1
        elif re.match(r"rnd\(", e):
            decl.append("long %s = llmrw_%s;" % (nm, e))
            args_o.append(nm); args_n.append(nm)
        elif e == "frnd":
            decl.append("double %s = llmrw_frnd();" % nm)
            args_o.append(nm); args_n.append(nm)
        else:
            decl.append("__auto_type %s = (%s);" % (nm, e))
            args_o.append(nm); args_n.append(nm)
    na = max(1, len(arrs))
    body = ["long off[%d], szs[%d], top = 0;" % (na, na)] + decl
    for i, (nm, ty, cnt, rng) in enumerate(arrs):
        body.append("long cnt%d = (long)(%s); if (cnt%d < 0) cnt%d = 0; llmrw_place(off, szs, %d, cnt%d * (long)sizeof(%s), (long)sizeof(%s), &top);" % (i, cnt, i, i, i, i, ty, ty))
    body.append("top += 64; unsigned char* A = __builtin_malloc(top); unsigned char* B = __builtin_malloc(top);")
    body.append("for (long i = 0; i < top; i++) A[i] = (unsigned char)llmrw_r();")
    for i, (nm, ty, cnt, rng) in enumerate(arrs):
        if rng == "raw":
            pass            # raw(type, count): any object type, left filled with the arena's random bytes
        elif rng:
            body.append("for (long i_ = 0; i_ < cnt%d; i_++) ((%s*)(A + off[%d]))[i_] = (%s)llmrw_rnd(%s, %s);" % (i, ty, i, ty, rng[0], rng[1]))
        else:
            body.append("LLMRW_FILL(%s, A + off[%d], cnt%d);" % (ty, i, i))
    body.append("__builtin_memcpy(B, A, top);")
    if void:
        body.append("%s(%s); %s(%s);" % (name, ", ".join(args_o), new_name, ", ".join(args_n)))
        cmp_ret = "0"
    else:
        body.append("__auto_type r0 = %s(%s); __auto_type r1 = %s(%s);" % (name, ", ".join(args_o), new_name, ", ".join(args_n)))
        cmp_ret = "__builtin_memcmp(&r0, &r1, sizeof r0)"
    body.append('if (%s || __builtin_memcmp(A, B, top)) { __builtin_printf("FUZZ MISMATCH trial %%d\\n", t); return 1; }' % cmp_ret)
    body.append("__builtin_free(A); __builtin_free(B);")
    main = "int main(void) { for (int t = 0; t < %d; t++) { %s } __builtin_printf(\"FUZZ OK %d\\n\"); return 0; }\n" % (trials, "\n".join(body), trials)
    return re.sub(r"\bmain\b(?=\s*\()", "llmrw_unused_main", src_text) + "\n" + FUZZ_C + "\n" + new_code + "\n" + main


# ----------------------------------------------------------------------------- check
def patched_source(u, name, new_text):
    """The unit's source with function `name` replaced; returns the path of the patched copy."""
    text, pf = plain_function(u, name)
    if pf is None:
        raise ValueError("function %s not found in %s as written (macro-generated?)" % (name, u.src))
    out = text[:pf.start] + new_text + text[pf.end:]
    p = u.scratch("patched_" + name + "_" + os.path.basename(u.src))
    open(p, "w").write(out)
    return p


class Baseline:
    """Original program: builds and outputs per input, made once per unit."""
    def __init__(self, u):
        self.u, self.out, self.dropped = u, {}, {}
        cd = os.environ.get("LLMRW_BASELINE_CACHE")      # outputs of the ORIGINAL program: the same for every reply while compiler and sources stand still
        cp = os.path.join(cd, u.name.replace("/", "_") + ".pkl") if cd else None
        if cp and os.path.exists(cp):
            import pickle
            self.out, self.dropped = pickle.load(open(cp, "rb"))
            return
        self._fill(u)
        if cp and not any(re.search(r"Disk quota|No space left|Cannot allocate|Resource temporarily", str(v)) for v in self.dropped.values()):
            import pickle
            os.makedirs(cd, exist_ok=True)
            pickle.dump((self.out, self.dropped), open(cp + ".tmp%d" % os.getpid(), "wb"))
            os.replace(cp + ".tmp%d" % os.getpid(), cp)

    def _fill(self, u):
        for inp in u.inputs:
            nm = inp["name"]
            kinds = ["gcc", "gpucc"] + (["san"] if inp.get("sanitize", True) else [])
            for kind in kinds:
                exe = u.scratch("orig.%s.%s" % (nm, kind))
                e = build(u, kind, u.src, inp, exe)
                if e:
                    self.dropped[nm] = "original does not build (%s): %s" % (kind, e[:200]); break
                rc, out, err = execute(u, exe, inp, "orig." + nm + "." + kind)
                if rc == 124 or rc < 0 or (kind == "san" and san_report(out.decode("latin-1"))):
                    self.dropped[nm] = "original fails on this input (%s, rc=%d): the benchmark does not define it" % (kind, rc); break
                self.out[(nm, kind)] = (rc, out)
            if nm not in self.dropped and self.out[(nm, "gcc")] != self.out[(nm, "gpucc")]:
                self.dropped[nm] = "gpucc and gcc -O1 disagree on the ORIGINAL program for this input"


def check_reply(u, f, r, base_get, log):
    """Returns (ok, check that failed or "", message, info)."""
    name = f["name"]
    info = {"fp_reassoc": False, "inputs": [], "fuzz": "not run"}
    for fact in r.facts:
        if fact["needed"] == "yes" and fact["covered"] not in ("guard", "recogniser-guard"):
            return False, "unguarded-fact", "fact needed for correctness is not covered by a guard: " + fact["text"], info
        if fact["covered"] == "guard" and not r.guards:
            return False, "unguarded-fact", "fact says `covered: guard` but there is no `guard:` line: " + fact["text"], info
    text, pf = plain_function(u, name)
    if pf is None:
        return False, "parse", "function not found in the source as written", info
    orig = text[pf.start:pf.end]
    try:
        new_text, fast = replacement(name, orig, r, f["text"])
        p = patched_source(u, name, new_text)
    except ValueError as e:
        return False, "parse", str(e), info
    strict = ["-Werror=implicit-function-declaration", "-Werror=incompatible-pointer-types", "-Werror=int-conversion", "-Werror=return-type"]
    syn = [GCC, "-fsyntax-only", "-w"] + u.std + u.iflags(u.inputs[0])
    if run(syn + strict + [u.src], cwd=u.cwd, env=clean_env())[0] != 0:
        strict = []        # the original itself does not pass the strict check (old-style code)
    rc, _, err = run(syn + strict + [p], cwd=u.cwd, env=clean_env())
    if rc != 0:
        return False, "compile", "gcc does not accept the rewritten function: " + err.decode(errors="replace")[-600:], info
    # (1) the recognisers must now accept more innermost loops than before
    names = {name, fast}
    try:
        after = analyse(preprocess(u, p), p, only=names)
    except RuntimeError as e:
        return False, "compile", str(e), info
    a0, a0r = accepted(f, False), accepted(f, True)
    a1 = sum(accepted(x, False) for x in after); a1r = sum(accepted(x, True) for x in after)
    info.update(before=[len(innermost(f)), a0, a0r], after=[sum(len(innermost(x)) for x in after), a1, a1r])
    if a1r <= a0r and a1 <= a0:
        why = "; ".join("%s loop `%s`: %s" % (x["name"], l["header"], l["why"]) for x in after for l in innermost(x) if l["status"] == "rejected")
        return False, "recogniser", "the recognisers accept no more loops than before (%d of %d). Still rejected: %s" % (a1r, info["after"][0], why or "-"), info
    info["fp_reassoc"] = a1 <= a0      # the gain exists only under the reassociation switch
    info["loops_after"] = [dict(fn=x["name"], key=l["key"], header=l["header"], status=l["status"], why=l["why"]) for x in after for l in innermost(x)]
    # (2) differential runs: gcc -O1 and gpucc, every input; then the sanitizers
    base = base_get()
    for inp in u.inputs:
        nm = inp["name"]
        if nm in base.dropped:
            info["inputs"].append(nm + ": dropped (" + base.dropped[nm] + ")"); continue
        kinds = ["gcc", "gpucc"] + (["gpucc-reassoc"] if info["fp_reassoc"] else []) + (["san"] if inp.get("sanitize", True) else [])
        for kind in kinds:
            exe = u.scratch("new.%s.%s" % (nm, kind))
            e = build(u, kind, p, inp, exe)
            if e:
                return False, "build-" + kind, "input %s: %s" % (nm, e), info
            rc, out, err = execute(u, exe, inp, "new." + nm + "." + kind)
            ref = base.out[(nm, "san" if kind == "san" else "gcc")]
            if kind == "san" and san_report(out.decode("latin-1")):
                return False, "sanitizer", "input %s: the rewritten program fails under -fsanitize=address,undefined: %s" % (nm, err[-400:]), info
            if kind == "gpucc-reassoc":
                tol = inp.get("fp_tol", FP_TOL)      # an input built with single-precision elements needs a wider tolerance
                if rc != ref[0] or not close_enough(out, ref[1], tol):
                    return False, "diff-gpucc-reassoc", "input %s: output differs from the original by more than %g (relative) with -fvectorize-fp-reassoc" % (nm, tol), info
            elif (rc, out) != ref:
                return False, "diff-" + kind, "input %s: output of the rewritten program differs from the original (%s, exit %d vs %d)" % (nm, kind, rc, ref[0]), info
        info["inputs"].append(nm + ": identical (gcc -O1, gpucc -fvectorize%s%s)" % (
            ", within %g with -fvectorize-fp-reassoc" % FP_TOL if info["fp_reassoc"] else "", ", sanitizers clean" if inp.get("sanitize", True) else ""))
    if not any("identical" in x for x in info["inputs"]):
        return False, "no-input", "no input left to compare on", info
    # (3) the function alone on random arguments
    if r.fuzz:
        try:
            ob = CT.blank(orig)
            of = CT.functions(ob)[-1]
            sig = orig[of.start:of.lb]
            void = re.search(r"\bvoid\s+%s\s*\($" % re.escape(name), sig[:sig.find("(", sig.find(name)) + 1].replace("\n", " ")) is not None
            inp = next((i for i in u.inputs if i.get("fuzz")), u.inputs[0])
            code, _ = replacement(name, orig, r, f["text"])
            # the clone under test: the rewrite itself, or with guards the dispatching function
            newn = name + "__llmrw_new"
            pb_ = CT.blank(f["text"])
            pf_ = CT.functions(pb_)[-1]
            prog = fuzz_program(text, name, newn, rename_def(code, name, newn), r.fuzz, void, params=params_of(f["text"][pf_.start:pf_.lb]))
        except (ValueError, StopIteration) as e:
            return False, "fuzz-spec", "fuzz harness: %s" % e, info
        fc = u.scratch("fuzz_" + name + ".c")
        open(fc, "w").write(prog)
        n_orig_lines = text.count("\n") + 1
        # the harness text is C11 with declarations in `for`; an old-style source keeps its inline rules under a newer -std
        std = ["-std=gnu17", "-fgnu89-inline"] + [x for x in u.std if not x.startswith("-std=")] if any(re.match(r"-std=(gnu|c)(89|90|99)$", x) for x in u.std) else u.std
        for kind, extra in (("san", SAN), ("plain", [])):
            exe = u.scratch("fuzz_" + name + "." + kind)
            cc = [SAN_CC if extra else GCC, "-O1", "-w", "-ffp-contract=off"]
            # the program's own `main` may be in one of its other files: rename it there, the harness brings its own
            objs = []
            for i, s in enumerate(u.others):
                o = u.scratch("fuzz_%s.%s.%d.o" % (name, kind, i))
                rc, _, err = run(cc + u.std + extra + u.iflags(inp) + ["-Dmain=llmrw_unused_other_main", "-c", s, "-o", o], cwd=u.cwd, env=clean_env())
                if rc != 0:
                    raise RuntimeError("fuzz harness: %s of the ORIGINAL program does not compile: %s" % (s, err.decode(errors="replace")[-300:]))
                objs.append(o)
            rc, _, err = run(cc + std + extra + u.iflags(inp) + [fc] + objs + ["-o", exe] + u.libs, cwd=u.cwd, env=clean_env())
            if rc != 0:
                return False, "fuzz-spec", "fuzz harness does not compile: " + err.decode(errors="replace")[-500:], info
            env = clean_env(); env["ASAN_OPTIONS"] = "detect_leaks=0"
            rc, out, err = run([exe], 300, env=env)
            o, e = out.decode(errors="replace"), err.decode(errors="replace")
            if "FUZZ OK" in o:
                continue
            if "FUZZ MISMATCH" in o:
                return False, "fuzz", "fuzz of the function alone: %s (pointers overlap in some trials; a rewrite must behave like the original there too, or carry a guard)" % o.strip()[-200:], info
            # a sanitizer report (the original runs first in every trial): whose code is it in?
            m = re.search(re.escape(os.path.basename(fc)) + r":(\d+)", e)
            if m and int(m.group(1)) <= n_orig_lines:
                return False, "fuzz-spec", "the ORIGINAL function is undefined on the fuzz arguments (%s): choose sizes and value ranges the original defines; an array may be given as arr(type, count, lo, hi)" % " ".join(e.strip().split("\n")[0].split()[1:])[:200], info
            return False, "fuzz-sanitizer", "fuzz (1000 random argument sets, sanitizers): %s" % e[-500:], info
        info["fuzz"] = "1000 random argument sets incl. overlapping pointers: identical, sanitizers clean"
    return True, "", "", info


def hints_path(u):
    return u.path(os.path.basename(u.src) + ".gpucc-hints")


def write_hints(path, src_base, entries, by):
    """The sidecar, in the profile format of docs/profile.md (branch profiler) with a [rewrites] section."""
    L = ["gpucc-profile 1", "# rewrites proposed by %s, verified by scripts/llmrw (docs/llm-rewrite.md)" % by, "[rewrites]"]
    U = []
    for e in entries:
        L.append("rewrite %s %s key=%s kinds=%s fp-reassoc=%s attempts=%d guards=%d lines=%d src=predicted checks=%s" % (
            src_base, e["name"], e["key"], ",".join(e["kinds"]) or "-", "yes" if e["fp_reassoc"] else "no", e["attempts"], len(e["guards"]),
            e["text"].count("\n"), e["checks"]))
        for g in e["guards"]:
            L.append("guard %s %s %s" % (src_base, e["name"], g))
        for ln in e["text"].rstrip("\n").split("\n"):
            L.append("| " + ln)
        for fact in e["facts"]:
            first = fact["text"].split()[0] if fact["text"].split() else ""
            U.append("%s %s %s +0 needed=%s covered=%s src=predicted # %s" % (
                first if first in ("noalias", "nonzero", "min-trip") else "fact", src_base, e["name"], fact["needed"], fact["covered"], fact["text"]))
    if U:
        L += ["[unverified]"] + U
    open(path, "w").write("\n".join(L) + "\n")


def read_hints(path):
    """[{file, name, key, fp_reassoc, text}] from a sidecar."""
    out, cur, sect = [], None, ""
    for ln in open(path, errors="replace").read().split("\n"):
        if ln.startswith("["):
            sect = ln.strip(); cur = None; continue
        if sect != "[rewrites]":
            continue
        if ln.startswith("| ") or ln == "|":
            if cur is not None:
                cur["text"] += ln[2:] + "\n"
            continue
        w = ln.split()
        if len(w) >= 4 and w[0] == "rewrite":
            kv = dict(x.split("=", 1) for x in w[3:] if "=" in x)
            cur = dict(file=w[1], name=w[2], key=kv.get("key", ""), fp_reassoc=kv.get("fp-reassoc") == "yes", text="", group=kv.get("group", ""))
            out.append(cur)
    return out


def cmd_check(a):
    stats = []
    for u in load_units(a.units, a.names):
        fns = {f["name"]: f for f in analyse(preprocess(u, u.src), u.src)}
        rd = u.path("replies")
        os.makedirs(rd, exist_ok=True)
        cache = {}

        def base_get():
            if "b" not in cache:
                cache["b"] = Baseline(u)
            return cache["b"]
        entries = []
        names = sorted(set(m.group(1) for m in (re.match(r"(.+)\.\d\.txt$", x) for x in os.listdir(rd)) if m))
        for name in names:
            f = fns.get(name)
            if f is None:
                print("%s: reply for unknown function %s" % (u.name, name)); continue
            _, pf0 = plain_function(u, name)
            for k in range(1, MAX_ATTEMPTS + 1):
                rp = os.path.join(rd, "%s.%d.txt" % (name, k))
                if not os.path.exists(rp):
                    break
                vp, ep = rp[:-4] + ".verdict", rp[:-4] + ".entry.json"
                if a.resume and os.path.exists(vp):
                    v0 = open(vp).read().split("\n")
                    try:
                        kinds0 = parse_reply(open(rp).read()).kinds
                    except ValueError:
                        kinds0 = []
                    if v0[0].startswith("no rewrite proposed"):
                        stats.append(dict(unit=u.name, fn=name, attempt=k, result="none", check="", kinds=[], msg="", resumed=True)); break
                    if v0[0].startswith("rejected by check: "):
                        stats.append(dict(unit=u.name, fn=name, attempt=k, result="rejected", check=v0[0][19:].strip(), kinds=kinds0,
                                          msg=" ".join(v0[1:2])[:300], resumed=True))
                        continue
                    if v0[0].startswith("accepted") and os.path.exists(ep):
                        entries.append(json.load(open(ep)))
                        stats.append(dict(unit=u.name, fn=name, attempt=k, result="accepted", check="", kinds=kinds0, msg="", resumed=True)); break
                try:
                    r = parse_reply(open(rp).read())
                except ValueError as e:
                    ok, chk, msg, info, r = False, "parse", str(e), {}, None
                else:
                    if r.verdict == "none":
                        open(rp[:-4] + ".verdict", "w").write("no rewrite proposed\n")
                        stats.append(dict(unit=u.name, fn=name, attempt=k, result="none", check="", kinds=[], msg=" ".join(r.notes)))
                        break
                    ok, chk, msg, info = check_reply(u, f, r, base_get, None)
                # a failure of the machine is not a verdict on the reply: stop without writing anything
                # (gpucc rc=124: the compiler ran into its time limit, which under a contended GPU lock says nothing about the reply)
                if re.search(r"Disk quota exceeded|No space left on device|Cannot allocate memory|Resource temporarily unavailable|gpucc rc=124", msg + " ".join(map(str, info.get("inputs", [])))):
                    sys.exit("%s %s: the environment failed, not the reply (%s); nothing was recorded for this unit, run check again" % (u.name, name, msg[-160:]))
                # no machine-specific paths in what gets written next to the replies
                msg = msg.replace(TMP, "<tmp>").replace(BENCH, "<benchmarks>").replace(ROOT, "<repo>").replace(os.path.expanduser("~"), "~")
                v = ["accepted" if ok else "rejected by check: " + chk]
                if msg:
                    v.append(msg)
                for kx in ("before", "after", "fp_reassoc", "inputs", "fuzz"):
                    if kx in info:
                        v.append("%s: %s" % (kx, info[kx]))
                open(rp[:-4] + ".verdict", "w").write("\n".join(v) + "\n")
                stats.append(dict(unit=u.name, fn=name, attempt=k, result="accepted" if ok else "rejected", check=chk,
                                  kinds=r.kinds if r else [], msg=msg[:300], info=info))
                print("%s %s attempt %d: %s %s" % (u.name, name, k, v[0], msg[:160]))
                if ok:
                    text, pf = plain_function(u, name)
                    new_text, _ = replacement(name, text[pf.start:pf.end], r, f["text"])
                    json.dump(dict(name=name, key=CT.fhash(text[pf.start:pf.end]), pp=f["hash"], kinds=r.kinds, fp_reassoc=info["fp_reassoc"], attempts=k,
                                   guards=r.guards, facts=r.facts, text=new_text,
                                   checks="recog,diff-gcc,diff-gpucc,asan-ubsan" + (",fuzz" if r.fuzz else "")), open(rp[:-4] + ".entry.json", "w"))
                    entries.append(dict(name=name, key=CT.fhash(text[pf.start:pf.end]), pp=f["hash"], kinds=r.kinds, fp_reassoc=info["fp_reassoc"], attempts=k,
                                        guards=r.guards, facts=r.facts, text=new_text,
                                        checks="recog,diff-gcc,diff-gpucc,asan-ubsan" + (",fuzz" if r.fuzz else "")))
                    break
                # the retry prompt: the same prompt plus the rejection
                if k < MAX_ATTEMPTS and pf0 is not None:
                    text = open(u.abs_src(), errors="replace").read()
                    os.makedirs(u.path("prompts"), exist_ok=True)
                    open(u.path("prompts", "%s.retry%d.txt" % (name, k)), "w").write(
                        prompt_text(u, f, text[pf0.start:pf0.end], retry="Attempt %d was rejected by the check `%s`: %s" % (k, chk, msg),
                                    prev_reply=open(rp).read(), check=chk))
        if entries:
            write_hints(hints_path(u), os.path.basename(u.src), entries, a.by)
        elif os.path.exists(hints_path(u)):
            os.unlink(hints_path(u))
        json.dump([s for s in stats if s["unit"] == u.name], open(u.path("check.json"), "w"), indent=1)
    acc = sum(1 for s in stats if s["result"] == "accepted")
    print("%d reply file(s): %d accepted, %d rejected, %d without a proposal" % (
        len(stats), acc, sum(1 for s in stats if s["result"] == "rejected"), sum(1 for s in stats if s["result"] == "none")))


# ----------------------------------------------------------------------------- apply
def apply_hints(src, hints, pp_flags=(), cwd=None, reassoc=False, quiet=False):
    """Text of `src` with every rewrite of the sidecar whose key matches the function as it is now.
    Returns (text, applied names, skipped [(name, why)])."""
    text = open(src, errors="replace").read()
    ents = [e for e in read_hints(hints) if e["file"] in (os.path.basename(src), "*")]
    applied, skipped = [], []
    # replace from the end of the file backwards so earlier offsets stay valid
    b = CT.blank_else(text, CT.blank(text))
    scan = CT.functions(b)
    fns = {}
    for e in ents:
        if e["name"] not in fns:
            f = CT.find_function(text, b, e["name"], scan)
            if f is not None:
                fns[e["name"]] = f
    # records with the same group= are one rewrite over several functions: all of them apply, or none
    stale = set(e["group"] for e in ents if e["group"] and (e["name"] not in fns or CT.fhash(text[fns[e["name"]].start:fns[e["name"]].end]) != e["key"]))
    taken = {}
    for e in ents:      # two rewrites that touch the same function: the first one in the file wins
        if e["group"] and e["group"] not in stale and taken.setdefault(e["name"], e["group"]) != e["group"]:
            stale.add(e["group"])
    for e in sorted(ents, key=lambda e: -(fns[e["name"]].start if e["name"] in fns else -1)):
        fn = fns.get(e["name"])
        if e["group"] in stale:
            skipped.append((e["name"], "part of rewrite `%s`, which is stale or collides with another rewrite" % e["group"])); continue
        if fn is None:
            skipped.append((e["name"], "function not in the file")); continue
        if CT.fhash(text[fn.start:fn.end]) != e["key"]:
            skipped.append((e["name"], "stale: the function's text has changed since the rewrite was verified")); continue
        if e["fp_reassoc"] and not reassoc:
            skipped.append((e["name"], "fp-reassoc rewrite, and -fvectorize-fp-reassoc is not on")); continue
        text = text[:fn.start] + e["text"] + text[fn.end:]
        applied.append(e["name"])
    return text, applied, skipped


def cmd_apply(a):
    text, applied, skipped = apply_hints(a.units, a.hints, reassoc=a.reassoc)
    for n in applied:
        print("llmrw: applied %s" % n, file=sys.stderr)
    for n, w in skipped:
        print("llmrw: skipped %s (%s)" % (n, w), file=sys.stderr)
    if a.out:
        open(a.out, "w").write(text)
    else:
        sys.stdout.write(text)


def cmd_cc(a):
    """gpucc with rewrites: every .c argument that has a sidecar (next to it, or in --hints-dir) is
    replaced by a rewritten copy in a temporary directory; -I <its directory> keeps its includes working."""
    args = a.rest
    reassoc = any(x in ("-fvectorize-fp-reassoc", "-ffast-math", "-fassociative-math") for x in args) or os.environ.get("GPUCC_VECTOR_FP_REASSOC") == "1"
    out = []
    d = tempfile.mkdtemp(prefix="llmrw-cc-")
    for x in args:
        if x.endswith(".c") and os.path.exists(x):
            cands = [x + ".gpucc-hints"] + ([os.path.join(a.hints_dir, os.path.basename(x) + ".gpucc-hints")] if a.hints_dir else [])
            h = next((c for c in cands if os.path.exists(c)), None)
            if h:
                text, applied, skipped = apply_hints(x, h, reassoc=reassoc)
                for n, w in skipped:
                    print("llmrw: skipped %s (%s)" % (n, w), file=sys.stderr)
                if applied:
                    p = os.path.join(d, os.path.basename(x))
                    open(p, "w").write(text)
                    out += ["-I", os.path.dirname(os.path.abspath(x)), p]
                    print("llmrw: %s: applied %s" % (x, ", ".join(applied)), file=sys.stderr)
                    continue
        out.append(x)
    rc = subprocess.call([a.compiler or GPUCC] + out)
    shutil.rmtree(d, ignore_errors=True)
    sys.exit(rc)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["inventory", "prompts", "ask", "check", "apply", "cc", "bhot", "bprompts", "bask", "bcheck", "bbench", "breport"])
    ap.add_argument("--only", help="bprompts, bcheck: comma-separated function names")
    ap.add_argument("--force", action="store_true", help="bcheck: check again replies that already have a verdict")
    ap.add_argument("--top", type=int, default=25, help="bhot: rows to print")
    ap.add_argument("--no-profile", action="store_true", help="bprompts: without the disassembly excerpts")
    ap.add_argument("units", nargs="?", help="UNITS.json (apply: the source file)")
    ap.add_argument("names", nargs="*")
    ap.add_argument("--endpoint")
    ap.add_argument("--model", default="default")
    ap.add_argument("--by", default="unnamed model")
    ap.add_argument("--limit", type=int, default=0, help="ask: answer at most this many prompts in this call (0 = all)")
    ap.add_argument("--resume", action="store_true", help="check: keep the verdicts already written, verify only replies without one")
    ap.add_argument("--hints")
    ap.add_argument("--hints-dir")
    ap.add_argument("--compiler")
    ap.add_argument("--reassoc", action="store_true", help="apply: also rewrites that only pay off under -fvectorize-fp-reassoc")
    ap.add_argument("-o", "--out")
    argv = sys.argv[1:]
    rest = []
    if "--" in argv:
        i = argv.index("--"); rest = argv[i + 1:]; argv = argv[:i]
    a = ap.parse_args(argv)
    a.rest = rest
    if a.cmd == "cc":
        return cmd_cc(a)
    if not a.units:
        ap.error("need UNITS.json (or the source file for apply)")
    if a.cmd.startswith("b"):
        if a.cmd == "bask" and not a.endpoint:
            ap.error("bask needs --endpoint")
        import branchy
        return branchy.main(sys.modules[__name__], a)
    if a.cmd == "ask" and not a.endpoint:
        ap.error("ask needs --endpoint")
    if a.cmd == "apply" and not a.hints:
        ap.error("apply needs --hints")
    {"inventory": cmd_inventory, "prompts": cmd_prompts, "ask": cmd_ask, "check": cmd_check, "apply": cmd_apply}[a.cmd](a)


if __name__ == "__main__":
    main()
