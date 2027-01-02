#!/usr/bin/env python3
"""Asks the local model for units (system.txt), one request at a time behind the lock that all users of the server share, and leaves them in DIR for label.py.
    gen.py DIR CORPUS [--count N] [--queue N]      CORPUS: examples.jsonl of extract.py
Of ten requests five are about real functions (the model only writes what is around the text: types, data, call, steps; the function goes in as it stands),
one is written from an idea of ideas.txt, four from the plan: a kind of computation, or a look-alike with the reason why it is none, with a domain, a style and a
length. What the plan hopes for is never used as a label. DIR/STOP ends it."""
import collections, fcntl, glob, json, os, random, re, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
import measure as M
N = M.N


def usable(r):
    """Whole functions in C or nearly C that the model can build data for."""
    s = r["src"]
    return r["free"] and 40 <= r["tokens"] <= 450 and "#" not in s and not re.match(r"\s*(for|while|do)\b", s) and not re.search(r"\btemplate\b|::|\boperator\b|\bauto\b|\[&\]|\[=\]|\bMPI_|\bclass\b|\bprintf\b|\bfprintf\b|\bcout\b|\bvirtual\b|\bArrayHandle|\bParam<|\bArray<|\bnew\b|\bdelete\b|\bfree\s*\(|\basm\b|\bexit\s*\(", s)


def real(corpus):
    """An endless plan over the real functions: moved ones, functions that stayed although parts of the program moved, ordinary programs, and the test part."""
    L = [json.loads(l) for l in open(corpus)]; rnd = random.Random(7); q = collections.defaultdict(list)
    for r in L:
        if not usable(r) or N.refuse(r["src"]): continue
        nested = len(re.findall(r"\b(?:for|while)\b", r["src"]))
        key = "test" if r["part"] == "test" else "moved" if r["ported"] == 1 else "stayed" if r["ported"] == 0 and nested else "ordinary"
        q[key].append(r)
    out = []
    for k, l in q.items():
        fam = collections.defaultdict(list)                                       # a turn for every family, so that no large program fills the set
        for r in l: fam[r["family"]].append(r)
        for f in fam.values(): rnd.shuffle(f)
        o, fs = [], list(fam.values()); rnd.shuffle(fs)
        while fs: o += [f.pop() for f in fs]; fs = [f for f in fs if f]
        q[k] = o[::-1]
    q.pop("test", None)
    while any(q.values()):
        for k in ("moved", "stayed", "moved", "ordinary"):                            # (the held-out part stays untouched until the rules are fixed)
            if q[k]: out.append(q[k].pop())
    return out


def make(k, P, R, ideas):
    """(prompt, plan) of request number k."""
    r = random.Random(k * 7919 + 1); d = k % 10; c = k // 10
    if d < 5 and c * 5 + d < len(R):
        x = R[c * 5 + d]
        return ("Here is a function of a real program. It goes into the function section exactly as it stands; write only the line //==== function ==== and an empty section there. "
                "Write all the other sections around it: in types the smallest definitions of every type, macro, constant and helper it uses (helpers that need pointers to arrays: between the types marker and the function marker under a line //==== helpers ====), "
                "then data that makes it do its usual work, growing with n, the call, and the steps. If the function calls something large and unknown, replace that by a small helper of the same meaning.\n\n" + x["src"],
                dict(origin="real", id=x["id"], ported=x["ported"], part=x["part"], family=x["family"], program=x["program"], name=x["name"], licence=x["licence"]))
    if d == 5 and c < 3 * len(ideas):
        ref, note = ideas[c % len(ideas)]
        return ("Write a unit from this idea, with your own names, data layout and structure:\n%s\nStyle: %s. The function has %s. It is part of a larger program for its field." % (note, r.choice(P["styles"]), r.choice(P["lengths"])), dict(origin="idea", reference=ref))
    look = d in (7, 9); e = c * 4 + d - 6; pool = P["lookalikes"] if look else P["kinds"]; order = list(range(len(pool))); random.Random(c // (len(pool) // 2)).shuffle(order); what = pool[order[(c * 2 + (d - 6) // 2) % len(pool)]]
    dom, st, ln = P["domains"][(e * 7 + c) % len(P["domains"])], r.choice(P["styles"]), r.choice(P["lengths"])
    if look: t = "Write a unit whose loop looks at first sight as if its iterations were independent or worth a GPU, but is not, for this reason: %s. Do not mention the reason in the code. Cut the steps straight from the loop, one iteration one item." % what
    else: t = "Write a unit whose function does this: %s. Let the amount of work be what such a program really has, and let it grow with n." % what
    return t + "\nField: %s. Style: %s. The function has %s. Choose your own subject; do something less usual than the first idea that comes to mind." % (dom, st, ln), dict(origin="generated", kind=what, lookalike=look, domain=dom, style=st)


def put_in(text, src):
    """The real function at its place; helpers in front of it."""
    m = re.search(r"^//\s*=+\s*helpers\b.*\n((?:(?!//\s*=+ ).*\n)*)", text, re.M); h = m[1] if m else ""
    if m: text = text[:m.start()] + text[m.end():]
    return re.sub(r"(^//\s*=+\s*function\b.*\n)((?:(?!//\s*=+ ).*(?:\n|$))*)", lambda x: x[1] + h + src.strip("\n") + "\n", text, count=1, flags=re.M)


class Turn:
    """Requests in turns with the others that ask the same server: the lock is held for about 60 s, which is a few short requests or what one of the others takes."""
    def __init__(self): self.S, self.f, self.since, self.rates, self.failed = N.Server(), None, 0, [], 0
    def leave(self):
        if self.f: self.f.close(); self.f = None
    def ask(self, prompt, system):
        if self.f and time.time() - self.since > 60: self.leave(); time.sleep(2)
        t0 = time.time()
        if not self.f: self.f = open(os.environ.get("GPUCC_LLM_LOCK", os.path.expanduser("~/.cache/gpucc-llm.lock")), "a"); fcntl.flock(self.f, fcntl.LOCK_EX); self.since = time.time()
        waited = round(time.time() - t0, 1); c = self.S
        try: text, info = c.c.chat(c.cfg["endpoint"], c.cfg["model"], prompt, temperature=1.0, timeout=600, system_file=system)
        except c.c.LLMError as e:
            self.leave()
            if "cut off" in str(e): return None, {"error": "cut off"}
            self.failed += 1; print(time.strftime("%H:%M:%S"), str(e).replace(c.cfg["endpoint"], "<endpoint>"), ": a pause of 5 minutes", flush=True)
            if self.failed > 288: raise SystemExit("stopped")
            time.sleep(300); return None, {"error": "server"}
        self.failed = 0; n = info["usage"].get("completion_tokens", 0); rate = n / max(info["seconds"], 0.1); self.rates = (self.rates + [rate])[-101:]; usual = sorted(self.rates)[len(self.rates) // 2]
        if rate < 0.5 * usual: self.leave(); print("slow answer (%.0f tokens/s, usual %.0f): somebody works there, a pause" % (rate, usual), flush=True); time.sleep(120)
        return text, {"seconds": info["seconds"], "tokens": n, "waited": waited}


def main():
    D, corpus = sys.argv[1], sys.argv[2]; opt = lambda n, d: int(sys.argv[sys.argv.index(n) + 1]) if n in sys.argv else d
    os.makedirs(D, exist_ok=True); P = json.load(open(HERE + "/plan.json")); R = real(corpus); src = {x["id"]: x["src"] for x in R}
    ideas = [tuple(y.strip() for y in l.split("|", 1)) for l in open(HERE + "/ideas.txt") if "|" in l and l[0] != "#"]
    print(time.strftime("%m-%d %H:%M"), len(R), "real functions,", len(ideas), "ideas", flush=True); S = Turn(); made = 0
    k = max([int(os.path.basename(f)[1:-5]) for f in glob.glob(D + "/u*.json")] or [-1]) + 1
    while made < opt("--count", 10 ** 9) and not os.path.exists(D + "/STOP") and not os.path.exists(D + "/GPUFAULT"):
        done = sum(1 for _ in open(D + "/labels.jsonl")) if os.path.exists(D + "/labels.jsonl") else 0
        if len(glob.glob(D + "/u*.txt")) - done >= opt("--queue", 30): S.leave(); time.sleep(30); continue
        again = sorted(glob.glob(D + "/u*.again"))                                    # a unit that did not build, or whose steps did something else: one more try with the message
        if again:
            b = again[0][:-6]; old = json.load(open(b + ".json")); why = open(again[0]).read(); os.unlink(again[0])
            if not old.get("prompt"): continue
            text, info = S.ask(old["prompt"] + "\n\nYour last answer was:\n```c\n" + open(b + ".txt").read() + "```\nThe tools say: " + why + "\nFind the cause, then write the whole unit again" + (", with the function section left empty again." if old["origin"] == "real" else "."), HERE + "/system.txt")
            code = N.code_of(text); old.update(tries=2, first=why, **{x: round(info.get(x, 0) + old.get(x, 0), 1) for x in ("seconds", "tokens", "waited")})
            if code and old["origin"] == "real": code = put_in(code, src[old["id"]])
            if code: open(b + ".txt", "w").write(code)
            json.dump(old, open(b + ".json", "w")); open(b + ".second", "w").close(); continue
        prompt, plan = make(k, P, R, ideas); plan["prompt"] = prompt; text, info = S.ask(prompt, HERE + "/system.txt"); plan.update(info)
        if text is None and info.get("error") == "server": continue
        code = N.code_of(text); made += 1
        if code and plan["origin"] == "real": code = put_in(code, src[plan["id"]])
        if code: open(D + "/u%05d.txt" % k, "w").write(code)
        else: plan["error"] = plan.get("error", "no code")
        json.dump(plan, open(D + "/u%05d.json" % k, "w")); k += 1


if __name__ == "__main__": main()
