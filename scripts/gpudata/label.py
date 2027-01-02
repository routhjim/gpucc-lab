#!/usr/bin/env python3
"""Measures the units that gen.py leaves in DIR, one after the other, and appends a line for each to DIR/labels.jsonl: the plan, the function without comments, and
the facts of measure.py. A GPU fault in the kernel log, whoever caused it, ends everything: DIR/GPUFAULT is written and keeps the units from starting again.
    label.py DIR [--once]           label.py DIR --stats"""
import collections, glob, json, os, re, sys, time
import measure as M
WORDS = set("for while do if else return break continue switch case default goto sizeof struct const int long short char float double unsigned void".split())


def pieces(src):
    t = ["i" if re.match(r"[A-Za-z_]", x) and x not in WORDS else "0" if x[0].isdigit() else x for x in re.findall(r"[A-Za-z_]\w*|\d[\w.]*|\S", src)]
    return {tuple(t[i:i + 5]) for i in range(len(t) - 4)}


def one(path, seen):
    rec = json.load(open(path[:-4] + ".json")); text = open(path).read(); rec["unit"] = os.path.basename(path)[:-4]
    try:
        u = M.parse(text); rec["src"] = re.sub(r"\n\s*\n+", "\n", M.N.strip_c(u["types"] + "\n" + u["function"])).strip(); p = pieces(u["function"])
        for name, q in seen:
            if rec["origin"] != "real" and p and len(p & q) > 0.7 * len(p | q): rec["why"] = "like " + name; return rec
        seen.append((rec["unit"], p))
    except M.Bad as e: rec["why"] = "format: " + str(e); return rec
    t = time.time(); rec.update(M.measure(text)); rec["took"] = round(time.time() - t, 1); return rec


def stats(D):
    L = [json.loads(l) for l in open(D + "/labels.jsonl")]; ok = [r for r in L if "legal" in r]
    print("%d units, %d usable (%.0f%%)" % (len(L), len(ok), 100 * len(ok) / max(1, len(L))))
    for o in ("real", "idea", "generated"):
        a = [r for r in L if r["origin"] == o]; b = [r for r in a if "legal" in r]; g = [r for r in b if r["legal"]]; m = [r for r in g if r.get("gain") is not None]
        print("%-9s %4d units, %4d usable, %4d legal, %4d timed on the GPU, %4d win without the start, %4d with it" % (o, len(a), len(b), len(g), len(m), sum(bool(r["even"]) for r in m), sum(bool(r["even_start"]) for r in m)))
    print("why not:", collections.Counter(re.sub(r"( in \w+$|: (?:error|/).*| \(.*)", "", r["why"])[:70] for r in L if r.get("why")).most_common(9)); print("legal but not timed:", collections.Counter(r.get("gpu", "")[:50] for r in ok if r["legal"] and r.get("gain") is None).most_common(6))
    if L: s = [r["seconds"] for r in L if "seconds" in r]; t = [r["took"] for r in L if "took" in r]; print("%d at the second try; seconds a unit %.0f (and %.0f waiting), a measurement %.0f" % (sum(r.get("tries") == 2 and "legal" in r for r in L), sum(s) / max(1, len(s)), sum(r.get("waited", 0) for r in L) / max(1, len(s)), sum(t) / max(1, len(t))))


def main():
    D = sys.argv[1]; out = D + "/labels.jsonl"
    if "--stats" in sys.argv: return stats(D)
    seen = []; done = set(); waiting = {os.path.basename(f).split(".")[0] for e in ("again", "second") for f in glob.glob(D + "/u*." + e)}
    if os.path.exists(out):
        for l in open(out):
            r = json.loads(l); done.add(r["unit"])
            if r.get("src"): seen.append((r["unit"], pieces(r["src"])))
    while not os.path.exists(D + "/STOP"):
        todo = [f for f in sorted(glob.glob(D + "/u*.txt")) if os.path.basename(f)[:-4] not in done and os.path.exists(f[:-4] + ".json") and (os.path.basename(f)[:-4] not in waiting or os.path.exists(f[:-4] + ".second"))]
        if not todo:
            if "--once" in sys.argv: return
            time.sleep(20); continue
        try: M.fault(); rec = one(todo[0], seen)
        except M.Fault as e:
            open(D + "/GPUFAULT", "w").write("while %s was measured, or just before:\n%s\n" % (todo[0], e)); print("GPU fault in the kernel log: stopped", flush=True); return
        except Exception as e: rec = dict(json.load(open(todo[0][:-4] + ".json")), unit=os.path.basename(todo[0])[:-4], why="tool: %s %s" % (type(e).__name__, str(e)[:200]))
        b = todo[0][:-4]; rec.pop("prompt", None)
        if rec["unit"] not in waiting and re.search(r"does not build|not the function's result|^format|index outside|step limit|names? .* taken", rec.get("why", "")):
            waiting.add(rec["unit"]); open(b + ".tmp", "w").write(rec["why"]); os.rename(b + ".tmp", b + ".again"); print(time.strftime("%m-%d %H:%M:%S"), rec["unit"], rec["origin"], "once more:", rec["why"][:200], flush=True)
            if seen and seen[-1][0] == rec["unit"]: seen.pop()
            continue
        done.add(rec["unit"]); open(out, "a").write(json.dumps(rec) + "\n"); print(time.strftime("%m-%d %H:%M:%S"), rec["unit"], rec["origin"], rec.get("why") or "legal %s, GPU %s, gain %s ms" % (rec["legal"], rec.get("gpu"), rec.get("gain")), flush=True)


if __name__ == "__main__": main()
