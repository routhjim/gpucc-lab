#!/usr/bin/env python3
"""Where does gcc -O3 beat gpucc? Every program of a programs.json once with both, cycles; then the functions of the slow ones.
    LLMRW_TMP=<scratch> sweep.py PROGRAMS.json OUT.jsonl [program ...]      (programs already in OUT.jsonl are skipped)
One line per program: cycles, instructions, wrong guesses of both, whether the output agrees, and, when gpucc takes at least 1.08 times as
long, the functions in order of the cycles they cost more (gcc's with the code inlined into them)."""
import bisect, collections, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import llmrw as L, branchy as B; B.L = L


def by_source(p, pg):
    """gcc's cycles per source function, callers inlined into included: {name: (with callees, alone)}"""
    c = collections.Counter(pg["samples"]); ad = sorted(c); tot = pg["cnt"][0] / 1e6 / pg["total"]
    rc, out, _ = L.run(["addr2line", "-a", "-f", "-i", "-e", pg["exe"]], 600, env=L.clean_env(), stdin="".join("%x\n" % a for a in ad).encode())
    inc, exc, cur, first, seen = collections.Counter(), collections.Counter(), 0, False, set(); ls = out.decode(errors="replace").splitlines(); i = 0
    while i < len(ls):
        if ls[i].startswith("0x"): cur = int(ls[i], 16); first = True; seen = set(); i += 1; continue
        f = ls[i]; i += 2
        if first: exc[f] += c[cur]; first = False
        if f not in seen: inc[f] += c[cur]; seen.add(f)
    return {f: (inc[f] * tot, exc[f] * tot) for f in inc}


def one(p):
    r = dict(name=p.name)
    p.gcc_flags = p.gcc_flags + ["-g"]
    e = p.build_all("gcc3") or p.link("gcc3", p.scratch("h.gcc3"), extra=["-no-pie"])
    if e and "gnu89" in " ".join(p.gcc_flags):
        p.gcc_flags = [f.replace("gnu89", "gnu17") for f in p.gcc_flags]; e = p.build_all("gcc3") or p.link("gcc3", p.scratch("h.gcc3"), extra=["-no-pie"])
    if e: return dict(r, skip="gcc: " + e[:300])
    binp = p.inputs[0]
    rc, ref, err, _ = p.run_input(p.scratch("h.gcc3"), binp, "h3")
    if rc == 124 or rc < 0: return dict(r, skip="gcc's program: status %d" % rc)
    cnt = lambda k: [sum(int(x.split()[i]) for x in B.run_ev(p, p.scratch("h." + k), lambda _: ["cnt"], "hc")) for i in range(3)]
    g = min(cnt("gcc3") for _ in range(2)); r["gcc"] = g
    if g[0] < 60e6: return dict(r, skip="short")
    e = p.build_all("gpucc") or p.link("gpucc", p.scratch("h.gpucc"), extra=["-no-pie"])
    if e: return dict(r, fail="gpucc: " + e[:400])
    rc2, out, err, _ = p.run_input(p.scratch("h.gpucc"), binp, "hg")
    r["status"] = [rc, rc2]; r["same"] = out == ref; n = min(cnt("gpucc") for _ in range(2)); r["gpucc"] = n; r["ratio"] = round(n[0] / g[0], 3)
    if r["ratio"] >= 1.08 and rc2 == rc:
        pg, p3 = B.profile_exe(p, "gpucc", "hp"), B.profile_exe(p, "gcc3", "hp3"); s3 = by_source(p, p3); k = pg["cnt"][0] / 1e6 / pg["total"]
        sym = collections.Counter()
        for (f, _), v in p3["fns"].items(): sym[re.sub(r"\..*", "", f)] += v["samples"] * p3["cnt"][0] / 1e6 / p3["total"]
        t = [(f, src, v["samples"] * k, s3.get(f, (0, 0)), sym.get(f, 0)) for (f, src), v in pg["fns"].items()]
        t.sort(key=lambda x: -(x[2] - x[3][1])); r["fns"] = [[f, src, round(a), round(b[0]), round(b[1]), round(c)] for f, src, a, b, c in t[:12] if a > 0.02 * n[0] / 1e6]
    return r


if __name__ == "__main__":
    out = sys.argv[2]; done = set(json.loads(l)["name"] for l in open(out)) if os.path.exists(out) else set()
    for p in B.load_programs(sys.argv[1], sys.argv[3:]):
        if p.name in done: continue
        try: r = one(p)
        except Exception as x: r = dict(name=p.name, skip="tool: %s" % str(x)[:200])
        open(out, "a").write(json.dumps(r) + "\n")
        print(p.name, r.get("ratio", ""), "" if r.get("same", True) else "OUTPUT DIFFERS", r.get("skip", "") or r.get("fail", ""), " ".join("%s %d/%d" % (f[0], f[2], f[3]) for f in r.get("fns", [])[:4]), flush=True)
        L.run(["bash", "-c", "rm -rf %s/b_%s/prof.*" % (L.TMP, p.sname)])
