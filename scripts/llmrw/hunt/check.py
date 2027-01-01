#!/usr/bin/env python3
"""Checks and times the answers that sender.py collects:  check.py PROGRAMS.json QUEUE [--once]
Each answer: applied, built with gcc -O1, gpucc, sanitizers and gcc -O3, outputs compared on every input, cycles in pairs (branchy.check_reply).
One line per answer in QUEUE/results.jsonl: result, change of cycles with gpucc and with gcc -O3, the model's own note."""
import json, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import llmrw as L, branchy as B; B.L = L
units, Q = sys.argv[1:3]; base = {}; os.makedirs(Q + "/checked", exist_ok=True)
while True:
    new = sorted(f for f in os.listdir(Q + "/replies") if f.endswith(".txt") and not os.path.exists(Q + "/checked/" + f)) if os.path.isdir(Q + "/replies") else []
    for f in new:
        _, prog, fn, att, _ = f.split("."); t0 = time.time(); info = {}; note = ""
        try:
            p = B.load_programs(units, [prog])[0]; r = L.parse_reply(open(Q + "/replies/" + f).read()); note = " ".join(r.notes)
            if r.verdict == "none": res, chk, msg = "none", "", ""
            else:
                if prog not in base: base = {prog: B.Baseline(p)}
                src = None
                for t in p.tus:                                  # the file that defines it
                    try:
                        if B.plain_function(p, p.tus.index(t), fn)[1]: src = t["src"]; break
                    except Exception: continue
                tg = dict(file=src or "", fn=fn); p.targets = [tg]; res, chk, msg = B.check_reply(p, tg, r, base[prog], info)
        except ValueError as x: res, chk, msg = "rejected", "parse", str(x)
        except (Exception, SystemExit) as x: res, chk, msg = "error", type(x).__name__, str(x)
        m = info.get("m"); d = lambda s: round(100.0 * (m["new" + s]["cycles"] / m["old" + s]["cycles"] - 1), 1) if m else None
        rec = dict(name=f, program=prog, fn=fn, result=res, check=chk, gpucc=d(""), gcc3=d("3"), instr=round(100.0 * (m["new"]["instr"] / m["old"]["instr"] - 1), 1) if m else None, kinds=getattr(r, "kinds", []) if "r" in dir() else [],
                   note=note[:300], msg=B.scrub(msg)[:400], seconds=round(time.time() - t0), at=time.strftime("%m-%d %H:%M"))
        open(Q + "/results.jsonl", "a").write(json.dumps(rec) + "\n"); open(Q + "/checked/" + f, "w").write(res + "\n")
        if res == "accepted" and os.environ.get("NEMO_ACCEPTED"):
            open(os.environ["NEMO_ACCEPTED"], "a").write("- %s `%s` `%s`: gpucc %+.1f%% cycles, %+.1f%% instructions; gcc -O3 %+.1f%% on the same rewrite. %s (%s)\n" % (rec["at"], prog, fn, rec["gpucc"], rec["instr"], rec["gcc3"], " ".join(note.split())[:260], f))
        print(rec["at"], prog, fn, res, chk, "gpucc %s%% gcc %s%%" % (rec["gpucc"], rec["gcc3"]), rec["msg"][:120].replace("\n", " "), flush=True)
    if "--once" in sys.argv or os.path.exists(Q + "/stop"): break
    time.sleep(10)
