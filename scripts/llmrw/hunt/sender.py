#!/usr/bin/env python3
"""Keeps the model busy: sends the prompts of a queue one after another; checking the answers is somebody else's job.
    sender.py QUEUE      QUEUE/todo/<order>.<program>.<function>.<attempt>.txt, in the order of their names
Answers go to QUEUE/replies/ under the same name. One request at a time and only under ~/.cache/gpucc-llm.lock, which is given back
between requests. Waits while MAX_OPEN answers are unchecked (a file QUEUE/checked/<name> marks a checked one), and for five minutes
when a request fails or is written at under MIN_RATE tokens a second: the server has other work then. QUEUE/stop ends it.
One line per request in QUEUE/log.jsonl. The settings come from the same file as for bask; the key is only read through llm_client."""
import fcntl, json, os, sys, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "llmq")); import llm_client
MIN_RATE, MAX_OPEN = 150.0, 300        # (undisturbed: 175 to 190 tokens a second)
Q = os.path.abspath(sys.argv[1]); D = lambda *a: os.path.join(Q, *a)
for d in ("todo", "sent", "replies", "checked"): os.makedirs(D(d), exist_ok=True)
conf = {}
for l in open(os.path.expanduser("~/.config/gpucc/llm.conf")):
    l = l.split("#")[0]
    if "=" in l: k, v = l.split("=", 1); conf[k.strip()] = v.strip()


def ask(prompt):
    """(answer, tokens, prompt tokens, seconds until the first token, seconds of writing, finish reason). Streamed, so that the time the server
    takes to read the prompt does not count as slow writing."""
    body = dict(model=conf["model"], stream=True, stream_options=dict(include_usage=True), max_tokens=int(conf.get("max_tokens", 48000)),
                messages=[dict(role="system", content=open(os.path.join(HERE, "..", "system-branchy.txt")).read()), dict(role="user", content=prompt)])
    for k, n in (("temperature", "temperature"), ("top_p", "top_p"), ("min_p", "min_p")):
        if k in conf: body[n] = float(conf[k])
    if "effort" in conf: body["reasoning_effort"] = conf["effort"]
    h = {"Content-Type": "application/json"}; key = llm_client._key()
    if key: h["Authorization"] = "Bearer " + key
    t0 = time.time(); first = None; text, usage, fin = [], {}, None
    with urllib.request.urlopen(urllib.request.Request(conf["endpoint"].rstrip("/") + "/chat/completions", json.dumps(body).encode(), h), timeout=900) as f:
        for l in f:
            l = l.decode("utf-8", "replace").strip()
            if not l.startswith("data:") or l[5:].strip() == "[DONE]": continue
            d = json.loads(l[5:]); usage = d.get("usage") or usage
            for c in d.get("choices") or []:
                x = c.get("delta") or {}; fin = c.get("finish_reason") or fin
                if first is None and (x.get("content") or x.get("reasoning_content") or x.get("reasoning")): first = time.time()
                if x.get("content"): text.append(x["content"])
    now = time.time(); first = first or now
    return "".join(text), usage.get("completion_tokens") or 0, usage.get("prompt_tokens"), first - t0, now - first, fin


lock = open(os.path.expanduser("~/.cache/gpucc-llm.lock"), "a")
pause = 0
while not os.path.exists(D("stop")):
    todo = sorted(f for f in os.listdir(D("todo")) if f.endswith(".txt")); open_ = len(set(f for f in os.listdir(D("replies")) if f.endswith(".txt")) - set(os.listdir(D("checked"))))
    if not todo or open_ >= MAX_OPEN: time.sleep(5); continue
    f = todo[0]; rec = dict(name=f)
    fcntl.flock(lock, fcntl.LOCK_EX); t0 = time.time()
    try:
        text, n, pn, wait, write, fin = ask(open(D("todo", f)).read())
        rec.update(tokens=n, rate=round(n / max(write, 0.1)), prompt_tokens=pn, first=round(wait, 1), finish=fin)
        if fin == "length" or not text.strip(): raise RuntimeError("no complete answer (finish: %s)" % fin)
        open(D("replies", f), "w").write(text); os.rename(D("todo", f), D("sent", f))
        if n > 500 and n / max(write, 0.1) < MIN_RATE: pause = 300
    except Exception as x:
        rec.update(error=type(x).__name__ + ": " + str(x).replace(conf["endpoint"], "<endpoint>")[:160]); pause = 300
        rec["fails"] = k = sum(1 for l in open(D("log.jsonl")) if json.loads(l).get("name") == f and "error" in json.loads(l)) + 1 if os.path.exists(D("log.jsonl")) else 1
        if k >= 3: os.rename(D("todo", f), D("sent", f))       # (this one cannot be answered)
    fcntl.flock(lock, fcntl.LOCK_UN)
    rec.update(done=time.strftime("%m-%d %H:%M:%S"), seconds=round(time.time() - t0), pause=pause); open(D("log.jsonl"), "a").write(json.dumps(rec) + "\n")
    time.sleep(pause or 1); pause = 0
