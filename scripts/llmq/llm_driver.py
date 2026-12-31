#!/usr/bin/env python3
"""What gpucc runs for its -fllm-* options (docs/llm-flags.md). Not meant to be called by hand.

  llm_driver.py rewrite <gpucc> <dir or ''> <gpucc arguments...>
      Compile with the saved rewrites of <source>.gpucc-hints (next to the source, or in dir) applied.
      Reads files only: never contacts a model.
  llm_driver.py update <gpucc> <units.json> [unit names...]
      Ask the configured model for rewrites of functions that have none yet, verify them, and save
      the ones that pass. The only step that contacts a model.

The model is configured in ~/.config/gpucc/llm.conf (`key = value` lines; $GPUCC_LLM_CONF names
another file): endpoint, model, and optionally effort, temperature, top_p, min_p, max_tokens, prompt.
A GPUCC_LLM_<KEY> environment variable overrides the line. The API key, if the server wants one, is
read by llm_client.py from its own file and never passes through here.
"""
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
LLMRW = os.path.join(HERE, "..", "llmrw")
ROUNDS = 3


def die(msg):
    print("gpucc: error: " + msg, file=sys.stderr)
    sys.exit(1)


def config():
    path = os.environ.get("GPUCC_LLM_CONF", os.path.expanduser("~/.config/gpucc/llm.conf"))
    c = {}
    if os.path.exists(path):
        for n, line in enumerate(open(path), 1):
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            if "=" not in line:
                die("%s:%d: expected `key = value`" % (path, n))
            k, v = line.split("=", 1)
            c[k.strip().lower()] = v.strip()
    for k in ("endpoint", "model", "effort", "temperature", "top_p", "min_p", "max_tokens", "prompt"):
        v = os.environ.get("GPUCC_LLM_" + k.upper())
        if v:
            c[k] = v
    return c, path


def rewrite(gpucc, hints_dir, args):
    sys.path.insert(0, LLMRW)
    import llmrw
    reassoc = any(x in ("-fvectorize-fp-reassoc", "-ffast-math") for x in args) or os.environ.get("GPUCC_VECTOR_FP_REASSOC") == "1"
    d = tempfile.mkdtemp(prefix="gpucc-llm-")
    out, total, skip_next = [], 0, False
    try:
        for x in args:
            if skip_next or not (x.endswith(".c") and os.path.isfile(x)):
                skip_next = x in ("-o", "-I", "-isystem", "-include", "-imacros", "-D", "-l", "-L") and not skip_next
                out.append(x)
                continue
            side = os.path.basename(x) + ".gpucc-hints"
            cands = [os.path.join(hints_dir, side)] if hints_dir else [x + ".gpucc-hints"]
            h = next((c for c in cands if os.path.exists(c)), None)
            if h:
                text, applied, skipped = llmrw.apply_hints(x, h, reassoc=reassoc)
                for n, why in skipped:
                    print("gpucc: -fllm-rewrite: %s: %s not applied (%s)" % (x, n, why), file=sys.stderr)
                if applied:
                    sub = tempfile.mkdtemp(dir=d)       # two files of one name do not collide
                    p = os.path.join(sub, os.path.basename(x))
                    open(p, "w").write(text)
                    print("gpucc: -fllm-rewrite: %s: %s" % (x, ", ".join(applied)), file=sys.stderr)
                    out += ["-I", os.path.dirname(os.path.abspath(x)), p]
                    total += len(applied)
                    continue
            out.append(x)
        if not total:
            print("gpucc: note: -fllm-rewrite: no saved rewrite applies; compiling the sources as they are", file=sys.stderr)
        rc = subprocess.call([gpucc] + out)
        return rc if rc >= 0 else 128 - rc
    finally:
        shutil.rmtree(d, ignore_errors=True)


def update(gpucc, units, names):
    c, path = config()
    if not c.get("endpoint") or not c.get("model"):
        die("-fllm-update needs a model: put `endpoint = http://host:port/v1` and `model = name` in %s" % path)
    if not os.path.isfile(units):
        die("-fllm-update: no such file: %s (it describes how to build and test the program: scripts/llmrw/README.md)" % units)
    env = dict(os.environ, GPUCC=gpucc)
    for k, dflt in (("effort", "low"), ("temperature", "1.0"), ("top_p", "1.0"), ("min_p", "0.005"), ("max_tokens", "48000")):
        env["GPUCC_LLM_" + k.upper()] = c.get(k, dflt)
    if c.get("prompt"):
        env["GPUCC_LLMRW_PROMPT"] = c["prompt"]
    tool = [sys.executable, os.path.join(LLMRW, "llmrw.py")]

    def run(cmd, *more):
        rc = subprocess.call(tool + [cmd, units] + names + list(more), env=env)
        if rc:
            die("-fllm-update: `%s` failed (status %d); rewrites saved so far are kept" % (cmd, rc))
    run("inventory")
    run("prompts")
    base = os.path.dirname(os.path.abspath(units))

    def replies():
        return sum(f.endswith(".txt") for d, _, fs in os.walk(base) if os.path.basename(d) == "replies" for f in fs)
    for _ in range(ROUNDS):     # a rejected reply leaves a retry prompt with the reason
        n = replies()
        run("ask", "--endpoint", c["endpoint"], "--model", c["model"])
        if replies() == n:
            break               # nothing left to ask, so nothing new to check
        run("check")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 4 or sys.argv[1] not in ("rewrite", "update"):
        die("llm_driver.py is run by gpucc -fllm-rewrite / -fllm-update")
    if sys.argv[1] == "rewrite":
        sys.exit(rewrite(sys.argv[2], sys.argv[3], sys.argv[4:]))
    sys.exit(update(sys.argv[2], sys.argv[3], sys.argv[4:]))
