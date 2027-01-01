#!/usr/bin/env python3
"""Invalid programs, each next to its valid twin (cases*.txt): the first must be refused with the right line, the second taken.

    run.py <gpucc | chk> [--steps N] [--work dir] [--gcc]      (--gcc: does gcc agree with the list?)

A case:  `= name | word of the message | line` , the invalid program, `-`, the valid one. `old:` in front of the name: both are valid with -std=gnu89,
where the first is refused without it.
"""
import glob, os, re, subprocess, sys, tempfile

here = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[1:]
tool = os.path.abspath(args[0])
steps = int(args[args.index("--steps") + 1]) if "--steps" in args else 9
work = args[args.index("--work") + 1] if "--work" in args else tempfile.mkdtemp(prefix="check-")
os.makedirs(work, exist_ok=True)
env = dict(os.environ, GPUCC_CHECK=str(steps))
bare = os.path.basename(tool) != "gpucc"
cases = []
for f in sorted(glob.glob(here + "/cases*.txt")):
    if int(re.search(r"(\d+)", os.path.basename(f)).group(1)) > steps:
        continue
    for part in re.split(r"(?m)^= ", open(f).read())[1:]:
        head, text = part.split("\n", 1)
        bad, good = re.split(r"(?m)^-\n", text)
        name, word, line = [x.strip() for x in head.split("|")]
        old = name.startswith("old:")
        cases.append((name[4:].strip() if old else name, word, int(line), bad, good, old))
fail = 0


def run(files, flags):
    if "--gcc" in args:
        out = {}
        for f in files:
            r = subprocess.run(["gcc", "-w", "-fsyntax-only"] + (flags or ["-std=gnu17"]) + [f], capture_output=True, text=True, cwd=work)
            m = re.search(re.escape(f) + r":(\d+):\d+: error: (.*)", r.stderr)
            if r.returncode:
                out[f] = (int(m.group(1)) if m else 0, m.group(2) if m else r.stderr)
        return out
    if bare:
        cmd = [tool, "-s", str(steps)] + (["-old"] if flags else []) + files
    else:
        cmd = [tool, "-c", "--outdir", "."] + flags + files
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=work, env=env)
    out = {}
    for l in (r.stdout + r.stderr).split("\n"):
        m = re.match(r"(?:gpucc: error: )?(\S+?\.c):(\d+): (?:error: )?(.*)", l)
        if m:
            out.setdefault(os.path.basename(m.group(1)), (int(m.group(2)), m.group(3)))
    if (r.returncode != 0) != bool(out):
        print("exit status", r.returncode, "with", len(out), "refused files:", (r.stdout + r.stderr)[-500:])
        global fail
        fail += 1
    return out


for f in glob.glob(work + "/*.[co]"):
    os.unlink(f)
for i, c in enumerate(cases):
    open("%s/b%03d.c" % (work, i), "w").write(c[3])
    open("%s/g%03d.c" % (work, i), "w").write(c[4])
n = range(len(cases))
bad = run(["b%03d.c" % i for i in n], [])
good = run(["g%03d.c" % i for i in n], [])
olds = run([x + "%03d.c" % i for i in n if cases[i][5] for x in "bg"], ["-std=gnu89"]) if any(c[5] for c in cases) else {}
if not bare and "--gcc" not in args:       # a refused file must not disturb its neighbours in the same invocation
    syms = lambda f: subprocess.run(["nm", work + "/" + f], capture_output=True, text=True).stdout
    alone = {i: syms("g%03d.o" % i) for i in n}
    run([x + "%03d.c" % i for i in n for x in "gb"], [])
    for i in n:
        if syms("g%03d.o" % i) != alone[i]:
            fail += 1
            print("FAIL %s: the valid twin has another object when the invalid one is compiled beside it" % cases[i][0])
for i, (name, word, line, _, _, old) in enumerate(cases):
    b, g = bad.get("b%03d.c" % i), good.get("g%03d.c" % i)
    why = None
    if not b:
        why = "taken"
    elif "--gcc" not in args and (b[0] != line or word not in b[1]):
        why = "refused with %d: %s" % b
    elif g:
        why = "its valid twin is refused: %d: %s" % g
    elif old and ("b%03d.c" % i in olds or "g%03d.c" % i in olds):
        why = "refused with -std=gnu89"
    elif not bare and "--gcc" not in args and (os.path.exists("%s/b%03d.o" % (work, i)) or not os.path.exists("%s/g%03d.o" % (work, i))):
        why = "an object too many or too few"
    if why:
        fail += 1
        print("FAIL %s: %s" % (name, why))
print("%d invalid programs, %d failures" % (len(cases), fail))
sys.exit(fail != 0)
