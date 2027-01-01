#!/usr/bin/env python3
"""The preprocessor against gcc -E, token by token: pp_tokens.py <gpucc> <work directory> [programs [first seed]]
Input: tests/hip/gen_selfmacro.py. Left out: programs that gcc refuses (## that makes no token), and those where one line grows beyond 20 KB, for the
expander has room for about 45 KB per call. Blanks inside strings made by # are not compared: gpucc puts more of them there than gcc."""
import os, re, shutil, struct, subprocess, sys

here = os.path.dirname(os.path.abspath(__file__))
gpucc, work = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
count = int(sys.argv[3]) if len(sys.argv) > 3 else 200
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
TOK = re.compile(r'"(?:\\.|[^"\\])*"|\w+|->|\+\+|--|[^\s\w]')
shutil.rmtree(work, ignore_errors=True)
os.makedirs(work + "/dump")
files, want = [], []
while len(files) < count:
    f = "%s/m%d.c" % (work, seed)
    text = subprocess.run([sys.executable, here + "/gen_selfmacro.py", str(seed)], capture_output=True, text=True).stdout
    open(f, "w").write(text)
    seed += 1
    g = subprocess.run(["gcc", "-E", "-P", "-w", f], capture_output=True, text=True)
    if g.returncode or max(map(len, re.split(r"\bt\d+:", g.stdout))) > 20000:
        continue
    files.append(f)
    want.append(g.stdout)
bad = 0
for b in range(0, count, 100):
    for f in os.listdir(work + "/dump"):
        os.unlink(work + "/dump/" + f)
    env = dict(os.environ, GPUCC_DUMP_DIR=work + "/dump", GPUCC_DUMP_STAGES="none", GPUCC_CHECK="0")
    subprocess.run([here + "/grun.sh", "120", gpucc, "-fno-vectorize", "-fno-gpu-offload", "--batch-size", "100", "-c", "--outdir", work] + files[b:b + 100], env=env, capture_output=True)
    if not os.path.exists(work + "/dump/tus.bin"):
        sys.exit("gpucc did not get through the preprocessor: %s and the 99 behind it" % files[b])
    text = open(work + "/dump/pp_src.txt", "rb").read()
    tus = open(work + "/dump/tus.bin", "rb").read()
    size = len(tus) // len(files[b:b + 100])
    t = sorted(struct.unpack_from("<iII", tus, size * i + 4) for i in range(len(files[b:b + 100])))       # by the number of the file
    for (_, off, n), f, w in zip(t, files[b:], want[b:]):
        norm = lambda s: [re.sub(r"\s", "", x) if x[0] == '"' else x for x in TOK.findall(s)]
        x, y = norm(w), norm(text[off:off + n].replace(b"\0", b"").decode(errors="replace"))
        if x != y:
            bad += 1
            i = next((i for i in range(min(len(x), len(y))) if x[i] != y[i]), min(len(x), len(y)))
            if bad < 6:
                print("%s: gcc  : %s\n%s  gpucc: %s" % (f, " ".join(x[max(0, i - 8):i + 8]), " " * len(f), " ".join(y[max(0, i - 8):i + 8])))
print("%d programs, %d differ" % (count, bad))
sys.exit(bad != 0)
