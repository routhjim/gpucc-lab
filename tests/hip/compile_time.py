#!/usr/bin/env python3
"""What small pointers cost in compile time: tests/hip/compile_time.py [gpucc] [rounds]
1. The analysis alone, in CPU time per MB of preprocessed text, on a generated program of about 3 MB with many structures, calls and
   functions. CPU time hardly depends on what else the machine does, so this one has a limit: LIMIT ms per MB.
2. If the benchmark sources are there: Lua and SQLite with its shell, compiled and linked with and without, taking turns; the fastest of
   each. The goal is at most 0.05 s more; on a busy machine single figures jump, so only twice that fails."""
import contextlib, fcntl, glob, os, re, subprocess, sys, tempfile, time
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
G = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "build-hip/gpucc"); N = int(sys.argv[2]) if len(sys.argv) > 2 else 7
LIMIT = float(os.environ.get("PTR32_MS_PER_MB", "110")); bad = 0

@contextlib.contextmanager
def gpu():
    """The turn on the GPU (tests/hip/grun.sh) is taken here for a whole pair, so that no compile is timed while it waits for others."""
    L = os.environ.get("GPUCC_GPU_LOCK") or os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "gpucc-gpu.lock")
    if L == "none": yield dict(os.environ); return
    os.makedirs(os.path.dirname(L), exist_ok=True)
    with open(L, "a") as f: fcntl.flock(f, fcntl.LOCK_EX); yield {k: v for k, v in os.environ.items() if k != "GPUCC_GPU_LOCK"}

def program():
    o = ["#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\nstatic long used; void *get(size_t n) { void *p = malloc(n); if (!p) exit(1); used += n; return p; }\n"
         "typedef int (*Cmp)(const void *, const void *); typedef void *(*Al)(void *, size_t); static void *al(void *p, size_t n) { return realloc(p, n); } static Al alp = al;\n"]
    for i in range(300):
        o.append(f"struct T{i} {{ struct T{i} *next, *other; struct T{(i * 7 + 1) % 300} *to; void *data; const char *name; int key; long v[{i % 5 + 1}]; union {{ struct T{i} *p; double d; }} u; }};\n")
    for k in range(4200):
        i = k * 13 % 300; j = (i * 7 + 1) % 300; T = f"struct T{i}"
        o.append(f"{T} *f{k}({T} *a, struct T{j} *b, void *x, int n) {{\n  {T} *p = get(sizeof *p), **w = &a, *q; int i, s = n;\n  p->next = a; p->to = b; p->data = x; p->name = \"n{k}\"; p->key = n * {k % 97} + 1; p->v[0] = (long)sizeof({T});\n"
                 f"  for (q = a; q; q = q->next) {{ if (q->key > s && q->other) s += q->other->key * 3; else if (q->to) s ^= (int)q->to->v[0]; q->u.p = p; }}\n"
                 f"  for (i = 0; i < n; i++) {{ if (!*w) break; if ((*w)->key == i) {{ {T} *t = *w; *w = t->next; t->data = x; free(t); }} else w = &(*w)->next; }}\n"
                 f"  switch (s & 7) {{ case 1: p->other = a; break; case 2: case 3: p->other = p; s++; break; default: if (strcmp(p->name, \"x\") > 0) s--; }}\n"
                 f"  {{ void *m = alp(0, sizeof({T}) * 4); {T} *e = m; memset(e, 0, 4 * sizeof *e); e[1].next = p; e[2].other = e + 1; p->data = m; }}\n  return s > 3 ? p : {f'f{k - 300}(p, b, x, n - 1)' if k >= 300 else 'p'};\n}}\n")
    o.append("int main(void) { struct T0 *l = 0; int i; for (i = 0; i < 9; i++) l = f0(l, 0, 0, i); printf(\"%d\\n\", l->key); return 0; }\n")
    return "".join(o)

with tempfile.TemporaryDirectory() as W:
    open(W + "/a.c", "w").write(program()); best = None
    for _ in range(3):
        p = subprocess.run([os.path.join(ROOT, "tests/hip/grun.sh"), "120", G, "-fptr32", "-fno-vectorize", "-fno-gpu-offload", W + "/a.c", "-o", W + "/a"], capture_output=True, text=True, errors="replace", env={**os.environ, "GPUCC_TRACE": "1"})
        m = re.search(r"\[TRACE\] ptr32: ([\d.]+) ms of CPU time for ([\d.]+) MB", p.stderr)
        if m: x = float(m.group(1)) / float(m.group(2)); best = min(best or x, x); mb = m.group(2)
    if best is None: print("FAIL  small pointers: no time for the analysis\n", p.stderr[-400:]); bad = 1
    else: print(f"{'ok  ' if best <= LIMIT else 'FAIL'}  small pointers: analysis {best:.0f} ms of CPU time per MB ({mb} MB; limit {LIMIT:.0f})"); bad |= best > LIMIT
    B = os.path.join(ROOT, "benchmarks"); S = B + "/sqlite-amalgamation-3470200"; P = {}
    L = [f for f in sorted(glob.glob(B + "/lua-5.4.7/src/*.c")) if not f.endswith("/luac.c")]
    if L: P["Lua"] = ["-DLUA_USE_POSIX", *L]
    if os.path.exists(S + "/shell.c"): P["SQLite and its shell"] = ["-DSQLITE_THREADSAFE=1", "-DSQLITE_OMIT_LOAD_EXTENSION", "-D_GNU_SOURCE", "-I" + S, S + "/sqlite3.c", S + "/shell.c"]
    for n, a in P.items():
        t = {"-fno-ptr32": [], "-fptr32": []}
        for _ in range(N):
            with gpu() as env:
                for o in t:
                    b = time.time(); r = subprocess.run([G, o, *a, "-lm", "-o", W + "/x"], capture_output=True, env=env, timeout=120); t[o].append(time.time() - b)
                    if r.returncode: print("FAIL ", n, "does not compile with", o); bad = 1
        x, y = min(t["-fno-ptr32"]), min(t["-fptr32"]); late = y - x > .1
        print(f"{'FAIL' if late else 'ok  '}  small pointers: {n} compiled and linked in {y:.3f} s, {y - x:+.3f} against -fno-ptr32 (goal +0.050{'' if y - x <= .05 else ', MISSED'})"); bad |= late
sys.exit(bad)
