#!/usr/bin/env python3
"""Compile Linux kernel C files with gpucc using the flags of a gcc reference build.

Kbuild records the exact command line of every object in <dir>/.<name>.o.cmd.
This script reads those, so each file gets its real -I / -D / -include flags and
its own KBUILD_MODNAME / KBUILD_BASENAME / KBUILD_MODFILE (a single flag set for
all files gives duplicate module-parameter names and a BUG in kernel/params.c).

gpucc takes many files per invocation but one flag set, so:
  * files are grouped by their flag set without the KBUILD_* defines (about 20
    groups for a 1,900-file kernel, one gpucc run each);
  * the per-file KBUILD_* defines go into a generated wrapper file
    (<work>/wrap/NNNN_<stem>.c) that defines them and includes the real source.

Output: <work>/obj/NNNN_<stem>.o, <work>/map.tsv (source, object, status),
<work>/logs/g<N>.log, and a summary on stdout.

usage: kcompile.py --ref <gcc-built kernel tree> --list <file with C paths>
                   --work <dir> [--gpucc <binary>] [--only <file with C paths>]
                   [--batch-size N] [--timeout S] [-- extra gpucc args]
"""
import argparse, collections, os, shlex, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def read_cmd(ref, c):
    d, b = os.path.split(c)
    path = os.path.join(ref, d, '.' + b[:-2] + '.o.cmd')
    try:
        line = open(path).readline()
    except OSError:
        return None
    line = line.split(':=', 1)[1].replace('\\#', '#').replace('$$', '$')
    a = shlex.split(line)
    if ';' in a:
        a = a[:a.index(';')]
    return a


def split_flags(a, c):
    """-> (group flags, per-file defines)"""
    flags, defs = [], []
    i = 1  # skip the compiler
    if len(a) > 1 and a[1].startswith('-std='):
        pass
    while i < len(a):
        x = a[i]
        nxt = a[i + 1] if i + 1 < len(a) else ''
        if x == '-o':
            i += 2
            continue
        if x in ('-c',) or x.startswith('-Wp,') or x == c or x.endswith('/' + c):
            i += 1
            continue
        if x.startswith('-W'):          # warnings do not change the object
            i += 1
            continue
        if x in ('-I', '-include', '-D', '-U', '-isystem'):
            x, i = x + nxt if x in ('-D', '-U') else x, i + (1 if x in ('-D', '-U') else 0)
            if x in ('-I', '-include', '-isystem'):
                flags += [x, nxt]
                i += 2
                continue
        if x.startswith('-D') and 'KBUILD_' in x:
            defs.append(x[2:])
        else:
            flags.append(x)
        i += 1
    return flags, defs


def main():
    argv = sys.argv[1:]
    extra = []
    if '--' in argv:
        k = argv.index('--')
        argv, extra = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', required=True)
    ap.add_argument('--list', required=True)
    ap.add_argument('--work', required=True)
    ap.add_argument('--gpucc', default=os.environ.get('GPUCC', 'build-hip/gpucc'))
    ap.add_argument('--only')
    ap.add_argument('--batch-size', type=int, default=100)
    ap.add_argument('--timeout', type=int, default=600)
    o = ap.parse_args(argv)

    ref = os.path.abspath(o.ref)
    work = os.path.abspath(o.work)
    gpucc = os.path.abspath(o.gpucc)
    files = [l.strip() for l in open(o.list) if l.strip()]
    only = None
    if o.only:
        only = set(l.strip() for l in open(o.only) if l.strip())
    for sub in ('wrap', 'obj', 'logs'):
        os.makedirs(os.path.join(work, sub), exist_ok=True)

    groups = collections.OrderedDict()
    rows = []            # (c, wrapper, obj)
    for idx, c in enumerate(files):
        stem = os.path.splitext(os.path.basename(c))[0]
        name = '%04d_%s' % (idx, stem)
        obj = os.path.join(work, 'obj', name + '.o')
        if only is not None and c not in only:
            continue
        a = read_cmd(ref, c)
        if a is None:
            rows.append((c, None, obj, 'no .cmd file in the reference tree'))
            continue
        flags, defs = split_flags(a, c)
        wrap = os.path.join(work, 'wrap', name + '.c')
        text = ''
        for d in defs:
            k, _, v = d.partition('=')
            text += '#define %s %s\n' % (k, v if v else '1')
        # relative path: gpucc does not resolve #include "/absolute/path"
        text += '#include "%s"\n' % os.path.relpath(os.path.join(ref, c), os.path.join(work, 'wrap'))
        try:
            same = open(wrap).read() == text
        except OSError:
            same = False
        if not same:
            open(wrap, 'w').write(text)
        groups.setdefault(tuple(flags), []).append(len(rows))
        rows.append((c, wrap, obj, None))
        if os.path.exists(obj):
            os.unlink(obj)

    t_all = time.time()
    status = {}
    gi = 0
    for flags, members in groups.items():
        lst = os.path.join(work, 'logs', 'g%d.list' % gi)
        log = os.path.join(work, 'logs', 'g%d.log' % gi)
        open(lst, 'w').write(''.join(rows[m][1] + '\n' for m in members))
        cmd = [gpucc, '--profile', '--batch-size', str(o.batch_size), '--outdir',
               os.path.join(work, 'obj')] + extra + list(flags) + ['@' + lst]
        open(os.path.join(work, 'logs', 'g%d.cmd' % gi), 'w').write(' '.join(shlex.quote(x) for x in cmd) + '\n')
        t0 = time.time()
        try:
            p = subprocess.run(cmd, cwd=ref, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=o.timeout)
            rc, out = p.returncode, p.stdout.decode('utf-8', 'replace')
        except subprocess.TimeoutExpired as e:
            rc, out = 124, (e.stdout or b'').decode('utf-8', 'replace') + '\n[kcompile] TIMEOUT\n'
        dt = time.time() - t0
        open(log, 'w').write(out)
        ok = 0
        for m in members:
            ob = rows[m][2]
            good = os.path.exists(ob) and os.path.getsize(ob) > 0
            ok += good
            status[m] = 'ok' if good else 'FAIL(g%d rc=%d)' % (gi, rc)
        print('g%-2d %4d files %4d ok  rc=%-3d %6.2f s' % (gi, len(members), ok, rc, dt), flush=True)
        gi += 1
    wall = time.time() - t_all
    # static branches: what Kbuild's object post-processing would do (see jumplabel_fix.py)
    import jumplabel_fix
    nfix = 0
    for m, (c, wrap, obj, err) in enumerate(rows):
        if status.get(m) == 'ok':
            r = jumplabel_fix.fix(obj)
            nfix += r[0] if r else 0
    if nfix:
        print('static branches: %d default-off jumps turned into NOPs' % nfix)

    nok = 0
    with open(os.path.join(work, 'map.tsv'), 'w') as f:
        for m, (c, wrap, obj, err) in enumerate(rows):
            st = err if err else status.get(m, '?')
            nok += st == 'ok'
            f.write('%s\t%s\t%s\n' % (c, obj, st))
    print('TOTAL %d files, %d ok, %d failed, %d groups, %.2f s wall' % (len(rows), nok, len(rows) - nok, gi, wall))
    for m, (c, wrap, obj, err) in enumerate(rows):
        st = err if err else status.get(m, '?')
        if st != 'ok':
            print('FAILED %s: %s' % (c, st))
    return 0


if __name__ == '__main__':
    sys.exit(main())
