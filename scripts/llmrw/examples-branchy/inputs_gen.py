"""Generated input files for the branchy-rewrite experiment (too large or too dull to store)."""
import hashlib, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _rnd(tag, n):
    out = bytearray()
    i = 0
    while len(out) < n:
        out += hashlib.sha256(b"%s-%d" % (tag, i)).digest()
        i += 1
    return bytes(out[:n])


def sqlite(d):
    """The insert-and-aggregate script of scripts/bench_runtime_hip.py, and a second one with indices, joins and updates."""
    with open(os.path.join(d, "sqlite_bench.sql"), "w") as f:
        f.write("CREATE TABLE t(id INTEGER PRIMARY KEY, k INTEGER, v TEXT);\nBEGIN;\n")
        f.write("".join("INSERT INTO t VALUES(%d,%d,'row_%d');\n" % (i, (i * 37) % 1000, i) for i in range(300000)))
        f.write("COMMIT;\nSELECT COUNT(*), SUM(k), AVG(k) FROM t WHERE k > 250;\n"
                "SELECT k, COUNT(*) FROM t GROUP BY k ORDER BY COUNT(*) DESC LIMIT 5;\n")
    with open(os.path.join(d, "sqlite_join.sql"), "w") as f:
        f.write("CREATE TABLE a(id INTEGER PRIMARY KEY, g INTEGER, name TEXT, x REAL);\nCREATE TABLE b(id INTEGER PRIMARY KEY, aid INTEGER, tag TEXT);\nBEGIN;\n")
        f.write("".join("INSERT INTO a VALUES(%d,%d,'n%05d',%r);\n" % (i, (i * 131) % 257, (i * 7919) % 20000, ((i * 37) % 1000) / 7.0) for i in range(20000)))
        f.write("".join("INSERT INTO b VALUES(%d,%d,'%s');\n" % (i, (i * 17) % 23000, "tag%d" % (i % 13)) for i in range(40000)))
        f.write("COMMIT;\nCREATE INDEX ba ON b(aid);\nCREATE INDEX an ON a(name);\n"
                "SELECT a.g, count(*), sum(a.x), min(b.tag), max(a.name) FROM a JOIN b ON b.aid = a.id WHERE a.name BETWEEN 'n05000' AND 'n15000' GROUP BY a.g ORDER BY 2 DESC, 1 LIMIT 12;\n"
                "SELECT count(*) FROM a LEFT JOIN b ON b.aid = a.id WHERE b.id IS NULL;\n"
                "UPDATE a SET x = x * 1.5 + g WHERE id % 3 = 0;\nDELETE FROM b WHERE tag = 'tag7' OR aid > 21000;\n"
                "SELECT round(sum(x), 3), count(*) FROM a; SELECT count(*), count(DISTINCT aid), group_concat(DISTINCT tag) FROM b;\n"
                "SELECT name, x FROM a WHERE name LIKE 'n1%7' ORDER BY x DESC, name LIMIT 8;\n"
                "SELECT tag, avg(length(name)), sum(x > 50) FROM a, b WHERE a.id = b.aid GROUP BY tag ORDER BY tag;\n"
                "SELECT g, x, rank() OVER (PARTITION BY g ORDER BY x DESC) r FROM a WHERE id < 600 ORDER BY g, r LIMIT 15;\n")


def xz(d):
    sys.path.insert(0, os.path.join(HERE, "..", "..", "suites"))
    import speclike
    speclike.gen_xz_input(os.path.join(d, "xz_bench.bin"))
    open(os.path.join(d, "xz_empty.bin"), "wb").close()
    open(os.path.join(d, "xz_one.bin"), "wb").write(b"x")
    open(os.path.join(d, "xz_random.bin"), "wb").write(_rnd(b"xzr", 1 << 20))
    words = [w for w in _rnd(b"xzw", 4000).hex().encode().split(b"7") if w][:400]
    idx = _rnd(b"xzt", 1 << 19)
    open(os.path.join(d, "xz_text.bin"), "wb").write(b" ".join(words[(idx[i] * (idx[i + 1] if idx[i] & 1 else 1)) % len(words)] for i in range(0, len(idx) - 1, 2)))
    open(os.path.join(d, "xz_runs.bin"), "wb").write(b"".join(bytes([idx[i]]) * (idx[i + 1] * 37 % 5000) for i in range(0, 3000, 2)) + b"\0" * 700000)


def x264(d):
    sys.path.insert(0, os.path.join(HERE, "..", "..", "suites"))
    import speclike
    speclike.gen_clip(os.path.join(d, "clip-640x360.yuv"))
    speclike.gen_clip(os.path.join(d, "clip-320x176.yuv"), 320, 176, 24)
    # noise, a still frame repeated, and a tiny picture
    open(os.path.join(d, "noise-176x144.yuv"), "wb").write(_rnd(b"noise", 176 * 144 * 3 // 2 * 6))
    still = _rnd(b"still", 160 * 96 * 3 // 2)
    open(os.path.join(d, "still-160x96.yuv"), "wb").write(still * 8)
    open(os.path.join(d, "tiny-32x32.yuv"), "wb").write(bytes((x * 7 + y * 3 + f * 11) & 255 for f in range(3) for p in range(1) for y in range(48) for x in range(32)))
