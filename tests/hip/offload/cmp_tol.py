#!/usr/bin/env python3
"""Compare two text files word by word: numbers must agree within a relative tolerance, everything
else exactly.  cmp_tol.py <file a> <file b> <tolerance>   (difference measured as |a-b| / (|b|+1))
Prints the largest difference found; exit status 1 when the files do not agree."""
import sys

def main():
    a, b, tol = open(sys.argv[1]).read().split(), open(sys.argv[2]).read().split(), float(sys.argv[3])
    if len(a) != len(b):
        print(f"different word counts: {len(a)} vs {len(b)}"); return 1
    worst, n = 0.0, 0
    for x, y in zip(a, b):
        if x == y: continue
        try: fx, fy = float(x), float(y)
        except ValueError:
            print(f"text differs: {x!r} vs {y!r}"); return 1
        d = abs(fx - fy) / (abs(fy) + 1.0)
        if not d <= tol:
            print(f"number differs: {x} vs {y} (relative {d:.3e}, tolerance {tol:g})"); return 1
        worst = max(worst, d); n += 1
    print(f"agree: {len(a)} words, {n} numbers not identical, largest relative difference {worst:.3e}")
    return 0

sys.exit(main())
