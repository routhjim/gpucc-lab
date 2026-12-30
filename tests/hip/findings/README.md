# Open gpucc defects found by `scripts/suites/speclike.py` (xz, x264, Olden)

One small C file per defect; the first comment line says what kind it is (wrong code, build
failure, missing feature) and where it was found. None of these is in the regression gate: each
one still fails. `docs/suites-amd.md` section 8 has the list with context.

The wrong-code bug that was fixed on this branch (`if (a) x; else if (1) return;` dropped the
code after the chain) is `tests/hip/correct/else_if_const_chain.c` and is part of the gate.
