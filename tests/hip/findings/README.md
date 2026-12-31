# Open gpucc defects found by `scripts/suites/speclike.py` (xz, x264, Olden)

One small C file per defect; the first comment line says what kind it is (wrong code, build
failure, missing feature) and where it was found. None of these is in the regression gate: each
one still fails. `docs/suites-amd.md` section 8 has the list with context.

The wrong-code bug that was fixed on this branch (`if (a) x; else if (1) return;` dropped the
code after the chain) is `tests/hip/correct/else_if_const_chain.c` and is part of the gate.

Found later (by the in-line math work): `float_literal_rounding.c`, decimal floating constants that
are one unit in the last place off, and the smallest normal double read as 0. The two missing-builtin
cases (`__builtin_assume_aligned`, `__builtin_isfinite` and friends) are fixed and now part of the
gate as `tests/hip/correct/builtin_assume_aligned.c` and `builtin_isfinite.c`.
