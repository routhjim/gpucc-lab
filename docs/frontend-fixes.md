# Wrong code from the front end, found by random programs and the LLVM test-suite

Every one of these was in the first commit of the compiler (15c7fcf); none came with the AMD port or an optimisation.
They do not depend on `GPUCC_OPT2`. Tests: `tests/hip/constswitch.c`, `frontexpr.c`, `gen_limits.py`, `fuzz_front.py`, all in the gate;
`scripts/suites/multisource.py` for whole programs.

| # | what was wrong | source that hits it |
|---|---|---|
| 1 | in a `switch` on a constant, a `break` or `return` under an `if` ended the chosen case: the cases it falls into were left out | `switch (sizeof(x))`, `switch` on a constant argument of an inlined function, with a fall-through |
| 2 | the same path: case labels inside blocks, declarations at the top of the body, labels in cases not chosen | Duff's device and generated code |
| 3 | case values were not converted to the type of the controlling expression | `unsigned u; switch (u) { case -1:` and `int i; case 0xffffffff:` |
| 4 | `if (0) { ... case 1: ... }` inside a live switch was dropped with its label | macros |
| 5 | full tables: from the 1025th case or `break`, the 513th `continue`, `return` or label on, jumps were lost; `case a ... b` was cut to 257 values | generated parsers and tables, long ranges |
| 6 | `alloca` and variable-length arrays while the expression around them had pushed values: `p[i] = alloca(n)` stored through garbage | oggenc |
| 7 | `'\377'` was 255, not -1 (also `'\x80'`, `'é'`); `L'\x263a'` lost its upper byte | character tables, `c == '\377'` |
| 8 | `c ? a : b` with a constant `c` had the type of the chosen arm, not the common type | `(1 ? -1 : 0u) / 2`, min / max macros with constants |
| 9 | an unsigned bit-field narrower than `int` was `unsigned` in expressions, not `int` | `s.f - 5 < 0`, `-s.f`, `(long)(s.f - 1)` |
| 10 | `a op ((k) \|\| x)` with a known `k` gave `k` instead of 1 | flags tested as constants |
| 11 | `typeof(a + b)`, `_Generic(a + b, ...)` and `sizeof` of a conditional took the type of the first operand | type-generic macros |
| 12 | constant conditions were computed in 64 bits with one signedness: `-1L < 1u` was false, `0xffffffff + 1 == 0` was false | limits and overflow checks on literals |

Where the code generator's tables run full now: jumps are chained through an earlier jump to the same place, a full case table emits a part of the
dispatch, and anything else is an error ("a function is too large to compile"), never wrong code.

Known differences from gcc that stay:

- Bit-fields wider than `int` are computed in their declared type, as clang does; gcc computes in the width of the field
  (`(long)(s.u37 \| s.s20)`). The standard leaves both open. The random programs read such fields through a cast.
- A function called without a declaration returns `int`, also when it is `malloc` or `strchr`: on a 64-bit machine the pointer is cut.
  gcc knows its built-in functions, and rejects such code since version 14. There is no warning yet (gawk of MallocBench).
- `#if '\377' < 0` in the preprocessor still sees 255.
- Refused with an error or at link time: `T a[n][m]`, `_Complex`, `long double` arguments, a definition without a return type in the old style
  (`f(d) T d; { }`), functions that outgrow the IR buffer (rdopt.c of lencod).
