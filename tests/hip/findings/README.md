# Open gpucc defects with a reduced case

One small C file per defect; the first comment line says what kind it is (wrong code, build
failure, missing feature) and where it was found. None of these is in the regression gate: each
one still fails. A case that gets fixed moves to `tests/hip/correct/` (output compared with gcc),
`tests/hip/correct/errors/` (must be refused with a message) or `tests/hip/obj/` (checks on the
object file, `tests/hip/objchecks.sh`).

| file | defect |
|---|---|
| `line_macro_arg_continuation.c` | `__LINE__` one too small after a backslash-newline inside a string that is a macro argument |
| `float_literal_rounding.c` | decimal floating constants one unit in the last place off; the smallest normal double reads as 0 |
| `string_backslash_continuation.c` | `"...\\<newline>..."`: the newline stays in the string |

History: `docs/suites-amd.md` sections 7 to 9.
