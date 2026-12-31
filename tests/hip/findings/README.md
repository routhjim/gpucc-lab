# Open gpucc defects with a reduced case

One small C file per defect; the first comment line says what kind it is (wrong code, build
failure, missing feature) and where it was found. None of these is in the regression gate: each
one still fails. A case that gets fixed moves to `tests/hip/correct/` (output compared with gcc),
`tests/hip/correct/errors/` (must be refused with a message) or `tests/hip/obj/` (checks on the
object file, `tests/hip/objchecks.sh`).

| file | defect |
|---|---|
| `builtin_assume_aligned.c` | `__builtin_assume_aligned` missing (clear error) |
| `builtin_isfinite.c` | `__builtin_isfinite` / `isnan` / `isinf_sign` missing (clear error) |
| `line_macro_arg_continuation.c` | `__LINE__` one too small after a backslash-newline inside a string that is a macro argument |
| `string_backslash_continuation.c` | `"...\\<newline>..."`: the newline stays in the string |

History: `docs/suites-amd.md` sections 7 to 9.
