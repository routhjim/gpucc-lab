# Atomic operations

`__sync_*`, `__atomic_*`, C11's `_Atomic` and `<stdatomic.h>`, for objects of 1, 2, 4 and 8 bytes: integers, `_Bool`, enumerations, pointers, `_Float16`, `float`, `double`. Anything else (structures as `_Atomic`,
16 bytes, `long double`, bit-fields) is refused with an error; gcc would call `libatomic`. The generic `__atomic_load(p, r, o)` and its relatives also take structures of 1, 2, 4 or 8 bytes.

Until 2027-01-01 `<stdatomic.h>` defined `_Atomic` away and `atomic_fetch_add` was a plain `+=`: wrong without a word in a program with threads.

## Code

| operation | code |
|---|---|
| load, every order | a plain load (x86 keeps it in front of later loads and stores) |
| store, relaxed or release | a plain store |
| store, sequentially consistent, `x = v` | `xchg` |
| exchange, `__sync_lock_test_and_set`, `test_and_set` | `xchg` |
| add and subtract, `++`, `--`, `+=`, `-=` on integers and pointers | `lock xadd` |
| the others (`or`, `and`, `xor`, `nand`, `*=`, `/=`, shifts, floating types) | a loop with `lock cmpxchg` |
| compare and exchange, weak or strong | `lock cmpxchg` |
| fence, sequentially consistent; the other fences | `mfence`; no instruction |

An order that is no constant counts as the strongest. Like gcc's, `atomic_fetch_add` on a pointer counts in bytes; `p += n` on an `_Atomic` pointer counts in elements.

## In the compiler

The machine code of each operation is one op of the IR (`IR_X87` with an `ATOM_*` number, `src/x87_ops.hpp`), which no pass moves, removes, doubles or looks through. A load or store is an ordinary op
with `ATOM_BARRIER`, an op without code, behind it (and in front of it for a store): that keeps every access on its side. Accesses to `_Atomic` objects carry no facts, as for `volatile`.

`_Atomic T` is a type record of its own with the mark `TYF_ATOMIC` (`tu_make_atomic`). Loading gives a value of type T (`ty_decay`); `gen_assign`, `++` and `--` ask `ty_is_atomic` for the object they change and
go to `atom_assign` / `atom_step` (`src/gpu_cg_atomic.cuh`); the short ways for locals leave such objects alone. An initialiser is a plain store.

Not done: `or`, `and`, `xor` whose result nobody uses as one `lock or` (they are loops now); 16 bytes with `cmpxchg16b`.

## Tests

`tests/hip/atomics.c`: every builtin in every size and order and the operators against gcc; 8 threads on counters, flags and locks; store buffering (fails if `x = 1` is a plain store); a message behind a flag.
`regress.sh` also looks for the instructions themselves, because on x86 a wrong order often goes unnoticed.
