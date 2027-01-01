# long double: the 80-bit format of the x87

`long double` (and `_Float64x`) has 64 bits of mantissa, as with gcc, in 16 bytes aligned to 16. `_Float128` is another type and stays what it was: computed in double precision, with a warning,
and refused where another file or the C library would see it.

## Values live in memory

An expression of type `long double` leaves its value in a 16-byte frame slot (or where the variable is) and the address in RAX, as `__int128` does. So everything that moves structures of 16 bytes
(arguments, initialisers, `?:`, inlining) works without knowing the type. No x87 register is allocated.

One op, `IR_X87`, does all the work; `r1` says what (`src/x87_ops.hpp` has the bytes of each), the addresses stand in fixed registers:

| what | code |
|---|---|
| `+ - * /` | `fldt [rcx]; fldt [rax]; faddp`, then `fstpt [rdx]` |
| negation, `fabsl`, `sqrtl` | `fldt [rax]; fchs / fabs / fsqrt` |
| from double, float, long | `fldl / flds / fildll [rax]`; unsigned long: 2^64 added when the top bit is set |
| to double, float | `fstpl / fstps [rdx]` |
| to integers | `fistpll [rdx]` with the rounding mode set to "towards zero" and set back (`fnstcw`, `fldcw`), on every target; unsigned long by way of 2^63 |
| `== !=` | `fucomip` and the parity flag: a NaN is unequal to everything |
| `< <= > >=` | `fcomip` with the operands turned so that `seta` / `setae` is false for a NaN |
| result of a call, of a function | `fstpt [rdx]` behind the call, `fldt [rax]` in front of the epilogue |
| to and from `__int128` | `__fixxfti`, `__floattixf` and their unsigned forms of libgcc |

To the optimizer it is what `rep movsb` is: it reads and writes memory through registers, anywhere, and is neither removed nor moved nor doubled.

**`st(0)` between neighbours.** When an operation uses the value that was just computed, the code generator takes the last three ops (`lea rdx; fstpt; lea rax`) back and uses `st(0)` (`f80_end`, `x87_unstore`).
That also works for a left operand if the right one is a variable, an element or an integer. It is not done where a branch leads to the place in between (`last_target`). Variables stay in memory: a sum over
products (`s += a[i] * b[i]`) and a harmonic series together take 1.35 s where gcc -O1 takes 0.45 s, which has the sum in a register. That would be the next step.

## Calling convention (SysV)

Passed on the stack, 16 bytes aligned to 16, also through `...` (`va_arg` takes it from the overflow area, aligned). Returned in `st(0)`. A structure whose only member is a `long double` is returned in `st(0)` too and passed on the stack.

## Constants

A literal is converted from its text, exact to 64 bits, rounded to even (`fp80.hpp`: decimal digits as a big number, multiplied or divided by the power of ten; hexadecimal directly). 0 and 1 have
instructions, a value that is a double is loaded as one, the others lie in `.rodata`. Static initialisers are evaluated in the same 80-bit arithmetic in software (`+ - * /`, negation, conversions, comparisons), which is compared with the processor's in a host test.

## Library

`sinl`, `printf("%Lf")`, `strtold` and the rest are called as by gcc. `fabsl` and `sqrtl` are computed in line. `<float.h>` has the limits of the format.

## Not done

`_Complex long double`; the builtins that gpucc has for no type (`__builtin_copysignl`, `__builtin_isgreater`); `sqrtl`, `floorl` and the like in a static initialiser (an error); `long double` operands of inline asm (`t`, `u` constraints); `_Float128` arithmetic.

## _Float16

A value of type `_Float16` is a float while it is in a register: as with gcc (excess precision, the default on processors without AVX512-FP16) `x * y + z` is computed in float and rounded once, where it is
stored, passed, returned or cast. Conversions use F16C (`vcvtph2ps`, `vcvtps2ph`) on targets with AVX2 and a few integer instructions elsewhere; double and long double are rounded directly, by `__truncdfhf2` and
`__truncxfhf2` of libgcc. Passed and returned in the low 16 bits of an XMM register, also through `...` (there is no promotion to double). `__bf16` is not supported. `tests/hip/float16.c` compares all 65536 values,
400000 conversions, constants, calls between objects of both compilers.

## Tests

`tests/hip/fp80_check.cpp` (host: software arithmetic and literals against the x87), `tests/hip/longdouble.c`, `tests/hip/fuzz_longdouble.py`: random expressions, conversions, comparisons with NaN and infinities, calls in both directions between gcc's and gpucc's objects,
bit for bit.
