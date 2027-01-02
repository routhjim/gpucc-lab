# The combiner stage of the dataflow optimizer

Roadmap step 2 of [gcc-gap-plan.md](gcc-gap-plan.md): single-use substitution and temporary renaming
over straight runs of the x86-level IR. Code: `src/gpu_ir_opt2k.cuh` (stage), the memory-operand IR ops
and their encoder in `src/gpu_ir.cuh` (`IR_ADD_RM64` .. `IR_MOV_MI8`, `ir_k_encode`). Test:
`tests/hip/combine.c`. Switches: `GPUCC_OPT2B` bits 7-14 ([daemon.md](daemon.md)).

## Where it runs and what it relies on

Once per function, behind the loop stage (a load the loop stage can hoist must still be a load when it
looks) and in front of the jump clean-up, as one forward sweep per chunk, then one pass over the
conditional jumps.

- **Liveness.** The sweep only asks "is this register dead here", so a superset of the liveness is
  enough. It starts the fixed-point iteration from the sets the earlier stages left behind and only
  adds what is missing: one or two sweeps instead of one per chunk that a long-lived register crosses
  (3 ms of the SQLite compile). Measured loss against exact liveness: under 0.1% of the instructions
  saved.
- **Straight runs.** Every rewrite stays inside a run of ops that no jump enters (no branch-target mark
  strictly inside), within one chunk. It changes ops at or in front of the op it is anchored at; the one
  rewrite that reaches behind its anchor (readers behind a copy read the copy's destination) tells the
  liveness array. So the array stays a superset behind the anchor, at every label and at every chunk
  start.
- **Nothing is inserted.** Ops are rewritten in place or become NOPs.
- **Renaming is checked against `o2_du`.** A register is replaced in an op by trying the fields that
  hold it and accepting the result only if `o2_du` reports the new register exactly where the old one
  was. Ops with implicit registers (shift counts, division, calls) therefore refuse by themselves.
- **Loads.** A load is not moved across a store, a call or an op the stage does not know (an unknown
  op counts as a store unless it is pure). The exception is a frame load `[rbp + d]` without index
  across frame stores that do not overlap it. A load through a pointer keeps its width: it may be a
  device register. Two loads that may both be volatile (no `IR_FL_PLAIN`, [facts.md](facts.md)) do not
  change places. A load is only run unconditionally (bit 13) when it is a frame load or when the
  code in front of the jump has just read the same address at least as wide.

## The parts

| bit | part | before | after |
|---|---|---|---|
| 8 | a value computed in one register and copied to another is computed there (the chain is renamed back to the op that writes the register without reading it; a commutative op in front of the copy is turned round; a copy of a copy reads the original) | `mov (%rdi),%ecx; mov 4(%rdi),%eax; and $7,%eax; mov %rax,%rdx; mov %rcx,%rax; mov %rdx,%rcx; shl %cl,%eax` | `mov (%rdi),%eax; mov 4(%rdi),%ecx; and $7,%ecx; shl %cl,%eax` |
| 9 | a value saved in a second register around a recomputation stays where it is: the recomputation is renamed, the save and the restore go | `mov %rax,%r11; <rax recomputed>; xor %r11d,%eax` | `<the recomputation in r11>; xor %r11d,%eax` |
| 10 | a load whose only reader is the next arithmetic / compare op becomes its operand | `mov (%rdi),%eax; cmp $5,%eax` / `movsd (%rdi,%r8,8),%xmm1; mulsd %xmm1,%xmm0` | `cmpl $5,(%rdi)` / `mulsd (%rdi,%r8,8),%xmm0` |
| 11 | a constant that is only stored | `xor %eax,%eax; mov %rax,0x8(%rdi)` | `movq $0,0x8(%rdi)` |
| 12 | address arithmetic that one operand reads | `mov %rax,%rcx; lea 2(%rdx),%rax; mov (%rcx,%rax,8),%rax` | `mov 0x10(%rcx,%rdx,8),%rax` |
| 13 | `if (a && b) r = x` and arms of up to three pure ops without a branch | `cmp %esi,%ecx; jl S; mov (m),%ecx; cmp %edx,%ecx; lea 1(%r9),%r11; cmovl %r11,%r9; S:` | `cmp %edx,(m); lea 1(%r9),%r11; cmovl %r9,%r11; cmp %r10d,(m); cmovl %r11,%r9` |
| 14 | extensions made unnecessary by a narrow store, an earlier extension or the load itself | `movzwl %r10w,%eax; mov %ax,(%r8)` / `movsbq (%rbx),%rax; movzbl %al,%eax` | `mov %r10w,(%r8)` / `movzbl (%rbx),%eax` |

Bit 7 is a rule for bit 10, not a part: when the target field `mem_renaming` is set, a load of a frame slot
(`[rbp + d]`, no index) is not folded. The core forwards a store to a later plain load of the same slot at
rename, for free; the same load inside `add r,[m]` waits for the store. SHA-256, whose state lives in frame
slots, runs 5% fewer cycles with 7% more instructions; the other four programs move by less than 1%.
Compares and tests do take a slot as operand: their result only feeds a branch that is predicted anyway, and
the op saved counts (leaving `cmpl $0,slot` in Lua's dispatch loop unfolded cost 5% of its cycles).
([target.md](target.md) has the same rule for `movbe` and `rorx`.)

The sweep's liveness is a superset, so a walk that follows a register forward must stop where the register is
written again, not where the array says it is dead (loop inversion moves a loop's last ops without updating the
array).

Byte and word compares against immediates (`cmpb $7,(%rdi)`, `testb $4,(%rcx,%rax)`) are made only when
every reader of the flags uses a condition that reads the same in the narrow and in the extended
compare (equal / unsigned for a zero-extended load, equal / signed for a sign-extended one) and the
flags are dead where the straight run is left.

## Results (executed instructions, billions; gcc 16.2.1 -O3; base = 573cdfb)

| workload | base | combiner | gcc -O3 | base / gcc | now / gcc |
|---|---:|---:|---:|---:|---:|
| zlib | 8.386 | 7.369 | 5.036 | 1.67x | 1.46x |
| Lua fib(35) | 11.751 | 10.452 | 7.003 | 1.68x | 1.49x |
| zstd | 3.969 | 3.433 | 1.700 | 2.33x | 2.02x |
| mbedTLS SHA-256 | 6.712 | 5.674 | 4.118 | 1.63x | 1.38x |
| SQLite | 7.624 | 6.849 | 4.529 | 1.68x | 1.51x |
| five programs (geometric mean) | | | | 1.78x | 1.56x |
| xz | 19.80 | 17.32 | 10.45 | 1.90x | 1.66x |
| x264 | 126.85 | 109.91 | 28.98 | 4.38x | 3.79x |

The gcc-gap study estimated 1.7x to 1.5x for this step from an assumed start of 1.7x; the measured
start was 1.78x.

Compile time, optimizer stage of the SQLite two-file compile (mean of 8): 151.1 ms before, 142.9 ms
now. The stage itself costs about 5 ms; `o2_du` answering from a table (derived at compile time from the
function that used to be called, see `o2_du_ref` in `src/gpu_ir_opt2.cuh`) gave back about 13 ms.

## Not done

(Read-modify-write on memory and copies that only feed one op came later: [latefold.md](latefold.md).)

- A scratch register that is busy between a value's definition and its copy is not moved out of the
  way (`mov M,%rax; mov 8(%rax),%edx` between the value in `%rcx` and `mov %rcx,%rax`).
- Diamonds (`x < 0 ? -x : x`) beyond what pass 9 converts; arms that read their own result.
- Sibling calls.
- Arms of more than four ops (`O2K_IFC_MAX`; the target table's `cmov_max_ops` can lower the limit).

## Choices by a bit (`GPUCC_BITSEL`, on; `src/gpu_ir_bitsel.cuh`)

`k = 2 * k + 1; if (code & mask) ++k;`: the bits of codes, checksums and hashes are random to the branch predictor, every second guess is wrong and costs about 15 cycles. A stage of its
own behind the late folding computes both values and ends in a `cmov`; `if/else` with an arm on either side as well. It runs there because the arms have their final shape by then, and
because it may read the old value of the result, which part 13 refuses.

**Which shapes.** Up to four ops per arm, one result register, no store, no slow op, no load but of a scalar in the frame. An arm that writes the flags is put in front of the test; when it overwrites a
register of the test, `mov c,a ; and m,a` becomes `test m,c` behind the arms, or a copy in a free register. No free register: the branch stays.

**When.** The `cmov` makes the result wait for the bit, in every pass of a loop; a branch that is guessed right does not. The compiler cannot see the data, so the condition must look like data:

| becomes a `cmov` | stays a branch |
|---|---|
| `x & m`, `x & 4`, `x >> n & 1` compared with 0, `x` loaded from memory in the code just before | a null or error test, a limit, any compare of sizes, `x & 6` (several bits: mostly one way) |
| the same with `x` the value the arms change (`if (crc & 1) crc = crc >> 1 ^ P; else crc >>= 1;`) | a bit of a loop counter (`if (i & 1)`): the predictor learns it |
| | what `-fprofile-use` measured to go one way |

Where the value comes from is looked for in the text in front of the test, through joins and other branches (`GPUCC_BITSEL=1`: only in the same run of code): it is a guess about data, no proof. In `if (d & 4) v += s; if (d & 2) v += s >> 1; if (d & 1) ..` the
second test stands behind the join of the first. The sum goes into a register of its own by `lea`, and that register may be one the function saves anyway, the temporary of the arm, or the one that was tested.
MiBench adpcm (speech decoder): wrong guesses 10.9 to 5.5 million, cycles -29%. One of its branches stays, for want of a register.

Since 2027-01-01 also `if (c) x |= 1;`, whatever `c` is compared with: an arm that does nothing but set one bit. And when no register is free, the second value takes the one the test spoils (`mov c,a ; and m,a` becomes `test m,c`) or
the one the arm works in: more values in registers had taken huffbench's coder back to 1,215 million wrong guesses. So had the place of the code: a choice across the boundary between two lanes' parts of a function was not seen; the stage runs a second time with the parts shifted by half.
`if (x * x + y * y <= 1.0) n++;` too: a count of how often two floating-point numbers compare so, when the count is no part of an address nearby. huffbench 52,500 -> 33,200 million cycles (gcc 26,100), Misc pi 9.2 -> 0 million wrong guesses.

Measured, million (one machine, shared with other work):

| program | cycles, off / on | wrong guesses, off / on | gcc -O3 |
|---|---:|---:|---:|
| huffbench | 65,939 / 30,081 | 1,676 / 364 | 26,206 cycles, 366 wrong |

Of 220 programs of the hunt that build, the code of ten changes, by one to five `cmov`s each. All print the same with and without the stage. The nine others: cycles 0.994 to 1.010 times those without it
(sqlite3 left out, which runs for 0.3 million cycles there), wrong guesses 0.98 to 1.02 times. The five programs of quick.py: zstd and SHA-256 have no such place or no difference (0.02 million wrong
guesses), zlib 0.41 to 0.43 million, Lua 3.61 to 3.62, SQLite 0.66 to 0.69, the smallest of seven runs each; cycles move by 1 to 3% in both directions, as they do between runs.

Programs of the hunt whose code changes: see the list in [hunt.md](hunt.md). Not done: two results (`if (bit) { a++; b ^= a; }`), a table of two pointers (`p = bit ? p->r : p->l`, two loads that
may fault), `x & m` with `x` neither loaded nor changed.

**Wrong code fixed on the way, older than this stage:** part 13 ran `x = a[i] + 1` of `if (i < 8) x = a[i] + 1;` with a local array `a` unconditionally, since it took every load relative to the frame
pointer for harmless. With a large `i` the program died. Loads from the frame with an index now need a witness, as loads through a pointer do. Test: `local_limit` in `tests/hip/bitsel.c`;
random programs: `tests/hip/fuzz_bitsel.py`.
