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

- Read-modify-write on memory (`add $1,0xac(%rbx)`): needs ten more IR ops.
- A scratch register that is busy between a value's definition and its copy is not moved out of the
  way (`mov M,%rax; mov 8(%rax),%edx` between the value in `%rcx` and `mov %rcx,%rax`).
- Diamonds (`x < 0 ? -x : x`) beyond what pass 9 converts; arms that read their own result.
- A copy that only feeds one arithmetic op (`mov %esi,%ecx; xor %ecx,%eax`), when the combiner itself
  produced it: the value pass would have read the original, but it has run by then.
- Sibling calls.
- Arms of more than four ops (`O2K_IFC_MAX`; the target table's `cmov_max_ops` can lower the limit).
