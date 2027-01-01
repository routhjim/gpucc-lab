# Registers per live range (`o2_range_stage`)

(Off for a few hours on 2026-12-31, when a random program crashed with it on. The fault was in the next stage: `o2m_park`, which copies a remembered
value into another register, read a register whose live range it had not reported, and dead code removal at a chunk boundary took the op that wrote
it. This stage leaves more copies of one value in registers, which makes that likelier, but sqlite, zstd, zlib and Lua have such places without it.)

`GPUCC_O2_CHECK=1` makes the optimiser check itself, and a fault an error: behind this stage, the memory stage and the value pass the registers that
really are live are computed again and compared with the liveness array (`o2_check_live`), and in this stage every edge into a place where a slot is in
its register must come from a store of the slot, from the start of its scope, or from such a place (`o2r_check`). The gate runs it on sqlite3.c and on
random programs. Random programs must be compiled a few at a time: a run with very many functions has no front-end facts (`FX_MAX_ARENA_OPS` in
`arch_d.cu`), and without them neither this stage nor the memory stage runs at all. The gate's batches of 24 programs had tested nothing of either.

`src/gpu_ir_ranges.cuh`, called by `opt2_run` once the frame-slot stage is through. `GPUCC_RANGES=0` switches it
off, `1` leaves only part A, `2` (default) has both. The algorithm is described at the top of the file.


**On by default again (12-31, night).** The load that got lost in `l->next = q->next; free(q);` was a fault of the remembered loads, fixed in cac384e. 1997
random programs with `GPUCC_O2_CHECK=1` are clean since. On Lua the stage pays only together with `jtab_line` (docs/placement.md).

## What kept values in memory

Executed stack accesses of the compiled programs before the stage (instruction samples, each access put down to the
reason its live range could not have a register; gcc -O3 for comparison, giga-instructions):

| | gcc | gpucc before | after | whole program, excess over gcc before |
|---|---:|---:|---:|---:|
| Lua | 0.48 | 3.23 | 1.61 | 3.2 |
| SQLite | 0.60 | 1.52 | 1.39 | 2.1 |
| zstd | 0.22 | 0.83 | 0.76 | 1.2 |
| zlib | 0.07 | 0.04 | 0.04 | 1.1 |

Half of Lua's stack accesses went (1.6 G), its instructions fell by 0.7 G: the rest became register moves.

| share of the stack accesses before | Lua | SQLite | zstd |
|---|---:|---:|---:|
| a register is free where the value is used, but a call in an unlikely arm or a use elsewhere destroys it | 45% | 8% | 20% |
| a call on the hot path lies in the range, and no callee-saved register is free | 34% | 14% | 17% |
| a register is free over this whole live range, but not over the slot's others | 7% | 18% | 25% |
| saves of callee-saved registers | 10% | 21% | 5% |
| the slot is accessed through its address, or with several widths | 5% | 38% | 27% |
| no register free at all, rest | 0% | 1% | 6% |

(In SQLite the fifth row is mostly `sqlite3VdbeExec`, whose slots are shared by the locals of its 190 cases. Part of
it belongs to the first and third row: the binary does not show where a scope ends.)

## What was built

- **A register per live range** (part A). A slot had one register for all its ranges. Now registers are offered to
  a slot one after the other, and every range that is free of clashes with the one on offer takes it.
- **Parts of ranges** (part B). A value may be in a register in the hot part and in memory around a call in an
  unlikely arm; the moves stand on edges between places that run differently often.
- **How often a place runs.** The dispatch of a `switch` stands behind its cases, so each of its jumps goes backward,
  and the frame-slot stage counted every case as a loop. The code generator marks those jumps now (`IRF_SWITCH`).
  An arm with a call opposite one without counts as unlikely, and so do the arms of a jump table.
- **Smaller obstacles.** A 4-byte store into an 8-byte slot rejected the slot, now only that live range. A
  floating-point store of a whole slot ends the old value.

- **Unlikely arms stay behind the function.** The mark of such an arm is the target of its jump, and laying moves changed
  the target: the arm came back into the hot path. `o2s_lay_moves` takes the mark along now (the frame-slot stage's own moves had the same loss).

## Correctness

The rule that is easy to miss: a store that becomes a register move writes the register **at the op**, in front of the
moves on the edge behind it. A value that leaves the same register on that edge must have left earlier (`o2r_settle`, and
the last two rules of `o2r_taken`). Only the query planner of SQLite showed it; `tests/hip/fuzz_ranges.py` finds it in one of eight
programs. Volatile locals, slots whose address has escaped, and functions that call setjmp are treated as in the frame-slot stage.

## Limits

- Functions of more than `O2R_MAX_N` (16384) IR ops are left alone: `sqlite3VdbeExec` (34000) and `yy_reduce` (21000) cost
  150 ms of a 590 ms compile and gave no measurable cycles.
- No new callee-saved register is claimed, and the ones the frame-slot stage gave away stay where they are, for the whole
  function: in `luaV_execute` R12 is free in every hot case, and serves cold ones.
- The frequencies are guesses. In an interpreter a case with a call that runs all the time is taken for an unlikely one.
- An address (`lea r, [base + d]`) is kept like any other value and not recomputed.
