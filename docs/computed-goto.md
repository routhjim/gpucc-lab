# Computed goto (labels as values)

GNU C lets a program take the address of a label (`&&label`) and jump to such a value
(`goto *expr`). Interpreters use it for threaded dispatch; the Linux BPF interpreter
(`kernel/bpf/core.c`) uses it with a 256-entry table. gpucc used to refuse both.

## What gpucc does

The value of `&&label` is **not a code address**. It is the label's number, counted from 1, among
the labels of the function whose address is taken anywhere in it, in order of first mention.
0, a null pointer, is no label.

`goto *e` evaluates `e` and dispatches on that number:

- hosted builds: bounds check, then a jump table in the code, the same `IR_JTAB` construct a dense
  `switch` uses (`cmp; ja trap; lea; movsxd; add; jmp *reg`, table of 32-bit offsets behind it);
- kernel builds (`-mcmodel=kernel`, `-fno-pie`), which have no jump tables: a chain of compares.

A number that is no label of the function (0, garbage) executes `ud2`.

Consequences, all intended:

- No relocations to code labels. `static void *tab[] = { &&a, &&b };` and designated tables with
  ranges (`[0 ... 255] = &&dflt`) are plain constant data, in `.data`/`.rodata` as usual.
- `&&a - &&b` is an integer constant, and `goto *(&&base + off[i])` with a table of such
  differences works, because adding a difference to a label's number gives the other number.
- The optimizer needs no new rule. Table entries are ordinary branches in the IR, so every pass that
  walks the control flow sees every address-taken label as a successor of every `goto *`. The frame
  markers (`IR_FRAME_KILL`) are switched off for a function that contains a `goto *`, as they are
  for a backward `goto` that keeps a block's object alive.
- A label value means nothing outside its function: printing it shows a small number, and it does
  not compare equal to any code address. GNU C promises nothing else (jumping to another function's
  label is undefined there too).

## Cost and limits

- Each `goto *` gets its own table while the function has room (so an interpreter keeps one
  indirect branch per handler, which is what threaded code is for). Room is the function's goto
  list (`FC_MAX_GOTOS`, 1024 entries, one per table entry) and its IR budget. After that the
  remaining `goto *` statements jump to one shared dispatcher at the end of the function. With 48
  labels a function gets 24 tables of its own; with 250 labels, three.
- At most 384 address-taken labels per function (`FC_MAX_ALABELS`); more is refused with the
  "unsupported: computed goto" error, as is a function whose tables do not fit at all.
- The dispatch is four instructions longer than gcc's `jmp *%reg`.
- A function that contains `goto` is never inlined (as before), so label numbers never have to be
  merged across functions.
- Arch D (the default back end) only for the shared dispatcher; the other back ends use the compare
  chain and refuse a function that runs out of room.

## Where

`scan_addr_labels`, `emit_label_dispatch`, `gen_computed_goto` in `src/gpu_func_codegen.cuh`;
`dscr_label_index` in `src/gpu_decl_pass.cuh` (so that static initialisers inside the function see
the same numbers). Test: `tests/hip/correct/computed_goto.c` (interpreter with a dispatch table,
labels in nested blocks, a stored label jumped to later, offset tables, a designated table with
ranges, a cast in front of `&&`, 49 dispatch sites in one function).
