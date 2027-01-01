# The same source gives the same object

Two compiles of one file give the same object, byte for byte. Test: `tests/hip/sameobj.sh` (five compiles each, default and `-O0`, `sqlite3.c` among them).

## What differed

`.text` never did. The parallel phases take places in `.rodata`, `.data` and `.bss`, symbol numbers and data relocations from atomic counters, so the order, and with
it the padding, depended on which function came first. Every reference was right; only the places varied.

## What is done (`src/gpu_seclayout.cuh`, in front of the ELF stage)

1. Every place handed out is logged: section, offset, size, alignment.
2. The pieces get an order that does not depend on timing: those of the serial phase first, then in the order in which the code refers to them, then in the order in which
   data already placed refers to them. What nothing refers to comes last, by name, size and content.
3. The pieces move, and the references in code, data and symbols with them. Symbols and data relocations stay where they are and are written in a sorted order.

A reference to a string is the start of the string, and an offset is kept apart from it: `"abc" + 4` would otherwise be the place of whatever string comes next.
When something does not add up in a unit (a hole in the log, a reference outside every piece), that unit keeps its layout; `GPUCC_TRACE=1` says so.
Functions with an asm statement are assembled by the host from their intermediate code, so the places in it count as references too, in the order of the code, and move
along. In the text of a statement (`"i"("literal")`) a place is always written with eight hexadecimal digits, which are replaced where they stand. These functions reach
the host's assembler in the order of the source, their aliases by name; before, it was the order in which the threads got there. Test: `tests/hip/sameobjasm.c`.
sqlite3.c: about 1.3 ms. `GPUCC_SAME_OBJECT=0` switches it off.

## Not covered

- Precompiled headers: what they bring along keeps the order it was built in.

## Named sections

Function bodies that name a section for the first time (`static int once __attribute__((section(".data..once")))`) do so at the same time. Each used to count up and then fill
in its entry, while others already read it. Two faults followed: one section was entered several times, in a number that timing gave (25 names became 85 to 101 entries, and the
file was refused for more than 64; 11 of 1,977 kernel files had doubles), and a reader could take the place of a name nobody had written yet. That place is followed only when
hash and length are already right, so a wild read was possible in a narrow window; none was seen. Now the hash of the name claims the entry (compare and swap in a cleared table)
and every caller contributes to the other fields with the same result in any order; nobody reads a name there and nobody waits. The layout stage puts such sections into
source order. Variables in named sections are placed by who refers to them, then by name. Test: `tests/hip/sameobjsec.c`.

Checked on 2027-01-01: 1,977 kernel files three times, no object changes; against the layout that timing gave, all 460,988 references in the 1,473 objects that
differ reach the same thing.

## Bytes nobody wrote

`GPUCC_FILL=<byte>` fills the buffers of `.rodata`, of generated names and of assembler text beforehand. An object that changes with the value contains such bytes; the test uses five values.
It found two faults: constants without initialiser in `.rodata` were not zero, and the gap in front of a wide string was copied as it was.
