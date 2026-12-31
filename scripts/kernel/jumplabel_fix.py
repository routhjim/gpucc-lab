#!/usr/bin/env python3
"""Do for gpucc objects what the kernel build expects its object post-processor to do for static branches.

With CONFIG_HAVE_JUMP_LABEL_HACK the x86 static-branch macro emits "jmp <label>" plus a __jump_table
entry {code, target, key}, and marks entries whose branch is off by default by adding 2 to the key
address; the comment in arch/x86/include/asm/jump_label.h says the build tool turns those jumps into NOPs.
Kbuild runs that tool (objtool) from the same command as the compiler, so objects compiled by gpucc never
see it, and objtool cannot read them anyway (gpucc pads between functions with zero bytes, which do not
decode as instructions).  Without this step every default-off static branch is taken until the key is
first changed, and the kernel hangs in early boot.

For each entry of an object's __jump_table whose key addend has bit 1 set, the 2-byte (EB) or 5-byte (E9)
jump at the entry's code address is overwritten with a NOP of that length.  The mark itself stays (the
kernel rewrites that bit at boot).  Entries without the mark, and objects without a __jump_table, are left
alone.  Idempotent.  The jump must not carry a relocation (gpucc's assembler resolves it: same section).

usage: jumplabel_fix.py <object.o> ...      prints "<object>: N of M entries" per changed object
"""
import struct, sys

NOP2 = bytes([0x66, 0x90])
NOP5 = bytes([0x0F, 0x1F, 0x44, 0x00, 0x00])


def fix(path):
    d = bytearray(open(path, 'rb').read())
    if d[:4] != b'\x7fELF' or d[4] != 2:
        return None
    shoff, = struct.unpack_from('<Q', d, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from('<HHH', d, 0x3A)
    sh = [struct.unpack_from('<IIQQQQIIQQ', d, shoff + i * shentsize) for i in range(shnum)]
    # (name, type, flags, addr, offset, size, link, info, addralign, entsize)
    stroff = sh[shstrndx][4]

    def name(i):
        s = stroff + sh[i][0]
        return d[s:d.index(0, s)].decode()

    names = [name(i) for i in range(shnum)]
    if '__jump_table' not in names:
        return None
    jt = names.index('__jump_table')
    rela = next((i for i in range(shnum) if sh[i][1] == 4 and sh[i][7] == jt), None)
    if rela is None:
        return None
    symtab = sh[rela][6]
    symoff = sh[symtab][4]
    rels = {}
    for k in range(sh[rela][5] // 24):
        pos = sh[rela][4] + k * 24
        r_off, r_info, r_add = struct.unpack_from('<QQq', d, pos)
        rels[r_off] = (pos, r_info >> 32, r_add)
    changed = total = 0
    for ent in range(0, sh[jt][5], 16):
        if ent not in rels or ent + 8 not in rels:
            continue
        total += 1
        kpos, ksym, kadd = rels[ent + 8]
        if not kadd & 2:
            continue
        cpos, csym, cadd = rels[ent]
        st_name, st_info, st_other, st_shndx, st_value, st_size = struct.unpack_from('<IBBHQQ', d, symoff + csym * 24)
        if st_shndx == 0 or st_shndx >= shnum:
            raise SystemExit('%s: jump entry %d: code symbol is not defined in this object' % (path, ent // 16))
        at = sh[st_shndx][4] + st_value + cadd
        if d[at] == 0xEB:
            d[at:at + 2] = NOP2
        elif d[at] == 0xE9:
            d[at:at + 5] = NOP5
        elif d[at:at + 2] == NOP2 or d[at:at + 5] == NOP5:
            continue
        else:
            raise SystemExit('%s: jump entry %d: no jump at %s+0x%x (byte 0x%02x)' % (path, ent // 16, names[st_shndx], st_value + cadd, d[at]))
        changed += 1
    if changed:
        open(path, 'wb').write(d)
    return changed, total


if __name__ == '__main__':
    for p in sys.argv[1:]:
        r = fix(p)
        if r and r[0]:
            print('%s: %d of %d entries' % (p, r[0], r[1]))
