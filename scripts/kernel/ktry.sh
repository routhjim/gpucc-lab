#!/bin/bash
# Overlay gpucc objects into a kernel link tree, link, and boot in QEMU.
#
# usage: ktry.sh <work> [<use-list>]
#   <work>      directory written by kcompile.py (map.tsv, obj/)
#   <use-list>  file naming the C files whose gpucc object is used; all others
#               (and any file gpucc failed on) take the gcc object from $KREF.
#               Default: every file gpucc compiled.
# environment:
#   KREF    gcc-built reference tree (objects are copied from here)
#   KTREE   link tree: a copy of the built reference tree (objects are overwritten in it)
#   KMAKE   extra make arguments used for the reference build (default below)
#   KBOOT_TIMEOUT seconds for QEMU (default 20 with KVM, 240 without)
#   QEMU_SMP (default 2), QEMU_MEM (default 1G), KJOBS (make jobs for the link step, default 8)
# output: <work>/ktry.log (link), <work>/boot.log (console), and one line:
#   BOOT_OK / BOOT_FAIL / LINK_FAIL, plus the number of gpucc objects used.
set -u
here=$(cd "$(dirname "$0")" && pwd)
work=$(realpath "$1"); use=${2:-}
: "${KREF:?set KREF to the gcc-built kernel tree}" "${KTREE:?set KTREE to the link tree}"
KREF=$(realpath "$KREF"); KTREE=$(realpath "$KTREE")
[ "$KREF" != "$KTREE" ] || { echo "KTREE must be a copy, not the reference tree"; exit 2; }
n=$(python3 - "$work" "$use" "$KREF" "$KTREE" <<'PY'
import os, shutil, sys
work, use, ref, tree = sys.argv[1:5]
sel = None
if use:
    sel = set(l.strip() for l in open(use) if l.strip())
n = 0
pairs = []
for line in open(os.path.join(work, 'map.tsv')):
    c, obj, st = line.rstrip('\n').split('\t')
    if c == 'init/version-timestamp.c':     # rebuilt by the link step itself, always gcc
        continue
    dst = os.path.join(tree, c[:-2] + '.o')
    if st == 'ok' and (sel is None or c in sel):
        src = obj; n += 1
    else:
        src = os.path.join(ref, c[:-2] + '.o')
    shutil.copyfile(src, dst)
    pairs.append((src, dst))
open(os.path.join(work, 'overlay.tsv'), 'w').write(''.join('%s\t%s\n' % p for p in pairs))
print(n)
PY
) || exit 2
if [ -z "${KMAKE:-}" ]; then
  KMAKE_ARGS=(ARCH=x86_64 "CC=gcc -std=gnu11" "KCFLAGS=-Wno-error -Wno-unterminated-string-initialization")
else
  eval "KMAKE_ARGS=($KMAKE)"
fi
( cd "$KTREE" && make -j"${KJOBS:-8}" "${KMAKE_ARGS[@]}" bzImage ) > "$work/ktry.log" 2>&1 || { echo "LINK_FAIL gpucc_objects=$n (see $work/ktry.log)"; exit 1; }
# make must only link: if it recompiled a file, the overlaid object is gone
while IFS=$'\t' read -r src dst; do
  cmp -s "$src" "$dst" || { echo "LINK_FAIL make replaced $dst (tree not up to date? run it once with an empty use-list)"; exit 1; }
done < "$work/overlay.tsv"
[ -f "$work/initrd.cpio.gz" ] || "$here/mkinitrd.sh" "$work/initrd.cpio.gz" || exit 2
accel=(); tmo=${KBOOT_TIMEOUT:-240}
if [ -r /dev/kvm ] && [ -w /dev/kvm ] && [ -z "${KNOKVM:-}" ]; then accel=(-enable-kvm -cpu host); tmo=${KBOOT_TIMEOUT:-20}; fi
timeout "$tmo" "${QEMU:-qemu-system-x86_64}" "${accel[@]}" -smp "${QEMU_SMP:-2}" -m "${QEMU_MEM:-1G}" -nographic -no-reboot \
  -kernel "$KTREE/arch/x86/boot/bzImage" -initrd "$work/initrd.cpio.gz" \
  -append "console=ttyS0 panic=-1 rdinit=/init ${KCMDLINE:-}" < /dev/null 2>&1 | tr -d '\r' > "$work/boot.log"
if grep -aq '^GPUCC_VM_BOOT_OK' "$work/boot.log"; then echo "BOOT_OK gpucc_objects=$n"; exit 0; fi
echo "BOOT_FAIL gpucc_objects=$n (see $work/boot.log)"; exit 1
