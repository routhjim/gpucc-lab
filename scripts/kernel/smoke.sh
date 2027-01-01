#!/bin/bash
# Kernel smoke check: compile a Linux tree's C files with gpucc (flags taken from a gcc reference build),
# link them with the reference build's assembly objects, boot the result in QEMU, and compare its console
# log with the console log of the gcc-built kernel. About 40 s with KVM once the reference log exists.
#
# usage: scripts/kernel/smoke.sh [work-dir]          (default work dir: ./kernel-smoke, created if missing)
# environment:
#   KREF    gcc-built reference tree (required); see docs/linux-kernel.md for how to make one
#   KTREE   link tree: a copy of KREF whose objects get overwritten (default: <work>/linktree, made with cp --reflink=auto)
#   KLIST   list of C files, one per line, relative to the tree (default: the C files of vmlinux found in KREF)
#   GPUCC   compiler binary (default build-hip/gpucc)
#   KGCC_ONLY  list of files left to gcc (default scripts/kernel/gcc-only.txt)
# Source ~/.config/gpucc/env.sh (or whatever sets up the GPU environment) first.
# Exit status 0 = PASS (BOOT_OK and no console difference).
set -u
here=$(cd "$(dirname "$0")" && pwd)
: "${KREF:?set KREF to the gcc-built kernel tree}"
work=$(realpath -m "${1:-kernel-smoke}"); mkdir -p "$work"
KREF=$(realpath "$KREF")
export KREF KTREE=${KTREE:-$work/linktree}
gcc_only=${KGCC_ONLY:-$here/gcc-only.txt}
t0=$(date +%s.%N)
if [ ! -d "$KTREE" ]; then
  echo "smoke: creating link tree $KTREE"; cp -a --reflink=auto "$KREF" "$KTREE" || exit 2
fi
list=${KLIST:-}
if [ -z "$list" ]; then
  list=$work/cfiles.txt
  # C files of vmlinux proper. Not the host tools, and not the code built for another environment with
  # other flags (-m16, -fPIC, user space): the real-mode setup and decompressor, the EFI stub, the vDSO.
  (cd "$KREF" && find . -name '.*.o.cmd' | sed 's|^\./||; s|/\.\([^/]*\)\.o\.cmd$|/\1.c|' |
     grep -v -e '^scripts/' -e '^tools/' -e '^arch/x86/tools/' -e '^arch/x86/boot/' -e '^arch/x86/realmode/rm/' \
             -e '^arch/x86/purgatory/' -e '^arch/x86/entry/vdso/' -e '^drivers/firmware/efi/libstub/' |
     grep '\.c$' | while read -r c; do [ -f "$c" ] && echo "$c"; done | sort) > "$list"
  # left over from a configuration that had it; without the option it is not valid C (docs/linux-kernel.md)
  grep -q '^CONFIG_JUMP_LABEL=y' "$KREF/.config" || sed -i '\#^\(arch/x86/\)\?kernel/jump_label\.c$#d' "$list"
fi
grep -v '^#' "$gcc_only" | grep . > "$work/gcc-only.lst"
grep -vxFf "$work/gcc-only.lst" "$list" > "$work/use.txt"
# reference console log (once): all objects from gcc
if [ ! -s "$work/boot-gcc.log" ]; then
  : > "$work/none.txt"; awk '{ print $0 "\t-\tgcc" }' "$list" > "$work/map.tsv"   # every object back from KREF
  "$here/ktry.sh" "$work" "$work/none.txt" > "$work/ref.status" 2>&1 || { echo "smoke: FAIL the gcc reference kernel does not boot: $(cat "$work/ref.status")"; exit 2; }
  cp "$work/boot.log" "$work/boot-gcc.log"
fi
python3 "$here/kcompile.py" --ref "$KREF" --list "$list" --only "$work/use.txt" --work "$work" ${GPUCC:+--gpucc "$GPUCC"} > "$work/compile.txt" 2>&1
grep -E '^(TOTAL|FAILED)' "$work/compile.txt"
t1=$(date +%s.%N)
st=$("$here/ktry.sh" "$work" "$work/use.txt"); rc=$?
echo "$st"
t2=$(date +%s.%N)
if [ $rc = 0 ]; then
  if "$here/bootdiff.sh" "$work/boot-gcc.log" "$work/boot.log" > "$work/bootdiff.txt"; then
    echo "console log: same messages as the gcc kernel"
  else
    echo "console log DIFFERS from the gcc kernel ($work/bootdiff.txt):"; head -20 "$work/bootdiff.txt"; rc=1
  fi
fi
grep -q '^FAILED' "$work/compile.txt" && rc=1
awk -v a="$t0" -v b="$t1" -v c="$t2" 'BEGIN { printf "time: compile %.1f s, link+boot %.1f s\n", b - a, c - b }'
[ $rc = 0 ] && echo "smoke: PASS" || echo "smoke: FAIL"
exit $rc
