#!/bin/bash
# Write the x86_64 configuration used for the gpucc kernel boot check: defconfig minus the subsystems and
# options listed below.  The kernel source tree must have scripts/kconfig built or buildable.
# usage: mkconfig.sh <kernel source tree> [<output .config>]     (default output: <tree>/.config)
set -e
tree=$(realpath "$1"); out=$(realpath -m "${2:-$tree/.config}")
make -C "$tree" ARCH=x86_64 KCONFIG_CONFIG="$out" defconfig >/dev/null
cfg() { "$tree/scripts/config" --file "$out" "$@"; }
# large subsystems that a boot-to-init check does not need (fewer files to compile); none of them is known
# to fail, they are simply not covered
cfg -d MODULES -d FTRACE -d DRM -d AGP -d SOUND -d USB_SUPPORT -d WLAN -d WIRELESS -d NETFILTER -d SECURITY \
    -d NFS_FS -d NFSD -d KVM -d BPF_SYSCALL
# gpucc limitation (docs/linux-kernel.md): objtool cannot read gpucc objects.  These options make the kernel
# build run objtool over the whole vmlinux.o, or need tables only objtool writes (ORC; frame pointers instead).
cfg -d UNWINDER_ORC -e UNWINDER_FRAME_POINTER -d X86_KERNEL_IBT -d DEBUG_ENTRY
# on top of defconfig, to have the early-boot memory-encryption code in the test as well
cfg -e AMD_MEM_ENCRYPT
# host-compiler matters, not gpucc: the reference build uses a newer gcc than this kernel release expects
cfg -d WERROR --set-str LD_ORPHAN_WARN_LEVEL warn
make -C "$tree" ARCH=x86_64 KCONFIG_CONFIG="$out" olddefconfig >/dev/null
echo "wrote $out"
