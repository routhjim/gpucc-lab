#!/bin/bash
# Write the reduced x86_64 configuration used for the gpucc kernel boot: defconfig minus the subsystems and
# options listed below.  Run from anywhere; the kernel source tree must have scripts/kconfig built or buildable.
# usage: mkconfig.sh <kernel source tree> [<output .config>]     (default output: <tree>/.config)
set -e
tree=$(realpath "$1"); out=$(realpath -m "${2:-$tree/.config}")
make -C "$tree" ARCH=x86_64 KCONFIG_CONFIG="$out" defconfig >/dev/null
cfg() { "$tree/scripts/config" --file "$out" "$@"; }
# large subsystems that a boot-to-init check does not need (fewer files to compile)
cfg -d MODULES -d FTRACE -d DRM -d AGP -d SOUND -d USB_SUPPORT -d WLAN -d WIRELESS -d NETFILTER -d SECURITY -d AUDIT \
    -d NFS_FS -d NFSD -d KVM -d BPF_SYSCALL -d SUSPEND -d HIBERNATION -d KPROBES -d DEBUG_KERNEL -d CGROUP_DEBUG \
    -d KALLSYMS_ALL -d PERF_EVENTS_INTEL_UNCORE -d PREEMPT_DYNAMIC -e PREEMPT_VOLUNTARY
# not supported by gpucc output: return thunks / call padding / IBT landing pads, stack protector canaries
cfg -d CPU_MITIGATIONS -d X86_KERNEL_IBT -d STACKPROTECTOR
# gpucc limitations (see docs/linux-kernel.md): absolute addresses for globals (no position-independent early
# boot code), static-branch asm operands, no ORC unwind tables
cfg -d X86_5LEVEL -d RANDOMIZE_BASE -d AMD_MEM_ENCRYPT -d JUMP_LABEL -d UNWINDER_ORC -e UNWINDER_FRAME_POINTER
cfg -d WERROR --set-val LOG_BUF_SHIFT 16 --set-str LD_ORPHAN_WARN_LEVEL warn
make -C "$tree" ARCH=x86_64 KCONFIG_CONFIG="$out" olddefconfig >/dev/null
echo "wrote $out"
