# Booting Linux 6.12.6 Compiled on GPU

`gpucc` compiles **100% of the C translation units** in both a minimal uniprocessor (695 C files) and an expanded SMP (1,648 C files, 1.46M LOC) Linux 6.12.6 `x86_64` kernel, links `vmlinux`, and boots cleanly in QEMU.

---

## Kernel Features Implemented on GPU

- **Kernel ABI & Code Model**: `-mcmodel=kernel` (`R_X86_64_32S`), `-mno-sse` / `-mno-mmx` / `-mno-red-zone`, `-funsigned-char`, `-nostdinc`, `-include`, and `%gs:` / `%fs:` per-CPU segment addressing.
- **ELF Sections & Linkage**: `__attribute__((section("...")))` (including concatenated string literals like `".initcall" "6" ".init"`), custom section flags, `__attribute__((weak))`, `__attribute__((alias("...")))`, and native GPU `EXPORT_SYMBOL` emission.
- **C11 & GNU Extensions**: `_Generic`, `__auto_type`, `__int128` / `cmpxchg16b`, `#pragma pack`, `__builtin_constant_p`, `__builtin_types_compatible_p`, `__builtin_choose_expr`, `__builtin_expect`, bit-manipulation builtins, compile-time dead-branch elimination, `__attribute__((cleanup(fn)))` (for Linux 6.12 `guard()` / `scoped_guard()`), and flexible-array-member initializers.
- **GNU Extended Inline Assembly**: `asm`, `asm volatile`, `asm goto` (with `%l[label]` targets), full constraint/modifier support (`+`, `=@cc*`, tied operands, `%b0`/`%w0`/`%k0`/`%q0`/`%c0`/`%P0`), local explicit register variables, and GPU-side constant-propagating inlining for macros like `static_cpu_has`, `get_user`/`put_user`, `alternative`, and `BUILD_BUG_ON`.

---

## Exact Accounting

- **C translation units**: **100%** (`1,648 / 1,648` for SMP; `695 / 695` for UP) are compiled by `gpucc` with **0 GCC C objects**.
- **Hand-written `.S` assembly**: The kernel's hand-written `.S` assembly files and the outer 16-bit real-mode `bzImage` setup/decompressor wrapper are assembled/built by Kbuild around the `gpucc`-compiled `vmlinux`.
- **Inline-asm hybrid merge**: ~92% of kernel functions emit x86-64 machine code and ELF64 directly on the GPU. The remaining ~8% containing complex directive/label inline `asm` (e.g., `.altinstructions`, `__ex_table`, `.static_call.text`) are compacted on GPU into tiny slices, assembled in-process on the host via `src/host_mini_x86_asm.hpp` (zero `/usr/bin/as` forks across all 8,440 inline-asm functions), and merged into the GPU ELF64 `.o` in memory (`src/host_elf_merge.hpp`).

---

## Live QEMU `-smp 2` Boot Log (Expanded Linux 6.12.6 SMP)

Kernel features enabled: **SMP, PCI, ACPI/ACPICA, VirtIO (Net/Blk/Console/RNG), TCP/IPv4/IPv6, ext4/ext2/overlayfs/tmpfs/vfat/iso9660/squashfs/fuse, 40 crypto drivers, cgroups, io_uring**.

```text
[    9.093405] Freeing unused kernel image (rodata/data gap) memory: 1284K
[    9.095022] Run /init as init process
==========================================
=== BOOTED EXPANDED LINUX 6.12.6 IN QEMU ===
Linux (none) 6.12.6 #2 SMP x86_64 GNU/Linux
--- SMP ---
nproc: 2 | online: 0-1
--- PCI / VirtIO ---
PCI devices: 8 | VirtIO devices: 2
--- NETWORKING (loopback + interfaces) ---
1: lo: <LOOPBACK,UP,LOWER_UP> mtu 65536 qdisc noqueue qlen 1000
2: dummy0: <BROADCAST,NOARP> mtu 1500 qdisc noop qlen 1000
3: eth0: <BROADCAST,MULTICAST> mtu 1500 qdisc noop qlen 1000
4: eth1: <BROADCAST,MULTICAST> mtu 1500 qdisc noop qlen 1000
5: sit0@NONE: <NOARP> mtu 1480 qdisc noop qlen 1000
PING 127.0.0.1 (127.0.0.1): 56 data bytes
64 bytes from 127.0.0.1: seq=0 ttl=64 time=49.730 ms
64 bytes from 127.0.0.1: seq=1 ttl=64 time=5.120 ms
2 packets transmitted, 2 packets received, 0% packet loss
NET_PING_OK
--- FILESYSTEMS & TMPFS ---
tmpfs sha256: ba6c65c832a0c1499e99564080fd9cf3432d1691f23b1e16760880640afd21fe  /tmp/test.txt
fs supported: nodev tmpfs nodev devtmpfs ext4 ext2 vfat iso9660 nodev overlay
--- CRYPTO & CGROUPS ---
crypto drivers: 40
cgroups: cpu cpuacct blkio devices freezer pids
GPUCC_VM_BOOT_OK
==========================================
[   13.094587] ACPI: PM: Preparing to enter system sleep state S5
[   13.100734] reboot: Restarting system
```

---

## Example Kernel Invocation

```bash
./build/gpucc --profile --batch-size 600 --outdir /tmp/gpu_objs \
  -mcmodel=kernel -mno-sse -mno-red-zone -funsigned-char -nostdinc \
  -I$K/arch/x86/include -I$K/arch/x86/include/generated -I$K/include \
  -I$K/arch/x86/include/uapi -I$K/arch/x86/include/generated/uapi \
  -I$K/include/uapi -I$K/include/generated/uapi \
  -include $K/include/linux/compiler-version.h \
  -include $K/include/linux/kconfig.h \
  -include $K/include/linux/compiler_types.h \
  -include $K/include/generated/utsversion.h \
  -D__KERNEL__ -D__GNUC__=13 -D__GNUC_MINOR__=3 -D__GNUC_PATCHLEVEL__=0 \
  '-DKBUILD_MODFILE="linux/vmlinux"' '-DKBUILD_BASENAME="vmlinux"' '-DKBUILD_MODNAME="vmlinux"' \
  @linux_cfiles.txt
```

See [demo/README.md](../demo/README.md) for the side-by-side `gcc` vs. `gpucc` + QEMU race scripts.

---

## gpucc-lab on AMD (RX 7900 XTX, HIP): boot with per-file flags, 2026-12-30

Everything above describes the upstream CUDA build and its own demo configurations. This section is what
was reproduced with the HIP port, and how to repeat it.

**Result.** Linux 6.12.6 x86_64, reduced configuration (below), 1,932 C files: **1,929 are compiled by gpucc**,
the kernel boots in QEMU (KVM, 2 CPUs) to an init process that exercises `fork`/`wait4`, `pipe`, `mmap`,
`uname`, and powers off. Its console log has **the same messages as the gcc-built kernel's**
(`scripts/kernel/bootdiff.sh`: timestamps, sizes and addresses masked). The three files left to gcc are listed
with reasons in `scripts/kernel/gcc-only.txt`: `init/version-timestamp.c` (Kbuild recompiles it during every
link), `kernel/bpf/core.c` (computed goto is refused), `drivers/md/dm.c` (needs a static inline that ignores
its arguments to be inlined, so that an unused table and its functions disappear).

```text
[    0.727603] Run /init as init process
GPUCC_INIT_START
  ok   getpid == 1
  ok   uname
  release 6.12.6
  ok   mmap 1 MB, touch, munmap
  ok   pipe
  ok   fork
  ok   wait4 exit status 7
  ok   read from pipe
GPUCC_VM_BOOT_OK
[    0.734209] ACPI: PM: Preparing to enter system sleep state S5
[    0.734984] reboot: Power down
```

### Reproduce

```bash
K=<linux-6.12.6 source tree>                      # a private copy: it is built in place
scripts/kernel/mkconfig.sh $K                     # reduced configuration -> $K/.config
make -C $K -j8 ARCH=x86_64 CC="gcc -std=gnu11" \
     KCFLAGS="-Wno-error -Wno-unterminated-string-initialization" bzImage     # gcc reference build
. ~/.config/gpucc/env.sh                          # GPU environment of this machine
KREF=$K scripts/kernel/smoke.sh work              # compile with gpucc, link, boot, compare console logs
```

`smoke.sh` prints `smoke: PASS` and exits 0 when the gpucc kernel boots and its console log matches. The
first run also boots the all-gcc kernel once to record the reference log (`work/boot-gcc.log`) and copies
`$K` to `work/linktree` (set `KTREE` to reuse a link tree). After that a run is about 17 s of compiling plus
15 s of linking and booting on an idle GPU; when other jobs hold the GPU lock each of the 17 compiler
invocations waits its turn and the whole run takes one to two minutes.

The pieces, usable on their own:

| script | does |
|---|---|
| `mkconfig.sh <tree>` | defconfig minus the options listed in the script (reason next to each group) |
| `kcompile.py --ref <tree> --list <files> --work <dir>` | compiles the files with the flags Kbuild recorded for gcc in `.<name>.o.cmd`; one gpucc run per distinct flag set; per-file `KBUILD_MODNAME` / `KBUILD_BASENAME` / `KBUILD_MODFILE` through a two-line wrapper per file |
| `ktry.sh <dir> [<use-list>]` | puts the gpucc objects named in the list (default all) over a link tree, gcc objects elsewhere, links `bzImage`, boots it, prints `BOOT_OK` / `BOOT_FAIL` / `LINK_FAIL`; refuses to count a boot if `make` recompiled an overlaid file |
| `bootdiff.sh <ref log> <log>` | message-level comparison of two console logs |
| `init.c`, `mkinitrd.sh` | the init program (no libc) and its one-file initramfs |

Bisecting a boot failure or a console difference is `ktry.sh <dir> <list>` with half the files in the list.
Why per-file flags matter: with one `KBUILD_MODNAME` for every file the kernel registers duplicate module
parameter names and hits `WARNING`/`BUG` in `kernel/params.c`.

### Time

| | files | wall | notes |
|---|---|---|---|
| gcc 16, `make -j32 bzImage`, full rebuild | 1,932 C + asm + link | 46.4 s | 17.6 CPU-minutes; measured while other jobs were running |
| gpucc, 17 invocations, `--batch-size 100` | 1,929 C | 6.7 s summed compiler wall (6.2 s GPU) | the main group of 1,735 files: 3.9 s |
| gpucc, same, as run by `kcompile.py` | 1,929 C | 16.8 s | about 0.6 s of process start and device setup per invocation |
| gpucc, one invocation, one flag set for all files | 1,931 C | 2.2 s (1.8 s GPU) | `--batch-size 600`; wrong `KBUILD_MODNAME`, kernel does not boot cleanly |

The per-file wrappers cost a factor of three: gpucc's shared-header cache ("Multi-PCH") only works for files
given directly on the command line, and `--batch-size` has to stay low because without it every file's
headers are tokenised separately. A way to give per-file defines inside one invocation would recover the
2.2 s figure. GPU memory in use during the build, sampled from `mem_info_vram_used`: 12.7 GB at batch 100,
14.0 GB at 150, 18.2 GB at 300; batch 600 with wrappers faults. `kcompile.py` defaults to 100.

### Reduced configuration

`mkconfig.sh` is the definition. Two groups of options are off because gpucc cannot do them yet, not to save
time:

- `X86_5LEVEL`, `RANDOMIZE_BASE`, `AMD_MEM_ENCRYPT`: gpucc addresses globals with absolute `R_X86_64_32S`
  relocations; the early boot code of these features runs before the kernel is at its link address and needs
  RIP-relative addressing.
- `JUMP_LABEL`: the static-branch `asm goto` gets an empty string for `%c0` when the key arrives as
  `&(&key)->member` through an inlined helper, so `__jump_table` entries have null keys.
- `UNWINDER_ORC` (frame pointers instead), `CPU_MITIGATIONS`, `X86_KERNEL_IBT`, `STACKPROTECTOR`: need
  compiler features gpucc does not have (unwind hints checked by objtool, return thunks, `endbr64`, canaries).

`LOG_BUF_SHIFT=16` is a leftover from a per-file data limit that has since been fixed; it was not re-tested
at the default.

### Compiler defects found on the way (all fixed, each with a reduced test)

| symptom in the kernel | cause | test |
|---|---|---|
| NULL dereference in `ata_lookup_timeout_table` | file-scope `(const u8 []){ ... }` used as a pointer initializer gave a null pointer | `tests/hip/correct/compound_literal_array_init.c` |
| `amd_pstate` warning not printed | kernel-mode known-constant locals: look-ahead for assignments stopped after 4096 tokens | `tests/hip/kernel/known_local_far_assign.c` |
| "PMU not available due to virtualization" | `GENMASK_ULL(bitfield - 1, 0)`: `__is_constexpr` always true inside `__builtin_choose_expr`; `sizeof(struct { int:(-!!(e)); })` wrong when `e` names a member | `tests/hip/correct/is_constexpr.c` |
| "Leaving ESR disabled." | designated bit-field members in a struct initializer on the deferred path written as whole words | `tests/hip/correct/bitfield_init_deferred.c` |
| (silent) netlink policy table one element short | `extern T a[N]; T a[] = {...};` sized from the initializer | `tests/hip/correct/extern_array_then_def.c` |

How they were found: the first by the oops; the next three by `bootdiff.sh` against the gcc kernel and then
`ktry.sh` with single files; the last by comparing the sizes of all data symbols in the 1,931 object pairs.
The same comparison still shows 11 objects whose symbol *size* (not storage) omits an initialised flexible
array member (`init_mm`, `fontdata_8x16`, the `ata_piix` map tables).

### Known gaps in the code gpucc generates for the kernel

- A function that contains any inline assembly is not optimised at all (`opt_regalloc_warp` returns early):
  in this kernel that is 9,742 functions holding 28% of all instructions (static-key tests, per-CPU accessors,
  atomics, `WARN`).
- No inlining with `-mcmodel=kernel`, and switch jump tables are off.
- The boot check exercises boot, initcalls, the scheduler, fork/exec, pipes and anonymous memory. It does
  not exercise file systems on a block device, networking, or signal delivery.
