# Booting Linux 6.12.6 Compiled on GPU

> The first part is the original project's text. What this fork builds and boots on AMD is in the section [gpucc-lab on AMD](#gpucc-lab-on-amd-rx-7900-xtx-hip-boot-with-per-file-flags-2026-12-30).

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

**Result.** Linux 6.12.6 x86_64, configuration = defconfig minus a list of subsystems (below): vmlinux has
1,980 C files, **1,977 are compiled by gpucc**. The kernel boots in QEMU (KVM, 2 CPUs) at a random base
address (KASLR), with 5-level paging support, memory-encryption support, static branches, the stack
protector and the CPU-mitigation options configured in, runs an init process that makes 42 checks
(processes, memory, files on ramfs and tmpfs, procfs/sysfs/devtmpfs, signals, Unix and UDP sockets, timers,
epoll, the random driver; all pass), and powers off. Its console log has **the same messages as the
gcc-built kernel's** (`scripts/kernel/bootdiff.sh`: timestamps, sizes, addresses, the clock and the per-CPU
page count masked).

Not compiled by gpucc:

- three files of vmlinux, listed with reasons in `scripts/kernel/gcc-only.txt`: `init/version-timestamp.c`
  (Kbuild recompiles it during every link), `kernel/bpf/core.c` (computed goto; since the merge with the computed-goto work gpucc compiles it and the kernel boots with it, but the init does not run the interpreter, so `scripts/kernel/gcc-only.txt` still lists it),
  `drivers/md/dm.c` (needs a static inline that ignores its arguments to be inlined, so that an unused table
  and the functions it names disappear);
- the about 60 C files outside vmlinux that are built for another environment with other flags (`-m16`, `-fPIC`,
  user space): real-mode setup, decompressor, EFI stub, vDSO; and all assembly.

What "configured in" does not mean: gpucc ignores `-fstack-protector-strong`,
`-mindirect-branch=thunk-extern` and `-mfunction-return=thunk-extern`, so its code has no canaries and no
retpolines; the kernel runs with those options, it is not protected by them.

What kernel mode (`-mcmodel=kernel`, `-mno-sse`) switches off in the compiler is decided in one place, the
`cf_*` functions in `src/common.cuh`; every stage asks them:

| rule | hosted builds | kernel mode |
|---|---|---|
| dense `switch`, `goto *` | jump table in `.text` | compare tree / chain (`cf_jump_tables`) |
| static helpers, small constant `memcpy` / `memset`, `abs` | expanded in line | called; only asm helpers and their wrappers are inlined (`cf_hosted_opt`) |
| `fabs` / `sqrt` / classification builtins, variadic XMM saves, vectoriser | SSE / AVX2 code | none with `-mno-sse` (`cf_sse`, `cf_inline_math`, `cf_vectorize`) |
| locals of a leaf function, frames | red zone, frame dropped where nothing needs it | no red zone; only a leaf with nothing in memory loses its frame (`cf_red_zone`) |
| BMI / LZCNT / MOVBE / POPCNT, loop and function padding | from the target table | baseline x86-64, 16-byte functions (`cf_target_ext`) |
| bytes read one by one and joined by shifts | one load (and `bswap` / `movbe`) | left as written: a device register read byte by byte stays four reads (`cf_byte_loads`) |
| arms that `__builtin_expect` calls unlikely | placed behind the function | left in place (`cf_cold_layout`) |
| globals | through the GOT or RIP-relative | RIP-relative for reads and writes, 32-bit absolute for addresses |

`tests/hip/kernel/mode_rules.c` holds one candidate for each row; the gate checks its kernel-flag object
(no indirect jump, no XMM register, no extension instruction, nothing addressed below RSP, no NOP padding,
the helper and `memcpy` still called) and that the hosted object of the same file does get the jump table.

```text
[    0.84....] Run /init as init process
GPUCC_INIT_START
  ok   getpid == 1
  ok   uname
  release 6.12.6
  ok   mmap 1 MB, touch, munmap
  ...
  ok   /proc/cpuinfo
  ok   signal delivery
  ok   udp over loopback
  ok   eventfd + epoll
  ok   50 x fork/exit/wait
GPUCC_VM_BOOT_OK
[    0.854471] ACPI: PM: Preparing to enter system sleep state S5
[    0.855402] reboot: Power down
```

### Reproduce

```bash
K=<linux-6.12.6 source tree>                      # a private copy: it is built in place
scripts/kernel/mkconfig.sh $K                     # configuration -> $K/.config
make -C $K -j8 ARCH=x86_64 CC="gcc -std=gnu11" \
     KCFLAGS="-Wno-error -Wno-unterminated-string-initialization" bzImage     # gcc reference build
. ~/.config/gpucc/env.sh                          # GPU environment of this machine
KREF=$K scripts/kernel/smoke.sh work              # compile with gpucc, link, boot, compare console logs
```

`smoke.sh` prints `smoke: PASS` and exits 0 when the gpucc kernel boots, every init check passes and the
console log matches. The first run also boots the all-gcc kernel once to record the reference log
(`work/boot-gcc.log`) and copies `$K` to `work/linktree` (set `KTREE` to reuse a link tree). After that a
run is about 17 s of compiling plus 15 s of linking and booting on an idle GPU; when other jobs hold the
GPU lock each of the 19 compiler invocations waits its turn and a run takes two to four minutes.

The pieces, usable on their own:

| script | does |
|---|---|
| `mkconfig.sh <tree>` | defconfig minus the options listed in the script (reason next to each group) |
| `kcompile.py --ref <tree> --list <files> --work <dir>` | compiles the files with the flags Kbuild recorded for gcc in `.<name>.o.cmd`; one gpucc run per distinct flag set; per-file `KBUILD_MODNAME` / `KBUILD_BASENAME` / `KBUILD_MODFILE` through a two-line wrapper per file; then `jumplabel_fix.py` on every object |
| `jumplabel_fix.py <objects>` | turns the jump of every default-off static branch into a NOP: the one thing Kbuild's object post-processor (objtool) does that a booting kernel cannot do without |
| `ktry.sh <dir> [<use-list>]` | puts the gpucc objects named in the list (default all) over a link tree, gcc objects elsewhere, links `bzImage`, boots it, prints `BOOT_OK` / `BOOT_FAIL` / `LINK_FAIL`; refuses to count a boot if `make` recompiled an overlaid file |
| `kbisect.sh <dir> <list>` | halves the list until one file whose gpucc object breaks the boot is left |
| `bootdiff.sh <ref log> <log>` | message-level comparison of two console logs |
| `init.c`, `mkinitrd.sh` | the init program (no libc) and its one-file initramfs |

A list of files belongs to one configuration. `kernel/jump_label.c` and `arch/x86/kernel/jump_label.c` must not be on the list of a tree with `CONFIG_JUMP_LABEL` off: they are not valid C there
(gcc refuses it as well), it is not linked, and a stale `.jump_label.o.cmd` of an earlier configuration is all that speaks for it. gpucc compiled it without a word until it
learned to refuse invalid source (docs/diagnostics.md).

Why per-file flags matter: with one `KBUILD_MODNAME` for every file the kernel registers duplicate module
parameter names and hits `WARNING`/`BUG` in `kernel/params.c`.

### Time

| | files | wall | notes |
|---|---|---|---|
| gcc 16, `make -j8 bzImage`, full build | 1,980 C + asm + link | 93.6 s | 9.0 CPU-minutes user |
| gcc 16, `make -j32 bzImage`, full build (smaller earlier configuration, 1,932 C) | | 46 s | 14.3 CPU-minutes user; includes a 5 s boot; other jobs were running |
| gpucc, 19 invocations, `--batch-size 100` | 1,977 C | 7.4 s summed compiler wall (6.6 s GPU) | the main group of 1,778 files: 4.4 s (4.0 s GPU) |
| the same as run by `kcompile.py`, idle GPU | | about 17 s | about 0.5 s of process start and device setup per invocation (measured on the earlier configuration: 16.8 s) |
| gpucc, one invocation, one flag set for all files (earlier configuration) | 1,931 C | 2.2 s (1.8 s GPU) | `--batch-size 600`; wrong `KBUILD_MODNAME` |

The per-file wrappers cost a factor of three: gpucc's shared-header cache ("Multi-PCH") only works for files
given directly on the command line, and `--batch-size` has to stay low because without it every file's
headers are tokenised separately. A way to give per-file defines inside one invocation would recover the
2.2 s figure. GPU memory in use during the build, sampled from `mem_info_vram_used`: 12.7 GB at batch 100,
14.0 GB at 150, 18.2 GB at 300; batch 600 with wrappers faults. `kcompile.py` defaults to 100.

### Configuration

`mkconfig.sh` is the definition: defconfig, minus

- subsystems the boot check does not exercise, to keep the file count down: modules, ftrace, DRM/AGP,
  sound, USB, wireless, netfilter, LSMs, NFS, KVM, the BPF syscall. None of them is known to fail with the
  current compiler; an earlier attempt at the full defconfig (2,806 files) stopped at link errors in
  tracepoints and i915 and has not been repeated;
- `UNWINDER_ORC` (frame pointers instead), `X86_KERNEL_IBT`, `DEBUG_ENTRY`: with these the kernel build runs
  objtool over the whole `vmlinux.o` or needs tables only objtool writes, and objtool cannot read gpucc
  objects: gpucc fills the gap between two functions with zero bytes, which do not decode as instructions
  ("can't find starting instruction"). One gpucc object in the link is then enough to lose objtool's work
  for the whole kernel, and it hangs in early boot. Padding with `int3` or NOPs is the next step here.

### Compiler defects found on the way (all fixed, each with a reduced test)

| symptom in the kernel | cause | test |
|---|---|---|
| NULL dereference in `ata_lookup_timeout_table` | file-scope `(const u8 []){ ... }` used as a pointer initializer gave a null pointer | `tests/hip/correct/compound_literal_array_init.c` |
| `amd_pstate` warning not printed | kernel-mode known-constant locals: look-ahead for assignments stopped after 4096 tokens | `tests/hip/kernel/known_local_far_assign.c` |
| "PMU not available due to virtualization" | `GENMASK_ULL(bitfield - 1, 0)`: `__is_constexpr` always true inside `__builtin_choose_expr`; `sizeof(struct { int:(-!!(e)); })` wrong when `e` names a member | `tests/hip/correct/is_constexpr.c` |
| "Leaving ESR disabled." | designated bit-field members in a struct initializer on the deferred path written as whole words | `tests/hip/correct/bitfield_init_deferred.c` |
| (silent) netlink policy table one element short | `extern T a[N]; T a[] = {...};` sized from the initializer | `tests/hip/correct/extern_array_then_def.c` |
| `JUMP_LABEL=y`: hang before the first message | static-branch asm operand empty for `&(&obj.member)->key`, `&(&arr[i])->key`; inline wrappers of the asm helper not inlined; default-off jumps never turned into NOPs | `tests/hip/kernel/static_branch_operands.c`, `scripts/kernel/jumplabel_fix.py` |
| KASLR: jump through a pointer relocated twice | struct initializer on the deferred path emitted the relocations of its first members twice when it met a designator it did not know | `tests/hip/kernel/struct_init_relocs.c` + gate check for duplicate relocation slots |
| (early boot, 5-level paging / SME) | globals were read and written through absolute addresses; now RIP-relative as gcc does, `&x` stays absolute | `tests/hip/kernel/global_access.c` |

How they were found: the first by the oops; the next three by `bootdiff.sh` against the gcc kernel and then
`ktry.sh` with single files; the fifth by comparing the sizes of all data symbols in the object pairs; the
rest by `kbisect.sh` after switching one configuration option back on at a time.

Open, with reduced cases in `tests/hip/findings/`: an array element initialised twice by designators keeps
both relocations (`designated_array_override.c`; 5 slots in `drivers/hid/hid-debug.c`, wrong under KASLR if
those key names are ever printed); wrong code without a message for an expression nested 64 macro levels
deep (`deep_paren_nesting.c`, not from kernel code). And 11 objects whose symbol *size* (not storage) omits
an initialised flexible array member (`init_mm`, `fontdata_8x16`, the `ata_piix` map tables).

### Known gaps in the code gpucc generates for the kernel

- A function that contains any inline assembly is not optimised at all (`opt_regalloc_warp` returns early):
  in the kernel that is 9,742 of its functions, holding 28% of all instructions (static-key tests, per-CPU
  accessors, atomics, `WARN`). Measured on the earlier, smaller configuration.
- No inlining with `-mcmodel=kernel` apart from asm helpers and their wrappers, and switch jump tables are off.
- The boot check covers boot, initcalls, the scheduler, fork/exit, pipes, anonymous and file-backed memory,
  ramfs/tmpfs/procfs/sysfs/devtmpfs, signals, Unix and UDP-loopback sockets, timers, epoll and the random
  driver. It does not cover block devices and disk file systems, real network devices, or `execve`.
