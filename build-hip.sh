#!/bin/bash
# Build gpucc against ROCm/HIP (AMD).
#   ./build-hip.sh                 build what is out of date (all pieces in parallel), then link
#   ./build-hip.sh <unit>...       rebuild the named units (frontend arch_abc arch_d main) even if up to
#                                  date, plus whatever else is out of date; <unit>.<PART> names one piece
#   ./build-hip.sh link            only link
# OPT= overrides the optimisation level, EXTRA= adds flags, BUILD= selects the output directory.
# SKIP="<unit>..." links the named units as they were last built, even if out of date: for example
# SKIP=arch_abc while working on code that the default back end (arch_d) shares with the other three,
# whose one indivisible piece takes longest. Build without SKIP before relying on those units.
#
# A unit is one src/<unit>.cu. Its host side is compiled once. Its device side is compiled once per
# part listed in PARTS_<unit> (see src/build_parts.cuh), all at the same time, and the pieces are
# linked into the unit's single device image, which is then stored in the host object: the same
# result as one "clang -c" of the file, in a fraction of the time. A piece is rebuilt when a file it
# included last time (its .d file), this script or its command line changed.
set -e
cd "$(dirname "$0")"
# ROCM: root of a ROCm SDK (contains lib/llvm/bin/clang++, include/hip, lib/libamdhip64.so).
# TOOLCHAIN (optional): a conda-style GCC toolchain to take libstdc++ and the sysroot from.
R=${ROCM:?set ROCM to the ROCm SDK root}
T=${TOOLCHAIN:-}
ARCH=${GPU_ARCH:-gfx1100}
LLVM="$R/lib/llvm/bin"
CXX="$LLVM/clang++"
COMMON="--rocm-path=$R --rocm-device-lib-path=$R/lib/llvm/amdgcn/bitcode"
if [ -n "$T" ]; then
  GCCDIR=$(ls -d $T/lib/gcc/x86_64-conda-linux-gnu/* | tail -1)
  COMMON="$COMMON --gcc-install-dir=$GCCDIR --sysroot=$T/x86_64-conda-linux-gnu/sysroot"
fi
FLAGS="-x hip --offload-arch=$ARCH $COMMON -std=c++17 ${OPT:--O3} -mavx2 -Ihip-compat -isystem $R/include -DGPUCC_HIP=1 -Wno-everything ${EXTRA}"
B=${BUILD:-build-hip}; mkdir -p $B

UNITS="frontend arch_abc arch_d main"
# Device pieces of each unit (names from src/build_parts.cuh). ALL: one piece, the whole file.
# NONE: the unit has no device code.
PARTS_frontend="HOST PP_VFS PP_SKEL PP_EXP"
PARTS_arch_abc="ALL"
PARTS_arch_d="HOST MISC DECL DECL2 CG_ASM OPT VREG"
PARTS_main="NONE"
# ROCm clang 22 crashes in code generation for k_pp_expand_misses (src/gpu_preprocess.cuh) at -O2 and
# -O3: "Post-RA pseudo instruction expansion pass" hits a copy it cannot lower. The AMDGPU load/store
# vectorizer produces that copy; turning that one pass off for the preprocessor object avoids the
# crash and keeps the rest of -O3.
FLAGS_frontend="-mllvm -amdgpu-load-store-vectorizer=0"
# Device code only. ROCm clang 22 can place a vector-register write of its register allocator in front
# of the instruction that re-enables the lanes of a wave at the top of a block; the lanes that join
# there (all of them, at a loop exit) then read a stale register (docs/amd-toolchain.md). It happens
# when the allocator for scalar registers has put a copy of its own at the top of that block, which
# the basic allocator never does: it costs about 2.5% of gpucc's GPU time on SQLite.
# SGPR_RA=greedy gives clang's default back. Every device object is also checked for the one form of
# the defect that can be recognised for certain (scripts/check_exec_join.py; EXEC_JOIN_CHECK=0 skips it).
# Second guard: the same clang drops the EXEC restore of an inner join when only fences or wave barriers
# stand between it and the outer one, and the vector allocator then writes registers there that the
# lanes outside the inner region never get. -amdgpu-remove-redundant-endcf=false keeps every restore.
# DEVICE_CLANG=<clang++> compiles the device code with another clang, such as the repaired one that
# tools/rocm-clang/build.sh makes; it needs neither guard: add SGPR_RA=greedy. KEEP_ENDCF= turns the second one off.
[ -n "$DEVICE_CLANG" ] && ENDCF= || ENDCF="-mllvm -amdgpu-remove-redundant-endcf=false"
DEVFLAGS="-mllvm -sgpr-regalloc=${SGPR_RA:-basic} ${KEEP_ENDCF-$ENDCF}"

force=" $* "
[ "$force" = " link " ] && UNITS=
for a in "$@"; do
  case " link $UNITS " in *" ${a%%.*} "*) ;; *) echo "unknown unit: $a (units: $UNITS)" >&2; exit 2 ;; esac
done

# stale <output> <command>: true unless <output> was built by <command> and is newer than its inputs.
stale() {
  [ -f "$1" ] && [ -f "$1.d" ] && [ "$(cat "$1.cmd" 2>/dev/null)" = "$2" ] || return 0
  local f
  for f in "${BASH_SOURCE##*/}" $(sed -e 's/^[^:]*: *//' -e 's/ *\\$//' "$1.d"); do [ "$f" -nt "$1" ] && return 0; done
  return 1
}

# The same script finds a third defect: a copy by the vector allocator between the two instructions that switch
# all lanes on and off, which destroys scalars (return addresses too) that a caller keeps in the other lanes.
# Such a piece is compiled again with the basic vector allocator, which makes no copies; slower code, but right.

# exec_join_ok <name> <device object>: true unless scripts/check_exec_join.py finds a defect in it.
exec_join_ok() {
  [ "${EXEC_JOIN_CHECK:-1}" != 0 ] && [ -x $LLVM/llvm-objdump ] && command -v python3 >/dev/null || return 0
  $LLVM/llvm-objdump -d --no-show-raw-insn $2 | python3 scripts/check_exec_join.py > $B/$1.xj 2>&1 && return 0
  { echo "$1: device code that reads a stale register or changes its caller's lanes (docs/amd-toolchain.md):"; grep -v ' check: ' $B/$1.xj; } >&2
  return 1
}

# piece <unit> <name> <output> <selection> <flags...>: one compiler run, skipped when its output is up
# to date. <selection> says which side and part of the unit this is.
piece() {
  local u=$1 name=$2 out=$3 per=FLAGS_$1 pre cc=$CXX; case $4 in --cuda-device-only*) cc=${DEVICE_CLANG:-$CXX} ;; esac
  pre="$cc $FLAGS ${!per} $4"; shift 4
  # (cc1's own dependency options: the driver's -MMD is ignored for device-only compiles)
  local cmd="$pre $* -Xclang -dependency-file -Xclang $out.d -Xclang -MT -Xclang $out -c src/$u.cu"
  local pp="$pre -E -P src/$u.cu"
  case "$force" in *" $u "*|*" $name "*) ;; *)
    stale $out "$cmd" || return 0
    # An input changed. If this piece's preprocessed source did not (the edit is in code that this
    # piece leaves out), the old output is still right.
    if [ -f $out ] && [ "$(cat $out.cmd 2>/dev/null)" = "$cmd" ] && [ "$($pp 2>/dev/null | md5sum)" = "$(cat $out.pp 2>/dev/null)" ]; then
      touch $out; echo "$name unchanged"; return 0
    fi ;;
  esac
  rm -f $out $out.cmd $B/$u.o
  $pp 2>/dev/null | md5sum > $out.pp.tmp
  if /usr/bin/time -f "$name: %es %MKB" $cmd -o $out.tmp 2> $B/$name.log &&
     { case $out in *.dev.o) exec_join_ok $name $out.tmp || {
         echo "$name: again with -vgpr-regalloc=basic" >&2
         /usr/bin/time -f "$name: %es %MKB (basic vector allocator)" $cmd -mllvm -vgpr-regalloc=basic -o $out.tmp 2> $B/$name.log && exec_join_ok $name $out.tmp; } ;; esac; }; then
    # Dated from before the compiler started, so that an edit made while it ran counts as newer.
    touch -r $out.pp.tmp $out.tmp
    echo "$cmd" > $out.cmd; mv $out.pp.tmp $out.pp; mv $out.tmp $out
  else
    rm -f $out.tmp
  fi
  echo "$name rc=$([ -f $out ] && echo 0 || echo 1) $(tail -1 $B/$name.log)"
}

# The pieces of one unit, in parallel; then the device pieces become one image inside the host object.
unit() {
  local u=$1 parts=PARTS_$1 p devs= gpubin=
  : > $B/empty.hipfb
  for p in ${!parts}; do
    [ $p = NONE ] && break
    # -S -Xclang -emit-obj: stop after the compiler proper and keep its relocatable device object
    # (plain -c would also link and bundle it, one image per piece).
    piece $u $u.$p $B/$u.$p.dev.o "--cuda-device-only $DEVFLAGS $([ $p = ALL ] || echo -DGPUCC_PARTS=GPUCC_PART_$p)" -S -Xclang -emit-obj &
    devs="$devs $B/$u.$p.dev.o"
  done
  # The host object is compiled with an empty device image so that it need not wait for the pieces.
  [ -n "$devs" ] && gpubin="-Xclang -fcuda-include-gpubinary -Xclang $B/empty.hipfb"
  piece $u $u.host $B/$u.host.o --cuda-host-only $gpubin &
  wait
  for p in $devs $B/$u.host.o; do [ -f $p ] || return 1; done
  [ -f $B/$u.o ] && [ "$(cat $B/$u.parts 2>/dev/null)" = "$devs" ] && return 0
  rm -f $B/$u.o; echo "$devs" > $B/$u.parts
  if [ -z "$devs" ]; then cp $B/$u.host.o $B/$u.o; return; fi
  # What "clang -c" does after compiling the device side: link it into a shared object, wrap that in
  # an offload bundle, and embed the bundle in the host object's .hip_fatbin section.
  $LLVM/lld -flavor gnu -m elf64_amdgpu --no-undefined -shared -o $B/$u.dev.out $devs || return 1
  # Every kernel the host object can launch (it has a stub function and a handle named like the
  # kernel) must be in the image.
  local n m
  n=$($LLVM/llvm-nm $B/$u.host.o | grep -c ' [TtW] .*__device_stub__')
  m=$(comm -12 <($LLVM/llvm-nm $B/$u.host.o | awk '$2 ~ /^[DdVBb]$/ {print $3}' | sort -u) \
               <($LLVM/llvm-nm $B/$u.dev.out | awk '$2 == "T" {print $3}' | sort -u) | wc -l)
  [ $n = $m ] || { echo "$u: $((n - m)) kernel(s) missing from the device image: is every part named in the sources listed in PARTS_$u?" >&2; return 1; }
  $LLVM/clang-offload-bundler -type=o -bundle-align=4096 -targets=host-x86_64-unknown-linux-gnu,hipv4-amdgcn-amd-amdhsa--$ARCH \
      -input=/dev/null -input=$B/$u.dev.out -output=$B/$u.hipfb &&
  $LLVM/llvm-objcopy --update-section .hip_fatbin=$B/$u.hipfb $B/$u.host.o $B/$u.o.tmp && mv $B/$u.o.tmp $B/$u.o
}

for u in $UNITS; do
  case " $SKIP " in *" $u "*) [ -f $B/$u.o ] && { echo "$u skipped"; continue; } ;; esac
  unit $u &
done
wait
objs=$(echo $B/{frontend,arch_abc,arch_d,main}.o)
for o in $objs; do [ -f $o ] || { echo "not linked: $o missing (see $B/*.log)" >&2; exit 1; }; done
relink=
for o in $objs; do [ $o -nt $B/gpucc ] && relink=1; done
if [ -n "$relink" ] || [ "$force" = " link " ]; then
  $CXX $COMMON --hip-link $objs -o $B/gpucc -L$R/lib -lamdhip64 -lpthread -ldl -Wl,-rpath,$R/lib -Wl,--export-dynamic-symbol=pthread_create -Wl,--wrap=hipLaunchKernel -Wl,--build-id=sha1 && echo LINKED
else
  echo "up to date"
fi
for f in 34 10 4; do   # the run-time libraries (gpucc looks for them next to itself)
  [ $B/libgpucc_ptr32_${f}g.a -nt runtime/gpucc_ptr32.c ] || { runtime/build.sh "$B" || exit 1; break; }
done
[ $B/gpucc-client -nt src/gpucc_client.c ] || gcc -O2 src/gpucc_client.c -o $B/gpucc-client
# The run-time libraries gpucc links into programs that use them: GPU offload and -fidle-cores.
[ -f $B/libgpucc_offload.o ] && [ -f $B/libgpucc_idle.a ] && [ -z "$(find runtime -type f -newer $B/libgpucc_offload.o)" ] || runtime/build.sh $B
