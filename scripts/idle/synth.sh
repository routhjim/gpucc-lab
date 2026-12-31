#!/usr/bin/env bash
# The synthetic experiments of docs/idle-cores.md: hand-over latency, branch break-even, plain list, cost of looking for
# idle cores, stale pointers. Run it in the machine's timing slot after `synth.sh build`.
# usage: IH_WORK=dir scripts/idle/synth.sh [build]
set -eu; cd "$(dirname "$0")"; W=$IH_WORK; mkdir -p "$W"; export IH_SPIN=1000000
gcc -O2 -c rt.c -o "$W/rt.o"
for p in branch list faults; do gcc -O3 -w -c $p.c -o "$W/$p.o"; gcc "$W/$p.o" "$W/rt.o" -o "$W/$p" -lpthread; done
for p in hop coreprobe; do gcc -O2 -w $p.c -o "$W/$p" -lpthread; done
[ "${1:-}" = build ] && exit
C=$(python3 olden.py cpus); a=(${C//,/ }); n=$(nproc --all)
sib=$(tr , - < /sys/devices/system/cpu/cpu${a[0]}/topology/thread_siblings_list | cut -d- -f2)
far=$(( (a[0] + n / 4) % (n / 2) ))      # the other chiplet, on a machine with two of them and SMT
echo "cpus $C, sibling $sib, far $far, load $(cut -d' ' -f1-3 /proc/loadavg)"
for r in 1 2 3; do echo "hop same chiplet $("$W/hop" ${a[0]} ${a[1]} 0)  sibling $("$W/hop" ${a[0]} $sib 0)  far $("$W/hop" ${a[0]} $far 0)  futex $("$W/hop" ${a[0]} ${a[1]} 1)"; done
IH_HELPERS=2 IH_CPUS=$C "$W/branch"; echo "load $(cut -d' ' -f1-3 /proc/loadavg)"
IH_HELPERS=1 IH_CPUS=$C "$W/list"; echo "load $(cut -d' ' -f1-3 /proc/loadavg)"
"$W/coreprobe" ${a[1]}
for r in 1; do IH_HELPERS=1 IH_CPUS=$C "$W/faults"; done
