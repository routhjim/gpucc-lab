#!/bin/bash
# Run one command that uses the GPU (gpucc, or a program of the -fgpu-offload run-time) for the test
# and benchmark scripts: one at a time on the GPU, with a time limit, and on record.
#
# Usage: tests/hip/grun.sh <seconds> <command> [arguments...]
#
#  - One GPU user at a time: an exclusive flock on $GPUCC_GPU_LOCK for the run (default
#    ${XDG_CACHE_HOME:-~/.cache}/gpucc-gpu.lock; GPUCC_GPU_LOCK=none: no lock). Two cases:
#      * the command is a gpucc that takes that lock itself (a set-up that preloads a lock library
#        into every process named gpucc, with GPUCC_GPU_LOCK set): it is run as it is, preload
#        library included, and this script only watches it. While the process is queued for the lock
#        (visible in /proc/locks) the clock of the time limit does not run.
#      * anything else (a gpucc without such a library, a test program of the offload run-time): this
#        script holds the lock around the command. The command must be the GPU user itself, not a
#        script that starts gpucc.
#  - The time limit covers the command only. The wait for the lock is measured separately; where this
#    script takes the lock it is limited by GPUCC_LOCK_WAIT_MAX (default 3600 s).
#  - At the time limit the command gets SIGABRT (where core dumps are collected, `coredumpctl info
#    <pid>` then shows where a hung process was), and SIGKILL ten seconds later.
#  - Exit status: the command's; 124 = it ran into the time limit (or was stopped by the lock
#    library's own watchdog); 125 = the lock was not free within GPUCC_LOCK_WAIT_MAX (a problem of
#    the test set-up, not of the command).
#  - With GPUCC_RUN_LOG=<directory>: one line per run in <directory>/invocations.tsv
#        time  status  exit  signal  lock-wait-s  run-s  directory  command
#    (status: ok / restarted = ok after gpucc started itself again because the GPU run-time crashed
#    while starting / fail = non-zero exit / crash = died on a signal or reported a GPU error /
#    timeout / lock-timeout), and for every run that did not end well a block in <directory>/failures.log with the
#    last lines of its stderr and the other processes that had the GPU open at that moment.
lim=$1; shift
lock=${GPUCC_GPU_LOCK:-${XDG_CACHE_HOME:-$HOME/.cache}/gpucc-gpu.lock}
us() { echo $(( ${EPOCHREALTIME/[.,]/} )); }     # microseconds
t_wait=$(us)
# does the command take the lock by itself?
self=0
if [ "$lock" != none ] && [ -n "$GPUCC_GPU_LOCK" ]; then
  case ":${LD_PRELOAD:-}:" in *gpulock*)
    exe=$(command -v -- "$1" 2>/dev/null)
    [ -n "$exe" ] && [ "$(basename "$(readlink -f "$exe")")" = gpucc ] && self=1 ;;
  esac
fi
# if this script is killed from outside, the command must not live on holding the GPU
pd=; command -v setpriv >/dev/null 2>&1 && pd="setpriv --pdeathsig KILL"
errf=; rc=; lockto=0
if [ -n "$GPUCC_RUN_LOG" ]; then mkdir -p "$GPUCC_RUN_LOG"; errf=$(mktemp "$GPUCC_RUN_LOG/.err.XXXXXX"); fi
if [ $self = 1 ]; then
  st=$(mktemp "${TMPDIR:-/tmp}/grun.XXXXXX")
  if [ -n "$errf" ]; then $pd "$@" <&0 2> "$errf" & else $pd "$@" <&0 & fi
  pid=$!
  ( # the watcher: time runs only while the command is not queued for the lock
    acq=
    while kill -0 $pid 2>/dev/null; do
      if grep -q "^[0-9]*: *-> FLOCK .* $pid " /proc/locks 2>/dev/null; then acq=
      else
        [ -z "$acq" ] && { acq=$(us); echo $acq > $st; }
        if [ $(( $(us) - acq )) -ge $(( lim * 1000000 )) ]; then
          echo timeout > $st.to; kill -ABRT $pid 2>/dev/null; sleep 10; kill -KILL $pid 2>/dev/null; break
        fi
      fi
      sleep 0.1
    done ) 9>&- &
  wpid=$!
  wait $pid; rc=$?
  t1=$(us)
  kill $wpid 2>/dev/null; wait $wpid 2>/dev/null
  t0=$(cat $st 2>/dev/null); [ -n "$t0" ] || t0=$t_wait
  [ -e $st.to ] && rc=124
  rm -f $st $st.to
  [ -n "$errf" ] && cat "$errf" >&2
else
  if [ "$lock" != none ]; then
    mkdir -p "$(dirname "$lock")" 2>/dev/null
    exec 9>>"$lock"
    flock -w "${GPUCC_LOCK_WAIT_MAX:-3600}" 9 || { rc=125; lockto=1; }
  fi
  t0=$(us)
  if [ -z "$rc" ]; then
    if [ -n "$errf" ]; then timeout -s ABRT -k 10 "$lim" $pd "$@" 9>&- 2> "$errf"; rc=$?; cat "$errf" >&2
    else timeout -s ABRT -k 10 "$lim" $pd "$@" 9>&-; rc=$?; fi
  fi
  t1=$(us)
fi
[ -n "$GPUCC_RUN_LOG" ] || exit $rc
sig=0; st=ok
if [ $lockto = 1 ]; then st=lock-timeout
elif [ $rc = 124 ] || [ $rc = 137 ]; then st=timeout
elif [ $rc -gt 128 ]; then sig=$((rc - 128)); st=crash
elif [ $rc != 0 ]; then st=fail; fi
if [ $st = fail ] && [ -n "$errf" ] && grep -q 'HSA_STATUS\|\[CUDA ERROR\]' "$errf"; then st=crash; fi
# gpucc started itself again after the GPU run-time crashed while starting (docs/amd-toolchain.md):
# the run is good, and it is counted
if [ $st = ok ] && [ -n "$errf" ] && grep -q '^gpucc: the GPU run-time .*starting again, once' "$errf"; then st=restarted; fi
wait_s=$(echo "($t0 - $t_wait) / 1000000" | bc -l); run_s=$(echo "($t1 - $t0) / 1000000" | bc -l)
printf '%s\t%s\t%d\t%d\t%.3f\t%.3f\t%s\t%s\n' "$(date +%H:%M:%S)" $st $rc $sig "$wait_s" "$run_s" "$PWD" "$*" >> "$GPUCC_RUN_LOG/invocations.tsv"
if [ $st != ok ] && [ $st != restarted ]; then
  {
    printf -- '---- %s  %s  exit %d%s  lock wait %.1f s  run %.2f s (limit %s s)\n' "$(date +%H:%M:%S)" $st $rc "$([ $sig != 0 ] && echo " (SIG$(kill -l $sig 2>/dev/null))")" "$wait_s" "$run_s" "$lim"
    echo "     $*"
    [ -n "$errf" ] && grep -v 'is dangerous\|not implemented and will' "$errf" | tail -${GPUCC_RUN_TAIL:-12} | cut -c1-400 | sed 's/^/     | /'
    # who else had the GPU open (AMD: /dev/kfd): a process outside the lock explains an out-of-memory error
    for d in /proc/[0-9]*; do
      [ "$d" = /proc/$$ ] && continue
      # (gpucc processes that take the lock themselves are in the queue behind this run: not listed)
      [ $self = 1 ] && [ "$(cat $d/comm 2>/dev/null)" = gpucc ] && continue
      if ls -l $d/fd 2>/dev/null | grep -q '/dev/kfd'; then echo "     other GPU user: pid ${d#/proc/} $(tr '\0' ' ' < $d/cmdline 2>/dev/null | cut -c1-160)"; fi
    done
  } >> "$GPUCC_RUN_LOG/failures.log"
fi
[ -n "$errf" ] && rm -f "$errf"
exit $rc
