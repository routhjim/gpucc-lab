#!/bin/bash
# Run a batch of language-model requests on the same GPU that gpucc uses, with the GPU to itself.
#
# The model steps of this repository (scripts/hints/hints.py, scripts/llmrw/llmrw.py) are offline:
# "prompts" writes one prompt file per function, "ask" sends every pending prompt to an endpoint and
# stores the replies, "check"/"merge" verify them later with the compiler. So all model work can be
# queued and done in one window:
#
#   1. take the GPU lock that every gpucc process takes ($GPUCC_GPU_LOCK): running compiles finish,
#      new ones wait;
#   2. check that the GPU really is free (no other user holds memory on it);
#   3. start the model server, wait until it answers;
#   4. run the queued "ask" commands;
#   5. stop the server, wait until its GPU memory is back, release the lock.
#
# usage:
#   gpu_batch.sh --start "<command that starts the model server>" \
#                --ready-url http://127.0.0.1:PORT/v1/models \
#                [--stop "<command that stops it>"]      (default: signal the --start process group)
#                [--max-idle-mb 1500]   most GPU memory that may be in use before the model is started
#                [--ready-timeout 600] [--dry-run]
#                -- <command> [args...]                  the queue: run once the server is ready
#
# The queue is one command; give a script to run several, for example
#   -- sh -c 'python3 scripts/hints/hints.py ask zlib --endpoint $EP --model $M &&
#             python3 scripts/llmrw/llmrw.py ask scripts/llmrw/examples/units.json --endpoint $EP --model $M'
#
# Notes
# - While the batch holds the lock, a gpucc started by someone else waits inside its own start-up;
#   a caller that wraps gpucc in `timeout N` will see a timeout. Run batches when no test runs are
#   in flight, or keep them short.
# - Nothing here starts a model unless --start is given, and the script refuses to start one when
#   the GPU is not idle: over-committing GPU memory on the AMD driver does not fail, it spills into
#   system RAM.
set -u
START=""; STOP=""; READY=""; MAXIDLE=1500; RTO=600; DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --start) START=$2; shift 2;;
    --stop) STOP=$2; shift 2;;
    --ready-url) READY=$2; shift 2;;
    --max-idle-mb) MAXIDLE=$2; shift 2;;
    --ready-timeout) RTO=$2; shift 2;;
    --dry-run) DRY=1; shift;;
    --) shift; break;;
    *) echo "gpu_batch: unknown option $1" >&2; exit 2;;
  esac
done
[ $# -gt 0 ] || { echo "gpu_batch: no queue command after --" >&2; exit 2; }
LOCK=${GPUCC_GPU_LOCK:-$HOME/.cache/gpucc-gpu.lock}

vram_used_mb() {   # largest "used" figure over the GPUs that report one
  local best=0 f v
  for f in /sys/class/drm/card*/device/mem_info_vram_used; do
    [ -r "$f" ] || continue
    v=$(( $(cat "$f") / 1048576 )); [ "$v" -gt "$best" ] && best=$v
  done
  echo "$best"
}

exec 9>>"$LOCK" || { echo "gpu_batch: cannot open $LOCK" >&2; exit 2; }
echo "gpu_batch: waiting for the GPU lock ($LOCK)"
flock 9
echo "gpu_batch: lock held"
# The previous lock holder's memory can take a moment to come back after it exits.
for i in $(seq 1 30); do used=$(vram_used_mb); [ "$used" -le "$MAXIDLE" ] && break; sleep 1; done
if [ "$used" -gt "$MAXIDLE" ]; then
  echo "gpu_batch: processes on the GPU:" >&2
  for p in /proc/[0-9]*; do grep -qs "amdgpu\|kfd\|renderD" $p/maps 2>/dev/null && echo "  $(basename $p) $(tr '\0' ' ' < $p/cmdline 2>/dev/null | cut -c1-100)" >&2; done
  echo "gpu_batch: $used MB of GPU memory is in use by something that does not take the lock (limit $MAXIDLE MB); not starting a model" >&2
  exit 3
fi
if [ $DRY = 1 ]; then echo "gpu_batch: dry run: GPU idle at $used MB; would start: ${START:-<nothing>} ; then run: $*"; exit 0; fi

SRV=""
cleanup() {
  if [ -n "$STOP" ]; then sh -c "$STOP" || true
  elif [ -n "$SRV" ]; then kill -TERM -- "-$SRV" 2>/dev/null || kill -TERM "$SRV" 2>/dev/null; fi
  [ -n "$SRV" ] && wait "$SRV" 2>/dev/null
  for i in $(seq 1 120); do [ "$(vram_used_mb)" -le "$MAXIDLE" ] && break; sleep 1; done
  echo "gpu_batch: GPU memory in use after the batch: $(vram_used_mb) MB; releasing the lock"
}
trap cleanup EXIT
if [ -n "$START" ]; then
  setsid sh -c "$START" &      # the model server never inherits the lock descriptor's semantics: it is not gpucc
  SRV=$!
  if [ -n "$READY" ]; then
    echo "gpu_batch: waiting for $READY"
    ok=0
    for i in $(seq 1 "$RTO"); do
      curl -fsS -m 2 "$READY" >/dev/null 2>&1 && { ok=1; break; }
      kill -0 "$SRV" 2>/dev/null || break
      sleep 1
    done
    [ $ok = 1 ] || { echo "gpu_batch: the server did not become ready" >&2; exit 4; }
  fi
fi
echo "gpu_batch: running the queue"
"$@"
rc=$?
echo "gpu_batch: queue finished with status $rc"
exit $rc
