#!/bin/bash
# run.sh start|stop|status [compiler directory]: the scout without a babysitter. Three units: prompts, requests, checks.
# Needs <worktree>/.t/env.sh (LLMRW_TMP, SAN_CC, gpucc's environment) and .t/q/programs.json. Accepted rewrites: $NEMO_ACCEPTED, one line each.
W=$(cd "$(dirname "$0")/../../.." && pwd); cd "$W" || exit 2; Q=.t/q; U="nemo-prepare nemo-sender nemo-check"
unit() { systemd-run --user --collect -q --unit "$1" -p MemoryMax=10G -p MemorySwapMax=0 -p Nice=10 -p WorkingDirectory="$W" bash -c ". .t/env.sh; export GPUCC=$W/.t/frozen/gpucc ROUNDS=2 JOBS=4 BENCH_CPU=$3 NEMO_ACCEPTED=\${NEMO_ACCEPTED:-$W/../tools/NEMO-ACCEPTED.md}; exec $2 >> $Q/$1.log 2>&1"; }
case "$1" in
start) rm -f $Q/stop; P=scripts/llmrw/hunt
  unit nemo-sender "python3 $P/sender.py $Q" 1; unit nemo-check "python3 $P/check.py $Q/programs.json $Q" 9; unit nemo-prepare "python3 $P/prepare.py $Q/programs.json $Q" 11;;
stop) touch $Q/stop; systemctl --user stop nemo-prepare 2>/dev/null; echo "sender and checker end after what they are doing";;
esac
for u in $U; do echo "$u: $(systemctl --user is-active $u)"; done
echo "waiting $(ls $Q/todo 2>/dev/null | wc -l), answered $(ls $Q/replies 2>/dev/null | wc -l), checked $(ls $Q/checked 2>/dev/null | wc -l), accepted $(grep -c '"result": "accepted"' $Q/results.jsonl 2>/dev/null)"; tail -1 $Q/log.jsonl | cut -c1-200
