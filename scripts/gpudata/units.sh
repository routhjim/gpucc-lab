#!/bin/bash
# units.sh install|start|stop|status: the data set grows as two systemd user units that need nobody.
#   gpudata-write: asks the language model for units (one request at a time, 30 unmeasured units at most)
#   gpudata-label: measures them (label.py), .t/run/labels.jsonl gets one line for each
# A GPU fault in the kernel log stops both and leaves .t/run/GPUFAULT; look first, then delete that file to allow a new start.
set -eu
W=$(cd "$(dirname "$0")/../.." && pwd); D=$W/.t/run; U=~/.config/systemd/user; C=${CORPUS:-$HOME/src/gpucc-gpudata/corpus/examples.jsonl}
case ${1:-} in
install)
  mkdir -p "$U" "$D" "$W/.t/w"
  unit() { cat > "$U/gpudata-$1.service" <<X
[Unit]
Description=gpudata: $2
ConditionPathExists=!$D/GPUFAULT
StartLimitIntervalSec=3600
StartLimitBurst=6
[Service]
WorkingDirectory=$W
Environment=TMPDIR=$W/.t/w
ExecStartPre=/bin/rm -f $D/STOP
ExecStart=/bin/bash -c '. ~/.config/gpucc/env.sh; exec python3 $3'
Restart=on-failure
RestartSec=120
Nice=12
MemoryMax=6G
MemorySwapMax=0
StandardOutput=append:$W/.t/$1.log
StandardError=append:$W/.t/$1.log
[Install]
WantedBy=default.target
X
  }
  unit write "a language model writes units for the GPU data set" "scripts/gpudata/gen.py .t/run $C"
  unit label "units are checked and timed on CPU and GPU" "scripts/gpudata/label.py .t/run"
  systemctl --user daemon-reload ;;
start) systemctl --user enable --now gpudata-write gpudata-label ;;
stop) systemctl --user disable --now gpudata-write gpudata-label ;;
status) systemctl --user --no-pager status gpudata-write gpudata-label | grep -E "gpudata|Active"; [ -e "$D/GPUFAULT" ] && cat "$D/GPUFAULT"; (cd "$W"; python3 scripts/gpudata/label.py .t/run --stats) ;;
*) echo "units.sh install|start|stop|status"; exit 2 ;;
esac
