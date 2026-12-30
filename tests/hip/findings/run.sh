#!/bin/bash
# Small reproducers for gpucc defects found by the benchmark suites (docs/suites-amd.md).
# Usage: tests/hip/findings/run.sh [path-to-gpucc]
# Prints, per case, whether the gpucc-built program behaves like the gcc -O1 one. These are known
# failures, so this script is not part of regress.sh; a case moves there once it is fixed.
cd "$(dirname "$0")"
G=${1:-$PWD/../../../build-hip/gpucc}
W=$(mktemp -d "${TMPDIR:-/tmp}/gpucc-findings-XXXXXX"); trap 'rm -rf "$W"' EXIT
# A line continuation written as backslash CR LF (Rodinia backprop has DOS line endings).
printf '#include <stdio.h>\r\n#define SUM 1 + \\\r\n    2\r\nint main(void) { printf("%%d\\n", SUM); return 0; }\r\n' > "$W/crlf_continuation.c"
bad=0
for src in *.c "$W/crlf_continuation.c"; do
  n=$(basename "$src" .c)
  gcc -O1 -w "$src" -o "$W/$n.gcc" -lm -pthread || continue
  exp=$("$W/$n.gcc" 2>&1; echo "exit $?")
  if ! timeout 120 "$G" -c "$src" -o "$W/$n.o" > "$W/$n.log" 2>&1; then
    echo "FAIL  $n: gpucc does not compile it"; bad=$((bad+1)); continue
  fi
  if ! gcc "$W/$n.o" -o "$W/$n.gpu" -lm -pthread 2> "$W/$n.ld"; then
    echo "FAIL  $n: link: $(grep -m1 'undefined reference' "$W/$n.ld" | sed 's/.*undefined/undefined/')"; bad=$((bad+1)); continue
  fi
  got=$(timeout 20 "$W/$n.gpu" 2>&1 | tr -d '\0'; echo "exit ${PIPESTATUS[0]}")
  if [ "$exp" = "$got" ]; then echo "ok    $n"; else
    echo "FAIL  $n"; echo "        gcc:   $(echo "$exp" | tr '\n' ' ')"; echo "        gpucc: $(echo "$got" | tr '\n' ' ')"; bad=$((bad+1)); fi
done
echo "$bad failing"
