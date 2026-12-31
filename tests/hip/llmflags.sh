#!/bin/bash
# The opt-in -fllm-* flags (docs/llm-flags.md), without any model. Usage: tests/hip/llmflags.sh <gpucc> <work dir>
G=$1; W=$2; T=$(dirname "$0"); H=$T/../../scripts/llmrw/examples/loops; mkdir -p "$W"; rm -f "$W"/lf_*
die() { echo "llmflags: $1"; exit 1; }
export GPUCC_LLM_TOOLS=${GPUCC_LLM_TOOLS:-$T/../../scripts}
timeout 200 $G "-fllm-rewrite=$H" $T/loops.c -lm -o $W/lf_a 2>$W/lf_a.err || die "compile with a sidecar failed"
grep -q "k_xorshift_mix" $W/lf_a.err || die "the saved rewrite was not applied"
timeout 200 $G $T/loops.c -lm -o $W/lf_c 2>/dev/null || die "plain compile failed"
[ "$($W/lf_a | awk '{print $1, $2}')" = "$($W/lf_c | awk '{print $1, $2}')" ] || die "the rewritten program prints something else"
sed 's/k_xorshift_mix(uint32_t/k_xorshift_mix( uint32_t/; s/x ^= x << 13/x ^= x << 14/' $T/loops.c > $W/loops.c
cmp -s $T/loops.c $W/loops.c && die "the test no longer edits the function"
timeout 200 $G "-fllm-rewrite=$H" -c $W/loops.c -o $W/lf_s.o 2>$W/lf_s.err || die "compile with a stale entry failed"
grep -q "stale" $W/lf_s.err || die "a stale entry was not reported"
GPUCC_LLM_CONF=/nonexistent timeout 60 $G -fllm-update=x.json 2>$W/lf_u.err && die "update without a configured model did not fail"
grep -q "needs a model" $W/lf_u.err || die "wrong message without a configured model"
timeout 60 $G -fllm-other $T/loops.c 2>/dev/null && die "an unknown -fllm- option was accepted"
exit 0
