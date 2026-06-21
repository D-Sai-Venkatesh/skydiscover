#!/usr/bin/env bash
# Run the FULL corpus (ALL programs in traces/sessions_full.json) through the DES
# and plot the per-program CDF of total client-side time (overall + by quartile of
# #requests). This is the default analysis: it always uses every program.
#
#   ./run_cdf.sh [profile]
#       profile defaults to qwen3-30b-a3b-4xh100
#       (also: llama-3.1-70b-4xh100, llama-3.1-8b-h100)
#
# Env overrides: GO_BIN (default "go"), PYTHON (default "python").
# Uses --light-kv: the full contexts (median ~26k, max ~178k tokens) make per-token
# KV id materialization+hashing infeasible, so KV reuse is derived from the trace
# segments (ample KV assumed). It reproduces full-mode timing where contexts are
# small enough not to evict.
set -euo pipefail

profile="${1:-qwen3-30b-a3b-4xh100}"
here="$(cd "$(dirname "$0")" && pwd)"
las="$(dirname "$here")"
trace="$las/traces/sessions_full.json"
dump="$here/${profile}_full_programs.json"
out="$here/${profile}_cdf.png"
go_bin="${GO_BIN:-go}"
py="${PYTHON:-python}"

if [ ! -s "$trace" ]; then
  echo "missing $trace -- run ./download_full_dataset.sh first" >&2
  exit 1
fi

echo ">> sim over ALL programs ($trace) [light-kv, profile=$profile]"
( cd "$las/sim" && "$go_bin" run . --picker=fcfs --trace="$trace" --profile="$profile" \
    --concurrent=64 --max-batch=8 --block-size=16 --light-kv --seed=1 \
    --dump-programs="$dump" )

"$py" "$here/plot_programs_cdf.py" --in "$dump" --out "$out" \
    --title "$profile -- full corpus (all programs)"
echo ">> wrote $out"
