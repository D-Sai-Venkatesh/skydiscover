#!/usr/bin/env bash
# Re-download all 39 Exgentic/agent-llm-traces shards (~940MB) and rebuild the
# full-corpus trace traces/sessions_full.json (ALL ~1781 programs).
#
# You normally DON'T need this: traces/sessions_full.json is committed. Run it only
# to regenerate the trace (e.g. after changing make_trace.py, or with a different
# --program-key). Env: PYTHON (default "python").
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
las="$(dirname "$here")"
raw="$las/traces/raw_full"
py="${PYTHON:-python}"
base="https://huggingface.co/datasets/Exgentic/agent-llm-traces/resolve/main/data"

mkdir -p "$raw"
echo ">> downloading 39 shards to $raw (~940MB)"
for i in $(seq -w 0 38); do
  f="train-000${i}-of-00039.parquet"
  if [ ! -s "$raw/$f" ]; then
    curl -sS -L --max-time 180 -o "$raw/$f" "$base/$f" && echo "   $f"
  fi
done

echo ">> rebuilding traces/sessions_full.json (program=session_id)"
"$py" "$las/make_trace.py" --raw-dir "$raw" --program-key session_id \
    --out "$las/traces/sessions_full.json"
echo ">> done. (rm -rf $raw to reclaim ~940MB)"
