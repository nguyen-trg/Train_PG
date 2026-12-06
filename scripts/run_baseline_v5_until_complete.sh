#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

while true; do
  .venv/bin/python scripts/resume_baseline_v5.py
  if .venv/bin/python -c 'import json,sys; p=json.load(open("results/baseline/baseline-v5-001-progress.json")); s=p["by_status"]; sys.exit(2 if s.get("failed",0) else (0 if s.get("shard_downloaded",0)==8 else 1))'; then
    break
  else
    code=$?
    if [ "$code" -ne 1 ]; then
      echo "Baseline shard failed; inspect results/baseline/baseline-v5-001-progress.json" >&2
      exit "$code"
    fi
  fi
  sleep 120
done

.venv/bin/python scripts/finalize_baseline_v5.py --run-id baseline-v5-001 --shard-count 8
