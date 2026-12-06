#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

while true; do
  .venv/bin/python scripts/resume_v6_ablation.py
  .venv/bin/python scripts/collect_v6_ablation.py
  if .venv/bin/python -c 'import json,sys; s=json.load(open("results/prompt-ablation/job-status.json")); sys.exit(2 if "pending_gpu_quota" in s.values() else 0)'; then
    :
  else
    echo "Kaggle weekly GPU quota is exhausted. Rerun this script after quota resets." >&2
    exit 2
  fi
  if .venv/bin/python -c 'import json,sys; s=json.load(open("results/prompt-ablation/job-status.json")); sys.exit(0 if s.get("comparison")=="complete" else (2 if "failed" in s.values() or "push_failed" in s.values() else 1))'; then
    exit 0
  else
    code=$?
    if [ "$code" -eq 2 ]; then
      echo "A V6 job failed. Inspect results/prompt-ablation/job-status.json." >&2
      exit 2
    fi
  fi
  sleep 120
done
