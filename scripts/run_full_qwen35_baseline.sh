#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
python_bin=".venv/bin/python"
runner="scripts/full_qwen35_baseline.py"
run_dir="results/qwen35-08b-v6a-full/baseline-v1"

if [[ ! -f "$run_dir/freeze-manifest.json" ]]; then
  "$python_bin" "$runner" prepare
fi

for shard in $(seq 0 15); do
  "$python_bin" "$runner" run-shard --shard "$shard"
done

if [[ ! -f "$run_dir/merge-manifest.json" ]]; then
  "$python_bin" "$runner" merge
fi
if [[ ! -f "$run_dir/evaluation-manifest.json" ]]; then
  if [[ -f "$run_dir/strict-evaluation/metrics-summary.json" ]]; then
    "$python_bin" scripts/finalize_full_qwen35_baseline.py
  else
    "$python_bin" "$runner" evaluate
  fi
fi

"$python_bin" "$runner" status
