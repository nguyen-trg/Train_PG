#!/usr/bin/env python3
"""Evaluate V6-A after removing only a sole local_annotation root wrapper."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from privacy_gateway.core import read_jsonl, sha256, write_json
from privacy_gateway.diagnostics import component_evaluation
from privacy_gateway.evaluation import evaluate

SOURCE = ROOT / "Data/smoke-cases.jsonl"
ORIGINAL = ROOT / "results/local-qwen35/v6a-smoke"
OUT = ROOT / "results/structured-output-v7/v6a-wrapper-diagnostic"


def unwrap_row(row):
    item = dict(row)
    if row["task"] != "local_annotation":
        return item, False
    try:
        parsed = json.loads(row.get("raw_output") or "")
    except ValueError:
        return item, False
    if isinstance(parsed, dict) and set(parsed) == {"local_annotation"} and isinstance(parsed["local_annotation"], dict):
        item["raw_output"] = json.dumps(parsed["local_annotation"], ensure_ascii=False, separators=(",", ":"))
        return item, True
    return item, False


def main():
    original = ORIGINAL / "raw-predictions.jsonl"
    state = json.loads((ORIGINAL / "run-manifest.json").read_text())
    if state["status"] != "completed" or state["raw_sha256"] != sha256(original):
        raise RuntimeError("V6-A raw predictions are incomplete or modified")
    rows = list(read_jsonl(original))
    if len(rows) != 46:
        raise RuntimeError("Expected 46 V6-A predictions")
    OUT.mkdir(parents=True, exist_ok=True)
    diagnostic_path = OUT / "diagnostic-predictions.jsonl"
    converted = []
    count = 0
    with diagnostic_path.open("w", encoding="utf-8") as dest:
        for row in rows:
            new, changed = unwrap_row(row)
            count += changed
            converted.append(new)
            dest.write(json.dumps(new, ensure_ascii=False) + "\n")
    evaluate(SOURCE, diagnostic_path, OUT / "strict-evaluation")
    component = component_evaluation(list(read_jsonl(SOURCE)), converted)
    write_json(OUT / "component-metrics.json", component)
    strict = json.loads((OUT / "strict-evaluation/metrics-by-task.json").read_text())
    summary = {"diagnostic_only": True, "original_raw_sha256": sha256(original),
               "diagnostic_predictions_sha256": sha256(diagnostic_path), "eligible_wrappers_removed": count,
               "remaining_local_schema_valid": strict["local_annotation"].get("schema_valid", 0),
               "entity_micro_f1": component["entity_micro"]["f1"],
               "invalid_reference_rate": component["invalid_reference_rate"]["local_annotation"],
               "relationship_by_group": component["relationship_by_group"],
               "note": "Only a sole local_annotation object wrapper was removed. No inner fields were repaired. Official V6-A metrics and raw predictions are unchanged."}
    write_json(OUT / "diagnostic-summary.json", summary)
    ref = ROOT / "results/structured-output-v7/v6a-reference/reference.json"
    write_json(ref, {"source": str(ORIGINAL), "raw_sha256": sha256(original),
                     "run_manifest_sha256": sha256(ORIGINAL / "run-manifest.json"),
                     "official_metrics_sha256": sha256(ORIGINAL / "strict-evaluation/metrics-summary.json")})
    print(json.dumps({"wrappers_removed": count, "local_schema_valid": summary["remaining_local_schema_valid"],
                      "entity_micro_f1": summary["entity_micro_f1"]}))


if __name__ == "__main__":
    main()
