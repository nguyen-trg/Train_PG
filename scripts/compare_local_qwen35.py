#!/usr/bin/env python3
"""Compare paired V6 smoke runs on the same pinned local Qwen3.5 model."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from privacy_gateway.core import TASKS, read_jsonl, sha256, write_json

BASE = ROOT / "results/local-qwen35"


def load(version):
    folder = BASE / f"{version}-smoke"
    state = json.loads((folder / "run-manifest.json").read_text())
    rows = list(read_jsonl(folder / "raw-predictions.jsonl"))
    if state["status"] != "completed" or state["raw_sha256"] != sha256(folder / "raw-predictions.jsonl") or len(rows) != 46:
        raise RuntimeError(f"Incomplete or changed {version} smoke run")
    metrics = json.loads((folder / "strict-evaluation/metrics-by-task.json").read_text())
    component = json.loads((folder / "component-metrics.json").read_text())
    return state, rows, metrics, component


def main():
    left, left_rows, left_metrics, left_component = load("v6a")
    right, right_rows, right_metrics, right_component = load("v6b")
    for field in ("model_id", "model_revision", "model_manifest_sha256", "source_sha256"):
        if left[field] != right[field]:
            raise RuntimeError(f"Runs differ in {field}")
    old = {(r["case_id"], r["task"]): r for r in left_rows}
    new = {(r["case_id"], r["task"]): r for r in right_rows}
    if len(old) != 46 or len(new) != 46 or set(old) != set(new):
        raise RuntimeError("Paired case-task IDs do not match")
    pairs = [{"case_id": case_id, "task": task,
              "v6a_truncated": bool(old[(case_id, task)].get("truncated")),
              "v6b_truncated": bool(new[(case_id, task)].get("truncated")),
              "v6a_failure": old[(case_id, task)].get("failure"),
              "v6b_failure": new[(case_id, task)].get("failure")}
             for case_id, task in sorted(old)]
    summary = {"model_id": left["model_id"], "model_revision": left["model_revision"],
               "source_sha256": left["source_sha256"], "paired_case_tasks": len(pairs),
               "by_variant": {version: {"by_task": {task: {key: metrics[task].get(key, 0) for key in
                           ("total", "json_parse", "schema_valid", "truncated", "inference_failure")}
                           for task in TASKS}, "entity_micro_f1": component["entity_micro"]["f1"]}
                              for version, metrics, component in (("v6a", left_metrics, left_component),
                                                                   ("v6b", right_metrics, right_component))},
               "paired_cases": pairs,
               "limits": "Smoke comparison only. This model differs from the frozen Qwen2.5 baseline; no cross-model causal prompt claim."}
    write_json(BASE / "comparison.json", summary)
    lines = ["# Qwen3.5-0.8B local V6 smoke comparison", "",
             f"Pinned revision: `{left['model_revision']}`. Each prompt variant ran {len(pairs)} case-task records on the same synthetic smoke cases.", "",
             "| Variant | Task | JSON parse | Schema valid | Truncated | Inference failures |", "|---|---|---:|---:|---:|---:|"]
    for version in ("v6a", "v6b"):
        for task in TASKS:
            row = summary["by_variant"][version]["by_task"][task]
            lines.append(f"| {version} | {task} | {row['json_parse']}/{row['total']} | {row['schema_valid']}/{row['total']} | {row['truncated']}/{row['total']} | {row['inference_failure']}/{row['total']} |")
    lines += ["", "Strict raw and post-gate metrics, six relationship groups, privacy metrics, performance, and per-case outputs are in each variant's `strict-evaluation/` directory.",
              "The model differs from the frozen Qwen2.5 baseline. This small synthetic smoke set does not establish generalization.", ""]
    (BASE / "comparison.md").write_text("\n".join(lines))
    print(json.dumps({"comparison": str(BASE / "comparison.md"), "paired_case_tasks": len(pairs)}))


if __name__ == "__main__":
    main()
