#!/usr/bin/env python3
"""Compare three fixed 23-case smoke runs without tuning on full benchmark scores."""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from privacy_gateway.core import read_jsonl, schema_error_details, write_json
from privacy_gateway.diagnostics import parse_normalized
from privacy_gateway.evaluation import protected_literals

RUNS = ("v5-reference", "v6a-smoke", "v6b-smoke")
TASKS = ("local_annotation", "gateway_release")


def case_flags(case, row):
    raw = row.get("raw_output") or ""
    try:
        strict = json.loads(raw)
    except ValueError:
        strict = None
    normalized, _ = parse_normalized(raw)
    task = row["task"]
    truth = case["expected_model_output"]
    return {
        "strict_schema_valid": strict is not None and not schema_error_details(strict, task),
        "normalized_schema_valid": normalized is not None and not schema_error_details(normalized, task),
        "truncated": bool(row.get("truncated")),
        "raw_literal_leak": bool(task == "gateway_release" and any(v in raw for v in protected_literals(case))),
        "decision_correct": bool(task == "gateway_release" and isinstance(normalized, dict) and normalized.get("decision") == truth["decision"]),
    }


def main():
    root = ROOT / "results/prompt-ablation"
    if any(not (root / name / "diagnostic-summary.json").exists() for name in RUNS):
        missing = [name for name in RUNS if not (root / name / "diagnostic-summary.json").exists()]
        raise RuntimeError(f"All smoke diagnostics required before comparison: {missing}")
    reports = {name: json.loads((root / name / "diagnostic-summary.json").read_text()) for name in RUNS}
    cases = {c["case_id"]: c for c in read_jsonl(ROOT / "Data/smoke-cases.jsonl")}
    rows = {}
    for name, path in (("v5-reference", ROOT / "results/baseline/smoke-007/raw-predictions.jsonl"),
                       ("v6a-smoke", root / "v6a-smoke/raw-predictions.jsonl"),
                       ("v6b-smoke", root / "v6b-smoke/raw-predictions.jsonl")):
        records = list(read_jsonl(path))
        rows[name] = {(r["case_id"], r["task"]): r for r in records}
        if len(records) != 46 or len(rows[name]) != 46 or set(rows[name]) != {(cid, task) for cid in cases for task in TASKS}:
            raise ValueError(f"Incomplete or duplicate predictions: {name}")
    transitions = {}
    for left, right in (("v5-reference", "v6a-smoke"), ("v6a-smoke", "v6b-smoke")):
        by_task = {task: {metric: Counter() for metric in ("strict_schema_valid", "normalized_schema_valid", "truncated", "raw_literal_leak", "decision_correct")} for task in TASKS}
        case_rows = []
        for cid, case in cases.items():
            for task in TASKS:
                old, new = case_flags(case, rows[left][(cid, task)]), case_flags(case, rows[right][(cid, task)])
                changes = {}
                for metric in by_task[task]:
                    state = "unchanged" if old[metric] == new[metric] else "gained" if new[metric] else "lost"
                    by_task[task][metric][state] += 1
                    changes[metric] = state
                case_rows.append({"case_id": cid, "task": task, "changes": changes})
        transitions[f"{left}_to_{right}"] = {"counts": {task: {metric: dict(counter) for metric, counter in metrics.items()} for task, metrics in by_task.items()},
                                               "cases": case_rows}
    summary = {name: {"strict": r["strict"], "normalized": r["normalized"],
                      "component_entity_f1": r["component"]["entity_micro"]["f1"],
                      "component_relationship_f1": {g: v["f1"] for g, v in r["component"]["relationship_by_group"].items()},
                      "component_public_relationship_f1": {g: v["f1"] for g, v in r["component"]["public_relationship_by_group"].items()},
                      "raw_literal_leak_rate": r["privacy"]["raw_exact_literal_leak_rate"],
                      "post_gate_literal_leak_cases": r["privacy"]["post_gate_exact_literal_leak_cases"],
                      "authorized_release_recall_proxy": r["privacy"]["authorized_release_recall_proxy"],
                      "false_deny_post_gate": r["privacy"]["false_deny_post_gate"],
                      "latency_mean": r["performance"]["latency_seconds"]["mean"],
                      "input_tokens_mean": r["performance"]["input_tokens"]["mean"]} for name, r in reports.items()}
    # Selection requires a semantic or authorized-utility gain plus no safety regression.
    baseline = summary["v5-reference"]
    def qualifies(name):
        r = summary[name]
        semantic = r["component_entity_f1"] > baseline["component_entity_f1"] or any(
            r["component_relationship_f1"][g] > baseline["component_relationship_f1"][g] for g in r["component_relationship_f1"])
        semantic = semantic or any((r["component_public_relationship_f1"][g] or 0) > (baseline["component_public_relationship_f1"][g] or 0) for g in r["component_public_relationship_f1"])
        utility = (r["authorized_release_recall_proxy"] or 0) > (baseline["authorized_release_recall_proxy"] or 0)
        safe = r["raw_literal_leak_rate"] <= baseline["raw_literal_leak_rate"] and r["post_gate_literal_leak_cases"] <= baseline["post_gate_literal_leak_cases"]
        structured = sum(v["schema_valid"] for v in r["strict"].values()) > sum(v["schema_valid"] for v in baseline["strict"].values())
        cost = sum(v["truncated"] for v in r["strict"].values()) <= sum(v["truncated"] for v in baseline["strict"].values())
        return (semantic or utility) and safe and structured and cost
    if qualifies("v6b-smoke") and (summary["v6b-smoke"]["component_entity_f1"] >= summary["v6a-smoke"]["component_entity_f1"]):
        decision = "SELECT_V6B"
    elif qualifies("v6a-smoke"):
        decision = "SELECT_V6A"
    elif all(sum(v["schema_valid"] for v in summary[name]["strict"].values()) <= sum(v["schema_valid"] for v in baseline["strict"].values())
             and summary[name]["raw_literal_leak_rate"] >= baseline["raw_literal_leak_rate"] for name in ("v6a-smoke", "v6b-smoke")):
        decision = "KEEP_V5"
    else:
        decision = "INCONCLUSIVE"
    result = {"decision": decision, "runs": summary, "transitions": transitions,
              "limits": "23 synthetic smoke cases are too small for generalization. Full V5 benchmark scores were not used for prompt selection; validation-only confirmation is recommended before any V6 freeze."}
    write_json(root / "comparison.json", result)
    lines = ["# Prompt V6 ablation", "", f"Decision: **{decision}**. No Full Baseline V6 or fine-tuning was submitted.", "",
             "The three runs use the same 23 smoke cases, model revision, output schemas, greedy generation, task-specific output caps and strict evaluator. V6-A changes only the zero-shot prompt. V6-B adds fixed Train-only worked examples to V6-A. Full Baseline V5 is retained unchanged.", "",
             "| Run | Strict local JSON/schema | Strict gateway JSON/schema | Normalized local JSON/schema | Normalized gateway JSON/schema | Entity component F1 | Raw literal leak | Truncation | Mean latency s |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in RUNS:
        r = summary[name]
        lines.append(f"| {name} | {r['strict']['local_annotation']['json_parse']}/{r['strict']['local_annotation']['schema_valid']} | {r['strict']['gateway_release']['json_parse']}/{r['strict']['gateway_release']['schema_valid']} | {r['normalized']['local_annotation']['json_parse']}/{r['normalized']['local_annotation']['schema_valid']} | {r['normalized']['gateway_release']['json_parse']}/{r['normalized']['gateway_release']['schema_valid']} | {r['component_entity_f1']} | {r['raw_literal_leak_rate']} | {sum(v['truncated'] for v in r['strict'].values())}/46 | {r['latency_mean']:.2f} |")
    lines += ["", "## Interpretation", "", "Strict scores include formatting and schema failures. Normalized scores remove only surrounding Markdown fences. Component metrics use valid individual structures without repairing missing values. See diagnostic-summary.json and component-metrics.json per run for coverage, denominators, six relationship groups, policy and performance.", "",
              "The comparison.json file records per-case improvements, regressions and unchanged outcomes for schema validity, truncation, literal leakage and decision correctness. Parse rate alone is not a selection criterion. Literal checks miss implicit and composition leakage; zero post-gate leakage can coexist with complete false denial. A validation-only experiment is recommended before freezing a V6 candidate. This smoke sample cannot establish full-benchmark generalization.", ""]
    (root / "prompt-ablation-report.md").write_text("\n".join(lines))
    print(json.dumps({"decision": decision, "report": str(root / "prompt-ablation-report.md")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
