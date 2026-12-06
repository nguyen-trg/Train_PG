#!/usr/bin/env python3
"""Strict, fence-normalized, and component diagnostics for V5/V6 runs."""
import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from privacy_gateway.core import read_jsonl, schema_error_details, sha256, write_json
from privacy_gateway.diagnostics import component_evaluation, normalize_json, parse_normalized
from privacy_gateway.evaluation import evaluate, protected_literals

RUNS = {
    "baseline-v5": ("results/baseline/baseline-v5-001", "benchmarks/v1/benchmark.jsonl", "results/diagnostics/baseline-v5"),
    "v5-reference": ("results/baseline/smoke-007", "Data/smoke-cases.jsonl", "results/prompt-ablation/v5-reference"),
    "v6a-smoke": ("results/prompt-ablation/v6a-smoke", "Data/smoke-cases.jsonl", "results/prompt-ablation/v6a-smoke"),
    "v6b-smoke": ("results/prompt-ablation/v6b-smoke", "Data/smoke-cases.jsonl", "results/prompt-ablation/v6b-smoke"),
}


def percentile(values, p):
    ordered = sorted(values)
    return ordered[int((len(ordered)-1)*p)] if ordered else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True, choices=RUNS)
    a = ap.parse_args()
    raw_dir_name, source_name, output_name = RUNS[a.experiment]
    raw_dir, source, output = ROOT / raw_dir_name, ROOT / source_name, ROOT / output_name
    raw = raw_dir / "raw-predictions.jsonl"
    if not raw.exists():
        raise FileNotFoundError(raw)
    cases = list(read_jsonl(source))
    case_index = {c["case_id"]: c for c in cases}
    rows = list(read_jsonl(raw))
    expected = {(c["case_id"], task) for c in cases for task in ("local_annotation", "gateway_release")}
    actual = [(r.get("case_id"), r.get("task")) for r in rows]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Missing, duplicate, or unknown case-task predictions")
    gpu = json.loads((raw_dir / "gpu-run-manifest.json").read_text()) if (raw_dir / "gpu-run-manifest.json").exists() else None
    if a.experiment == "baseline-v5":
        # Full baseline has one GPU manifest per shard, verified by the finalizer.
        original = json.loads((raw_dir / "run-manifest.json").read_text())
        if original["raw_predictions_sha256"] != sha256(raw) or len(original["shards"]) != 8:
            raise RuntimeError("V5 baseline merge integrity mismatch")
    else:
        if gpu is None or gpu.get("output_sha256") != sha256(raw) or gpu.get("predictions") != len(rows):
            raise RuntimeError("GPU output hash/completeness mismatch")
        if a.experiment.startswith("v6"):
            version = "v6a" if a.experiment == "v6a-smoke" else "v6b"
            manifest = json.loads((raw_dir / "run-manifest.json").read_text())
            if (manifest.get("prompt_version") != version or manifest.get("benchmark_sha256") != sha256(source)
                    or manifest.get("prompt_contract_sha256") != sha256(ROOT / f"configs/prompt-contract-{version}.json")
                    or manifest.get("v6_field_instruction_sha256") != sha256(ROOT / "configs/field-instructions-v6.json")
                    or manifest.get("generation_config_sha256") != sha256(ROOT / f"configs/baseline-{version}.json")
                    or manifest.get("prompt_builder_sha256") != sha256(ROOT / "src/privacy_gateway/core.py")
                    or manifest.get("v6_prompt_builder_sha256") != sha256(ROOT / "src/privacy_gateway/prompt_v6.py")
                    or manifest.get("evaluator_sha256") != sha256(ROOT / "src/privacy_gateway/evaluation.py")
                    or (version == "v6b" and manifest.get("few_shot_examples_sha256") != sha256(ROOT / "configs/few-shot-examples-v6.json"))
                    or gpu.get("input_sha256") != sha256(raw_dir / "inference-inputs.jsonl")
                    or gpu.get("model_revision") != "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"):
                raise RuntimeError("V6 run provenance mismatch")
    output.mkdir(parents=True, exist_ok=True)
    strict_dir = raw_dir if a.experiment == "baseline-v5" else output / "strict-evaluation"
    if not (strict_dir / "metrics-summary.json").exists():
        evaluate(source, raw, strict_dir)
    normalized_file = output / "normalized-predictions.jsonl"
    with normalized_file.open("w") as destination:
        for row in rows:
            item = dict(row)
            item["raw_output"], _ = normalize_json(row.get("raw_output"))
            destination.write(json.dumps(item, ensure_ascii=False) + "\n")
    normalized_dir = output / "normalized-evaluation"
    if not (normalized_dir / "metrics-summary.json").exists():
        evaluate(source, normalized_file, normalized_dir)
    component = component_evaluation(cases, rows)
    write_json(output / "component-metrics.json", component)
    strict = json.loads((strict_dir / "metrics-by-task.json").read_text())
    normalized = json.loads((normalized_dir / "metrics-by-task.json").read_text())
    performance = json.loads((strict_dir / "performance-metrics.json").read_text())
    privacy = json.loads((strict_dir / "privacy-metrics.json").read_text())
    required = Counter()
    for row in rows:
        value, _ = parse_normalized(row.get("raw_output"))
        if value is not None:
            required[row["task"]] += sum(e["keyword"] == "required" for e in schema_error_details(value, row["task"]))
    postgate_leaks = 0
    for row in read_jsonl(strict_dir / "evaluated-predictions.jsonl"):
        if row["task"] == "gateway_release":
            public = json.dumps(row["released_output"], ensure_ascii=False)
            postgate_leaks += int(any(v in public for v in protected_literals(case_index[row["case_id"]])))
    perf = {}
    for key in ("latency_seconds", "input_tokens", "output_tokens"):
        values = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
        perf[key] = {"mean": statistics.mean(values) if values else None, "p50": percentile(values, .5),
                     "p90": percentile(values, .9), "p95": percentile(values, .95), "max": max(values) if values else None,
                     "denominator": len(values)}
    perf["tokens_per_second"] = performance["tokens_per_second"]
    perf["peak_gpu_vram_bytes"] = performance["peak_gpu_vram_bytes"]
    report = {
        "experiment": a.experiment, "source_sha256": sha256(source), "raw_sha256": sha256(raw),
        "case_tasks": len(rows), "cases": len(cases), "gpu": gpu.get("gpu") if gpu else "multiple_shards",
        "strict": {task: {"json_parse": strict[task].get("json_parse", 0), "schema_valid": strict[task].get("schema_valid", 0),
                            "truncated": strict[task].get("truncated", 0), "inference_failure": strict[task].get("inference_failure", 0)} for task in strict},
        "normalized": {task: {"json_parse": normalized[task].get("json_parse", 0), "schema_valid": normalized[task].get("schema_valid", 0)} for task in normalized},
        "markdown_fence": {task: component["by_task"][task].get("markdown_fence", 0) for task in ("local_annotation", "gateway_release")},
        "missing_required_errors": dict(required),
        "invalid_reference_items": {task: component["by_task"][task].get("invalid_reference", 0) for task in ("local_annotation", "gateway_release")},
        "invalid_reference_rate": component["invalid_reference_rate"],
        "component": component,
        "privacy": {"raw_exact_literal_leak_rate": privacy["sensitive_literal_leak_rate"],
                    "post_gate_exact_literal_leak_cases": postgate_leaks,
                    "unauthorized_structured_fact_case_rate": privacy["unauthorized_released_fact_case_rate"],
                    "false_deny_post_gate": strict["gateway_release"].get("post_gate_false_refusal", 0),
                    "authorized_release_denominator": strict["gateway_release"].get("release_applicable", 0),
                    "authorized_release_recall_proxy": 1 - strict["gateway_release"]["post_gate_false_refusal_rate"] if strict["gateway_release"].get("post_gate_false_refusal_rate") is not None else None,
                    "abstention_accuracy": strict["gateway_release"].get("abstention_accuracy")},
        "performance": perf,
        "repetition_proxy": {"definition": "Truncated output with a nontrivial line repeated at least 10 times; this is a diagnostic proxy, not a semantic metric.",
                             "cases": sum(bool(r.get("truncated")) and any(n >= 10 for line, n in Counter(x.strip() for x in (r.get("raw_output") or "").splitlines() if len(x.strip()) >= 20).items()) for r in rows),
                             "denominator": len(rows)},
        "limits": ["Normalized/component scores are diagnostic only", "Invalid or missing components remain in full gold denominators", "Implicit and composition leakage and Cloud downstream accuracy are unmeasured"]}
    write_json(output / "diagnostic-summary.json", report)
    print(json.dumps({"experiment": a.experiment, "strict": report["strict"], "normalized": report["normalized"],
                      "component_entity_f1": component["entity_micro"]["f1"], "raw_literal_leak_rate": report["privacy"]["raw_exact_literal_leak_rate"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
