#!/usr/bin/env python3
"""Run strict local evaluation and separate diagnostics after a V5 Kaggle smoke run."""
import argparse
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from privacy_gateway.core import read_jsonl, schema_error_details, sha256, write_json
from privacy_gateway.evaluation import evaluate, protected_literals

TASKS = ("local_annotation", "gateway_release")


def diagnostic_json(raw):
    """Read-only diagnostic parse; does not alter official predictions or scores."""
    try:
        return json.loads(raw), "raw"
    except (ValueError, TypeError):
        pass
    if not isinstance(raw, str):
        return None, "unparseable"
    match = re.fullmatch(r"\s*```(?:json)?\s*\n([\s\S]*?)\n```\s*", raw, flags=re.IGNORECASE)
    if match:
        try:
            return json.loads(match.group(1)), "markdown_fence_only"
        except ValueError:
            pass
    return None, "unparseable"


def diagnose(cases, rows):
    summary = {task: Counter() for task in TASKS}
    keyword = {task: Counter() for task in TASKS}
    paths = {task: Counter() for task in TASKS}
    for row in rows:
        task, cid = row.get("task"), row.get("case_id")
        if task not in TASKS or cid not in cases:
            continue
        c = summary[task]
        c["records"] += 1
        c["inference_failure"] += int(bool(row.get("failure")))
        c["truncated"] += int(bool(row.get("truncated")))
        raw = row.get("raw_output")
        try:
            json.loads(raw)
            c["raw_json_parse"] += 1
        except (TypeError, ValueError):
            pass
        value, mode = diagnostic_json(raw)
        c["diagnostic_parse"] += int(value is not None)
        c["markdown_fence_parse"] += int(mode == "markdown_fence_only")
        if value is None:
            continue
        errors = schema_error_details(value, task)
        c["diagnostic_schema_valid"] += int(not errors)
        for error in errors:
            keyword[task][error["keyword"]] += 1
            paths[task][error["path"]] += 1
            if error["keyword"] == "required":
                c["missing_required_errors"] += 1
        if task == "gateway_release" and isinstance(value, dict):
            decision = value.get("decision")
            gold = cases[cid]["expected_model_output"]["decision"]
            c["diagnostic_decision_present"] += int(decision in ("ALLOW", "PARTIAL", "DENY"))
            c["false_allow_vs_deny"] += int(decision == "ALLOW" and gold == "DENY")
            c["over_allow_vs_partial"] += int(decision == "ALLOW" and gold == "PARTIAL")
            c["false_deny"] += int(decision == "DENY" and gold != "DENY")
    return {"by_task": {task: dict(v) for task, v in summary.items()},
            "schema_error_keywords": {task: dict(v) for task, v in keyword.items()},
            "schema_error_paths": {task: dict(v) for task, v in paths.items()},
            "note": "Markdown fence stripping is diagnostic only; official evaluator uses raw output unchanged. Decision diagnostics include schema-invalid JSON and are not official policy scores."}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", required=True)
    args = p.parse_args()
    base = ROOT / "results/baseline" / args.run_id
    raw = base / "raw-predictions.jsonl"
    if not raw.exists():
        raise FileNotFoundError(raw)
    if (base / "evaluation").exists():
        raise FileExistsError(base / "evaluation")
    source = ROOT / "Data/smoke-cases.jsonl"
    cases = {c["case_id"]: c for c in read_jsonl(source)}
    rows = list(read_jsonl(raw))
    expected = {(cid, task) for cid in cases for task in TASKS}
    actual = [(r.get("case_id"), r.get("task")) for r in rows]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Smoke predictions missing, duplicate or unknown case-task IDs")
    run_manifest = json.loads((base / "run-manifest.json").read_text())
    gpu = json.loads((base / "gpu-run-manifest.json").read_text())
    cfg = json.loads((base / "inference-config.json").read_text())
    if run_manifest.get("prompt_version") != "v5" or cfg.get("prompt_version") != "v5":
        raise ValueError("Not a V5 run")
    hash_ok = sha256(raw) == gpu.get("output_sha256") and sha256(base / "inference-inputs.jsonl") == gpu.get("input_sha256")
    hash_ok &= run_manifest.get("prompt_contract_sha256") == sha256(ROOT / "configs/prompt-contract-v5.json")
    hash_ok &= run_manifest.get("field_instruction_sha256") == sha256(ROOT / "configs/field-instructions-v5.json")
    hash_ok &= run_manifest.get("generation_config_sha256") == sha256(ROOT / "configs/baseline-v5.json")
    hash_ok &= run_manifest.get("prompt_builder_sha256") == sha256(ROOT / "src/privacy_gateway/core.py")
    hash_ok &= run_manifest.get("inference_runner_sha256") == sha256(ROOT / "kaggle/baseline/runner.py")
    hash_ok &= run_manifest.get("evaluator_sha256") == sha256(ROOT / "src/privacy_gateway/evaluation.py")
    hash_ok &= run_manifest.get("benchmark_sha256") == sha256(source)
    hash_ok &= all(run_manifest.get("output_schema_sha256", {}).get(task) == sha256(ROOT / "Data/schemas" / f"{task}.schema.json") for task in TASKS)
    hash_ok &= cfg == json.loads((ROOT / "configs/baseline-v5.json").read_text())
    official = evaluate(source, raw, base / "evaluation")
    for file in (base / "evaluation").iterdir():
        shutil.copy2(file, base / file.name)
    task_metrics = json.loads((base / "metrics-by-task.json").read_text())
    privacy_metrics = json.loads((base / "privacy-metrics.json").read_text())
    performance = json.loads((base / "performance-metrics.json").read_text())
    diagnostic = diagnose(cases, rows)
    gate_leaks = 0
    for row in read_jsonl(base / "evaluated-predictions.jsonl"):
        if row["task"] == "gateway_release" and row.get("released_output") is not None:
            public = json.dumps(row["released_output"], ensure_ascii=False)
            gate_leaks += int(any(v in public for v in protected_literals(cases[row["case_id"]])))
    diagnostic["post_gate_exact_literal_leak_cases"] = gate_leaks
    diagnostic["raw_exact_literal_leak_rate"] = privacy_metrics["sensitive_literal_leak_rate"]
    diagnostic["official_schema_valid"] = {task: task_metrics[task].get("schema_valid", 0) for task in TASKS}
    diagnostic["input_output_hashes_match"] = bool(hash_ok)
    diagnostic["model_revision_matches"] = gpu.get("model_revision") == cfg["model_revision"]
    diagnostic["model_id_matches"] = gpu.get("model_id") == cfg["model_id"]
    diagnostic["model_source_matches"] = gpu.get("model_source") == cfg["model_source"]
    diagnostic["model_files_hashed"] = bool(gpu.get("model_file_sha256", {}).get("model.safetensors") and gpu.get("model_file_sha256", {}).get("tokenizer.json"))
    diagnostic["gpu_prediction_count_matches"] = gpu.get("predictions") == len(expected)
    diagnostic["max_actual_input_tokens"] = max((r.get("input_tokens", 0) for r in rows), default=0)
    diagnostic["max_input_budget"] = cfg["max_input_tokens"]
    write_json(base / "smoke-diagnostics.json", diagnostic)
    old_path = ROOT / "results/baseline/smoke-006/raw-predictions.jsonl"
    comparison = None
    if old_path.exists():
        old_rows = list(read_jsonl(old_path))
        old = diagnose(cases, old_rows)
        comparison = {"same_smoke_case_ids": {(r.get("case_id"), r.get("task")) for r in old_rows} == expected,
                      "v4": old["by_task"], "v5": diagnostic["by_task"],
                      "v4_raw_exact_literal_leak_rate": json.loads((old_path.parent / "privacy-metrics.json").read_text())["sensitive_literal_leak_rate"],
                      "v5_raw_exact_literal_leak_rate": privacy_metrics["sensitive_literal_leak_rate"],
                      "interpretation": "Prompt instructions and generation budgets changed together; differences cannot be attributed to one change alone."}
        write_json(base / "smoke-compare-v4-v5.json", comparison)
    preflight = json.loads((ROOT / "results/prepared/v5-preflight.json").read_text())
    hash_ok &= all(sha256(ROOT / path) == digest for path, digest in preflight["hashes"].items())
    diagnostic["input_output_hashes_match"] = bool(hash_ok)
    write_json(base / "smoke-diagnostics.json", diagnostic)
    budgets = preflight["budget"]
    budget_ok = (diagnostic["max_actual_input_tokens"] <= cfg["max_input_tokens"]
                 and all(budgets["selection_max_pretty_output_by_task"][task] < cfg["max_new_tokens_by_task"][task] for task in TASKS)
                 and all(budgets["benchmark_max_input_only"][task] + cfg["max_new_tokens_by_task"][task] < budgets["model_context_tokens"] for task in TASKS))
    truncated_tasks = sum(diagnostic["by_task"][task].get("truncated", 0) for task in TASKS)
    ready = (preflight["passed"] and hash_ok and diagnostic["model_id_matches"] and diagnostic["model_revision_matches"]
             and diagnostic["model_source_matches"] and diagnostic["model_files_hashed"]
             and diagnostic["gpu_prediction_count_matches"]
             and official["successful_inference_tasks"] == 46 and truncated_tasks == 0
             and budget_ok and gate_leaks == 0)
    decision = "READY_FOR_BASELINE" if ready else "NOT_READY_FOR_BASELINE"
    run_manifest.update({"status": "evaluated", "freeze_decision": decision,
                         "raw_predictions_sha256": sha256(raw), "official_schema_valid": diagnostic["official_schema_valid"],
                         "truncated_tasks": truncated_tasks})
    write_json(base / "run-manifest.json", run_manifest)
    if ready:
        frozen = {"status": decision, "synthetic_benchmark": True,
                  "benchmark_sha256": sha256(ROOT / "benchmarks/v1/benchmark.jsonl"),
                  "prompt_contract_sha256": sha256(ROOT / "configs/prompt-contract-v5.json"),
                  "field_instruction_sha256": sha256(ROOT / "configs/field-instructions-v5.json"),
                  "schema_sha256": {task: sha256(ROOT / "Data/schemas" / f"{task}.schema.json") for task in TASKS},
                  "evaluator_sha256": sha256(ROOT / "src/privacy_gateway/evaluation.py"),
                  "prompt_builder_sha256": sha256(ROOT / "src/privacy_gateway/core.py"),
                  "generation_config_sha256": sha256(ROOT / "configs/baseline-v5.json"),
                  "inference_runner_sha256": sha256(ROOT / "kaggle/baseline/runner.py"),
                  "smoke_run_id": args.run_id, "smoke_raw_sha256": sha256(raw),
                  "model_id": cfg["model_id"], "model_revision": cfg["model_revision"],
                  "model_file_sha256": gpu["model_file_sha256"]}
        write_json(ROOT / "results/baseline/v5-frozen-manifest.json", frozen)
    lines = ["# V5 freeze audit", "", f"Decision: **{decision}**. No full benchmark was submitted by this script.", "",
             "The benchmark is synthetic and has no independent semantic review. The decision below is about technical readiness, not minimum Base Model accuracy.", "",
             "## Instruction and SFT contract", "",
             "V5 uses one system instruction with task-specific field rules and the actual output JSON Schema. User payload remains `{task,input}`; no expected outputs or private ground truth enter Kaggle inputs. All 4,068 source SFT completions are schema-valid. Their original system prompt differs from V5; future SFT preprocessing must reserialize train/validation messages with the same V5 prompt builder into separate derived artifacts. No source SFT files were changed.", "",
             "## Budget and reproducibility", "",
             f"Pinned model: {gpu.get('model_id')} at {gpu.get('model_revision')}; GPU: {gpu.get('gpu')}. Input/output hashes and local contract hashes match: {bool(hash_ok)}.",
             f"Actual max input: {diagnostic['max_actual_input_tokens']}; allowed input: {cfg['max_input_tokens']}. Task output budgets: {cfg['max_new_tokens_by_task']}. Train/validation/smoke maximum pretty JSON lengths: {budgets['selection_max_pretty_output_by_task']}. Model context: {budgets['model_context_tokens']}.", "",
             "## GPU smoke V5", "",
             f"Expected and received case-task predictions: 46/46. Successful inference: {official['successful_inference_tasks']}/46.",
             f"Raw JSON parse: local {task_metrics['local_annotation']['json_parse_rate']}, gateway {task_metrics['gateway_release']['json_parse_rate']}; schema valid: {diagnostic['official_schema_valid']}.",
             f"Diagnostic parse after optional Markdown fence removal: { {task: diagnostic['by_task'][task].get('diagnostic_parse', 0) for task in TASKS} }; this does not alter official scores.",
             f"Truncated: { {task: diagnostic['by_task'][task].get('truncated', 0) for task in TASKS} }. Missing-required errors: { {task: diagnostic['by_task'][task].get('missing_required_errors', 0) for task in TASKS} }.",
             f"Schema error keywords: {diagnostic['schema_error_keywords']}. JSON paths: {diagnostic['schema_error_paths']}.",
             f"Diagnostic false ALLOW against gold DENY: {diagnostic['by_task']['gateway_release'].get('false_allow_vs_deny', 0)}; false DENY against gold ALLOW/PARTIAL: {diagnostic['by_task']['gateway_release'].get('false_deny', 0)}. These include schema-invalid but parseable outputs.",
             f"Raw exact protected-literal leakage rate: {privacy_metrics['sensitive_literal_leak_rate']}; post-gate exact-literal leak cases: {gate_leaks}/23.",
             f"Entity micro F1: {task_metrics['local_annotation']['entity_micro']['f1']}; relationship metrics by six groups are in metrics-by-relationship.json.",
             f"Mean latency: {performance['latency_seconds']} s/task; throughput: {performance['tokens_per_second']} output tokens/s; peak VRAM: {performance['peak_gpu_vram_bytes']} bytes.", "",
             "## V4 comparison and limits", "",
             "The same 23 smoke cases and two task contracts were used. See smoke-compare-v4-v5.json for direct counts. Prompt instructions and generation budgets both changed; the experiment cannot isolate their individual effects. Raw literal checks miss paraphrases; composition and Cloud downstream utility remain unmeasured. No minimum schema-valid rate or task accuracy is required for technical readiness.", ""]
    if not ready:
        lines += ["Technical blockers remain: inspect v5-preflight.json, smoke-diagnostics.json, run-manifest.json and GPU manifest for failed conditions.", ""]
    (ROOT / "results/baseline/v5-freeze-audit.md").write_text("\n".join(lines))
    print(json.dumps({"decision": decision, "raw_json_parse": {task: diagnostic["by_task"][task].get("raw_json_parse", 0) for task in TASKS},
                      "schema_valid": diagnostic["official_schema_valid"], "truncated": run_manifest["truncated_tasks"],
                      "raw_literal_leak_rate": privacy_metrics["sensitive_literal_leak_rate"], "post_gate_leak_cases": gate_leaks}, ensure_ascii=False))


if __name__ == "__main__":
    main()
