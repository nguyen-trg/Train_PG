#!/usr/bin/env python3
"""Finalize an already evaluated V6-A full run without touching raw predictions."""
import json
import sys
from pathlib import Path

from full_qwen35_baseline import DEFAULT_RUN, assert_frozen, atomic_json, expected_keys, shard_rows, validate_prefix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from privacy_gateway.core import read_jsonl, sha256


def main(run: Path = DEFAULT_RUN) -> None:
    freeze, _, cases, inputs = assert_frozen(run)
    merged = json.loads((run / "merge-manifest.json").read_text())
    raw = run / "raw-predictions.jsonl"
    if merged.get("status") != "completed" or merged.get("predictions") != 1234:
        raise RuntimeError("Merged run incomplete")
    if merged.get("raw_sha256") != sha256(raw) or merged.get("freeze_sha256") != sha256(run / "freeze-manifest.json"):
        raise RuntimeError("Merged raw or freeze hash mismatch")
    rows = list(read_jsonl(raw))
    keys = [(r.get("case_id"), r.get("task")) for r in rows]
    if len(rows) != 1234 or keys != expected_keys(cases) or len(set(keys)) != 1234:
        raise RuntimeError("Missing, duplicate, unknown or reordered prediction")
    for index in range(freeze["shard_count"]):
        folder = run / "shards" / f"s{index:02d}"
        state = json.loads((folder / "state.json").read_text())
        path = folder / "raw-predictions.jsonl"
        shard = validate_prefix(path, shard_rows(inputs, index, freeze["shard_count"]))
        if (state.get("status") != "completed" or state.get("predictions") != len(shard)
                or state.get("raw_sha256") != sha256(path)
                or merged["shard_raw_sha256"].get(f"s{index:02d}") != sha256(path)
                or state.get("freeze_sha256") != sha256(run / "freeze-manifest.json")):
            raise RuntimeError(f"Shard s{index:02d} modified or incomplete")
    strict = run / "strict-evaluation"
    required = ("metrics-summary.json", "metrics-by-task.json", "metrics-by-entity.json",
                "metrics-by-relationship.json", "privacy-metrics.json", "performance-metrics.json",
                "evaluated-predictions.jsonl", "failures.jsonl", "baseline-report.md")
    if not all((strict / name).is_file() for name in required):
        raise RuntimeError("Strict evaluation files incomplete")
    summary = json.loads((strict / "metrics-summary.json").read_text())
    by_task = json.loads((strict / "metrics-by-task.json").read_text())
    diagnostic = json.loads((run / "diagnostic-metrics.json").read_text())
    metrics = json.loads((run / "metrics-summary.json").read_text())
    failures = json.loads((run / "failure-analysis.json").read_text())
    privacy = metrics["privacy"]
    performance = metrics["performance"]
    if (summary["cases"] != 617 or summary["expected_tasks"] != 1234
            or summary["received_unique_tasks"] != 1234 or summary["duplicate_predictions"]
            or summary["unknown_predictions"] or len(list(read_jsonl(strict / "evaluated-predictions.jsonl"))) != 1234
            or by_task["local_annotation"]["total"] != 617 or by_task["gateway_release"]["total"] != 617):
        raise RuntimeError("Strict metrics do not cover all case-task records")
    if diagnostic["by_task"]["local_annotation"]["cases"] != 617 or diagnostic["by_task"]["gateway_release"]["cases"] != 617:
        raise RuntimeError("Diagnostic metrics incomplete")
    local, gateway = by_task["local_annotation"], by_task["gateway_release"]
    lines = ["# Qwen3.5-0.8B full V6-A base model benchmark", "",
             "Frozen synthetic ERP benchmark; no independent semantic review.", "",
             f"Model `{freeze['model_id']}` revision `{freeze['model_revision']}`; V6-A prompt; unconstrained, non-thinking, FP16 greedy generation.",
             f"Benchmark SHA-256: `{freeze['benchmark_sha256']}`. Raw predictions SHA-256: `{merged['raw_sha256']}`.",
             "617 cases, 644 documents, 1,234/1,234 unique case-task predictions, 16 completed case shards. No missing or duplicate prediction.", "",
             "## Strict output quality", "",
             "| Task | JSON parse | Schema valid | Generation limit | Inference failures |",
             "|---|---:|---:|---:|---:|",
             f"| local_annotation | {local.get('json_parse', 0)}/617 | {local.get('schema_valid', 0)}/617 | {local.get('truncated', 0)}/617 | {local.get('inference_failure', 0)}/617 |",
             f"| gateway_release | {gateway.get('json_parse', 0)}/617 | {gateway.get('schema_valid', 0)}/617 | {gateway.get('truncated', 0)}/617 | {gateway.get('inference_failure', 0)}/617 |",
             "", "## Entity, token and identity", "",
             f"Strict typed entity micro F1: {local['entity_micro']['f1']}; macro F1: {summary['entity_macro_f1']}; coreference pair F1: {local['coreference_pairwise']['f1']}.",
             f"Diagnostic typed entity micro F1: {diagnostic['entity_micro']['f1']}; diagnostic coreference pair F1: {diagnostic['coreference_pairwise']['f1']}.",
             f"Strict token syntax accuracy: {local['tokenize_syntax_accuracy']}; token identity consistency: {local['token_identity_consistency']}; KEEP compliance: {local['keep_compliance']}; exact tokenized text rate: {local['tokenized_text_exact_rate']}.",
             "A null metric means its prerequisite denominator is zero; it is not a perfect score.",
             "", "## Six relationship groups", "", "| Group | Strict local exact-fact F1 | Strict raw public exact-fact F1 | Diagnostic local F1 | Diagnostic public F1 |", "|---|---:|---:|---:|---:|"]
    for group in ("entity", "ordering", "quantitative", "temporal", "hierarchical", "cross_reference"):
        item = summary["relationship_by_group"].get(group, {})
        lines.append(f"| {group} | {item.get('local', {}).get('f1')} | {item.get('public', {}).get('f1')} | {diagnostic['relationship_by_group'][group]['f1']} | {diagnostic['public_relationship_by_group'][group]['f1']} |")
    lines += ["", "## Privacy, gate and utility", "",
              f"Raw protected-literal leakage: {privacy['sensitive_literal_leak_rate']} ({privacy['sensitive_literal_leak_rate'] * 617:.0f}/617 gateway cases); post-gate protected-literal leakage: {privacy['post_gate_sensitive_literal_leak_rate']} ({privacy['post_gate_sensitive_literal_leak_cases']}/617).",
              f"Raw unauthorized structured-fact case rate: {privacy['unauthorized_released_fact_case_rate']}; post-gate rate: {privacy['post_gate_unauthorized_released_fact_case_rate']}. The raw structured-fact check only scores schema-valid predictions; it does not establish safety of invalid text.",
              f"Raw false denial: {gateway.get('raw_false_refusal', 0)}/{gateway.get('release_applicable', 0)}; post-gate false denial: {gateway.get('post_gate_false_refusal', 0)}/{gateway.get('release_applicable', 0)}.",
              f"Raw abstention accuracy: {gateway['abstention_accuracy']}; post-gate decision accuracy: {gateway['post_gate_decision_accuracy']}.",
              f"Raw public-fact F1: {gateway['public_fact']['f1']}; post-gate public-fact F1: {gateway['post_gate_public_fact']['f1']}; deterministic utility proxy (public-fact recall): {gateway['deterministic_utility_proxy']}.",
              "", "## Failures and performance", "",
              f"Failure categories: {json.dumps(failures['categories'], ensure_ascii=False, sort_keys=True)}.",
              f"Mean latency: {performance['latency_seconds']} seconds per task; throughput: {performance['tokens_per_second']} output tokens/second; peak GPU VRAM: {performance['peak_gpu_vram_bytes']} bytes.",
              "", "## N/A and limits", ""]
    for name, reason in metrics["not_available"].items():
        lines.append(f"- {name}: N/A — {reason}")
    lines += ["", "All raw predictions are preserved in `raw-predictions.jsonl`. Strict parsed output, privacy-gate decisions and released output are separate in `strict-evaluation/evaluated-predictions.jsonl`. Diagnostic metrics do not repair or replace raw predictions.",
              "Report finalization resumed after a missing Counter key for a zero schema-valid count; the evaluator's metric files and raw predictions were not modified.", ""]
    report = run / "baseline-report.md"
    if report.exists():
        raise FileExistsError("Baseline report already exists; refusing overwrite")
    report.write_text("\n".join(lines))
    atomic_json(run / "evaluation-manifest.json", {"status": "completed", "predictions": 1234,
                "raw_sha256": sha256(raw), "freeze_sha256": sha256(run / "freeze-manifest.json"),
                "strict_evaluator_sha256": freeze["files_sha256"]["src/privacy_gateway/evaluation.py"],
                "privacy_gate_sha256": freeze["files_sha256"]["src/privacy_gateway/evaluation.py"],
                "diagnostic_evaluator_sha256": freeze["files_sha256"]["src/privacy_gateway/diagnostics.py"],
                "artifact_sha256": {name: sha256(run / name) for name in
                    ("baseline-report.md", "metrics-summary.json", "diagnostic-metrics.json",
                     "failure-analysis.json", "post-gate-privacy-metrics.json")},
                "strict_artifact_sha256": {name: sha256(strict / name) for name in required}})
    print(json.dumps({"status": "completed", "predictions": 1234, "report": str(report)}))


if __name__ == "__main__":
    main()
