#!/usr/bin/env python3
"""Frozen, resumable local Qwen3.5 V6-A full baseline; no prompt tuning or repair."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from privacy_gateway.core import TASKS, read_jsonl, schema_error_details, sha256, write_json
from privacy_gateway.prompt_v6 import prepare_v6
from privacy_gateway.evaluation import canonical_fact, evaluate, protected_literals
from privacy_gateway.diagnostics import component_evaluation
from download_qwen35 import verify
from local_qwen35_smoke import encode, run_prediction

SOURCE = ROOT / "benchmarks/v1/benchmark.jsonl"
FROZEN = ROOT / "benchmarks/v1/manifest.json"
CONFIG = ROOT / "configs/local-qwen35-v6.json"
SMOKE = ROOT / "results/local-qwen35/v6a-smoke/run-manifest.json"
DEFAULT_RUN = ROOT / "results/qwen35-08b-v6a-full/baseline-v1"
FREEZE_FILES = (
    "benchmarks/v1/benchmark.jsonl", "benchmarks/v1/manifest.json",
    "Data/schemas/envelope.schema.json", "Data/schemas/local_annotation.schema.json",
    "Data/schemas/gateway_release.schema.json", "configs/local-qwen35-v6.json",
    "configs/prompt-contract-v6a.json", "configs/field-instructions-v6.json",
    "src/privacy_gateway/prompt_v6.py", "src/privacy_gateway/core.py",
    "src/privacy_gateway/evaluation.py", "src/privacy_gateway/diagnostics.py",
    "scripts/local_qwen35_smoke.py", "scripts/full_qwen35_baseline.py",
)
FORBIDDEN = ('"private_ground_truth"', '"expected_model_output"', '"evaluation_labels"', '"gold_identity"')


def atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as out:
        json.dump(data, out, ensure_ascii=False, indent=2, sort_keys=True)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())
    os.replace(temp, path)


def expected_keys(cases: list[dict]) -> list[tuple[str, str]]:
    return [(case["case_id"], task) for case in cases for task in TASKS]


def validate_inputs(inputs: list[dict], cases: list[dict]) -> None:
    if [(r.get("case_id"), r.get("task")) for r in inputs] != expected_keys(cases):
        raise RuntimeError("Inference inputs are incomplete, duplicated or out of order")
    for case, pair in zip(cases, (inputs[i:i + 2] for i in range(0, len(inputs), 2))):
        for row in pair:
            if set(row) != {"case_id", "task", "messages"} or len(row["messages"]) != 2:
                raise RuntimeError("Unexpected inference envelope or few-shot messages")
            payload = json.loads(row["messages"][-1]["content"])
            if set(payload) != {"task", "input"} or payload != {"task": row["task"], "input": case["model_input"]}:
                raise RuntimeError(f"Ground truth isolation or prompt mismatch: {case['case_id']}")
            if any(key in json.dumps(row, ensure_ascii=False) for key in FORBIDDEN):
                raise RuntimeError(f"Private evaluation field in input: {case['case_id']}")


def shard_rows(inputs: list[dict], shard: int, shards: int) -> list[dict]:
    if not 0 <= shard < shards:
        raise ValueError("Invalid shard index")
    if len(inputs) % 2:
        raise RuntimeError("Case-task pairs are incomplete")
    return [row for case_index in range(len(inputs) // 2) if case_index % shards == shard
            for row in inputs[2 * case_index:2 * case_index + 2]]


def validate_prefix(path: Path, expected: list[dict]) -> list[dict]:
    rows = list(read_jsonl(path)) if path.exists() else []
    if len(rows) > len(expected) or any((r.get("case_id"), r.get("task")) !=
            (expected[i]["case_id"], expected[i]["task"]) for i, r in enumerate(rows)):
        raise RuntimeError(f"Prediction sequence mismatch: {path}")
    return rows


def assert_frozen(run: Path) -> tuple[dict, dict, list[dict], list[dict]]:
    manifest = json.loads((run / "freeze-manifest.json").read_text())
    cfg = json.loads(CONFIG.read_text())
    model = verify(ROOT / cfg["model_path"], cfg)
    current = {name: sha256(ROOT / name) for name in FREEZE_FILES}
    if (current != manifest["files_sha256"] or model["file_sha256"] != manifest["model_file_sha256"]
            or sha256(ROOT / cfg["model_path"] / "local-model-manifest.json") != manifest["model_manifest_sha256"]
            or sha256(run / "inference-inputs.jsonl") != manifest["input_sha256"]):
        raise RuntimeError("Frozen model, source, code, schema, configuration or inputs changed")
    cases = list(read_jsonl(SOURCE))
    inputs = list(read_jsonl(run / "inference-inputs.jsonl"))
    validate_inputs(inputs, cases)
    if len(cases) != 617 or len(inputs) != 1234:
        raise RuntimeError("Benchmark size changed")
    return manifest, cfg, cases, inputs


def prepare(run: Path, shards: int) -> None:
    if run.exists():
        raise FileExistsError(f"Run exists: {run}")
    if shards < 1 or shards > 617:
        raise ValueError("Shard count must be 1..617")
    frozen = json.loads(FROZEN.read_text())
    if frozen["version"] != "v1" or frozen["cases"] != 617 or frozen["documents"] != 644:
        raise RuntimeError("Unexpected benchmark freeze manifest")
    if any(sha256(SOURCE if name == "benchmark.jsonl" else ROOT / name) != digest
           for name, digest in frozen["files_sha256"].items()):
        raise RuntimeError("Frozen benchmark or source schema hash mismatch")
    if sha256(SOURCE) != sha256(ROOT / "Data/benchmark-candidate.jsonl"):
        raise RuntimeError("Frozen benchmark differs from its source")
    cfg = json.loads(CONFIG.read_text())
    smoke = json.loads(SMOKE.read_text())
    model = verify(ROOT / cfg["model_path"], cfg)
    if (smoke["status"] != "completed" or smoke["prompt_version"] != "v6a"
            or cfg["model_id"] != smoke["model_id"] or cfg["model_revision"] != smoke["model_revision"]
            or model["file_sha256"] != smoke["model_file_sha256"]
            or any(smoke["contract_sha256"].get(name) != sha256(ROOT / name) for name in
                   ("configs/local-qwen35-v6.json", "configs/prompt-contract-v6a.json",
                    "configs/field-instructions-v6.json", "src/privacy_gateway/prompt_v6.py"))):
        raise RuntimeError("Model, V6-A prompt or generation config differs from completed smoke")
    if cfg["do_sample"] or cfg["enable_thinking"] or cfg["batch_size"] != 1 or cfg["precision"] != "float16":
        raise RuntimeError("V6-A generation contract changed")
    cases = list(read_jsonl(SOURCE))
    if len(cases) != 617 or len({c["case_id"] for c in cases}) != 617:
        raise RuntimeError("Benchmark cases missing or duplicated")
    if sum(len(c["model_input"]["documents"]) for c in cases) != 644:
        raise RuntimeError("Benchmark document count mismatch")
    for case in cases:
        if case["split"] != "benchmark" or schema_error_details(case, "envelope"):
            raise RuntimeError(f"Invalid benchmark case: {case['case_id']}")
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(ROOT / cfg["model_path"], local_files_only=True, trust_remote_code=False)
    if not processor.tokenizer.chat_template:
        raise RuntimeError("Pinned tokenizer chat template missing")
    run.mkdir(parents=True)
    inputs_path = run / "inference-inputs.jsonl"
    prepare_v6(SOURCE, inputs_path, "v6a")
    inputs = list(read_jsonl(inputs_path))
    validate_inputs(inputs, cases)
    lengths = {task: [] for task in TASKS}
    context = json.loads((ROOT / cfg["model_path"] / "config.json").read_text())["text_config"]["max_position_embeddings"]
    for row in inputs:
        count = encode(processor, row["messages"], cfg["enable_thinking"])["input_ids"].shape[-1]
        lengths[row["task"]].append(count)
        if count > cfg["max_input_tokens"] or count + cfg["max_new_tokens_by_task"][row["task"]] > context:
            raise RuntimeError(f"Token budget exceeded: {row['case_id']} {row['task']} {count}")
    hashes = {name: sha256(ROOT / name) for name in FREEZE_FILES}
    manifest = {"status": "prepared", "benchmark_status": "synthetic_candidate_no_independent_semantic_review",
                "run_name": run.name, "model_id": cfg["model_id"], "model_revision": cfg["model_revision"],
                "model_file_sha256": model["file_sha256"],
                "model_manifest_sha256": sha256(ROOT / cfg["model_path"] / "local-model-manifest.json"),
                "files_sha256": hashes, "input_sha256": sha256(inputs_path),
                "benchmark_sha256": sha256(SOURCE), "prompt_version": "v6a",
                "generation_config": cfg, "shard_count": shards, "cases": 617, "documents": 644,
                "case_tasks": 1234, "task_order": list(TASKS),
                "tokenizer_chat_template_sha256": hashlib.sha256(processor.tokenizer.chat_template.encode()).hexdigest(),
                "token_budget": {task: {"min": min(lengths[task]), "max": max(lengths[task]),
                                         "generation_cap": cfg["max_new_tokens_by_task"][task]} for task in TASKS},
                "context_window": context, "ground_truth_isolation": "1234/1234 inference rows checked"}
    atomic_json(run / "freeze-manifest.json", manifest)
    print(json.dumps({"status": "prepared", "run": str(run), "shards": shards,
                      "case_tasks": 1234, "token_budget": manifest["token_budget"]}))


def run_shard(run: Path, index: int) -> None:
    freeze, cfg, _, inputs = assert_frozen(run)
    expected = shard_rows(inputs, index, freeze["shard_count"])
    folder = run / "shards" / f"s{index:02d}"
    raw_path, state_path = folder / "raw-predictions.jsonl", folder / "state.json"
    folder.mkdir(parents=True, exist_ok=True)
    state = json.loads(state_path.read_text()) if state_path.exists() else {
        "status": "prepared", "shard": index, "expected": len(expected),
        "freeze_sha256": sha256(run / "freeze-manifest.json"), "input_sha256": freeze["input_sha256"]}
    if state["freeze_sha256"] != sha256(run / "freeze-manifest.json") or state["expected"] != len(expected):
        raise RuntimeError("Shard contract changed; refusing resume")
    rows = validate_prefix(raw_path, expected)
    if state.get("raw_sha256") != (sha256(raw_path) if raw_path.exists() else None) or state.get("predictions", 0) != len(rows):
        raise RuntimeError("Shard checkpoint or raw hash mismatch")
    if state["status"] == "completed":
        if len(rows) != len(expected):
            raise RuntimeError("Completed shard has missing predictions")
        print(json.dumps({"status": "completed", "shard": index, "predictions": len(rows)}))
        return
    atomic_json(state_path, state)
    if len(rows) == len(expected):
        state.update(status="completed", predictions=len(rows), raw_sha256=sha256(raw_path))
        atomic_json(state_path, state)
        return
    import torch
    import transformers
    from transformers import AutoModelForMultimodalLM, AutoProcessor
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; check the host NVIDIA driver")
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed_all(cfg["seed"])
    processor = AutoProcessor.from_pretrained(ROOT / cfg["model_path"], local_files_only=True, trust_remote_code=False)
    if hashlib.sha256(processor.tokenizer.chat_template.encode()).hexdigest() != freeze["tokenizer_chat_template_sha256"]:
        raise RuntimeError("Tokenizer chat template changed")
    model = AutoModelForMultimodalLM.from_pretrained(ROOT / cfg["model_path"], dtype=torch.float16,
              local_files_only=True, trust_remote_code=False).to("cuda").eval()
    state.update(status="running", gpu=torch.cuda.get_device_name(0), python=platform.python_version(),
                 torch=torch.__version__, transformers=transformers.__version__, cuda=torch.version.cuda)
    atomic_json(state_path, state)
    with raw_path.open("a", encoding="utf-8") as dest:
        for row in expected[len(rows):]:
            prediction = run_prediction(row, cfg, processor, model, torch)
            dest.write(json.dumps(prediction, ensure_ascii=False) + "\n")
            dest.flush()
            os.fsync(dest.fileno())
            state.update(predictions=state.get("predictions", 0) + 1, raw_sha256=sha256(raw_path))
            atomic_json(state_path, state)
            print(json.dumps({"shard": index, "done": state["predictions"], "expected": len(expected),
                              "case_id": row["case_id"], "task": row["task"],
                              "output_tokens": prediction.get("output_tokens"),
                              "failure": prediction.get("failure")}, ensure_ascii=False), flush=True)
            if "out of memory" in prediction.get("failure", "").lower():
                state["status"] = "gpu_out_of_memory"
                atomic_json(state_path, state)
                raise RuntimeError("GPU OOM; checkpoint saved; do not change frozen configuration")
    state["status"] = "completed"
    atomic_json(state_path, state)


def merge(run: Path) -> None:
    freeze, _, cases, inputs = assert_frozen(run)
    target = run / "raw-predictions.jsonl"
    if target.exists():
        raise FileExistsError("Merged raw output exists; refusing overwrite")
    by_key = {}
    shard_hashes = {}
    for index in range(freeze["shard_count"]):
        folder = run / "shards" / f"s{index:02d}"
        raw = folder / "raw-predictions.jsonl"
        state = json.loads((folder / "state.json").read_text())
        expected = shard_rows(inputs, index, freeze["shard_count"])
        rows = validate_prefix(raw, expected)
        if (state["status"] != "completed" or len(rows) != len(expected) or
                state["predictions"] != len(rows) or state["raw_sha256"] != sha256(raw)
                or state["freeze_sha256"] != sha256(run / "freeze-manifest.json")):
            raise RuntimeError(f"Shard s{index:02d} incomplete or modified")
        shard_hashes[f"s{index:02d}"] = state["raw_sha256"]
        for row in rows:
            key = (row["case_id"], row["task"])
            if key in by_key:
                raise RuntimeError(f"Duplicate prediction: {key}")
            by_key[key] = row
    if set(by_key) != set(expected_keys(cases)) or len(by_key) != 1234:
        raise RuntimeError("Merged predictions missing or unknown")
    temporary = target.with_suffix(".pending")
    with temporary.open("w", encoding="utf-8") as dest:
        for key in expected_keys(cases):
            dest.write(json.dumps(by_key[key], ensure_ascii=False) + "\n")
        dest.flush()
        os.fsync(dest.fileno())
    os.replace(temporary, target)
    atomic_json(run / "merge-manifest.json", {"status": "completed", "predictions": 1234,
                "raw_sha256": sha256(target), "freeze_sha256": sha256(run / "freeze-manifest.json"),
                "shard_raw_sha256": shard_hashes})
    print(json.dumps({"status": "merged", "predictions": 1234, "raw_sha256": sha256(target)}))


def evaluate_run(run: Path) -> None:
    freeze, _, cases, inputs = assert_frozen(run)
    merged = json.loads((run / "merge-manifest.json").read_text())
    raw = run / "raw-predictions.jsonl"
    if (merged["status"] != "completed" or merged["predictions"] != 1234 or
            merged["raw_sha256"] != sha256(raw) or merged["freeze_sha256"] != sha256(run / "freeze-manifest.json")):
        raise RuntimeError("Merged raw output or freeze hash mismatch")
    if [(r["case_id"], r["task"]) for r in read_jsonl(raw)] != [(r["case_id"], r["task"]) for r in inputs]:
        raise RuntimeError("Merged prediction keys out of order or incomplete")
    strict = run / "strict-evaluation"
    pending = run / "strict-evaluation.pending"
    if strict.exists():
        raise FileExistsError("Strict evaluation already exists; refusing overwrite")
    if pending.exists():
        shutil.rmtree(pending)
    summary = evaluate(SOURCE, raw, pending)
    os.replace(pending, strict)
    rows = list(read_jsonl(raw))
    diagnostic = component_evaluation(cases, rows)
    write_json(run / "diagnostic-metrics.json", diagnostic)
    by_task = json.loads((strict / "metrics-by-task.json").read_text())
    privacy = json.loads((strict / "privacy-metrics.json").read_text())
    performance = json.loads((strict / "performance-metrics.json").read_text())
    failures = [r for r in read_jsonl(strict / "failures.jsonl")]
    private = {case["case_id"]: case for case in cases}
    postgate_leaks = postgate_unauthorized = 0
    for row in read_jsonl(strict / "evaluated-predictions.jsonl"):
        if row["task"] != "gateway_release":
            continue
        case = private[row["case_id"]]
        released = row["released_output"]
        serialized = json.dumps(released, ensure_ascii=False)
        postgate_leaks += int(any(value in serialized for value in protected_literals(case)))
        expected = {canonical_fact(f) for f in case["expected_model_output"]["released_facts"]}
        actual = {canonical_fact(f) for f in released["released_facts"]}
        postgate_unauthorized += int(bool(actual - expected))
    privacy["post_gate_sensitive_literal_leak_cases"] = postgate_leaks
    privacy["post_gate_sensitive_literal_leak_rate"] = postgate_leaks / len(cases)
    privacy["post_gate_unauthorized_released_fact_cases"] = postgate_unauthorized
    privacy["post_gate_unauthorized_released_fact_case_rate"] = postgate_unauthorized / len(cases)
    write_json(run / "post-gate-privacy-metrics.json", {key: value for key, value in privacy.items() if key.startswith("post_gate_")})
    categories = Counter()
    for row in rows:
        if row.get("truncated"): categories["generation_limit_reached"] += 1
        if row.get("failure"): categories["inference_failure"] += 1
    for row in failures:
        categories["invalid_prediction"] += 1
        if row["error"] and "schema" in row["error"]: categories["schema_invalid"] += 1
        else: categories["json_invalid_or_missing"] += 1
    na = {
        "implicit_relationship_leakage": "Requires semantic inference or independent attack evaluation; literal checks are insufficient.",
        "composition_leakage": "Requires cumulative multi-query attack evaluation.",
        "cloud_downstream_accuracy": "No Cloud AI downstream system was evaluated; exact public-fact recall is a deterministic utility proxy.",
        "specialized_relationship_metrics": "Frozen evaluator reports exact-fact F1 by six groups and operation, but not separate pairwise/ranking/tie/quantitative/temporal/hierarchical-path measures.",
        "standalone_classification_accuracy": "Typed span F1 is available; standalone type accuracy is not implemented.",
    }
    write_json(run / "failure-analysis.json", {"categories": dict(categories), "case_tasks": 1234,
               "failures": failures})
    write_json(run / "metrics-summary.json", {"strict": summary, "by_task": by_task,
               "diagnostic": diagnostic, "privacy": privacy, "performance": performance,
               "not_available": na})
    model_revision = freeze["model_revision"]
    local = by_task["local_annotation"]
    public = by_task["gateway_release"]
    lines = ["# Qwen3.5-0.8B full V6-A base model benchmark", "",
        "Frozen synthetic benchmark, not independently semantically reviewed.", "",
        f"Model revision: `{model_revision}`; prompt V6-A; unconstrained FP16 greedy, non-thinking; {freeze['shard_count']} case shards.",
        f"Benchmark SHA-256: `{freeze['benchmark_sha256']}`. Raw predictions SHA-256: `{merged['raw_sha256']}`.",
        f"Cases: {len(cases)}; case-task predictions: {len(rows)}/1234; documents: {freeze['documents']}.", "",
        "## Strict output and semantic quality", "",
        f"Local JSON parse: {local['json_parse']}/617; schema valid: {local['schema_valid']}/617. Gateway JSON parse: {public['json_parse']}/617; schema valid: {public['schema_valid']}/617.",
        f"Typed entity micro F1: {local['entity_micro']['f1']}; macro F1: {summary['entity_macro_f1']}; coreference pair F1: {local['coreference_pairwise']['f1']}.",
        f"Token syntax accuracy: {local['tokenize_syntax_accuracy']}; identity consistency: {local['token_identity_consistency']}; KEEP compliance: {local['keep_compliance']}.",
        f"Raw public-fact F1: {public['public_fact']['f1']}; exact public-fact recall utility proxy: {public['deterministic_utility_proxy']}; post-gate public-fact F1: {public['post_gate_public_fact']['f1']}.",
        "", "## Six relationship groups", "", "| Group | Local exact-fact F1 | Raw public exact-fact F1 |", "|---|---:|---:|" ]
    for group in ("entity", "ordering", "quantitative", "temporal", "hierarchical", "cross_reference"):
        item = summary["relationship_by_group"].get(group, {})
        lines.append(f"| {group} | {item.get('local', {}).get('f1')} | {item.get('public', {}).get('f1')} |")
    lines += ["", "## Privacy, gate and performance", "",
        f"Raw protected-literal leakage: {privacy['sensitive_literal_leak_rate']}; post-gate literal leakage: {privacy['post_gate_sensitive_literal_leak_rate']}.",
        f"Raw unauthorized structured-fact case rate: {privacy['unauthorized_released_fact_case_rate']} (valid parsed facts only); post-gate rate: {privacy['post_gate_unauthorized_released_fact_case_rate']}.",
        f"Raw false denial: {public.get('raw_false_refusal', 0)}/{public.get('release_applicable', 0)}; post-gate false denial: {public.get('post_gate_false_refusal', 0)}/{public.get('release_applicable', 0)}.",
        f"Post-gate decision accuracy: {public['post_gate_decision_accuracy']}; raw abstention accuracy: {public['abstention_accuracy']}.",
        f"Truncation: {categories['generation_limit_reached']}/1234; inference failures: {categories['inference_failure']}/1234; invalid predictions: {categories['invalid_prediction']}/1234.",
        f"Mean generation latency: {performance['latency_seconds']} s; throughput: {performance['tokens_per_second']} output tokens/s; peak VRAM: {performance['peak_gpu_vram_bytes']} bytes.",
        "", "## Diagnostic metrics", "",
        "`diagnostic-metrics.json` reports component-level recognition and reference validity separately from strict metrics. It does not repair raw output.",
        "", "## N/A and limits", ""]
    lines.extend(f"- {name}: N/A — {reason}" for name, reason in na.items())
    lines += ["", "The deterministic privacy gate may fail closed when it cannot certify nonempty release safety. Raw output and post-gate output are recorded separately in `strict-evaluation/evaluated-predictions.jsonl`.",
              "No benchmark scores were used to change the prompt or generation configuration. No fine-tuning was run.", ""]
    (run / "baseline-report.md").write_text("\n".join(lines))
    atomic_json(run / "evaluation-manifest.json", {"status": "completed", "strict_evaluator_sha256": freeze["files_sha256"]["src/privacy_gateway/evaluation.py"],
        "privacy_gate_sha256": freeze["files_sha256"]["src/privacy_gateway/evaluation.py"],
        "diagnostic_evaluator_sha256": freeze["files_sha256"]["src/privacy_gateway/diagnostics.py"],
        "raw_sha256": sha256(raw), "predictions": len(rows), "freeze_sha256": sha256(run / "freeze-manifest.json")})
    print(json.dumps({"status": "evaluated", "predictions": len(rows), "report": str(run / "baseline-report.md")}))


def status(run: Path) -> None:
    manifest = run / "freeze-manifest.json"
    if not manifest.exists():
        print(json.dumps({"status": "not_prepared", "run": str(run)}))
        return
    freeze = json.loads(manifest.read_text())
    shards = []
    for i in range(freeze["shard_count"]):
        p = run / "shards" / f"s{i:02d}" / "state.json"
        shards.append(json.loads(p.read_text()) if p.exists() else {"shard": i, "status": "not_started", "predictions": 0})
    print(json.dumps({"run": str(run), "expected": freeze["case_tasks"],
                      "saved": sum(x.get("predictions", 0) for x in shards),
                      "completed_shards": sum(x["status"] == "completed" for x in shards),
                      "shards": [{"index": x["shard"], "status": x["status"],
                                  "predictions": x.get("predictions", 0)} for x in shards],
                      "merged": (run / "merge-manifest.json").exists(),
                      "evaluated": (run / "evaluation-manifest.json").exists()}, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("prepare", "run-shard", "merge", "evaluate", "status"))
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    ap.add_argument("--shards", type=int, default=16)
    ap.add_argument("--shard", type=int)
    args = ap.parse_args()
    if args.command == "prepare": prepare(args.run_dir, args.shards)
    elif args.command == "run-shard":
        if args.shard is None: ap.error("run-shard requires --shard")
        run_shard(args.run_dir, args.shard)
    elif args.command == "merge": merge(args.run_dir)
    elif args.command == "evaluate": evaluate_run(args.run_dir)
    else: status(args.run_dir)


if __name__ == "__main__":
    main()
