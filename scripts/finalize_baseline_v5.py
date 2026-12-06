#!/usr/bin/env python3
"""Verify and merge complete V5 baseline shards, then evaluate locally."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from privacy_gateway.core import read_jsonl, sha256, write_json
from privacy_gateway.evaluation import evaluate

TASKS = ("local_annotation", "gateway_release")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", default="baseline-v5-001")
    p.add_argument("--shard-count", type=int, default=8)
    a = p.parse_args()
    frozen = json.loads((ROOT / "results/baseline/v5-frozen-manifest.json").read_text())
    if frozen["decision"] != "READY_FOR_BASELINE" or any(sha256(ROOT / name) != digest for name, digest in frozen["hashes"].items()):
        raise RuntimeError("Frozen V5 contract hash mismatch")
    benchmark = ROOT / "benchmarks/v1/benchmark.jsonl"
    cases = list(read_jsonl(benchmark))
    expected = {(case["case_id"], task) for case in cases for task in TASKS}
    all_rows, sources, missing = [], [], []
    for index in range(a.shard_count):
        folder = ROOT / "results/baseline" / f"{a.run_id}-s{index:02d}"
        raw, gpu_path = folder / "raw-predictions.jsonl", folder / "gpu-run-manifest.json"
        if not raw.exists() or not gpu_path.exists():
            missing.append(str(folder))
            continue
        manifest = json.loads((folder / "run-manifest.json").read_text())
        gpu = json.loads(gpu_path.read_text())
        cfg = json.loads((folder / "inference-config.json").read_text())
        shard_cases = {case["case_id"] for case_index, case in enumerate(cases) if case_index % a.shard_count == index}
        shard_expected = {(cid, task) for cid in shard_cases for task in TASKS}
        rows = list(read_jsonl(raw))
        actual = [(r.get("case_id"), r.get("task")) for r in rows]
        if (manifest.get("shard_index") != index or manifest.get("shard_count") != a.shard_count
                or manifest.get("benchmark_sha256") != sha256(benchmark)
                or manifest.get("inference_input_sha256") != sha256(folder / "inference-inputs.jsonl")
                or len(actual) != len(shard_expected) or set(actual) != shard_expected
                or gpu.get("predictions") != len(actual)
                or gpu.get("input_sha256") != sha256(folder / "inference-inputs.jsonl")
                or gpu.get("output_sha256") != sha256(raw)
                or gpu.get("model_id") != frozen["model_id"]
                or gpu.get("model_revision") != frozen["model_revision"]
                or gpu.get("model_source") != frozen["model_source"]
                or gpu.get("model_file_sha256") != frozen["model_file_sha256"]
                or cfg != json.loads((ROOT / "configs/baseline-v5.json").read_text())
                or any(manifest.get(key) != frozen["hashes"][name] for key, name in (
                    ("prompt_contract_sha256", "configs/prompt-contract-v5.json"),
                    ("field_instruction_sha256", "configs/field-instructions-v5.json"),
                    ("generation_config_sha256", "configs/baseline-v5.json"),
                    ("prompt_builder_sha256", "src/privacy_gateway/core.py"),
                    ("evaluator_sha256", "src/privacy_gateway/evaluation.py"),
                    ("inference_runner_sha256", "kaggle/baseline/runner.py")))):
            raise RuntimeError(f"Invalid or mismatched shard: {folder}")
        all_rows.extend(rows)
        sources.append({"run_id": folder.name, "kernel_ref": manifest["kernel_ref"],
                        "predictions": len(rows), "raw_sha256": sha256(raw), "gpu": gpu.get("gpu")})
    if missing:
        progress = {"status": "waiting_for_shards", "received_shards": len(sources),
                    "expected_shards": a.shard_count, "received_predictions": len(all_rows),
                    "missing": missing, "sources": sources}
        write_json(ROOT / "results/baseline" / f"{a.run_id}-progress.json", progress)
        print(json.dumps(progress, ensure_ascii=False))
        raise SystemExit(2)
    keys = [(r["case_id"], r["task"]) for r in all_rows]
    if len(keys) != len(expected) or set(keys) != expected:
        raise RuntimeError("Merged baseline is incomplete or has duplicate predictions")
    output = ROOT / "results/baseline" / a.run_id
    output.mkdir(parents=True, exist_ok=True)
    raw = output / "raw-predictions.jsonl"
    merged_bytes = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in all_rows).encode()
    expected_hash = hashlib.sha256(merged_bytes).hexdigest()
    if raw.exists():
        if sha256(raw) != expected_hash:
            raise RuntimeError("Existing merged raw predictions differ from verified shards")
    else:
        raw.write_bytes(merged_bytes)
    (output / "inference-config.json").write_bytes((ROOT / "configs/baseline-v5.json").read_bytes())
    evaluation_dir = ROOT / "results/baseline" / f"{a.run_id}-evaluation"
    if not (evaluation_dir / "metrics-summary.json").exists():
        if evaluation_dir.exists():
            raise RuntimeError("Partial evaluation directory needs inspection")
        summary = evaluate(benchmark, raw, evaluation_dir)
    else:
        summary = json.loads((evaluation_dir / "metrics-summary.json").read_text())
    for artifact in evaluation_dir.iterdir():
        if artifact.is_file():
            shutil.copy2(artifact, output / artifact.name)
    write_json(output / "run-manifest.json", {
        "status": "completed", "run_id": a.run_id, "prompt_version": "v5",
        "benchmark_sha256": sha256(benchmark), "raw_predictions_sha256": sha256(raw),
        "frozen_manifest_sha256": sha256(ROOT / "results/baseline/v5-frozen-manifest.json"),
        "shards": sources, "cases": len(cases), "case_tasks": len(all_rows),
        "synthetic_no_independent_semantic_review": True})
    print(json.dumps({"status": "completed", "cases": summary["cases"],
                      "case_tasks": summary["expected_tasks"], "output": str(output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
