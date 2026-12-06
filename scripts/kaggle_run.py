#!/usr/bin/env python3
"""Prepare a private Kaggle dataset and submit/poll/download a baseline script."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from privacy_gateway.core import prepare, read_jsonl, sha256, write_json
from privacy_gateway.prompt_v6 import prepare_v6
from privacy_gateway.evaluation import evaluate
KAGGLE = str(Path(sys.executable).with_name("kaggle"))


def run(*args):
    result = subprocess.run(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    # Kaggle CLI 2.2.5 can return exit code 0 for a rejected kernel push.
    lower = result.stdout.lower()
    rejected = "kernel push error:" in lower
    if result.returncode or rejected:
        # Kaggle errors occasionally include credential details. Do not echo raw output.
        if "maximum weekly gpu quota" in lower:
            reason = "weekly_gpu_quota_exhausted"
        elif "maximum batch gpu session count" in lower:
            reason = "gpu_session_limit"
        else:
            reason = "kaggle_push_rejected" if rejected else f"exit {result.returncode}"
        raise RuntimeError(f"Command failed: {args[:3]} ({reason}); inspect Kaggle CLI locally")
    return result.stdout


def preflight():
    if not Path(KAGGLE).exists():
        raise RuntimeError("Kaggle CLI is not installed")
    configured_dir = os.getenv("KAGGLE_CONFIG_DIR")
    configured_file = Path(configured_dir) / "kaggle.json" if configured_dir else None
    if not (os.getenv("KAGGLE_API_TOKEN") or (os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY")) or (Path.home() / ".kaggle/kaggle.json").exists() or (configured_file and configured_file.exists())):
        raise RuntimeError("Kaggle authentication is not configured")
    version = run(KAGGLE, "--version").strip()
    run(KAGGLE, "kernels", "files", "nguyendio/notebook2f33a9173b")
    return version


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", required=True)
    p.add_argument("--mode", choices=("smoke", "baseline"), required=True)
    p.add_argument("--poll-seconds", type=int, default=30)
    p.add_argument("--submit-only", action="store_true", help="Submit and return; keep the Kaggle job running")
    p.add_argument("--prompt-version", choices=("v1", "v2", "v3", "v4", "v5", "v6a", "v6b"), default="v1")
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--shard-count", type=int, default=1)
    p.add_argument("--output-base", default="results/baseline", help="Local result directory under project root")
    a = p.parse_args()
    if not a.run_id.replace("-", "").replace("_", "").isalnum():
        raise ValueError("run-id must be alphanumeric with hyphens/underscores")
    if a.shard_count < 1 or not 0 <= a.shard_index < a.shard_count:
        raise ValueError("shard-index must be in [0, shard-count)")
    if a.shard_count > 1 and (a.mode != "baseline" or a.prompt_version != "v5"):
        raise ValueError("Sharding is supported only for the frozen V5 baseline")
    if a.prompt_version in ("v6a", "v6b") and a.mode != "smoke":
        raise ValueError("V6 ablation is limited to smoke cases; no full benchmark submission")
    output_base = (ROOT / a.output_base).resolve()
    if not output_base.is_relative_to((ROOT / "results").resolve()):
        raise ValueError("output-base must be under results/")
    output = output_base / a.run_id
    if output.exists():
        raise FileExistsError(output)
    source = ROOT / ("Data/smoke-cases.jsonl" if a.mode == "smoke" else "benchmarks/v1/benchmark.jsonl")
    if a.mode == "baseline" and a.prompt_version == "v5":
        frozen = json.loads((ROOT / "results/baseline/v5-frozen-manifest.json").read_text())
        if frozen["decision"] != "READY_FOR_BASELINE" or any(sha256(ROOT / name) != digest for name, digest in frozen["hashes"].items()):
            raise RuntimeError("V5 frozen contract changed or is not ready")
    config_path = ROOT / "configs" / (f"baseline-{a.prompt_version}.json" if a.prompt_version in ("v5", "v6a", "v6b") else "baseline.json")
    config = json.loads(config_path.read_text())
    config["prompt_version"] = a.prompt_version
    if a.prompt_version == "v4":
        config["max_input_tokens"] = 6144
    kaggle_version = preflight()
    output.mkdir(parents=True)
    write_json(output / "inference-config.json", config)
    inputs = output / "inference-inputs.jsonl"
    if a.shard_count > 1:
        all_inputs = output / "all-inference-inputs.tmp.jsonl"
        prepare(source, all_inputs, a.prompt_version)
        selected_cases = {case["case_id"] for index, case in enumerate(read_jsonl(source)) if index % a.shard_count == a.shard_index}
        counts = {task: 0 for task in ("local_annotation", "gateway_release")}
        with inputs.open("w") as destination:
            for row in read_jsonl(all_inputs):
                if row["case_id"] in selected_cases:
                    destination.write(json.dumps(row, ensure_ascii=False) + "\n")
                    counts[row["task"]] += 1
        all_inputs.unlink()
    else:
        counts = prepare_v6(source, inputs, a.prompt_version) if a.prompt_version in ("v6a", "v6b") else prepare(source, inputs, a.prompt_version)
        selected_cases = None
    dataset_slug = f"privacy-gateway-{a.run_id}".lower().replace("_", "-")
    dataset_ref = f"nguyendio/{dataset_slug}"
    package = ROOT / "kaggle/baseline/build" / a.run_id
    package.mkdir(parents=True, exist_ok=False)
    data_dir = package / "data"
    data_dir.mkdir()
    shutil.copyfile(inputs, data_dir / inputs.name)
    shutil.copyfile(output / "inference-config.json", data_dir / "inference-config.json")
    write_json(data_dir / "dataset-metadata.json", {"title": dataset_slug, "id": dataset_ref, "licenses": [{"name": "unknown"}]})
    kernel_dir = package / "kernel"
    kernel_dir.mkdir()
    shutil.copyfile(ROOT / "kaggle/baseline/runner.py", kernel_dir / "runner.py")
    kernel_slug = f"privacy-gateway-{a.mode}-{a.run_id}".lower().replace("_", "-")
    kernel_ref = f"nguyendio/{kernel_slug}"
    kernel_metadata = json.loads((ROOT / "kaggle/baseline/kernel-metadata.json").read_text())
    kernel_metadata.update({"id": kernel_ref, "title": kernel_slug, "dataset_sources": [dataset_ref]})
    if kernel_metadata["kernel_sources"] != [config["model_source"]] or not kernel_metadata["is_private"]:
        raise RuntimeError("Kaggle metadata violates pinned private model-source contract")
    write_json(kernel_dir / "kernel-metadata.json", kernel_metadata)
    state = {"run_id": a.run_id, "mode": a.mode, "status": "prepared", "kaggle_cli_version": kaggle_version,
             "kernel_ref": kernel_ref, "dataset_ref": dataset_ref, "benchmark_sha256": sha256(source), "tasks": counts,
             "prompt_version": a.prompt_version,
             "shard_index": a.shard_index, "shard_count": a.shard_count,
             "shard_case_count": len(selected_cases) if selected_cases is not None else sum(counts.values()) // 2,
             "inference_input_sha256": sha256(inputs),
             "prompt_contract_sha256": sha256(ROOT / "configs" / ("prompt-contract.json" if a.prompt_version == "v1" else f"prompt-contract-{a.prompt_version}.json")),
             "semantic_guidance_sha256": sha256(ROOT / "configs/semantic-guidance-v1.json") if a.prompt_version == "v4" else None,
             "field_instruction_sha256": sha256(ROOT / "configs/field-instructions-v5.json") if a.prompt_version == "v5" else None,
             "v6_field_instruction_sha256": sha256(ROOT / "configs/field-instructions-v6.json") if a.prompt_version in ("v6a", "v6b") else None,
             "few_shot_examples_sha256": sha256(ROOT / "configs/few-shot-examples-v6.json") if a.prompt_version == "v6b" else None,
             "generation_config_sha256": sha256(config_path),
             "prompt_builder_sha256": sha256(ROOT / "src/privacy_gateway/core.py"),
             "v6_prompt_builder_sha256": sha256(ROOT / "src/privacy_gateway/prompt_v6.py") if a.prompt_version in ("v6a", "v6b") else None,
             "inference_runner_sha256": sha256(ROOT / "kaggle/baseline/runner.py"),
             "evaluator_sha256": sha256(ROOT / "src/privacy_gateway/evaluation.py"),
             "output_schema_sha256": {task: sha256(ROOT / "Data/schemas" / f"{task}.schema.json") for task in counts}}
    write_json(output / "run-manifest.json", state)
    run(KAGGLE, "datasets", "create", "-p", str(data_dir))
    state["status"] = "dataset_uploaded"
    write_json(output / "run-manifest.json", state)
    try:
        run(KAGGLE, "kernels", "push", "-p", str(kernel_dir))
    except RuntimeError as error:
        state["status"] = "pending_gpu_quota" if "weekly_gpu_quota_exhausted" in str(error) else "pending_gpu_slot" if "gpu_session_limit" in str(error) else "push_failed"
        state["blocker"] = str(error)
        write_json(output / "run-manifest.json", state)
        raise
    state["status"] = "submitted"
    write_json(output / "run-manifest.json", state)
    if a.submit_only:
        print(json.dumps({"status": "submitted", "kernel_ref": kernel_ref, "run_id": a.run_id}))
        return
    while True:
        status = run(KAGGLE, "kernels", "status", kernel_ref).lower()
        if any(term in status for term in ("error", "failed", "cancelled")):
            state["status"] = "failed"
            write_json(output / "run-manifest.json", state)
            raise RuntimeError("Kaggle job failed; inspect Kaggle job logs")
        if "complete" in status:
            break
        time.sleep(a.poll_seconds)
    run(KAGGLE, "kernels", "output", kernel_ref, "-p", str(output))
    raw = output / "raw-predictions.jsonl"
    expected = {(c["case_id"], t) for c in read_jsonl(source) for t in counts}
    actual = [(r["case_id"], r["task"]) for r in read_jsonl(raw)]
    if len(actual) != len(expected) or set(actual) != expected:
        state["status"] = "incomplete_predictions"
        write_json(output / "run-manifest.json", state)
        raise RuntimeError("Downloaded predictions are incomplete or duplicated")
    if a.shard_count > 1:
        state["status"] = "shard_downloaded"
        state["raw_predictions_sha256"] = sha256(raw)
        write_json(output / "run-manifest.json", state)
        return
    eval_dir = output / "evaluation"
    evaluate(source, raw, eval_dir)
    for child in eval_dir.iterdir():
        child.rename(output / child.name)
    eval_dir.rmdir()
    state["status"] = "completed"
    state["raw_predictions_sha256"] = sha256(raw)
    write_json(output / "run-manifest.json", state)


if __name__ == "__main__":
    main()
