#!/usr/bin/env python3
"""Download completed shards and fill free Kaggle GPU slots without re-uploading inputs."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from privacy_gateway.core import read_jsonl, sha256, write_json

KAGGLE = str(Path(sys.executable).with_name("kaggle"))
RUN_ID = "baseline-v5-001"
SHARDS = 8
GPU_SLOTS = 2


def kaggle(*args):
    result = subprocess.run((KAGGLE, *args), text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    output = result.stdout.strip()
    if result.returncode or "kernel push error:" in output.lower():
        missing_kernel = ("404 client error" in output.lower()
                          or ("cannot access kernel" in output.lower()
                              and "permission 'kernels.get' was denied" in output.lower()))
        if missing_kernel and args[:2] == ("kernels", "status"):
            return None, "not_found"
        return None, "gpu_slot_limit" if "maximum batch gpu session count" in output.lower() else "kaggle_cli_error"
    return output, None


def main():
    active = 0
    state = []
    for index in range(SHARDS):
        folder = ROOT / "results/baseline" / f"{RUN_ID}-s{index:02d}"
        manifest_path = folder / "run-manifest.json"
        manifest = json.loads(manifest_path.read_text())
        raw = folder / "raw-predictions.jsonl"
        if raw.exists() and (folder / "gpu-run-manifest.json").exists():
            gpu = json.loads((folder / "gpu-run-manifest.json").read_text())
            expected = {(r["case_id"], r["task"]) for r in read_jsonl(folder / "inference-inputs.jsonl")}
            actual = [(r["case_id"], r["task"]) for r in read_jsonl(raw)]
            if (len(actual) != len(expected) or set(actual) != expected
                    or gpu.get("output_sha256") != sha256(raw)
                    or gpu.get("input_sha256") != sha256(folder / "inference-inputs.jsonl")):
                raise RuntimeError(f"Incomplete or corrupted Kaggle output: {folder}")
            manifest["status"] = "shard_downloaded"
            manifest["raw_predictions_sha256"] = sha256(raw)
        elif manifest["status"] in ("submitted", "running", "queued"):
            output, error = kaggle("kernels", "status", manifest["kernel_ref"])
            if error == "not_found":
                manifest["status"] = "pending_gpu_slot"
                manifest["blocker"] = "Remote notebook session not found; shard must restart from the beginning"
            elif error:
                raise RuntimeError(f"Unable to check {manifest['kernel_ref']}: {error}")
            elif "COMPLETE" in output:
                downloaded, error = kaggle("kernels", "output", manifest["kernel_ref"], "-p", str(folder))
                if error:
                    raise RuntimeError(f"Unable to download {manifest['kernel_ref']}: {error}")
                if not raw.exists() or not (folder / "gpu-run-manifest.json").exists():
                    raise RuntimeError(f"Kaggle output missing files: {folder}")
                gpu = json.loads((folder / "gpu-run-manifest.json").read_text())
                expected = {(r["case_id"], r["task"]) for r in read_jsonl(folder / "inference-inputs.jsonl")}
                actual = [(r["case_id"], r["task"]) for r in read_jsonl(raw)]
                if (len(actual) != len(expected) or set(actual) != expected
                        or gpu.get("output_sha256") != sha256(raw)
                        or gpu.get("input_sha256") != sha256(folder / "inference-inputs.jsonl")):
                    raise RuntimeError(f"Incomplete or corrupted Kaggle output: {folder}")
                manifest["status"] = "shard_downloaded"
                manifest["raw_predictions_sha256"] = sha256(raw)
            elif "CANCELLED" in output or "STOPPED" in output:
                manifest["status"] = "pending_gpu_slot"
                manifest["blocker"] = "Remote job was cancelled; shard must restart from the beginning"
            elif "ERROR" in output or "FAILED" in output:
                manifest["status"] = "failed"
                manifest["blocker"] = output
            else:
                manifest["status"] = "running" if "RUNNING" in output else "queued"
                active += 1
        write_json(manifest_path, manifest)
        state.append(manifest)
    for index, manifest in enumerate(state):
        if active >= GPU_SLOTS:
            break
        if manifest["status"] != "pending_gpu_slot":
            continue
        kernel_dir = ROOT / "kaggle/baseline/build" / f"{RUN_ID}-s{index:02d}" / "kernel"
        output, error = kaggle("kernels", "push", "-p", str(kernel_dir))
        if error == "gpu_slot_limit":
            break
        if error:
            raise RuntimeError(f"Unable to submit {manifest['kernel_ref']}: {error}")
        manifest["status"] = "submitted"
        manifest.pop("blocker", None)
        write_json(ROOT / "results/baseline" / f"{RUN_ID}-s{index:02d}" / "run-manifest.json", manifest)
        active += 1
    progress = {"run_id": RUN_ID, "shards": SHARDS,
                "by_status": {status: sum(m["status"] == status for m in state) for status in sorted({m["status"] for m in state})},
                "active_slots_used": active,
                "case_tasks_downloaded": sum(sum(m["tasks"].values()) for m in state if m["status"] == "shard_downloaded"),
                "kernel_refs": {m["run_id"]: m["kernel_ref"] for m in state}}
    write_json(ROOT / "results/baseline" / f"{RUN_ID}-progress.json", progress)
    print(json.dumps(progress, ensure_ascii=False))


if __name__ == "__main__":
    main()
