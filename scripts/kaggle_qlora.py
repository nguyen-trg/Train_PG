#!/usr/bin/env python3
"""Package local QLoRA source/data, submit private Kaggle GPU jobs, collect outputs."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from privacy_gateway.core import sha256, write_json
from download_qwen35 import verify

BASE = ROOT / "results/training"
JOBS = BASE / "kaggle-jobs"
KAGGLE = str(Path(sys.executable).with_name("kaggle"))
FILES = ["configs/prompt-contract.json", "configs/prompt-contract-v6a.json",
         "configs/field-instructions-v6.json", "configs/local-qwen35-v6.json",
         "configs/qlora-training.yaml", "src/privacy_gateway/__init__.py",
         "src/privacy_gateway/core.py", "src/privacy_gateway/prompt_v6.py",
         "src/privacy_gateway/qlora_data.py", "scripts/download_qwen35.py",
         "scripts/qlora_train.py", "results/training/training-data-audit.json",
         "scripts/qlora_vram_preflight.py",
         "results/training/derived/train.jsonl", "results/training/derived/validation.jsonl"]


def kaggle(*args) -> str:
    result = subprocess.run([KAGGLE, *args], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    lower = result.stdout.lower()
    if result.returncode or "kernel push error:" in lower:
        reason = "gpu_quota" if "maximum weekly gpu quota" in lower else "gpu_session_limit" if "maximum batch gpu session" in lower else "kaggle_cli_error"
        raise RuntimeError(f"Kaggle {' '.join(args[:2])} failed: {reason}; inspect the Kaggle CLI locally")
    return result.stdout


def authenticated() -> None:
    config = os.environ.get("KAGGLE_CONFIG_DIR")
    if not (Path(config, "kaggle.json").is_file() if config else False) and not (Path.home() / ".kaggle/kaggle.json").exists() and not os.environ.get("KAGGLE_API_TOKEN"):
        raise RuntimeError("Kaggle credentials are not configured")
    kaggle("--version")


def bundle_paths(mode: str, resume: str | None) -> list[str]:
    paths = list(FILES)
    if mode in ("smoke", "full"):
        preflight = BASE / "vram-preflight-kaggle" / "summary.json"
        if not preflight.is_file():
            raise RuntimeError("Kaggle VRAM preflight summary required before training")
        summary = json.loads(preflight.read_text())
        if summary.get("decision") != "LOCAL_PREFLIGHT_PASSED" or summary.get("config_sha256") != sha256(ROOT / "configs/qlora-training.yaml"):
            raise RuntimeError("Kaggle VRAM preflight did not pass for current config")
        paths.append(str(preflight.relative_to(ROOT)))
    if mode == "full":
        report = BASE / "training-smoke-report.md"
        if not report.is_file() or "Decision: **READY_FOR_FULL_TRAINING**." not in report.read_text():
            raise RuntimeError("Successful Kaggle/local smoke report required for full training")
        paths.append("results/training/training-smoke-report.md")
    if resume:
        checkpoint = BASE / "checkpoints/full" / resume
        if mode != "full" or not checkpoint.is_dir():
            raise RuntimeError("Exact local full-training checkpoint required for resume")
        paths += [str(p.relative_to(ROOT)) for p in checkpoint.rglob("*") if p.is_file()]
        paths += ["results/training/training-manifest.json", "results/training/training-history.jsonl"]
    if any(not (ROOT / p).is_file() for p in paths):
        raise RuntimeError("QLoRA bundle source file missing")
    return paths


def submit(mode: str, run_id: str, resume: str | None, wait: bool) -> None:
    authenticated()
    if not run_id.replace("-", "").isalnum() or not run_id.islower():
        raise ValueError("Use a lowercase alphanumeric run ID with hyphens")
    job = JOBS / run_id
    if job.exists():
        raise FileExistsError(job)
    cfg = json.loads((ROOT / "configs/local-qwen35-v6.json").read_text())
    model = verify(ROOT / cfg["model_path"], cfg)
    audit = json.loads((BASE / "training-data-audit.json").read_text())
    if audit["decision"] != "READY_FOR_TRAINING" or model["file_sha256"] != audit["model_file_sha256"]:
        raise RuntimeError("Local training audit or model files changed")
    paths = bundle_paths(mode, resume)
    data = job / "dataset"; kernel = job / "kernel"
    data.mkdir(parents=True); kernel.mkdir()
    archive = data / "qlora-bundle.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as dest:
        for path in paths:
            dest.write(ROOT / path, path)
    dataset_slug = f"privacy-gateway-qlora-{run_id}"
    dataset_ref = f"nguyendio/{dataset_slug}"
    write_json(data / "dataset-metadata.json", {"title": dataset_slug, "id": dataset_ref,
        "licenses": [{"name": "unknown"}]})
    template = (ROOT / "kaggle/qlora/runner.py").read_text()
    job_json = json.dumps({"mode": mode, "resume_checkpoint": resume})
    (kernel / "runner.py").write_text(template.replace("'__QLORA_JOB_JSON__'", repr(job_json)))
    kernel_slug = f"privacy-gateway-qlora-{mode}-{run_id}"
    kernel_ref = f"nguyendio/{kernel_slug}"
    write_json(kernel / "kernel-metadata.json", {"id": kernel_ref, "title": kernel_slug,
        "code_file": "runner.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [dataset_ref], "competition_sources": [],
        "kernel_sources": [], "model_sources": []})
    state = {"status": "packaged", "mode": mode, "run_id": run_id,
        "dataset_ref": dataset_ref, "kernel_ref": kernel_ref,
        "bundle_sha256": sha256(archive), "source_sha256": {p: sha256(ROOT / p) for p in paths},
        "runner_sha256": sha256(kernel / "runner.py"), "resume_checkpoint": resume,
        "model_revision": cfg["model_revision"]}
    write_json(job / "job-manifest.json", state)
    kaggle("datasets", "create", "-p", str(data))
    state["status"] = "dataset_uploaded"; write_json(job / "job-manifest.json", state)
    kaggle("kernels", "push", "-p", str(kernel))
    state["status"] = "submitted"; write_json(job / "job-manifest.json", state)
    print(json.dumps({"status": "submitted", "kernel_ref": kernel_ref,
                      "dataset_ref": dataset_ref, "bundle_sha256": state["bundle_sha256"]}))
    if wait:
        collect(run_id, wait=True)


def collect(run_id: str, wait: bool) -> None:
    authenticated()
    job = JOBS / run_id
    state_path = job / "job-manifest.json"
    state = json.loads(state_path.read_text())
    if state["status"] not in ("submitted", "running", "failed"):
        raise RuntimeError(f"Job is not submitted: {state['status']}")
    failed = False
    while True:
        status = kaggle("kernels", "status", state["kernel_ref"]).lower()
        if "complete" in status:
            break
        if "error" in status or "failed" in status or "cancel" in status:
            failed = True
            break
        state["status"] = "running"; write_json(state_path, state)
        if not wait:
            print(json.dumps({"status": "running", "kernel_ref": state["kernel_ref"]}))
            return
        time.sleep(30)
    download = job / "download"
    download.mkdir(exist_ok=True)
    kaggle("kernels", "output", state["kernel_ref"], "-p", str(download))
    files = list(download.rglob("gpu-job-manifest.json"))
    if len(files) != 1:
        raise RuntimeError("Kaggle GPU job manifest missing from downloaded output")
    output = files[0].parent
    gpu = json.loads(files[0].read_text())
    if gpu["mode"] != state["mode"] or gpu["model_revision"] != state["model_revision"]:
        raise RuntimeError("Downloaded GPU job model or mode differs from pinned manifest")
    failed = failed or gpu["exit_code"] != 0
    names = ("vram-preflight-summary.json",) if state["mode"] == "preflight" else (("training-smoke-manifest.json", "training-smoke-history.jsonl", "training-smoke-report.md") if state["mode"] == "smoke" else ("training-manifest.json", "training-history.jsonl"))
    available = [name for name in names if (output / name).is_file()]
    if not failed and len(available) != len(names):
        raise RuntimeError("Downloaded training artifacts incomplete")
    for name in available:
        target = BASE / "vram-preflight-kaggle" / "summary.json" if name == "vram-preflight-summary.json" else BASE / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            archived = job / ("previous-" + name)
            if archived.exists(): raise RuntimeError(f"Prior archive exists: {archived}")
            target.rename(archived)
        shutil.copy2(output / name, target)
    ckpt = output / "checkpoints" / state["mode"]
    if state["mode"] != "preflight" and not failed and (not ckpt.is_dir() or not list(ckpt.glob("checkpoint-*"))):
        raise RuntimeError("Downloaded adapter checkpoints missing")
    target = BASE / "checkpoints" / state["mode"]
    if ckpt.is_dir() and list(ckpt.glob("checkpoint-*")):
        if target.exists():
            archive = job / "previous-checkpoints"
            if archive.exists(): raise RuntimeError("Prior checkpoint archive exists")
            target.rename(archive)
        shutil.copytree(ckpt, target)
    state["status"] = "collected_partial" if failed else "collected"
    state["downloaded_adapter_sha256"] = {p.name: sha256(p / "adapter_model.safetensors") for p in target.glob("checkpoint-*") if (p / "adapter_model.safetensors").is_file()} if target.exists() else {}
    write_json(state_path, state)
    print(json.dumps({"status": state["status"], "mode": state["mode"],
                      "checkpoint_count": len(state["downloaded_adapter_sha256"]),
                      "kernel_ref": state["kernel_ref"]}))


def retry_submit(run_id: str, wait: bool) -> None:
    authenticated()
    job = JOBS / run_id
    path = job / "job-manifest.json"
    state = json.loads(path.read_text())
    if state["status"] != "dataset_uploaded":
        raise RuntimeError("Only an uploaded dataset awaiting kernel submission can be retried")
    kaggle("kernels", "push", "-p", str(job / "kernel"))
    state["status"] = "submitted"; write_json(path, state)
    print(json.dumps({"status": "submitted", "kernel_ref": state["kernel_ref"]}))
    if wait:
        collect(run_id, wait=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    send = sub.add_parser("submit")
    send.add_argument("--mode", choices=("preflight", "smoke", "full"), required=True)
    send.add_argument("--run-id", required=True)
    send.add_argument("--resume-checkpoint")
    send.add_argument("--wait", action="store_true")
    get = sub.add_parser("collect")
    get.add_argument("--run-id", required=True)
    get.add_argument("--wait", action="store_true")
    retry = sub.add_parser("retry-submit")
    retry.add_argument("--run-id", required=True)
    retry.add_argument("--wait", action="store_true")
    opts = ap.parse_args()
    if opts.command == "submit": submit(opts.mode, opts.run_id, opts.resume_checkpoint, opts.wait)
    elif opts.command == "collect": collect(opts.run_id, opts.wait)
    else: retry_submit(opts.run_id, opts.wait)


if __name__ == "__main__":
    main()
