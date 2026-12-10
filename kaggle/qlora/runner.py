"""Kaggle GPU entrypoint. Local source bundle is the only training code."""
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

WORK = Path("/kaggle/working")
PROJECT = Path("/tmp/privacy-gateway-qlora-project")
OUTPUT = WORK / "qlora-output"
JOB_JSON = '__QLORA_JOB_JSON__'


def main():
    job = json.loads(JOB_JSON)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    packages = ["transformers==5.25.0", "peft==0.22.0", "bitsandbytes==0.50.2",
                "accelerate==1.16.0", "PyYAML==6.0.4", "jsonschema>=4.19"]
    subprocess.run([sys.executable, "-m", "pip", "install", *packages], check=True)
    bundle = next(Path("/kaggle/input").rglob("qlora-bundle.zip"))
    with zipfile.ZipFile(bundle) as archive:
        archive.extractall(PROJECT)
    sys.path.insert(0, str(PROJECT / "scripts"))
    sys.path.insert(0, str(PROJECT / "src"))
    from download_qwen35 import files_and_hashes, verify
    from privacy_gateway.core import sha256, write_json
    from huggingface_hub import snapshot_download
    audit = json.loads((PROJECT / "results/training/training-data-audit.json").read_text())
    model_path = PROJECT / "models/qwen3.5-0.8b"
    snapshot_download(repo_id=audit["model_id"], revision=audit["model_revision"], local_dir=model_path)
    actual = files_and_hashes(model_path)
    if actual != audit["model_file_sha256"]:
        raise RuntimeError("Downloaded model file hashes differ from local training audit")
    write_json(model_path / "local-model-manifest.json", {"model_id": audit["model_id"],
        "model_revision": audit["model_revision"], "license": "apache-2.0",
        "file_sha256": actual, "source": "pinned Hugging Face revision"})
    base = json.loads((PROJECT / "configs/local-qwen35-v6.json").read_text())
    verify(model_path, base)
    training = PROJECT / "results/training"
    checkpoints = training / "checkpoints"
    external = OUTPUT / "checkpoints"
    external.mkdir(parents=True, exist_ok=True)
    if checkpoints.exists():
        for child in checkpoints.iterdir():
            shutil.move(str(child), external / child.name)
        checkpoints.rmdir()
    checkpoints.symlink_to(external, target_is_directory=True)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if job["mode"] == "preflight":
        commands = [[sys.executable, str(PROJECT / "scripts/qlora_vram_preflight.py"), "--length", str(n)]
                    for n in (1024, 2048, 4096, 6630)]
        commands.append([sys.executable, str(PROJECT / "scripts/qlora_vram_preflight.py"), "--summarize"])
    else:
        command = [sys.executable, str(PROJECT / "scripts/qlora_train.py"), "--mode", job["mode"]]
        if job.get("resume_checkpoint"):
            command += ["--resume", str(external / "full" / job["resume_checkpoint"])]
        commands = [command]
    code = 1
    try:
        for command in commands:
            code = subprocess.run(command, cwd=PROJECT, check=False).returncode
            if code:
                break
        if job["mode"] == "preflight" and code == 0:
            summary = json.loads((training / "vram-preflight/summary.json").read_text())
            shutil.copy2(training / "vram-preflight/summary.json", OUTPUT / "vram-preflight-summary.json")
            if summary["decision"] != "LOCAL_PREFLIGHT_PASSED":
                code = 2
    finally:
        for name in ("training-smoke-manifest.json", "training-smoke-history.jsonl", "training-smoke-report.md",
                     "training-manifest.json", "training-history.jsonl"):
            source = training / name
            if source.exists():
                shutil.copy2(source, OUTPUT / name)
        write_json(OUTPUT / "gpu-job-manifest.json", {"mode": job["mode"], "exit_code": code,
            "model_revision": audit["model_revision"],
            "training_config_sha256": sha256(PROJECT / "configs/qlora-training.yaml"),
            "derived_sha256": {split: sha256(training / "derived" / f"{split}.jsonl") for split in ("train", "validation")}})
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    main()
