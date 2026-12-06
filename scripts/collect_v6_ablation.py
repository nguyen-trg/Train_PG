#!/usr/bin/env python3
"""Poll/download two private Kaggle smoke jobs and run local ablation evaluation."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from privacy_gateway.core import sha256, write_json

KAGGLE = str(Path(sys.executable).with_name("kaggle"))
RUNS = ("v6a-smoke", "v6b-smoke")


def command(*args):
    done = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if done.returncode or "kernel push error:" in done.stdout.lower():
        raise RuntimeError(f"Command failed ({Path(args[0]).name} {args[1:3]}); inspect Kaggle CLI locally")
    return done.stdout


def collect_once():
    states = {}
    for name in RUNS:
        folder = ROOT / "results/prompt-ablation" / name
        manifest = json.loads((folder / "run-manifest.json").read_text())
        if (folder / "diagnostic-summary.json").exists():
            states[name] = "evaluated"
            continue
        if manifest.get("status") in ("prepared", "dataset_uploaded", "pending_gpu_quota", "pending_gpu_slot", "push_failed"):
            states[name] = manifest["status"]
            continue
        status = command(KAGGLE, "kernels", "status", manifest["kernel_ref"])
        if "COMPLETE" in status:
            if not (folder / "raw-predictions.jsonl").exists() or not (folder / "gpu-run-manifest.json").exists():
                command(KAGGLE, "kernels", "output", manifest["kernel_ref"], "-p", str(folder))
            command(sys.executable, str(ROOT / "scripts/evaluate_ablation.py"), "--experiment", name)
            manifest["status"] = "evaluated"
            manifest["raw_predictions_sha256"] = sha256(folder / "raw-predictions.jsonl")
            write_json(folder / "run-manifest.json", manifest)
            states[name] = "evaluated"
        elif any(word in status for word in ("ERROR", "FAILED", "CANCELLED")):
            states[name] = "failed"
        else:
            states[name] = "running" if "RUNNING" in status else "queued"
    if all(v == "evaluated" for v in states.values()):
        command(sys.executable, str(ROOT / "scripts/compare_ablation.py"))
        states["comparison"] = "complete"
    write_json(ROOT / "results/prompt-ablation/job-status.json", states)
    print(json.dumps(states, ensure_ascii=False))
    return states


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait", action="store_true", help="Poll every 60 seconds until both jobs are evaluated")
    args = ap.parse_args()
    while True:
        states = collect_once()
        if states.get("comparison") == "complete":
            return
        if "failed" in states.values():
            raise SystemExit(2)
        if any(value in ("prepared", "dataset_uploaded", "pending_gpu_quota", "pending_gpu_slot", "push_failed") for value in states.values()):
            if args.wait:
                raise SystemExit(2)
            return
        if not args.wait:
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
