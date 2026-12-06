#!/usr/bin/env python3
"""Resume prepared V6 smoke packages after Kaggle GPU quota/session rejection."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from privacy_gateway.core import sha256, write_json

KAGGLE = str(Path(sys.executable).with_name("kaggle"))
RUNS = ("v6a-smoke", "v6b-smoke")


def kaggle(*args):
    result = subprocess.run((KAGGLE, *args), text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    output = result.stdout.lower()
    if "maximum weekly gpu quota" in output:
        return None, "weekly_gpu_quota_exhausted"
    if "maximum batch gpu session count" in output:
        return None, "gpu_session_limit"
    if result.returncode or "kernel push error:" in output:
        return None, "kaggle_cli_error"
    return result.stdout, None


def main():
    states = {}
    quota_blocked = False
    for name in RUNS:
        folder = ROOT / "results/prompt-ablation" / name
        path = folder / "run-manifest.json"
        manifest = json.loads(path.read_text())
        if manifest["status"] in ("submitted", "running", "queued", "evaluated"):
            states[name] = manifest["status"]
            continue
        version = "v6a" if name == "v6a-smoke" else "v6b"
        package = ROOT / "kaggle/baseline/build" / name
        input_file = folder / "inference-inputs.jsonl"
        if (manifest["prompt_version"] != version
                or manifest["inference_input_sha256"] != sha256(input_file)
                or sha256(package / "data/inference-inputs.jsonl") != sha256(input_file)
                or manifest["prompt_contract_sha256"] != sha256(ROOT / f"configs/prompt-contract-{version}.json")
                or manifest["v6_field_instruction_sha256"] != sha256(ROOT / "configs/field-instructions-v6.json")
                or manifest["v6_prompt_builder_sha256"] != sha256(ROOT / "src/privacy_gateway/prompt_v6.py")
                or manifest["generation_config_sha256"] != sha256(ROOT / f"configs/baseline-{version}.json")
                or (version == "v6b" and manifest["few_shot_examples_sha256"] != sha256(ROOT / "configs/few-shot-examples-v6.json"))):
            raise RuntimeError(f"Local V6 package changed; refusing resume: {name}")
        listing, error = kaggle("datasets", "list", "-m", "-s", f"privacy-gateway-{name}", "--page-size", "20")
        if error:
            raise RuntimeError(f"Could not verify private dataset for {name}: {error}")
        if manifest["dataset_ref"] not in listing:
            _, error = kaggle("datasets", "create", "-p", str(package / "data"))
            if error:
                raise RuntimeError(f"Could not upload private dataset for {name}: {error}")
        manifest["status"] = "dataset_uploaded"
        manifest.pop("blocker", None)
        write_json(path, manifest)
        if quota_blocked:
            manifest["status"] = "pending_gpu_quota"
            manifest["blocker"] = "weekly_gpu_quota_exhausted"
            write_json(path, manifest)
            states[name] = manifest["status"]
            continue
        _, error = kaggle("kernels", "push", "-p", str(package / "kernel"))
        if error:
            manifest["status"] = "pending_gpu_quota" if error == "weekly_gpu_quota_exhausted" else "pending_gpu_slot" if error == "gpu_session_limit" else "push_failed"
            manifest["blocker"] = error
            write_json(path, manifest)
            states[name] = manifest["status"]
            if error == "weekly_gpu_quota_exhausted":
                quota_blocked = True
                continue
            if error != "gpu_session_limit":
                raise RuntimeError(f"Kaggle rejected {name}: {error}")
            break
        manifest["status"] = "submitted"
        write_json(path, manifest)
        states[name] = "submitted"
    for name in RUNS:
        states.setdefault(name, json.loads((ROOT / "results/prompt-ablation" / name / "run-manifest.json").read_text())["status"])
    write_json(ROOT / "results/prompt-ablation/job-status.json", states)
    print(json.dumps(states, ensure_ascii=False))


if __name__ == "__main__":
    main()
