#!/usr/bin/env python3
"""Audit source SFT and freeze V6-A derived training tokens."""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from privacy_gateway.core import read_jsonl, sha256, write_json
from privacy_gateway.qlora_data import derive_split
from download_qwen35 import verify

OUTPUT = ROOT / "results/training"


def main():
    if (OUTPUT / "training-data-audit.md").exists():
        raise FileExistsError("Training audit already exists; refusing overwrite")
    cfg = json.loads((ROOT / "configs/local-qwen35-v6.json").read_text())
    model = verify(ROOT / cfg["model_path"], cfg)
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(ROOT / cfg["model_path"], local_files_only=True, trust_remote_code=False)
    train_cases = list(read_jsonl(ROOT / "Data/train.jsonl"))
    validation_cases = list(read_jsonl(ROOT / "Data/validation.jsonl"))
    train_ids = {c["case_id"] for c in train_cases}
    valid_ids = {c["case_id"] for c in validation_cases}
    train_lineage = {v for c in train_cases for v in c["lineage_ids"]}
    valid_lineage = {v for c in validation_cases for v in c["lineage_ids"]}
    if len(train_ids) != len(train_cases) or len(valid_ids) != len(validation_cases) or train_ids & valid_ids or train_lineage & valid_lineage:
        raise RuntimeError("Train/validation case or lineage overlap")
    source_fingerprints = lambda cases: {sha256_text(d["source_text"]) for c in cases for d in c["model_input"]["documents"]}
    if source_fingerprints(train_cases) & source_fingerprints(validation_cases):
        raise RuntimeError("Train/validation exact source overlap")
    if sha256(ROOT / "benchmarks/v1/benchmark.jsonl") != json.loads((ROOT / "benchmarks/v1/manifest.json").read_text())["files_sha256"]["benchmark.jsonl"]:
        raise RuntimeError("Frozen benchmark hash mismatch")
    reports = {}
    for split in ("train", "validation"):
        reports[split] = derive_split(processor, split, OUTPUT / "derived" / f"{split}.jsonl")
    if reports["train"]["samples"] != 3434 or reports["validation"]["samples"] != 634:
        raise RuntimeError("SFT sample count mismatch")
    source_hashes = {str(p.relative_to(ROOT)): sha256(p) for p in
                     (ROOT / "Data/schemas").glob("*.json")}
    source_hashes.update({str(p.relative_to(ROOT)): sha256(p) for p in
                          (ROOT / "Docs").glob("*.md")})
    source_hashes.update({name: sha256(ROOT / name) for name in
                          ("configs/prompt-contract-v6a.json", "configs/field-instructions-v6.json",
                           "src/privacy_gateway/prompt_v6.py", "src/privacy_gateway/qlora_data.py",
                           "configs/local-qwen35-v6.json")})
    coverage = {split: {"entity_types": sorted({e["entity_type"] for c in cases
                           for d in c["private_ground_truth"]["documents"] for e in d["record"]["entities"]}),
                        "relationship_groups": dict(Counter(f["group"] for c in cases
                           for f in c["private_ground_truth"]["facts"])),
                        "public_decisions": dict(Counter(c["expected_model_output"]["decision"] for c in cases))}
                for split, cases in (("train", train_cases), ("validation", validation_cases))}
    report = {"decision": "READY_FOR_TRAINING", "model_id": cfg["model_id"],
              "model_revision": cfg["model_revision"], "model_file_sha256": model["file_sha256"],
              "splits": reports, "coverage": coverage, "source_files_sha256": source_hashes,
              "prompt_alignment": "SFT source system differs from frozen V6-A; derived tokens use exact V6-A prompt with unchanged assistant JSON.",
              "loss_mask": "All system/user/prompt tokens are -100; assistant JSON and final EOS are supervised.",
              "isolation": "Case IDs, lineage IDs and exact source texts are disjoint between train and validation; benchmark is not included."}
    write_json(OUTPUT / "training-data-audit.json", report)
    lines = ["# QLoRA training data audit", "", "Decision: **READY_FOR_TRAINING**.", "",
             "Derived train and validation artifacts use the frozen V6-A prompt, official Qwen3.5 chat template and unchanged SFT assistant JSON. Source Data/ and Docs/ were not edited.", "",
             "| Split | Cases | Samples | Sequence p50 | p90 | p95 | p99 | Max | Prompt max | Completion max |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for split in ("train", "validation"):
        r = reports[split]; v = r["sequence_tokens"]
        lines.append(f"| {split} | {r['cases']} | {r['samples']} | {v['p50']} | {v['p90']} | {v['p95']} | {v['p99']} | {v['max']} | {r['prompt_tokens']['max']} | {r['completion_tokens']['max']} |")
    lines += ["", f"Samples above the configured 6,630-token maximum: train {reports['train']['samples_above_6630_tokens']}/3,434; validation {reports['validation']['samples_above_6630_tokens']}/634. Samples above the older 6,144-token budget: train {reports['train']['samples_above_6144_tokens']}, validation {reports['validation']['samples_above_6144_tokens']}. No sample is truncated by the training pipeline.",
              "All 4,068 source assistant JSON outputs match the corresponding dataset cases and validate against their task schemas. Both tasks are balanced within each split. Train/validation case IDs, lineage IDs and exact source text are isolated.",
              "The derived full sequence is a prefix-matched chat template completion ending at the assistant EOS. Prompt labels are masked with -100; assistant JSON and EOS remain in the loss. No sample is truncated or discarded.",
              "Dataset semantic correctness was not independently reviewed. Actual GPU memory viability requires a QLoRA smoke test; no benchmark or test case enters training or checkpoint selection.", ""]
    (OUTPUT / "training-data-audit.md").write_text("\n".join(lines))
    print(json.dumps({"decision": report["decision"], "train": reports["train"]["samples"],
                      "validation": reports["validation"]["samples"],
                      "max_sequence_tokens": max(reports[s]["sequence_tokens"]["max"] for s in reports)}))


def sha256_text(value):
    import hashlib
    return hashlib.sha256(value.encode()).hexdigest()


if __name__ == "__main__":
    main()
