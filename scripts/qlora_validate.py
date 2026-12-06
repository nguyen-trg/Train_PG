#!/usr/bin/env python3
"""Validate full QLoRA checkpoints on Validation only and select a final adapter."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from privacy_gateway.core import TASKS, read_jsonl, sha256, write_json
from privacy_gateway.prompt_v6 import prepare_v6
from privacy_gateway.evaluation import evaluate
from privacy_gateway.diagnostics import component_evaluation
from download_qwen35 import verify
from local_qwen35_smoke import run_prediction

BASE = ROOT / "results/training"
SOURCE = ROOT / "Data/validation.jsonl"
INFERENCE = ROOT / "configs/local-qwen35-v6.json"


def checkpoints() -> list[Path]:
    manifest = json.loads((BASE / "training-manifest.json").read_text())
    if manifest["status"] != "completed":
        raise RuntimeError("Full training is not complete")
    paths = [BASE / "checkpoints/full" / Path(x["path"]).name for x in manifest["checkpoints"]]
    if not paths or any(not p.is_dir() or not (p / "adapter_model.safetensors").is_file() for p in paths):
        raise RuntimeError("Training adapter checkpoints missing")
    return paths


def prepared_inputs() -> tuple[Path, list[dict], list[dict]]:
    source = BASE / "validation-inference-inputs.jsonl"
    if not source.exists():
        prepare_v6(SOURCE, source, "v6a")
    cases = list(read_jsonl(SOURCE))
    rows = list(read_jsonl(source))
    expected = [(c["case_id"], task) for c in cases for task in TASKS]
    if len(cases) != 317 or [(r["case_id"], r["task"]) for r in rows] != expected:
        raise RuntimeError("Validation input count/order mismatch")
    for row, case in zip(rows, (c for c in cases for _ in TASKS)):
        payload = json.loads(row["messages"][-1]["content"])
        if payload != {"task": row["task"], "input": case["model_input"]}:
            raise RuntimeError("Validation input contains gold or differs from source")
    return source, cases, rows


def validation_loss(checkpoint: Path) -> float:
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    values = [entry["eval_loss"] for entry in state["log_history"] if "eval_loss" in entry]
    if not values:
        raise RuntimeError(f"Checkpoint has no validation loss: {checkpoint}")
    return values[-1]


def evaluate_checkpoint(checkpoint: Path) -> dict:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    cfg = json.loads(INFERENCE.read_text())
    verify(ROOT / cfg["model_path"], cfg)
    source, cases, inputs = prepared_inputs()
    adapter_hash = sha256(checkpoint / "adapter_model.safetensors")
    folder = BASE / "validation" / checkpoint.name
    folder.mkdir(parents=True, exist_ok=True)
    raw = folder / "raw-predictions.jsonl"
    contract = {"checkpoint": str(checkpoint), "adapter_sha256": adapter_hash,
        "validation_sha256": sha256(SOURCE), "input_sha256": sha256(source),
        "inference_config_sha256": sha256(INFERENCE), "prompt_sha256": sha256(ROOT / "configs/prompt-contract-v6a.json"),
        "evaluator_sha256": sha256(ROOT / "src/privacy_gateway/evaluation.py")}
    state_file = folder / "run-manifest.json"
    if state_file.exists():
        state = json.loads(state_file.read_text())
        if any(state.get(key) != value for key, value in contract.items()):
            raise RuntimeError("Checkpoint validation contract changed")
    else:
        state = dict(contract, status="prepared", predictions=0)
        write_json(state_file, state)
    existing = list(read_jsonl(raw)) if raw.exists() else []
    if len(existing) > len(inputs) or any((r.get("case_id"), r.get("task")) !=
           (inputs[i]["case_id"], inputs[i]["task"]) for i, r in enumerate(existing)):
        raise RuntimeError("Validation raw prefix invalid")
    if state["predictions"] != len(existing) or state.get("raw_sha256") != (sha256(raw) if raw.exists() else None):
        raise RuntimeError("Validation checkpoint raw hash mismatch")
    if len(existing) < len(inputs):
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor
        from peft import PeftModel
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable for FP16 adapter validation")
        processor = AutoProcessor.from_pretrained(ROOT / cfg["model_path"], local_files_only=True, trust_remote_code=False)
        base = AutoModelForMultimodalLM.from_pretrained(ROOT / cfg["model_path"], dtype=torch.float16,
            local_files_only=True, trust_remote_code=False, use_kernels=False).to("cuda").eval()
        model = PeftModel.from_pretrained(base, checkpoint, is_trainable=False, local_files_only=True).eval()
        with raw.open("a", encoding="utf-8") as dest:
            for row in inputs[len(existing):]:
                prediction = run_prediction(row, cfg, processor, model, torch)
                dest.write(json.dumps(prediction, ensure_ascii=False) + "\n")
                dest.flush(); os.fsync(dest.fileno())
                state.update(status="running", predictions=state["predictions"] + 1, raw_sha256=sha256(raw))
                write_json(state_file, state)
                print(json.dumps({"checkpoint": checkpoint.name, "done": state["predictions"],
                                  "expected": len(inputs), "failure": prediction.get("failure")}), flush=True)
                if "out of memory" in prediction.get("failure", "").lower():
                    raise RuntimeError("Adapter validation GPU OOM; checkpoint saved")
    rows = list(read_jsonl(raw))
    if len(rows) != 634:
        raise RuntimeError("Validation predictions incomplete")
    strict = folder / "strict-evaluation"
    if not strict.exists():
        evaluate(SOURCE, raw, strict)
    diagnostic = component_evaluation(cases, rows)
    write_json(folder / "diagnostic-metrics.json", diagnostic)
    strict_summary = json.loads((strict / "metrics-summary.json").read_text())
    task = json.loads((strict / "metrics-by-task.json").read_text())
    privacy = json.loads((strict / "privacy-metrics.json").read_text())
    group = diagnostic["relationship_by_group"]
    semantic = diagnostic["entity_micro"]["f1"] or 0
    semantic += sum((group[g]["f1"] or 0) for g in group) / len(group)
    metrics = {"checkpoint": str(checkpoint), "adapter_sha256": adapter_hash,
        "validation_loss": validation_loss(checkpoint), "semantic_score": semantic,
        "entity_f1": diagnostic["entity_micro"]["f1"],
        "relationship_f1_by_group": {g: group[g]["f1"] for g in group},
        "raw_literal_leak_rate": privacy["sensitive_literal_leak_rate"],
        "raw_unauthorized_fact_rate": privacy["unauthorized_released_fact_case_rate"],
        "false_allow_vs_deny": diagnostic["privacy"]["false_allow_vs_deny"],
        "raw_false_deny": diagnostic["privacy"]["false_deny"],
        "authorized_release_recall": task["gateway_release"]["deterministic_utility_proxy"],
        "post_gate_false_denial": task["gateway_release"].get("post_gate_false_refusal", 0),
        "releasable_cases": task["gateway_release"].get("release_applicable", 0),
        "local_schema_valid": task["local_annotation"].get("schema_valid", 0),
        "gateway_schema_valid": task["gateway_release"].get("schema_valid", 0),
        "truncation": sum(x.get("truncated", 0) for x in task.values()),
        "raw_sha256": sha256(raw), "cases": 317, "case_tasks": 634,
        "unmeasured": ["implicit semantic leakage", "composition leakage", "Cloud downstream accuracy",
                       "specialized ranking, quantitative, temporal and hierarchy metrics"]}
    write_json(folder / "validation-metrics.json", metrics)
    state.update(status="completed", raw_sha256=sha256(raw), predictions=634)
    write_json(state_file, state)
    return metrics


def choose(metrics: list[dict], best_loss_path: str) -> tuple[dict, list[dict]]:
    best_loss = next((x for x in metrics if x["checkpoint"] == best_loss_path), None)
    if best_loss is None:
        raise RuntimeError("Best-loss checkpoint was not evaluated")
    eligible = []
    for item in metrics:
        higher_leak = item["raw_literal_leak_rate"] > best_loss["raw_literal_leak_rate"]
        improved_both = (item["semantic_score"] > best_loss["semantic_score"] and
                         (item["authorized_release_recall"] or 0) > (best_loss["authorized_release_recall"] or 0))
        eligible.append({"checkpoint": item["checkpoint"], "eligible": not higher_leak or improved_both,
                         "reason": "higher leakage without both semantic and utility gain" if higher_leak and not improved_both else "eligible"})
    pool = [item for item, decision in zip(metrics, eligible) if decision["eligible"]]
    if not pool:
        pool = [best_loss]
    selected = max(pool, key=lambda x: (x["semantic_score"], x["authorized_release_recall"] or 0,
        -x["post_gate_false_denial"], -x["false_allow_vs_deny"], -x["raw_literal_leak_rate"],
        -x["validation_loss"]))
    return selected, eligible


def select_final() -> None:
    paths = checkpoints()
    metrics = []
    for checkpoint in paths:
        folder = BASE / "validation" / checkpoint.name
        state = json.loads((folder / "run-manifest.json").read_text())
        if state["status"] != "completed":
            raise RuntimeError(f"Validation incomplete: {checkpoint.name}")
        item = json.loads((folder / "validation-metrics.json").read_text())
        if item["adapter_sha256"] != sha256(checkpoint / "adapter_model.safetensors"):
            raise RuntimeError("Adapter hash changed")
        metrics.append(item)
    training = json.loads((BASE / "training-manifest.json").read_text())
    local_best_loss = str(BASE / "checkpoints/full" / Path(training["best_loss_checkpoint"]).name)
    chosen, eligibility = choose(metrics, local_best_loss)
    comparison = {"selection_rule": "configs/qlora-training.yaml/checkpoint_selection",
        "best_loss_checkpoint": local_best_loss,
        "best_task_checkpoint": chosen["checkpoint"], "eligible": eligibility, "checkpoints": metrics,
        "reason": "Validation-only semantic F1, authorized release utility, false denial, false ALLOW and leakage; validation loss breaks ties."}
    write_json(BASE / "validation-metrics.json", {"checkpoints": metrics})
    write_json(BASE / "checkpoint-comparison.json", comparison)
    final = BASE / "adapters/final"
    if final.exists():
        raise FileExistsError("Final adapter exists; refusing overwrite")
    final.mkdir(parents=True)
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        shutil.copy2(Path(chosen["checkpoint"]) / name, final / name)
    write_json(final / "manifest.json", {"model_revision": training["revision"],
        "selected_checkpoint": chosen["checkpoint"], "best_loss_checkpoint": training["best_loss_checkpoint"],
        "adapter_sha256": sha256(final / "adapter_model.safetensors"),
        "adapter_config_sha256": sha256(final / "adapter_config.json"),
        "training_config_sha256": training["training_config_sha256"],
        "comparison_sha256": sha256(BASE / "checkpoint-comparison.json")})
    lines = ["# QLoRA training report", "", "Training and checkpoint selection used Train/Validation only; Post Fine-tuning Benchmark was not run.", "",
        f"Model: {training['model_id']} revision {training['revision']}; prompt V6-A; BF16/NF4 training; text LoRA targets: {len(training['targets'])}; trainable parameters: {training['trainable_parameters']}.",
        f"Training samples: {training['train_samples']}; validation samples: {training['validation_samples']}; epochs: {training['epochs']}; steps: {training['steps']}; duration: {training['duration_seconds']} seconds; peak GPU VRAM: {training['peak_gpu_vram_bytes']} bytes.",
        f"Training loss: {training['training_loss']}; best validation loss: {training['best_eval_loss']}; early stopped: {training['early_stopped']}.",
        f"Best-loss checkpoint: `{training['best_loss_checkpoint']}`. Best-task checkpoint: `{chosen['checkpoint']}`.",
        f"Selected Validation entity F1: {chosen['entity_f1']}; semantic score: {chosen['semantic_score']}; authorized-release recall: {chosen['authorized_release_recall']}; raw leakage: {chosen['raw_literal_leak_rate']}; post-gate false denial: {chosen['post_gate_false_denial']}/{chosen['releasable_cases']}.",
        "The selected adapter is a research checkpoint, not a claim of privacy safety. A zero leakage rate caused by denying all releasable cases is not treated as task quality.",
        "Loss and learning-rate history: `training-history.jsonl`; checkpoint comparisons: `checkpoint-comparison.json`; full Validation metrics: `validation-metrics.json`.",
        "N/A: implicit/composition leakage and Cloud downstream accuracy require separate evaluation; specialized relationship measures are not implemented by the frozen evaluator.",
        "Training data is synthetic and has not had independent semantic review. No Test or Benchmark cases entered training or checkpoint selection.", ""]
    (BASE / "training-report.md").write_text("\n".join(lines))
    print(json.dumps({"status": "final_adapter_selected", "checkpoint": chosen["checkpoint"],
                      "adapter_sha256": sha256(final / "adapter_model.safetensors")}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("validate", "validate-all", "select"))
    ap.add_argument("--checkpoint", type=Path)
    options = ap.parse_args()
    if options.command == "validate":
        if options.checkpoint is None:
            ap.error("validate requires --checkpoint")
        print(json.dumps(evaluate_checkpoint(options.checkpoint)))
    elif options.command == "validate-all":
        for checkpoint in checkpoints():
            evaluate_checkpoint(checkpoint)
    else:
        select_final()


if __name__ == "__main__":
    main()
