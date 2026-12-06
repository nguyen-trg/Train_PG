#!/usr/bin/env python3
"""Run V6 smoke prompts with the pinned local Qwen3.5 model, then evaluate locally."""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from privacy_gateway.core import TASKS, read_jsonl, sha256, write_json
from privacy_gateway.prompt_v6 import prepare_v6, prompt_v6
from privacy_gateway.evaluation import evaluate
from privacy_gateway.diagnostics import component_evaluation
from download_qwen35 import verify

SOURCE = ROOT / "Data/smoke-cases.jsonl"
CONFIG = ROOT / "configs/local-qwen35-v6.json"
BASE = ROOT / "results/local-qwen35"


def provenance(version, cfg, model_manifest, input_path):
    names = ["configs/local-qwen35-v6.json", f"configs/prompt-contract-{version}.json",
             "configs/field-instructions-v6.json", "src/privacy_gateway/prompt_v6.py",
             "src/privacy_gateway/core.py", "src/privacy_gateway/evaluation.py",
             "Data/schemas/local_annotation.schema.json", "Data/schemas/gateway_release.schema.json"]
    if version == "v6b":
        names.append("configs/few-shot-examples-v6.json")
    return {"model_id": cfg["model_id"], "model_revision": cfg["model_revision"],
            "model_manifest_sha256": sha256(ROOT / cfg["model_path"] / "local-model-manifest.json"),
            "model_file_sha256": model_manifest["file_sha256"],
            "source_sha256": sha256(SOURCE), "input_sha256": sha256(input_path),
            "contract_sha256": {name: sha256(ROOT / name) for name in names},
            "prompt_version": version, "device": cfg["device"]}


def validate_input_rows(rows):
    cases = list(read_jsonl(SOURCE))
    expected = [(c["case_id"], task) for c in cases for task in TASKS]
    actual = [(r.get("case_id"), r.get("task")) for r in rows]
    if actual != expected or len(expected) != 46:
        raise RuntimeError("Smoke input case-task order or completeness mismatch")
    case_index = {c["case_id"]: c for c in cases}
    for row in rows:
        payload = json.loads(row["messages"][-1]["content"])
        if (set(payload) != {"task", "input"} or payload["task"] != row["task"]
                or payload["input"] != case_index[row["case_id"]]["model_input"]):
            raise RuntimeError("Inference input includes unexpected fields")
    return cases


def checked_prefix(raw_path, inputs):
    rows = list(read_jsonl(raw_path)) if raw_path.exists() else []
    if len(rows) > len(inputs) or any((row.get("case_id"), row.get("task")) !=
                                      (inputs[i]["case_id"], inputs[i]["task"]) for i, row in enumerate(rows)):
        raise RuntimeError("Existing predictions are not a valid prefix; refusing resume")
    return rows


def encode(processor, messages, enable_thinking):
    return processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                         return_dict=True, return_tensors="pt", enable_thinking=enable_thinking)


def run_prediction(row, cfg, processor, model, torch):
    result = {"case_id": row["case_id"], "task": row["task"]}
    budget = cfg["max_new_tokens_by_task"][row["task"]]
    result["generation_budget"] = budget
    start = time.perf_counter()
    stage = "chat_template"
    try:
        encoded = encode(processor, row["messages"], cfg["enable_thinking"])
        length = encoded["input_ids"].shape[-1]
        result["input_tokens"] = length
        stage = "input_length"
        if length > cfg["max_input_tokens"]:
            raise ValueError(f"input tokens {length} exceed {cfg['max_input_tokens']}; no truncation")
        stage = "generation"
        encoded = encoded.to("cuda")
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            generated = model.generate(**encoded, do_sample=False, max_new_tokens=budget,
                                       pad_token_id=processor.tokenizer.eos_token_id)
        if hasattr(generated, "sequences"):
            generated = generated.sequences
        completion = generated[0, length:]
        stage = "decode"
        result["raw_output"] = processor.decode(completion, skip_special_tokens=True)
        result["output_tokens"] = len(completion)
        eos = model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
        result["eos_reached"] = bool(len(completion) and completion[-1].item() in eos_ids)
        result["truncated"] = len(completion) >= budget and not result["eos_reached"]
        result["peak_gpu_vram_bytes"] = torch.cuda.max_memory_allocated()
    except Exception as error:
        result.update({"failure": f"{type(error).__name__}: {error}", "failure_stage": stage,
                       "raw_output": "", "truncated": False})
    result["latency_seconds"] = time.perf_counter() - start
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=("v6a", "v6b"), required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--preflight-only", action="store_true", help="Check model files and token budgets without GPU or creating a run")
    args = ap.parse_args()
    cfg = json.loads(CONFIG.read_text())
    folder = ROOT / cfg["model_path"]
    model_manifest = verify(folder, cfg)
    import torch
    import transformers
    from transformers import AutoModelForMultimodalLM, AutoProcessor
    if cfg["device"] != "cuda" or cfg["precision"] != "float16" or cfg["do_sample"] is not False:
        raise RuntimeError("This local smoke runner requires CUDA, FP16, greedy generation")
    if args.preflight_only:
        processor = AutoProcessor.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
        lengths = {task: [] for task in TASKS}
        for case in read_jsonl(SOURCE):
            for task in TASKS:
                messages = prompt_v6(case, task, args.variant)
                lengths[task].append(encode(processor, messages, cfg["enable_thinking"])["input_ids"].shape[-1])
        maximum = max(max(values) for values in lengths.values())
        report = {"variant": args.variant, "model_revision": cfg["model_revision"],
                  "max_input_tokens": cfg["max_input_tokens"],
                  "input_tokens_by_task": {task: {"min": min(values), "max": max(values)} for task, values in lengths.items()},
                  "passed": maximum <= cfg["max_input_tokens"]}
        print(json.dumps(report))
        if not report["passed"]:
            raise RuntimeError("Prompt exceeds configured input budget")
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check NVIDIA driver with nvidia-smi before running the smoke test")
    output = BASE / f"{args.variant}-smoke"
    inputs_path = output / "inference-inputs.jsonl"
    state_path = output / "run-manifest.json"
    if args.resume:
        if not state_path.is_file() or not inputs_path.is_file():
            raise RuntimeError("No prepared run to resume")
    else:
        if output.exists():
            raise FileExistsError(f"{output} exists; use --resume for an incomplete run")
        output.mkdir(parents=True)
        prepare_v6(SOURCE, inputs_path, args.variant)
    inputs = list(read_jsonl(inputs_path))
    cases = validate_input_rows(inputs)
    pinned = provenance(args.variant, cfg, model_manifest, inputs_path)
    if args.resume:
        state = json.loads(state_path.read_text())
        if any(state.get(key) != value for key, value in pinned.items()):
            raise RuntimeError("Model, prompt, evaluator, source or input changed; refusing resume")
        if state.get("status") == "completed":
            print(json.dumps({"status": "completed", "output": str(output)}))
            return
    else:
        state = dict(pinned, status="prepared", case_tasks_expected=len(inputs))
        write_json(state_path, state)
    raw_path = output / "raw-predictions.jsonl"
    existing = checked_prefix(raw_path, inputs)
    processor = AutoProcessor.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    if not processor.tokenizer.chat_template:
        raise RuntimeError("Pinned processor tokenizer has no chat template")
    lengths = []
    for row in inputs:
        encoded = encode(processor, row["messages"], cfg["enable_thinking"])
        lengths.append(encoded["input_ids"].shape[-1])
    write_json(output / "input-token-audit.json", {"max_input_tokens": cfg["max_input_tokens"],
               "by_task": {task: {"min": min(n for row, n in zip(inputs, lengths) if row["task"] == task),
                                  "max": max(n for row, n in zip(inputs, lengths) if row["task"] == task)} for task in TASKS}})
    if max(lengths) > cfg["max_input_tokens"]:
        raise RuntimeError(f"Input exceeds configured budget: {max(lengths)} > {cfg['max_input_tokens']}")
    if len(existing) < len(inputs):
        torch.manual_seed(cfg["seed"])
        torch.cuda.manual_seed_all(cfg["seed"])
        model = AutoModelForMultimodalLM.from_pretrained(folder, dtype=torch.float16,
                    local_files_only=True, trust_remote_code=False).to("cuda").eval()
        state.update(status="running", gpu=torch.cuda.get_device_name(0), python=platform.python_version(),
                     torch=torch.__version__, transformers=transformers.__version__, cuda=torch.version.cuda,
                     tokenizer_chat_template=processor.tokenizer.chat_template)
        write_json(state_path, state)
        with raw_path.open("a", encoding="utf-8") as dest:
            for row in inputs[len(existing):]:
                result = run_prediction(row, cfg, processor, model, torch)
                dest.write(json.dumps(result, ensure_ascii=False) + "\n")
                dest.flush()
                print(json.dumps({"case_id": row["case_id"], "task": row["task"],
                                  "output_tokens": result.get("output_tokens"), "failure": result.get("failure")}, ensure_ascii=False), flush=True)
                if "out of memory" in result.get("failure", "").lower():
                    state["status"] = "gpu_out_of_memory"
                    write_json(state_path, state)
                    raise RuntimeError("GPU out of memory; raw result saved. Do not silently alter this run's config")
    rows = checked_prefix(raw_path, inputs)
    if len(rows) != len(inputs):
        raise RuntimeError(f"Only {len(rows)}/{len(inputs)} predictions saved")
    state.update(status="inference_complete", predictions=len(rows), raw_sha256=sha256(raw_path))
    write_json(state_path, state)
    strict = output / "strict-evaluation"
    if not (strict / "metrics-summary.json").exists():
        evaluate(SOURCE, raw_path, strict)
    write_json(output / "component-metrics.json", component_evaluation(cases, rows))
    state["status"] = "completed"
    write_json(state_path, state)
    print(json.dumps({"status": "completed", "output": str(output), "case_tasks": len(rows),
                      "raw_sha256": state["raw_sha256"]}))


if __name__ == "__main__":
    main()
