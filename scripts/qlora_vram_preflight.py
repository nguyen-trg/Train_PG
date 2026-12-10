#!/usr/bin/env python3
"""One real NF4 QLoRA forward/backward/optimizer step per sequence length.

Short probes use synthetic tokens only for sizing; no SFT record is truncated.
The 6630-token probe uses the longest intact training record.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import resource
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from privacy_gateway.core import sha256, write_json
from privacy_gateway.qlora_loss import chunked_loss
from qlora_train import BASE, CONFIG, load_qlora, read_config

LENGTHS = (1024, 2048, 4096, 6630)
OUT = BASE / "vram-preflight"


def load_bf16_lora(cfg: dict, stages: dict, vision_cpu: bool):
    """Experimental full BF16 LoRA comparator; never used by the QLoRA trainer."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForMultimodalLM
    model = AutoModelForMultimodalLM.from_pretrained(ROOT / cfg["model_path"],
        dtype=torch.bfloat16, device_map={"": "cuda:0"}, local_files_only=True,
        trust_remote_code=False, use_kernels=False)
    stages["after_model_loading_quantization_bytes"] = torch.cuda.memory_allocated()
    if vision_cpu:
        model.model.visual.to("cpu")
        torch.cuda.empty_cache()
        stages["after_vision_cpu_offload_bytes"] = torch.cuda.memory_allocated()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.config.use_cache = False
    model.config.text_config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    stages["after_kbit_preparation_bytes"] = torch.cuda.memory_allocated()
    adapter = get_peft_model(model, LoraConfig(r=cfg["lora"]["rank"],
        lora_alpha=cfg["lora"]["alpha"], lora_dropout=cfg["lora"]["dropout"],
        bias="none", target_modules=cfg["lora"]["target_modules_regex"], task_type="CAUSAL_LM"))
    stages["after_peft_initialization_bytes"] = torch.cuda.memory_allocated()
    trainable = [(n,p) for n,p in adapter.named_parameters() if p.requires_grad]
    return adapter, torch.bfloat16, trainable, sum(p.numel() for _,p in trainable)


def count_lengths() -> dict:
    report = {}
    for split in ("train", "validation"):
        lengths = []
        with (BASE / "derived" / f"{split}.jsonl").open() as source:
            for line in source:
                row = json.loads(line)
                lengths.append(len(row["input_ids"]))
        report[split] = {
            "samples": len(lengths), "maximum": max(lengths),
            "at_or_below": {str(n): sum(x <= n for x in lengths) for n in LENGTHS},
            "above": {str(n): sum(x > n for x in lengths) for n in LENGTHS},
        }
    return report


def probe(length: int, loss_backend: str = "default", offload: bool = False, dropout_zero: bool = False,
          chunk_size: int = 32, vision_cpu: bool = False, method: str = "qlora") -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    import torch
    import bitsandbytes as bnb
    cfg = read_config()
    if dropout_zero:
        cfg["lora"]["dropout"] = 0.0
    if length not in LENGTHS:
        raise ValueError(length)
    OUT.mkdir(parents=True, exist_ok=True)
    variant = loss_backend + ("-offload" if offload else "") + ("-dropout0" if dropout_zero else "")
    if loss_backend == "chunked" and chunk_size != 32:
        variant += f"-chunk{chunk_size}"
    if vision_cpu:
        variant += "-visioncpu"
    if method != "qlora":
        variant += f"-{method}"
    dest = OUT / (f"length-{length}.json" if variant == "default" else f"{variant}-length-{length}.json")
    if dest.exists():
        old = json.loads(dest.read_text())
        if old["config_sha256"] == sha256(CONFIG) and old.get("status") == "passed":
            print(json.dumps(old)); return
    result = {"length": length, "config_sha256": sha256(CONFIG),
              "model_revision": cfg["revision"], "status": "started",
              "gpu": torch.cuda.get_device_name(0), "cuda_total_bytes": torch.cuda.get_device_properties(0).total_memory,
              "loss_backend": loss_backend, "activation_offload": offload, "lora_dropout": cfg["lora"]["dropout"],
              "chunk_size": chunk_size if loss_backend == "chunked" else None,
              "vision_cpu": vision_cpu, "method": method}
    start = time.monotonic()
    try:
        result["stages"] = {}
        if method == "bf16_lora":
            model, dtype, trainable, params = load_bf16_lora(cfg, result["stages"], vision_cpu)
            targets = [n for n, _ in trainable]
        else:
            model, dtype, targets, params = load_qlora(cfg, result["stages"], vision_cpu=vision_cpu)
        model.train()
        result.update(dtype=str(dtype), target_modules=len(targets), trainable_parameters=params,
                      quantization="none" if method == "bf16_lora" else "NF4 double quantization")
        result["memory_after_model_peft_bytes"] = torch.cuda.memory_allocated()
        if length == 6630:
            longest = None
            with (BASE / "derived/train.jsonl").open() as source:
                for line in source:
                    row = json.loads(line)
                    if longest is None or len(row["input_ids"]) > len(longest["input_ids"]):
                        longest = row
            if len(longest["input_ids"]) != length:
                raise RuntimeError("Pinned longest training record changed")
            ids, labels = longest["input_ids"], longest["labels"]
            result["probe_source"] = {"type": "intact_train_record", "case_id": longest["case_id"], "task": longest["task"]}
        else:
            ids = [1000] * (length - 1) + [151645]
            labels = [-100] * (length - min(256, length // 4)) + ids[-min(256, length // 4):]
            result["probe_source"] = {"type": "synthetic_memory_probe", "completion_tokens": sum(x != -100 for x in labels)}
        if len(ids) != length or len(labels) != length or not any(x != -100 for x in labels):
            raise RuntimeError("Invalid preflight labels")
        inputs = torch.tensor([ids], device="cuda", dtype=torch.long)
        targets_tensor = torch.tensor([labels], device="cuda", dtype=torch.long)
        attention = torch.ones_like(inputs)
        optimizer = bnb.optim.PagedAdamW8bit([p for p in model.parameters() if p.requires_grad],
                                              lr=cfg["training"]["learning_rate"])
        torch.cuda.reset_peak_memory_stats()
        step_start = time.monotonic()
        offload_context = torch.autograd.graph.save_on_cpu(pin_memory=False) if offload else contextlib.nullcontext()
        with offload_context:
            if loss_backend == "chunked":
                loss = chunked_loss(model, inputs, attention, targets_tensor, chunk_size)
                output = None
            else:
                output = model(input_ids=inputs, attention_mask=attention, labels=targets_tensor)
                loss = output.loss
        result["memory_after_forward_loss_bytes"] = torch.cuda.memory_allocated()
        if not torch.isfinite(loss).item():
            raise RuntimeError("Nonfinite forward loss")
        del output
        loss.backward()
        result["memory_after_backward_bytes"] = torch.cuda.memory_allocated()
        gradients = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
        if not gradients or not all(torch.isfinite(g).all().item() for g in gradients):
            raise RuntimeError("Missing or nonfinite adapter gradient")
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                       cfg["training"]["max_grad_norm"])
        optimizer.step()
        result["memory_after_optimizer_step_bytes"] = torch.cuda.memory_allocated()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - step_start
        result.update(status="passed", forward_loss=float(loss.detach()),
                      gradient_tensors=len(gradients), optimizer_step_completed=True,
                      step_seconds=elapsed, tokens_per_second=length / elapsed)
    except BaseException as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                      traceback=traceback.format_exc()[-3000:])
    result.update(total_seconds=time.monotonic() - start,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                  peak_process_ram_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    write_json(dest, result)
    print(json.dumps({k: v for k, v in result.items() if k != "traceback"}))


def summarize() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = read_config()
    stats = count_lengths()
    results = {}
    optimized = cfg["training"]["loss_backend"] == "chunked"
    variant = "chunked-offload-visioncpu" if optimized else "default"
    for length in LENGTHS:
        path = OUT / (f"{variant}-length-{length}.json" if optimized else f"length-{length}.json")
        results[str(length)] = json.loads(path.read_text()) if path.exists() else {"status": "not_run"}
    ready = all(x.get("status") == "passed" and x.get("config_sha256") == sha256(CONFIG)
                for x in results.values())
    throughput = results[str(6630)].get("tokens_per_second") if ready else None
    total_tokens = 0
    for split in ("train", "validation"):
        with (BASE / "derived" / f"{split}.jsonl").open() as source:
            subtotal = sum(len(json.loads(line)["input_ids"]) for line in source)
        stats[split]["total_tokens"] = subtotal
        if split == "train": total_tokens = subtotal
    report = {"decision": "LOCAL_PREFLIGHT_PASSED" if ready else "LOCAL_PREFLIGHT_FAILED",
              "config_sha256": sha256(CONFIG), "lengths": stats, "probes": results,
              "conservative_gpu_hours_3_epochs":
                  3 * total_tokens / throughput / 3600 if throughput else None,
              "estimate_note": "6630-token single-step throughput extrapolation; excludes validation, checkpoint IO and startup. Not a measured full-run duration."}
    write_json(OUT / ("optimized-summary.json" if optimized else "summary.json"), report)
    print(json.dumps({k: v for k, v in report.items() if k != "probes"}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--length", type=int, choices=LENGTHS)
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--loss", choices=("default", "chunked"), default="default")
    ap.add_argument("--offload", action="store_true")
    ap.add_argument("--dropout-zero", action="store_true")
    ap.add_argument("--chunk-size", type=int, default=32)
    ap.add_argument("--vision-cpu", action="store_true")
    ap.add_argument("--method", choices=("qlora", "bf16_lora"), default="qlora")
    args = ap.parse_args()
    if args.summarize: summarize()
    elif args.length: probe(args.length, args.loss, args.offload, args.dropout_zero,
                            args.chunk_size, args.vision_cpu, args.method)
    else: ap.error("Choose --length or --summarize")
