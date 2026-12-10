#!/usr/bin/env python3
"""Train a text-only QLoRA adapter on frozen V6-A derived SFT tokens."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import platform
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from privacy_gateway.core import sha256, write_json
from privacy_gateway.qlora_data import TokenDataset, collator
from download_qwen35 import verify

BASE = ROOT / "results/training"
CONFIG = ROOT / "configs/qlora-training.yaml"
PINNED = {"transformers": "5.25.0", "peft": "0.22.0", "bitsandbytes": "0.50.2",
          "accelerate": "1.16.0", "fla-core": "0.6.1", "einops": "0.8.2"}


def read_config() -> dict:
    import yaml
    cfg = yaml.safe_load(CONFIG.read_text())
    audit = json.loads((BASE / "training-data-audit.json").read_text())
    base = json.loads((ROOT / "configs/local-qwen35-v6.json").read_text())
    if audit["decision"] != "READY_FOR_TRAINING" or cfg["model_id"] != base["model_id"] or cfg["revision"] != base["model_revision"]:
        raise RuntimeError("Training audit or pinned model mismatch")
    if cfg["prompt_version"] != "v6a" or cfg["training"]["max_sequence_length"] < max(
            audit["splits"][s]["sequence_tokens"]["max"] for s in ("train", "validation")):
        raise RuntimeError("Prompt or maximum sequence length would truncate training data")
    tr = cfg["training"]
    if (cfg["quantization"]["bits"], cfg["quantization"]["type"],
        cfg["lora"]["rank"], cfg["lora"]["alpha"], cfg["lora"]["dropout"],
        tr["micro_batch_size"], tr["gradient_accumulation_steps"], tr["epochs"],
        tr["gradient_checkpointing"], tr["dynamic_padding"], tr["packing"],
        tr["use_cache"], tr["completion_only_loss"], tr["loss_backend"],
        tr["loss_chunk_size"], tr["activation_offload"], tr["vision_cpu"],
        tr["requires_fla"]) != (
        4, "nf4", 8, 16, 0.05, 1, 8, 3, True, True, False, False, True,
        "chunked", 32, True, True, True):
        raise RuntimeError("Low-VRAM QLoRA configuration differs from audited contract")
    for split in ("train", "validation"):
        path = BASE / "derived" / f"{split}.jsonl"
        if sha256(path) != audit["splits"][split]["derived_sha256"]:
            raise RuntimeError(f"Derived {split} data hash changed")
    if any(importlib.metadata.version(name) != version for name, version in PINNED.items()):
        raise RuntimeError("QLoRA package versions differ from pinned training environment")
    model = verify(ROOT / base["model_path"], base)
    if model["file_sha256"] != audit["model_file_sha256"]:
        raise RuntimeError("Pinned model files differ from the training audit")
    return cfg


def target_names(model, regex: str) -> list[str]:
    names = [name for name, module in model.named_modules()
             if re.fullmatch(regex, name) and module.__class__.__name__ == "Linear4bit"]
    if not names or any("language_model.layers." not in name or "visual" in name or "mtp." in name for name in names):
        raise RuntimeError("LoRA target regex includes non-text modules or matched none")
    return names


def load_qlora(cfg: dict, memory_trace: dict | None = None, vision_cpu: bool = False):
    import torch
    if cfg["training"].get("requires_fla"):
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # noqa: F401
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForMultimodalLM, BitsAndBytesConfig
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; QLoRA requires an accessible GPU")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    model = AutoModelForMultimodalLM.from_pretrained(ROOT / cfg["model_path"],
        quantization_config=quant, device_map={"": "cuda:0"}, local_files_only=True,
        trust_remote_code=False, use_kernels=False)
    if memory_trace is not None:
        memory_trace["after_model_loading_quantization_bytes"] = torch.cuda.memory_allocated()
    if vision_cpu:
        model.model.visual.to("cpu")
        torch.cuda.empty_cache()
        if memory_trace is not None:
            memory_trace["after_vision_cpu_offload_bytes"] = torch.cuda.memory_allocated()
    if not getattr(model, "is_loaded_in_4bit", False):
        raise RuntimeError("Model is not quantized to 4-bit")
    names = target_names(model, cfg["lora"]["target_modules_regex"])
    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                             gradient_checkpointing_kwargs={"use_reentrant": False})
    if memory_trace is not None:
        memory_trace["after_kbit_preparation_bytes"] = torch.cuda.memory_allocated()
    adapter = get_peft_model(model, LoraConfig(r=cfg["lora"]["rank"],
        lora_alpha=cfg["lora"]["alpha"], lora_dropout=cfg["lora"]["dropout"],
        bias=cfg["lora"]["bias"], target_modules=cfg["lora"]["target_modules_regex"],
        task_type="CAUSAL_LM"))
    if memory_trace is not None:
        memory_trace["after_peft_initialization_bytes"] = torch.cuda.memory_allocated()
    trainable = [(name, parameter) for name, parameter in adapter.named_parameters() if parameter.requires_grad]
    if not trainable or any("lora_" not in name or "language_model.layers." not in name for name, _ in trainable):
        raise RuntimeError("Base, vision or non-adapter parameters are trainable")
    return adapter, dtype, names, sum(p.numel() for _, p in trainable)


def run(mode: str, resume: str | None) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    cfg = read_config()
    import torch
    gpu_name = torch.cuda.get_device_name(0)
    preflight_paths = (BASE / "vram-preflight/optimized-summary.json",
                       BASE / "vram-preflight-kaggle/summary.json")
    preflight_ok = False
    for preflight_path in preflight_paths:
        if preflight_path.is_file():
            preflight = json.loads(preflight_path.read_text())
            probes = preflight.get("probes", {})
            if (preflight.get("decision") == "LOCAL_PREFLIGHT_PASSED"
                and preflight.get("config_sha256") == sha256(CONFIG)
                and all(probes.get(str(n), {}).get("status") == "passed" and
                        probes[str(n)].get("gpu") == gpu_name and
                        probes[str(n)].get("loss_backend") == cfg["training"]["loss_backend"] and
                        probes[str(n)].get("activation_offload") == cfg["training"]["activation_offload"] and
                        probes[str(n)].get("vision_cpu") == cfg["training"]["vision_cpu"]
                        for n in (1024, 2048, 4096, 6630))):
                preflight_ok = True
    if not preflight_ok:
        raise RuntimeError("Current GPU/config has not passed all four forward/backward/optimizer preflight probes")
    output = BASE / "checkpoints" / mode
    manifest_path = BASE / ("training-manifest.json" if mode == "full" else "training-smoke-manifest.json")
    if mode == "full" and not (BASE / "training-smoke-report.md").exists():
        raise RuntimeError("Run and review QLoRA training smoke first")
    if mode == "full" and "Decision: **READY_FOR_FULL_TRAINING**." not in (BASE / "training-smoke-report.md").read_text():
        raise RuntimeError("Training smoke has not passed")
    if mode == "full":
        smoke_manifest = json.loads((BASE / "training-smoke-manifest.json").read_text())
        if smoke_manifest.get("status") != "completed" or smoke_manifest.get("training_config_sha256") != sha256(CONFIG):
            raise RuntimeError("Smoke run is stale for the current training configuration")
    from transformers import AutoProcessor, EarlyStoppingCallback, Trainer, TrainerCallback, TrainingArguments, set_seed
    set_seed(cfg["seed"])
    train = TokenDataset(BASE / "derived/train.jsonl", cfg["smoke"]["train_samples"] if mode == "smoke" else None)
    validation = TokenDataset(BASE / "derived/validation.jsonl", cfg["smoke"]["validation_samples"] if mode == "smoke" else None)
    if mode == "full" and (len(train), len(validation)) != (3434, 634):
        raise RuntimeError("Full SFT samples incomplete")
    if max(len(row["input_ids"]) for row in train.rows + validation.rows) > cfg["training"]["max_sequence_length"]:
        raise RuntimeError("Sample exceeds frozen maximum sequence length")
    processor = AutoProcessor.from_pretrained(ROOT / cfg["model_path"], local_files_only=True,
                                              trust_remote_code=False)
    model, dtype, targets, trainable_count = load_qlora(cfg, vision_cpu=cfg["training"]["vision_cpu"])
    if resume is None and output.exists() and any(output.iterdir()):
        raise FileExistsError("Checkpoint directory exists; use --resume with an exact checkpoint path")
    output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    manifest = {"status": "running", "mode": mode, "model_id": cfg["model_id"], "revision": cfg["revision"],
        "training_config_sha256": sha256(CONFIG), "training_audit_sha256": sha256(BASE / "training-data-audit.json"),
        "derived_sha256": {split: sha256(BASE / "derived" / f"{split}.jsonl") for split in ("train", "validation")},
        "model_manifest_sha256": sha256(ROOT / cfg["model_path"] / "local-model-manifest.json"),
        "prompt_sha256": sha256(ROOT / "configs/prompt-contract-v6a.json"),
        "compute_dtype": str(dtype), "targets": targets, "trainable_parameters": trainable_count,
        "train_samples": len(train), "validation_samples": len(validation),
        "max_sequence_length": max(len(r["input_ids"]) for r in train.rows + validation.rows),
        "gpu": torch.cuda.get_device_name(0), "python": platform.python_version(),
        "versions": {**{name: importlib.metadata.version(name) for name in PINNED},
                     "torch": importlib.metadata.version("torch")}, "resume_from": resume}
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if not resume or any(previous[k] != manifest[k] for k in
                             ("model_id", "revision", "training_config_sha256", "training_audit_sha256",
                              "derived_sha256", "model_manifest_sha256", "prompt_sha256", "targets")):
            raise RuntimeError("Training manifest exists or frozen run changed")
    write_json(manifest_path, manifest)
    history_path = BASE / ("training-history.jsonl" if mode == "full" else "training-smoke-history.jsonl")

    class History(TrainerCallback):
        gradient_checked = False

        def on_pre_optimizer_step(self, args, state, control, **kwargs):
            current = kwargs.get("model")
            gradients = [p.grad for p in current.parameters() if p.requires_grad and p.grad is not None]
            if not gradients or not all(torch.isfinite(g).all().item() for g in gradients):
                raise RuntimeError("Adapter gradient missing, NaN or Inf")
            self.gradient_checked = True

        def on_log(self, args, state, control, logs=None, **kwargs):
            if any(isinstance(value, (float, int)) and key in ("loss", "eval_loss", "grad_norm")
                   and not torch.isfinite(torch.tensor(value)).item() for key, value in (logs or {}).items()):
                raise RuntimeError("Logged loss or gradient norm is NaN or Inf")
            with history_path.open("a", encoding="utf-8") as dest:
                dest.write(json.dumps({"step": state.global_step, "epoch": state.epoch,
                                       "peak_gpu_vram_bytes": torch.cuda.max_memory_allocated(),
                                       **(logs or {})}, ensure_ascii=False) + "\n")

    tr = cfg["training"]
    accumulation = cfg["smoke"]["gradient_accumulation_steps"] if mode == "smoke" else tr["gradient_accumulation_steps"]
    epochs = cfg["smoke"]["epochs"] if mode == "smoke" else tr["epochs"]
    warmup_steps = max(1, math.ceil(math.ceil(len(train) / accumulation) * epochs * tr["warmup_ratio"]))
    args = TrainingArguments(output_dir=str(output), num_train_epochs=cfg["smoke"]["epochs"] if mode == "smoke" else tr["epochs"],
        per_device_train_batch_size=tr["micro_batch_size"], per_device_eval_batch_size=1,
        gradient_accumulation_steps=cfg["smoke"]["gradient_accumulation_steps"] if mode == "smoke" else tr["gradient_accumulation_steps"],
        learning_rate=tr["learning_rate"], optim=tr["optimizer"], lr_scheduler_type=tr["scheduler"],
        warmup_steps=warmup_steps, max_grad_norm=tr["max_grad_norm"],
        gradient_checkpointing=tr["gradient_checkpointing"], gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=None,
        metric_for_best_model="eval_loss", greater_is_better=False, load_best_model_at_end=True,
        bf16=dtype == torch.bfloat16, fp16=dtype == torch.float16,
        seed=cfg["seed"], data_seed=cfg["seed"], report_to="none", remove_unused_columns=False,
        label_names=["labels"], prediction_loss_only=True,
        logging_steps=1 if mode == "smoke" else 10,
        restore_callback_states_from_checkpoint=True, save_only_model=False,
        dataloader_num_workers=0, torch_empty_cache_steps=1)
    history = History()
    callbacks = [history]
    if mode == "full":
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=tr["early_stopping_patience"],
                                                early_stopping_threshold=tr["early_stopping_threshold"]))
    from privacy_gateway.qlora_loss import chunked_loss
    import contextlib

    class MemoryEfficientTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            context = (torch.autograd.graph.save_on_cpu(pin_memory=False)
                       if model.training and tr["activation_offload"] else contextlib.nullcontext())
            with context:
                loss = chunked_loss(model, inputs["input_ids"], inputs["attention_mask"],
                                    inputs["labels"], tr["loss_chunk_size"])
            return (loss, {"loss": loss}) if return_outputs else loss

    trainer = MemoryEfficientTrainer(model=model, args=args, train_dataset=train, eval_dataset=validation,
        data_collator=collator(processor.tokenizer.pad_token_id), callbacks=callbacks,
        processing_class=processor.tokenizer)
    trainer.model_accepts_loss_kwargs = False
    try:
        result = trainer.train(resume_from_checkpoint=resume)
        if not torch.isfinite(torch.tensor(result.training_loss)):
            raise RuntimeError("Training loss is NaN or Inf")
        if not any(x.get("eval_loss") is not None for x in trainer.state.log_history):
            raise RuntimeError("No validation loss was produced")
        if not history.gradient_checked:
            raise RuntimeError("No adapter gradient was observed")
        checkpoints = sorted(output.glob("checkpoint-*"))
        if not checkpoints or not all((p / "adapter_model.safetensors").is_file() and
                                      (p / "adapter_config.json").is_file() and
                                      (p / "optimizer.pt").is_file() for p in checkpoints):
            raise RuntimeError("Adapter or optimizer checkpoint state is incomplete")
        smoke_inference = None
        if mode == "smoke":
            trainer.model.load_adapter(str(checkpoints[-1]), adapter_name="reload_test")
            trainer.model.set_adapter("reload_test")
            trainer.model.eval()
            sample = validation.rows[0]
            prompt_ids = torch.tensor([sample["input_ids"][:sample["prompt_tokens"]]], device="cuda")
            with torch.inference_mode():
                generated = trainer.model.generate(input_ids=prompt_ids, do_sample=False,
                    max_new_tokens=128, pad_token_id=processor.tokenizer.eos_token_id)
            completion = generated[0, prompt_ids.shape[1]:]
            smoke_inference = {"reloaded_adapter_checkpoint": str(checkpoints[-1]),
                "output_tokens": len(completion),
                "eos_reached": bool(len(completion) and completion[-1].item() == processor.tokenizer.eos_token_id),
                "json_prefix": processor.decode(completion[:32], skip_special_tokens=True)[:100]}
            if not len(completion):
                raise RuntimeError("Reloaded adapter generated no output")
        manifest.update(status="completed", training_loss=result.training_loss,
            best_eval_loss=trainer.state.best_metric, best_loss_checkpoint=trainer.state.best_model_checkpoint,
            epochs=trainer.state.epoch, steps=trainer.state.global_step,
            peak_gpu_vram_bytes=torch.cuda.max_memory_allocated(), duration_seconds=time.monotonic() - start,
            early_stopped=bool(mode == "full" and trainer.state.epoch < tr["epochs"]),
            gradient_flow_checked=True,
            smoke_adapter_inference=smoke_inference,
            checkpoints=[{"path": str(p), "adapter_sha256": sha256(p / "adapter_model.safetensors"),
                          "optimizer_sha256": sha256(p / "optimizer.pt")} for p in checkpoints])
        write_json(manifest_path, manifest)
        if mode == "smoke":
            report = ["# QLoRA training smoke", "", "Decision: **READY_FOR_FULL_TRAINING**.", "",
                f"Train/validation samples: {len(train)}/{len(validation)}; steps: {manifest['steps']}; validation loss: {manifest['best_eval_loss']}.",
                f"NF4 quantization active; trainable text adapter parameters: {trainable_count}; peak VRAM: {manifest['peak_gpu_vram_bytes']} bytes.",
                f"Reloaded adapter produced {smoke_inference['output_tokens']} output tokens; EOS reached within 128 tokens: {smoke_inference['eos_reached']}.",
                "Smoke adapter is not used to initialize full training. This small run does not establish generalization.", ""]
            (BASE / "training-smoke-report.md").write_text("\n".join(report))
        print(json.dumps({"status": "completed", "mode": mode, "steps": manifest["steps"],
                          "best_eval_loss": manifest["best_eval_loss"]}))
    except Exception as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}",
                        peak_gpu_vram_bytes=torch.cuda.max_memory_allocated())
        write_json(manifest_path, manifest)
        if mode == "smoke":
            (BASE / "training-smoke-report.md").write_text(
                "# QLoRA training smoke\n\nDecision: **NOT_READY_FOR_FULL_TRAINING**.\n\n" + manifest["error"] + "\n")
        raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("smoke", "full"), required=True)
    ap.add_argument("--resume", help="Exact Trainer checkpoint directory for full-state resume")
    options = ap.parse_args()
    run(options.mode, options.resume)


if __name__ == "__main__":
    main()
