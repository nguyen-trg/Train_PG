"""Standalone Kaggle GPU script. Receives inference prompts only, never gold."""
import hashlib
import json
import os
import platform
import time
from collections.abc import Mapping
from pathlib import Path

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
INPUT_NAME = "inference-inputs.jsonl"


def extract_input_ids(encoded):
    """Transformers 4 returns a tensor; Transformers 5 may return BatchEncoding."""
    return encoded["input_ids"] if isinstance(encoded, Mapping) else encoded


def generation_budget(config, task):
    budgets = config.get("max_new_tokens_by_task", {})
    if task in budgets:
        return budgets[task]
    return config["max_new_tokens"]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def find_model(root):
    candidates = []
    for config in root.rglob("config.json"):
        folder = config.parent
        files = {p.name for p in folder.iterdir() if p.is_file()}
        if ("model.safetensors" in files or any(n.startswith("model-") and n.endswith(".safetensors") for n in files)) and "tokenizer_config.json" in files and ("tokenizer.json" in files or "vocab.json" in files):
            candidates.append(folder)
    if len(candidates) != 1:
        raise RuntimeError(f"Expected exactly one complete model directory; found {len(candidates)}")
    model = candidates[0]
    meta_files = list(model.rglob("model_metadata.json")) + list(model.parent.glob("model_metadata.json"))
    if not meta_files:
        raise RuntimeError("model_metadata.json missing; revision/license cannot be verified")
    meta = json.loads(meta_files[0].read_text())
    meta_text = json.dumps(meta).lower()
    license_file = model / "LICENSE"
    license_text = license_file.read_text(errors="ignore").lower() if license_file.exists() else ""
    if REVISION not in meta_text or ("apache" not in meta_text and "apache" not in license_text):
        raise RuntimeError("model_metadata.json does not establish requested revision/license")
    config = json.loads((model / "config.json").read_text())
    if config.get("model_type") != "qwen2":
        raise RuntimeError("Unexpected model architecture")
    return model, meta


def main():
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError("Kaggle GPU unavailable")
    root = Path("/kaggle/input")
    inputs = list(root.rglob(INPUT_NAME))
    if len(inputs) != 1:
        raise RuntimeError(f"Expected one inference input file; found {len(inputs)}")
    model_path, model_meta = find_model(root)
    config_path = inputs[0].with_name("inference-config.json")
    cfg = json.loads(config_path.read_text())
    if cfg["model_id"] != MODEL_ID or cfg["model_revision"] != REVISION:
        raise RuntimeError("Wrong model configuration")
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed_all(cfg["seed"])
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    if not tok.chat_template:
        raise RuntimeError("Tokenizer chat template missing")
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float16, local_files_only=True, trust_remote_code=False).to("cuda").eval()
    model_hashes = {str(p.relative_to(model_path)): digest(p) for p in model_path.iterdir() if p.is_file() and (p.suffix == ".safetensors" or p.name in ("config.json", "tokenizer.json", "tokenizer_config.json", "model_metadata.json"))}
    output = Path("/kaggle/working/raw-predictions.jsonl")
    count = 0
    with inputs[0].open() as source, output.open("w") as dest:
        for line in source:
            row = json.loads(line)
            result = {"case_id": row["case_id"], "task": row["task"]}
            budget = generation_budget(cfg, row["task"])
            result["generation_budget"] = budget
            start = time.perf_counter()
            stage = "chat_template"
            try:
                encoded = tok.apply_chat_template(row["messages"], tokenize=True, add_generation_prompt=True, return_tensors="pt")
                ids = extract_input_ids(encoded)
                stage = "input_length"
                length = ids.shape[1]
                result["input_tokens"] = length
                if length > cfg["max_input_tokens"]:
                    raise ValueError(f"input tokens {length} exceed budget {cfg['max_input_tokens']}; no truncation")
                ids = ids.to("cuda")
                torch.cuda.reset_peak_memory_stats()
                stage = "generation"
                with torch.inference_mode():
                    generated = model.generate(ids, do_sample=False, max_new_tokens=budget, pad_token_id=tok.eos_token_id)
                completion = generated[0, length:]
                stage = "decode"
                result["raw_output"] = tok.decode(completion, skip_special_tokens=True)
                result["output_tokens"] = len(completion)
                result["truncated"] = len(completion) >= budget and completion[-1].item() != tok.eos_token_id
                result["peak_gpu_vram_bytes"] = torch.cuda.max_memory_allocated()
            except Exception as error:
                result["failure"] = f"{type(error).__name__}: {error}"
                result["failure_stage"] = stage
                result["raw_output"] = ""
                result["truncated"] = False
            result["latency_seconds"] = time.perf_counter() - start
            dest.write(json.dumps(result, ensure_ascii=False) + "\n")
            dest.flush()
            count += 1
    manifest = {"model_id": MODEL_ID, "model_revision": REVISION, "model_source": "nguyendio/notebook2f33a9173b", "model_metadata": model_meta,
                "model_file_sha256": model_hashes, "tokenizer_chat_template": tok.chat_template,
                "gpu": torch.cuda.get_device_name(0), "python": platform.python_version(), "torch": torch.__version__,
                "transformers": transformers.__version__, "cuda": torch.version.cuda, "predictions": count,
                "input_sha256": digest(inputs[0]), "output_sha256": digest(output)}
    Path("/kaggle/working/gpu-run-manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
