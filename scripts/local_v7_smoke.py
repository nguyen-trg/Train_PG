#!/usr/bin/env python3
"""Run local V7 template and grammar smoke experiments with immutable provenance."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from privacy_gateway.core import TASKS, read_jsonl, schema_error_details, sha256, write_json
from privacy_gateway.structured_v7 import decoding_schema, prepare_v7
from privacy_gateway.diagnostics import component_evaluation
from privacy_gateway.evaluation import evaluate
from local_qwen35_smoke import checked_prefix, encode, validate_input_rows
from download_qwen35 import verify

SOURCE = ROOT / "Data/smoke-cases.jsonl"
BASE = ROOT / "results/structured-output-v7"
CONFIG = ROOT / "configs/local-qwen35-v6.json"


class TimedProcessor:
    def __init__(self, inner):
        self.inner = inner
        self.seconds = 0.0
        self.calls = 0

    def __call__(self, input_ids, scores):
        start = time.perf_counter()
        result = self.inner(input_ids, scores)
        self.seconds += time.perf_counter() - start
        self.calls += 1
        return result


def grammar_set(tokenizer, vocab_size):
    import xgrammar as xgr
    info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=vocab_size)
    compiler = xgr.GrammarCompiler(info)
    grammars, times = {}, {}
    for task in TASKS:
        start = time.perf_counter()
        grammars[task] = compiler.compile_json_schema(decoding_schema(task), strict_mode=True)
        times[task] = time.perf_counter() - start
    return grammars, times


def prediction(row, cfg, processor, model, torch, grammar=None):
    result = {"case_id": row["case_id"], "task": row["task"], "method": "xgrammar" if grammar else "unconstrained"}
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
        encoded = encoded.to("cuda")
        logits = None
        stage = "grammar_initialization" if grammar else "generation"
        if grammar:
            import xgrammar as xgr
            logits = TimedProcessor(xgr.contrib.hf.LogitsProcessor(grammar))
        torch.cuda.reset_peak_memory_stats()
        stage = "generation"
        with torch.inference_mode():
            kwargs = {"do_sample": False, "max_new_tokens": budget,
                      "pad_token_id": processor.tokenizer.eos_token_id}
            if logits:
                kwargs["logits_processor"] = [logits]
            generated = model.generate(**encoded, **kwargs)
        if hasattr(generated, "sequences"):
            generated = generated.sequences
        completion = generated[0, length:]
        stage = "decode"
        raw = processor.decode(completion, skip_special_tokens=True)
        result["raw_output"] = raw
        result["output_tokens"] = len(completion)
        eos = model.generation_config.eos_token_id or processor.tokenizer.eos_token_id
        eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
        result["eos_reached"] = bool(len(completion) and completion[-1].item() in eos_ids)
        result["truncated"] = len(completion) >= budget and not result["eos_reached"]
        result["peak_gpu_vram_bytes"] = torch.cuda.max_memory_allocated()
        if logits:
            result["grammar_mask_seconds"] = logits.seconds
            result["grammar_mask_calls"] = logits.calls
            stage = "grammar_completion_check"
            matcher = xgr.GrammarMatcher(grammar, terminate_without_stop_token=True)
            result["grammar_complete"] = bool(matcher.accept_string(raw) and matcher.is_terminated())
            result["incomplete_grammar_state"] = not result["grammar_complete"]
        else:
            result["grammar_complete"] = None
            result["incomplete_grammar_state"] = None
        stage = "schema_validation"
        try:
            parsed = json.loads(raw)
            result["json_parse_ok"] = True
            result["official_schema_valid"] = not bool(schema_error_details(parsed, row["task"]))
        except (ValueError, TypeError):
            result["json_parse_ok"] = False
            result["official_schema_valid"] = False
    except Exception as error:
        result.update({"failure": f"{type(error).__name__}: {error}", "failure_stage": stage,
                       "raw_output": "", "truncated": False, "json_parse_ok": False,
                       "official_schema_valid": False, "grammar_complete": False if grammar else None,
                       "incomplete_grammar_state": True if grammar else None})
    result["latency_seconds"] = time.perf_counter() - start
    return result


def provenance(variant, cfg, manifest, inputs_path):
    names = ["configs/local-qwen35-v6.json", f"configs/prompt-{variant}.json",
             f"configs/generation-{variant}.json", "configs/output-templates-v7.json",
             "configs/prompt-contract-v6a.json", "configs/field-instructions-v6.json",
             "src/privacy_gateway/structured_v7.py", "src/privacy_gateway/prompt_v6.py",
             "src/privacy_gateway/evaluation.py", "src/privacy_gateway/diagnostics.py",
             "scripts/local_v7_smoke.py", "Data/schemas/local_annotation.schema.json",
             "Data/schemas/gateway_release.schema.json", "Data/schemas/envelope.schema.json"]
    return {"variant": variant, "model_id": cfg["model_id"], "model_revision": cfg["model_revision"],
            "model_manifest_sha256": sha256(ROOT / cfg["model_path"] / "local-model-manifest.json"),
            "model_file_sha256": manifest["file_sha256"], "source_sha256": sha256(SOURCE),
            "inference_input_sha256": sha256(inputs_path),
            "contract_sha256": {name: sha256(ROOT / name) for name in names},
            "decoding_schema_sha256": {task: sha256(BASE / f"decoding-schema-{task}.json") for task in TASKS},
            "prompt_comparison_sha256": sha256(BASE / "prompt-comparison.json"),
            "grammar_compatibility_sha256": sha256(BASE / "grammar-compatibility-report.json"),
            "grammar_engine": "xgrammar" if variant == "v7b" else None,
            "grammar_engine_version": importlib.metadata.version("xgrammar") if variant == "v7b" else None,
            "generation_config": cfg}


def load_pinned(variant):
    cfg = json.loads(CONFIG.read_text())
    method = json.loads((ROOT / f"configs/generation-{variant}.json").read_text())
    if method["base_config"] != "configs/local-qwen35-v6.json" or method["constrained_decoding"] != (variant == "v7b"):
        raise RuntimeError("V7 generation configuration mismatch")
    if variant == "v7b" and (method.get("grammar_engine") != "xgrammar" or method.get("grammar_engine_version") != importlib.metadata.version("xgrammar")
                             or method.get("strict_mode") is not True):
        raise RuntimeError("Pinned XGrammar version or strict mode differs")
    model_path = ROOT / cfg["model_path"]
    model_manifest = verify(model_path, cfg)
    v6 = json.loads((ROOT / "results/local-qwen35/v6a-smoke/run-manifest.json").read_text())
    if (v6["status"] != "completed" or v6["model_id"] != cfg["model_id"] or v6["model_revision"] != cfg["model_revision"]
            or v6["model_file_sha256"] != model_manifest["file_sha256"]
            or v6["contract_sha256"]["configs/local-qwen35-v6.json"] != sha256(CONFIG)):
        raise RuntimeError("V7 model or generation configuration differs from V6-A")
    return cfg, method, model_path, model_manifest


def gpu_preflight(variant, cfg, model_path, processor, model, torch, grammars, compilation_seconds):
    from privacy_gateway.structured_v7 import prompt_v7
    case = next(read_jsonl(SOURCE))
    results = []
    for task in TASKS:
        row = {"case_id": case["case_id"], "task": task, "messages": prompt_v7(case, task, variant)}
        short = dict(cfg, max_new_tokens_by_task={task: 32})
        sample = prediction(row, short, processor, model, torch, grammars[task] if grammars else None)
        results.append({key: sample.get(key) for key in ("task", "input_tokens", "output_tokens", "failure", "failure_stage",
                          "peak_gpu_vram_bytes", "grammar_mask_calls", "grammar_mask_seconds", "grammar_complete")})
    report = {"variant": variant, "model_revision": cfg["model_revision"], "gpu": torch.cuda.get_device_name(0),
              "compile_seconds": compilation_seconds, "records": results,
              "runner_sha256": sha256(ROOT / "scripts/local_v7_smoke.py"),
              "generation_config_sha256": sha256(CONFIG),
              "prompt_comparison_sha256": sha256(BASE / "prompt-comparison.json"),
              "grammar_compatibility_sha256": sha256(BASE / "grammar-compatibility-report.json"),
              "decoding_schema_sha256": {task: sha256(BASE / f"decoding-schema-{task}.json") for task in TASKS},
              "passed": all(not r["failure"] and r["output_tokens"] for r in results),
              "note": "32-token cap checks model/processor/grammar integration only; incomplete grammar is expected and not a smoke score."}
    write_json(BASE / f"gpu-preflight-{variant}.json", report)
    if not report["passed"]:
        raise RuntimeError(f"GPU preflight failed for {variant}")
    print(json.dumps({"gpu_preflight": report}, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=("v7a", "v7b"), required=True)
    ap.add_argument("--gpu-preflight", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.gpu_preflight and args.resume:
        raise ValueError("--gpu-preflight and --resume are mutually exclusive")
    cfg, method, model_path, model_manifest = load_pinned(args.variant)
    preflight = json.loads((BASE / "grammar-compatibility-report.json").read_text())
    prompts = json.loads((BASE / "prompt-comparison.json").read_text())
    if not preflight["passed"] or not prompts["prompts_identical"] or max(prompts["max_by_task"].values()) > cfg["max_input_tokens"]:
        raise RuntimeError("V7 local preflight has not passed")
    support = json.loads((BASE / "schema-support-report.json").read_text())
    if (support["model_revision"] != cfg["model_revision"] or support["version"] != importlib.metadata.version("xgrammar")
            or any(support["tasks"][task]["official_schema_sha256"] != sha256(ROOT / f"Data/schemas/{task}.schema.json")
                   or support["tasks"][task]["decoding_schema_sha256"] != sha256(BASE / f"decoding-schema-{task}.json")
                   for task in TASKS)):
        raise RuntimeError("V7 schema/grammar preflight is stale")
    import torch
    import transformers
    from transformers import AutoModelForMultimodalLM, AutoProcessor
    if cfg["device"] != "cuda" or cfg["precision"] != "float16" or cfg["do_sample"] is not False or cfg["enable_thinking"] is not False:
        raise RuntimeError("V7 requires the unchanged Qwen3.5 FP16 greedy non-thinking configuration")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in this terminal")
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    if not processor.tokenizer.chat_template:
        raise RuntimeError("Tokenizer chat template missing")
    config_json = json.loads((model_path / "config.json").read_text())
    grammars, compilation_seconds = grammar_set(processor.tokenizer, config_json["text_config"]["vocab_size"]) if args.variant == "v7b" else (None, {})
    if args.gpu_preflight:
        model = AutoModelForMultimodalLM.from_pretrained(model_path, dtype=torch.float16,
                  local_files_only=True, trust_remote_code=False).to("cuda").eval()
        gpu_preflight(args.variant, cfg, model_path, processor, model, torch, grammars, compilation_seconds)
        return
    gpu_report_path = BASE / f"gpu-preflight-{args.variant}.json"
    if not gpu_report_path.exists():
        raise RuntimeError("Run --gpu-preflight successfully before full smoke")
    gpu_report = json.loads(gpu_report_path.read_text())
    if (not gpu_report["passed"] or gpu_report["runner_sha256"] != sha256(ROOT / "scripts/local_v7_smoke.py")
            or gpu_report["generation_config_sha256"] != sha256(CONFIG)
            or gpu_report["prompt_comparison_sha256"] != sha256(BASE / "prompt-comparison.json")
            or gpu_report["grammar_compatibility_sha256"] != sha256(BASE / "grammar-compatibility-report.json")
            or any(gpu_report["decoding_schema_sha256"][task] != sha256(BASE / f"decoding-schema-{task}.json") for task in TASKS)):
        raise RuntimeError("GPU preflight is stale; rerun --gpu-preflight")
    output = BASE / f"{args.variant}-smoke"
    inputs_path = output / "inference-inputs.jsonl"
    state_path = output / "run-manifest.json"
    if args.resume:
        if not state_path.exists() or not inputs_path.exists():
            raise RuntimeError("No V7 run to resume")
    else:
        if output.exists():
            raise FileExistsError(f"{output} exists; use --resume for incomplete runs")
        output.mkdir(parents=True)
        prepare_v7(SOURCE, inputs_path, args.variant)
    inputs = list(read_jsonl(inputs_path))
    cases = validate_input_rows(inputs)
    expected_prompts = prompts["rows"]
    if len(inputs) != len(expected_prompts) or any(
            (row["case_id"], row["task"]) != (expected["case_id"], expected["task"])
            or hashlib.sha256(json.dumps(row["messages"], ensure_ascii=False, sort_keys=True).encode()).hexdigest() != expected["prompt_sha256"]
            for row, expected in zip(inputs, expected_prompts)):
        raise RuntimeError("V7 rendered prompts differ from preflight")
    pinned = provenance(args.variant, cfg, model_manifest, inputs_path)
    if args.resume:
        state = json.loads(state_path.read_text())
        if any(state.get(key) != value for key, value in pinned.items()):
            raise RuntimeError("Pinned V7 source/model/config changed; refusing resume")
        if state["status"] == "completed":
            print(json.dumps({"status": "completed", "variant": args.variant}))
            return
    else:
        state = dict(pinned, status="prepared", case_tasks_expected=len(inputs))
        write_json(state_path, state)
    raw_path = output / "raw-predictions.jsonl"
    existing = checked_prefix(raw_path, inputs)
    lengths = [encode(processor, row["messages"], cfg["enable_thinking"])["input_ids"].shape[-1] for row in inputs]
    write_json(output / "input-token-audit.json", {"max_input_tokens": cfg["max_input_tokens"],
              "max_actual": max(lengths), "min_actual": min(lengths)})
    if max(lengths) > cfg["max_input_tokens"]:
        raise RuntimeError("Input exceeds budget; no silent truncation")
    if len(existing) < len(inputs):
        torch.manual_seed(cfg["seed"])
        torch.cuda.manual_seed_all(cfg["seed"])
        model = AutoModelForMultimodalLM.from_pretrained(model_path, dtype=torch.float16,
                  local_files_only=True, trust_remote_code=False).to("cuda").eval()
        state.update(status="running", gpu=torch.cuda.get_device_name(0), python=platform.python_version(),
                     torch=torch.__version__, transformers=transformers.__version__, cuda=torch.version.cuda,
                     tokenizer_chat_template=processor.tokenizer.chat_template,
                     grammar_compile_seconds=compilation_seconds)
        write_json(state_path, state)
        with raw_path.open("a", encoding="utf-8") as dest:
            for row in inputs[len(existing):]:
                result = prediction(row, cfg, processor, model, torch, grammars[row["task"]] if grammars else None)
                dest.write(json.dumps(result, ensure_ascii=False) + "\n")
                dest.flush()
                print(json.dumps({"case_id": row["case_id"], "task": row["task"],
                                  "output_tokens": result.get("output_tokens"), "grammar_complete": result.get("grammar_complete"),
                                  "failure": result.get("failure")}, ensure_ascii=False), flush=True)
                if "out of memory" in result.get("failure", "").lower():
                    state["status"] = "gpu_out_of_memory"
                    write_json(state_path, state)
                    raise RuntimeError("GPU OOM; partial raw predictions saved. Do not alter this run's config")
    rows = checked_prefix(raw_path, inputs)
    if len(rows) != len(inputs):
        raise RuntimeError(f"Incomplete V7 predictions: {len(rows)}/{len(inputs)}")
    state.update(status="inference_complete", predictions=len(rows), raw_sha256=sha256(raw_path))
    write_json(state_path, state)
    strict = output / "strict-evaluation"
    if not (strict / "metrics-summary.json").exists():
        evaluate(SOURCE, raw_path, strict)
    write_json(output / "component-metrics.json", component_evaluation(cases, rows))
    state["status"] = "completed"
    write_json(state_path, state)
    print(json.dumps({"status": "completed", "variant": args.variant, "predictions": len(rows)}))


if __name__ == "__main__":
    main()
