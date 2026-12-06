#!/usr/bin/env python3
"""Freeze V6 prompt provenance and measure actual Qwen chat-template input lengths."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from privacy_gateway.core import prompt, read_jsonl, schema_error_details, sha256, write_json
from privacy_gateway.prompt_v6 import prompt_v6
from select_v6_examples import build

TOKENIZER = Path("/tmp/privacy-gateway-v6-tokenizer/qwen2.5-1.5b-instruct")
TASKS = ("local_annotation", "gateway_release")
VERSIONS = ("v5", "v6a", "v6b")


def main():
    from transformers import AutoTokenizer
    if not (TOKENIZER / "tokenizer.json").exists():
        raise FileNotFoundError("Pinned tokenizer missing; download it from the Kaggle model Notebook Output first")
    tok = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True, trust_remote_code=False)
    tokenizer_hash = sha256(TOKENIZER / "tokenizer.json")
    pinned_hash = json.loads((ROOT / "results/baseline/smoke-007/gpu-run-manifest.json").read_text())["model_file_sha256"]["tokenizer.json"]
    if tokenizer_hash != pinned_hash:
        raise RuntimeError("Tokenizer differs from pinned model")
    if json.loads((ROOT / "configs/few-shot-examples-v6.json").read_text()) != build():
        raise RuntimeError("Few-shot example provenance differs from Train SFT")
    out = ROOT / "results/prompt-ablation"
    budget = {"tokenizer_sha256": tokenizer_hash, "prompt_version": {}, "limit": 6144}
    forbidden = ("private_ground_truth", "expected_model_output", "execution_context", "benchmark_status")
    smoke = list(read_jsonl(ROOT / "Data/smoke-cases.jsonl"))
    for version in VERSIONS:
        budget["prompt_version"][version] = {}
        for task in TASKS:
            lengths = []
            for case in smoke:
                messages = prompt_v6(case, task, version) if version in ("v6a", "v6b") else prompt(case, task, version)
                actual = json.loads(messages[-1]["content"])
                if set(actual) != {"task", "input"} or actual["task"] != task or actual["input"] != case["model_input"]:
                    raise ValueError("Actual user payload was changed")
                if any('"' + key + '"' in json.dumps(messages[-1], ensure_ascii=False) for key in forbidden):
                    raise ValueError("Actual user input contains forbidden gold/metadata")
                encoded = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
                lengths.append(len(encoded["input_ids"] if hasattr(encoded, "keys") else encoded))
            ordered = sorted(lengths)
            budget["prompt_version"][version][task] = {"count": len(lengths), "min": ordered[0],
                "p50": ordered[(len(ordered)-1)//2], "p90": ordered[int((len(ordered)-1)*.9)], "max": ordered[-1]}
            messages = prompt_v6(smoke[0], task, version) if version in ("v6a", "v6b") else prompt(smoke[0], task, version)
            write_json(out / "rendered-prompts" / f"{version}-{task}.json", {"case_id": smoke[0]["case_id"], "messages": messages})
    if any(v[task]["max"] > budget["limit"] for v in budget["prompt_version"].values() for task in TASKS):
        raise RuntimeError("V6 prompt exceeds pinned input budget; reduce Train examples before GPU submission")
    if any({k: v for k, v in json.loads((ROOT / f"configs/baseline-{version}.json").read_text()).items() if k != "prompt_version"}
           != {k: v for k, v in json.loads((ROOT / "configs/baseline-v5.json").read_text()).items() if k != "prompt_version"}
           for version in ("v6a", "v6b")):
        raise RuntimeError("Generation configuration differs from V5")
    write_json(out / "prompt-budget.json", budget)
    names = ["configs/prompt-contract-v6a.json", "configs/prompt-contract-v6b.json", "configs/field-instructions-v6.json",
             "configs/few-shot-examples-v6.json", "configs/baseline-v6a.json", "configs/baseline-v6b.json",
             "Data/schemas/local_annotation.schema.json", "Data/schemas/gateway_release.schema.json",
             "src/privacy_gateway/core.py", "src/privacy_gateway/evaluation.py", "kaggle/baseline/runner.py",
             "src/privacy_gateway/prompt_v6.py",
             "Data/smoke-cases.jsonl"]
    manifest = {"prompt_versions": ["v6a", "v6b"], "hashes": {name: sha256(ROOT / name) for name in names},
                "tokenizer_sha256": tokenizer_hash, "examples": {task: [{k: e[k] for k in ("case_id", "source_split", "sft_file", "sft_line", "pair_sha256", "lineage_ids")}
                                                                  for e in json.loads((ROOT / "configs/few-shot-examples-v6.json").read_text())["examples"][task]] for task in TASKS},
                "smoke_cases": len(smoke), "smoke_predictions_per_variant": len(smoke)*2}
    write_json(out / "prompt-manifest.json", manifest)
    print(json.dumps({"passed": True, "token_budget": budget["prompt_version"], "examples": manifest["examples"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
