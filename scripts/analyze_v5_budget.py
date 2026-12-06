#!/usr/bin/env python3
"""Size V5 from train/validation SFT and smoke only; benchmark input check only."""
import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from privacy_gateway.core import local_gold, prompt, read_jsonl, sha256, write_json


def distribution(values):
    ordered = sorted(values)
    def pct(p):
        return ordered[int((len(ordered) - 1) * p)]
    return {"count": len(values), "p50": pct(.50), "p90": pct(.90), "p95": pct(.95),
            "p99": pct(.99), "max": ordered[-1]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer-path", type=Path, required=True)
    p.add_argument("--output", type=Path, default=ROOT / "results/prepared/v5-token-analysis.json")
    args = p.parse_args()
    from transformers import AutoTokenizer, __version__ as transformers_version
    tok = AutoTokenizer.from_pretrained(args.tokenizer_path, local_files_only=True, trust_remote_code=False)
    if not tok.chat_template:
        raise RuntimeError("Missing model chat template")
    def input_tokens(case, task):
        encoded = tok.apply_chat_template(prompt(case, task, "v5"), tokenize=True, add_generation_prompt=True)
        return len(encoded["input_ids"] if hasattr(encoded, "keys") else encoded)
    def output_tokens(value, pretty):
        text = json.dumps(value, ensure_ascii=False, indent=2 if pretty else None,
                          separators=None if pretty else (",", ":"))
        return len(tok(text)["input_ids"])
    report = {"prompt_version": "v5", "tokenizer_source": str(args.tokenizer_path),
              "tokenizer_json_sha256": sha256(args.tokenizer_path / "tokenizer.json"),
              "transformers_version": transformers_version, "selection_sources": {},
              "benchmark_input_compatibility_only": {}, "v4_truncated_outputs": []}
    for split in ("train", "validation"):
        for task in ("local_annotation", "gateway_release"):
            path = ROOT / "Data/sft" / split / f"{task}.jsonl"
            lengths = {"input": [], "output_compact": [], "output_pretty": [], "combined_pretty": []}
            for sample in read_jsonl(path):
                user = json.loads(sample["messages"][1]["content"])
                if user["task"] != task or set(user) != {"task", "input"}:
                    raise ValueError(f"SFT task/payload mismatch: {path}")
                case = {"model_input": user["input"]}
                answer = json.loads(sample["messages"][2]["content"])
                i, compact, pretty = input_tokens(case, task), output_tokens(answer, False), output_tokens(answer, True)
                for key, value in (("input", i), ("output_compact", compact), ("output_pretty", pretty), ("combined_pretty", i + pretty)):
                    lengths[key].append(value)
            report["selection_sources"][f"sft/{split}/{task}"] = {k: distribution(v) for k, v in lengths.items()}
    smoke = {task: {"input": [], "output_compact": [], "output_pretty": [], "combined_pretty": []}
             for task in ("local_annotation", "gateway_release")}
    for case in read_jsonl(ROOT / "Data/smoke-cases.jsonl"):
        for task in smoke:
            answer = local_gold(case) if task == "local_annotation" else case["expected_model_output"]
            i, compact, pretty = input_tokens(case, task), output_tokens(answer, False), output_tokens(answer, True)
            for key, value in (("input", i), ("output_compact", compact), ("output_pretty", pretty), ("combined_pretty", i + pretty)):
                smoke[task][key].append(value)
    for task, values in smoke.items():
        report["selection_sources"][f"smoke/{task}"] = {k: distribution(v) for k, v in values.items()}
    for task in smoke:
        values = [input_tokens(case, task) for case in read_jsonl(ROOT / "benchmarks/v1/benchmark.jsonl")]
        report["benchmark_input_compatibility_only"][task] = distribution(values)
    v4_path = ROOT / "results/baseline/smoke-006/raw-predictions.jsonl"
    if v4_path.exists():
        for row in read_jsonl(v4_path):
            if row.get("truncated"):
                text = row.get("raw_output", "")
                report["v4_truncated_outputs"].append({"case_id": row["case_id"], "task": row["task"],
                    "input_tokens": row.get("input_tokens"), "output_tokens": row.get("output_tokens"),
                    "max_new_tokens": row.get("generation_budget", 4096),
                    "starts_code_fence": text.lstrip().startswith("```"),
                    "ends_with_closing_brace": text.rstrip().endswith("}"),
                    "ends_with_code_fence": text.rstrip().endswith("```")})
    write_json(args.output, report)
    print(json.dumps({"output": str(args.output),
                      "selection_max_pretty": {k: v["output_pretty"]["max"] for k, v in report["selection_sources"].items()},
                      "benchmark_max_input": {k: v["max"] for k, v in report["benchmark_input_compatibility_only"].items()},
                      "v4_truncated": len(report["v4_truncated_outputs"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
