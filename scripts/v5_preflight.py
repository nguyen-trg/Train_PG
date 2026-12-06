#!/usr/bin/env python3
"""Read-only V5 contract, SFT and ground-truth-isolation preflight."""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from privacy_gateway.core import prompt, read_jsonl, schema_error_details, sha256, write_json

FORBIDDEN = ("private_ground_truth", "expected_model_output", "execution_context",
             "lineage_ids", "template_family_id", "scenario_variant", "benchmark_status")
TASKS = ("local_annotation", "gateway_release")


def main():
    report = {"prompt_version": "v5", "sft": {}, "benchmark_prompt_count": 0,
              "benchmark_forbidden_key_occurrences": 0, "hashes": {}}
    for split in ("train", "validation"):
        for task in TASKS:
            path = ROOT / "Data/sft" / split / f"{task}.jsonl"
            c = Counter()
            for row in read_jsonl(path):
                c["samples"] += 1
                messages = row["messages"]
                c["role_shape_valid"] += int([m["role"] for m in messages] == ["system", "user", "assistant"])
                user = json.loads(messages[1]["content"])
                c["user_payload_shape_valid"] += int(set(user) == {"task", "input"} and user["task"] == task)
                derived = prompt({"model_input": user["input"]}, task, "v5")
                c["user_payload_preserved"] += int(json.loads(derived[1]["content"]) == user)
                c["system_differs_from_sft"] += int(derived[0]["content"] != messages[0]["content"])
                completion = json.loads(messages[2]["content"])
                c["assistant_schema_valid"] += int(not schema_error_details(completion, task))
            report["sft"][f"{split}/{task}"] = dict(c)
    for case in read_jsonl(ROOT / "benchmarks/v1/benchmark.jsonl"):
        for task in TASKS:
            text = json.dumps(prompt(case, task, "v5"), ensure_ascii=False)
            report["benchmark_prompt_count"] += 1
            report["benchmark_forbidden_key_occurrences"] += sum('"' + key + '"' in text for key in FORBIDDEN)
    for path in ("benchmarks/v1/benchmark.jsonl", "configs/prompt-contract-v5.json",
                 "configs/field-instructions-v5.json", "configs/baseline-v5.json",
                 "Data/schemas/local_annotation.schema.json", "Data/schemas/gateway_release.schema.json",
                 "src/privacy_gateway/evaluation.py", "kaggle/baseline/runner.py"):
        report["hashes"][path] = sha256(ROOT / path)
    report["hashes"]["src/privacy_gateway/core.py"] = sha256(ROOT / "src/privacy_gateway/core.py")
    analysis = json.loads((ROOT / "results/prepared/v5-token-analysis.json").read_text())
    cfg = json.loads((ROOT / "configs/baseline-v5.json").read_text())
    report["budget"] = {
        "max_input_tokens": cfg["max_input_tokens"],
        "max_new_tokens_by_task": cfg["max_new_tokens_by_task"],
        "selection_max_input": max(v["input"]["max"] for v in analysis["selection_sources"].values()),
        "selection_max_pretty_output_by_task": {task: max(v["output_pretty"]["max"] for k, v in analysis["selection_sources"].items() if k.endswith("/" + task)) for task in TASKS},
        "benchmark_max_input_only": {k: v["max"] for k, v in analysis["benchmark_input_compatibility_only"].items()},
        "model_context_tokens": 32768,
    }
    report["passed"] = (
        report["benchmark_prompt_count"] == 1234 and report["benchmark_forbidden_key_occurrences"] == 0
        and all(all(v[key] == v["samples"] for key in ("role_shape_valid", "user_payload_shape_valid", "user_payload_preserved", "assistant_schema_valid")) for v in report["sft"].values())
        and report["budget"]["selection_max_input"] <= cfg["max_input_tokens"]
        and all(report["budget"]["selection_max_pretty_output_by_task"][task] < cfg["max_new_tokens_by_task"][task] for task in TASKS)
        and all(v <= cfg["max_input_tokens"] for v in report["budget"]["benchmark_max_input_only"].values())
        and all(report["budget"]["benchmark_max_input_only"][task] + cfg["max_new_tokens_by_task"][task] < 32768 for task in TASKS)
    )
    write_json(ROOT / "results/prepared/v5-preflight.json", report)
    print(json.dumps({"passed": report["passed"], "benchmark_prompts": report["benchmark_prompt_count"],
                      "forbidden_keys": report["benchmark_forbidden_key_occurrences"],
                      "selection_max_input": report["budget"]["selection_max_input"]}))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
