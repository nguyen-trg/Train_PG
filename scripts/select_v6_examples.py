#!/usr/bin/env python3
"""Reproduce fixed Train-only V6-B examples; never retrieve examples at inference."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from privacy_gateway.core import read_jsonl, schema_error_details, write_json

SELECTION = {
    "local_annotation": ["pg-erp-erp-candidate-v1-train-0458-02", "pg-erp-erp-candidate-v1-train-0151-03"],
    "gateway_release": ["pg-erp-erp-candidate-v1-train-0151-03", "pg-erp-erp-candidate-v1-train-0457-03"],
}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def build():
    train = {canonical(c["model_input"]): c for c in read_jsonl(ROOT / "Data/train.jsonl")}
    eval_cases = [c for path in ("Data/validation.jsonl", "Data/test.jsonl", "Data/smoke-cases.jsonl", "benchmarks/v1/benchmark.jsonl")
                  for c in read_jsonl(ROOT / path)]
    blocked_ids = {c["case_id"] for c in eval_cases}
    blocked_lineages = {lineage for c in eval_cases for lineage in c["lineage_ids"]}
    blocked_sources = {hashlib.sha256(d["source_text"].encode()).hexdigest() for c in eval_cases for d in c["model_input"]["documents"]}
    result = {"source_split": "train", "selection_rule": "fixed IDs selected before V6 smoke scores; no runtime retrieval",
              "examples": {}}
    for task, ids in SELECTION.items():
        found = {}
        path = ROOT / f"Data/sft/train/{task}.jsonl"
        for number, row in enumerate(read_jsonl(path), 1):
            messages = row["messages"]
            if [m["role"] for m in messages] != ["system", "user", "assistant"]:
                raise ValueError(f"Invalid SFT messages at {path}:{number}")
            user = json.loads(messages[1]["content"])
            case = train.get(canonical(user["input"]))
            if case is None or case["case_id"] not in ids:
                continue
            if user["task"] != task or set(user) != {"task", "input"}:
                raise ValueError("Task or user payload mismatch")
            answer = json.loads(messages[2]["content"])
            if schema_error_details(answer, task):
                raise ValueError(f"Example output violates {task} schema")
            if case["case_id"] in blocked_ids or blocked_lineages.intersection(case["lineage_ids"]):
                raise ValueError(f"Example overlaps an evaluation case or lineage: {case['case_id']}")
            if any(hashlib.sha256(d["source_text"].encode()).hexdigest() in blocked_sources for d in case["model_input"]["documents"]):
                raise ValueError(f"Example copies evaluation source: {case['case_id']}")
            pair = messages[1]["content"] + "\n" + messages[2]["content"]
            found[case["case_id"]] = {"case_id": case["case_id"], "lineage_ids": case["lineage_ids"],
                                      "source_split": "train", "sft_file": str(path.relative_to(ROOT)),
                                      "sft_line": number, "pair_sha256": hashlib.sha256(pair.encode()).hexdigest(),
                                      "user": messages[1]["content"], "assistant": messages[2]["content"]}
        if set(found) != set(ids):
            raise ValueError(f"Selected examples not found in Train SFT: {set(ids)-set(found)}")
        result["examples"][task] = [found[cid] for cid in ids]
    return result


if __name__ == "__main__":
    target = ROOT / "configs/few-shot-examples-v6.json"
    result = build()
    if target.exists():
        if json.loads(target.read_text()) != result:
            raise RuntimeError("Frozen V6 examples differ; refusing overwrite")
    else:
        write_json(target, result)
    print(json.dumps({task: [e["case_id"] for e in examples] for task, examples in result["examples"].items()}))
