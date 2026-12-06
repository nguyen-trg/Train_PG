"""Derive V6-A completion-only SFT records without editing source samples."""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

from .core import ROOT, TASKS, local_gold, read_jsonl, schema_error_details, sha256, write_json
from .prompt_v6 import prompt_v6


def percentile(values: list[int], quantile: float) -> int:
    values = sorted(values)
    return values[math.ceil((len(values) - 1) * quantile)]


def distribution(values: list[int]) -> dict:
    return {"p50": percentile(values, .5), "p90": percentile(values, .9),
            "p95": percentile(values, .95), "p99": percentile(values, .99), "max": max(values)}


def tokenized_record(processor, case: dict, task: str, answer: str) -> dict:
    messages = prompt_v6(case, task, "v6a")
    assistant = {"role": "assistant", "content": answer}
    settings = {"tokenize": True, "return_dict": True, "return_tensors": "pt", "enable_thinking": False}
    prefix = processor.apply_chat_template(messages, add_generation_prompt=True, **settings)["input_ids"][0].tolist()
    complete = processor.apply_chat_template(messages + [assistant], add_generation_prompt=False, **settings)["input_ids"][0].tolist()
    if complete[:len(prefix)] != prefix:
        raise RuntimeError(f"Chat template prefix mismatch: {case['case_id']} {task}")
    eos = processor.tokenizer.eos_token_id
    eos_positions = [i for i in range(len(prefix), len(complete)) if complete[i] == eos]
    if len(eos_positions) != 1:
        raise RuntimeError(f"Assistant EOS missing or repeated: {case['case_id']} {task}")
    complete = complete[:eos_positions[0] + 1]
    if complete[-1] != eos or len(complete) <= len(prefix):
        raise RuntimeError("Completion or EOS missing")
    labels = [-100] * len(prefix) + complete[len(prefix):]
    if labels[:len(prefix)] != [-100] * len(prefix) or labels[-1] != eos:
        raise RuntimeError("Assistant-only label mask invalid")
    return {"case_id": case["case_id"], "task": task, "input_ids": complete,
            "labels": labels, "prompt_tokens": len(prefix), "completion_tokens": len(complete) - len(prefix)}


def derive_split(processor, split: str, destination: Path) -> dict:
    if destination.exists():
        raise FileExistsError(destination)
    cases = list(read_jsonl(ROOT / "Data" / f"{split}.jsonl"))
    if len(cases) != (1717 if split == "train" else 317):
        raise RuntimeError(f"Unexpected {split} case count")
    samples = {task: list(read_jsonl(ROOT / f"Data/sft/{split}/{task}.jsonl")) for task in TASKS}
    if any(len(samples[task]) != len(cases) for task in TASKS):
        raise RuntimeError(f"SFT task counts differ from {split} cases")
    destination.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    lengths, prompts, completions = [], [], []
    with destination.open("w", encoding="utf-8") as out:
        for index, case in enumerate(cases):
            for task in TASKS:
                sample = samples[task][index]
                messages = sample.get("messages")
                if not isinstance(messages, list) or [m.get("role") for m in messages] != ["system", "user", "assistant"]:
                    raise RuntimeError(f"Invalid SFT messages: {split} {index} {task}")
                user = json.loads(messages[1]["content"])
                if user != {"task": task, "input": case["model_input"]}:
                    raise RuntimeError(f"SFT input contract mismatch: {split} {index} {task}")
                assistant_text = messages[2]["content"]
                assistant = json.loads(assistant_text)
                if schema_error_details(assistant, task):
                    raise RuntimeError(f"Invalid assistant schema: {split} {index} {task}")
                gold = local_gold(case) if task == "local_annotation" else case["expected_model_output"]
                if assistant != gold:
                    raise RuntimeError(f"SFT output differs from source case: {split} {index} {task}")
                record = tokenized_record(processor, case, task, assistant_text)
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                counts[task] += 1
                lengths.append(len(record["input_ids"]))
                prompts.append(record["prompt_tokens"])
                completions.append(record["completion_tokens"])
    return {"cases": len(cases), "samples": sum(counts.values()), "tasks": dict(counts),
            "sequence_tokens": distribution(lengths), "prompt_tokens": distribution(prompts),
            "completion_tokens": distribution(completions), "derived_sha256": sha256(destination),
            "samples_above_6630_tokens": sum(value > 6630 for value in lengths),
            "samples_above_6144_tokens": sum(value > 6144 for value in lengths),
            "source_sha256": {task: sha256(ROOT / f"Data/sft/{split}/{task}.jsonl") for task in TASKS}}


class TokenDataset:
    def __init__(self, path: Path, limit: int | None = None):
        self.rows = list(read_jsonl(path))
        if limit is not None:
            # Paired tasks, evenly spaced across the split; deterministic and train/validation isolated.
            pairs = [self.rows[i:i + 2] for i in range(0, len(self.rows), 2)]
            count = max(1, limit // 2)
            indices = [int(i * len(pairs) / count) for i in range(count)]
            self.rows = [r for i in indices for r in pairs[i]]
        if any(len(r["input_ids"]) != len(r["labels"]) or
               not any(x != -100 for x in r["labels"]) for r in self.rows):
            raise ValueError("Invalid tokenized training records")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return {"input_ids": row["input_ids"], "labels": row["labels"]}


def collator(pad_token_id: int):
    import torch
    def collate(features):
        longest = max(len(x["input_ids"]) for x in features)
        ids, labels, masks = [], [], []
        for feature in features:
            length = len(feature["input_ids"])
            gap = longest - length
            ids.append(feature["input_ids"] + [pad_token_id] * gap)
            labels.append(feature["labels"] + [-100] * gap)
            masks.append([1] * length + [0] * gap)
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(labels),
                "attention_mask": torch.tensor(masks)}
    return collate
