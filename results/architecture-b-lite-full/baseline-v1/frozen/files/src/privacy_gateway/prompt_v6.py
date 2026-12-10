"""V6 ablation prompts, isolated from the frozen V5 prompt builder."""
import json
from collections import Counter
from pathlib import Path

from .core import ROOT, TASKS, read_jsonl, schema


def prompt_v6(case: dict, task: str, version: str) -> list[dict]:
    if task not in TASKS or version not in ("v6a", "v6b"):
        raise ValueError((task, version))
    contract = json.loads((ROOT / f"configs/prompt-contract-{version}.json").read_text())
    rules = json.loads((ROOT / contract["field_instruction_resource"]).read_text())
    system = (contract["system"] + "\nQuy tắc và trình tự thực hiện:\n"
              + "\n".join(rules["common"] + rules[task])
              + "\nJSON Schema của output:\n"
              + json.dumps(schema(task), ensure_ascii=False, separators=(",", ":")))
    messages = [{"role": "system", "content": system}]
    if version == "v6b":
        examples = json.loads((ROOT / contract["few_shot_resource"]).read_text())["examples"][task]
        for example in examples:
            messages.extend(({"role": "user", "content": example["user"]},
                             {"role": "assistant", "content": example["assistant"]}))
    messages.append({"role": "user", "content": json.dumps({"task": task, "input": case["model_input"]}, ensure_ascii=False)})
    return messages


def prepare_v6(source: Path, output: Path, version: str) -> dict:
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with output.open("w", encoding="utf-8") as dest:
        for case in read_jsonl(source):
            for task in TASKS:
                row = {"case_id": case["case_id"], "task": task, "messages": prompt_v6(case, task, version)}
                dest.write(json.dumps(row, ensure_ascii=False) + "\n")
                counts[task] += 1
    return dict(counts)
