"""Schema-derived V7 prompt shapes and XGrammar decoding schema."""
from __future__ import annotations

import copy
import json
from collections import Counter
from pathlib import Path

from .core import ROOT, TASKS, read_jsonl, schema
from .prompt_v6 import prompt_v6

VARIANTS = ("v7a", "v7b")
LOCAL_FACTS = ("EntityFact", "OrderingFact", "QuantitativeFact", "TemporalFact", "HierarchyFact", "CrossReferenceFact")


def decoding_schema(task: str) -> dict:
    """Preserve local schema; rewrite gateway conditional operations to disjoint branches."""
    if task not in TASKS:
        raise ValueError(task)
    result = copy.deepcopy(schema(task))
    if task == "local_annotation":
        return result
    fact = result["$defs"]["PublicFact"]
    clauses = fact.pop("allOf")
    base = copy.deepcopy(fact)
    branches = []
    for clause in clauses:
        group = clause["if"]["properties"]["group"]["const"]
        operations = clause["then"]["properties"]["operation"]["enum"]
        branch = copy.deepcopy(base)
        branch["properties"]["group"] = {"const": group, "type": "string"}
        branch["properties"]["operation"] = {"enum": operations, "type": "string"}
        branches.append(branch)
    if len(branches) != 6 or "group" not in base["required"]:
        raise RuntimeError("Unexpected PublicFact conditional contract")
    result["$defs"]["PublicFact"] = {"anyOf": branches}
    return result


def _shape(node: dict, full_schema: dict):
    if "$ref" in node:
        ref = node["$ref"]
        if not ref.startswith("#/$defs/"):
            raise ValueError(ref)
        return _shape(full_schema["$defs"][ref.rsplit("/", 1)[1]], full_schema)
    if "const" in node:
        return node["const"]
    if "enum" in node:
        return "<" + "|".join(node["enum"][:3]) + ("|...>" if len(node["enum"]) > 3 else ">")
    if "anyOf" in node:
        nonnull = [x for x in node["anyOf"] if x.get("type") != "null"]
        if len(nonnull) == 1 and len(nonnull) + 1 == len(node["anyOf"]):
            return "<" + str(_shape(nonnull[0], full_schema)).strip("<>") + " or null>"
        return "<one allowed variant>"
    if "oneOf" in node:
        return "<one of the six fact shapes below>"
    kind = node.get("type")
    if kind == "object":
        return {name: _shape(node["properties"][name], full_schema) for name in node.get("required", [])}
    if kind == "array":
        return [_shape(node["items"], full_schema)]
    return {"string": "<model-generated string>", "integer": "<integer>", "number": "<number>",
            "boolean": "<true or false>", "null": None}.get(kind, "<model-generated value>")


def template_text(task: str) -> str:
    if task not in TASKS:
        raise ValueError(task)
    config = json.loads((ROOT / "configs/output-templates-v7.json").read_text())
    official = schema(task)
    lines = [config["intro"], config[task], "ROOT SHAPE (mỗi mảng là 0..n phần tử, không chép giá trị mẫu):",
             json.dumps(_shape(official, official), ensure_ascii=False, separators=(",", ":"))]
    if task == "local_annotation":
        for name in LOCAL_FACTS:
            variant = official["$defs"][name]
            shape = _shape(variant, official)
            shape["group"] = variant["properties"]["group"]["const"]
            if "operation" in variant["properties"]:
                shape["operation"] = _shape(variant["properties"]["operation"], official)
            optional = sorted(set(variant["properties"]) - set(variant["required"]) - {"group", "operation"})
            lines.append(f"facts[] {name}: {json.dumps(shape, ensure_ascii=False, separators=(',', ':'))}; tùy chọn: {','.join(optional) or 'không'}")
        lines.append("Ref={document_id,entity_id}; Evidence={document_id,start,end}; Value={numerator,unit,denominator?}. Các trường phải theo JSON Schema chính thức ở trên.")
    else:
        for branch in decoding_schema(task)["$defs"]["PublicFact"]["anyOf"]:
            shape = _shape(branch, official)
            group = branch["properties"]["group"]["const"]
            optional = sorted(set(branch["properties"]) - set(branch["required"]))
            lines.append(f"released_facts[] {group}: {json.dumps(shape, ensure_ascii=False, separators=(',', ':'))}; tùy chọn: {','.join(optional) or 'không'}")
        lines.append("subjects[] dùng public_ref có trong entities[]; document_ids[] trỏ document được công bố. Dùng trường tùy chọn theo schema và policy.")
    return "\n".join(lines)


def prompt_v7(case: dict, task: str, variant: str) -> list[dict]:
    if variant not in VARIANTS or task not in TASKS:
        raise ValueError((task, variant))
    cfg = json.loads((ROOT / f"configs/prompt-{variant}.json").read_text())
    if cfg["base_prompt"] != "v6a" or cfg["template_resource"] != "configs/output-templates-v7.json":
        raise RuntimeError("V7 prompt configuration changed")
    messages = prompt_v6(case, task, "v6a")
    messages[0] = {**messages[0], "content": messages[0]["content"] + "\n\nCấu trúc output V7:\n" + template_text(task)}
    return messages


def prepare_v7(source: Path, output: Path, variant: str) -> dict:
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with output.open("w", encoding="utf-8") as dest:
        for case in read_jsonl(source):
            for task in TASKS:
                row = {"case_id": case["case_id"], "task": task, "messages": prompt_v7(case, task, variant)}
                dest.write(json.dumps(row, ensure_ascii=False) + "\n")
                counts[task] += 1
    return dict(counts)
