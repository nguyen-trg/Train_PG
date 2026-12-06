"""Dataset contracts, freeze, and ground-truth-free inference payloads."""
from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[2]
PROMPT_CONTRACT = json.loads((ROOT / "configs/prompt-contract.json").read_text())
SYSTEM_PROMPT = PROMPT_CONTRACT["system"]
TASKS = tuple(PROMPT_CONTRACT["tasks"])
GROUPS = ("entity", "ordering", "quantitative", "temporal", "hierarchical", "cross_reference")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                raise ValueError(f"{path}:{number}: blank line")
            try:
                yield json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{number}: {error}") from error


@lru_cache(maxsize=3)
def schema(name: str) -> dict:
    return json.loads((ROOT / "Data/schemas" / f"{name}.schema.json").read_text())


@lru_cache(maxsize=3)
def schema_validator(name: str) -> Draft202012Validator:
    specification = schema(name)
    Draft202012Validator.check_schema(specification)
    return Draft202012Validator(specification)


def schema_error_details(value: dict, name: str) -> list[dict]:
    """All top-level JSON Schema failures, with JSON paths and failed keywords."""
    errors = schema_validator(name).iter_errors(value)
    return [{"path": "/" + "/".join(map(str, error.absolute_path)),
             "keyword": error.validator,
             "message": error.message,
             "nested_branch_errors": len(error.context)}
            for error in sorted(errors, key=lambda e: (list(map(str, e.absolute_path)), e.validator or ""))]


def validate(value: dict, name: str) -> None:
    errors = schema_error_details(value, name)
    if errors:
        error = errors[0]
        raise ValueError(f"{name} schema {error['path']} [{error['keyword']}]: {error['message']}")


def local_gold(case: dict) -> dict:
    """Private evaluator projection. Never include this in a Kaggle payload."""
    gt = case["private_ground_truth"]
    return {
        "documents": [{
            "document_id": d["document_id"],
            "entities": [{
                "entity_id": e["entity_id"], "entity_type": e["entity_type"],
                "mentions": [{"document_id": d["document_id"], "start": m["start"], "end": m["end"]} for m in e["mentions"]],
                "action": e["action"], "token": e.get("token"),
            } for e in d["record"]["entities"]],
            "tokenized_text": d["record"]["tokenized_text"],
        } for d in gt["documents"]],
        "measures": gt["measures"], "facts": gt["facts"], "issues": gt["issues"],
    }


def prompt(case: dict, task: str, prompt_version: str = "v1") -> list[dict]:
    if task not in TASKS:
        raise ValueError(task)
    if prompt_version not in ("v1", "v2", "v3", "v4", "v5"):
        raise ValueError(prompt_version)
    contract = json.loads((ROOT / "configs" / f"prompt-contract-{prompt_version}.json").read_text()) if prompt_version != "v1" else PROMPT_CONTRACT
    system = contract["system"]
    if "task_instructions" in contract:
        system += "\n" + contract["task_instructions"][task]
    if contract.get("semantic_guidance_resource"):
        guidance = json.loads((ROOT / contract["semantic_guidance_resource"]).read_text())
        system += "\nQuy tắc nghiệp vụ:\n" + "\n".join(guidance["common"] + [guidance[task]])
    if contract.get("field_instruction_resource"):
        guidance = json.loads((ROOT / contract["field_instruction_resource"]).read_text())
        system += "\nQuy tắc và ý nghĩa trường output:\n" + "\n".join(guidance["common"] + guidance[task])
    if contract.get("include_output_schema"):
        system += "\nJSON Schema của output:\n" + json.dumps(schema(task), ensure_ascii=False, separators=(",", ":"))
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps({"task": task, "input": case["model_input"]}, ensure_ascii=False)},
    ]


def freeze(version: str = "v1") -> dict:
    source = ROOT / "Data/benchmark-candidate.jsonl"
    target = ROOT / "benchmarks" / version
    if target.exists():
        raise FileExistsError(f"Frozen benchmark already exists: {target}")
    other_files = [ROOT / "Data" / f"{s}.jsonl" for s in ("train", "validation", "test")]
    seen_ids, benchmark_docs, lineages, source_hashes = set(), set(), set(), set()
    coverage, policy, decisions = Counter(), Counter(), Counter()
    cases = documents = 0
    for case in read_jsonl(source):
        validate(case, "envelope")
        if case["split"] != "benchmark" or case["case_id"] in seen_ids:
            raise ValueError(f"Duplicate ID or wrong split: {case['case_id']}")
        seen_ids.add(case["case_id"])
        input_docs = case["model_input"]["documents"]
        gt_docs = case["private_ground_truth"]["documents"]
        ids = [d["document_id"] for d in input_docs]
        if len(ids) != len(set(ids)) or set(ids) != {d["document_id"] for d in gt_docs}:
            raise ValueError(f"Document IDs invalid: {case['case_id']}")
        for doc in input_docs:
            benchmark_docs.add((case["case_id"], doc["document_id"]))
            source_hashes.add(hashlib.sha256(doc["source_text"].encode()).hexdigest())
        lineages.update(case["lineage_ids"])
        validate(local_gold(case), "local_annotation")
        validate(case["expected_model_output"], "gateway_release")
        coverage.update(f["group"] for f in case["private_ground_truth"]["facts"])
        policy[case["policy_mode"]] += 1
        decisions[case["expected_model_output"]["decision"]] += 1
        cases += 1
        documents += len(input_docs)
    for path in other_files:
        for case in read_jsonl(path):
            if case["case_id"] in seen_ids or lineages.intersection(case["lineage_ids"]):
                raise ValueError(f"Case/lineage crosses split: {path}: {case['case_id']}")
            for doc in case["model_input"]["documents"]:
                if hashlib.sha256(doc["source_text"].encode()).hexdigest() in source_hashes:
                    raise ValueError(f"Exact source crosses split: {path}: {case['case_id']}")
    if (cases, documents) != (617, 644) or set(coverage) != set(GROUPS):
        raise ValueError(f"Unexpected coverage/counts: {cases} cases, {documents} documents, {coverage}")
    target.mkdir(parents=True)
    shutil.copyfile(source, target / "benchmark.jsonl")
    files = {"benchmark.jsonl": sha256(target / "benchmark.jsonl")}
    for name in ("envelope", "local_annotation", "gateway_release"):
        p = ROOT / "Data/schemas" / f"{name}.schema.json"
        files[str(p.relative_to(ROOT))] = sha256(p)
    files["configs/prompt-contract.json"] = sha256(ROOT / "configs/prompt-contract.json")
    manifest = {
        "version": version, "status": "synthetic_candidate_no_independent_semantic_review",
        "source": "Data/benchmark-candidate.jsonl", "files_sha256": files,
        "cases": cases, "documents": documents, "case_document_ids": len(benchmark_docs),
        "fact_groups": dict(coverage), "policy_modes": dict(policy), "public_decisions": dict(decisions),
        "split_isolation": "case IDs, lineage IDs, exact source text checked against train/validation/test",
    }
    write_json(target / "manifest.json", manifest)
    return manifest


def prepare(benchmark: Path, output: Path, prompt_version: str = "v1") -> dict:
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with output.open("w", encoding="utf-8") as dest:
        for case in read_jsonl(benchmark):
            for task in TASKS:
                row = {"case_id": case["case_id"], "task": task, "messages": prompt(case, task, prompt_version)}
                dest.write(json.dumps(row, ensure_ascii=False) + "\n")
                counts[task] += 1
    return dict(counts)
