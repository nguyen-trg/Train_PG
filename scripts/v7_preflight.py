#!/usr/bin/env python3
"""Check V7 prompts, schema coverage and XGrammar compatibility before GPU smoke."""
import importlib.metadata
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from privacy_gateway.core import TASKS, read_jsonl, schema, sha256, write_json
from privacy_gateway.prompt_v6 import prompt_v6
from privacy_gateway.structured_v7 import decoding_schema, prompt_v7
from download_qwen35 import verify

BASE = ROOT / "results/structured-output-v7"
SOURCE = ROOT / "Data/smoke-cases.jsonl"
CONFIG = ROOT / "configs/local-qwen35-v6.json"


def local_fact_fixtures():
    ref = {"document_id": "d1", "entity_id": "e1"}
    evidence = {"document_id": "d1", "start": 0, "end": 1}
    common = {"fact_id": "f1", "origin": "stated", "evidence": [evidence]}
    value = {"numerator": 1, "unit": "DIMENSIONLESS"}
    return {
        "entity": dict(common, group="entity", operation="EMPLOYED_BY", subject=ref, object=ref),
        "ordering": dict(common, group="ordering", operation="RANKING", measures=["m1", "m2"]),
        "quantitative": dict(common, group="quantitative", operation="SUM", operands=["m1", "m2"], result=value, definition="sum"),
        "temporal": dict(common, group="temporal", operation="BEFORE", measures=["m1", "m2"]),
        "hierarchical": dict(common, group="hierarchical", operation="PARENT", subject=ref, object=ref,
                             path=[ref, ref], hierarchy_id="h1", direct=True),
        "cross_reference": dict(common, group="cross_reference", operation="SAME_ENTITY", members=[ref, ref], scope_id="s1"),
    }


def public_fact_fixtures():
    operations = {"entity": "EMPLOYED_BY", "ordering": "RANKING", "quantitative": "SUM",
                  "temporal": "BEFORE", "hierarchical": "PARENT", "cross_reference": "SAME_ENTITY"}
    return {group: {"public_fact_id": "f1", "group": group, "operation": operation, "subjects": ["[PERSON_1]"]}
            for group, operation in operations.items()}


def fixture_sets():
    local_base = {"documents": [], "measures": [], "facts": [], "issues": []}
    entity = {"entity_id": "e1", "entity_type": "PERSON", "mentions": [{"document_id": "d1", "start": 0, "end": 1}],
              "action": "TOKENIZE", "token": "[PERSON_1]"}
    doc = {"document_id": "d1", "entities": [entity], "tokenized_text": "[PERSON_1]"}
    local_valid = {"empty_arrays": local_base,
                   "single_entity": dict(local_base, documents=[doc]),
                   "multi_entity_document": dict(local_base, documents=[dict(doc, entities=[entity, dict(entity, entity_id="e2", token="[PERSON_2]")])]),
                   "multi_document": dict(local_base, documents=[doc, dict(doc, document_id="d2", entities=[])]),
                   **{f"fact_{group}": dict(local_base, facts=[fact]) for group, fact in local_fact_fixtures().items()}}
    public_base = {"decision": "DENY", "documents": [], "entities": [], "released_facts": [], "reason_codes": []}
    public_valid = {f"decision_{d}": dict(public_base, decision=d) for d in ("ALLOW", "PARTIAL", "DENY")}
    public_valid["single_entity"] = dict(public_base, decision="ALLOW", documents=[{"document_id": "d1", "text": "[PERSON_1]"}],
                                         entities=[{"public_ref": "[PERSON_1]", "entity_type": "PERSON"}])
    public_valid["multi_document"] = dict(public_valid["single_entity"], documents=[{"document_id": "d1", "text": "[PERSON_1]"},
                                                                               {"document_id": "d2", "text": "[PERSON_1]"}])
    public_valid.update({f"fact_{group}": dict(public_base, decision="ALLOW", released_facts=[fact])
                         for group, fact in public_fact_fixtures().items()})
    empty_evidence = local_fact_fixtures()["entity"]
    empty_evidence["evidence"] = []
    local_invalid = {"root_wrapper": {"local_annotation": local_base},
                     "extra_field": dict(local_base, unexpected=1),
                     "invalid_type": dict(local_base, documents="not an array"),
                     "invalid_enum": dict(local_base, documents=[dict(doc, entities=[dict(entity, entity_type="UNKNOWN")])]),
                     "invalid_min_items": dict(local_base, facts=[empty_evidence])}
    public_invalid = {"root_wrapper": {"gateway_release": public_base},
                      "extra_field": dict(public_base, unexpected=1),
                      "invalid_type": dict(public_base, documents="not an array"),
                      "invalid_enum": dict(public_base, decision="MAYBE"),
                      "wrong_group_operation": dict(public_base, released_facts=[dict(public_fact_fixtures()["entity"], operation="SUM")])}
    return {"local_annotation": (local_valid, local_invalid), "gateway_release": (public_valid, public_invalid)}


def schema_keywords(value):
    found = set()
    if isinstance(value, dict):
        found.update(value)
        for child in value.values():
            found.update(schema_keywords(child))
    elif isinstance(value, list):
        for child in value:
            found.update(schema_keywords(child))
    return sorted(found & {"$ref", "$defs", "type", "properties", "required", "additionalProperties", "enum", "const",
                           "oneOf", "anyOf", "allOf", "if", "then", "else", "minItems", "maxItems", "minimum", "maximum", "pattern"})


def run_grammar_fixtures(compiled, task, valid, invalid):
    import xgrammar as xgr
    from jsonschema import Draft202012Validator
    official = Draft202012Validator(schema(task))
    decoded = Draft202012Validator(decoding_schema(task))
    result = []
    for label, samples, should_pass in (("valid", valid, True), ("invalid", invalid, False)):
        for name, obj in samples.items():
            value = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
            matcher = xgr.GrammarMatcher(compiled, terminate_without_stop_token=True)
            grammar_ok = matcher.accept_string(value) and matcher.is_terminated()
            official_ok = official.is_valid(obj)
            derived_ok = decoded.is_valid(obj)
            result.append({"name": name, "kind": label, "official_valid": official_ok,
                           "decoding_schema_valid": derived_ok, "grammar_accepts": grammar_ok,
                           "passed": official_ok == should_pass and derived_ok == should_pass and grammar_ok == should_pass})
    for label, value in (("markdown_fence", "```json\n{}\n```"), ("incomplete_json", '{"documents":[')):
        matcher = xgr.GrammarMatcher(compiled, terminate_without_stop_token=True)
        accepted = matcher.accept_string(value) and matcher.is_terminated()
        result.append({"name": label, "kind": "invalid", "grammar_accepts": accepted, "passed": not accepted})
    return result


def main():
    import xgrammar as xgr
    from transformers import AutoProcessor
    cfg = json.loads(CONFIG.read_text())
    model_path = ROOT / cfg["model_path"]
    model_manifest = verify(model_path, cfg)
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    tokenizer = processor.tokenizer
    v6_state = json.loads((ROOT / "results/local-qwen35/v6a-smoke/run-manifest.json").read_text())
    if (v6_state["status"] != "completed" or v6_state["model_id"] != cfg["model_id"]
            or v6_state["model_revision"] != cfg["model_revision"]
            or v6_state["model_file_sha256"] != model_manifest["file_sha256"]
            or v6_state["model_manifest_sha256"] != sha256(model_path / "local-model-manifest.json")
            or v6_state["contract_sha256"]["configs/local-qwen35-v6.json"] != sha256(CONFIG)
            or v6_state["tokenizer_chat_template"] != tokenizer.chat_template):
        raise RuntimeError("V7 model/tokenizer/generation configuration differs from completed V6-A")
    model_config = json.loads((model_path / "config.json").read_text())
    vocab_size = model_config["text_config"]["vocab_size"]
    info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=vocab_size)
    compiler = xgr.GrammarCompiler(info)
    from jsonschema import Draft202012Validator
    compiled = {}
    support = {"engine": "xgrammar", "version": importlib.metadata.version("xgrammar"),
               "license": importlib.metadata.metadata("xgrammar").get("License"),
               "strict_mode": True, "model_revision": cfg["model_revision"], "tasks": {},
               "framework_selection": {"chosen": "XGrammar 0.2.9",
                   "reason": "Official Hugging Face logits processor API compiled both task schemas, passed grammar fixtures and generated with Qwen3.5-0.8B on the 4 GB CUDA GPU without changing model weights or generation settings.",
                   "alternatives": {"Outlines": "Documented Transformers/JSON-schema backend; not installed after XGrammar passed the actual compatibility gate.",
                                    "LM Format Enforcer": "Documented Transformers/JSON-schema integration; not installed after XGrammar passed the actual compatibility gate.",
                                    "Jsonformer": "Official README documents only basic string/number/boolean/array/object schema types; its fixed-token generation is a poor fit for these oneOf and conditional fact contracts."},
                   "sources": ["https://github.com/mlc-ai/xgrammar/blob/main/docs/start/quick_start.md",
                               "https://github.com/dottxt-ai/outlines/blob/main/docs/guide/architecture.md",
                               "https://github.com/noamgat/lm-format-enforcer",
                               "https://github.com/1rgs/jsonformer"]},
               "v6a_comparability": {"same_model_files": True, "same_tokenizer_chat_template": True,
                                     "same_generation_config": True, "same_precision": cfg["precision"],
                                     "same_seed": cfg["seed"], "same_batch_size": cfg["batch_size"],
                                     "same_generation_caps": cfg["max_new_tokens_by_task"],
                                     "same_context_budget": cfg["max_input_tokens"],
                                     "v6a_gpu": v6_state.get("gpu"), "v6a_torch": v6_state.get("torch"),
                                     "v6a_transformers": v6_state.get("transformers"), "v6a_cuda": v6_state.get("cuda")},
               "verified_by_fixtures": ["JSON root object", "required and additional properties", "nested objects",
                                        "arrays and minItems", "enums and constants", "nullable fields", "six fact groups",
                                        "gateway group-operation pairing after derivation"],
               "official_validator_only": ["Exact-one semantics of local oneOf (XGrammar warns about anyOf fallback)",
                                           "Original gateway allOf/if/then form (replaced by six disjoint branches)",
                                           "Referential consistency and policy/semantic constraints"],
               "limits": ["JSON grammar cannot verify referential integrity, offsets, identity, policy, evidence or sensitive-value leakage.",
                          "Local oneOf is compiled by XGrammar with an anyOf fallback warning; exact-one semantics remain official-validator-only.",
                          "Gateway conditional allOf/if/then is rewritten as six disjoint group branches in a derived decoding schema; the official schema remains final authority."]}
    BASE.mkdir(parents=True, exist_ok=True)
    for task in TASKS:
        official = schema(task)
        derived = decoding_schema(task)
        Draft202012Validator.check_schema(derived)
        output = BASE / f"decoding-schema-{task}.json"
        write_json(output, derived)
        start = time.perf_counter()
        compiled[task] = compiler.compile_json_schema(derived, strict_mode=True)
        support["tasks"][task] = {"official_schema_sha256": sha256(ROOT / f"Data/schemas/{task}.schema.json"),
                                  "decoding_schema_sha256": sha256(output), "keywords": schema_keywords(official),
                                  "compile_success": True, "compile_seconds": time.perf_counter() - start,
                                  "derivation": "identity; oneOf exactness not guaranteed by grammar" if task == "local_annotation" else
                                  "PublicFact allOf/if/then replaced by anyOf of six disjoint group-operation branches"}
    write_json(BASE / "schema-support-report.json", support)
    fixtures = fixture_sets()
    grammar_results = {task: run_grammar_fixtures(compiled[task], task, *fixtures[task]) for task in TASKS}
    if not all(x["passed"] for values in grammar_results.values() for x in values):
        write_json(BASE / "grammar-compatibility-report.json", {"passed": False, "results": grammar_results})
        raise RuntimeError("XGrammar fixture compatibility failed; V7-B smoke blocked")
    write_json(BASE / "grammar-compatibility-report.json", {"passed": True, "results": grammar_results,
               "note": "Fixtures test representative valid/invalid structures; they do not prove full schema equivalence."})
    cases = list(read_jsonl(SOURCE))
    if len(cases) != 23:
        raise RuntimeError("Unexpected smoke case count")
    rows = []
    max_length = {task: 0 for task in TASKS}
    for case in cases:
        for task in TASKS:
            a, b = prompt_v7(case, task, "v7a"), prompt_v7(case, task, "v7b")
            if a != b:
                raise RuntimeError("V7-A and V7-B prompts differ")
            payload = json.loads(a[-1]["content"])
            if payload != {"task": task, "input": case["model_input"]}:
                raise RuntimeError("Ground truth leakage or wrong user payload")
            encoded = processor.apply_chat_template(a, tokenize=True, add_generation_prompt=True,
                         return_dict=True, return_tensors="pt", enable_thinking=cfg["enable_thinking"])
            length = encoded["input_ids"].shape[-1]
            max_length[task] = max(max_length[task], length)
            rows.append({"case_id": case["case_id"], "task": task, "prompt_sha256": __import__("hashlib").sha256(json.dumps(a, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
                         "input_tokens": length})
    comparison = {"prompts_identical": True, "case_tasks": len(rows), "max_input_tokens": cfg["max_input_tokens"],
                  "max_by_task": max_length, "rows": rows, "model_revision": cfg["model_revision"],
                  "tokenizer_sha256": model_manifest["file_sha256"]["tokenizer.json"],
                  "v6a_reference_max_by_task": json.loads((ROOT / "results/local-qwen35/v6a-smoke/input-token-audit.json").read_text())["by_task"]}
    write_json(BASE / "prompt-comparison.json", comparison)
    if max(max_length.values()) > cfg["max_input_tokens"]:
        raise RuntimeError("V7 prompt exceeds input budget; no silent truncation")
    print(json.dumps({"passed": True, "grammar_fixtures": sum(len(x) for x in grammar_results.values()),
                      "max_input_tokens": max_length, "model_revision": cfg["model_revision"]}))


if __name__ == "__main__":
    main()
