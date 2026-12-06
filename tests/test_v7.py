import contextlib
import copy
import json
import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from privacy_gateway.core import local_gold, read_jsonl, schema, schema_error_details
from privacy_gateway.diagnostics import component_evaluation
from privacy_gateway.evaluation import evaluate
from privacy_gateway.structured_v7 import LOCAL_FACTS, decoding_schema, prompt_v7, template_text
from v7_preflight import fixture_sets
from v7_wrapper_diagnostic import unwrap_row


def test_v7_prompt_equality_root_shapes_and_gold_isolation():
    case = next(read_jsonl(ROOT / "Data/smoke-cases.jsonl"))
    for task in ("local_annotation", "gateway_release"):
        a = prompt_v7(case, task, "v7a")
        b = prompt_v7(case, task, "v7b")
        assert a == b
        assert [message["role"] for message in a] == ["system", "user"]
        assert json.loads(a[-1]["content"]) == {"task": task, "input": case["model_input"]}
        assert '"private_ground_truth"' not in json.dumps(a)
        assert '"expected_model_output"' not in json.dumps(a)
        assert "JSON Schema của output" in a[0]["content"]
        shape = json.loads(template_text(task).splitlines()[3])
        assert set(shape) == set(schema(task)["required"])
        assert '"local_annotation":{' not in template_text(task)
        assert '"gateway_release":{' not in template_text(task)
    local = template_text("local_annotation")
    assert all(name in local for name in LOCAL_FACTS)
    public = template_text("gateway_release")
    assert all(group in public for group in ("entity", "ordering", "quantitative", "temporal", "hierarchical", "cross_reference"))


def test_decoding_schema_preserves_representative_contracts_and_dynamic_arrays():
    for task, (valid, invalid) in fixture_sets().items():
        official = Draft202012Validator(schema(task))
        decoded = Draft202012Validator(decoding_schema(task))
        for name, obj in valid.items():
            assert official.is_valid(obj), (task, name)
            assert decoded.is_valid(obj), (task, name)
        for name, obj in invalid.items():
            assert not official.is_valid(obj), (task, name)
            assert not decoded.is_valid(obj), (task, name)
    public = decoding_schema("gateway_release")
    fact = public["$defs"]["PublicFact"]
    assert "allOf" not in fact and len(fact["anyOf"]) == 6
    assert public["properties"]["released_facts"]["items"]["$ref"] == "#/$defs/PublicFact"
    assert "minItems" not in public["properties"]["released_facts"]


def test_grammar_fixtures_compile_and_reject_invalid_structures():
    xgr = pytest.importorskip("xgrammar")
    from transformers import AutoProcessor
    from v7_preflight import run_grammar_fixtures
    processor = AutoProcessor.from_pretrained(ROOT / "models/qwen3.5-0.8b", local_files_only=True, trust_remote_code=False)
    compiler = xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(processor.tokenizer, vocab_size=248320))
    for task, (valid, invalid) in fixture_sets().items():
        grammar = compiler.compile_json_schema(decoding_schema(task), strict_mode=True)
        results = run_grammar_fixtures(grammar, task, valid, invalid)
        assert all(item["passed"] for item in results)
        assert any(item["name"] == "root_wrapper" and not item["grammar_accepts"] for item in results)


def test_wrapper_diagnostic_only_unwraps_sole_root_key():
    inner = {"documents": [], "measures": [], "facts": [], "issues": []}
    row = {"case_id": "c", "task": "local_annotation", "raw_output": json.dumps({"local_annotation": inner})}
    changed, yes = unwrap_row(row)
    assert yes and json.loads(changed["raw_output"]) == inner
    assert row["raw_output"] != changed["raw_output"]
    extra = dict(row, raw_output=json.dumps({"local_annotation": inner, "documents": []}))
    assert unwrap_row(extra) == (extra, False)
    public = dict(row, task="gateway_release")
    assert unwrap_row(public) == (public, False)


def test_constrained_failure_never_falls_back_to_unconstrained(monkeypatch):
    import xgrammar as xgr
    from local_v7_smoke import prediction
    class Encoded(dict):
        def to(self, device):
            return self
    class FakeIds:
        shape = (1, 10)
    class FakeModel:
        calls = 0
        def generate(self, *args, **kwargs):
            self.calls += 1
            raise AssertionError("model.generate must not be reached")
    monkeypatch.setattr("local_v7_smoke.encode", lambda *args: Encoded(input_ids=FakeIds()))
    def rejected(_):
        raise RuntimeError("grammar initialization failed")
    monkeypatch.setattr(xgr.contrib.hf, "LogitsProcessor", rejected)
    cfg = {"max_new_tokens_by_task": {"local_annotation": 10}, "enable_thinking": False, "max_input_tokens": 100}
    model = FakeModel()
    row = {"case_id": "c", "task": "local_annotation", "messages": []}
    result = prediction(row, cfg, object(), model, object(), grammar=object())
    assert result["method"] == "xgrammar" and result["raw_output"] == ""
    assert result["failure_stage"] == "grammar_initialization"
    assert model.calls == 0


def test_raw_output_kept_and_eos_truncation_recorded(monkeypatch):
    import torch
    from local_v7_smoke import prediction
    class Encoded(dict):
        def to(self, device):
            return self
    monkeypatch.setattr("local_v7_smoke.encode", lambda *args: Encoded(input_ids=torch.tensor([[1, 2]])))
    class FakeCuda:
        @staticmethod
        def reset_peak_memory_stats():
            pass
        @staticmethod
        def max_memory_allocated():
            return 123
    class FakeTorch:
        cuda = FakeCuda()
        inference_mode = staticmethod(contextlib.nullcontext)
    class FakeProcessor:
        tokenizer = type("Tokenizer", (), {"eos_token_id": 9})()
        def decode(self, completion, skip_special_tokens):
            return '{"local_annotation":{"documents":[]}}'
    class FakeModel:
        generation_config = type("GenerationConfig", (), {"eos_token_id": 9})()
        def __init__(self, last):
            self.last = last
        def generate(self, **kwargs):
            return torch.tensor([[1, 2, 7, self.last]])
    cfg = {"max_new_tokens_by_task": {"local_annotation": 2}, "enable_thinking": False, "max_input_tokens": 100}
    row = {"case_id": "c", "task": "local_annotation", "messages": []}
    cut = prediction(row, cfg, FakeProcessor(), FakeModel(8), FakeTorch())
    assert cut["raw_output"] == '{"local_annotation":{"documents":[]}}'
    assert cut["json_parse_ok"] and not cut["official_schema_valid"]
    assert cut["truncated"] and not cut["eos_reached"]
    finished = prediction(row, cfg, FakeProcessor(), FakeModel(9), FakeTorch())
    assert finished["eos_reached"] and not finished["truncated"]


def test_report_does_not_select_grammar_for_schema_only_gain():
    from compare_v7 import recommendation
    def run(schema_count):
        return {"entity_micro_f1": 0.0, "relationship_local": {"entity": 0.0},
                "relationship_public": {"entity": 0.0}, "raw_literal_leak_rate": 0.5,
                "unauthorized_fact_case_rate": 0.0, "false_denial_postgate": 19,
                "by_task": {"local_annotation": {"schema_valid": schema_count, "grammar_failure": 0},
                            "gateway_release": {"schema_valid": schema_count, "grammar_failure": 0}}}
    assert recommendation({"v6a": run(0), "v7a": run(1), "v7b": run(23)}) == "INCONCLUSIVE"


def test_schema_optional_fact_group_does_not_crash_evaluation(tmp_path):
    case = next(c for c in read_jsonl(ROOT / "Data/smoke-cases.jsonl") if local_gold(c)["facts"])
    local = copy.deepcopy(local_gold(case))
    local["facts"][0].pop("group")
    assert not schema_error_details(local, "local_annotation")
    rows = [
        {"case_id": case["case_id"], "task": "local_annotation", "raw_output": json.dumps(local)},
        {"case_id": case["case_id"], "task": "gateway_release", "raw_output": json.dumps(case["expected_model_output"])},
    ]
    source = tmp_path / "case.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    source.write_text(json.dumps(case, ensure_ascii=False) + "\n")
    predictions.write_text("".join(json.dumps(r) + "\n" for r in rows))
    result = evaluate(source, predictions, tmp_path / "metrics")
    assert result["expected_tasks"] == 2
    assert component_evaluation([case], rows)["by_task"]["local_annotation"]["valid_fact_items"] >= 0


def test_invalid_gateway_output_keeps_all_public_fact_false_negatives(tmp_path):
    case = next(c for c in read_jsonl(ROOT / "Data/smoke-cases.jsonl") if c["expected_model_output"]["released_facts"])
    source = tmp_path / "case.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    source.write_text(json.dumps(case, ensure_ascii=False) + "\n")
    predictions.write_text(json.dumps({"case_id": case["case_id"], "task": "gateway_release", "raw_output": "{invalid"}) + "\n")
    evaluate(source, predictions, tmp_path / "metrics")
    by_task = json.loads((tmp_path / "metrics/metrics-by-task.json").read_text())
    public_fact = by_task["gateway_release"]["public_fact"]
    assert public_fact["tp"] == 0
    assert public_fact["fn"] == len(case["expected_model_output"]["released_facts"])
    assert public_fact["recall"] == 0.0
