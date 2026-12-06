import json
import importlib.util
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from privacy_gateway.core import local_gold, prompt, read_jsonl, schema_error_details
from privacy_gateway.prompt_v6 import prompt_v6
from privacy_gateway.diagnostics import component_evaluation, normalize_json, parse_normalized
from select_v6_examples import build


def smoke_case():
    return next(read_jsonl(ROOT / "Data/smoke-cases.jsonl"))


def test_v6_prompt_selection_task_isolation_and_order():
    case = smoke_case()
    for task in ("local_annotation", "gateway_release"):
        a = prompt_v6(case, task, "v6a")
        b = prompt_v6(case, task, "v6b")
        assert [m["role"] for m in a] == ["system", "user"]
        assert [m["role"] for m in b] == ["system", "user", "assistant", "user", "assistant", "user"]
        assert a[0] == b[0]
        assert a[-1] == b[-1]
        assert json.loads(a[-1]["content"]) == {"task": task, "input": case["model_input"]}
        assert prompt_v6(case, task, "v6b") == b
        assert '"private_ground_truth"' not in a[-1]["content"]
        assert '"expected_model_output"' not in b[-1]["content"]
        assert "JSON Schema của output" in a[0]["content"]
        if task == "local_annotation":
            assert "Bước 10" in a[0]["content"]
            assert "decision=ALLOW" not in a[0]["content"]
        else:
            assert "Bước 9" in a[0]["content"]
            assert "released_facts[].subjects" in a[0]["content"]


def test_v6_examples_are_fixed_train_only_and_schema_valid():
    saved = json.loads((ROOT / "configs/few-shot-examples-v6.json").read_text())
    assert saved == build()
    for task, examples in saved["examples"].items():
        assert len(examples) == 2
        for example in examples:
            assert example["source_split"] == "train"
            assert example["sft_file"].startswith("Data/sft/train/")
            assert json.loads(example["user"])["task"] == task
            assert not schema_error_details(json.loads(example["assistant"]), task)


def test_v6_budget_and_generation_config_match_v5():
    budget = json.loads((ROOT / "results/prompt-ablation/prompt-budget.json").read_text())
    for version in ("v6a", "v6b"):
        for task in ("local_annotation", "gateway_release"):
            assert budget["prompt_version"][version][task]["count"] == 23
            assert budget["prompt_version"][version][task]["max"] <= 6144
        cfg = json.loads((ROOT / f"configs/baseline-{version}.json").read_text())
        old = json.loads((ROOT / "configs/baseline-v5.json").read_text())
        assert {k: v for k, v in cfg.items() if k != "prompt_version"} == {k: v for k, v in old.items() if k != "prompt_version"}


def test_normalization_only_removes_enclosing_fence():
    raw = '  ```json\n{"documents": []}\n```  '
    text, removed = normalize_json(raw)
    assert removed and text == '{"documents": []}'
    assert parse_normalized(raw)[0] == {"documents": []}
    assert normalize_json('prefix ' + raw)[1] is False
    assert parse_normalized('```json\n{"documents":,}\n```')[0] is None


def test_component_oracle_and_invalid_denominators():
    case = smoke_case()
    oracle = [
        {"case_id": case["case_id"], "task": "local_annotation", "raw_output": '```json\n' + json.dumps(local_gold(case), ensure_ascii=False) + '\n```'},
        {"case_id": case["case_id"], "task": "gateway_release", "raw_output": json.dumps(case["expected_model_output"], ensure_ascii=False)},
    ]
    result = component_evaluation([case], oracle)
    assert result["entity_micro"]["f1"] == 1.0
    assert result["by_task"]["local_annotation"]["normalized_schema_valid"] == 1
    assert result["by_task"]["gateway_release"]["normalized_schema_valid"] == 1
    for group in result["public_relationship_by_group"].values():
        if group["tp"] + group["fn"]:
            assert group["f1"] == 1.0
    oracle[0]["raw_output"] = '{"documents":[{"document_id":"d1","entities":[{"entity_type":"PERSON"}]}]}'
    broken = component_evaluation([case], oracle)
    assert broken["entity_micro"]["tp"] == 0
    assert broken["entity_micro"]["fn"] > 0
    assert broken["by_task"]["local_annotation"]["invalid_entity"] == 1


def test_component_rejects_dangling_fact_reference():
    case = smoke_case()
    local = local_gold(case)
    assert local["facts"] and "subject" in local["facts"][0]
    local["facts"][0]["subject"]["entity_id"] = "missing_entity"
    rows = [
        {"case_id": case["case_id"], "task": "local_annotation", "raw_output": json.dumps(local, ensure_ascii=False)},
        {"case_id": case["case_id"], "task": "gateway_release", "raw_output": json.dumps(case["expected_model_output"], ensure_ascii=False)},
    ]
    result = component_evaluation([case], rows)
    assert result["invalid_reference_rate"]["local_annotation"]["numerator"] >= 1
    assert result["relationship_by_group"]["entity"]["fn"] >= 1


def test_kaggle_zero_exit_quota_rejection_is_not_success():
    spec = importlib.util.spec_from_file_location("resume_v6", ROOT / "scripts/resume_v6_ablation.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with patch.object(module.subprocess, "run") as command:
        command.return_value.returncode = 0
        command.return_value.stdout = "Kernel push error: Maximum weekly GPU quota of 30.00 hours reached."
        output, error = module.kaggle("kernels", "push", "-p", "package")
    assert output is None
    assert error == "weekly_gpu_quota_exhausted"
