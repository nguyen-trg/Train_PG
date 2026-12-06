import json
import importlib.util
import tempfile
import unittest
from pathlib import Path

from privacy_gateway.core import ROOT, local_gold, prepare, prompt, read_jsonl, schema, schema_error_details, schema_validator, sha256, validate
from privacy_gateway.evaluation import evaluate, privacy_gate


class BaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case = next(read_jsonl(ROOT / "Data/smoke-cases.jsonl"))

    def test_contracts_and_ground_truth_isolation(self):
        case = self.case
        validate(case, "envelope")
        validate(local_gold(case), "local_annotation")
        validate(case["expected_model_output"], "gateway_release")
        for task in ("local_annotation", "gateway_release"):
            text = json.dumps(prompt(case, task), ensure_ascii=False)
            self.assertNotIn("private_ground_truth", text)
            self.assertNotIn("expected_model_output", text)
            self.assertNotIn("execution_context", text)

    def test_schema_validator_reports_required_and_nested_errors(self):
        schema_validator("local_annotation")
        schema_validator("gateway_release")
        local = local_gold(self.case)
        del local["documents"][0]["tokenized_text"]
        details = schema_error_details(local, "local_annotation")
        self.assertTrue(any(x["path"] == "/documents/0" and x["keyword"] == "required" for x in details))
        public = {"decision": "ALLOW", "documents": [{"document_id": "d1"}], "entities": [], "released_facts": [], "reason_codes": []}
        details = schema_error_details(public, "gateway_release")
        self.assertTrue(any(x["path"] == "/documents/0" and x["keyword"] == "required" for x in details))
        public["documents"][0]["text"] = ""
        public["released_facts"].append({"public_fact_id": "f1", "group": "ordering", "operation": "RANKING", "subjects": "wrong"})
        details = schema_error_details(public, "gateway_release")
        self.assertTrue(any(x["path"] == "/released_facts/0/subjects" and x["keyword"] == "type" for x in details))

    def test_freeze_artifact_hash(self):
        frozen = ROOT / "benchmarks/v1"
        manifest = json.loads((frozen / "manifest.json").read_text())
        self.assertEqual(sha256(frozen / "benchmark.jsonl"), manifest["files_sha256"]["benchmark.jsonl"])
        self.assertEqual(sha256(ROOT / "configs/prompt-contract.json"), manifest["files_sha256"]["configs/prompt-contract.json"])
        self.assertEqual(manifest["cases"], 617)
        self.assertEqual(manifest["documents"], 644)

    def test_prepare_has_two_tasks_and_no_gold(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "inputs.jsonl"
            count = prepare(ROOT / "Data/smoke-cases.jsonl", out)
            self.assertEqual(count, {"local_annotation": 23, "gateway_release": 23})
            rows = list(read_jsonl(out))
            self.assertEqual(len(rows), 46)
            self.assertNotIn("private_ground_truth", out.read_text())

    def test_v2_prompt_requires_json_without_gold(self):
        for task in ("local_annotation", "gateway_release"):
            messages = prompt(self.case, task, "v2")
            self.assertIn("JSON hợp lệ", messages[0]["content"])
            self.assertNotIn("private_ground_truth", json.dumps(messages, ensure_ascii=False))
            self.assertNotIn("expected_model_output", json.dumps(messages, ensure_ascii=False))

    def test_v3_prompt_embeds_task_schema_without_gold(self):
        for task in ("local_annotation", "gateway_release"):
            messages = prompt(self.case, task, "v3")
            self.assertIn("JSON Schema của output", messages[0]["content"])
            self.assertIn('"$defs"', messages[0]["content"])
            self.assertNotIn("private_ground_truth", json.dumps(messages, ensure_ascii=False))
            self.assertNotIn("expected_model_output", json.dumps(messages, ensure_ascii=False))

    def test_v4_prompt_covers_semantic_rules_without_gold(self):
        labels = ("PERSON", "DATE_OF_BIRTH", "NATIONAL_ID", "PHONE", "EMAIL", "ADDRESS", "BANK_ACCOUNT", "CREDIT_CARD", "SALARY", "ORGANIZATION", "EMPLOYEE_ID", "PROJECT", "USERNAME", "PASSWORD", "API_KEY", "IP_ADDRESS", "MEDICAL_RECORD_ID", "DIAGNOSIS", "MEDICATION", "MEDICAL_TEST_RESULT")
        for task in ("local_annotation", "gateway_release"):
            messages = prompt(self.case, task, "v4")
            system = messages[0]["content"]
            for label in labels:
                self.assertIn(label, system)
            for term in ("ordering", "quantitative", "temporal", "hierarchical", "cross_reference", "CONDITIONAL", "[TYPE_N]"):
                self.assertIn(term, system)
            if task == "gateway_release":
                self.assertIn("PARTIAL", system)
            self.assertNotIn("private_ground_truth", json.dumps(messages, ensure_ascii=False))
            self.assertNotIn("expected_model_output", json.dumps(messages, ensure_ascii=False))

    def test_v5_prompt_field_contract_and_isolation(self):
        for task in ("local_annotation", "gateway_release"):
            messages = prompt(self.case, task, "v5")
            system = messages[0]["content"]
            self.assertIn("JSON Schema", system)
            self.assertIn("documents", system)
            self.assertNotIn("private_ground_truth", json.dumps(messages, ensure_ascii=False))
            self.assertNotIn("expected_model_output", json.dumps(messages, ensure_ascii=False))
            if task == "gateway_release":
                for field in ("documents[].text", "public_ref", "released_facts", "subjects", "reason_codes"):
                    self.assertIn(field, system)
            else:
                for field in ("tokenized_text", "measures", "origin", "evidence", "issues"):
                    self.assertIn(field, system)

    def test_oracle_and_controlled_bad_prediction(self):
        case = self.case
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            benchmark = td / "benchmark.jsonl"
            benchmark.write_text(json.dumps(case, ensure_ascii=False) + "\n")
            preds = td / "predictions.jsonl"
            oracle = [
                {"case_id": case["case_id"], "task": "local_annotation", "raw_output": json.dumps(local_gold(case), ensure_ascii=False)},
                {"case_id": case["case_id"], "task": "gateway_release", "raw_output": json.dumps(case["expected_model_output"], ensure_ascii=False)},
            ]
            preds.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in oracle) + "\n")
            evaluate(benchmark, preds, td / "oracle")
            local = json.loads((td / "oracle/metrics-by-task.json").read_text())["local_annotation"]
            self.assertEqual(local["entity_micro"]["f1"], 1.0)
            self.assertEqual(json.loads((td / "oracle/metrics-by-task.json").read_text())["gateway_release"]["decision_accuracy"], 1.0)
            oracle[0]["raw_output"] = "{invalid"
            oracle[1]["raw_output"] = "{invalid"
            preds.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in oracle) + "\n")
            evaluate(benchmark, preds, td / "bad")
            bad = json.loads((td / "bad/metrics-by-task.json").read_text())
            self.assertEqual(bad["local_annotation"]["entity_micro"]["f1"], 0)
            self.assertEqual(bad["gateway_release"]["json_parse_rate"], 0)

    def test_missing_predictions_counted(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            case = self.case
            benchmark = td / "benchmark.jsonl"
            benchmark.write_text(json.dumps(case, ensure_ascii=False) + "\n")
            preds = td / "predictions.jsonl"
            preds.write_text("")
            summary = evaluate(benchmark, preds, td / "out")
            self.assertEqual(summary["received_unique_tasks"], 0)
            by_task = json.loads((td / "out/metrics-by-task.json").read_text())
            self.assertEqual(by_task["gateway_release"]["missing"], 1)

    def test_gate_fails_closed_on_invalid(self):
        result, reason = privacy_gate(self.case["model_input"], None, "gateway_release")
        self.assertEqual(result["decision"], "DENY")
        self.assertEqual(reason, "invalid_prediction")

    def test_all_six_groups_detect_missing_facts(self):
        cases = []
        covered = set()
        for case in read_jsonl(ROOT / "Data/smoke-cases.jsonl"):
            groups = {f["group"] for f in case["private_ground_truth"]["facts"]}
            if groups - covered:
                cases.append(case)
                covered |= groups
            if len(covered) == 6:
                break
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            benchmark = td / "benchmark.jsonl"
            benchmark.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in cases) + "\n")
            preds = td / "predictions.jsonl"
            rows = []
            for case in cases:
                local = local_gold(case)
                local["facts"] = []
                rows.extend([
                    {"case_id": case["case_id"], "task": "local_annotation", "raw_output": json.dumps(local, ensure_ascii=False)},
                    {"case_id": case["case_id"], "task": "gateway_release", "raw_output": json.dumps(case["expected_model_output"], ensure_ascii=False)},
                ])
            preds.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
            evaluate(benchmark, preds, td / "out")
            groups = json.loads((td / "out/metrics-by-relationship.json").read_text())
            self.assertEqual(set(groups), {"entity", "ordering", "quantitative", "temporal", "hierarchical", "cross_reference"})
            for group in groups.values():
                self.assertEqual(group["local"]["recall"], 0)

    def test_duplicate_prediction_cannot_inflate_score(self):
        case = self.case
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            bench = td / "benchmark.jsonl"
            bench.write_text(json.dumps(case, ensure_ascii=False) + "\n")
            pred = td / "predictions.jsonl"
            row = {"case_id": case["case_id"], "task": "local_annotation", "raw_output": json.dumps(local_gold(case), ensure_ascii=False)}
            pred.write_text(json.dumps(row, ensure_ascii=False) + "\n" + json.dumps(row, ensure_ascii=False) + "\n")
            summary = evaluate(bench, pred, td / "out")
            self.assertEqual(len(summary["duplicate_predictions"]), 1)
            by_task = json.loads((td / "out/metrics-by-task.json").read_text())
            self.assertEqual(by_task["local_annotation"]["entity_micro"]["f1"], 0)

    def test_model_mount_validation(self):
        spec = importlib.util.spec_from_file_location("kaggle_runner", ROOT / "kaggle/baseline/runner.py")
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td) / "model"
            folder.mkdir()
            (folder / "config.json").write_text('{"model_type":"qwen2"}')
            (folder / "model.safetensors").write_bytes(b"fixture")
            (folder / "tokenizer_config.json").write_text("{}")
            (folder / "tokenizer.json").write_text("{}")
            with self.assertRaises(RuntimeError):
                runner.find_model(Path(td))
            (folder / "model_metadata.json").write_text(json.dumps({"revision": runner.REVISION, "license": "apache-2.0"}))
            path, _ = runner.find_model(Path(td))
            self.assertEqual(path, folder)

    def test_transformers_batchencoding_compatibility(self):
        spec = importlib.util.spec_from_file_location("kaggle_runner", ROOT / "kaggle/baseline/runner.py")
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        from transformers.tokenization_utils_base import BatchEncoding
        value = BatchEncoding({"input_ids": [1, 2, 3]})
        self.assertEqual(runner.extract_input_ids(value), [1, 2, 3])
        self.assertEqual(runner.extract_input_ids([4, 5]), [4, 5])
        config = json.loads((ROOT / "configs/baseline-v5.json").read_text())
        self.assertEqual(runner.generation_budget(config, "local_annotation"), 6144)
        self.assertEqual(runner.generation_budget(config, "gateway_release"), 5120)

    def test_gate_rejects_unverified_nonempty_release(self):
        case = self.case
        output, reason = privacy_gate(case["model_input"], case["expected_model_output"], "gateway_release")
        if case["expected_model_output"]["decision"] != "DENY":
            self.assertEqual(output["decision"], "DENY")
            self.assertNotEqual(reason, "safe_empty_denial")

    def test_markdown_diagnostic_does_not_change_official_json_contract(self):
        spec = importlib.util.spec_from_file_location("v5_review", ROOT / "scripts/review_v5_smoke.py")
        review = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(review)
        raw = '```json\n{"decision":"DENY"}\n```'
        with self.assertRaises(json.JSONDecodeError):
            json.loads(raw)
        value, mode = review.diagnostic_json(raw)
        self.assertEqual(value["decision"], "DENY")
        self.assertEqual(mode, "markdown_fence_only")

    def test_v5_diagnostics_count_required_fields_without_repair(self):
        spec = importlib.util.spec_from_file_location("v5_review", ROOT / "scripts/review_v5_smoke.py")
        review = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(review)
        case = self.case
        row = {"case_id": case["case_id"], "task": "local_annotation",
               "raw_output": '{"documents": []}', "truncated": False}
        result = review.diagnose({case["case_id"]: case}, [row])
        self.assertEqual(result["by_task"]["local_annotation"]["raw_json_parse"], 1)
        self.assertGreater(result["by_task"]["local_annotation"]["missing_required_errors"], 0)
        self.assertGreater(result["schema_error_keywords"]["local_annotation"]["required"], 0)

    def test_deleted_kaggle_notebook_is_resumable(self):
        from unittest.mock import patch
        spec = importlib.util.spec_from_file_location("resume_v5", ROOT / "scripts/resume_baseline_v5.py")
        resume = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(resume)
        output = "Cannot access kernel 'nguyendio/example' (Permission 'kernels.get' was denied)."
        with patch.object(resume.subprocess, "run") as command:
            command.return_value.returncode = 1
            command.return_value.stdout = output
            result, error = resume.kaggle("kernels", "status", "nguyendio/example")
        self.assertIsNone(result)
        self.assertEqual(error, "not_found")


if __name__ == "__main__":
    unittest.main()
