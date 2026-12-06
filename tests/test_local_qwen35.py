import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def module(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    imported = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(imported)
    return imported


def test_local_smoke_input_isolation_and_completeness(tmp_path):
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    runner = module("local_qwen35_smoke", "local_qwen35_smoke.py")
    from privacy_gateway.core import read_jsonl
    from privacy_gateway.prompt_v6 import prepare_v6
    for version in ("v6a", "v6b"):
        path = tmp_path / f"{version}.jsonl"
        prepare_v6(ROOT / "Data/smoke-cases.jsonl", path, version)
        rows = list(read_jsonl(path))
        assert len(rows) == 46
        assert len(runner.validate_input_rows(rows)) == 23
        for row in rows:
            assert '"private_ground_truth"' not in json.dumps(row)
            assert '"expected_model_output"' not in json.dumps(row)
        broken = json.loads(json.dumps(rows))
        broken[0]["messages"][-1]["content"] = json.dumps({"task": broken[0]["task"], "input": {}})
        with pytest.raises(RuntimeError, match="unexpected fields"):
            runner.validate_input_rows(broken)


def test_resume_rejects_wrong_prefix_and_changed_model(tmp_path):
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    runner = module("local_qwen35_smoke", "local_qwen35_smoke.py")
    downloader = module("download_qwen35", "download_qwen35.py")
    inputs = [{"case_id": "one", "task": "local_annotation"}, {"case_id": "one", "task": "gateway_release"}]
    path = tmp_path / "raw.jsonl"
    path.write_text(json.dumps({"case_id": "one", "task": "local_annotation"}) + "\n")
    assert len(runner.checked_prefix(path, inputs)) == 1
    path.write_text(json.dumps({"case_id": "one", "task": "gateway_release"}) + "\n")
    with pytest.raises(RuntimeError, match="valid prefix"):
        runner.checked_prefix(path, inputs)
    model = tmp_path / "model"
    model.mkdir()
    for name in downloader.REQUIRED + ("model.safetensors",):
        (model / name).write_bytes(b"test")
    hashes = downloader.files_and_hashes(model)
    cfg = {"model_id": "Qwen/Qwen3.5-0.8B", "model_revision": "test-revision", "license_expected": "apache-2.0"}
    (model / "local-model-manifest.json").write_text(json.dumps({"model_id": cfg["model_id"],
        "model_revision": cfg["model_revision"], "license": cfg["license_expected"], "file_sha256": hashes}))
    assert downloader.verify(model, cfg)["file_sha256"] == hashes
    (model / "model.safetensors").write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="do not match"):
        downloader.verify(model, cfg)
