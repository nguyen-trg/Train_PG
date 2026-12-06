import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from full_qwen35_baseline import expected_keys, merge, shard_rows, validate_inputs
from privacy_gateway.core import read_jsonl, sha256
from privacy_gateway.prompt_v6 import prompt_v6


def test_full_inputs_are_v6a_isolated_and_sharded_by_case():
    cases = list(read_jsonl(ROOT / "benchmarks/v1/benchmark.jsonl"))[:3]
    rows = [{"case_id": case["case_id"], "task": task, "messages": prompt_v6(case, task, "v6a")}
            for case in cases for task in ("local_annotation", "gateway_release")]
    validate_inputs(rows, cases)
    assert [len(shard_rows(rows, i, 2)) for i in range(2)] == [4, 2]
    assert [(r["case_id"], r["task"]) for r in shard_rows(rows, 1, 2)] == expected_keys(cases)[2:4]
    broken = json.loads(json.dumps(rows))
    broken[0]["messages"][-1]["content"] = json.dumps({"task": broken[0]["task"], "input": {},
                                                        "private_ground_truth": {}})
    with pytest.raises(RuntimeError, match="Ground truth isolation"):
        validate_inputs(broken, cases)
    with pytest.raises(RuntimeError, match="incomplete"):
        validate_inputs(rows[:-1], cases)


def test_merge_requires_complete_hash_matching_shards(tmp_path, monkeypatch):
    import full_qwen35_baseline as runner
    cases = [{"case_id": f"c{i}"} for i in range(617)]
    inputs = [{"case_id": c["case_id"], "task": task} for c in cases
              for task in ("local_annotation", "gateway_release")]
    freeze = {"shard_count": 2}
    (tmp_path / "freeze-manifest.json").write_text("{}")
    monkeypatch.setattr(runner, "assert_frozen", lambda run: (freeze, {}, cases, inputs))
    for index in range(2):
        folder = tmp_path / "shards" / f"s{index:02d}"
        folder.mkdir(parents=True)
        raw = folder / "raw-predictions.jsonl"
        rows = [{**r, "raw_output": "{}"} for r in shard_rows(inputs, index, 2)]
        raw.write_text("".join(json.dumps(row) + "\n" for row in rows))
        (folder / "state.json").write_text(json.dumps({"status": "completed", "predictions": len(rows),
            "raw_sha256": sha256(raw), "freeze_sha256": sha256(tmp_path / "freeze-manifest.json")}))
    bad = tmp_path / "shards/s00/raw-predictions.jsonl"
    original = bad.read_text()
    bad.write_text(original.replace('"raw_output": "{}"', '"raw_output": "bad"', 1))
    with pytest.raises(RuntimeError, match="incomplete or modified"):
        merge(tmp_path)
    bad.write_text(original)
    merge(tmp_path)
    merged = list(read_jsonl(tmp_path / "raw-predictions.jsonl"))
    assert len(merged) == 1234
    assert [(r["case_id"], r["task"]) for r in merged] == expected_keys(cases)
    with pytest.raises(FileExistsError, match="refusing overwrite"):
        merge(tmp_path)
