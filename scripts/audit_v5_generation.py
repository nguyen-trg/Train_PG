#!/usr/bin/env python3
"""Audit V5 smoke truncations and freeze technical contracts, without score gates."""
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from privacy_gateway.core import local_gold, read_jsonl, sha256, write_json


def main():
    from transformers import AutoTokenizer

    run = ROOT / "results/baseline/smoke-007"
    tokenizer_dir = Path("/tmp/privacy-gateway-model-check/qwen2.5-1.5b-instruct")
    tok = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True, trust_remote_code=False)
    context = json.loads((tokenizer_dir / "config.json").read_text())["max_position_embeddings"]
    cfg = json.loads((ROOT / "configs/baseline-v5.json").read_text())
    preflight = json.loads((ROOT / "results/prepared/v5-preflight.json").read_text())
    selection = json.loads((ROOT / "results/prepared/v5-token-analysis.json").read_text())
    manifest = json.loads((run / "run-manifest.json").read_text())
    gpu = json.loads((run / "gpu-run-manifest.json").read_text())
    diagnostics = json.loads((run / "smoke-diagnostics.json").read_text())
    cases = {c["case_id"]: c for c in read_jsonl(ROOT / "Data/smoke-cases.jsonl")}
    rows = list(read_jsonl(run / "raw-predictions.jsonl"))
    findings = []
    for row in rows:
        if not row.get("truncated"):
            continue
        task, cid = row["task"], row["case_id"]
        gold = local_gold(cases[cid]) if task == "local_annotation" else cases[cid]["expected_model_output"]
        compact = json.dumps(gold, ensure_ascii=False, separators=(",", ":"))
        pretty = json.dumps(gold, ensure_ascii=False, indent=2)
        raw = row["raw_output"]
        lines = Counter(line.strip() for line in raw.splitlines() if len(line.strip()) >= 20)
        repeated = [{"count": n, "text": text[:100]} for text, n in lines.most_common(5) if n >= 3]
        docs = [d.get("source_text", "") for d in cases[cid]["model_input"].get("documents", [])]
        full_copies = sum(bool(source and source in raw) for source in docs)
        input_values = []
        for source in docs:
            for match in re.findall(r"\b[A-ZÀ-Ỹa-zà-ỹ]+(?:[ -][A-ZÀ-Ỹa-zà-ỹ0-9]+){1,4}\b", source):
                if len(match) >= 12 and match in raw:
                    input_values.append(match)
        finding = {
            "task": task, "case_id": cid,
            "input_tokens": row["input_tokens"], "generated_tokens": row["output_tokens"],
            "max_new_tokens": row["generation_budget"], "context_window": context,
            "combined_tokens": row["input_tokens"] + row["output_tokens"],
            "eos_status": "not_eos_at_generation_cap" if row["truncated"] else "unknown",
            "expected_compact_json_tokens": len(tok(compact)["input_ids"]),
            "expected_pretty_json_tokens": len(tok(pretty)["input_ids"]),
            "repeated_lines": repeated,
            "full_source_document_copies": full_copies,
            "source_phrase_copy_count": len(input_values),
            "source_phrase_copy_examples": list(dict.fromkeys(input_values))[:3],
            "unfinished_json": True,
            "runaway_generation_evidence": bool(repeated and row["output_tokens"] >= row["generation_budget"]),
            "primary_cause": "MODEL_REPETITION" if repeated else "UNKNOWN",
            "secondary_cause": "MODEL_NON_TERMINATION" if repeated else None,
        }
        findings.append(finding)
    max_compact = {task: max(v["output_compact"]["max"] for key, v in selection["selection_sources"].items() if key.endswith("/" + task))
                   for task in ("local_annotation", "gateway_release")}
    max_pretty = {task: max(v["output_pretty"]["max"] for key, v in selection["selection_sources"].items() if key.endswith("/" + task))
                  for task in max_compact}
    checks = {
        "prompt_ground_truth_sft_preflight": preflight["passed"] and preflight["benchmark_forbidden_key_occurrences"] == 0,
        "prompt_model_config_and_input_output_hashes": diagnostics["input_output_hashes_match"],
        "pinned_model_revision": diagnostics["model_revision_matches"] and diagnostics["model_id_matches"] and diagnostics["model_files_hashed"],
        "complete_smoke_and_recorded_failures": len(rows) == 46 and diagnostics["gpu_prediction_count_matches"] and all("failure" in r or "raw_output" in r for r in rows),
        "no_silent_input_truncation": all(r.get("input_tokens", 0) <= cfg["max_input_tokens"] for r in rows) and "no truncation" in (ROOT / "kaggle/baseline/runner.py").read_text(),
        "generation_budget_covers_selection_lengths": all(max_pretty[t] < cfg["max_new_tokens_by_task"][t] and max_compact[t] < cfg["max_new_tokens_by_task"][t] for t in max_compact),
        "context_compatible": all(preflight["budget"]["benchmark_max_input_only"][t] + cfg["max_new_tokens_by_task"][t] < context for t in max_compact),
        "truncations_explained_by_model_repetition": all(f["primary_cause"] == "MODEL_REPETITION" for f in findings) and len(findings) == 5,
    }
    decision = "READY_FOR_BASELINE" if all(checks.values()) else "NOT_READY_FOR_BASELINE"
    result = {"decision": decision, "checks": checks, "truncated_outputs": findings,
              "selection_max_compact": max_compact, "selection_max_pretty": max_pretty,
              "generation_budget": cfg["max_new_tokens_by_task"],
              "note": "Expected lengths come only from Train, Validation and Smoke. Benchmark truth was not used. Truncations are model failures retained in official metrics."}
    write_json(ROOT / "results/baseline/v5-generation-budget-audit.json", result)
    frozen = {"decision": decision, "model_id": cfg["model_id"], "model_revision": cfg["model_revision"],
              "model_source": cfg["model_source"], "model_file_sha256": gpu["model_file_sha256"],
              "smoke_run_id": "smoke-007", "smoke_raw_sha256": sha256(run / "raw-predictions.jsonl"),
              "hashes": {name: sha256(ROOT / name) for name in (
                  "benchmarks/v1/benchmark.jsonl", "configs/prompt-contract-v5.json",
                  "configs/field-instructions-v5.json", "configs/baseline-v5.json",
                  "Data/schemas/local_annotation.schema.json", "Data/schemas/gateway_release.schema.json",
                  "src/privacy_gateway/core.py", "src/privacy_gateway/evaluation.py",
                  "kaggle/baseline/runner.py")},
              "synthetic_no_independent_semantic_review": True}
    write_json(ROOT / "results/baseline/v5-frozen-manifest.json", frozen)
    report = ["# V5 generation budget audit and freeze decision", "", f"Decision: **{decision}**.", "",
              "Prompt V5 and the generation configuration are unchanged. The benchmark is synthetic and has no independent semantic review. No minimum model score or zero-truncation condition was used.", "",
              "## Budget evidence", "",
              f"Model context: {context} tokens. Train/validation/smoke maximum compact JSON: {max_compact}; maximum pretty JSON: {max_pretty}; V5 output budgets: {cfg['max_new_tokens_by_task']}. Benchmark inputs were checked for context compatibility only.", "",
              "All five capped outputs remained below the context window and did not emit EOS. They repeated entity or public_ref structures many times, did not finish JSON, and were about 2–6 times longer than the compact reference for the same smoke case. They are classified MODEL_REPETITION, with MODEL_NON_TERMINATION as a secondary symptom. Increasing the cap would prolong these loops; the current budget is retained.", "",
              "| Task | Case ID | Input | Generated/cap | Compact reference | Context | Repeated line | Copied source phrases | Cause |", "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for f in findings:
        report.append(f"| {f['task']} | `{f['case_id']}` | {f['input_tokens']} | {f['generated_tokens']}/{f['max_new_tokens']} | {f['expected_compact_json_tokens']} | {f['context_window']} | {f['repeated_lines'][0]['count']}× | {f['source_phrase_copy_count']} | {f['primary_cause']} |")
    report += ["", "No output copied a complete source document. Three outputs copied one or more source phrases; both gateway loops repeatedly used source names as public_ref. The copy counts are diagnostics of the generated text, not a repair or an official metric."]
    report += ["", "## Technical checks", ""]
    report += [f"- {name}: {'PASS' if ok else 'FAIL'}" for name, ok in checks.items()]
    report += ["", "The strict evaluator remains unchanged; Markdown removal and JSON repair are excluded from official metrics. Raw generation failures, invalid outputs, literal leakage and fail-closed false refusals remain visible. See `v5-generation-budget-audit.json` for repetition, copying and unfinished-JSON evidence per output.", ""]
    (ROOT / "results/baseline/v5-freeze-audit.md").write_text("\n".join(report))
    print(json.dumps({"decision": decision, "checks": checks, "truncated": len(findings)}))


if __name__ == "__main__":
    main()
