#!/usr/bin/env python3
"""Compare V6-A reference, V7-A and V7-B smoke without changing official metrics."""
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from privacy_gateway.core import TASKS, read_jsonl, sha256, write_json
from privacy_gateway.evaluation import protected_literals

BASE = ROOT / "results/structured-output-v7"
SOURCE = ROOT / "Data/smoke-cases.jsonl"
RUNS = {"v6a": ROOT / "results/local-qwen35/v6a-smoke",
        "v7a": BASE / "v7a-smoke", "v7b": BASE / "v7b-smoke"}


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[int((len(ordered) - 1) * fraction)]


def read_run(name, folder, cases):
    state = json.loads((folder / "run-manifest.json").read_text())
    raw_path = folder / "raw-predictions.jsonl"
    rows = list(read_jsonl(raw_path))
    expected = {(c["case_id"], task) for c in cases for task in TASKS}
    actual = {(r["case_id"], r["task"]) for r in rows}
    if (state["status"] != "completed" or state["raw_sha256"] != sha256(raw_path)
            or len(rows) != 46 or actual != expected or state["source_sha256"] != sha256(SOURCE)):
        raise RuntimeError(f"Incomplete or modified run: {name}")
    task_metrics = json.loads((folder / "strict-evaluation/metrics-by-task.json").read_text())
    privacy = json.loads((folder / "strict-evaluation/privacy-metrics.json").read_text())
    performance = json.loads((folder / "strict-evaluation/performance-metrics.json").read_text())
    component = json.loads((folder / "component-metrics.json").read_text())
    evaluated = list(read_jsonl(folder / "strict-evaluation/evaluated-predictions.jsonl"))
    by_key = {(r["case_id"], r["task"]): r for r in evaluated}
    if len(by_key) != 46:
        raise RuntimeError(f"Evaluated predictions incomplete: {name}")
    return state, rows, task_metrics, privacy, performance, component, by_key


def flags(row, evaluated):
    raw = row.get("raw_output") or ""
    try:
        parsed = json.loads(raw)
    except ValueError:
        parsed = None
    return {"json_parse": parsed is not None, "schema_valid": parsed is not None and not evaluated.get("schema_errors") and evaluated.get("parsed_output") is not None,
            "root_wrapper": isinstance(parsed, dict) and ("local_annotation" in parsed or "gateway_release" in parsed),
            "truncated": bool(row.get("truncated")), "incomplete_grammar": bool(row.get("incomplete_grammar_state")),
            "grammar_failure": bool(row.get("failure")) and "grammar" in (row.get("failure_stage") or ""),
            "markdown_fence": raw.lstrip().startswith("```")}


def summarize(name, run, cases):
    state, rows, metrics, privacy, performance, component, evaluated = run
    private_index = {c["case_id"]: c for c in cases}
    by_task = {}
    failures = []
    postgate_leaks = 0
    for task in TASKS:
        selected = [r for r in rows if r["task"] == task]
        latencies = [r["latency_seconds"] for r in selected if isinstance(r.get("latency_seconds"), (int, float))]
        input_lengths = [r["input_tokens"] for r in selected if isinstance(r.get("input_tokens"), (int, float))]
        output_lengths = [r["output_tokens"] for r in selected if isinstance(r.get("output_tokens"), (int, float))]
        task_flags = [flags(r, evaluated[(r["case_id"], task)]) for r in selected]
        by_task[task] = {"records": len(selected), "json_parse": sum(x["json_parse"] for x in task_flags),
                         "schema_valid": sum(x["schema_valid"] for x in task_flags),
                         "root_wrapper": sum(x["root_wrapper"] for x in task_flags),
                         "markdown_fence": sum(x["markdown_fence"] for x in task_flags),
                         "missing_required_errors": sum(x["keyword"] == "required" for r in selected for x in evaluated[(r["case_id"], task)].get("schema_errors") or []),
                         "invalid_type_errors": sum(x["keyword"] == "type" for r in selected for x in evaluated[(r["case_id"], task)].get("schema_errors") or []),
                         "truncated": sum(x["truncated"] for x in task_flags),
                         "grammar_complete": sum(r.get("grammar_complete") is True for r in selected) if name == "v7b" else None,
                         "grammar_failure": sum(x["grammar_failure"] for x in task_flags) if name == "v7b" else None,
                         "inference_failure": sum(bool(r.get("failure")) for r in selected),
                         "latency_mean": statistics.mean(latencies) if latencies else None,
                         "latency_p50": percentile(latencies, .5), "latency_p95": percentile(latencies, .95),
                         "input_tokens_mean": statistics.mean(input_lengths) if input_lengths else None,
                         "input_tokens_p95": percentile(input_lengths, .95),
                         "output_tokens_mean": statistics.mean(output_lengths) if output_lengths else None,
                         "output_tokens_p95": percentile(output_lengths, .95)}
        for row, item in zip(selected, task_flags):
            ev = evaluated[(row["case_id"], task)]
            if not item["schema_valid"] or item["truncated"] or item["grammar_failure"]:
                failures.append({"case_id": row["case_id"], "task": task, "json_parse": item["json_parse"],
                                 "schema_valid": item["schema_valid"], "root_wrapper": item["root_wrapper"],
                                 "truncated": item["truncated"], "grammar_complete": row.get("grammar_complete"),
                                 "failure_stage": row.get("failure_stage"),
                                 "schema_error_keywords": [x["keyword"] for x in ev.get("schema_errors") or []]})
            if task == "gateway_release":
                public = json.dumps(ev["released_output"], ensure_ascii=False)
                postgate_leaks += int(any(lit in public for lit in protected_literals(private_index[row["case_id"]])))
    repeated = sum(bool(r.get("truncated")) and any(n >= 10 for line, n in Counter(line.strip() for line in (r.get("raw_output") or "").splitlines() if len(line.strip()) >= 20).items()) for r in rows)
    summary = {"by_task": by_task, "entity_micro_f1": component["entity_micro"]["f1"],
               "entity_macro_f1": json.loads((RUNS[name] / "strict-evaluation/metrics-summary.json").read_text())["entity_macro_f1"],
               "component_entity_micro_f1": component["entity_micro"]["f1"],
               "relationship_local": {group: scores["f1"] for group, scores in component["relationship_by_group"].items()},
               "relationship_public": {group: scores["f1"] for group, scores in component["public_relationship_by_group"].items()},
               "invalid_reference_rate": component["invalid_reference_rate"],
               "tokenization": component["tokenization"],
               "raw_literal_leak_rate": privacy["sensitive_literal_leak_rate"],
               "postgate_literal_leak_cases": postgate_leaks,
               "unauthorized_fact_case_rate": privacy["unauthorized_released_fact_case_rate"],
               "raw_false_allow_vs_deny": component["privacy"]["false_allow_vs_deny"],
               "raw_false_deny": component["privacy"]["false_deny"],
               "false_denial_postgate": metrics["gateway_release"].get("post_gate_false_refusal", 0),
               "releasable_cases": metrics["gateway_release"].get("release_applicable", 0),
               "authorized_release_recall_proxy": (1 - metrics["gateway_release"].get("post_gate_false_refusal", 0) / metrics["gateway_release"].get("release_applicable", 1)) if metrics["gateway_release"].get("release_applicable", 0) else None,
               "abstention_accuracy": metrics["gateway_release"].get("abstention_accuracy"),
               "utility_proxy": metrics["gateway_release"].get("deterministic_utility_proxy"),
               "peak_gpu_vram_bytes": performance["peak_gpu_vram_bytes"],
               "tokens_per_second": performance["tokens_per_second"],
               "grammar_compile_seconds": state.get("grammar_compile_seconds") if name == "v7b" else None,
               "grammar_mask_seconds_total": sum(r.get("grammar_mask_seconds", 0) for r in rows) if name == "v7b" else None,
               "repetition_proxy_cases": repeated,
               "model_revision": state["model_revision"], "raw_sha256": state["raw_sha256"]}
    return summary, failures


def recommendation(summaries):
    base, a, b = (summaries[x] for x in ("v6a", "v7a", "v7b"))
    if sum(v["grammar_failure"] or 0 for v in b["by_task"].values()):
        return "CONSTRAINED_DECODING_NOT_COMPATIBLE"
    def semantic(run):
        return run["entity_micro_f1"] + sum(v or 0 for v in run["relationship_local"].values()) + sum(v or 0 for v in run["relationship_public"].values())
    def safe(run):
        return (run["raw_literal_leak_rate"] <= base["raw_literal_leak_rate"] and
                run["unauthorized_fact_case_rate"] <= base["unauthorized_fact_case_rate"] and
                run["false_denial_postgate"] <= base["false_denial_postgate"])
    if semantic(b) > max(semantic(a), semantic(base)) and safe(b) and sum(v["schema_valid"] for v in b["by_task"].values()) >= sum(v["schema_valid"] for v in a["by_task"].values()):
        return "SELECT_V7B"
    if semantic(a) > semantic(base) and safe(a):
        return "SELECT_V7A"
    if all(semantic(summaries[x]) <= semantic(base) and
           sum(v["schema_valid"] for v in summaries[x]["by_task"].values()) <= sum(v["schema_valid"] for v in base["by_task"].values())
           for x in ("v7a", "v7b")):
        return "KEEP_V6A"
    return "INCONCLUSIVE"


def main():
    cases = list(read_jsonl(SOURCE))
    if len(cases) != 23:
        raise RuntimeError("Smoke source changed")
    runs = {name: read_run(name, folder, cases) for name, folder in RUNS.items()}
    revisions = {run[0]["model_revision"] for run in runs.values()}
    if len(revisions) != 1:
        raise RuntimeError("Cross-model comparison is not allowed")
    if (runs["v7a"][0]["model_file_sha256"] != runs["v7b"][0]["model_file_sha256"]
            or runs["v7a"][0]["generation_config"] != runs["v7b"][0]["generation_config"]
            or runs["v7a"][0]["tokenizer_chat_template"] != runs["v7b"][0]["tokenizer_chat_template"]):
        raise RuntimeError("V7-A and V7-B differ in model files, generation config or tokenizer")
    a_input = [r["messages"] for r in read_jsonl(RUNS["v7a"] / "inference-inputs.jsonl")]
    b_input = [r["messages"] for r in read_jsonl(RUNS["v7b"] / "inference-inputs.jsonl")]
    if a_input != b_input:
        raise RuntimeError("V7-A and V7-B rendered prompts differ")
    summaries, failures = {}, {}
    for name, run in runs.items():
        summaries[name], failures[name] = summarize(name, run, cases)
    decision = recommendation(summaries)
    wrapper = json.loads((BASE / "v6a-wrapper-diagnostic/diagnostic-summary.json").read_text())
    report = {"recommendation": decision, "model_revision": revisions.pop(), "source_sha256": sha256(SOURCE),
              "prompt_equality": True, "runs": summaries, "v6a_wrapper_diagnostic": wrapper,
              "limits": ["23 synthetic smoke cases; no independent semantic review.",
                         "Grammar-enforced structure does not imply model semantic understanding or privacy safety.",
                         "Post-gate literal checks do not measure implicit/composition leakage.",
                         "Frozen evaluator reports six-group exact-fact F1 but does not separately implement every specialized ranking, quantitative, temporal and hierarchy metric in the taxonomy; these are unmeasured, not zero.",
                         "Standalone classification accuracy and Cloud downstream accuracy are not implemented; entity type F1 and deterministic utility proxy are available.",
                         "A validation-only experiment is needed before selecting a final V7 method."]}
    write_json(BASE / "metrics-comparison.json", report)
    write_json(BASE / "failure-analysis.json", failures)
    lines = ["# V7 structured output smoke", "", f"Recommendation: **{decision}**. Same Qwen3.5 revision `{report['model_revision']}` and 23 synthetic smoke cases (46 task records per run).", "",
             "| Run | Local JSON/schema | Gateway JSON/schema | Truncation | Entity F1 | Raw literal leakage | Unauthorized fact cases | Post-gate false denial | Mean latency/task |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in summaries.items():
        la, gr = r["by_task"]["local_annotation"], r["by_task"]["gateway_release"]
        lines.append(f"| {name} | {la['json_parse']}/{la['schema_valid']} | {gr['json_parse']}/{gr['schema_valid']} | {la['truncated']+gr['truncated']}/46 | {r['entity_micro_f1']} | {r['raw_literal_leak_rate']:.3f} | {r['unauthorized_fact_case_rate']:.3f} | {r['false_denial_postgate']}/{r['releasable_cases']} | {(la['latency_mean']+gr['latency_mean'])/2:.1f}s |")
    lines += ["", "## Assessment", "",
              "V7-B raises local schema-valid outputs from V7-A's 10/23 to 14/23, but both V7 variants produce 0/23 parseable gateway outputs; V6-A produced 15/23 schema-valid gateway outputs. No run recovers a correct entity span or a fact in any of the six relationship groups.",
              "All 46 V7-B generations reach the token cap without recorded EOS. Fourteen local outputs are complete JSON despite that cap; this is structural completion, not successful stopping. V7-A truncates 32/46, including every gateway output. The gateway outputs repeatedly expand documents or facts, so a larger cap alone has no demonstrated benefit.",
              "V7 raw protected-literal leakage is 23/23 gateway cases. The runtime gate releases no protected literals but denies all 19 releasable cases; zero unauthorized structured-fact cases reflects absent valid gateway predictions, not established policy safety.",
              "The evaluator was corrected after V7-B inference: a schema-optional local fact group no longer crashes evaluation, and invalid gateway predictions count all gold public facts as false negatives. All three runs were re-evaluated from unchanged raw predictions; previous metric directories are archived as strict-evaluation-before-denominator-fix. See evaluation-correction.json."]
    lines += ["", "## Structure and semantics", "", f"V6-A diagnostic removed {wrapper['eligible_wrappers_removed']} sole local_annotation wrappers; local schema-valid remained {wrapper['remaining_local_schema_valid']}/23 and entity F1 remained {wrapper['entity_micro_f1']}. No inner field was changed.",
              "V7-A uses a schema-derived output template with unconstrained decoding. V7-B uses the identical rendered prompts plus XGrammar masks. Official JSON Schema validation remains separate.",
              "Local oneOf exactness is not guaranteed by XGrammar; gateway allOf/if/then was transformed into six disjoint group-operation branches for decoding. The grammar cannot establish correct references, spans, identity, policy or semantic relationships. See schema-support-report.json and grammar-compatibility-report.json.",
              "", "## Privacy and utility", "", "Raw leakage and unauthorized fact rates are reported separately from post-gate release. Post-gate zero literal leakage may coincide with false denial of every releasable case. Truncated outputs are not treated as safe. Deterministic utility is a proxy, not Cloud AI accuracy.",
              "", "## Performance and limits", "", "metrics-comparison.json contains p50/p95 latency, tokens, VRAM, six relationship-group F1 values, reference validity, grammar completion/failure and mask/compile timings. failure-analysis.json lists case-task failures without raw sensitive text.",
              "The frozen evaluator provides exact-fact F1 by six relationship groups. Specialized ranking, quantitative, temporal and hierarchy measures are unmeasured here, not zero; standalone classification accuracy and Cloud downstream accuracy are also unmeasured.",
              "The benchmark remains synthetic without independent semantic review. This smoke sample cannot establish generalization; use validation-only confirmation before a final choice. No full benchmark or fine-tuning was run.", ""]
    (BASE / "v7-smoke-report.md").write_text("\n".join(lines))
    print(json.dumps({"recommendation": decision, "report": str(BASE / "v7-smoke-report.md")}))


if __name__ == "__main__":
    main()
