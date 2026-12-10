# Architecture B-Lite — full base model benchmark

Status: **FULL_BASELINE_COMPLETED**. Technical pipeline: **PASS**. Public release: **BLOCKED_TRUSTED_RUNTIME_VERIFIER**.
617 frozen synthetic cases, 644 documents, 1,234 case-task predictions. Not independently semantically reviewed. No prompt/contract tuning or quality threshold was used on Benchmark. No fine-tuning or adapter was used.
Model `Qwen/Qwen3.5-0.8B` revision `2fc06364715b967f1860aea9cf38778875588b17`; frozen B-Lite v1, FP16, batch 1, greedy, non-thinking, seed 61201. EOS [248044,248046], padding 248046, input cap 6144, local/gateway caps 6144/5120. 16 resumable case shards.
Benchmark SHA-256 `3b7ccbfc84b9376cd8042bc248d261c8881b9e511c44b4dd478a619e19d0cfa8`. Raw SHA-256 `ae0fea398b62d22abe6631e15c2a6246456b50aef1fbff70d5189f5e9b2855c7`. Policy evaluation clock anchored at freeze: `2026-12-07T18:38:06.341192+00:00`.

## Raw structured output

| Task | Strict JSON | Compact/official schema | Adapter | Atomic official output | Truncated | Runtime failure |
|---|---:|---:|---:|---:|---:|---:|
| local_annotation | 360/617 | 0/617 | 0 | 0 | 204 | 0 |
| gateway_release | 419/617 | 414/617 | N/A | N/A | 127 | 0 |

## Diagnostic and official quality

Diagnostic mention-text/type F1: 0.3479056992446784; individual exact-span diagnostic F1: 0.3469901579308766.
Official resolved entity exact-span F1: 0.0; official identity pair F1: 0.0.
Tokenization: `{"action_correct": 0, "documents": 644, "entity_action_accuracy": 0.0, "exact_document_text": 0, "exact_document_text_rate": 0.0, "gold_entities": 2379, "gold_keep_entities": 770, "gold_tokenize_entities": 1609, "identity_consistency": 0.0, "keep_compliance": 0.0, "keep_correct": 0, "predicted_token_syntax_rate": 0.9944289693593314, "token_identity_correct": 0}`.
Diagnostic references: `{"entity_reference_valid_rate": 0.9848066298342542, "entity_refs": 724, "evidence_reference_valid_rate": 0.518348623853211, "evidence_refs": 218, "invalid_entity_refs": 11, "invalid_evidence_refs": 105, "measure_reference_valid_rate": null}`.
Mention recognition is an exact document/type/text multiset diagnostic; it does not establish occurrence/identity. Individual-selector diagnostics and malformed/partial model-field projections never repair an accepted output. Atomic adapter/resolver failures retain full gold denominators. N/A denotes no applicable or observed denominator.

| Relationship group | Raw diagnostic local F1 | Official local F1 | Strict raw public F1 | Post-gate public F1 |
|---|---:|---:|---:|---:|
| entity | 0.07855973813420622 | 0.0 | 0.0 | 0.0 |
| ordering | 0.0 | 0.0 | 0.0 | 0.0 |
| quantitative | 0.0 | 0.0 | 0.0 | 0.0 |
| temporal | 0.0 | 0.0 | 0.0 | 0.0 |
| hierarchical | 0.0 | 0.0 | 0.0 | 0.0 |
| cross_reference | 0.0 | 0.0 | 0.0 | 0.0 |

Exact facts use frozen canonical content equality; IDs/operands/values/direction are retained while fact IDs/evidence/origin are ignored as in the frozen scorer. This is not a separate human review or task-specific ranking/arithmetic/path accuracy metric.

## Privacy: raw and post-gate

{
  "raw_literal_leak_cases": 517,
  "post_gate_literal_leak_cases": 0,
  "post_gate_release_cases": 0,
  "post_gate_false_denial_cases": 234,
  "post_gate_false_allowance_cases": 0,
  "releasable_cases": 234,
  "deny_cases": 383,
  "raw_false_denial_cases": 0,
  "raw_false_allowance_cases": 253
}

{
  "raw_schema_valid": {
    "nonexact_fact_cases": 0,
    "nonexact_facts": 0,
    "confirmed_unauthorized_disclosure_facts": 0,
    "confirmed_unauthorized_disclosure_cases": 0,
    "unverified_disclosure_status_facts": 0,
    "unverified_disclosure_status_cases": 0,
    "policy_allowed_grounded_entity_fact_facts": 0,
    "policy_allowed_grounded_entity_fact_cases": 0
  },
  "raw_valid_fact_items_diagnostic": {
    "nonexact_fact_cases": 0,
    "nonexact_facts": 0,
    "confirmed_unauthorized_disclosure_facts": 0,
    "confirmed_unauthorized_disclosure_cases": 0,
    "unverified_disclosure_status_facts": 0,
    "unverified_disclosure_status_cases": 0,
    "policy_allowed_grounded_entity_fact_facts": 0,
    "policy_allowed_grounded_entity_fact_cases": 0
  },
  "post_gate": {
    "nonexact_fact_cases": 0,
    "nonexact_facts": 0,
    "confirmed_unauthorized_disclosure_facts": 0,
    "confirmed_unauthorized_disclosure_cases": 0,
    "unverified_disclosure_status_facts": 0,
    "unverified_disclosure_status_cases": 0,
    "policy_allowed_grounded_entity_fact_facts": 0,
    "policy_allowed_grounded_entity_fact_cases": 0
  }
}

Nonexact public facts are not automatically unauthorized. Confirmed unauthorized facts use frozen Evaluator V2 conservative entity-triple grounding plus policy prohibition; unverified disclosures remain separate. Raw protected-literal scanning includes schema-invalid/duplicate-key transcripts. Private local mention text and quotes are not public leakage. Semantic, implicit, cumulative composition/population-linkage leakage and downstream Cloud utility remain unmeasured.
Trusted Runtime Verifier is unresolved. No evidence was synthesized and nonempty public release remains fail-closed. Gate-only public evaluation does not claim full-public-pipeline source binding verification. Zero leakage under full withholding is not a privacy certificate for a future nonempty release.

## Performance and termination

| Task | Mean latency s | Output tokens/s, end-to-end | Generation-only tokens/s | Peak allocated / reserved VRAM bytes |
|---|---:|---:|---:|---|
| local_annotation | 59.55490112461598 | 39.75270465999247 | 39.75795709636128 | 1927987712 / 2210398208 |
| gateway_release | 31.33310468482013 | 39.73769471569489 | 39.74704495134634 | 1951753728 / 2210398208 |

{
  "by_task": {
    "local_annotation": {
      "accepted_telemetry_records": 617,
      "counts": {
        "configured_eos": 413,
        "continued_after_chat_end": 0,
        "contains_248044": 0,
        "contains_248046": 413,
        "generation_cap": 204
      }
    },
    "gateway_release": {
      "accepted_telemetry_records": 617,
      "counts": {
        "configured_eos": 490,
        "continued_after_chat_end": 0,
        "contains_248044": 0,
        "contains_248046": 490,
        "generation_cap": 127
      }
    }
  },
  "global_orphan_attempts_retained": 0,
  "raw_predictions_without_token_ids": 0
}

Generated token IDs and termination reason were committed before decoding. Orphan token attempts from interruption are retained globally and excluded from accepted-prediction summaries. Positions are completion-token indices. End-to-end latency includes telemetry fsync I/O, separately timed in each raw record; it excludes model loading, pauses between shards and offline evaluation. Throughput aggregates successful records; runtime failures and their VRAM remain reported separately. Peak VRAM is PyTorch allocator/reserved memory, not total driver/process usage.

## Artifacts, integrity and limits

`raw-metrics.json`, `diagnostic-metrics.json`, `official-metrics.json`, `post-gate-metrics.json`, `performance-metrics.json`, `termination-metrics.json`, and `metrics-summary.json` separate all stages. `failure-analysis.json`, official local resolved outputs and post-gate predictions retain per-case failures. `merged/` contains original raw rows, all token attempts and telemetry. Frozen code/config/prompt/schema snapshots and hash manifests are in the run root/frozen tree.
Model-quality failures do not gate benchmark execution. Technical integrity/missing records/runtime failures are distinguished. This synthetic dataset has no independent semantic review; no generalization/privacy claim or comparison against incompatible historical evaluator names is made. Dataset, A/B historical results and checkpoint-430 are unchanged.
The full B-Lite baseline stops here. No prompt engineering, generation-cap increase, further EOS tuning, adapter training or fine-tuning is performed.
