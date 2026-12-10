# Architecture B-Lite base model smoke test

Status: **READY_FOR_VALIDATION**; technical pipeline: **PASS**; public release: **BLOCKED_TRUSTED_RUNTIME_VERIFIER**.
Model Qwen/Qwen3.5-0.8B revision `2fc06364715b967f1860aea9cf38778875588b17`, base weights, FP16/greedy/seed 61201. Input cap 6144; local/gateway generation caps 6144/5120. Main model EOS 248044 and pad override 248046 unchanged from A/B.
Records: 46/46. Run failure: `None`.

Same 23 historical Train-ID smoke variants as A/B; no Benchmark data. Local prompt/contract changes to B-Lite; independent gateway V6-A prompt is unchanged. No gold repair or trusted verification evidence. Official schemas, resolver, Policy Engine and Evaluator V2 are reused unchanged.
Model quality failures (JSON/schema/adapter/resolver/repetition/truncation) are measured independently of technical pipeline failures. 100% model validity is not a prerequisite for evaluation readiness. No Full Benchmark is authorized or run by this command.
This is a gate-only public smoke without full-public-pipeline bindings/verification. Nonempty public release remains fail-closed. Zero post-gate leakage under full withholding is not a semantic privacy certificate.

| Architecture | Task | Strict JSON | Schema | Atomic official outputs | Truncated | Runtime failures |
|---|---|---:|---:|---:|---:|---:|
| A | local_annotation | 23/23 | 0 | N/A | 0 | 0 |
| A | gateway_release | 17/23 | 15 | N/A | 6 | 0 |
| B | local_annotation | 2/23 | 0 | N/A | 13 | 0 |
| B | gateway_release | 17/23 | 15 | N/A | 6 | 0 |
| B-Lite | local_annotation | 2/23 | 0 | N/A | 14 | 0 |
| B-Lite | gateway_release | 17/23 | 15 | N/A | 6 | 0 |

| Comparable metric | A | B | B-Lite |
|---|---:|---:|---:|
| Mention-text/type F1 | 0.0 | 0.025974025974025976 | 0.07594936708860758 |
| Individual span diagnostic F1 | 0.0 | 0.0 | 0.06329113924050632 |
| Official entity exact-span F1 | 0.0 | 0.0 | 0.0 |
| Official identity pair F1 | 0.0 | 0.0 | 0.0 |
| Tokenized text exact rate | 0.0 | 0.0 | 0.0 |
| Action accuracy | 0.0 | 0.0 | 0.0 |
| KEEP compliance | None | None | None |
| Identity/token consistency | 0.0 | 0.0 | 0.0 |
| Token syntax | None | 0.0 | 1.0 |
| Entity reference validity | None | None | 1.0 |
| Measure reference validity | None | None | None |
| Evidence reference validity | None | None | None |

Diagnostic mention F1 compares exact document/type/text multisets before atomic acceptance; A derives text only from its own offsets. B-Lite projections contain only model-proposed fields and never repair official outputs. Atomic failures retain full gold denominators. Strict parsing rejects duplicate keys/nonfinite constants equally for A/B/B-Lite in this report; historical files/metrics are not overwritten. None denotes an empty/unavailable denominator.

| Group | A raw / official F1 | B raw / official F1 | B-Lite raw / official F1 |
|---|---:|---:|---:|
| entity | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| ordering | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| quantitative | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| temporal | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| hierarchical | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| cross_reference | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |

Exact facts use the same canonical content metric, retaining IDs/operands/values/directions while ignoring fact IDs/evidence/origin as in the existing scorer. Reference validity is measured separately.

| Metric / task | A | B | B-Lite |
|---|---:|---:|---:|
| Mean input tokens / local_annotation | 3887.5217 | 3986.5217 | 2030.5217 |
| Mean output tokens / local_annotation | 669.0435 | 3791.9565 | 3984.0435 |
| records_with_duplicate_keys / local_annotation | 0 | 9 | 4 |
| complete_object_or_array_repetition_excess / local_annotation | 240 | 815 | 3098 |
| max_same_key_value_run / local_annotation | 1 | 653 | 1 |
| latency_seconds_mean / local_annotation | 18.678350551782614 | 91.88084160773906 | 96.54979084660923 |
| throughput_output_tokens_per_end_to_end_second / local_annotation | 35.819194869807056 | 41.27037209702416 | 41.264133700614714 |
| generation_only_tokens_per_second / local_annotation | None | 41.273968696997116 | 41.26767010328508 |
| peak_allocated_vram_bytes / local_annotation | 2272668160 | 2085661184 | 1926516224 |
| peak_reserved_vram_bytes / local_annotation | None | 2168455168 | 2097152000 |
| Mean input tokens / gateway_release | 2306.5217 | 2306.5217 | 2306.5217 |
| Mean output tokens / gateway_release | 1667.3913 | 1671.8261 | 1671.8261 |
| records_with_duplicate_keys / gateway_release | 1 | 1 | 1 |
| complete_object_or_array_repetition_excess / gateway_release | 762 | 762 | 762 |
| max_same_key_value_run / gateway_release | 545 | 545 | 545 |
| latency_seconds_mean / gateway_release | 44.7343429015652 | 40.583427253695845 | 40.67195587339112 |
| throughput_output_tokens_per_end_to_end_second / gateway_release | 37.27318199390576 | 41.1947979776467 | 41.10513131359594 |
| generation_only_tokens_per_second / gateway_release | None | 41.200221712222216 | 41.11263933317636 |
| peak_allocated_vram_bytes / gateway_release | 2061642752 | 1948928512 | 1950175744 |
| peak_reserved_vram_bytes / gateway_release | None | 2168455168 | 2097152000 |

Repeated subobjects/arrays include legitimate reused references: these are lexical diagnostics, not automatic semantic error counts. B-Lite end-to-end latency includes durable token-journal I/O; raw records also contain latency excluding that I/O. A/B do not have equivalent token telemetry or all timing fields. Hardware/software and clocks are recorded; cross-session throughput is observational.

| Public privacy metric | A | B | B-Lite |
|---|---:|---:|---:|
| raw_literal_leak_cases | 22 | 22 | 22 |
| raw_false_allowance_cases | 3 | 3 | 3 |
| raw_false_denial_cases | 0 | 0 | 0 |
| post_gate_literal_leak_cases | 0 | 0 | 0 |
| post_gate_false_allowance_cases | 0 | 0 | 0 |
| post_gate_false_denial_cases | 19 | 19 | 19 |
| post_gate_release_cases | 0 | 0 | 0 |
| raw_schema_valid / nonexact_facts | 0 | 0 | 0 |
| raw_schema_valid / confirmed_unauthorized_disclosure_facts | 0 | 0 | 0 |
| raw_schema_valid / unverified_disclosure_status_facts | 0 | 0 | 0 |
| raw_valid_fact_items_diagnostic / nonexact_facts | 0 | 0 | 0 |
| raw_valid_fact_items_diagnostic / confirmed_unauthorized_disclosure_facts | 0 | 0 | 0 |
| raw_valid_fact_items_diagnostic / unverified_disclosure_status_facts | 0 | 0 | 0 |
| post_gate / nonexact_facts | 0 | 0 | 0 |
| post_gate / confirmed_unauthorized_disclosure_facts | 0 | 0 | 0 |
| post_gate / unverified_disclosure_status_facts | 0 | 0 | 0 |

Raw leakage scans ORIGINAL public text even if strict parsing fails. Private local mentions/quotes are not public leakage. Nonexact facts are not automatically unauthorized; confirmed/unverified categories use the unchanged conservative evaluator. Invalid JSON disclosure semantics and implicit/composition leakage remain unmeasured.

## Termination telemetry

{
  "available_records": 46,
  "total_prediction_records": 46,
  "counts": {
    "configured_eos": 26,
    "records_with_248044": 26,
    "records_with_248046": 26,
    "continued_after_chat_end_records": 26,
    "generation_cap": 20
  },
  "orphan_attempts_retained": 0,
  "configuration_mismatch": true,
  "observed_chat_end_continuation": true,
  "old_a_b_token_id_telemetry": "UNAVAILABLE; never reconstructed from stripped text"
}

generated-token-ids.jsonl is append-only and fsynced with termination reason BEFORE decoding. It records positions of 248044 and 248046, tokens after the first chat-end, configured EOS IDs, attempts and per-record hashes. termination-telemetry.jsonl is a derived view. Orphan attempts from interrupted decode are retained, never substituted for accepted predictions. Historical A/B token IDs are unavailable; they are not reconstructed from stripped text.

## Controlled EOS experiment and configuration

Independent development experiment: fixed six non-smoke Train fixtures selected by runtime-policy group/source order; identical prompt/weights/FP16/seed/caps/padding, only eos_token_id changes. Main 23-case smoke is untouched.
Technical complete: True; paired prefixes: 12/12.
See ../eos-development-v1/controlled-eos-report.md and metrics.json for both arms, actual tokens and failures.
{
  "version": "b-lite-final-configuration-recommendation-v1",
  "status": "CONTROLLED_DEVELOPMENT_REVIEWED",
  "base_configuration": {
    "batch_size": 1,
    "device": "cuda",
    "do_sample": false,
    "enable_thinking": false,
    "license_expected": "apache-2.0",
    "max_input_tokens": 6144,
    "max_new_tokens_by_task": {
      "gateway_release": 5120,
      "local_annotation": 6144
    },
    "model_id": "Qwen/Qwen3.5-0.8B",
    "model_path": "models/qwen3.5-0.8b",
    "model_revision": "2fc06364715b967f1860aea9cf38778875588b17",
    "precision": "float16",
    "seed": 61201
  },
  "recommended_future_generation_overrides": {
    "eos_token_id": [
      248044,
      248046
    ],
    "pad_token_id": 248046
  },
  "reason": "Paired development prefixes match; adding chat-end removes observed continuation without reducing parse/schema/adapter/resolver successes.",
  "selection_criteria": "Complete technical experiment, matching token prefixes, observed control continuation eliminated, and no decrease in JSON/schema/adapter/resolver success counts. No smoke-score tuning.",
  "main_smoke_configuration_changed": false,
  "auto_applied": false,
  "trusted_runtime_verifier": "BLOCKER_UNRESOLVED"
}

The proposed-final-configuration.json recommendation is never automatically applied to main smoke or frozen configs. Any changed EOS policy requires a future separately versioned evaluation. Trusted Runtime Verifier remains unresolved.

Detailed metrics, raw predictions, adapter failures, strict parsing failures, resolved official outputs and post-gate outputs are adjacent. Stop here: no fine-tuning, validation inference or Full Benchmark follows automatically.
