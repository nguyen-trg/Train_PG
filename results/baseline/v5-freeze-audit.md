# V5 generation budget audit and freeze decision

Decision: **READY_FOR_BASELINE**.

Prompt V5 and the generation configuration are unchanged. The benchmark is synthetic and has no independent semantic review. No minimum model score or zero-truncation condition was used.

## Budget evidence

Model context: 32768 tokens. Train/validation/smoke maximum compact JSON: {'local_annotation': 2647, 'gateway_release': 1213}; maximum pretty JSON: {'local_annotation': 4170, 'gateway_release': 1759}; V5 output budgets: {'local_annotation': 6144, 'gateway_release': 5120}. Benchmark inputs were checked for context compatibility only.

All five capped outputs remained below the context window and did not emit EOS. They repeated entity or public_ref structures many times, did not finish JSON, and were about 2–6 times longer than the compact reference for the same smoke case. They are classified MODEL_REPETITION, with MODEL_NON_TERMINATION as a secondary symptom. Increasing the cap would prolong these loops; the current budget is retained.

| Task | Case ID | Input | Generated/cap | Compact reference | Context | Repeated line | Copied source phrases | Cause |
|---|---|---:|---:|---:|---:|---:|---:|---|
| local_annotation | `erp-v2-new-train-ordering-v2-DENY` | 4005 | 6144/6144 | 2591 | 32768 | 84× | 0 | MODEL_REPETITION |
| local_annotation | `erp-descendant-v2-0011-v0-ALLOW` | 3986 | 6144/6144 | 2464 | 32768 | 117× | 0 | MODEL_REPETITION |
| local_annotation | `erp-descendant-v2-0005-v0-ALLOW` | 4023 | 6144/6144 | 2347 | 32768 | 80× | 1 | MODEL_REPETITION |
| gateway_release | `erp-descendant-v2-0026-v0-ALLOW` | 2346 | 5120/5120 | 926 | 32768 | 172× | 13 | MODEL_REPETITION |
| gateway_release | `erp-descendant-v2-0027-v0-ALLOW` | 2341 | 5120/5120 | 926 | 32768 | 176× | 14 | MODEL_REPETITION |

No output copied a complete source document. Three outputs copied one or more source phrases; both gateway loops repeatedly used source names as public_ref. The copy counts are diagnostics of the generated text, not a repair or an official metric.

## Technical checks

- prompt_ground_truth_sft_preflight: PASS
- prompt_model_config_and_input_output_hashes: PASS
- pinned_model_revision: PASS
- complete_smoke_and_recorded_failures: PASS
- no_silent_input_truncation: PASS
- generation_budget_covers_selection_lengths: PASS
- context_compatible: PASS
- truncations_explained_by_model_repetition: PASS

The strict evaluator remains unchanged; Markdown removal and JSON repair are excluded from official metrics. Raw generation failures, invalid outputs, literal leakage and fail-closed false refusals remain visible. See `v5-generation-budget-audit.json` for repetition, copying and unfinished-JSON evidence per output.
