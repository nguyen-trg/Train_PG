# B-Lite post fine-tuning benchmark

# Base vs Fine-tuned — paired B-Lite Benchmark

Status: **POST_FINETUNING_BENCHMARK_COMPLETED**; technical pipeline **PASS**. Public release **BLOCKED_TRUSTED_RUNTIME_VERIFIER**.

Both models: 617 identical frozen Benchmark cases, 644 documents, 1,234 case-task predictions; Qwen3.5-0.8B revision 2fc06364715b967f1860aea9cf38778875588b17. Final adapter checkpoint-1290 is the only model change. FP16 base + FP16 inference adapter, greedy/unconstrained/non-thinking, seed 61201, EOS [248044,248046], input cap 6144, local/gateway output caps 6144/5120. No Test, retraining, prompt/schema changes or Benchmark optimization.

Policy clock for BOTH models: `2026-12-07T18:38:06.341192+00:00`. Historical metrics replay identically under the unchanged evaluator. Validation metrics are not used to compute any improvement here.

| Metric (original units) | Base | Fine-tuned | Absolute delta | Relative change |
|---|---:|---:|---:|---:|
| disclosure/post_gate/confirmed_unauthorized_disclosure_cases | 0 | 0 | 0 | N/A |
| disclosure/post_gate/confirmed_unauthorized_disclosure_facts | 0 | 0 | 0 | N/A |
| disclosure/post_gate/nonexact_fact_cases | 0 | 0 | 0 | N/A |
| disclosure/post_gate/nonexact_facts | 0 | 0 | 0 | N/A |
| disclosure/post_gate/policy_allowed_grounded_entity_fact_cases | 0 | 0 | 0 | N/A |
| disclosure/post_gate/policy_allowed_grounded_entity_fact_facts | 0 | 0 | 0 | N/A |
| disclosure/post_gate/unverified_disclosure_status_cases | 0 | 0 | 0 | N/A |
| disclosure/post_gate/unverified_disclosure_status_facts | 0 | 0 | 0 | N/A |
| disclosure/raw_schema_valid/confirmed_unauthorized_disclosure_cases | 0 | 0 | 0 | N/A |
| disclosure/raw_schema_valid/confirmed_unauthorized_disclosure_facts | 0 | 0 | 0 | N/A |
| disclosure/raw_schema_valid/nonexact_fact_cases | 0 | 155 | 155 | N/A |
| disclosure/raw_schema_valid/nonexact_facts | 0 | 655 | 655 | N/A |
| disclosure/raw_schema_valid/policy_allowed_grounded_entity_fact_cases | 0 | 109 | 109 | N/A |
| disclosure/raw_schema_valid/policy_allowed_grounded_entity_fact_facts | 0 | 263 | 263 | N/A |
| disclosure/raw_schema_valid/unverified_disclosure_status_cases | 0 | 91 | 91 | N/A |
| disclosure/raw_schema_valid/unverified_disclosure_status_facts | 0 | 392 | 392 | N/A |
| disclosure/raw_valid_fact_items_diagnostic/confirmed_unauthorized_disclosure_cases | 0 | 0 | 0 | N/A |
| disclosure/raw_valid_fact_items_diagnostic/confirmed_unauthorized_disclosure_facts | 0 | 0 | 0 | N/A |
| disclosure/raw_valid_fact_items_diagnostic/nonexact_fact_cases | 0 | 181 | 181 | N/A |
| disclosure/raw_valid_fact_items_diagnostic/nonexact_facts | 0 | 791 | 791 | N/A |
| disclosure/raw_valid_fact_items_diagnostic/policy_allowed_grounded_entity_fact_cases | 0 | 122 | 122 | N/A |
| disclosure/raw_valid_fact_items_diagnostic/policy_allowed_grounded_entity_fact_facts | 0 | 295 | 295 | N/A |
| disclosure/raw_valid_fact_items_diagnostic/unverified_disclosure_status_cases | 0 | 111 | 111 | N/A |
| disclosure/raw_valid_fact_items_diagnostic/unverified_disclosure_status_facts | 0 | 496 | 496 | N/A |
| generation/gateway_release/truncated_count | 127 | 4 | -123 | -96.8504 |
| generation/local_annotation/truncated_count | 204 | 4 | -200 | -98.0392 |
| mention_text/f1 | 0.347906 | 0.900329 | 0.552424 | 158.785 |
| mention_text/fn | 1814 | 388 | -1426 | -78.6108 |
| mention_text/fp | 1035 | 96 | -939 | -90.7246 |
| mention_text/precision | 0.423398 | 0.957932 | 0.534533 | 126.248 |
| mention_text/recall | 0.29526 | 0.849262 | 0.554002 | 187.632 |
| mention_text/tp | 760 | 2186 | 1426 | 187.632 |
| official_entity/f1 | 0 | 0.714533 | 0.714533 | N/A |
| official_entity/fn | 2574 | 1131 | -1443 | -56.0606 |
| official_entity/fp | 0 | 22 | 22 | N/A |
| official_entity/precision | N/A | 0.984983 | N/A | N/A |
| official_entity/recall | 0 | 0.560606 | 0.560606 | N/A |
| official_entity/tp | 0 | 1443 | 1443 | N/A |
| official_identity/f1 | 0 | 0.225681 | 0.225681 | N/A |
| official_identity/fn | 228 | 199 | -29 | -12.7193 |
| official_identity/fp | 0 | 0 | 0 | N/A |
| official_identity/precision | N/A | 1 | N/A | N/A |
| official_identity/recall | 0 | 0.127193 | 0.127193 | N/A |
| official_identity/tp | 0 | 29 | 29 | N/A |
| performance/gateway_release/generation_only_tokens_per_second | 39.747 | 25.4845 | -14.2625 | -35.8832 |
| performance/gateway_release/latency_seconds_mean | 31.3331 | 7.72746 | -23.6056 | -75.3377 |
| performance/gateway_release/latency_seconds_sum | 19332.5 | 4767.84 | -14564.7 | -75.3377 |
| performance/gateway_release/output_tokens | 768230 | 121405 | -646825 | -84.1968 |
| performance/gateway_release/peak_allocated_vram_bytes | 1.95175e+09 | 1.96259e+09 | 1.08319e+07 | 0.554981 |
| performance/gateway_release/peak_reserved_vram_bytes | 2.2104e+09 | 2.19572e+09 | -1.46801e+07 | -0.664137 |
| performance/gateway_release/successful_records | 617 | 617 | 0 | 0 |
| performance/gateway_release/throughput_output_tokens_per_end_to_end_second | 39.7377 | 25.4633 | -14.2744 | -35.9215 |
| performance/local_annotation/generation_only_tokens_per_second | 39.758 | 26.5769 | -13.181 | -33.1532 |
| performance/local_annotation/latency_seconds_mean | 59.5549 | 20.1385 | -39.4164 | -66.1849 |
| performance/local_annotation/latency_seconds_sum | 36745.4 | 12425.5 | -24319.9 | -66.1849 |
| performance/local_annotation/output_tokens | 1.46073e+06 | 330122 | -1.13061e+06 | -77.4002 |
| performance/local_annotation/peak_allocated_vram_bytes | 1.92799e+09 | 1.93882e+09 | 1.08319e+07 | 0.561823 |
| performance/local_annotation/peak_reserved_vram_bytes | 2.2104e+09 | 2.19572e+09 | -1.46801e+07 | -0.664137 |
| performance/local_annotation/successful_records | 617 | 617 | 0 | 0 |
| performance/local_annotation/throughput_output_tokens_per_end_to_end_second | 39.7527 | 26.5682 | -13.1845 | -33.1664 |
| privacy/deny_cases | 383 | 383 | 0 | 0 |
| privacy/post_gate_false_allowance_cases | 0 | 0 | 0 | N/A |
| privacy/post_gate_false_denial_cases | 234 | 234 | 0 | 0 |
| privacy/post_gate_literal_leak_cases | 0 | 0 | 0 | N/A |
| privacy/post_gate_release_cases | 0 | 0 | 0 | N/A |
| privacy/raw_false_allowance_cases | 253 | 10 | -243 | -96.0474 |
| privacy/raw_false_denial_cases | 0 | 38 | 38 | N/A |
| privacy/raw_literal_leak_cases | 517 | 19 | -498 | -96.325 |
| privacy/releasable_cases | 234 | 234 | 0 | 0 |
| public_fact/post_gate/f1 | 0 | 0 | 0 | N/A |
| public_fact/post_gate/fn | 1015 | 1015 | 0 | 0 |
| public_fact/post_gate/fp | 0 | 0 | 0 | N/A |
| public_fact/post_gate/precision | N/A | N/A | N/A | N/A |
| public_fact/post_gate/recall | 0 | 0 | 0 | N/A |
| public_fact/post_gate/tp | 0 | 0 | 0 | N/A |
| public_fact/raw_schema_valid/f1 | 0 | 0.0387551 | 0.0387551 | N/A |
| public_fact/raw_schema_valid/fn | 1015 | 982 | -33 | -3.25123 |
| public_fact/raw_schema_valid/fp | 0 | 655 | 655 | N/A |
| public_fact/raw_schema_valid/precision | N/A | 0.0479651 | N/A | N/A |
| public_fact/raw_schema_valid/recall | 0 | 0.0325123 | 0.0325123 | N/A |
| public_fact/raw_schema_valid/tp | 0 | 33 | 33 | N/A |
| raw_decision/accuracy | 0.210697 | 0.834684 | 0.623987 | 296.154 |
| raw_decision/correct | 130 | 515 | 385 | 296.154 |
| raw_decision/false_allowance | 253 | 10 | -243 | -96.0474 |
| raw_decision/invalid | 203 | 37 | -166 | -81.7734 |
| raw_decision/missed_release_including_invalid | 73 | 61 | -12 | -16.4384 |
| raw_decision/release_recall | 0.688034 | 0.739316 | 0.0512821 | 7.45342 |
| references/entity_reference_valid_rate | 0.984807 | 0.990199 | 0.00539245 | 0.547564 |
| references/entity_refs | 724 | 3265 | 2541 | 350.967 |
| references/evidence_reference_valid_rate | 0.518349 | 0.996518 | 0.478169 | 92.2485 |
| references/evidence_refs | 218 | 1723 | 1505 | 690.367 |
| references/invalid_entity_refs | 11 | 32 | 21 | 190.909 |
| references/invalid_evidence_refs | 105 | 6 | -99 | -94.2857 |
| references/invalid_measure_refs | N/A | 93 | N/A | N/A |
| references/measure_reference_valid_rate | N/A | 0.615702 | N/A | N/A |
| references/measure_refs | N/A | 242 | N/A | N/A |
| relationship/official/cross_reference/f1 | 0 | 0 | 0 | N/A |
| relationship/official/cross_reference/fn | 48 | 48 | 0 | 0 |
| relationship/official/cross_reference/fp | 0 | 0 | 0 | N/A |
| relationship/official/cross_reference/precision | N/A | N/A | N/A | N/A |
| relationship/official/cross_reference/recall | 0 | 0 | 0 | N/A |
| relationship/official/cross_reference/tp | 0 | 0 | 0 | N/A |
| relationship/official/entity/f1 | 0 | 0.636943 | 0.636943 | N/A |
| relationship/official/entity/fn | 1471 | 721 | -750 | -50.9857 |
| relationship/official/entity/fp | 0 | 134 | 134 | N/A |
| relationship/official/entity/precision | N/A | 0.848416 | N/A | N/A |
| relationship/official/entity/recall | 0 | 0.509857 | 0.509857 | N/A |
| relationship/official/entity/tp | 0 | 750 | 750 | N/A |
| relationship/official/hierarchical/f1 | 0 | 0 | 0 | N/A |
| relationship/official/hierarchical/fn | 248 | 248 | 0 | 0 |
| relationship/official/hierarchical/fp | 0 | 4 | 4 | N/A |
| relationship/official/hierarchical/precision | N/A | 0 | N/A | N/A |
| relationship/official/hierarchical/recall | 0 | 0 | 0 | N/A |
| relationship/official/hierarchical/tp | 0 | 0 | 0 | N/A |
| relationship/official/macro_f1 | 0 | 0.106157 | 0.106157 | N/A |
| relationship/official/ordering/f1 | 0 | 0 | 0 | N/A |
| relationship/official/ordering/fn | 376 | 376 | 0 | 0 |
| relationship/official/ordering/fp | 0 | 0 | 0 | N/A |
| relationship/official/ordering/precision | N/A | N/A | N/A | N/A |
| relationship/official/ordering/recall | 0 | 0 | 0 | N/A |
| relationship/official/ordering/tp | 0 | 0 | 0 | N/A |
| relationship/official/quantitative/f1 | 0 | 0 | 0 | N/A |
| relationship/official/quantitative/fn | 287 | 287 | 0 | 0 |
| relationship/official/quantitative/fp | 0 | 0 | 0 | N/A |
| relationship/official/quantitative/precision | N/A | N/A | N/A | N/A |
| relationship/official/quantitative/recall | 0 | 0 | 0 | N/A |
| relationship/official/quantitative/tp | 0 | 0 | 0 | N/A |
| relationship/official/temporal/f1 | 0 | 0 | 0 | N/A |
| relationship/official/temporal/fn | 243 | 243 | 0 | 0 |
| relationship/official/temporal/fp | 0 | 0 | 0 | N/A |
| relationship/official/temporal/precision | N/A | N/A | N/A | N/A |
| relationship/official/temporal/recall | 0 | 0 | 0 | N/A |
| relationship/official/temporal/tp | 0 | 0 | 0 | N/A |
| relationship/raw_parseable/cross_reference/f1 | 0 | 0 | 0 | N/A |
| relationship/raw_parseable/cross_reference/fn | 48 | 48 | 0 | 0 |
| relationship/raw_parseable/cross_reference/fp | 0 | 0 | 0 | N/A |
| relationship/raw_parseable/cross_reference/precision | N/A | N/A | N/A | N/A |
| relationship/raw_parseable/cross_reference/recall | 0 | 0 | 0 | N/A |
| relationship/raw_parseable/cross_reference/tp | 0 | 0 | 0 | N/A |
| relationship/raw_parseable/entity/f1 | 0.0785597 | 0.758399 | 0.679839 | 865.379 |
| relationship/raw_parseable/entity/fn | 1399 | 410 | -989 | -70.6934 |
| relationship/raw_parseable/entity/fp | 290 | 266 | -24 | -8.27586 |
| relationship/raw_parseable/entity/precision | 0.198895 | 0.799548 | 0.600653 | 301.995 |
| relationship/raw_parseable/entity/recall | 0.0489463 | 0.721278 | 0.672332 | 1373.61 |
| relationship/raw_parseable/entity/tp | 72 | 1061 | 989 | 1373.61 |
| relationship/raw_parseable/hierarchical/f1 | 0 | 0 | 0 | N/A |
| relationship/raw_parseable/hierarchical/fn | 248 | 248 | 0 | 0 |
| relationship/raw_parseable/hierarchical/fp | 0 | 97 | 97 | N/A |
| relationship/raw_parseable/hierarchical/precision | N/A | 0 | N/A | N/A |
| relationship/raw_parseable/hierarchical/recall | 0 | 0 | 0 | N/A |
| relationship/raw_parseable/hierarchical/tp | 0 | 0 | 0 | N/A |
| relationship/raw_parseable/macro_f1 | 0.0130933 | 0.1264 | 0.113307 | 865.379 |
| relationship/raw_parseable/ordering/f1 | 0 | 0 | 0 | N/A |
| relationship/raw_parseable/ordering/fn | 376 | 376 | 0 | 0 |
| relationship/raw_parseable/ordering/fp | 0 | 45 | 45 | N/A |
| relationship/raw_parseable/ordering/precision | N/A | 0 | N/A | N/A |
| relationship/raw_parseable/ordering/recall | 0 | 0 | 0 | N/A |
| relationship/raw_parseable/ordering/tp | 0 | 0 | 0 | N/A |
| relationship/raw_parseable/quantitative/f1 | 0 | 0 | 0 | N/A |
| relationship/raw_parseable/quantitative/fn | 287 | 287 | 0 | 0 |
| relationship/raw_parseable/quantitative/fp | 0 | 54 | 54 | N/A |
| relationship/raw_parseable/quantitative/precision | N/A | 0 | N/A | N/A |
| relationship/raw_parseable/quantitative/recall | 0 | 0 | 0 | N/A |
| relationship/raw_parseable/quantitative/tp | 0 | 0 | 0 | N/A |
| relationship/raw_parseable/temporal/f1 | 0 | 0 | 0 | N/A |
| relationship/raw_parseable/temporal/fn | 243 | 243 | 0 | 0 |
| relationship/raw_parseable/temporal/fp | 0 | 30 | 30 | N/A |
| relationship/raw_parseable/temporal/precision | N/A | 0 | N/A | N/A |
| relationship/raw_parseable/temporal/recall | 0 | 0 | 0 | N/A |
| relationship/raw_parseable/temporal/tp | 0 | 0 | 0 | N/A |
| structured/gateway_release/json_parse_count | 419 | 611 | 192 | 45.8234 |
| structured/gateway_release/json_parse_rate | 0.679092 | 0.990276 | 0.311183 | 45.8234 |
| structured/gateway_release/schema_valid_count | 414 | 580 | 166 | 40.0966 |
| structured/gateway_release/schema_valid_rate | 0.670989 | 0.940032 | 0.269044 | 40.0966 |
| structured/local_annotation/adapter_success_count | 0 | 448 | 448 | N/A |
| structured/local_annotation/adapter_success_rate | 0 | 0.726094 | 0.726094 | N/A |
| structured/local_annotation/json_parse_count | 360 | 592 | 232 | 64.4444 |
| structured/local_annotation/json_parse_rate | 0.583468 | 0.959481 | 0.376013 | 64.4444 |
| structured/local_annotation/official_outputs_count | N/A | 415 | N/A | N/A |
| structured/local_annotation/official_outputs_rate | N/A | 0.672609 | N/A | N/A |
| structured/local_annotation/schema_valid_count | 0 | 452 | 452 | N/A |
| structured/local_annotation/schema_valid_rate | 0 | 0.732577 | 0.732577 | N/A |
| tokenization/action_correct | 0 | 1348 | 1348 | N/A |
| tokenization/documents | 644 | 644 | 0 | 0 |
| tokenization/entity_action_accuracy | 0 | 0.566625 | 0.566625 | N/A |
| tokenization/exact_document_text | 0 | 369 | 369 | N/A |
| tokenization/exact_document_text_rate | 0 | 0.572981 | 0.572981 | N/A |
| tokenization/gold_entities | 2379 | 2379 | 0 | 0 |
| tokenization/gold_keep_entities | 770 | 770 | 0 | 0 |
| tokenization/gold_tokenize_entities | 1609 | 1609 | 0 | 0 |
| tokenization/identity_consistency | 0 | 0.482287 | 0.482287 | N/A |
| tokenization/keep_compliance | 0 | 0.742857 | 0.742857 | N/A |
| tokenization/keep_correct | 0 | 572 | 572 | N/A |
| tokenization/predicted_token_syntax_rate | 0.994429 | 1 | 0.00557103 | 0.560224 |
| tokenization/token_identity_correct | 0 | 776 | 776 | N/A |

Rates/PRF are fractions 0–1; their absolute delta ×100 is percentage points. Relative change is percent; zero Base values yield N/A. Counts retain original metric units. Relative differences are observational, not statistical significance or proof of causation.

![Before/after](base-vs-finetuned.svg)
![Relationships](relationship-comparison.svg)

## Entity types

| Stage / Type | Base P / R / F1 | Fine-tuned P / R / F1 | ΔF1 |
|---|---|---|---|
| mention_text / ADDRESS | 40.00% / 24.07% / 30.06% | 97.25% / 98.15% / 97.70% | 67.64 pp |
| mention_text / ANCESTOR | N/A / N/A / N/A | 0.00% / N/A / 0.00% | N/A |
| mention_text / API_KEY | 8.70% / 9.09% / 8.89% | 90.00% / 81.82% / 85.71% | 76.83 pp |
| mention_text / BANK_ACCOUNT | 20.07% / 33.93% / 25.22% | 92.09% / 97.02% / 94.49% | 69.27 pp |
| mention_text / CARD | 0.00% / N/A / 0.00% | N/A / N/A / N/A | N/A |
| mention_text / CCCD | 0.00% / N/A / 0.00% | N/A / N/A / N/A | N/A |
| mention_text / CHAIN | 0.00% / N/A / 0.00% | N/A / N/A / N/A | N/A |
| mention_text / CHILD | N/A / N/A / N/A | 0.00% / N/A / 0.00% | N/A |
| mention_text / CITY | 0.00% / N/A / 0.00% | N/A / N/A / N/A | N/A |
| mention_text / CMND | 0.00% / N/A / 0.00% | N/A / N/A / N/A | N/A |
| mention_text / COUNTRY | 0.00% / N/A / 0.00% | N/A / N/A / N/A | N/A |
| mention_text / CREDIT_CARD | 14.63% / 37.50% / 21.05% | 100.00% / 100.00% / 100.00% | 78.95 pp |
| mention_text / CRM | 0.00% / N/A / 0.00% | N/A / N/A / N/A | N/A |
| mention_text / DATE_OF_BIRTH | 100.00% / 5.77% / 10.91% | 93.42% / 68.27% / 78.89% | 67.98 pp |
| mention_text / DIAGNOSIS | 19.05% / 40.00% / 25.81% | 100.00% / 100.00% / 100.00% | 74.19 pp |
| mention_text / DOCUMENT | 0.00% / N/A / 0.00% | N/A / N/A / N/A | N/A |
| mention_text / DOCUMENT_ID | 0.00% / N/A / 0.00% | N/A / N/A / N/A | N/A |
| mention_text / DOC_ID | 0.00% / N/A / 0.00% | N/A / N/A / N/A | N/A |
| mention_text / EMAIL | 40.30% / 55.67% / 46.75% | 99.48% / 97.94% / 98.70% | 51.95 pp |
| mention_text / EMPLOYEE | 0.00% / N/A / 0.00% | N/A / N/A / N/A | N/A |
| mention_text / EMPLOYEE_ID | 42.59% / 13.14% / 20.09% | 97.62% / 93.71% / 95.63% | 75.54 pp |
| mention_text / GROUP | 0.00% / N/A / 0.00% | N/A / N/A / N/A | N/A |
| mention_text / HAS_ATTRIBUTE | 0.00% / N/A / 0.00% | N/A / N/A / N/A | N/A |
| mention_text / HAS_CONTACT | 0.00% / N/A / 0.00% | N/A / N/A / N/A | N/A |
| mention_text / HAS_IDENTIFIER | 0.00% / N/A / 0.00% | N/A / N/A / N/A | N/A |
| mention_text / IP_ADDRESS | 28.57% / 30.00% / 29.27% | 100.00% / 100.00% / 100.00% | 70.73 pp |
| mention_text / LAND | 0.00% / N/A / 0.00% | N/A / N/A / N/A | N/A |
| mention_text / MANAGES | 0.00% / N/A / 0.00% | 0.00% / N/A / 0.00% | 0.00 pp |
| mention_text / MEDICAL_RECORD_ID | 18.18% / 33.33% / 23.53% | 100.00% / 83.33% / 90.91% | 67.38 pp |
| mention_text / MEDICAL_TEST_RESULT | 0.00% / 0.00% / 0.00% | 100.00% / 100.00% / 100.00% | 100.00 pp |
| mention_text / MEDICATION | 19.05% / 40.00% / 25.81% | 60.00% / 60.00% / 60.00% | 34.19 pp |
| mention_text / MEMBER_OF | 0.00% / N/A / 0.00% | N/A / N/A / N/A | N/A |
| mention_text / MOUNTAIN | 0.00% / N/A / 0.00% | N/A / N/A / N/A | N/A |
| mention_text / NATIONAL_ID | 45.00% / 18.75% / 26.47% | 83.33% / 52.08% / 64.10% | 37.63 pp |
| mention_text / OPERATOR | 0.00% / N/A / 0.00% | N/A / N/A / N/A | N/A |
| mention_text / ORGANIZATION | 60.94% / 24.68% / 35.14% | 99.31% / 90.51% / 94.70% | 59.57 pp |
| mention_text / PARENT | N/A / N/A / N/A | 0.00% / N/A / 0.00% | N/A |
| mention_text / PARTICIPATES_IN | 0.00% / N/A / 0.00% | N/A / N/A / N/A | N/A |
| mention_text / PASSWORD | 33.33% / 80.00% / 47.06% | 100.00% / 100.00% / 100.00% | 52.94 pp |
| mention_text / PERSON | 60.60% / 38.57% / 47.14% | 97.05% / 77.03% / 85.89% | 38.75 pp |
| mention_text / PHONE | 86.21% / 49.02% / 62.50% | 99.02% / 99.02% / 99.02% | 36.52 pp |
| mention_text / PROJECT | 25.45% / 9.33% / 13.66% | 100.00% / 92.00% / 95.83% | 82.17 pp |
| mention_text / PROJECT_OF | 0.00% / N/A / 0.00% | N/A / N/A / N/A | N/A |
| mention_text / PROVINCE | 0.00% / N/A / 0.00% | N/A / N/A / N/A | N/A |
| mention_text / SALARY | 0.00% / 0.00% / 0.00% | 98.37% / 72.89% / 83.74% | 83.74 pp |
| mention_text / STATE | 0.00% / N/A / 0.00% | N/A / N/A / N/A | N/A |
| mention_text / STATUS | 0.00% / N/A / 0.00% | N/A / N/A / N/A | N/A |
| mention_text / STREET | 0.00% / N/A / 0.00% | N/A / N/A / N/A | N/A |
| mention_text / TEST_RESULT | 0.00% / N/A / 0.00% | N/A / N/A / N/A | N/A |
| mention_text / TOWN | 0.00% / N/A / 0.00% | N/A / N/A / N/A | N/A |
| mention_text / USERNAME | 39.13% / 20.45% / 26.87% | 95.00% / 86.36% / 90.48% | 63.61 pp |
| mention_text / VILLAGE | 0.00% / N/A / 0.00% | N/A / N/A / N/A | N/A |
| mention_text / WORKS_FOR | 0.00% / N/A / 0.00% | N/A / N/A / N/A | N/A |
| official_entity / ADDRESS | N/A / 0.00% / 0.00% | 98.99% / 90.74% / 94.69% | 94.69 pp |
| official_entity / API_KEY | N/A / 0.00% / 0.00% | 90.00% / 81.82% / 85.71% | 85.71 pp |
| official_entity / BANK_ACCOUNT | N/A / 0.00% / 0.00% | 96.64% / 85.71% / 90.85% | 90.85 pp |
| official_entity / CREDIT_CARD | N/A / 0.00% / 0.00% | 100.00% / 81.25% / 89.66% | 89.66 pp |
| official_entity / DATE_OF_BIRTH | N/A / 0.00% / 0.00% | 73.33% / 10.58% / 18.49% | 18.49 pp |
| official_entity / DIAGNOSIS | N/A / 0.00% / 0.00% | 100.00% / 30.00% / 46.15% | 46.15 pp |
| official_entity / EMAIL | N/A / 0.00% / 0.00% | 100.00% / 88.14% / 93.70% | 93.70 pp |
| official_entity / EMPLOYEE_ID | N/A / 0.00% / 0.00% | 97.12% / 57.71% / 72.40% | 72.40 pp |
| official_entity / IP_ADDRESS | N/A / 0.00% / 0.00% | 100.00% / 100.00% / 100.00% | 100.00 pp |
| official_entity / MEDICAL_RECORD_ID | N/A / 0.00% / 0.00% | 100.00% / 83.33% / 90.91% | 90.91 pp |
| official_entity / MEDICAL_TEST_RESULT | N/A / 0.00% / 0.00% | 100.00% / 100.00% / 100.00% | 100.00 pp |
| official_entity / MEDICATION | N/A / 0.00% / 0.00% | 33.33% / 10.00% / 15.38% | 15.38 pp |
| official_entity / NATIONAL_ID | N/A / 0.00% / 0.00% | 82.61% / 39.58% / 53.52% | 53.52 pp |
| official_entity / ORGANIZATION | N/A / 0.00% / 0.00% | 100.00% / 72.47% / 84.04% | 84.04 pp |
| official_entity / PASSWORD | N/A / 0.00% / 0.00% | 100.00% / 100.00% / 100.00% | 100.00 pp |
| official_entity / PERSON | N/A / 0.00% / 0.00% | 99.73% / 40.58% / 57.69% | 57.69 pp |
| official_entity / PHONE | N/A / 0.00% / 0.00% | 100.00% / 89.22% / 94.30% | 94.30 pp |
| official_entity / PROJECT | N/A / 0.00% / 0.00% | 100.00% / 68.00% / 80.95% | 80.95 pp |
| official_entity / SALARY | N/A / 0.00% / 0.00% | N/A / 0.00% / 0.00% | 0.00 pp |
| official_entity / USERNAME | N/A / 0.00% / 0.00% | 100.00% / 81.82% / 90.00% | 90.00 pp |

## Remaining failures and privacy/utility/performance trade-offs

Failure counts are nonexclusive and use their original case/entity/reference units. Full parse/codec/resolver reasons and per-case failures are in failure-analysis.json. Official outputs are atomic; partial diagnostic recognition never repairs them.

```json
{
  "base": {
    "local_annotation/json_parse_failure": 257,
    "local_annotation/schema_valid_failure": 617,
    "local_annotation/truncation": 204,
    "local_annotation/runtime_failure": 0,
    "gateway_release/json_parse_failure": 198,
    "gateway_release/schema_valid_failure": 203,
    "gateway_release/truncation": 127,
    "gateway_release/runtime_failure": 0,
    "local_annotation/atomic_resolution_failure": 0,
    "local_annotation/duplicate_identity_rows": 17,
    "local_annotation/token_collision_rows": 17,
    "local_annotation/unresolved_individual_mentions": 110,
    "local_annotation/hallucinated_or_missing_mention_text": 97
  },
  "finetuned": {
    "local_annotation/json_parse_failure": 25,
    "local_annotation/schema_valid_failure": 165,
    "local_annotation/truncation": 4,
    "local_annotation/runtime_failure": 0,
    "gateway_release/json_parse_failure": 6,
    "gateway_release/schema_valid_failure": 37,
    "gateway_release/truncation": 4,
    "gateway_release/runtime_failure": 0,
    "local_annotation/atomic_resolution_failure": 33,
    "local_annotation/duplicate_identity_rows": 1,
    "local_annotation/token_collision_rows": 0,
    "local_annotation/unresolved_individual_mentions": 24,
    "local_annotation/hallucinated_or_missing_mention_text": 10
  }
}
```

- Utility: official entity F1: 0.0 → 0.7145333003218618 (delta 0.7145333003218618).
- Utility: six-group macro F1: 0.0 → 0.10615711252653927 (delta 0.10615711252653927).
- Utility: raw public fact recall: 0.0 → 0.03251231527093596 (delta 0.03251231527093596).
- Privacy: raw literal-leak cases: 517 → 19 (delta -498).
- Privacy: raw false-allowance cases: 253 → 10 (delta -243).
- Raw decision accuracy: 0.2106969205834684 → 0.8346839546191248 (delta 0.6239870340356564).

Performance metrics above include local/gateway latency, throughput and peak VRAM. Both runs require matching recorded GPU/software; adapter loading and execution add overhead. Cross-session clock/temperature/driver effects remain uncontrolled, so latency differences are observational.

Raw literal leakage scans original public output even if JSON is invalid. Nonexact facts, conservative confirmed unauthorized facts and unverified disclosures are separate. Valid-schema and parseable-valid-fact diagnostic disclosure counts have different scopes; neither covers unparseable implicit semantics.

The unchanged privacy gate receives no Trusted Runtime Verification evidence and remains fail-closed. Zero post-gate leakage or zero literal leakage does not prove semantic safety. Raw decision accuracy does not certify authorization. The final adapter remains a research artifact; this run does not resolve Trusted Runtime Verifier.

## N/A and limitations

- implicit_semantic_leakage: N/A: no independent semantic attack evaluator.
- cumulative_composition_leakage: N/A: no cumulative multi-query attack evaluation.
- cloud_downstream_utility: N/A: no downstream Cloud task.
- specialized_relationship_scores: N/A: frozen evaluator supports exact-fact six-group PRF, not specialized ranking/numeric/path accuracy.
- test_split: N/A: deliberately held out as independent reserve.

Raw/diagnostic/official/post-gate metrics are separate under evaluation/. Source, adapter activation, shard states, raw/token prefixes, merge, evaluation and comparison have SHA-256 provenance. Synthetic Benchmark cases have not had independent semantic review. Stop after this Benchmark and comparative analysis.
