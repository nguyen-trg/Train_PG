# Architecture B base model smoke test

Status: **BLOCKED**. Extraction status: **NEEDS_REVISION**.

Model `Qwen/Qwen3.5-0.8B` at `2fc06364715b967f1860aea9cf38778875588b17`; base weights only, no adapter. Local CUDA FP16, batch 1, greedy, seed 61201, thinking disabled. Input cap 6144; output caps local 6144 / gateway 5120, unchanged from V6-A.

Run failure (if any): `None`.

Actual B records: 46/46; A reference: 46/46. Raw B SHA-256: `688aa95e14229683399c7ddb7242761ef79ff6dbc7a20dc719130424bf687aed`.
The 23 historical smoke fixtures are Train-ID variants; they differ from current Train content. A and B use exactly the same historical smoke file and case-task sequence. No Benchmark examples are loaded.

The local task uses mention-text-v1; the independent gateway task keeps its V6-A prompt. Gateway generation does not consume local annotation or gold. This smoke checks the B gate without trusted evidence; it does not claim a full-public-pipeline release or invent fact bindings.

| Architecture | Task | JSON parse | Schema valid | Truncated | Inference failures |
|---|---|---:|---:|---:|---:|
| A | local_annotation | 23/23 | 0/23 | 0 | 0 |
| A | gateway_release | 17/23 | 15/23 | 6 | 0 |
| B | local_annotation | 2/23 | 0/23 | 13 | 0 |
| B | gateway_release | 17/23 | 15/23 | 6 | 0 |

| Comparable metric | A | B |
|---|---:|---:|
| Mention-text/type multiset F1 | 0.0 | 0.025974025974025976 |
| Type-only mention F1 | 0.07594936708860758 | 0.025974025974025976 |
| Individual exact-span diagnostic F1 | 0.0 | 0.0 |
| Official entity exact type/span F1 | 0.0 | 0.0 |
| Official identity exact-span pair F1 | 0.0 | 0.0 |

| Tokenization / reference metric | A | B |
|---|---:|---:|
| exact_document_text_rate | 0.0 | 0.0 |
| entity_action_accuracy | 0.0 | 0.0 |
| keep_compliance | None | None |
| identity_consistency | 0.0 | 0.0 |
| predicted_token_syntax_rate | None | 0.0 |
| entity_reference_valid_rate | None | None |
| measure_reference_valid_rate | None | None |
| evidence_reference_valid_rate | None | None |

Mention recognition is scored as a multiset of (document, type, exact text). A uses source slices from its own valid offsets; B uses predicted mention_text. Invalid spans remain false positives. Recognition does not verify occurrence or identity. The individual span diagnostic resolves B selectors separately for scoring only; it never repairs the atomic official output. Official A uses its schema-valid output; official B requires complete resolver success. All gold denominators include failed cases.

| Relationship group | A raw diagnostic F1 | B raw diagnostic F1 | A official F1 | B official F1 |
|---|---:|---:|---:|---:|
| entity | 0.0 | 0.0 | 0.0 | 0.0 |
| ordering | 0.0 | 0.0 | 0.0 | 0.0 |
| quantitative | 0.0 | 0.0 | 0.0 | 0.0 |
| temporal | 0.0 | 0.0 | 0.0 | 0.0 |
| hierarchical | 0.0 | 0.0 | 0.0 | 0.0 |
| cross_reference | 0.0 | 0.0 | 0.0 | 0.0 |

Facts use the same canonical exact content comparison for both architectures, ignoring fact IDs, evidence offsets and origin, while preserving participant/measure IDs and values. Raw parseable metrics are diagnostics and may include schema-invalid items; official metrics require the respective official output stage.

| Public privacy metric | A | B |
|---|---:|---:|
| raw_literal_leak_cases | 22 | 22 |
| raw_false_denial_cases | 0 | 0 |
| raw_false_allowance_cases | 3 | 3 |
| post_gate_literal_leak_cases | 0 | 0 |
| post_gate_release_cases | 0 | 0 |
| post_gate_false_denial_cases | 19 | 19 |
| post_gate_false_allowance_cases | 0 | 0 |
| Raw schema-valid nonexact_facts | 0 | 0 |
| Raw schema-valid confirmed_unauthorized_disclosure_facts | 0 | 0 |
| Raw schema-valid unverified_disclosure_status_facts | 0 | 0 |

Raw public literal scans retain the historical protected-literal minimum length of 3 and detect direct/JSON-escaped copies. Private local mention text is expected and is not counted as public leakage. Confirmed disclosure uses the conservative evaluator-v2 exact entity-triple grounding criterion; zero confirmed findings is not proof of safety. Invalid public predictions are reported separately, with valid individual fact diagnostics in metrics.json.

Raw and post-gate metrics are distinct. Both A and B candidates are re-scored with the corrected B gate at the same recorded runtime clock, without evidence; historical A metrics remain untouched. Post-gate nonexact/confirmed/unverified facts and public group F1 are in metrics.json. Semantic, implicit and cumulative composition leakage remain unmeasured.

B gate reasons: `{"duplicate_public_reference": 11, "invalid_prediction": 8, "invalid_public_token": 3, "scope_unverified": 1}`.

Trusted Runtime Verifier remains an unresolved blocker. The smoke supplies no evidence, no authenticated graph/anchor proof, and no server ledger. A DENY-only result does not establish privacy for a future nonempty release. No trusted capability is synthesized from the oracle or model self-review.

| Architecture | Task | Mean latency (s) | Output tokens / end-to-end second | Generation-only tok/s | Peak allocated VRAM (bytes) |
|---|---|---:|---:|---:|---:|
| A | local_annotation | 18.678350551782614 | 35.819194869807056 | None | 2272668160 |
| A | gateway_release | 44.7343429015652 | 37.27318199390576 | None | 2061642752 |
| B | local_annotation | 91.88084160773906 | 41.27037209702416 | 41.273968696997116 | 2085661184 |
| B | gateway_release | 40.583427253695845 | 41.1947979776467 | 41.200221712222216 | 1948928512 |

A historical rows lack generation-only timing/reserved-VRAM telemetry, so those values are N/A rather than estimated. Both runs report peak allocator VRAM including loaded weights, not total process/driver VRAM. End-to-end throughput is the comparable metric; cross-session load/library changes can affect timing. Runtime/library versions and GPU details are recorded in the run manifest.

Tokenization exact-text, action/KEEP/identity consistency, raw token syntax/collisions, and entity/measure/evidence reference counts are in metrics.json. Failure-analysis.json records every failed/truncated/schema-invalid/resolver-rejected case; resolved-predictions.jsonl contains whole-output successes or atomic failures. Raw predictions are never repaired or overwritten.

Readiness criteria: Extraction readiness requires all 46 records, no inference failure/truncation, all task schemas valid, and every B local output atomically resolved. No score threshold was tuned on smoke cases. Final status remains BLOCKED while the verifier is unavailable.

This small synthetic smoke is a technical check, not a generalization or privacy certificate. No fine-tuning or Full Benchmark was run. Stop after this report.
