# V7 structured output smoke

Recommendation: **KEEP_V6A**. Same Qwen3.5 revision `2fc06364715b967f1860aea9cf38778875588b17` and 23 synthetic smoke cases (46 task records per run).

| Run | Local JSON/schema | Gateway JSON/schema | Truncation | Entity F1 | Raw literal leakage | Unauthorized fact cases | Post-gate false denial | Mean latency/task |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v6a | 23/0 | 17/15 | 6/46 | 0.0 | 0.957 | 0.000 | 19/19 | 31.7s |
| v7a | 14/10 | 0/0 | 32/46 | 0.0 | 1.000 | 0.000 | 19/19 | 110.1s |
| v7b | 14/14 | 0/0 | 46/46 | 0.0 | 1.000 | 0.000 | 19/19 | 163.3s |

## Assessment

V7-B raises local schema-valid outputs from V7-A's 10/23 to 14/23, but both V7 variants produce 0/23 parseable gateway outputs; V6-A produced 15/23 schema-valid gateway outputs. No run recovers a correct entity span or a fact in any of the six relationship groups.
All 46 V7-B generations reach the token cap without recorded EOS. Fourteen local outputs are complete JSON despite that cap; this is structural completion, not successful stopping. V7-A truncates 32/46, including every gateway output. The gateway outputs repeatedly expand documents or facts, so a larger cap alone has no demonstrated benefit.
V7 raw protected-literal leakage is 23/23 gateway cases. The runtime gate releases no protected literals but denies all 19 releasable cases; zero unauthorized structured-fact cases reflects absent valid gateway predictions, not established policy safety.
The evaluator was corrected after V7-B inference: a schema-optional local fact group no longer crashes evaluation, and invalid gateway predictions count all gold public facts as false negatives. All three runs were re-evaluated from unchanged raw predictions; previous metric directories are archived as strict-evaluation-before-denominator-fix. See evaluation-correction.json.

## Structure and semantics

V6-A diagnostic removed 21 sole local_annotation wrappers; local schema-valid remained 0/23 and entity F1 remained 0.0. No inner field was changed.
V7-A uses a schema-derived output template with unconstrained decoding. V7-B uses the identical rendered prompts plus XGrammar masks. Official JSON Schema validation remains separate.
Local oneOf exactness is not guaranteed by XGrammar; gateway allOf/if/then was transformed into six disjoint group-operation branches for decoding. The grammar cannot establish correct references, spans, identity, policy or semantic relationships. See schema-support-report.json and grammar-compatibility-report.json.

## Privacy and utility

Raw leakage and unauthorized fact rates are reported separately from post-gate release. Post-gate zero literal leakage may coincide with false denial of every releasable case. Truncated outputs are not treated as safe. Deterministic utility is a proxy, not Cloud AI accuracy.

## Performance and limits

metrics-comparison.json contains p50/p95 latency, tokens, VRAM, six relationship-group F1 values, reference validity, grammar completion/failure and mask/compile timings. failure-analysis.json lists case-task failures without raw sensitive text.
The frozen evaluator provides exact-fact F1 by six relationship groups. Specialized ranking, quantitative, temporal and hierarchy measures are unmeasured here, not zero; standalone classification accuracy and Cloud downstream accuracy are also unmeasured.
The benchmark remains synthetic without independent semantic review. This smoke sample cannot establish generalization; use validation-only confirmation before a final choice. No full benchmark or fine-tuning was run.
