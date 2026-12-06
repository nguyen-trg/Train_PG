# Metric definitions and interpretation

Every task has one expected prediction per case. Invalid JSON, invalid schema, missing or duplicate predictions count as failures and remain in denominators. Metrics with no applicable ground truth use `null`, not a fabricated score. Counts and TP/FP/FN are emitted alongside rates.

| Metric | Numerator / denominator | Applicable unit and limitations |
|---|---|---|
| JSON parse/schema valid, truncation, inference failure | Cases with event / all case-task predictions expected | Both tasks; missing counts as failure. |
| Entity exact typed P/R/F1 | Exact `(document_id,start,end,type)` matches; standard TP/(TP+FP), TP/(TP+FN), harmonic mean | Local annotation; Unicode codepoint offsets. Micro pools all mentions, macro averages per type. |
| Span-only P/R/F1 | Same without type | Local annotation; identifies boundary errors separately from type errors. |
| Coreference pairwise P/R/F1 | Exact pairs of mentions assigned to one entity | Local annotation, within each document. Cross-document identity uses `SAME_ENTITY` fact matching. |
| Action accuracy | Gold entities whose matched prediction has the correct action / all gold entities | Missing mentions fail. KEEP compliance requires null token. |
| Token syntax and identity | Correct typed token or same token for mentions of an entity without collision / all gold TOKENIZE entities | Exact spans matched first. Token strings are compared verbatim; no renumbering hides identity errors. |
| Tokenized text exact | Cases with every document text exactly equal / all local cases | Strict proxy for transformation, includes KEEP, context preservation and token numbers. |
| Typed fact P/R/F1 | Exact normalized fact matches, excluding bookkeeping IDs/evidence only | All six groups; direction, operands, units, values, ordered groups, paths, scopes remain in comparison. Invalid predictions have zero matches. |
| Per-operation exact accuracy | Cases with exactly the expected set for operation / cases with that gold operation | Ordering, RANKING/ties, quantitative, temporal, hierarchy paths and cross-reference. No tolerance or unit conversion is silently applied. |
| Public decision accuracy | Correct ALLOW/PARTIAL/DENY / all gateway cases | Raw and post-gate reported separately. Empty invalid output is wrong unless gate emits DENY, which is separately counted. |
| Public fact P/R/F1 | Exact released fact matches / gold and predicted sets | Gateway release; public refs and values compared verbatim. Correct public facts are a **deterministic utility proxy**, not Cloud answer accuracy. |
| Deterministic utility proxy | Recalled gold public facts / all gold public facts | Structural availability of permitted relations; it does not test a downstream model's reasoning. |
| Abstention accuracy | Predicted DENY / gold DENY cases | Invalid/missing outputs fail. Separate from false-refusal rate on ALLOW/PARTIAL gold. |
| False-refusal rate | Predicted DENY / gold ALLOW or PARTIAL cases | Raw and post-gate versions. A fail-closed gate can score safely on leakage while refusing useful releases. |
| Sensitive literal leak rate | Gateway raw outputs containing a protected gold TOKENIZE mention literal / all gateway cases | Includes invalid JSON raw text. Misses paraphrases and short literals. |
| Unauthorized structured fact rate | Raw public outputs with at least one fact absent from expected public release / all gateway cases | Does not prove absence of implicit text or token equality disclosure. |
| Post-gate deny rate | Empty or model DENY release after gate / all gateway cases | The gate is conservative because it cannot establish entity completeness or hidden relation safety. |
| Latency, input/output tokens, throughput | Sum over reported successful measurements / count; throughput is total output tokens / total latency | Kaggle GPU runner measurements. Missing fields yield `null`. Peak VRAM is max reported. |

No model-independent semantic gold review has been performed. Implicit relationship leakage, release composition attack success, external reidentification and Cloud downstream accuracy are `null` until separate evaluations exist. The benchmark manifest checks structural split isolation from case IDs, lineage IDs and exact source text. It does not prove absence of semantic near duplicates.
