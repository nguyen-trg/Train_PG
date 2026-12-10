# Post-training failure audit — checkpoint-430 Validation

## Scope and provenance

CPU-only audit of 317 Validation cases and 634 checkpoint-430 predictions. Inputs are `Data/validation.jsonl`, `results/training/validation/checkpoint-430/raw-predictions.jsonl`, and the existing strict evaluation JSONL. SHA-256 values are recorded in each machine-readable audit artifact. Source dataset, raw predictions, adapter, and frozen benchmark were not modified. This is a synthetic dataset without independent semantic review.

The new diagnostics parse raw local JSON even when it fails schema validation. These numbers are **diagnostic**, not replacements for strict evaluation. Strict entity micro-F1 remains 0.77% (9 TP). The diagnostic exact type-and-span F1 is 0.71% (10 TP); the difference follows from schema filtering and mention counting.

## Entity and span findings

Across 1,472 gold mentions, the audit found 1,336 predicted mentions with numeric `start < end`. There were 67 local JSON parse failures and 130 schema-invalid local predictions. The diagnostic one-to-one matching scores are:

| Match criterion | TP | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Same document and entity type | 1,026 | 76.80% | 69.70% | 73.08% |
| Same document, type and action | 1,007 | 75.37% | 68.41% | 71.72% |
| Same type and overlapping span | 590 | 44.16% | 40.08% | 42.02% |
| Exact type and start/end | 10 | 0.75% | 0.68% | 0.71% |

The 73.08% type-only score differs slightly from the earlier 72.9% exploratory figure because this audit excludes seven predicted mentions without valid numeric spans and uses maximum one-to-one matching; the exact denominator is recorded in JSON.

The dominant verified problem is unreliable offsets and boundaries. There are 114 predicted spans outside document bounds. Exactly one predicted span matched the UTF-8 byte offsets of a gold mention while differing from its codepoint offsets; this does **not** support a broad byte-versus-codepoint explanation. All 1,472 gold mention text values matched the source slices at gold codepoint offsets. There were 290 overlapping pairs with different types, but that count is an independent diagnostic and can overlap other errors. The 882 gold and 746 predicted mentions without a same-type overlap are upper-bound proxies for missing and spurious mentions; one cannot classify them all as semantic misses or hallucinations without a finer review.

Exact identity/coreference pairs matched 0 of 92 gold pairs; predictions contained 345 pairs. This strict comparison is heavily dependent on correct offsets. It establishes failure of the complete representation, not independent failure of identity reasoning. A reference check against the **predicted** entity and measure tables found 141 unresolved entity references out of 1,672 and 79 unresolved measure references out of 248. It never used gold to repair predictions.

A deterministic resolver for model-produced `mention_text` could remove numeric offset generation, provided it rejects absent text and handles ambiguity explicitly. Gold text has 282 mentions whose exact text appears more than once in its document, so plain first-occurrence search is unsafe. Occurrence index, context or explicit abstention is required. Overlapping mentions need independent span resolution and a deterministic collision rule. The current model did not produce `mention_text`; this is feasibility evidence, not a measured gain for the proposed representation. Sensitive mention text must remain in local annotation and be removed before public release.

## Six relationship groups

The table shows diagnostic multiset TP at each progressively richer field key. These are upper bounds, not a matched chain of the same fact across stages. Schema-invalid but parseable outputs are included. Gold/pred counts include all 317 cases.

| Group | Gold | Pred | Group TP | Operation TP | Participant TP | Direction/operand TP | Attribute/value/unit TP | Exact TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Entity | 866 | 766 | 606 | 563 | 535 | 535 | 535 | 532 |
| Ordering | 288 | 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| Quantitative | 177 | 85 | 43 | 27 | 27 | 6 | 0 | 0 |
| Temporal | 243 | 33 | 22 | 18 | 9 | 0 | 0 | 0 |
| Hierarchical | 240 | 24 | 12 | 12 | 6 | 4 | 4 | 0 |
| Cross-reference | 48 | 4 | 2 | 2 | 0 | 0 | 0 | 0 |

Entity facts are often proposed; other groups are mostly omitted. Even when a quantitative, temporal or hierarchical group is proposed, operands, participants or attributes frequently diverge. Ordering and cross-reference are nearly absent. Invalid entity/measure references give a separate, verified grounding failure. The audit does not attribute every fact mismatch to upstream entity span errors: fact references can be internally valid yet semantically wrong, and strict canonical fact equality includes more than the staged fields. An oracle-entity counterfactual was not run; no gold entity was inserted into predictions.

## Public facts and privacy

The existing evaluator labels 107 gateway cases as `unauthorized_released_fact_cases`. Its actual rule is `predicted public fact not exactly in expected public facts`. The 107 cases contain 349 nonexact facts. Of those cases, 60 include a fact with the same group and operation as a public gold fact; 51 include an operation absent from public gold; 13 include an operation absent from private facts; 8 include an operation that occurs among privately denied facts; 6 contain a fact with empty `document_ids`. Tags overlap. Matching an operation to a denied private fact does not prove that the predicted fact refers to that same fact. Accordingly, **107 is a nonexact-public-fact rate, not a proven unauthorized disclosure rate**. Grounded source absence, conditional-policy violation, false identity linking, and paraphrased relationship leakage remain unmeasured without semantic adjudication. The gate and future policy engine must inspect public text as well as structured facts.

The separate raw protected-literal metric was 20/317 gateway cases in strict evaluation. A literal scan does not measure implicit or composition leakage. No raw prediction was repaired in this audit.

## False denial and oracle gate

All 131 releasable cases were denied after the current gate. Among them, the raw model already said `DENY` in 105 schema-valid cases; 11 had invalid predictions. Gate checks overlap: all 131 have a non-ALLOW `default_effect`; 52 have a non-ALLOW rule, 31 have a conditional rule, 3 have a KEEP policy, and 74 have a nonempty release proposal. The first-return gate reason hides these overlaps. Across all gateway cases, selected gate reasons were `policy_not_fully_proven` 293, `invalid_prediction` 18, and `scope_unverified` 6.

In the **Oracle Gate Test**, the candidate is each case's expected gateway output. The gate receives only `model_input` and that candidate; private ground truth is used solely by the local evaluator. Results: 131/131 false denials, 0/186 false allowances, 0/317 released protected-literal leaks, and 0/317 exact gold releases. This proves the current gate cannot release an authorized oracle proposal under these Validation policies. The `default_effect=DENY` guard treats a safe deny-by-default policy as proof that *nothing* can be released; the terminal nonempty-output guard independently denies any meaningful release proposal. These are gate/contract failures in addition to model prediction failures. Oracle output may itself be incomplete under an independently adjudicated policy; the synthetic gold is the stated contract reference, not human-verified truth.

## Root causes, limits, and next check

Verified: severe span generation error; substantial JSON/schema invalidity; sparse non-entity relationship extraction; unresolved predicted references; overconservative gate that rejects oracle releases; raw model over-denial. Plausible but unverified: some semantic entity hallucinations, some genuinely forbidden disclosed relationships, and composition leakage. The proposed `mention_text` resolver should be tested on Validation-only derived outputs, with ambiguous cases abstained and no gold repair. A policy-engine design must prove a proposed fact from runtime authorization and model-provided grounding while scanning both text and structured output; no release should be enabled merely by removing the current deny branches. See `architecture-improvement-proposal.md` for the staged experiment.
