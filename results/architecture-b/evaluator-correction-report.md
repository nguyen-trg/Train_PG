# Evaluator correction — evaluator-v2-architecture-b-v1

Historical evaluator code, strict metrics and raw checkpoint-430 predictions remain unchanged. Corrected metrics are stored separately in `evaluator-correction-v2.json` with provenance. The historical `unauthorized_released_fact_cases` metric is documented as an alias for `nonexact_public_fact_cases`; exact mismatch alone does not establish a policy violation.

On all 317 Validation gateway predictions, 18 are invalid/missing under the official schema. The remaining predictions contain 349 nonexact public facts in 107 cases, reproducing the audit's historical mismatch counts.

| Classification | Facts | Cases (overlap allowed) |
| --- | ---: | ---: |
| Nonexact, policy-allowed and exact private entity-triple grounding | 200 | 59 |
| Disclosure status unverified | 149 | 68 |
| Confirmed unauthorized disclosure under implemented evidence criterion | 0 | 0 |
| Exactly matches expected public fact; no independent safety proof | 22 | 11 |

Confirmation requires both exact source-grounded entity triple and a proven policy prohibition (e.g. explicit/default DENY, scoped tenant conflict or expiry), with equivalent-operation deny precedence. Private entity tokens must map unambiguously; KEEP literals are not guessed as public identifiers. A denied operation without verified source grounding is unverified, because a hallucinated claim is not evidence that a source fact was disclosed. Missing conditional/identity evidence yields UNVERIFIED, not a fabricated violation. Exact expected facts are recorded as reference matches, not independently adjudicated policy-safe facts. Positive/negative synthetic tests exercise the confirmed and unverified branches.

The 200 policy-allowed grounded facts are not 200 certified safe full releases: entity privacy actions, implicit text claims, composition and independent policy review remain outside this label. Their exact mismatch can arise from nonsemantic public metadata differences, including document_ids. No prediction is rewritten. Other relationship-group grounding, paraphrases, semantic source presence, population linkage and cumulative leakage abstain. Zero confirmed violations means none established by this conservative implementation, not zero actual violations. The historical protected-literal metric remains unchanged and distinct.

Only this offline evaluator and the fixture generator read private_ground_truth. Runtime contract, resolver, policy, projection and gate do not load private labels. Benchmark data was not used for evaluator development or architecture selection.
