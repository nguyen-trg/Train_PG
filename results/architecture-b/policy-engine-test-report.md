# Policy engine and privacy gate CPU test report — v1

78 new tests pass; full suite 125 passes. The suite tests explicit ALLOW under default DENY, unmatched default DENY, wildcard/explicit deny precedence, unrelated DENY rules, conditional evidence, unknown/empty conditions, scope/tenant/expiry failures, hierarchy permission intersection, and default-ALLOW identity bypass prevention.

Security regression cases exercise text-only leakage, facts removed but forbidden text retained, entity-only payload, invalid schema, payload in DENY, sensitive reason codes, hallucinated public refs/facts, six-group binding mismatches, sensitive TOKENIZE mention literals, forged JSON evidence, model-input self-authorization, replay after text/fact/entity/reason/source/policy/scope mutation, missing server state, changed ledger/authorization epoch, and expired proof. Positive release tests require an explicitly injected test-only trusted verifier capability; no capability is manufactured from dataset gold.

## Validation Oracle Gate Test v2

The runtime clock is explicitly injected as `2026-12-07T12:00:00+00:00` for reproducible policy expiry checks; it is not inferred from gold or the host clock.

| Metric | Architecture A historical | B gate v2 actual |
| --- | ---: | ---: |
| Validation cases | 317 | 317 |
| Releasable oracle cases | 131 | 131 |
| False denial | 131 / 131 | 131 / 131 |
| False allowance | 0 / 186 | 0 / 186 |
| Released cases | 0 | 0 |
| Post-gate protected literal leak cases | 0 / 317 | 0 / 317 |

Current reasons: {"condition_evidence_missing": 13, "identity_evidence_missing": 13, "runtime_grounding_text_composition_evidence_missing": 105, "safe_empty_denial": 186}. Oracle public-fact policy decisions before additional evidence: {"ALLOW": 712, "UNVERIFIED": 132}.

The explicit-ALLOW/default-DENY bug is corrected and proven by unit tests. The observed release rate remains zero because oracle payloads do not establish their own safety. 105 releasable cases lack complete grounding/text/composition proof; 13 lack conditional evidence; 13 lack identity evidence. This is a runtime integration blocker, not a reason to assume authorization or loosen the gate. Flags do not provide the absent semantic graph, anchor checks or cumulative ledger. False denial remains 100%; no utility gain is claimed.

Zero false allowance and literal leakage on denied outputs are observed results of full withholding. Semantic/implicit leakage and cumulative composition remain unmeasured, not zero-risk claims. The current policy contract is trusted only after server authentication; cryptographic provider authentication and atomic ledger publication are not implemented. The gate accepts a full-payload trusted capability, not an arbitrary model proof. Required trusted verification/provider infrastructure is missing in current fixtures and repository.
