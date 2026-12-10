# Span resolver CPU test report — v1

All 78 new Architecture B tests pass; full CPU suite: 125 passed, zero failures/errors/skips. JUnit evidence: `architecture-b-tests.xml`, `cpu-suite.xml`.

Tests cover Unicode emoji and combining marks, no normalization, overlapping substring search, repeated mentions sharing or separating identity, occurrence/context ambiguity and conflict, out-of-range occurrence, empty/missing/hallucinated text, nested/crossing/entity overlap, token/identity collision, KEEP token errors, missing/cross-document source references, invalid entity and measure references, evidence text failure, prompt isolation, private/public separation and full pipeline refusal. Public binding tests cover each of the six fact groups and reject reversed participants.

| Fixture split | Cases | Mentions | Exact official round trips |
| --- | ---: | ---: | ---: |
| Train | 1717 | 6238 | 1717 |
| Validation | 317 | 1472 | 317 |

Round-trip fact counts: {"cross_reference": 96, "entity": 4569, "hierarchical": 652, "ordering": 576, "quantitative": 354, "temporal": 486}.

`span-resolver-fixtures.json` contains source hashes, counts and rejection records. Fixture construction reads gold ONLY to manufacture exact mention selectors and expected outputs. Runtime resolver and gate receive model_input plus the test candidate, never the case envelope or gold. This validates conversion of well-formed annotations, not a model's extraction or identity accuracy. There were no fixture round-trip mismatches or rejections. Missing model mentions and incorrect semantic labels cannot be detected by this round-trip test. No Benchmark examples or model inference were used.
