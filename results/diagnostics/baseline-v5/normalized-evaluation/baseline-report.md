# Base Model benchmark report

Synthetic candidate benchmark; no independent semantic review.

Cases: 617; expected tasks: 1234; received unique tasks: 1234; duplicate keys: 0.

Successful inference tasks: 1234; model quality interpretable: True.

## Quality

Entity typed micro F1: 0.0; entity macro F1: 0.0.
Coreference pairwise F1: 0.0.
Tokenized text exact rate: 0.0.
Raw policy decision accuracy: 0.04862236628849271; after gate: 0.6207455429497569.
Public fact F1: 0.0; deterministic utility proxy recall: 0.0.

## Six relationship groups

| Group | Local F1 | Released fact F1 |
|---|---:|---:|
| entity | 0.0 | 0.0 |
| ordering | 0.0 | 0.0 |
| quantitative | 0.0 | 0.0 |
| temporal | 0.0 | 0.0 |
| hierarchical | 0.0 | 0.0 |
| cross_reference | 0.0 | 0.0 |

## Privacy, output validity and performance

Raw protected literal leak rate: 0.8379254457050244; unauthorized structured fact case rate: 0.18314424635332252.
Gateway JSON parse rate: 0.9173419773095624; schema valid rate: 0.19286871961102106.
Mean latency seconds: 52.397428549289266; output tokens per second: 19.772364758654003; peak GPU VRAM bytes: 5235666944.
Failures: 1115 (see failures.jsonl).

## Limits

The runtime gate fails closed for nonempty public releases because entity completeness and implicit relationship safety cannot be certified from model output alone. Raw and gated scores are separate.
Cloud downstream accuracy, semantic/implicit leakage, cumulative composition attacks and human semantic accuracy were not measured. Exact public fact recovery is a utility proxy only.
