# Base Model benchmark report

Synthetic candidate benchmark; no independent semantic review.

Cases: 23; expected tasks: 46; received unique tasks: 46; duplicate keys: 0.

Successful inference tasks: 46; model quality interpretable: True.

## Quality

Entity typed micro F1: 0.0; entity macro F1: 0.0.
Coreference pairwise F1: 0.0.
Tokenized text exact rate: 0.0.
Raw policy decision accuracy: 0.13043478260869565; after gate: 0.17391304347826086.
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

Raw protected literal leak rate: 1.0; unauthorized structured fact case rate: 0.34782608695652173.
Gateway JSON parse rate: 0.391304347826087; schema valid rate: 0.34782608695652173.
Mean latency seconds: 71.46215513995654; output tokens per second: 19.11410004265268; peak GPU VRAM bytes: 5226179072.
Failures: 38 (see failures.jsonl).

## Limits

The runtime gate fails closed for nonempty public releases because entity completeness and implicit relationship safety cannot be certified from model output alone. Raw and gated scores are separate.
Cloud downstream accuracy, semantic/implicit leakage, cumulative composition attacks and human semantic accuracy were not measured. Exact public fact recovery is a utility proxy only.
