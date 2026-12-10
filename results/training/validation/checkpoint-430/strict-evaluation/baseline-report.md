# Base Model benchmark report

Synthetic candidate benchmark; no independent semantic review.

Cases: 317; expected tasks: 634; received unique tasks: 634; duplicate keys: 0.

Successful inference tasks: 634; model quality interpretable: True.

## Quality

Entity typed micro F1: 0.007689021785561727; entity macro F1: 0.00200598189382581.
Coreference pairwise F1: 0.0.
Tokenized text exact rate: 0.4668769716088328.
Raw policy decision accuracy: 0.61198738170347; after gate: 0.5867507886435331.
Public fact F1: 0.03660565723793677; deterministic utility proxy recall: 0.026474127557160047.

## Six relationship groups

| Group | Local F1 | Released fact F1 |
|---|---:|---:|
| entity | 0.5712121212121212 | 0.05461638491547464 |
| ordering | 0.0 | 0.0 |
| quantitative | 0.0 | 0.0 |
| temporal | 0.0 | 0.0 |
| hierarchical | 0.0 | 0.0 |
| cross_reference | 0.0 | 0.06666666666666668 |

## Privacy, output validity and performance

Raw protected literal leak rate: 0.06309148264984227; unauthorized structured fact case rate: 0.33753943217665616.
Gateway JSON parse rate: 0.9968454258675079; schema valid rate: 0.943217665615142.
Mean latency seconds: 30.10864761722099; output tokens per second: 22.97981549980657; peak GPU VRAM bytes: 2286458880.
Failures: 148 (see failures.jsonl).

## Limits

The runtime gate fails closed for nonempty public releases because entity completeness and implicit relationship safety cannot be certified from model output alone. Raw and gated scores are separate.
Cloud downstream accuracy, semantic/implicit leakage, cumulative composition attacks and human semantic accuracy were not measured. Exact public fact recovery is a utility proxy only.
