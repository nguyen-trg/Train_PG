# QLoRA training data audit

Decision: **READY_FOR_TRAINING**.

Derived train and validation artifacts use the frozen V6-A prompt, official Qwen3.5 chat template and unchanged SFT assistant JSON. Source Data/ and Docs/ were not edited.

| Split | Cases | Samples | Sequence p50 | p90 | p95 | p99 | Max | Prompt max | Completion max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 1717 | 3434 | 3852 | 4334 | 4501 | 6264 | 6630 | 3992 | 2643 |
| validation | 317 | 634 | 4115 | 5892 | 6168 | 6406 | 6518 | 4008 | 2586 |

Samples above the configured 6,630-token maximum: train 0/3,434; validation 0/634. Samples above the older 6,144-token budget: train 51, validation 34. No sample is truncated by the training pipeline.
All 4,068 source assistant JSON outputs match the corresponding dataset cases and validate against their task schemas. Both tasks are balanced within each split. Train/validation case IDs, lineage IDs and exact source text are isolated.
The derived full sequence is a prefix-matched chat template completion ending at the assistant EOS. Prompt labels are masked with -100; assistant JSON and EOS remain in the loss. No sample is truncated or discarded.
Dataset semantic correctness was not independently reviewed. Actual GPU memory viability requires a QLoRA smoke test; no benchmark or test case enters training or checkpoint selection.
