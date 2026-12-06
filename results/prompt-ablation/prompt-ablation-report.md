# Prompt V6 ablation — prepared, GPU results pending

Decision: **INCONCLUSIVE** until both real V6 smoke jobs finish. No Full Benchmark V6 or fine-tuning has been submitted.

## V5 findings

V5 full baseline returned 0/617 raw JSON parses for local_annotation and 62/617 schema-valid gateway_release outputs. All 617 local raw outputs started with a Markdown fence. On the 23-case smoke control, strict schema-valid counts were 0 local and 8 gateway; removing only an enclosing fence yields 20 local parses but still 0 local schema-valid outputs, and 21 gateway parses with 15 schema-valid. Component diagnostics on V5 smoke found no structurally valid local entity items, so semantic entity/token/relationship quality remains unmeasurable from those outputs. This does not prove the prompt is the sole cause.

On the full V5 run, fence-only normalization yields 579/617 parseable local outputs but still zero local schema-valid outputs; gateway rises from 396/617 raw parses and 62/617 schema-valid outputs to 566/617 parses and 119/617 schema-valid outputs. Component diagnostics still find zero valid local entity items, so the strict zero F1 cannot be attributed solely to Markdown fences. These diagnostics did not alter the frozen V5 official artifacts.

## Controlled changes

V6-A uses a short role instruction, a task-specific sequence of steps, the fixed 20-type taxonomy, token/identity rules, six relationship groups, privacy rules, and the full unchanged output JSON Schema. V6-B has the **same system instruction** and adds two fixed Train-only user/assistant examples for each task. The model, revision, seed, greedy generation, FP16, task-specific output caps, and 6,144-token input cap match V5. No repetition penalty, constrained decoding, JSON repair, or schema changes were introduced.

The 4,068 existing SFT messages use the older 145-character system instruction and the same `{task,input}` user payload. V6 keeps that payload and Qwen chat-template ordering, while its system instruction remains different from the source SFT instruction. No SFT source file was edited.

The Train examples are local_annotation `pg-erp-erp-candidate-v1-train-0458-02` and `pg-erp-erp-candidate-v1-train-0151-03`; gateway_release `pg-erp-erp-candidate-v1-train-0151-03` and `pg-erp-erp-candidate-v1-train-0457-03`. Provenance, SFT line numbers, lineage checks, schema validation and pair SHA-256 values are in `prompt-manifest.json`. No example shares case ID, lineage or exact source document with Smoke, Validation, Test or Benchmark.

## Rendered prompt budget

The pinned Qwen tokenizer SHA-256 matched the GPU model manifest. Across the same 23 smoke cases, maximum rendered input tokens were:

| Prompt | local_annotation | gateway_release |
|---|---:|---:|
| V5 | 4,062 | 2,451 |
| V6-A | 4,021 | 2,442 |
| V6-B | 5,001 | 3,257 |

All are below 6,144 without truncating source documents, policy, schema or examples. Full rendered messages for one smoke case per task/version are in `rendered-prompts/`. `prompt-budget.json` contains distributions.

## Evaluation method and current status

The strict evaluator uses raw outputs unchanged. Normalized evaluation strips only enclosing Markdown fences and whitespace; component evaluation scores only individually valid structures/references and leaves missing or invalid components in full gold denominators. Existing V5 raw predictions and official metrics remain unchanged. V5 full diagnostic artifacts are in `results/diagnostics/baseline-v5/`; V5 smoke control is in `v5-reference/`.

The private inference datasets for V6-A and V6-B have been uploaded, but Kaggle rejected notebook push with `Maximum weekly GPU quota of 30.00 hours reached`. Both jobs are `pending_gpu_quota`; no V6 GPU prediction exists yet. `scripts/resume_v6_ablation.py` reuses the packaged inputs and submits the notebooks after quota becomes available. Then `collect_v6_ablation.py` will check hashes and completeness, run all three evaluation levels, compare per-case changes, and replace this report with a data-based decision. A 23-case synthetic smoke test cannot establish full-benchmark generalization; any V6 candidate should be confirmed on Validation before a future freeze.
