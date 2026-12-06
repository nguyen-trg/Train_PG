# Baseline execution status

Status: **GPU smoke v4 evaluated; full baseline not yet run**.

The local Kaggle CLI is version 2.2.5. Authentication was supplied through a user-provided `kaggle.json` outside the repository. The Notebook Output is accessible and includes model, tokenizer and metadata files. The pinned revision and Apache 2.0 license were verified from those files.

Smoke run `smoke-001` completed on Tesla T4 with Qwen/Qwen2.5-1.5B-Instruct at the requested revision. It produced all 46 expected records, but all 46 have an `AttributeError` before generation because Transformers 5.20.2 returned `BatchEncoding` from `apply_chat_template` and the submitted runner tried `.shape` on it. Successful inference tasks: 0; output tokens: 0. Evaluator outputs are retained under `results/baseline/smoke-001/`; their zero task scores are runtime failures, **not model-quality results**.

The runner now extracts `input_ids` from mapping outputs and reports the failure stage. The completed `smoke-004` run produced 46/46 inference outputs on Tesla T4, with no runtime failures or truncations. However, all 46 outputs were prose rather than JSON; raw gateway output leaked exact protected literals in 12/23 cases, while the fail-closed gate denied all public releases. Its local evaluator results and `smoke-review.md` are saved in `results/baseline/smoke-004/`.

Prompt contracts v2 and v3 added format guidance and full JSON Schema; v4 added taxonomy, token, identity, relationship and policy rules without modifying benchmark data. Fifteen local tests pass. Job `nguyendio/privacy-gateway-smoke-smoke-006` completed and its files were downloaded. It has 46/46 generated outputs, but 0/46 schema-valid outputs, 3 truncated outputs and exact protected-literal leakage in all 23 raw gateway_release cases. The local evaluator and `smoke-review.md` are saved in `results/baseline/smoke-006/`. The fail-closed gate denied all public releases. The full 617-case benchmark has not been submitted. See `results/baseline/v4-freeze-audit.md` for the six-factor audit.

Completed local artifacts:

- `benchmarks/v1/benchmark.jsonl` and `manifest.json`: 617 cases, 644 documents, SHA-256 `3b7ccbfc84b9376cd8042bc248d261c8881b9e511c44b4dd478a619e19d0cfa8`.
- `results/prepared/smoke-inputs.jsonl`: 46 case-task inference inputs.
- `results/prepared/benchmark-inputs.jsonl`: 1,234 case-task inference inputs.
- 15 local automated tests pass; full benchmark oracle check yields 1.0 for applicable entity, public fact and six group F1 metrics. Oracle outputs were temporary local test data and are **not** Base Model results.

The v4 output-contract failure must be addressed or explicitly accepted as part of an invalid-output baseline before spending GPU quota on the full benchmark. The benchmark remains a synthetic candidate without independent semantic review.
