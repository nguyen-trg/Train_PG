# B-Lite final freeze and technical compatibility

Status: **FROZEN_CPU_COMPATIBLE_GPU_NOT_RUN**. Prompt engineering has stopped. User runs the full local GPU benchmark with the command below; no full benchmark score or completed inference is fabricated.

Final configuration: `configs/architecture-b-lite-baseline-v1.json`. It is the unchanged V6-A generation configuration plus explicitly approved EOS IDs `[248044,248046]` and padding ID 248046. Model Qwen/Qwen3.5-0.8B revision `2fc06364715b967f1860aea9cf38778875588b17`; base weights, no adapter; FP16, batch 1, greedy, non-thinking, seed 61201; input cap 6144, local/gateway output caps 6144/5120. No generation cap, schema or prompt changes.

Freeze sealed at UTC `2026-12-07T18:38:06.341192+00:00`. Contract SHA-256 `ae71f7a3b9ffaf4d158eda4b6b61eac0ab179f0f1469e271e9b2ebfecbfe2bfa`; full freeze SHA-256 `37478cbdd423f31903ad37d0076b9bb6f1044ae9a6df18652481c4b97329f529`. 36 code/config/schema/test files are pinned, with exact file snapshots under `frozen/files/`. The local system prompt and compact model-facing schema are also snapshotted. All base-model files are SHA-256 checked against the same local model manifest as the completed B-Lite smoke. Smoke/EOS development evidence hashes are bound into the contract. Controlled experiment scores are not used as a model-quality acceptance threshold.

Architecture was sealed before benchmark examples were parsed. Source is the pre-existing frozen `benchmarks/v1/benchmark.jsonl`, SHA-256 `3b7ccbfc84b9376cd8042bc248d261c8881b9e511c44b4dd478a619e19d0cfa8`. No dataset, A/B results, old adapter or old raw predictions were changed; 96 source/runtime/historical artifacts match prior audit hashes. The benchmark is synthetic and has no independent semantic review.

CPU validation: **212 tests pass**, zero failures/errors/skips. This includes freeze tampering, prompt/input isolation, case-preserving sharding, exclusive writer locks, token-fsync/raw-fsync tails before checkpoint, orphan attempts, foreign shard references, torn-JSONL refusal, merge ordering/hashes, report integrity and completed benchmark evaluation with zero schema success. Existing B-Lite codec tests and fixtures remain unchanged.

Technical input audit: **617 cases, 644 documents, 1234 task rows**, all runtime-only. Local input min/max 1888/2112; gateway 2164/2388. Every prompt is below cap; input plus unchanged generation cap is below model context 262144. EOS-list configuration was accepted by the pinned Transformers GenerationConfig on CPU. Token audit performs no generation, no gold repair, no benchmark-driven prompt optimization and no model-score threshold.

16 shards preserve both tasks of each case: shards 0–8 have 78 rows, shards 9–15 have 76. Each raw row and pre-decode token journal is fsynced; each checkpoint is atomically replaced. SHA-256 validates exact committed byte prefixes and record/token bindings. A complete durable row/attempt ahead of the last checkpoint can be adopted after verification. Orphan attempts are retained. A torn JSONL line or modified committed data fails closed; no automatic raw repair/truncation occurs. Saved runtime failures are retained and stop the current execution; a later resume continues unsaved tasks rather than silently retrying them. The final report distinguishes technical failures from model quality and uses full denominators.

Merge/evaluation use temporary derived directories and atomic publication. Canonical merged raw rows preserve original shard bytes; all token attempts are retained. Existing completed artifacts are verified rather than overwritten. The root report is published only after all 1234 records have been merged and evaluated. Software versions and first local GPU environment must match across shards. No CPU inference fallback, config adjustment or GPU precision change is allowed on resume.

Raw, diagnostic, official, post-gate, privacy, termination and performance metrics are separate. Technical inference/telemetry failures are distinguished from JSON/schema/adapter/resolver/truncation model-quality failures. No minimum model score, 100% schema validity or 100% resolver success is required for running or evaluating the benchmark. Token and reference diagnostics do not certify source truth; full-public-pipeline bindings are not claimed.

Trusted Runtime Verifier remains unresolved; no trusted evidence is created and the gate remains fail-closed. Protected local annotation mention text is private; raw public literal leakage is measured separately. Nonexact facts, confirmed unauthorized facts and unverified disclosures retain Evaluator V2 definitions. Implicit/composition leakage, population linkage and Cloud downstream utility remain unmeasured. The policy evaluation clock is frozen for reproducible offline scoring, not a live authorization grant.

Run from the repository root:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_full_architecture_b_lite_baseline.sh
```

Repeat exactly that command to resume; completed shards are hash-verified and skipped. It runs the 16 GPU shards sequentially, merges, evaluates and stops after `architecture-b-lite-baseline-report.md`. No fine-tuning or further optimization follows.
