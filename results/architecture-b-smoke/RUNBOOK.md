# Architecture B base-model smoke runner

GPU inference has **not** been run by the coding session. Only CPU tests, input/model-file verification and tokenizer preflight have run. There is no B smoke score or smoke conclusion yet.

From the repository root, run in the local terminal with CUDA access:

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/architecture_b_smoke.py run
```

The runner verifies the existing local base weights and unchanged Qwen revision `2fc06364715b967f1860aea9cf38778875588b17`; it never downloads a model or loads checkpoint-430. GPU capacity must be in the 4 GB class. FP16, batch size 1, seed 61201, greedy decoding, no thinking, 6144 input tokens, 6144 local / 5120 gateway output tokens match the pinned V6-A configuration. It uses no grammar constraints or gold repair.

CPU preflight can be repeated independently:

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/architecture_b_smoke.py preflight
```

Observed preflight maximums: local 4045, gateway 2365 tokens. The same historical 23-case smoke file is retained unchanged. Its Train IDs match the current Train split, but its text/policy/query variants are older. This provenance difference is recorded; no Benchmark records are parsed or used. The A raw smoke file and model/config/source hashes must match before B starts.

An interrupted unchanged run can continue:

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/architecture_b_smoke.py run --resume
```

Resume validates configuration, source, rendered prompts, model files, component code, software/GPU and committed raw record hashes. Raw JSONL must be a valid ordered prefix. A torn JSONL line causes an explicit refusal; no automatic raw repair occurs. Saved failed tasks remain failures and are not silently retried. To repeat a failed task in a fresh experiment, use a new child run directory such as `--run-dir results/architecture-b-smoke/base-v2`; preserve the prior run.

Default output directory: `results/architecture-b-smoke/base-v1/`:

- `raw-predictions.jsonl`: append-only generated records, timings, truncation and VRAM.
- `inference-inputs.jsonl`: only runtime prompt payloads, no gold or local prediction feedback.
- `architecture-b-smoke-report.md`: real measurements, A/B comparison, conclusion.
- `metrics.json`: representation-specific and comparable metrics, raw/public gate separation.
- `failure-analysis.json`: parse/schema/resolver/inference failures and blockers.
- `resolved-predictions.jsonl`: whole official local outputs or atomic failures.
- `post-gate-predictions.jsonl`: public gate results and offline disclosure diagnostics.
- `run-manifest.json`, `input-token-audit.json`, `effective-generation-config.json`: provenance/configuration.

GPU/model-loading failure or interruption after run preparation produces a partial report with missing-case denominators and a blocker; it never claims successful inference. If code, model or source changes, use a new run directory rather than forcing resume.

Existing raw outputs can be evaluated again without GPU generation:

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/architecture_b_smoke.py evaluate
```

The evaluator reads private labels only for offline scoring. The runtime resolver and gate receive only runtime input/prediction. No trusted evidence is supplied. The independent gateway generation task intentionally retains the V6-A prompt; the local task uses the new B mention-text prompt. This is a gate-only public smoke, not a demonstrated full-public-pipeline release with verified bindings. All nonempty public release remains fail-closed.

Overall status is `BLOCKED` while Trusted Runtime Verifier is unresolved. The report separately records extraction `READY_FOR_VALIDATION` or `NEEDS_REVISION`, with criteria declared in code: complete records, no generation failures/truncation, schema-valid outputs and atomic resolver success. No metric threshold is tuned using smoke scores. Zero confirmed unauthorized findings is not proof of no violations. Semantic and composition leakage remain unmeasured. No Validation run, fine-tuning or Full Benchmark follows automatically.
