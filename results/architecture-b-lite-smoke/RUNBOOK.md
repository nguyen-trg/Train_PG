# Architecture B-Lite v1 — local GPU runbook

The coding session ran CPU tests, tokenizer preflight and label-derived codec fixtures only. **No B-Lite GPU inference, raw prediction, model-quality score or completed smoke conclusion has been fabricated.**

From the repository root in the CUDA-enabled local terminal:

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/architecture_b_lite_smoke.py all
```

This runs two separately versioned phases, then stops:

1. `base-v1/`: exactly the same 23 historical smoke cases × two tasks = 46 predictions. Qwen/Qwen3.5-0.8B at revision `2fc06364715b967f1860aea9cf38778875588b17`; base weights only, FP16, greedy, seed 61201, batch 1, non-thinking. Input cap 6144; local/gateway output caps 6144/5120. Model EOS 248044 is inherited unchanged and pad override 248046 is unchanged. Local uses the reviewed B-Lite prompt; independent gateway keeps V6-A.
2. `eos-development-v1/`: six fixed current Train fixtures, excluded from the historical smoke IDs, selected in source order from runtime policy group coverage. Both tasks × two arms = 24 predictions. Control EOS `[248044]`, variant `[248044,248046]`; only the eos_token_id argument differs. Known configuration mismatch motivates this experiment; actual emitted-token behavior is measured rather than assumed. Each arm uses the same prompt, model, padding, precision, seed and generation caps.

Main output: `results/architecture-b-lite-smoke/base-v1/architecture-b-lite-smoke-report.md`. It compares A/B/B-Lite with newly versioned strict parsing and unchanged downstream scorer/Policy Engine/Evaluator V2/gate. A/B historical files remain untouched.

For an unchanged interrupted run:

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/architecture_b_lite_smoke.py all --resume
```

Resume checks source/code/model/prompt/software/GPU, prediction prefixes, per-record digests, full raw hashes at evaluated checkpoints, token IDs and termination links. A torn JSONL line is rejected; it is never automatically repaired. Token journal attempts without a committed prediction are retained as orphan attempts and a later attempt gets its own index. Saved runtime failures remain failures; they are not silently retried. If a runtime failure was saved and a clean experiment is needed, choose a new independent run ID:

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/architecture_b_lite_smoke.py all --run-id v2
```

Individual commands (same `--run-id` when relevant):

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/architecture_b_lite_smoke.py preflight
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/architecture_b_lite_smoke.py run
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/architecture_b_lite_smoke.py eos-experiment
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/architecture_b_lite_smoke.py evaluate
```

`run` creates the main smoke report without waiting for EOS development results. `eos-experiment` requires a technically completed main smoke, writes separate development results, and refreshes the main recommendation/report. `evaluate` performs no new generation. Existing run folders cannot be overwritten; resume requires an unchanged contract and code.

## Artifacts after actual generation

Each phase keeps `raw-predictions.jsonl`, `inference-inputs.jsonl`, run manifest, token audit and loaded generation config. Main additionally writes `metrics.json`, `failure-analysis.json`, `resolved-predictions.jsonl`, `post-gate-predictions.jsonl`, `architecture-b-lite-smoke-report.md` and `proposed-final-configuration.json`. Development writes `controlled-eos-report.md`, metrics/failure analysis for both arms and paired prefix checks.

`generated-token-ids.jsonl` is fsynced **before decode**, with generated IDs, positions of 248044/248046, last token, configured EOS, termination reason, continuation after first chat-end, record index, attempt and digest. Positions are zero-based indices within completion tokens. `termination-telemetry.jsonl` is a derived view. A decode failure still preserves IDs. `raw_output_with_special_tokens` is retained after decoding in addition to the comparable skip-special-tokens output. Historical A/B token IDs are unavailable and are never reconstructed.

Metrics cover lengths, strict JSON/schema validity, adapter/resolver success, lexical repetition/duplicate keys, truncation, mention and exact-span entities, tokenization/identity/references, all six local/public fact groups, raw/post-gate privacy, latency, throughput and peak allocator/reserved VRAM. Lexical repeated subobjects can be legitimate references; that counter is diagnostic. End-to-end latency includes the new durable telemetry I/O, which is also timed separately; historical telemetry fields that do not exist remain N/A.

## Readiness and recommendation

Technical readiness requires complete provenance-checked inference and valid telemetry with no runtime exceptions. JSON/schema/adapter/resolver/truncation failures caused by model output are quality measurements; 100% model validity is **not** a benchmark eligibility requirement. Public release remains separately BLOCKED by missing Trusted Runtime Verifier, and fail-closed gate is unchanged. Raw protected local mention strings are private annotations, not public leakage.

A final EOS recommendation uses the independent development experiment: complete technical execution, identical paired token prefixes, elimination of observed continuation after chat-end, and no decrease in strict JSON/schema/adapter/resolver success counts across either task. These are small-development-set observations, not a privacy/generalization certificate. If those criteria fail, retain original EOS. Recommendation is written to a NEW JSON file and never applied automatically to main smoke, frozen configs, raw predictions or historical baselines.

No trusted evidence is created. No fine-tuning, Validation inference or Full Benchmark is executed. The all command stops after reports; any subsequent evaluation campaign requires a separate instruction.
