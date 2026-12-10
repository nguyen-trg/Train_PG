# Privacy Gateway baseline

This repository evaluates the frozen synthetic ERP benchmark with Qwen2.5-1.5B-Instruct. `Data/` and `Docs/` are source artifacts and are not modified. The benchmark is **not independently semantically reviewed**. Scores, when produced, describe this synthetic candidate only.

## Layout

- `benchmarks/v1/`: copied benchmark and SHA-256 manifest; never train on it.
- `src/privacy_gateway/core.py`: JSONL/schema checks, freeze, prompt construction, private local projection.
- `src/privacy_gateway/evaluation.py`: raw and post-gate local evaluation.
- `kaggle/baseline/runner.py`: standalone Transformers GPU script using a mounted Notebook Output model.
- `scripts/kaggle_run.py`: private input upload, job submit/poll/download, local evaluation.
- `configs/baseline.json`: pinned model and generation configuration.
- `tests/`: local contract and evaluator tests.

## Setup and local checks

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]' kaggle six
.venv/bin/pytest -q
.venv/bin/python scripts/benchmark.py prepare --source Data/smoke-cases.jsonl --output results/smoke-inputs.jsonl
```

The frozen benchmark is already at `benchmarks/v1`. `scripts/benchmark.py freeze` is only for a fresh checkout without that directory; it refuses overwrite. The manifest includes hashes of the benchmark, schemas and prompt contract. `Data/length-report.json` has byte counts, **not model token counts**. The Kaggle script measures actual tokens and fails each over-budget input without truncation.

## Kaggle

Configure Kaggle credentials using its standard environment variables or `~/.kaggle/kaggle.json`; never copy credentials into the repository. A private input dataset containing only `model_input` prompts is created by the CLI. No gold, expected output, execution context, or evaluator is uploaded. The Notebook Output `nguyendio/notebook2f33a9173b` is mounted through `kernel_sources`; the runner refuses to download a replacement model.

If the credential file is in another directory, set `KAGGLE_CONFIG_DIR` to that directory. The credential file should be readable only by its owner (`chmod 600`).

```bash
.venv/bin/python scripts/kaggle_run.py --mode smoke --run-id smoke-001
.venv/bin/python scripts/kaggle_run.py --mode baseline --run-id baseline-001
```

Use `--submit-only` to return after upload/submission and monitor the job yourself with `kaggle kernels status <kernel-ref>`. The job remains active on Kaggle; after it finishes, download output with `kaggle kernels output <kernel-ref> -p results/baseline/<run-id>` and run `scripts/benchmark.py evaluate` locally.

Prompt contract `v1` mirrors the original SFT system prompt. The first real GPU smoke with `v1` generated prose for all 46 tasks, so `configs/prompt-contract-v2.json` adds only explicit JSON output-format instructions. Use `--prompt-version v2` for a new smoke run; the run manifest records its SHA-256. The benchmark JSONL and its v1 freeze stay unchanged. Do not choose prompts using benchmark scores.

Prompt contract `v3` includes the actual task JSON Schema in the system message as a generation guide. The same schemas remain authoritative for local validation after generation. On the pinned tokenizer, maximum v3 input length is 3,212 tokens for benchmark `local_annotation` and 1,635 for `gateway_release`, below the configured 4,096 input-token limit. The schema contains structure and enums only; it contains no case gold. Use `--prompt-version v3` for a new run. An already submitted job keeps its packaged prompt version.

Prompt contract `v4` adds concise business rules from the existing Docs: all 20 entity definitions, token grammar/identity consistency, six relationship groups, policy precedence and local/public abstention. The full task schemas remain in the system message. The pinned tokenizer measured at most 3,991 input tokens for benchmark `local_annotation` and 2,402 for `gateway_release`; v4 uses a 6,144 input-token safety limit. No case gold or evaluator labels enter prompts. Both the prompt contract and semantic guidance file hashes are recorded in each v4 run manifest. Use the same prompt version for Base Model and post-fine-tuning comparisons.

The script refuses an existing run directory and reports each job state in `results/baseline/<run-id>/run-manifest.json`. After download it checks all case-task IDs and runs the evaluator locally. The run produces raw predictions, evaluated predictions, group/type/task/privacy/performance metrics and a report. Use a new run ID for retries. The smoke run uses 23 `Data/smoke-cases.jsonl` cases; the full run uses 617 frozen benchmark cases, both with two tasks per case.

## Contract and limits

Prompts reproduce the system/user structure in SFT samples: `{"task": ..., "input": model_input}`. Kaggle applies the model tokenizer's `apply_chat_template`. `local_annotation` is internal only. `gateway_release` is public output candidate. The local evaluator reads private truth and expected public output; no Kaggle code does.

The runtime privacy gate has only runtime input and parsed prediction. It returns empty DENY unless it can establish safety. It currently cannot verify entity completeness or hidden relationships, so it denies nonempty public release; this is deliberately conservative and will have false refusals. Raw scores stay visible. Deterministic literal and structured-fact leakage checks are partial proxies, and semantic/implicit, cumulative composition, population linkage and Cloud downstream utility remain unmeasured. See [metric definitions](METRICS.md).

The model card at the pinned revision lists Apache 2.0. The runner separately checks that the mounted model has `model_metadata.json` with the exact requested revision and license before inference; a missing or mismatched mount is an explicit failure. No adapters, quantization, server or fine-tuning are used.

## V5 smoke and freeze audit

V5 adds task-specific instructions for required output fields, their valid evidence, references, empty values, and release decisions. It keeps the same JSON Schemas and `{task,input}` user payload. The system instruction differs from the 4,068 original SFT samples, so future training preprocessing should use this V5 prompt builder and save derived messages separately. The source SFT files remain unchanged.

`results/prepared/v5-token-analysis.json` records actual Qwen tokenizer lengths for train, validation, and smoke inputs and completions. The V5 generation limits are 6,144 tokens for `local_annotation` and 5,120 for `gateway_release`; benchmark data was used only to check input context compatibility. The three V4 outputs that reached the 4,096 token limit are listed in that analysis. `results/prepared/v5-preflight.json` records SFT compatibility, 1,234 prompt-isolation checks, budget checks, and hashes.

After a V5 smoke job is submitted and finished, download its raw outputs into its run directory, then run `scripts/review_v5_smoke.py --run-id <run-id>`. This runs the unchanged strict evaluator locally, writes separate diagnostics (including optional Markdown-fence parsing), compares the same 23 cases with V4, and writes `results/baseline/v5-freeze-audit.md`. No repair or fence stripping affects official scores. The freeze decision remains `NOT_READY_FOR_BASELINE` until the real GPU smoke passes technical checks; it does not require a minimum model score. Do not submit the full baseline before reviewing that decision.

## V6 prompt ablation

V6-A reorganizes the instructions into task-specific steps. V6-B uses the identical system prompt and appends two fixed Train-only user/assistant examples per task. Both keep the V5 model and generation settings and the full output schemas. `scripts/v6_preflight.py` records example provenance, prompt hashes and measured chat-template input budgets; `results/prompt-ablation/rendered-prompts/` contains rendered messages. V5 raw predictions and official metrics remain immutable.

V6 uses `src/privacy_gateway/prompt_v6.py`; the frozen V5 `core.py` hash remains unchanged. The original SFT system instruction differs from both V5 and V6. The V6-B examples are copied from Train SFT only and are static for every request of the same task.

To submit the two 23-case GPU smoke jobs, use `scripts/kaggle_run.py --mode smoke --run-id v6a-smoke --prompt-version v6a --output-base results/prompt-ablation --submit-only` and the analogous `v6b-smoke` command. After Kaggle finishes, run `scripts/collect_v6_ablation.py --wait`; it downloads raw outputs, verifies completeness and hashes, performs strict/normalized/component evaluation locally and writes `results/prompt-ablation/prompt-ablation-report.md`. It does not submit a full V6 benchmark.

If Kaggle rejects the notebook push because the weekly GPU quota or concurrent GPU session limit is reached, the prepared private datasets and local packages are retained. Do not rerun `kaggle_run.py` with the same run IDs; run `bash scripts/run_v6_ablation_until_complete.sh` after quota becomes available. It reuses existing packages, polls, downloads, evaluates, and compares. `scripts/collect_v6_ablation.py --wait` now reports pending jobs immediately instead of attempting to query a notebook that was never submitted.

## Local Qwen3.5-0.8B V6 smoke

The [Qwen3.5-0.8B model](https://huggingface.co/Qwen/Qwen3.5-0.8B) is a separate, pinned local experiment. It does not replace the frozen Qwen2.5 baseline or the existing Kaggle V6 runs. Its revision is `2fc06364715b967f1860aea9cf38778875588b17`; the downloaded Safetensors and tokenizer live in ignored `models/qwen3.5-0.8b/`. `scripts/download_qwen35.py` checks the Hugging Face revision, Apache-2.0 license, and LFS SHA-256 before writing a local file-hash manifest. The two variants use the unchanged V6 prompts and smoke cases, the model's own processor chat template, FP16 greedy generation, and the same per-task generation caps. They are evaluated separately from Qwen2.5.

```bash
.venv/bin/python -m pip install -e '.[local-qwen35]'
.venv/bin/python scripts/download_qwen35.py
.venv/bin/python scripts/local_qwen35_smoke.py --variant v6a --preflight-only
.venv/bin/python scripts/local_qwen35_smoke.py --variant v6b --preflight-only
nvidia-smi
.venv/bin/python scripts/local_qwen35_smoke.py --variant v6a
.venv/bin/python scripts/local_qwen35_smoke.py --variant v6b
.venv/bin/python scripts/compare_local_qwen35.py
```

The host RTX 3050 4 GB is visible to `nvidia-smi`; a restricted sandbox may hide `/dev/nvidia*`. Run the smoke commands in a host terminal with CUDA access. A 4 GB GPU may run out of memory for the longest prompt or generation; if that happens, the partial raw output and run manifest remain in `results/local-qwen35/<variant>-smoke/`. To continue an interrupted run with the same model and contract, use `--resume`. The runner refuses changed model hashes, prompts, config, source cases, or evaluator on resume. It never silently truncates input or repairs model JSON. Strict raw and post-gate metrics are in each run's `strict-evaluation/`; `comparison.json` and `comparison.md` compare the paired local smoke runs without mixing model baselines.

## V7 structured output smoke

V7-A appends a schema-derived output shape to the unchanged V6-A instructions and full official JSON Schema, then generates unconstrained. V7-B uses the **same rendered messages** with [XGrammar](https://github.com/mlc-ai/xgrammar/blob/main/docs/start/quick_start.md) 0.2.9 logits masks. The Qwen3.5 model revision, FP16 precision, greedy decoding, seed, per-task generation caps, and 6,144-token input budget stay pinned to the completed local V6-A run. V7 uses only the 23 synthetic smoke cases and never runs the full benchmark.

XGrammar warns that local `oneOf` may behave as `anyOf`. The gateway schema's `allOf/if/then` operation rules are represented as six disjoint group-operation branches in a **derived decoding schema**. The official schemas are never edited and remain the final validators. Grammar controls syntax and part of schema structure; it cannot verify identity, references, offsets, policy or privacy. See `results/structured-output-v7/schema-support-report.json` and `grammar-compatibility-report.json` for tested feature coverage. The V6-A wrapper diagnostic is separate from official V6-A metrics.

```bash
.venv/bin/python -m pip install -e '.[local-qwen35,v7]'
.venv/bin/python scripts/v7_preflight.py
.venv/bin/python scripts/v7_wrapper_diagnostic.py
.venv/bin/python scripts/local_v7_smoke.py --variant v7a --gpu-preflight
.venv/bin/python scripts/local_v7_smoke.py --variant v7b --gpu-preflight
.venv/bin/python scripts/local_v7_smoke.py --variant v7a
.venv/bin/python scripts/local_v7_smoke.py --variant v7b
.venv/bin/python scripts/compare_v7.py
```

The two full smoke commands write `results/structured-output-v7/v7a-smoke/` and `v7b-smoke/` directly. `--resume` continues an interrupted run with the same hashes. `compare_v7.py` requires both complete runs and writes `metrics-comparison.json`, `failure-analysis.json` and `v7-smoke-report.md`. Its six relationship F1 values come from the unchanged evaluator; specialized ranking, quantitative, temporal and hierarchy metrics remain unmeasured. No JSON repair, semantic extraction in Python, fallback to unconstrained decoding, full benchmark or fine-tuning is part of V7.

## Qwen3.5-0.8B full V6-A base model benchmark

`scripts/full_qwen35_baseline.py` freezes the already frozen 617-case synthetic benchmark, Qwen3.5 revision, V6-A prompt and generation configuration, schemas, evaluator and gate by SHA-256. It prepares 1,234 inference inputs without private ground truth and audits actual tokenizer lengths before GPU work. Each case stays with both task contracts in one of 16 sequential shards. A shard writes and hashes each raw prediction immediately; rerunning the same `run-shard --shard N` command resumes from its checkpoint. `merge` rejects missing, duplicate, reordered or hash-mismatched predictions. No older Qwen2.5 results are touched.

```bash
.venv/bin/python -m pytest -q -p no:cacheprovider
bash scripts/run_full_qwen35_baseline.sh
.venv/bin/python scripts/full_qwen35_baseline.py status
```

The output is `results/qwen35-08b-v6a-full/baseline-v1/`. If interrupted, rerun the same `run-shard` command; a completed shard is skipped. Run `merge` and `evaluate` only after all shards finish. The report records strict and component diagnostics separately, raw and post-gate privacy metrics, performance, failures, and N/A reasons for unimplemented semantic or downstream metrics. The frozen evaluator includes the corrected public-fact false-negative denominator from the V7 audit. Do not change any frozen file after `prepare`; use a new `--run-dir` for any separate experiment.

## QLoRA SFT on the frozen V6-A prompt

`scripts/qlora_audit.py` audited all 3,434 Train and 634 Validation samples and generated `results/training/derived/` with assistant-only labels. The longest sequence is 6,630 tokens. No Test or Benchmark sample is used. The local RTX 3050 4 GB failed with the original full-logits loss, but passed all four forward/backward/optimizer preflights after switching to exact masked chunked cross-entropy, FLA linear-attention kernels, CPU activation offload, and CPU placement of the unused vision tower. The local smoke training completed; see `results/training/local-memory-optimization-report.md`.

The local pipeline uses pinned Transformers Trainer, PEFT, bitsandbytes and FLA. It keeps NF4 QLoRA, BF16 compute, text-only rank-8 LoRA (alpha 16, dropout 0.05), micro batch 1, accumulation 8, at most 3 epochs, completion-only loss, gradient checkpointing, dynamic padding, no packing/KV cache, validation-loss early stopping and full-state epoch checkpoints. Local BF16 LoRA is also measured as an experimental comparator, but the training pipeline remains QLoRA. Full training has not been started. After full training, local adapter inference can evaluate retained checkpoints on Validation before final export; Post Fine-tuning Benchmark is a separate phase.

Local reproduction:

```bash
cd '/run/media/trinhnguyen/New Volume/CTIN/PG/Train'
.venv/bin/python scripts/qlora_loss_parity.py
for n in 1024 2048 4096 6630; do
  .venv/bin/python scripts/qlora_vram_preflight.py --length "$n" --loss chunked --offload --vision-cpu
done
.venv/bin/python scripts/qlora_vram_preflight.py --summarize
.venv/bin/python -m pytest -q
# The smoke was already completed. Run full training only after reviewing the local memory report.
```

```bash
cd '/run/media/trinhnguyen/New Volume/CTIN/PG/Train'
mkdir -p -m 700 /tmp/privacy-gateway-kaggle-config
install -m 600 ../kaggle.json /tmp/privacy-gateway-kaggle-config/kaggle.json
export KAGGLE_CONFIG_DIR=/tmp/privacy-gateway-kaggle-config

.venv/bin/python scripts/kaggle_qlora.py submit --mode preflight --run-id qlora-preflight-001
.venv/bin/python scripts/kaggle_qlora.py collect --run-id qlora-preflight-001 --wait
# Continue only if results/training/vram-preflight-kaggle/summary.json says LOCAL_PREFLIGHT_PASSED.
.venv/bin/python scripts/kaggle_qlora.py submit --mode smoke --run-id qlora-smoke-001
.venv/bin/python scripts/kaggle_qlora.py collect --run-id qlora-smoke-001 --wait
.venv/bin/python scripts/kaggle_qlora.py submit --mode full --run-id qlora-full-001
.venv/bin/python scripts/kaggle_qlora.py collect --run-id qlora-full-001 --wait
.venv/bin/python scripts/qlora_validate.py validate-all
.venv/bin/python scripts/qlora_validate.py select
```

After interruption, `collect` downloads any completed epoch checkpoint available from a failed Kaggle job. Submit a new full job with `--resume-checkpoint checkpoint-N` using that checkpoint's local directory name and a new run ID. If a kernel push was rejected after the dataset upload, use `kaggle_qlora.py retry-submit --run-id ...`. Each job records its kernel reference in `results/training/kaggle-jobs/<run-id>/job-manifest.json`; the dataset and notebook remain private. Training and Validation reports must not be interpreted as Post Fine-tuning Benchmark results.
