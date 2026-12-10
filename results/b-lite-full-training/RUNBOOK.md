# Full B-Lite QLoRA — local GPU run

Prepared on 2026-12-08. Passed real smoke evidence was checked, including memory, save/load/resume, tiny learning and generation checks and checkpoint hashes. **236/236 CPU tests pass** (`results/b-lite-full-training-cpu-suite.xml`). CPU preparation sealed `full-v1/` with all 3,434 Train / 634 Validation samples, runtime-only inputs for all 317 Validation cases, actual tokenizer budget checks, unchanged config, provenance and selection rule. GPU full training has **not** been executed in the implementation session.

Run:

```bash
cd '/run/media/trinhnguyen/New Volume/CTIN/PG/Train'
CUDA_VISIBLE_DEVICES=0 bash scripts/run_b_lite_full_training.sh
```

This command runs:

1. Full QLoRA training from a **new adapter initialized from the frozen base**. It never initializes from smoke or checkpoint-430. All epoch checkpoints are retained, with epoch evaluation and loss-based early stopping (maximum 3 epochs, patience 2, threshold 0.001).
2. FP16 frozen B-Lite generation on all 317 Validation cases / 634 predictions **for each retained checkpoint**, in fresh processes. No Benchmark is loaded. Validation inference can take longer than training because each checkpoint gets a full generation pass with the original caps.
3. Frozen Evaluator V2 metrics, separate raw/diagnostic/official/post-gate outputs, comparison and final adapter selection using the pre-existing selector. It stops after selection.

After an interruption:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_b_lite_full_training.sh --resume
```

Resume uses only the latest complete checkpoint of this full run. Adapter tensors, optimizer state, scheduler step, Trainer step and early-stopping state are checked. RNG is restored by Trainer. Epoch-only checkpointing can replay work after the last saved epoch. If interruption happened before any epoch checkpoint, `--resume` restarts from the fresh base and records the new attempt. Completed training and Validation checkpoints are skipped after integrity verification. Accepted failed inference records are preserved and never silently retried; technical inference failures block selection.

Incomplete checkpoint files, torn JSONL, changed hashes or different GPU/software/configuration fail closed. They are preserved rather than repaired or discarded. For a clean independent run, keeping old artifacts:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_b_lite_full_training.sh --run-id full-v2
```

Inspect status/report without GPU training:

```bash
.venv/bin/python scripts/b_lite_full_training.py status
```

Optional phase commands for the same sealed run:

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/b_lite_full_training.py train
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/b_lite_full_training.py train --resume
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/b_lite_full_training.py validate --checkpoint checkpoint-430
.venv/bin/python scripts/b_lite_full_training.py select
```

`checkpoint-430` in that example is the **new full-v1 checkpoint**, if saved. The CLI only accepts checkpoint names from this run; it cannot take the historical checkpoint-430 path. The main shell command discovers actual saved checkpoint names automatically.

Outputs under `results/b-lite-full-training/full-v1/`:

- `run-contract.json`, `contract-seal.json`, unchanged config copy, actual input-token audit and Validation inputs; source/dataset hashes are transitively bound through the verified preparation manifest.
- `training-manifest.json`, `training-history.jsonl`, `loss-curves.svg`, `gpu-environment.json`, epoch `checkpoints/`, `checkpoint-registry.json` and integrity events.
- `validation/checkpoint-*/`: durable raw predictions, pre-decode generated IDs and termination, generation config, failure analysis, full metrics, separate raw/diagnostic/official/post-gate metrics and file hash manifests.
- `checkpoint-comparison.json`, `validation-metrics.json`, `adapters/final/` with base/adapter/config/provenance manifest, `final-selection-seal.json` and `b-lite-training-report.md`.

The smoke training configuration and backend stay unchanged. Epoch/save/early-stopping settings implement the already approved full-training configuration rather than the short diagnostic step horizon. Training computes in the smoke GPU's BF16/NF4 configuration. Validation inference uses FP16 base plus FP16 adapter, greedy/non-thinking decoding and frozen EOS `[248044,248046]`, matching the frozen baseline generation configuration; no quantized-inference fallback is added.

Selection preserves `qlora_validate.choose` unchanged: candidates with higher literal leakage than best-loss need both improved semantic score and public-fact recall; eligible candidates follow its original ordering. B-Lite semantic score uses **official atomic** entity F1 plus mean six-group official exact-fact F1. Diagnostic partial projections do not decide official task quality. No numerical score/privacy cutoff is tuned. Raw decision accuracy, nonexact facts, confirmed unauthorized facts and unverified disclosures are reported separately. Model-quality failures do not prevent evaluation; technical failures prevent selection. Best-loss and best-task are reported separately.

The frozen gate receives no trusted evidence and remains fail-closed. Trusted Runtime Verifier is still unresolved; final adapter selection does not grant public release authorization. No Post Fine-tuning Benchmark is run. Do not modify pinned components/configuration once a run is sealed.
