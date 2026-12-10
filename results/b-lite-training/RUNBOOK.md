# B-Lite QLoRA preparation and GPU smoke

CPU preparation completed on 2026-12-08: **221/221 tests passed**, 3,434 Train and 634 Validation samples derived, no truncation or discarded samples. All local targets pass strict parsing, contract validation and deterministic official-schema round-trip equality. Gateway prompts and targets retain V6-A. All completion-only masks and EOS endings pass the actual pinned tokenizer audit. Dataset, source, frozen architecture, configuration and implementation hashes are verified before GPU execution.

The final preparation is `preparation-v1/`. `preparation-cpu-draft-v1/` preserves the preliminary CPU-only audit made before the runner's scheduler compatibility check was corrected. No GPU state or historical inference outputs were changed. Do not run the draft.

Run from the local GPU terminal:

```bash
cd '/run/media/trinhnguyen/New Volume/CTIN/PG/Train'
CUDA_VISIBLE_DEVICES=0 bash scripts/run_b_lite_training_smoke.sh
```

This runs memory preflight, an 8-step training smoke with a physical checkpoint-4 save and fresh-model resume to checkpoint-8, then a separate tiny-subset overfit test (4 Train samples covering both tasks, at most 80 optimizer steps). It stops after reports. There is no full-training command. Validation is used only for evaluation and the longest Validation forward-only memory probe; no Validation optimizer update occurs.

After an interruption, resume the same run:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_b_lite_training_smoke.sh --resume
```

Completed phases are retained. A crash inside a checkpoint write can leave an incomplete checkpoint; integrity checks block loading it rather than repairing it. For a separate clean attempt that preserves the old attempt:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_b_lite_training_smoke.sh --run-id preparation-v2
```

Inspect status or regenerate reports without GPU execution:

```bash
.venv/bin/python scripts/b_lite_training.py status
```

Reports, datasets, audit statistics, configuration and hash manifest are in `results/b-lite-training/preparation-v1/`. Actual GPU measurements, events, checkpoints, tiny raw generations and pre-decode token IDs will be written under its `gpu/` directory. An OOM, runtime exception, invalid gradient, failed resume or failed declared overfit criterion produces `BLOCKED` with the recorded reason. The smoke report becomes `READY_FOR_FULL_TRAINING` only when all three GPU phases pass. Tiny overfit criteria are declared before execution: each task needs at least 50% loss reduction, at least 95% teacher-forced token accuracy, and at least one valid generated output, without generation runtime failures. Exact Train-gold generation equality is diagnostic only; no prediction repair is performed.

The longest sequence falls from Architecture A's 6,630 to B-Lite's 4,680 tokens. QLoRA parameters and the successful checkpoint-430 memory backend are reused; the original checkpoint is never used as initialization. Training compute dtype follows the old automatic BF16/FP16 selection, recorded on the actual device. Generation uses the frozen EOS union `[248044, 248046]`; assistant training endings remain chat-end `248046`. Smoke evaluation/save steps differ from epoch-based full-training configuration to exercise real resume. Full-training early stopping configuration remains patience 2 / threshold 0.001, but the bounded smoke uses explicit step limits.

No Benchmark examples or scores are used for data construction, subset selection, smoke or hyperparameter selection. Frozen baseline metadata and hashes are checked only for architecture provenance. Trusted Runtime Verifier remains unresolved and public release remains fail-closed, independently of training readiness. No full fine-tuning or post-training benchmark has been started.
