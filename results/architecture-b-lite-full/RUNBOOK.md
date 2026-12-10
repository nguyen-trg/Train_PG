# Frozen B-Lite full base-model benchmark

B-Lite v1 is the official experimental architecture. Prompt engineering is stopped. The final configuration applies the approved EOS IDs `[248044,248046]`, padding ID 248046, and otherwise retains model revision, FP16/greedy/non-thinking/seed/batch size and caps. Existing source schemas, resolver, codec, Policy Engine, Evaluator V2 and fail-closed gate are unchanged.

The default run has been CPU-prepared and frozen at `results/architecture-b-lite-full/baseline-v1/`: 617 cases, 644 documents, 1,234 runtime-only inputs, 16 case-preserving shards. No GPU benchmark inference has been run by the coding session. See `baseline-v1/freeze-compatibility-report.md` and its verification artifacts.

Run in the local CUDA terminal:

```bash
cd '/run/media/trinhnguyen/New Volume/CTIN/PG/Train'
CUDA_VISIBLE_DEVICES=0 bash scripts/run_full_architecture_b_lite_baseline.sh
```

Repeat **the same command** after interruption; no `--resume` flag is needed. Completed shards are hash-verified and skipped. The command completes outstanding GPU work, merges, evaluates and stops. It does not retrain, tune prompts, increase caps, or run another experiment.

Final report after completion:

```text
results/architecture-b-lite-full/baseline-v1/architecture-b-lite-baseline-report.md
```

Check progress without new inference:

```bash
.venv/bin/python scripts/full_architecture_b_lite_baseline.py status
```

Run one shard (indices 0–15), or finish merge/evaluation independently:

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/full_architecture_b_lite_baseline.py run-shard --shard 0
.venv/bin/python scripts/full_architecture_b_lite_baseline.py merge
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/full_architecture_b_lite_baseline.py evaluate
```

A fresh independent repeat must have a new run directory; the default frozen run is never overwritten:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_full_architecture_b_lite_baseline.sh --run-dir results/architecture-b-lite-full/baseline-v2
```

Freeze is verified before each shard/merge/evaluation: source benchmark and manifest, rendered inputs, code/config/schema snapshots, model/tokenizer files, approved smoke/EOS evidence, package versions and chat template. Hardware/software must match the first GPU shard. Changed frozen code/config/model/data requires a new run and explicit review; it cannot be forced into a resume.

Each shard keeps append-only raw predictions and generated token IDs committed before decode. Every raw result and token attempt is hashed; checkpoint files are atomically replaced. A complete durable tail ahead of the checkpoint can be verified/adopted; orphan token attempts are preserved. A torn JSONL line, modified committed prefix, wrong shard/token binding or failed hash causes an explicit integrity failure. No raw truncation, bracket repair or silent data loss is performed.

Recorded runtime failures stop the current execution and remain in the raw data. Resume continues unsaved tasks; it does not silently retry a recorded failure. This avoids selecting away failed predictions. A completed run with recorded runtime failures is explicitly reported with technical failures and full denominators. JSON/schema/adapter/resolver/truncation model-quality failures do not stop generation or impose a benchmark score threshold.

Artifacts:

- `contract-manifest.json`, `freeze-manifest.json`, `freeze-seal.json`, `input-token-audit.json`, `inference-inputs.jsonl`, `frozen/`: exact experimental contract and snapshots.
- `shards/s00/` through `shards/s15/`: raw predictions, pre-decode token journals, effective generation overrides, checkpoint/state hashes; lock files prevent concurrent writes to one shard.
- `merged/`: original raw rows preserved byte-for-byte in benchmark order, all token attempts, termination telemetry and merge hashes.
- `evaluation/`: separate `raw-metrics.json`, `diagnostic-metrics.json`, `official-metrics.json`, `post-gate-metrics.json`, performance/termination metrics, full summary, failure analysis, resolved local outputs, post-gate outputs, report and evaluation hashes.
- Root `architecture-b-lite-baseline-report.md`: verified copy of the final report. Derived incomplete `.pending` merge/evaluation directories may be rebuilt; original shard/raw data is never deleted.

Model validity is measured, not required to be 100% before benchmark evaluation. Gold remains offline-only for scoring. No trusted evidence is created: public release remains BLOCKED by Trusted Runtime Verifier and the gate stays fail-closed. Nonexact facts, confirmed unauthorized facts and unverified disclosures are separate. Implicit/semantic/composition leakage and downstream Cloud utility are not certified. Benchmark labels are synthetic without independent semantic review.

After the report, stop. No further prompt engineering, EOS tuning, fine-tuning or automatic follow-on run is authorized by this script.
