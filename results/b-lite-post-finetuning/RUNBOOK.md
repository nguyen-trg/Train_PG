# B-Lite Post Fine-tuning Benchmark

CPU implementation/preparation completed: **249/249 tests passed**, including 13 new tests for metrics, frozen clock/input integrity, activation proofs and recovery. JUnit: `results/b-lite-post-finetuning-cpu-suite.xml`. Historical 1,234 base predictions replayed through the unchanged frozen evaluator and matched the saved base metrics exactly. Final adapter/selection hashes verified. **No post fine-tuning GPU inference has been run in this implementation session.**

Prepared/sealed output: `results/b-lite-post-finetuning/benchmark-v1/`; 617 cases, 644 documents, 1,234 inputs, 16 shards. Same policy clock as Base: `2026-12-07T18:38:06.341192+00:00`. Configuration, tokenizer inputs/audit, dataset, architecture, schemas, scorer, policy/gate and selected final adapter are bound to frozen provenance before inference. No Test examples are loaded.

Run from this repository (current mount is `New Volume`):

```bash
cd '/run/media/trinhnguyen/New Volume/CTIN/PG/Train'
CUDA_VISIBLE_DEVICES=0 bash scripts/run_b_lite_post_benchmark.sh
```

**Resume: run the exact same command again. There is no `--resume` flag.** Completed shards are integrity-checked and skipped; partial shards continue after verified raw/token prefixes. Torn lines, modified hashes or missing provenance stop the run; no raw output is repaired or silently retried. Durable orphan token attempts remain preserved. State renames are directory-fsynced. Interrupted derived evaluation/comparison staging is moved to recovery before rebuilding; raw shards and historical results remain unchanged.

The runner stops after merge, evaluation and paired comparison. It never trains, selects a new adapter, changes a prompt/cap, runs Test or starts any further task. Runtime failures remain recorded and produce a technical-failure conclusion; JSON/schema/resolver/truncation quality failures retain full denominators without a score eligibility threshold.

Status (CPU):

```bash
.venv/bin/python scripts/b_lite_post_benchmark.py status
```

Manual shard/merge/evaluation commands for the default sealed run:

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/b_lite_post_benchmark.py run-shard --shard 0
.venv/bin/python scripts/b_lite_post_benchmark.py merge
.venv/bin/python scripts/b_lite_post_benchmark.py evaluate
```

Only merge after all shards complete. Indices are 0–15. Avoid launching multiple GPU workers simultaneously on the 4 GB device. Per-shard locks protect records. For an independent run preserving the old run, add `--run-id benchmark-v2` to the main shell command. Set `--shards N` when preparing that new run; repeat the same shard count for its `all` command. A prepared run's shard assignment cannot be changed.

The new runner explicitly reuses baseline shard assignment, prefix checks, raw persistence, token journal, merge, termination metrics, split metrics and the frozen evaluator. Runtime dependency injection directs that infrastructure to the new freeze; no frozen source files are edited. New code adds only final-adapter loading/verification, separate source manifests, directory-fsync checkpoint persistence and paired reporting.

GPU inference: identical FP16 base weights and greedy/non-thinking/EOS/caps, plus FP16 final adapter from checkpoint-1290. Every loaded adapter tensor must equal the saved tensor after the declared FP16 conversion; all LoRA layers must be active, unmerged, enabled and inference-only, with nonzero trained B weights. Each shard records an adapter-activation proof hash in state. GPU/software must match recorded Base benchmark conditions; a mismatch blocks inference rather than weakening the comparison. PEFT version is bound to the passed training environment. Importing training provenance helpers does not impose their training allocator override on inference.

Expected artifacts after the actual GPU run:

- `b-lite-post-finetuning-benchmark-report.md`, `base-vs-finetuned-comparison.md`, `comparison-metrics.json`, `failure-analysis.json`, `base-vs-finetuned.svg`, `relationship-comparison.svg`.
- `shards/s*/`: original raw outputs, pre-decode token IDs/termination, state hashes, generation configuration and verified adapter activation.
- `merged/`: 1,234 unique ordered raw predictions, token/termination journals and merge manifest.
- `evaluation/`: frozen raw, diagnostic, official, post-gate, performance and termination metrics; resolved/post-gate predictions; failure details; hash manifest.
- `comparison/`: paired Base/Fine-tuned metrics, per-type PRF, all six groups and six-group macro F1, public micro PRF, raw decision accuracy, signed absolute/relative changes, failure categories, plots, reports and hash manifest.

Comparison uses only the same Benchmark outputs, not Validation scores. Additional diagnostics are computed symmetrically for both models without editing historical metrics. Original metric denominators remain intact; atomic resolver success is divided by all 617 local cases. Per-type counts use exact document/type/text or official document/type/span keys and multiset matching. Macro relationship F1 uses all six groups, with empty group F1 contributing zero; per-group empty denominators remain N/A. Relative change is N/A when Base is zero; missing metrics include an explicit reason. Errors/leaks/latency can improve with a negative signed delta. Curves are standalone SVG charts.

Frozen raw false-denial counts cover schema-valid DENY decisions; the additional missed-release diagnostic also counts invalid outputs. Raw literal leakage scans original text even for invalid JSON. Nonexact, confirmed unauthorized and unverified disclosures are distinct and retain their schema-valid/diagnostic scopes. No independent implicit/composition attack evaluator, downstream Cloud task or specialized relationship evaluator is added; those remain N/A. Synthetic Benchmark data lacks independent semantic review. Performance differences are observational across sessions even with matching recorded hardware/software.

Trusted Runtime Verifier remains unresolved. The unchanged gate receives no trusted evidence and stays fail-closed. Zero literal/post-gate leakage is not evidence of semantic safety or permission for public release. Stop after this benchmark and comparative analysis.
