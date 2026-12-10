# B-Lite QLoRA training smoke

Decision: **BLOCKED**.

{
  "decision": "BLOCKED",
  "reasons": [
    "memory_preflight: not_run",
    "training_smoke: not_run",
    "tiny_overfit: not_run"
  ],
  "full_training_started": false,
  "benchmark_used": false,
  "public_release_status": "BLOCKED_TRUSTED_RUNTIME_VERIFIER"
}
Only smoke/tiny diagnostics are implemented; no full fine-tuning or Post Fine-tuning Benchmark runs. 64 Train/32 Validation samples are deterministic paired subsets, with full source datasets retained. Smoke tests 8 optimizer steps using accumulation 8 and a physical checkpoint-4 save, fresh-model reload and continuation to checkpoint-8. Adapter tensor equality, nonempty optimizer state, scheduler last_epoch and Trainer global_step are checked on resume. RNG state is saved and Trainer resume is used, but no separate bitwise uninterrupted-training parity claim is made.
Tiny overfit includes both local and gateway tasks and public releasable/DENY labels. Its teacher-forced metrics and actual generation/JSON/adapter/resolver diagnostics are reported separately. Generated token IDs are saved before decode. Tiny generation is a Train-only check, not post-training Benchmark or runtime authorization.
The readiness decision concerns training implementation/memory/learning feasibility. It does not resolve Trusted Runtime Verifier or approve public release. Before a real GPU run, pending phases are BLOCKED rather than declared successful.

Smoke results:

{
  "status": "not_run"
}

Tiny overfit results:

{
  "status": "not_run"
}
