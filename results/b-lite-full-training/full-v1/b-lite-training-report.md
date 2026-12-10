# B-Lite full QLoRA training

Status: **FINAL_ADAPTER_SELECTED**. Public release: **BLOCKED_TRUSTED_RUNTIME_VERIFIER**.

This report describes actual artifacts only. Before GPU execution, training duration, losses, throughput, VRAM, checkpoint metrics and selected adapter are unavailable.

Full training uses all 3,434 Train and 634 Validation samples. Local frozen B-Lite v1, unchanged V6-A gateway, assistant completion-only labels including chat-end EOS. No truncation or packing. Frozen base revision `2fc06364715b967f1860aea9cf38778875588b17` initializes a fresh rank-8 adapter; neither smoke adapter nor checkpoint-430 initializes this run.

The successful smoke backend is reused: NF4/double quantization, automatic BF16/FP16 compute on the same GPU, chunked LM-head loss (32), activation CPU offload, vision CPU, FLA, nonreentrant gradient checkpointing, dynamic padding, microbatch 1 / accumulation 8. Learning rate 1e-4, alpha 16, dropout 0.05, seed 61201, maximum 3 epochs. Epoch evaluation/save; early stopping patience 2 and threshold 0.001 on Validation loss. All epoch checkpoints are retained.

Resume loads only a complete hashed checkpoint of this full run, including adapter/optimizer/scheduler/RNG/Trainer and EarlyStoppingCallback states. Previously completed epochs can be replayed after a crash before the next epoch save; attempts and their logs remain separate. No bitwise uninterrupted/resumed parity is claimed.

## Actual training measurements

```json
{
  "status": "completed",
  "compute_dtype": "torch.bfloat16",
  "trainable_parameters": 5411328,
  "start_global_step": 0,
  "final_global_step": 1290,
  "epochs_completed": 3.0,
  "early_stopped": false,
  "training_loss": 0.016663313990588798,
  "best_validation_loss": 0.013504208996891975,
  "best_loss_checkpoint": "checkpoint-1290",
  "gradient_steps_checked": 1290,
  "resume_verified": false,
  "duration_seconds_all_attempts": 34261.623808723,
  "duration_measurements_complete": true,
  "duration_seconds_observed_lower_bound": 34261.623808723,
  "peak_allocated_bytes": 2603840000,
  "peak_reserved_bytes": 2699034624,
  "train_metrics": {
    "epoch": 3.0,
    "total_flos": 8.84974352300882e+16,
    "train_loss": 0.016663313990588798,
    "train_runtime": 34258.2914,
    "train_samples_per_second": 0.301,
    "train_steps_per_second": 0.038
  },
  "attempts": [
    {
      "attempt": 0,
      "duration_seconds": 34261.623808723,
      "optimizer_steps_observed": 1290,
      "peak_allocated_bytes": 2603840000,
      "peak_reserved_bytes": 2699034624,
      "resume_from": null,
      "status": "completed"
    }
  ]
}
```

training-history.jsonl records loss, eval_loss, gradient norm, learning rate, elapsed time and VRAM per attempt. Trainer train_metrics record measured runtime, samples/second and steps/second. Logs from repeated steps after resume are retained, not averaged or silently overwritten. Loss curves: [loss-curves.svg](loss-curves.svg).

## Validation and checkpoint selection

Every retained epoch checkpoint is evaluated on all 317 Validation cases / 634 case-task predictions, using runtime-only frozen prompts, FP16 base and adapter, greedy/non-thinking decoding, seed 61201, original input/output caps, and EOS [248044,248046]. Generation runs in separate processes after NF4 training ends. No fallback precision, cap increase, trusted evidence or gold-based output repair is used.

Validation uses the unchanged B-Lite strict parser/codec, atomic Span Resolver, official schemas and Evaluator V2. JSON/schema/adapter/resolver/truncation failures are model-quality results with full denominators; runtime errors or invalid telemetry block final selection. Raw release decision accuracy counts invalid JSON/schema as incorrect. Decision release recall and public exact-fact recall are reported separately.

Per checkpoint: metrics.json, raw-metrics.json, diagnostic-metrics.json, official-metrics.json, post-gate-metrics.json, failure-analysis.json, validation-metrics.json, raw-predictions.jsonl and generated-token-ids.jsonl. Token IDs and termination are fsynced before decode. Raw/schema metrics, diagnostic mention/reference metrics, atomic official entity/relationship/tokenization/identity metrics and post-gate privacy are separate. Confirmed unauthorized, nonexact and unverified disclosures remain distinct.

Selection rule was sealed before these Validation outputs: reuse the existing qlora_validate.choose implementation unchanged. Semantic score now uses official resolved entity F1 + mean official six-group exact-fact F1. Authorized-release utility is raw schema-valid public exact-fact recall. A candidate with higher raw literal leakage than best-loss is rejected unless both semantic score and utility improve. Eligible candidates follow the existing semantic/utility/false-denial/false-allowance/leakage/loss ordering. No numeric privacy threshold or model-quality minimum was tuned. This research adapter selection cannot authorize release.

| Checkpoint | Val loss | Official entity F1 | Mean relationship F1 | Public fact recall | Raw literal leak rate | Decision accuracy | Truncated |
|---|---:|---:|---:|---:|---:|---:|---:|
| checkpoint-430 | 0.018872372806072235 | 0.6342141863699582 | 0.10132720775906073 | 0.0 | 0.0 | 0.5867507886435331 | 15 |
| checkpoint-860 | 0.01410621777176857 | 0.6802841918294849 | 0.11363636363636365 | 0.018957345971563982 | 0.006309148264984227 | 0.7444794952681388 | 16 |
| checkpoint-1290 | 0.013504208996891975 | 0.6846767050487157 | 0.11086691086691086 | 0.030805687203791468 | 0.0 | 0.7350157728706624 | 16 |

Best-loss checkpoint: `checkpoint-1290`. Best-task checkpoint: `checkpoint-1290`.
Final adapter: `adapters/final/`; manifest binds base revision, selected checkpoint, contract, training manifest, comparison and copied adapter hashes. Best-task may equal best-loss.

Final selection manifest:
```json
{
  "benchmark_executed": false,
  "best_loss_checkpoint": "checkpoint-1290",
  "comparison_sha256": "77b2bdd6ba51291f49a8fb41eee7baf793bba121b261c4b5094ffe868fc5f2fb",
  "files_sha256": {
    "adapter_config.json": "5a028f2e3a93ca2dd260462393f2fc49865edfea7807c04917b44ff038e5a9ff",
    "adapter_model.safetensors": "963fd4e1fd3e873245f2317da5e21d921fbc2d24ce7f9b0bc27b99b7762a09b8"
  },
  "model_id": "Qwen/Qwen3.5-0.8B",
  "model_revision": "2fc06364715b967f1860aea9cf38778875588b17",
  "public_release_status": "BLOCKED_TRUSTED_RUNTIME_VERIFIER",
  "run_contract_sha256": "b0af8a4aa16aa77933bee7eddadcc3544842dcaa166cfdb730d059963914d5b8",
  "selected_checkpoint": "checkpoint-1290",
  "status": "FINAL_ADAPTER_SELECTED",
  "training_manifest_sha256": "7190cfc0f7efcb0271b99e639a8c56d22da6aab7ffcec89dbb9ea926d1756cc1",
  "version": "b-lite-full-qlora-v1"
}
```

## Provenance and limits

run-contract.json + contract-seal.json bind the passed smoke evidence, derived data manifest, frozen generation configuration, new implementation and runtime-only Validation inputs. checkpoint-registry.json binds every complete checkpoint. Each Validation manifest binds raw/token/metrics artifacts and its source checkpoint. The final manifest binds the selected adapter.

No Benchmark examples or scores enter training, early stopping, Validation or checkpoint selection. Baseline metadata is checked only for architecture provenance. No Post Fine-tuning Benchmark runs. Dataset source, frozen baseline, historical runs and checkpoint-430 remain unchanged.

Trusted Runtime Verifier remains unresolved. No trusted evidence is fabricated and the frozen gate fails closed. Zero post-gate leakage under withholding does not prove safe semantic release. Implicit and composition leakage, Cloud downstream utility and specialized relationship metrics beyond frozen exact-fact F1 remain unmeasured. Synthetic data has no independent semantic review.

Stop after Final Adapter Selection.
