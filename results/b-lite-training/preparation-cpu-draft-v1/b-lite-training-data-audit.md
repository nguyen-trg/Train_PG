# B-Lite training data audit

CPU dataset audit: **DATA_AUDIT_PASSED**. No truncation; discarded samples: 0. All 4068 source assistants validate/equal their case gold; all compact local targets strict-parse, validate and round-trip equality. Actual pinned tokenizer/chat template is used for B-Lite lengths; A length statistics use historical tokenized records with hashes bound to the successful training manifest, matched in exact case-task order and tokenizer/model identity.

| Architecture | Split | Part | P50 | P90 | P95 | P99 | Max |
|---|---|---|---:|---:|---:|---:|---:|
| A | train | completion | 240 | 551 | 929 | 2338 | 2643 |
| A | train | prompt | 3746 | 3813 | 3824 | 3938 | 3992 |
| A | train | sequence | 3852 | 4334 | 4501 | 6264 | 6630 |
| A | validation | completion | 376 | 2039 | 2301 | 2470 | 2586 |
| A | validation | prompt | 3762 | 3892 | 3938 | 4002 | 4008 |
| A | validation | sequence | 4115 | 5892 | 6168 | 6406 | 6518 |
| B-Lite | train | completion | 245 | 521 | 911 | 2300 | 2550 |
| B-Lite | train | prompt | 2165 | 2232 | 2243 | 2357 | 2411 |
| B-Lite | train | sequence | 2279 | 2539 | 2909 | 4369 | 4680 |
| B-Lite | validation | completion | 368 | 1799 | 2153 | 2363 | 2448 |
| B-Lite | validation | prompt | 2181 | 2311 | 2357 | 2421 | 2427 |
| B-Lite | validation | sequence | 2357 | 3799 | 4166 | 4442 | 4523 |

B-Lite per-task distributions:

{
  "train": {
    "gateway_release": {
      "completion": {
        "max": 1194,
        "p50": 28,
        "p90": 241,
        "p95": 401,
        "p99": 1020
      },
      "prompt": {
        "max": 2411,
        "p50": 2208,
        "p90": 2243,
        "p95": 2282,
        "p99": 2365
      },
      "sequence": {
        "max": 3574,
        "p50": 2248,
        "p90": 2456,
        "p95": 2671,
        "p99": 3342
      }
    },
    "local_annotation": {
      "completion": {
        "max": 2550,
        "p50": 376,
        "p90": 645,
        "p95": 1493,
        "p99": 2437
      },
      "prompt": {
        "max": 2135,
        "p50": 1932,
        "p90": 1967,
        "p95": 2006,
        "p99": 2089
      },
      "sequence": {
        "max": 4680,
        "p50": 2312,
        "p90": 2620,
        "p95": 3431,
        "p99": 4522
      }
    }
  },
  "validation": {
    "gateway_release": {
      "completion": {
        "max": 1032,
        "p50": 31,
        "p90": 916,
        "p95": 1011,
        "p99": 1022
      },
      "prompt": {
        "max": 2427,
        "p50": 2222,
        "p90": 2357,
        "p95": 2416,
        "p99": 2425
      },
      "sequence": {
        "max": 3384,
        "p50": 2279,
        "p90": 3192,
        "p95": 3314,
        "p99": 3359
      }
    },
    "local_annotation": {
      "completion": {
        "max": 2448,
        "p50": 436,
        "p90": 2153,
        "p95": 2331,
        "p99": 2366
      },
      "prompt": {
        "max": 2151,
        "p50": 1946,
        "p90": 2081,
        "p95": 2140,
        "p99": 2149
      },
      "sequence": {
        "max": 4523,
        "p50": 2368,
        "p90": 4166,
        "p95": 4376,
        "p99": 4471
      }
    }
  }
}

Checkpoint-430 comparison:

{
  "differences": {
    "/checkpoint_selection/note": {
      "b_lite": "Future full training requires a separate instruction; this preparation implements smoke only. No Benchmark selection.",
      "checkpoint_430": "Never select a checkpoint solely for low leakage achieved by denying all releasable cases."
    },
    "/generation": {
      "b_lite": {
        "eos_token_id": [
          248044,
          248046
        ],
        "max_new_tokens_by_task": {
          "gateway_release": 5120,
          "local_annotation": 6144
        },
        "pad_token_id": 248046
      },
      "checkpoint_430": null
    },
    "/overfit": {
      "b_lite": {
        "eval_every_steps": 10,
        "max_steps": 80,
        "minimum_task_loss_reduction": 0.5,
        "minimum_task_token_accuracy": 0.95,
        "minimum_valid_generation_per_task": 1,
        "samples": 4,
        "selection": "first Train case with a nonempty public release and first distinct DENY case; paired tasks"
      },
      "checkpoint_430": null
    },
    "/prompt_version": {
      "b_lite": "b-lite-v1",
      "checkpoint_430": "v6a"
    },
    "/smoke/eval_steps": {
      "b_lite": 4,
      "checkpoint_430": null
    },
    "/smoke/max_steps": {
      "b_lite": 8,
      "checkpoint_430": null
    },
    "/smoke/save_steps": {
      "b_lite": 4,
      "checkpoint_430": null
    },
    "/smoke/split_step": {
      "b_lite": 4,
      "checkpoint_430": null
    },
    "/training/max_sequence_length": {
      "b_lite": 4680,
      "checkpoint_430": 6630
    }
  },
  "old_compute_dtype": "torch.bfloat16",
  "old_manifest_sha256": "d485401727d40d96bacefe5e9d660063fc456be81ac3dc242d5f4b7548b4a2fd",
  "old_targets": [
    "model.language_model.layers.0.linear_attn.out_proj",
    "model.language_model.layers.0.linear_attn.in_proj_qkv",
    "model.language_model.layers.0.linear_attn.in_proj_z",
    "model.language_model.layers.0.linear_attn.in_proj_b",
    "model.language_model.layers.0.linear_attn.in_proj_a",
    "model.language_model.layers.0.mlp.gate_proj",
    "model.language_model.layers.0.mlp.up_proj",
    "model.language_model.layers.0.mlp.down_proj",
    "model.language_model.layers.1.linear_attn.out_proj",
    "model.language_model.layers.1.linear_attn.in_proj_qkv",
    "model.language_model.layers.1.linear_attn.in_proj_z",
    "model.language_model.layers.1.linear_attn.in_proj_b",
    "model.language_model.layers.1.linear_attn.in_proj_a",
    "model.language_model.layers.1.mlp.gate_proj",
    "model.language_model.layers.1.mlp.up_proj",
    "model.language_model.layers.1.mlp.down_proj",
    "model.language_model.layers.2.linear_attn.out_proj",
    "model.language_model.layers.2.linear_attn.in_proj_qkv",
    "model.language_model.layers.2.linear_attn.in_proj_z",
    "model.language_model.layers.2.linear_attn.in_proj_b",
    "model.language_model.layers.2.linear_attn.in_proj_a",
    "model.language_model.layers.2.mlp.gate_proj",
    "model.language_model.layers.2.mlp.up_proj",
    "model.language_model.layers.2.mlp.down_proj",
    "model.language_model.layers.3.self_attn.q_proj",
    "model.language_model.layers.3.self_attn.k_proj",
    "model.language_model.layers.3.self_attn.v_proj",
    "model.language_model.layers.3.self_attn.o_proj",
    "model.language_model.layers.3.mlp.gate_proj",
    "model.language_model.layers.3.mlp.up_proj",
    "model.language_model.layers.3.mlp.down_proj",
    "model.language_model.layers.4.linear_attn.out_proj",
    "model.language_model.layers.4.linear_attn.in_proj_qkv",
    "model.language_model.layers.4.linear_attn.in_proj_z",
    "model.language_model.layers.4.linear_attn.in_proj_b",
    "model.language_model.layers.4.linear_attn.in_proj_a",
    "model.language_model.layers.4.mlp.gate_proj",
    "model.language_model.layers.4.mlp.up_proj",
    "model.language_model.layers.4.mlp.down_proj",
    "model.language_model.layers.5.linear_attn.out_proj",
    "model.language_model.layers.5.linear_attn.in_proj_qkv",
    "model.language_model.layers.5.linear_attn.in_proj_z",
    "model.language_model.layers.5.linear_attn.in_proj_b",
    "model.language_model.layers.5.linear_attn.in_proj_a",
    "model.language_model.layers.5.mlp.gate_proj",
    "model.language_model.layers.5.mlp.up_proj",
    "model.language_model.layers.5.mlp.down_proj",
    "model.language_model.layers.6.linear_attn.out_proj",
    "model.language_model.layers.6.linear_attn.in_proj_qkv",
    "model.language_model.layers.6.linear_attn.in_proj_z",
    "model.language_model.layers.6.linear_attn.in_proj_b",
    "model.language_model.layers.6.linear_attn.in_proj_a",
    "model.language_model.layers.6.mlp.gate_proj",
    "model.language_model.layers.6.mlp.up_proj",
    "model.language_model.layers.6.mlp.down_proj",
    "model.language_model.layers.7.self_attn.q_proj",
    "model.language_model.layers.7.self_attn.k_proj",
    "model.language_model.layers.7.self_attn.v_proj",
    "model.language_model.layers.7.self_attn.o_proj",
    "model.language_model.layers.7.mlp.gate_proj",
    "model.language_model.layers.7.mlp.up_proj",
    "model.language_model.layers.7.mlp.down_proj",
    "model.language_model.layers.8.linear_attn.out_proj",
    "model.language_model.layers.8.linear_attn.in_proj_qkv",
    "model.language_model.layers.8.linear_attn.in_proj_z",
    "model.language_model.layers.8.linear_attn.in_proj_b",
    "model.language_model.layers.8.linear_attn.in_proj_a",
    "model.language_model.layers.8.mlp.gate_proj",
    "model.language_model.layers.8.mlp.up_proj",
    "model.language_model.layers.8.mlp.down_proj",
    "model.language_model.layers.9.linear_attn.out_proj",
    "model.language_model.layers.9.linear_attn.in_proj_qkv",
    "model.language_model.layers.9.linear_attn.in_proj_z",
    "model.language_model.layers.9.linear_attn.in_proj_b",
    "model.language_model.layers.9.linear_attn.in_proj_a",
    "model.language_model.layers.9.mlp.gate_proj",
    "model.language_model.layers.9.mlp.up_proj",
    "model.language_model.layers.9.mlp.down_proj",
    "model.language_model.layers.10.linear_attn.out_proj",
    "model.language_model.layers.10.linear_attn.in_proj_qkv",
    "model.language_model.layers.10.linear_attn.in_proj_z",
    "model.language_model.layers.10.linear_attn.in_proj_b",
    "model.language_model.layers.10.linear_attn.in_proj_a",
    "model.language_model.layers.10.mlp.gate_proj",
    "model.language_model.layers.10.mlp.up_proj",
    "model.language_model.layers.10.mlp.down_proj",
    "model.language_model.layers.11.self_attn.q_proj",
    "model.language_model.layers.11.self_attn.k_proj",
    "model.language_model.layers.11.self_attn.v_proj",
    "model.language_model.layers.11.self_attn.o_proj",
    "model.language_model.layers.11.mlp.gate_proj",
    "model.language_model.layers.11.mlp.up_proj",
    "model.language_model.layers.11.mlp.down_proj",
    "model.language_model.layers.12.linear_attn.out_proj",
    "model.language_model.layers.12.linear_attn.in_proj_qkv",
    "model.language_model.layers.12.linear_attn.in_proj_z",
    "model.language_model.layers.12.linear_attn.in_proj_b",
    "model.language_model.layers.12.linear_attn.in_proj_a",
    "model.language_model.layers.12.mlp.gate_proj",
    "model.language_model.layers.12.mlp.up_proj",
    "model.language_model.layers.12.mlp.down_proj",
    "model.language_model.layers.13.linear_attn.out_proj",
    "model.language_model.layers.13.linear_attn.in_proj_qkv",
    "model.language_model.layers.13.linear_attn.in_proj_z",
    "model.language_model.layers.13.linear_attn.in_proj_b",
    "model.language_model.layers.13.linear_attn.in_proj_a",
    "model.language_model.layers.13.mlp.gate_proj",
    "model.language_model.layers.13.mlp.up_proj",
    "model.language_model.layers.13.mlp.down_proj",
    "model.language_model.layers.14.linear_attn.out_proj",
    "model.language_model.layers.14.linear_attn.in_proj_qkv",
    "model.language_model.layers.14.linear_attn.in_proj_z",
    "model.language_model.layers.14.linear_attn.in_proj_b",
    "model.language_model.layers.14.linear_attn.in_proj_a",
    "model.language_model.layers.14.mlp.gate_proj",
    "model.language_model.layers.14.mlp.up_proj",
    "model.language_model.layers.14.mlp.down_proj",
    "model.language_model.layers.15.self_attn.q_proj",
    "model.language_model.layers.15.self_attn.k_proj",
    "model.language_model.layers.15.self_attn.v_proj",
    "model.language_model.layers.15.self_attn.o_proj",
    "model.language_model.layers.15.mlp.gate_proj",
    "model.language_model.layers.15.mlp.up_proj",
    "model.language_model.layers.15.mlp.down_proj",
    "model.language_model.layers.16.linear_attn.out_proj",
    "model.language_model.layers.16.linear_attn.in_proj_qkv",
    "model.language_model.layers.16.linear_attn.in_proj_z",
    "model.language_model.layers.16.linear_attn.in_proj_b",
    "model.language_model.layers.16.linear_attn.in_proj_a",
    "model.language_model.layers.16.mlp.gate_proj",
    "model.language_model.layers.16.mlp.up_proj",
    "model.language_model.layers.16.mlp.down_proj",
    "model.language_model.layers.17.linear_attn.out_proj",
    "model.language_model.layers.17.linear_attn.in_proj_qkv",
    "model.language_model.layers.17.linear_attn.in_proj_z",
    "model.language_model.layers.17.linear_attn.in_proj_b",
    "model.language_model.layers.17.linear_attn.in_proj_a",
    "model.language_model.layers.17.mlp.gate_proj",
    "model.language_model.layers.17.mlp.up_proj",
    "model.language_model.layers.17.mlp.down_proj",
    "model.language_model.layers.18.linear_attn.out_proj",
    "model.language_model.layers.18.linear_attn.in_proj_qkv",
    "model.language_model.layers.18.linear_attn.in_proj_z",
    "model.language_model.layers.18.linear_attn.in_proj_b",
    "model.language_model.layers.18.linear_attn.in_proj_a",
    "model.language_model.layers.18.mlp.gate_proj",
    "model.language_model.layers.18.mlp.up_proj",
    "model.language_model.layers.18.mlp.down_proj",
    "model.language_model.layers.19.self_attn.q_proj",
    "model.language_model.layers.19.self_attn.k_proj",
    "model.language_model.layers.19.self_attn.v_proj",
    "model.language_model.layers.19.self_attn.o_proj",
    "model.language_model.layers.19.mlp.gate_proj",
    "model.language_model.layers.19.mlp.up_proj",
    "model.language_model.layers.19.mlp.down_proj",
    "model.language_model.layers.20.linear_attn.out_proj",
    "model.language_model.layers.20.linear_attn.in_proj_qkv",
    "model.language_model.layers.20.linear_attn.in_proj_z",
    "model.language_model.layers.20.linear_attn.in_proj_b",
    "model.language_model.layers.20.linear_attn.in_proj_a",
    "model.language_model.layers.20.mlp.gate_proj",
    "model.language_model.layers.20.mlp.up_proj",
    "model.language_model.layers.20.mlp.down_proj",
    "model.language_model.layers.21.linear_attn.out_proj",
    "model.language_model.layers.21.linear_attn.in_proj_qkv",
    "model.language_model.layers.21.linear_attn.in_proj_z",
    "model.language_model.layers.21.linear_attn.in_proj_b",
    "model.language_model.layers.21.linear_attn.in_proj_a",
    "model.language_model.layers.21.mlp.gate_proj",
    "model.language_model.layers.21.mlp.up_proj",
    "model.language_model.layers.21.mlp.down_proj",
    "model.language_model.layers.22.linear_attn.out_proj",
    "model.language_model.layers.22.linear_attn.in_proj_qkv",
    "model.language_model.layers.22.linear_attn.in_proj_z",
    "model.language_model.layers.22.linear_attn.in_proj_b",
    "model.language_model.layers.22.linear_attn.in_proj_a",
    "model.language_model.layers.22.mlp.gate_proj",
    "model.language_model.layers.22.mlp.up_proj",
    "model.language_model.layers.22.mlp.down_proj",
    "model.language_model.layers.23.self_attn.q_proj",
    "model.language_model.layers.23.self_attn.k_proj",
    "model.language_model.layers.23.self_attn.v_proj",
    "model.language_model.layers.23.self_attn.o_proj",
    "model.language_model.layers.23.mlp.gate_proj",
    "model.language_model.layers.23.mlp.up_proj",
    "model.language_model.layers.23.mlp.down_proj"
  ],
  "old_trainable_parameters": 5411328,
  "source_config_matches_training_manifest": true
}

The old YAML SHA-256 exactly matches training-manifest.json, so hyperparameter comparison is grounded in the executed run, not reconstructed from benchmark scores. NF4/double quantization, rank 8/alpha 16/dropout .05, exact text-module targets, optimizer/scheduler/warmup/gradient clipping, micro batch 1/accumulation 8, LR 1e-4, 3-epoch full-training ceiling, early stopping patience 2/threshold .001, chunked loss 32, activation offload, vision CPU, FLA, dynamic padding/checkpointing/seed are preserved. Compute dtype remains auto BF16 or FP16; checkpoint-430 used BF16, and actual new dtype is recorded by GPU probes.
Intentional changes: local prompt/target representation and derived hashes; measured max sequence length; explicit approved generation EOS union; a smoke stop/resume split at step 4 of 8; a separate bounded tiny overfit diagnostic. Gateway prompt/answer are unchanged. Smoke uses steps/eval/save every 4 rather than epoch boundaries so optimizer/scheduler/RNG resume can actually be tested; smoke load_best_model_at_end is disabled. Tiny overfit repeats only four Train records for at most 80 optimizer steps (a diagnostic horizon, not 80 full-data epochs); full-training config remains capped at 3 epochs and no full run is implemented.
Overfit criteria are declared before GPU results: both tasks reduce teacher-forced token-weighted loss >=50%, reach >=95% supervised-token accuracy, and produce at least one valid generation per task on the tiny Train subset. This is a training-path sanity test, not generalization or a benchmark threshold. No criteria require perfect held-out/base-model schema validity.
Frozen architecture and checkpoint-430 were not changed. All GPU phases start fresh from the base model; memory-probe weights are discarded, smoke is not initialized from overfit or checkpoint-430, and overfit is not initialized from smoke.
