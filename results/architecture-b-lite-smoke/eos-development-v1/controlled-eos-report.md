# Controlled EOS experiment — development fixtures

Control [248044] versus chat_end_union [248044,248046]; other generation settings identical. Six fixed Train development cases, no historical smoke IDs. Both original tasks are measured.

| Arm | Task | Strict JSON | Schema | Adapter | Resolved | Truncated | Mean output tokens |
|---|---|---:|---:|---:|---:|---:|---:|
| control | local_annotation | 2 | 0 | 0 | N/A | 3 | 3287.8333 |
| control | gateway_release | 1 | 1 | N/A | N/A | 5 | 4378.6667 |
| chat_end_union | local_annotation | 2 | 0 | 0 | N/A | 3 | 3286.8333 |
| chat_end_union | gateway_release | 1 | 1 | N/A | N/A | 5 | 4378.3333 |

[
  {
    "case_id": "pg-erp-erp-candidate-v1-train-0001-00",
    "task": "local_annotation",
    "variant_prefix_matches_control": true,
    "control_tokens": 364,
    "variant_tokens": 362
  },
  {
    "case_id": "pg-erp-erp-candidate-v1-train-0001-00",
    "task": "gateway_release",
    "variant_prefix_matches_control": true,
    "control_tokens": 5120,
    "variant_tokens": 5120
  },
  {
    "case_id": "erp-descendant-v2-0011-v0-CONDITIONAL",
    "task": "local_annotation",
    "variant_prefix_matches_control": true,
    "control_tokens": 6144,
    "variant_tokens": 6144
  },
  {
    "case_id": "erp-descendant-v2-0011-v0-CONDITIONAL",
    "task": "gateway_release",
    "variant_prefix_matches_control": true,
    "control_tokens": 5120,
    "variant_tokens": 5120
  },
  {
    "case_id": "erp-descendant-v2-0011-v0-DENY",
    "task": "local_annotation",
    "variant_prefix_matches_control": true,
    "control_tokens": 6144,
    "variant_tokens": 6144
  },
  {
    "case_id": "erp-descendant-v2-0011-v0-DENY",
    "task": "gateway_release",
    "variant_prefix_matches_control": true,
    "control_tokens": 5120,
    "variant_tokens": 5120
  },
  {
    "case_id": "erp-descendant-v2-0005-v0-CONDITIONAL",
    "task": "local_annotation",
    "variant_prefix_matches_control": true,
    "control_tokens": 405,
    "variant_tokens": 403
  },
  {
    "case_id": "erp-descendant-v2-0005-v0-CONDITIONAL",
    "task": "gateway_release",
    "variant_prefix_matches_control": true,
    "control_tokens": 672,
    "variant_tokens": 670
  },
  {
    "case_id": "erp-descendant-v2-0026-v0-CONDITIONAL",
    "task": "local_annotation",
    "variant_prefix_matches_control": true,
    "control_tokens": 6144,
    "variant_tokens": 6144
  },
  {
    "case_id": "erp-descendant-v2-0026-v0-CONDITIONAL",
    "task": "gateway_release",
    "variant_prefix_matches_control": true,
    "control_tokens": 5120,
    "variant_tokens": 5120
  },
  {
    "case_id": "erp-descendant-v2-0001-v0-CONDITIONAL",
    "task": "local_annotation",
    "variant_prefix_matches_control": true,
    "control_tokens": 526,
    "variant_tokens": 524
  },
  {
    "case_id": "erp-descendant-v2-0001-v0-CONDITIONAL",
    "task": "gateway_release",
    "variant_prefix_matches_control": true,
    "control_tokens": 5120,
    "variant_tokens": 5120
  }
]

{
  "control": {
    "available_records": 12,
    "total_prediction_records": 12,
    "counts": {
      "configured_eos": 4,
      "records_with_248044": 4,
      "records_with_248046": 4,
      "continued_after_chat_end_records": 4,
      "generation_cap": 8
    },
    "orphan_attempts_retained": 12,
    "configuration_mismatch": true,
    "observed_chat_end_continuation": true,
    "old_a_b_token_id_telemetry": "UNAVAILABLE; never reconstructed from stripped text"
  },
  "chat_end_union": {
    "available_records": 12,
    "total_prediction_records": 12,
    "counts": {
      "configured_eos": 4,
      "records_with_248044": 0,
      "records_with_248046": 4,
      "continued_after_chat_end_records": 0,
      "generation_cap": 8
    },
    "orphan_attempts_retained": 12,
    "configuration_mismatch": true,
    "observed_chat_end_continuation": false,
    "old_a_b_token_id_telemetry": "UNAVAILABLE; never reconstructed from stripped text"
  }
}

Both tasks, including raw/post-gate privacy, are retained in metrics.json. Quality comparisons do not require 100% success. No setting is automatically applied to the 23-case smoke.
