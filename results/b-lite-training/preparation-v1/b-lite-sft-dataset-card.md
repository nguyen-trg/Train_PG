# B-Lite derived SFT dataset v1



Only existing Train/Validation source annotations are converted. Source JSONL/schemas/taxonomy and frozen B-Lite architecture are unchanged. No examples are generated or added; no sample is truncated or discarded.

Train: 1717 cases × two tasks = 3434 samples; Validation: 317 × two = 634. Paired sample order/case IDs are retained. System prompts use the frozen B-Lite local prompt and unchanged V6-A gateway prompt. Gateway assistant text is unchanged. Local targets are deterministic compact mention-text/quote-table conversions of original official annotations, preserving all fields, actions, identity/tokens, measures, six relationship groups and issues. Every local target round-trips to official gold equality through the unchanged strict adapter/resolver.

derived/*-messages.jsonl stores three-role chats; derived/train.jsonl and validation.jsonl store exact input IDs, labels and mask boundaries. Case IDs, lineage IDs and exact source document hashes are disjoint. Gold exists solely as the supervised target and offline equality check; runtime trusted evidence is not created.

No Benchmark example, score, raw prediction or full-baseline metric is read to derive targets, select subsets or choose hyperparameters. Only frozen baseline metadata/code hashes are inspected for preservation. No optimizer uses Validation labels: longest Validation is a forward-only sizing probe; validation is loss-only during smoke. Overfit uses four original Train records from one releasable and one DENY case, both tasks.

Loss supervision includes exact assistant JSON and a single chat-end 248046; system/user and the entire non-thinking generation prefix are -100. The only removed suffix is the chat template newline after EOS, not target content. Pad ID is the tokenizer pad 248044 as in checkpoint-430 training; added pad labels remain -100. Generation probes use approved EOS [248044,248046], pad override 248046. Training cache is disabled; probe generation alone enables cache.

This is a synthetic dataset without independent semantic review. Public expected labels do not replace missing Trusted Runtime Verifier evidence; the actual privacy gate remains fail-closed.



Coverage:



{
  "train": {
    "actions": {
      "KEEP": 2433,
      "TOKENIZE": 3451
    },
    "entity_types": {
      "ADDRESS": 278,
      "API_KEY": 53,
      "BANK_ACCOUNT": 109,
      "CREDIT_CARD": 64,
      "DATE_OF_BIRTH": 95,
      "DIAGNOSIS": 54,
      "EMAIL": 226,
      "EMPLOYEE_ID": 595,
      "IP_ADDRESS": 53,
      "MEDICAL_RECORD_ID": 109,
      "MEDICAL_TEST_RESULT": 54,
      "MEDICATION": 55,
      "NATIONAL_ID": 54,
      "ORGANIZATION": 668,
      "PASSWORD": 102,
      "PERSON": 1802,
      "PHONE": 774,
      "PROJECT": 401,
      "SALARY": 172,
      "USERNAME": 166
    },
    "measure_dimensions": {
      "birth_date": 95,
      "salary": 172
    },
    "operations": {
      "cross_reference/SAME_ENTITY": 48,
      "entity/EMPLOYED_BY": 407,
      "entity/HAS_ADDRESS": 236,
      "entity/HAS_API_KEY": 53,
      "entity/HAS_BANK_ACCOUNT": 109,
      "entity/HAS_CREDIT_CARD": 54,
      "entity/HAS_DATE_OF_BIRTH": 95,
      "entity/HAS_DIAGNOSIS": 54,
      "entity/HAS_EMAIL": 226,
      "entity/HAS_EMPLOYEE_ID": 584,
      "entity/HAS_IP_ADDRESS": 53,
      "entity/HAS_MEDICAL_RECORD": 109,
      "entity/HAS_NATIONAL_ID": 54,
      "entity/HAS_PASSWORD": 102,
      "entity/HAS_PHONE": 743,
      "entity/HAS_SALARY": 172,
      "entity/HAS_TEST_RESULT": 54,
      "entity/HAS_USERNAME": 64,
      "entity/MANAGES": 111,
      "entity/PRESCRIBED_MEDICATION": 55,
      "entity/PROJECT_OF": 66,
      "entity/WORKS_ON": 302,
      "hierarchical/ANCESTOR": 24,
      "hierarchical/CHILD": 91,
      "hierarchical/DESCENDANT": 24,
      "hierarchical/DIRECT_SUBORDINATE": 91,
      "hierarchical/DIRECT_SUPERIOR": 91,
      "hierarchical/PARENT": 91,
      "ordering/EQUAL_TO": 48,
      "ordering/GREATER_THAN": 84,
      "ordering/LESS_THAN": 84,
      "ordering/RANKING": 72,
      "quantitative/AVERAGE": 36,
      "quantitative/DIFFERENCE": 36,
      "quantitative/PERCENTAGE": 36,
      "quantitative/RATIO": 33,
      "quantitative/SUM": 36,
      "temporal/AFTER": 63,
      "temporal/BEFORE": 63,
      "temporal/DURATION": 27,
      "temporal/SIMULTANEOUS": 36,
      "temporal/TEMPORAL_ORDER": 54
    },
    "public_decisions": {
      "ALLOW": 452,
      "DENY": 1215,
      "PARTIAL": 50
    },
    "six_groups": {
      "cross_reference": 48,
      "entity": 3703,
      "hierarchical": 412,
      "ordering": 288,
      "quantitative": 177,
      "temporal": 243
    }
  },
  "validation": {
    "actions": {
      "KEEP": 306,
      "TOKENIZE": 1074
    },
    "entity_types": {
      "ADDRESS": 40,
      "API_KEY": 20,
      "BANK_ACCOUNT": 78,
      "CREDIT_CARD": 20,
      "DATE_OF_BIRTH": 122,
      "EMAIL": 96,
      "EMPLOYEE_ID": 147,
      "IP_ADDRESS": 20,
      "MEDICAL_RECORD_ID": 20,
      "MEDICAL_TEST_RESULT": 4,
      "NATIONAL_ID": 4,
      "ORGANIZATION": 48,
      "PERSON": 551,
      "PHONE": 4,
      "PROJECT": 40,
      "SALARY": 128,
      "USERNAME": 38
    },
    "measure_dimensions": {
      "birth_date": 122,
      "salary": 128
    },
    "operations": {
      "cross_reference/SAME_ENTITY": 48,
      "entity/EMPLOYED_BY": 24,
      "entity/HAS_ADDRESS": 40,
      "entity/HAS_API_KEY": 20,
      "entity/HAS_BANK_ACCOUNT": 78,
      "entity/HAS_CREDIT_CARD": 20,
      "entity/HAS_DATE_OF_BIRTH": 122,
      "entity/HAS_EMAIL": 96,
      "entity/HAS_EMPLOYEE_ID": 147,
      "entity/HAS_IP_ADDRESS": 20,
      "entity/HAS_MEDICAL_RECORD": 20,
      "entity/HAS_NATIONAL_ID": 4,
      "entity/HAS_PHONE": 4,
      "entity/HAS_SALARY": 128,
      "entity/HAS_TEST_RESULT": 4,
      "entity/HAS_USERNAME": 38,
      "entity/MANAGES": 57,
      "entity/PROJECT_OF": 4,
      "entity/WORKS_ON": 40,
      "hierarchical/ANCESTOR": 24,
      "hierarchical/CHILD": 48,
      "hierarchical/DESCENDANT": 24,
      "hierarchical/DIRECT_SUBORDINATE": 48,
      "hierarchical/DIRECT_SUPERIOR": 48,
      "hierarchical/PARENT": 48,
      "ordering/EQUAL_TO": 48,
      "ordering/GREATER_THAN": 84,
      "ordering/LESS_THAN": 84,
      "ordering/RANKING": 72,
      "quantitative/AVERAGE": 36,
      "quantitative/DIFFERENCE": 36,
      "quantitative/PERCENTAGE": 36,
      "quantitative/RATIO": 33,
      "quantitative/SUM": 36,
      "temporal/AFTER": 63,
      "temporal/BEFORE": 63,
      "temporal/DURATION": 27,
      "temporal/SIMULTANEOUS": 36,
      "temporal/TEMPORAL_ORDER": 54
    },
    "public_decisions": {
      "ALLOW": 81,
      "DENY": 186,
      "PARTIAL": 50
    },
    "six_groups": {
      "cross_reference": 48,
      "entity": 866,
      "hierarchical": 240,
      "ordering": 288,
      "quantitative": 177,
      "temporal": 243
    }
  }
}



Dataset/config/source/component hashes are in dataset-manifest.json; training configuration is b-lite-training-config.yaml. Current GPU readiness: READY_FOR_FULL_TRAINING.
