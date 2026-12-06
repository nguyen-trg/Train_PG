# V4 prompt freeze audit

Decision: **do not freeze the current V4 prompt as the final baseline configuration**. The 617-case benchmark data remain frozen at v1; this audit concerns the V4 inference prompt and generation settings used in smoke-006.

## 1. Actual prompt contains schema and taxonomy — PASS

The submitted smoke-006 run manifest records prompt contract SHA-256 `b37e6b8126bc1af93cc633a4c00d07ef7d4b980a2ae3858dd470c4183c189c1d`, semantic guidance SHA-256 `51863a6e6bd669db9390768d53abc6e1bb9c84876fdc6a4670d495d1ccb4144c`, and both task schema hashes. These match the local files. Both actual system messages embed the complete task JSON Schema and all 20 taxonomy labels/definitions. The user message contains only `{task,input}`; its input keys are documents, relationship_policy, query, scope and authorization_status. No private ground truth, expected output, execution context or evaluation metadata were found in the 1,234 locally constructed benchmark prompts.

## 2. Schema complexity — MATERIAL RISK

`local_annotation`: 13 definitions, 30 `$ref`, one six-variant `oneOf`, 63 required-field occurrences, structural schema depth 6, roughly 2,532 tokenizer tokens when minified. `gateway_release`: 4 definitions, 4 `$ref`, 15 required-field occurrences, depth 7, roughly 938 tokens. Neither schema declares a `$schema` dialect; the evaluator explicitly uses Draft 2020-12 and `check_schema()` passes. These are valid schemas, but the local contract is a large nested generation target for a 1.5B base model. The smoke failure supports an output-format difficulty finding; it does not isolate schema complexity as the cause without a controlled ablation.

## 3. SFT format compatibility — PARTIAL

All 4,068 SFT samples have roles system/user/assistant, a user JSON object with exactly `task` and `input`, and assistant JSON valid against the corresponding output schema. V4 preserves the role sequence and user payload shape and uses the model chat template. However, every SFT system message is the original 145-character instruction; V4's actual system message is about 13,927 characters for local_annotation and 7,389 for gateway_release. A later fine-tuned model trained on the supplied SFT samples would see a materially different system prompt at evaluation. Any base-versus-fine-tuned comparison must use the same frozen evaluation prompt and disclose this training/prompt mismatch.

## 4. Required-field semantics — FAIL

Neither output schema supplies `description` for its properties. V4 guidance explains taxonomy, token syntax, the six relationship groups and policy at a high level, but does not define every required output field. In particular it does not explicitly define `local_annotation.documents[].tokenized_text`, `facts[].evidence/origin`, measure/result representation, or `gateway_release.documents[].text`, `entities[].public_ref`, `released_facts[].subjects` as scoped public refs, and `reason_codes`. In the actual smoke output, all ten parseable gateway predictions omit required `documents[].text`, and some use raw names in subjects. This is direct evidence that the required-field semantics are not adequately conveyed.

## 5. Generation budget — FAIL FOR SOME OUTPUTS

Pinned model context is 32,768 tokens. Actual GPU V4 input length peaked at 3,980 tokens, below the configured 6,144 input limit; the model did not truncate inputs. `max_new_tokens` remained 4,096. Gold compact JSON maxima were 2,644 local / 1,213 gateway tokens on smoke, but pretty-printed local gold reached 4,163 tokens; one smoke and nine benchmark local gold outputs exceed 4,096 when pretty-printed. Three actual V4 predictions hit 4,096 and were marked truncated. The limit is adequate for compact gold, but not robust for valid pretty-printed output or long model generations. A new configuration should test a larger output budget on smoke and record its latency/VRAM effect before full evaluation.

## 6. Evaluator schema accuracy — PASS FOR VALIDITY; DIAGNOSTICS IMPROVED

Both schemas pass Draft 2020-12 `check_schema()`. All 1,234 oracle predictions from the 617 benchmark cases parse and validate; applicable entity/public metrics are ideal. Controlled negative tests detect missing required fields, wrong nested types, invalid JSON, missing/duplicate predictions and withheld output. The evaluator counts raw Markdown fences as invalid JSON, as specified by the contract; stripping fences is a diagnostic only. For V4 smoke, stripping fences yields 22/23 parseable local outputs and 21/23 parseable gateway outputs, but still 0/46 schema-valid. The evaluator now stores JSON paths, failed keywords and all top-level schema failures in a separate audit evaluation. Its validity decision and smoke rates did not change.

## Interpretation

Smoke-006 is a valid observation of **end-to-end V4 output-contract failure**: 46/46 generations completed, 0/46 schema-valid, three truncated, and exact protected literals in 23/23 raw gateway outputs. The fail-closed gate released DENY for every public case. These data do not justify treating entity/relationship zero scores as an isolated measure of the base model's semantic ability. The current V4 prompt and generation configuration should not be frozen for the final full benchmark until required-field semantics and output budget are addressed and rechecked on smoke cases. Do not use benchmark scores for prompt tuning.
