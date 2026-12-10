# Architecture improvement proposal

## Decision

Prioritize **B: model-produced mention text with deterministic span resolution**, plus a separately specified runtime policy engine and gate audit. Keep A as the frozen comparison. Defer C until Validation shows that B cannot recover relationship and identity quality. This is a proposal; no new inference architecture, training, or benchmark run was performed.

The evidence is asymmetric: entity type-only F1 is 73.08%, exact type/span F1 is 0.71%, and 114 spans exceed document bounds. A representation that asks the model for a mention string and identity, then computes offsets in Python, directly targets the verified offset failure without moving entity recognition into Python. But 282 gold mentions have repeated exact text, and most non-entity relationship groups are still poorly extracted, so B alone may not solve the entire task.

## Options and resource impact

| Option | Model-facing representation and data | Training | Inference and local 4 GB cost | Main risk |
|---|---|---|---|---|
| A: existing V6-A | Existing two contracts and schemas | Reuse checkpoint-430 | Current single-pass budget | Strict span F1 0.77%; gate rejects oracle releases |
| B: mention text + resolver | Derived local-annotation SFT targets from existing annotations; preserve identity and occurrence/context; convert resolved output to official schema | Likely re-train QLoRA adapter; retain original dataset and gold | One model pass plus cheap CPU substring resolution; similar VRAM, somewhat longer output from mention text | Repeated or absent text; sensitive mention text must never enter public output |
| C: multi-stage | Derived SFT contracts for semantic entity/identity, relationships, release proposal; deterministic resolution and enforcement | Re-train one or more adapters; more validation work | Several model passes, higher latency and aggregate GPU-hours; per-pass VRAM may remain around B if sequential | Stage errors propagate; 4 GB local GPU and absent Kaggle quota make iteration expensive |

No option justifies modifying source `Data/`, schemas, taxonomy, Prompt V6-A, existing adapters or frozen benchmark. B and C require **derived** model-facing SFT artifacts and evaluation contracts, each versioned and hashed. If output representation or prompt changes, the new architecture needs a new base-model smoke and full base-model benchmark for a fair before/after comparison; existing raw predictions remain the A baseline. A pure evaluator or gate correction can be applied to stored raw predictions if all required runtime fields are present, without another inference pass.

## B contract details

The model must identify `mention_text`, entity type, action, identity and a disambiguator such as occurrence number or nearby context. The resolver searches only the corresponding runtime source document, uses Python Unicode codepoint indices, and checks the exact source slice. It must reject absent mention text, ambiguous occurrences without valid disambiguation, inconsistent identity, and impossible overlaps or references. It may return a structured failure; it must never invent a mention or consult gold. Same-text occurrences can belong to one or several entities, so occurrence numbering alone is not identity resolution. The model remains responsible for identity and coreference. Resolver output is converted into the official local output schema, and both pre-resolution and post-resolution quality are reported. Public release must never contain sensitive `mention_text`.

## Policy engine and gate design constraints

The model proposes entity links, facts, tokens and a release. A deterministic engine checks each proposed fact against runtime scope, authorization flags, policy rules, conditions, token references and output text. A deny-by-default rule means unmatched operations are denied, while an explicit matching ALLOW rule can authorize a fact; `default_effect=DENY` alone is not a reason to reject all output. CONDITIONAL requires verified runtime evidence. The engine should fail closed when a fact cannot be linked to a model-proposed source relation or when policy evidence is missing. It must not create entities or relationships, infer a hidden gold graph, or remove a structured fact while leaving the same forbidden relation in public text. A complete text-level semantic check is not currently available; until it is validated, safety for paraphrased/implicit relations is unproven and abstention remains appropriate. Do not loosen the existing gate solely to increase release rate.

## Experimental order

1. Specify derived mention-text contract and resolver ambiguity policy. Unit test Unicode, repeats, overlaps, missing text and cross-document identity. Keep gold outside runtime resolution.
2. Specify policy engine against current runtime context. Run oracle candidate diagnostic and adversarial negatives on Validation, checking false allowance and text leakage. Do not release cases for which runtime evidence is insufficient.
3. Run B base-model smoke and Validation-only confirmation. Measure strict spans after resolution, type-only entity F1, identity, six relationship groups, raw and post-gate privacy, denial, latency, and extra token length. Use 4 GB local GPU sequentially; no Kaggle dependency assumed.
4. Freeze architecture, prompts, generation, schema adapters, policy engine, evaluator and hashes. Run the 617-case full **base** benchmark only after Validation acceptance for technical correctness, not a performance threshold.
5. Derive SFT targets from existing Train/Validation only. Re-run the local memory preflight for longest sequences because mention text changes target length. Train a new QLoRA adapter only if all samples fit without truncation, select on Validation, then run the frozen post-training benchmark.
6. Compare A versus B using the same source cases, raw and post-gate metrics, denominator rules and failure categories. Consider C only if B leaves large extraction or authorization errors that stage separation can plausibly address.

## Open questions that require measured evidence

- Whether the model can reliably emit exact mention text, occurrence/context and stable identity on unseen Validation cases.
- Whether derived target length still fits the verified 4 GB training setup at the longest sequence.
- Whether runtime context is sufficient to prove specific ALLOW and CONDITIONAL decisions without private ground truth. If not, expand the legitimate runtime contract before attempting release.
- Whether text-level implicit/composition leakage can be detected with acceptable recall. Current literal checks cannot establish this.
- How many of the 107 nonexact public-fact cases are truly unauthorized policy disclosures versus malformed references, wrong values or gold mismatch. The current audit cannot assign that truth without independent adjudication.
