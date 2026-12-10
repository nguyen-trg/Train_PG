# Mention text contract — mention-text-v1

The machine contract is `mention-text-v1.schema.json`, derived by copying the official local_annotation schema. Official source schemas are unchanged. This is a private local model contract, never a public output format.

The root fields remain `documents`, `measures`, `facts`, `issues`. Each document contains `document_id` and `entities`; tokenized_text is rendered by the resolver. Each entity contains `identity`, `entity_type`, `action`, `token`, and a nonempty `mentions` list. identity replaces entity_id in the model-facing entity row; conversion restores entity_id exactly. Reference objects in measures and six fact groups retain `{document_id, entity_id}`, where entity_id refers to the proposed identity in that document. Identity is document-local; repeated spelling does not establish identity. Cross-document SAME_ENTITY is explicitly proposed and policy-gated.

Each entity mention and each fact evidence item uses:

```json
{"document_id":"d1","mention_text":"Nguyễn Ánh","occurrence":2}
```

`mention_text` is a nonempty exact substring. occurrence is a one-based index among all exact substring matches in ascending Unicode codepoint order, including overlapping substring matches. A unique occurrence can omit the disambiguator. Alternatively use `context_before` and/or `context_after`, exact immediately adjacent source strings. If occurrence and context are both supplied they must agree. Empty context does not disambiguate repeats. No normalization, case folding, whitespace rewriting, byte offsets, fuzzy search, first-occurrence fallback, or gold repair is allowed.

Ambiguous, absent, conflicting or hallucinated text rejects the entire prediction. Overlapping entity spans, including nested spans and duplicate same-position mentions, also reject atomically because the official text replacement cannot represent conflicting edits safely. Distinct repeated positions can share identity/token or have different model-assigned identities/tokens; the resolver never merges them. KEEP requires null token. TOKENIZE requires `[ENTITY_TYPE_N]` with N >= 1. Tokens cannot collide across distinct identities within a document or already occur in source. Document-local IDs, document completeness, fact/measure uniqueness, entity references, measure operands and evidence bounds are validated. Cross-document references are checked against the proposed bundle, without inferring identities.

On success, codepoint `[start,end)` offsets are computed from the exact source substring. Entity mentions and fact evidence convert to official Evidence objects. Replacements apply in descending position order. Measures, six relationship groups and issues retain their predicted content. No measure value, relation, missing entity or identity is inserted. On failure, no partially resolved output is released.

Public candidates use the unchanged gateway_release schema; explicit private `fact_bindings={public_fact_id: local_fact_id}` are an integration argument, not a public field. Bindings cover exactly the proposed public facts. Participants and result/direction/direct/ordered_groups must match the bound predicted graph. Local mention_text, identity tables, evidence and source mappings are never forwarded. The pipeline additionally blocks exact TOKENIZE mention literals in every candidate field. Full semantic/entity-completeness verification still requires trusted runtime evidence; the literal check alone is not a privacy proof.

The model's base-smoke input would use `contract.messages(model_input)`. No base model was invoked, no tokenizer budgets were measured, and no derived SFT training corpus was produced in this implementation. Checkpoint-430 emits Architecture A, so its raw numeric spans are not converted into fictitious B predictions. Label-derived inputs are isolated to offline resolver tests.
