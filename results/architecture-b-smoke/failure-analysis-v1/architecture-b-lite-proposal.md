# Architecture B-Lite — proposal v0 (inference chưa kiểm chứng)

Trạng thái: **CODEC_FEASIBLE_ON_FIXTURES; NOT_INFERENCE_VALIDATED**. Đây là proposal và prototype codec offline, không phải implementation/runtime switch. Giữ nguyên Span Resolver v1, Policy Engine v1, Evaluator V2 và fail-closed gate. B hiện vẫn NEEDS_REVISION; trusted public release vẫn BLOCKED.

## Mục tiêu và quyết định thiết kế

Giảm số tầng JSON và phần text lặp mà model phải sinh, đồng thời giữ mọi entity, identity, action/tokenization, measures, issues và sáu nhóm relationship. Chọn flat **named entity objects** để tránh thêm một tuple entity dài nhiều vị trí; chỉ mention và quote dùng tuples nhỏ, có arity cố định. Giữ taxonomy, operation names và tất cả thuộc tính fact/measure chính thức. Không chuyển thành Architecture C, không chia thêm inference stages.

Luồng đề xuất:

```text
Model sinh private B-Lite
  → adapter strict từ compact layout sang B-v1 mention-text contract
  → Span Resolver hiện tại (không sửa)
  → official local_annotation hiện tại
  → đường public/policy/gate hiện tại, vẫn thiếu Trusted Runtime Verifier
```

Adapter chỉ đổi representation, mở rộng references và cấu trúc có sẵn. Không tạo entity/relationship, không infer action/identity, không sửa source string, không chọn occurrence bằng gold hoặc heuristic. Model vẫn chịu trách nhiệm extraction, token assignment, operands/values và quan hệ. Đây không phải semantic verification layer.

## Contract compact đề xuất

Root có đúng sáu arrays: `documents`, `entities`, `quotes`, `measures`, `facts`, `issues`. Entity/measure/fact IDs vẫn do model sinh. Root không chứa public output hoặc authorization claim.

Ví dụ **minh họa độc lập**, không phải một prediction/gold case:

```json
{
  "documents": ["d1"],
  "entities": [
    {"document_id":"d1","identity":"PERSON_1","entity_type":"PERSON","action":"TOKENIZE","token":"[PERSON_1]","mentions":[["Lan",1]]},
    {"document_id":"d1","identity":"EMAIL_1","entity_type":"EMAIL","action":"TOKENIZE","token":"[EMAIL_1]","mentions":[["lan@example.invalid",1]]}
  ],
  "quotes": [["q1","d1","Lan dùng email lan@example.invalid.",1]],
  "measures": [],
  "facts": [{
    "fact_id":"f1","origin":"stated","source_visible":true,
    "evidence":["q1"],"group":"entity","operation":"HAS_EMAIL",
    "subject":{"document_id":"d1","entity_id":"PERSON_1"},
    "object":{"document_id":"d1","entity_id":"EMAIL_1"}
  }],
  "issues": []
}
```

Ví dụ chỉ resolve được khi runtime `source_text` thực sự có các chuỗi trên ở occurrence đã khai. Không lấy ví dụ này làm nội dung nguồn hay thêm vào actual predictions.

| Field | Ý nghĩa/validation |
|---|---|
| documents | Danh sách document IDs model khai, theo thứ tự; phải đủ cả document không có entity. Không tự điền từ input để cứu output thiếu. |
| entities[].document_id | Scope document cho entity và mọi mention của entity đó. |
| identity | Giữ nguyên B-v1 document-local identity; refs.entity_id trỏ identity này. Tên trùng không tự gộp; tenant ID không phải identity. |
| entity_type, action, token | Taxonomy hiện tại; KEEP→null; TOKENIZE→[TYPE_N], ID/token consistency do validator/resolver hiện tại kiểm. |
| mentions | Mỗi phần tử đúng `[mention_text, occurrence]`; text exact, occurrence integer >=1, one-based, tính cả overlapping substring matches. Không context_before/context_after. Không đoán first occurrence. |
| quotes | Mỗi phần tử đúng `[quote_id, document_id, mention_text, occurrence]`; selector exact cho fact evidence, dùng chung khi thực sự cùng source slice. Quote ID/value phải duy nhất, không quote thừa. |
| facts[].evidence | Danh sách quote IDs model đã khai; mở rộng về Evidence selector của B-v1. Unknown quote hoặc thiếu evidence bị từ chối. |
| measures, các field fact khác, issues | Sao chép nguyên giá trị/field từ model; không tự tính, điền default, bỏ participant hay sửa referential errors. |

Occurrence-only là subset canonical của selector B-v1 hiện tại. Nó loại gánh nặng tự sinh hai context strings, và không tạo ngoại lệ cho selector sai. Một mention mơ hồ không có occurrence hợp lệ vẫn bị từ chối. Overlap giữa entities, missing/hallucinated text, token collision và unknown entity/measure references vẫn do resolver cũ từ chối atomically.

## Giữ đủ sáu nhóm relationship

| Nhóm | Những gì giữ nguyên ngoài evidence representation |
|---|---|
| entity | group/operation, subject/object refs và hướng |
| ordering | measure IDs, direction, ordered_groups, tie_method |
| quantitative | operands measure IDs, result numerator/denominator/unit, definition |
| temporal | measures, direction, ordered_groups, result, calendar, granularity |
| hierarchical | subject/object, path, hierarchy_id, direct và operation hướng tương ứng |
| cross_reference | members refs xuyên documents, scope_id, SAME_ENTITY |

Tất cả facts giữ fact_id, origin và source_visible khi có. Measures giữ measure_id, owner, value_entity, dimension, value, date, comparison_context khi có. Không drop optional field đã được model khai chỉ để rút ngắn output. Policy/identity authorization không được suy ra từ sự tồn tại của fact; public gate tiếp tục kiểm riêng, fail-closed khi thiếu bằng chứng.

## Chuyển đổi lossless và giới hạn chính xác của tuyên bố

1. Kiểm root keys/array types, tuple arity/types, document membership, uniqueness và quote references. Reject unknown/extra fields, duplicate quote IDs/values, unused quote, malformed occurrence; không silent-ignore.
2. Dựng các LocalDocument B-v1 theo đúng documents[] model khai; chuyển flat entities vào document tương ứng, giữ relative order và toàn bộ entity fields.
3. Mở mention tuple thành `{document_id,mention_text,occurrence}`; không normalize Unicode, case hoặc whitespace.
4. Mở evidence quote IDs bằng chính quote table model sinh. Giữ nguyên fact/measure/issue content còn lại.
5. Validate bằng **annotation_schema() B-v1 không đổi**, rồi gọi **resolve(model_input, expanded)** không đổi. Offset là Unicode codepoint; missing text, ambiguity, occurrence sai, overlap và invalid refs vẫn bị chặn.
6. Kiểm official schema như luồng cũ. Không đưa mention_text, quote table, identity mapping hay evidence vào public output. Verifier blocker không thay đổi.

Phạm vi lossless: các source-grounded official annotations thuộc domain resolver hiện tại, với ID/action/token/fact/measure values và source evidence spans biểu diễn được bằng exact substring + occurrence. `official_out == expected_official` được kiểm equality toàn bộ object, không chỉ F1.

Không tuyên bố codec chấp nhận mọi JSON đúng official schema: schema có thể cho spans ngoài bounds, overlap hoặc token/action không nhất quán mà resolver vẫn phải từ chối. Không giữ bytewise context_before/context_after của B-v1; chúng không nằm trong official schema. Một selector B-v1 đã hợp lệ có thể canonicalize theo chính source/predicted selector để giữ cùng span, nhưng prototype chỉ dùng thao tác đó để tạo **fixtures kỳ vọng**. Runtime adapter compact→B-v1 không có canonicalization/backfill và không đụng vào actual smoke predictions.

## CPU feasibility thực tế

- 23/23 historical smoke fixtures round-trip equality.
- 1.717/1.717 Train và 317/317 Validation fixtures round-trip equality.
- Fact counts bảo toàn: `{"cross_reference": 96, "entity": 4569, "hierarchical": 652, "ordering": 576, "quantitative": 354, "temporal": 486}`.
- 17 scanner/codec tests pass, zero failures/errors/skips; gồm duplicate keys trong malformed raw, repeated subobjects, quote-ID/value duplication, unknown/unreferenced quote, document duplication/membership, tuple typing/arity, hallucinated text, invalid occurrence, token collision, entity/measure references.
- Các negative tests để resolver cũ quyết định failure; không biến chúng thành successful partial outputs.

Gold chỉ được đọc để dựng expected fixtures và đo token lengths offline. Nó không được cấp cho proposed decoder hay resolver; equality check có gold ở phía test. Đây không phải chất lượng inference, resolver recovery rate trên raw, hoặc dữ liệu training mới. Không có B-Lite raw prediction nào được sinh trong công việc này.

## Token accounting trên cùng 23 smoke fixtures

| Đại lượng | B hiện tại | Draft B-Lite |
|---|---:|---:|
| Prompt mean / max | 3986.52 / 4045 | 1325.52 / 1384 |
| Reference compact mean / max | 2730.22 / 4797 | 1732.00 / 2545 |
| Reference spaced mean / max | 3188.83 / 5440 | 2131.65 / 3108 |
| Generated mean | 3791.96 | **Chưa inference** |

Compact reference giảm **36.56%** tổng tokens so B; không gian facts/measures không bị bỏ. 292 fact-evidence selectors được biểu diễn bằng 78 unique quotes trên 23 fixtures; việc intern evidence giảm text copy lặp. Draft prompt giảm **66.75%** tokens so actual B prompt. Đây là so độ dài của draft protocol prompt, không phải controlled semantic ablation hay assurance rằng model sẽ tuân thủ tốt hơn. Các chữ ký group/operation và protocol trong draft còn cần review; full authoritative schemas vẫn ở validator phía CPU.

File [b-lite-draft-system-prompt.txt](b-lite-draft-system-prompt.txt) là bản đề xuất để đo tokenizer, chưa gắn vào runner. Nó chứa taxonomy, entity/mention layout, quote table, ref convention, value fields và sáu group signatures, thay cho schema dump nhiều annotations. Một nonempty fixed synthetic example phù hợp Train-only có thể được cân nhắc sau review; chưa thêm few-shot hoặc dùng prompt này để inference.

## Rủi ro và việc cần xác minh trước một smoke mới

- Flat objects có thể giảm lỗi tầng nhưng hai dạng tuple và quote-ID references thêm một loại lỗi mới. Không có bằng chứng inference rằng lợi ích lớn hơn chi phí reference reasoning.
- Prompt ngắn hơn có thể làm mất guidance mà model cần. Cần review full field semantics/taxonomy và unambiguous serialization example; không tối ưu bằng cách bỏ nhiệm vụ hoặc lọc khó sau generation.
- Compact JSON không ngăn repetition/duplicate keys, không bảo đảm đóng root trước EOS. Cần kiểm strict duplicate-key handling ở boundary của adapter tương lai; prototype encoder không phải một decoder có grammar constraints.
- Generation config dùng `<|endoftext|>` 248044 khác tokenizer EOS `<|im_end|>` 248046. Cần instrumentation riêng lưu exact generated token IDs và termination reason trong artifacts local trước decode. Không thể kết luận token nào đã bị skip từ raw hiện tại. Không thay stop IDs cùng lúc với representation rồi gọi đó là một phép so sánh tương đương.
- Giữ cap local 6.144, model/revision/seed/precision/greedy như cũ trong mọi proposal so sánh; không tăng cap để che loop. Không hứa latency/VRAM/F1 cải thiện từ token estimates.
- Protected local annotations vẫn private. Không tự render public facts từ gold, không issue trusted capability, không biến reference validity thành policy authorization. Trusted Runtime Verifier vẫn là blocker.

Sau này, nếu được giao implementation/smoke, cần version adapter/model-facing contract riêng dưới B-Lite, chạy lại CPU tests và lưu raw/termination telemetry nguyên vẹn. So pre-resolution text recognition, strict resolved spans, identity/tokenization, refs và đủ sáu fact groups; tách JSON/schema/selector failures và raw/post-gate privacy như cũ. Không chuyển sang Full Benchmark hoặc fine-tuning tự động.

## Điểm dừng

Đã hoàn thành proposal và CPU codec feasibility. Không sửa Span Resolver, Policy Engine, Evaluator V2, gate, official schemas, source data, baseline, adapter, generation cap hay raw predictions. Không triển khai vào runtime, không inference mới, không fine-tuning, không Full Benchmark. B-Lite vẫn là giả thuyết cần kiểm chứng bằng một công việc được giao tiếp theo.
