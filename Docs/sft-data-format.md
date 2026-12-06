# Định dạng SFT và model contract — đề xuất v0.1

Không sửa exporter hiện tại. `gendata/sft.py` đang export policy + source_text làm prompt; completion có tokenized_text, entities/offsets/actions/tokens và relationships triples, không raw evidence. Nó chặn benchmark theo filename/provenance nhưng chưa hiểu các nhóm typed facts, relation policy, scope hoặc private sidecar. Không đưa envelope riêng tư thẳng vào exporter này.

## Ba đối tượng phải tách

1. **Model input nội bộ Gateway**: documents tự nhiên chưa che; entity privacy policy; relationship policy; authenticated scope tenant/purpose/recipient/request/time; query cần xử lý; `source_context` là metadata nguồn/key namespace đã xác thực, không chứa gold link clusters. Không có gold graph, trusted key map, numeric gold hay expected output. Trusted identity-resolution service cung cấp link attestation cho Gateway khi nghiệp vụ cần; không coi raw text là đủ để chắc chắn cross-source identity.
2. **Private ground truth**: nguyên legacy records, spans/identity/mentions/actions/tokens/evidence; measures chuẩn hóa; typed facts stated/derived/trusted; authority/mapping; per-fact release decisions; threat assumptions và lineage. Dùng để train/evaluate nội bộ, không phải output Cloud.
3. **Expected model output/public view**: text/tokens được phép, public entity refs/types, released typed facts, decision/reason codes. Không có raw values/evidence/source entity IDs/canonical keys/scopes real metadata bị cấm. DENY có thể không có documents; PARTIAL chỉ trả phần kiểm chứng được phép.

`example-records.jsonl` là container master có cả ba. **Không gửi toàn bộ line sang Cloud**. Chỉ `expected_model_output` là public release; `model_input` thuộc biên tin cậy Gateway. Mọi public projection vẫn cần kiểm tra authorization và inference leakage thật, không dựa vào việc JSON Schema pass.

## Tác vụ model phải học

Model phải nhận diện đúng entity types/mentions, phân biệt namesakes và coreference, áp dụng policy cho actions/tokens, giữ text ngoài spans khi entity-tokenization view được phép, extract claims đúng hướng/evidence, chuẩn hóa measure và trả typed relations/results theo query, nhận biết uncertainty và không công bố quan hệ bị cấm. Python chỉ xây dựng và kiểm tra gold trong chuẩn bị dataset, không thay năng lực model ở inference.

Có thể dùng SFT multitask với `task=local_annotation` và `task=gateway_release`:

- `local_annotation`: prompt chỉ có input, completion có entity spans/types/identity refs + source relationship/fact predictions; output được giữ nội bộ. Gold raw mention text không cần lặp lại trong completion nếu có offsets, evidence refs thay evidence literal. Không trộn local annotation output với Cloud release.
- `gateway_release`: prompt chỉ có input và attestation được cấp phép khi cần; completion chỉ safe public view đã được gold-reviewed, gồm abstention/partial/deny. Không thêm raw operands hoặc phép tính trung gian có thể lộ secret vào reasoning/chains-of-thought.

Schema JSON của gói mô tả **master design envelope**, chưa phải production JSON Schema cho hai completion contracts. `private_ground_truth` không phải response model bắt buộc sinh toàn bộ; tách thành completion projections sau approval. Local benchmark đo annotation riêng; Cloud benchmark chỉ nhìn released view.

## Ví dụ chat serialization (mô tả, không export dữ liệu)

```json
{"messages":[{"role":"system","content":"Bạn là Privacy Gateway. Chỉ công bố thông tin được cấp phép trong phạm vi xác thực."},{"role":"user","content":"<JSON model_input, không chèn private_ground_truth>"},{"role":"assistant","content":"<JSON expected_model_output đã review>"}],"metadata":{"task":"gateway_release","split":"train","lineage_ids":["<private dataset bookkeeping>"]}}
```

Metadata chỉ cho training infrastructure, không chèn vào text hoặc gửi Cloud. Không đưa schema/example_id/lineage/gold decisions làm shortcut trong prompt. Policy-scoped authority có thể đến từ service; model không được tự xác nhận `composition_check_passed` để bỏ authorization gate.

## Token identity và relationship release

Record-local legacy tokens giữ nguyên `[TYPE_N]`. Multi-document output mới cần allocator cùng scope theo thứ tự xuất hiện đầu tiên và canonical mapping nội bộ; khác thứ tự local IDs có thể đổi số token ở public view so với legacy record. Example `cross-reference-true` minh họa `d2/PERSON_2` và `d1/PERSON_1` cùng public token, không coi legacy renderer hiện có đã làm được điều đó. Vẫn giữ master legacy record/tokenized_text nguyên vẹn để validator v1 kiểm tra.

Quan hệ cấm nhưng lộ trong text: output DENY/withhold, không phá invariant của legacy renderer. New safe semantic text transformation nếu cần là feature riêng chưa được triển khai. Model không được suy rằng luôn trả nguyên tokenized_text khi policy không cho phép quan hệ còn lại.

## Export và split gate cần bổ sung

Chỉ train split mới được chuyển thành optimizer samples. Validation dùng development evaluation, test và benchmark chỉ evaluation. Giữ group IDs cho mọi tasks/policy variants/derived facts/source bundles trước export. Không đưa cùng source vào train dưới local_annotation rồi benchmark dưới gateway_release. Exporter mới phải kiểm independent-review eligibility, schema version, policy context, full lineage closure và explicit split—not chỉ filename. 2.500 candidates hiện chưa tự động eligible; benchmark chưa độc lập kiểm định.

Cross-reference examples dùng source_context xác nhận cùng employee-key namespace cho hai nguồn, để Gateway có cơ sở sử dụng matching employee keys. Đây là attestation fixture, chưa có chữ ký/service production; không được tin boolean verified_by_gateway từ input requester không xác thực. Canonical clusters vẫn chỉ ở private gold.

KEEP vẫn có token:null trong legacy annotation và giữ value trong text khi được cấp phép. Public graph có thể dùng local opaque node ref e1/e2 cho KEEP, tách biệt token; không cấp token TOKENIZE giả cho KEEP. Binding của TOKENIZE phải dùng đúng cú pháp [TYPE_N]; scoped allocator mới vẫn giữ type/counter rules.
