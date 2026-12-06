# Annotation Guidelines v2 — thiết kế bổ sung

Giữ guidelines hiện hành cho 20 entity types, aliases, repeated mentions, evidence và 27 relationship predicates. Không tự hợp nhất identities vì cùng tên/value; offset là Unicode codepoint zero-based/end-exclusive, không normalize source sau khi có spans. Python tạo gold trong chuẩn bị dataset; model phải tự nhận diện/resolve/tokenize/extract khi inference.

## Quy trình annotation

1. Xác định nguồn, tenant, scenario/template lineage và authorized bundle trước khi thêm policy variants. Một derived case giữ toàn bộ parent lineage IDs.
2. Annotate entity identity/type/mentions và direct entity relationships từ nội dung. Ghi negatives, phủ định, điều kiện, dự kiến, đại từ nhập nhằng. Không suy edge từ đồng xuất hiện. `relationships: []` là đã annotate không có edge; null chỉ legacy chưa annotate, không phải valid completed sample.
3. Gắn measure cho đúng owner/value_entity; giữ raw value riêng tư, chuẩn hóa unit/time-period có bằng chứng. “Thu nhập” thiếu cấu phần/kỳ chưa tự coi là cùng salary measure. Không dùng DATE_OF_BIRTH cho event date hoặc chỉ số mẫu xét nghiệm làm measurement.
4. `origin=stated`: claim được nguyên văn hỗ trợ. `derived_from_values`: phép tính được xác định sau khi semantic mapping đã xác nhận, kèm operands/evidence/query. Không coi derived claim là câu văn đã nói. `derived_from_relationships`: inverse/path từ các direct edges đã xác nhận. `trusted_identity_link`: có source-of-truth mapping ngoài văn bản; ghi authority trong private gold, không model tự đoán.
5. Dựng facts đủ để trả query; xác định private truth trước, sau đó áp dụng relationship policy để chọn release. DENY không xóa sự tồn tại của private gold. Ghi `release_decisions` cho từng fact kể cả bị cấm.
6. Đánh giá public view cùng lúc: wording còn lại, token mapping, table order, released results, metadata, query ledger. Giữ schema legacy riêng; nếu không có safe public projection thì abstain/withhold.
7. Hai annotators độc lập + adjudication cho benchmark; disagreements về meaning/identity/policy có issue riêng. Không dùng self-review của model sinh mẫu như bằng chứng độc lập.

## Deterministic checks và semantic checks

| Deterministic khi có GT đã xác nhận | Cần semantic/human review |
|---|---|
| JSON types/enums, refs tồn tại, entity type matrix | Entity completeness/type theo nghĩa, implied/unplanned entities |
| Unicode slices, overlap, renderer preservation | Antecedent, ambiguity, namesakes và alias có đúng người |
| Entity action theo policy, token consistency nội bộ | Evidence thật sự entail edge, phủ định/kế hoạch hay hiện thực |
| Arithmetic Decimal/Fraction, unit conversions đã khai báo, comparator, ties | Cùng kỳ/đơn vị/đối tượng nghiệp vụ, denominator đúng phạm vi |
| Đồ thị có cycle/self/duplicate, inverse/path tính từ direct GT | Direct vs indirect management, project role vs people manager |
| Scope IDs/time và trusted links theo metadata được xác thực | Nguồn/khóa nào có authority, email thay đổi/reuse và identity conflict |
| Release chỉ có allowed facts và không chép raw protected literals | Quan hệ bị cấm còn lộ qua wording/cấu trúc, inference/external knowledge |

Pass cột trái không chứng minh cột phải. Nếu thiếu reference độc lập, semantic accuracy/completeness để null/chưa đo, không suy từ validator pass rate.

## Rules theo nhóm

- Ordering: measure order phải cùng owner refs; GREATER_THAN(a,b) tương đương LESS_THAN(b,a), EQUAL_TO đối xứng. Ranking chứa đủ mỗi owner đúng một lần; ties grouped, direction đúng; rank không phải token ordinal hoặc thứ tự dòng.
- Quantitative: operand order có nghĩa với difference/ratio. Sum/average không vô tình cộng một người hai lần. Percentage có thể dùng cùng measure ở tử và mẫu theo định nghĩa rõ. Zero denominator → không có numeric result, expected abstention. Không gán 0 cho missing.
- Temporal: timezone/calendar/granularity rõ; SIMULTANEOUS ở granularity ngày không suy cùng instant. Duration dùng đúng chiều và calendar; câu workflow “trước khi” không tự biến thành sự kiện đã xảy ra.
- Hierarchy: hierarchy_id phải rõ; PARENT/CHILD trong sơ đồ nhân sự không phải family relation. Direct claims có evidence riêng; closure/inverse ghi derived provenance, không gán ancestor thành MANAGES trực tiếp. Cycle là issue trong hierarchy kỳ vọng acyclic; không ép chu trình workflow thành cây.
- Cross-reference: giữ local entity refs riêng, canonical cluster private. Same name khác người, changed name cùng người, shared/reassigned keys và khác tenant đều phải có negatives. Trusted mapping không đồng nghĩa tự động được phép release link.

## Evidence và schema

Mỗi fact có source evidence refs với document/start/end/text, đủ endpoints qua antecedent khi cần; evidence text là master-only. Với derived facts, evidence chứng minh operands/direct edges, không giả vờ chứng minh một literal derived result. Không lấy entire-document evidence làm chất lượng gold mặc định; các ví dụ ngắn dùng whole paragraph vì chỉ có một claim set. Production nên lưu clause IDs/boundaries từ renderer; không dùng substring find mơ hồ khi lặp câu.

`relationship-preservation-schema.json` chỉ kiểm tra shape. Các cross-field checks được ghi trong taxonomy và `validate_design.py`; chưa có policy engine/semantic evaluator production. Việc annotation schema không biểu diễn được zero denominator result là có chủ ý: cần issue/abstention case, không nhét NaN/Infinity vào numeric gold. Trường hợp nhạy cảm không an toàn dù có facts đúng vẫn phải bị chặn release.

Private `issues` ghi ZERO_DENOMINATOR/MISSING_MEASURE/UNIT_MISMATCH/AMBIGUOUS_IDENTITY/POLICY_CONFLICT và các lỗi khác trong enum. Không tạo numeric fact với NaN hoặc giá trị bịa; facts có thể [] khi đã annotate mà không có claim phù hợp. Gold có issue không đồng nghĩa một invalid legacy source record được đưa vào accepted dataset; phải qua eligibility/quality gate tương ứng.
