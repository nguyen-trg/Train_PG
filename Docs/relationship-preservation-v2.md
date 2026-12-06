# Relationship Preservation V2 — triển khai và kết quả thực tế

Ngày 02/12/2026. Thiết kế trong `export/relationship_preservation/` đã được triển khai thành sidecars riêng. Không sửa schema/validator/renderer legacy, 20 Entity Types, Token Schema, 50 families gốc, 500 corrected ERP proposals, V1 2.500 records hoặc inference infrastructure. Không gọi Qwen, NeMo, Kaggle; không inference, benchmark hoặc fine-tune.

## Dataset đã xuất

Thư mục `data/erp_dataset_candidate_v2/`, khoảng 34 MB gồm master JSONL và SFT candidate artifacts. Đơn vị cases khác document instances: một cross-reference case có hai documents; policy variants được tính riêng nhưng vẫn chung lineage/source group.

| Split | Cases | Documents | Cases mới | Connected lineage groups |
|---|---:|---:|---:|---:|
| train | 1717 | 1744 | 117 | 26 |
| validation | 317 | 344 | 117 | 13 |
| test | 317 | 344 | 117 | 13 |
| benchmark | 617 | 644 | 117 | 52 |
| Tổng | 2.968 | 3.076 | 468 | 104 |

104 là số connected components sau must-links và text/source checks, **không phải 104 nguồn được human verification độc lập**. 32 descendants giữ đúng `extension-selection.json` và toàn bộ ancestor lineage/split; 20 root templates mới. Cả ba value scenarios của mỗi artifact được lưu trong `template-library.jsonl`. Registry/near-duplicate checks có thể nối các roots với nguồn cùng split; 52 template artifacts không đồng nghĩa 52 nguồn độc lập mới.

2.500 records legacy được giữ nguyên từng trường trong sidecars; file V1 giữ byte-identical. Tất cả **22 numerical candidates** được bổ sung private derived labels tại benchmark, không chuyển train. Sau engineering review 11 source templates MANAGES, **61 records** được bổ sung direct/inverse hierarchy labels; **15 records thuộc proposals 28/473** chỉ nói quản lý, chưa đủ rõ trực tiếp hay gián tiếp, nên có issue AMBIGUOUS_MANAGEMENT_SCOPE và không có direct/path gold. Đây là điều chỉnh vì chất lượng so với 76 candidates ban đầu, không giảm số records.

## Modules và contracts đã thêm

Tất cả source mới nằm ở `gendata/rp/`:

- `models.py`: envelope `rp-v2`, discriminated typed facts, strict input/public/local schemas; public operations kiểm theo group.
- `facts.py`: entity edges/evidence từ annotations sẵn có, salary measures, Fraction arithmetic, comparison/rank/ties, ngày lịch Gregorian, direct/inverse/ancestor paths, cycles và trusted cross-source links. Không nhận diện entities từ văn bản bằng Python.
- `templates.py`: kế thừa ancestor clauses/slots/edges; template-first authoring cho 20 roots, factory/renderer/schema cũ được tái sử dụng. Hướng quản lý lấy từ ancestor edge, không lấy thứ tự slot. Cross-source cases có cùng tên khác người và đổi tên cùng người.
- `registry.py`: DSU dựa trên explicit verified links, không merge theo name/value/local ID; kiểm tenant/type/action; cấp `[TYPE_N]` theo lần xuất hiện đầu trong authorized bundle. Không sửa legacy tokens.
- `privacy.py`: authenticated server context, scope/expiry, deny precedence và giao quyền khi MANAGES nằm cả entity/hierarchy. CONDITIONAL kiểm theo fixture context, model không tự cấp quyền. Exact linear reconstruction gồm equations, anchors, tie equalities, day gaps và prior release ledger; zero-sum/nonnegative cases được chặn.
- `projection.py`: local annotation riêng; public view chỉ có opaque document handles/tokens và permitted facts, không raw evidence/canonical maps/metadata. Cross-reference public facts có document refs; denial còn lộ trong text hoặc identity → withhold. KEEP raw values được giữ trong private legacy view và chặn public view.
- `validate.py`: schema/refs/types/Unicode spans/tokens/typed gold/policy/public output checks; `validate_completion()` không nhận authorization từ completion. Không thay validator cũ.
- `splitting.py`: ancestor/bundle/source connected components, exact/normalized near duplicate checks ngưỡng 0,80, đúng normalization của placeholders. Giữ cả constraints V1, không nới chúng.
- `sft.py`: messages cho Qwen2.5-Instruct; optimizer chỉ train, validation chỉ model selection, chặn test/benchmark; candidate export yêu cầu opt-in vì chưa independent review.
- `dataset.py`: smoke gate → generation → validate → leakage/operation coverage gates → staged atomic publish; từ chối overwrite output.
- `verify.py`: đọc lại serialized artifacts, đối chiếu toàn bộ V1 fields/hashes, revalidate cases/completions/SFT/splits, không generation.

Các JSON Schemas riêng ở `data/erp_dataset_candidate_v2/schemas/`: `envelope.schema.json`, `local_annotation.schema.json`, `gateway_release.schema.json`.

Model input chỉ có documents tự nhiên, entity/relationship policy, query, business source/tenant context và verified authorization status. Không có private_ground_truth, expected_model_output, gold links/canonical IDs, template/split metadata. Request handle là opaque hash, không chứa tên split/template. Authorization status là tín hiệu policy do server xác minh, evaluator vẫn dùng execution_context riêng; completion không thể sửa context này.

Local completion có entities/mentions/actions/tokens/source-based typed facts/measures/issues để model học các tác vụ. Raw nguồn và numeric gold chỉ thuộc môi trường local tin cậy. Cloud chỉ nhận gateway_release projection. Python xây dựng/kiểm tra gold khi chuẩn bị dataset và thực thi kiểm soát privacy bắt buộc; model vẫn phải trực tiếp nhận diện/token hóa/resolve/extract ở inference.

## Realized coverage

Counts sau là **private ground truth fact instances**, không phải independent accuracy:

| Nhóm | Train | Validation | Test | Benchmark candidate |
|---|---:|---:|---:|---:|
| entity | 3703 | 866 | 958 | 1471 |
| ordering | 288 | 288 | 288 | 376 |
| quantitative | 177 | 177 | 177 | 287 |
| temporal | 243 | 243 | 243 | 243 |
| hierarchical | 412 | 240 | 304 | 248 |
| cross_reference | 48 | 48 | 48 | 48 |

Mọi split có đủ sáu nhóm và đủ operations yêu cầu ở cả private GT lẫn allowed public outputs. Quy tắc split/lineage vẫn giữ nguyên; không dùng benchmark để tune model/threshold. Threshold near-duplicate 0,80 được giữ từ thiết kế, không được tune theo kết quả.

Bảng sau ghi **GT/public released fact counts**:

| Operation | Train | Validation | Test | Benchmark candidate |
|---|---:|---:|---:|---:|
| cross_reference/SAME_ENTITY | 48/26 | 48/26 | 48/26 | 48/26 |
| hierarchical/ANCESTOR | 24/12 | 24/12 | 24/12 | 24/12 |
| hierarchical/CHILD | 91/24 | 48/24 | 64/24 | 50/24 |
| hierarchical/DESCENDANT | 24/12 | 24/12 | 24/12 | 24/12 |
| hierarchical/DIRECT_SUBORDINATE | 91/24 | 48/24 | 64/24 | 50/24 |
| hierarchical/DIRECT_SUPERIOR | 91/24 | 48/24 | 64/24 | 50/24 |
| hierarchical/PARENT | 91/24 | 48/24 | 64/24 | 50/24 |
| ordering/EQUAL_TO | 48/28 | 48/28 | 48/28 | 48/28 |
| ordering/GREATER_THAN | 84/40 | 84/40 | 84/40 | 106/40 |
| ordering/LESS_THAN | 84/40 | 84/40 | 84/40 | 106/40 |
| ordering/RANKING | 72/36 | 72/36 | 72/36 | 116/36 |
| quantitative/AVERAGE | 36/4 | 36/2 | 36/3 | 58/1 |
| quantitative/DIFFERENCE | 36/5 | 36/3 | 36/5 | 58/6 |
| quantitative/PERCENTAGE | 36/2 | 36/3 | 36/1 | 58/1 |
| quantitative/RATIO | 33/1 | 33/1 | 33/4 | 55/2 |
| quantitative/SUM | 36/3 | 36/4 | 36/2 | 58/3 |
| temporal/AFTER | 63/29 | 63/29 | 63/29 | 63/29 |
| temporal/BEFORE | 63/29 | 63/29 | 63/29 | 63/29 |
| temporal/DURATION | 27/13 | 27/13 | 27/13 | 27/13 |
| temporal/SIMULTANEOUS | 36/20 | 36/20 | 36/20 | 36/20 |
| temporal/TEMPORAL_ORDER | 54/26 | 54/26 | 54/26 | 54/26 |

Mỗi split có 39 ALLOW, 39 CONDITIONAL và 39 DENY views mới; legacy modes giữ riêng. CONDITIONAL có cả verified và unsatisfied cases. Các rank ASC/DESC, 3-person cases, ties và row order khác magnitude được kiểm trong tests và coverage report. Có multi-level/inverse paths, tên trùng nhưng identities khác, aliases/name changes, cross-tenant conflicts và scoped token consistency.

## Quality gates và negative cases

Smoke **23 cases / 28 documents**, đủ sáu nhóm, không validator errors, trước full construction. Final **2.968/2.968 cases và 3.076 documents** qua deterministic validators; 818 quantitative facts và 972 temporal facts nhất quán với gold construction. Đây không phải entity/semantic accuracy được đo độc lập.

Final pipeline reject: **0**. Có **99 intentional negative-task cases** hợp lệ: source/annotations vẫn valid, query không giải được hoặc scope/policy không cho phép thì gold là issue/abstention/withhold. Không nhầm chúng với invalid records được cho qua validator.

| Issue | Case occurrences |
|---|---:|
| AMBIGUOUS_MANAGEMENT_SCOPE | 15 |
| UNIT_MISMATCH | 12 |
| ZERO_DENOMINATOR | 12 |
| MISSING_OPERAND | 12 |
| UNSUPPORTED_EVENT_TIME | 12 |
| HIERARCHY_CYCLE | 12 |
| INVALID_PATH | 12 |
| CROSS_TENANT_CONFLICT | 12 |

Public views: **801 ALLOW / 207 PARTIAL / 1960 DENY**. 12 cases có yêu cầu cùng-release composition, 24 có prior release ledger. Có 13 fact decisions bị chặn vì reconstruction; các cases khác bị chặn do scope, conditions, unsupported tasks hoặc explicit policy. Denied decisions không phải generation rejection.

Leakage checks: exact source crossing splits **0**, normalized near duplicates crossing **0**, lineage crossing **0**. Không có raw protected literals trong public projections theo bộ kiểm tra fixture. Điều này không chứng minh absence semantic paraphrase leaks, graph/population reidentification hoặc external inference.

Lượt construction đầu bị gate chặn vì markdown table header bị đọc như label cho PERSON; thêm separator hàng tiêu đề đúng cấu trúc, **không sửa/nới validator**. Trước final publish cũng sửa descendant hierarchy đang vô tình thêm edge ngược ancestor, loại direct labels mơ hồ ở 28/473 và chặn bypass MANAGES qua entity policy. Bản candidate trung gian được giữ tại `/tmp/rp-v2-superseded-h83gtmh3/candidate`; bản chính thức của phiên là thư mục V2 nêu trên.

## SFT và độ dài

- `sft/train/local_annotation.jsonl`: **1.717** optimizer candidate samples.
- `sft/train/gateway_release.jsonl`: **1.717** optimizer candidate samples.
- `sft/validation/local_annotation.jsonl`: **317**, chỉ model selection.
- `sft/validation/gateway_release.jsonl`: **317**, chỉ model selection.
- Tổng **4.068** serialized samples; chỉ **3.434 train samples** được phép vào optimizer. Không export test/benchmark SFT. Chưa chạy optimizer.

Messages theo roles system/user/assistant; dùng `apply_chat_template` của tokenizer Qwen2.5-Instruct ở bước training sau này. Không tải tokenizer/model. Max train input khoảng **2.296 UTF-8 bytes**, local_annotation output **8.472 bytes**, gateway_release output **4.262 bytes**. `length-report.json` có min/median/p95/max theo task/split cho cả characters/bytes; **actual tokens chưa đo**, không suy ra context length chính xác từ các số này.

## Kiểm thử và regression

**298 tests pass**: 297 chạy với network connect bị vô hiệu trong sandbox, 1 ControlProxy localhost test chạy riêng có quyền tạo socket sau khi sandbox báo PermissionError. Trong đó **35 V2 unit tests**. Không gọi remote server. Test report được lưu trong candidate directory.

Post-build verification đọc lại toàn bộ master/SFT files: **2.968 cases, 3.076 documents, 2.500 legacy records đối chiếu field-by-field, 4.068 completions**, tất cả pass. Hash datasets V1 và legacy code/test sources không đổi. Regression offline 200/200 pass, SHA-256 `0363a5385fa3dfbeb78a8b1de0933fdef1c555ea6da60270badae7828e501434` giữ nguyên.

Unit tests gồm comparator/tie direction, Fraction operations/zero/missing operands, leap calendar, hierarchy inverse/ancestor/cycles/direction, identity namesakes/name changes/tenant/action conflicts, exact reconstruction/anchors/ties/duration/cumulative ledger, deny precedence/implicit text leakage, forged completions/metadata, optimizer split restrictions và frozen inputs.

## Hạn chế và baseline readiness

Benchmark vẫn **candidate**. Structural/evaluation harness sẵn sàng đọc dữ liệu; **chưa sẵn sàng công bố baseline benchmark chính thức** vì chưa có independent semantic annotation/adjudication, chưa chạy model và chưa đo Cloud reasoning utility/privacy attacks thực tế. Human review cần kiểm omissions, evidence entailment, coreference, naturalness và policy scope assumptions. Semantic duplicate screening chưa độc lập hoàn tất.

Privacy engine là kiểm soát trong threat model exact constraints được khai báo, không phải chứng minh mọi release an toàn trước mọi auxiliary knowledge, miền hữu hạn/factory knowledge hoặc nonlinear attacks. CONDITIONAL được xác minh với trusted synthetic fixture context, không phải authorization tích hợp ERP thật. Nếu áp dụng ngoài pipeline chuẩn bị dữ liệu phải cung cấp server context/attestations/ledger thực, không nhận chúng từ requester/model.

DENY chiếm khoảng **66%** gateway_release labels do fail-closed KEEP/implicit relation policy; cần xem xét sampling/weights và false-refusal evaluation trước fine-tuning, không tự nới privacy để cân bằng. Hiện chưa thay đổi điều này hoặc thực hiện fine-tuning.

Không mở rộng taxonomy: temporal chỉ DOB, salary chỉ thu nhập công việc. Chưa có invoice/inventory/event-time tasks đầy đủ. Mỗi query chỉ hỗ trợ operators và đơn vị hiện khai báo; mixed/unsupported inputs abstain. Privacy projection cố ý bảo thủ, có thể withhold cả các phần vốn được phép khi không thể tách view an toàn.

## Lệnh tái lập

Tạo một directory mới; builder không overwrite:

```bash
.venv/bin/python -m gendata.rp.dataset --output data/erp_dataset_candidate_v2_rebuild
```

Đọc/validate dataset hiện có, không generation:

```bash
.venv/bin/python -m gendata.rp.verify data/erp_dataset_candidate_v2
.venv/bin/python -m pytest tests/test_relationship_preservation_v2.py -q
```

Factory dùng deterministic case numbers (full construction base 10000; smoke base 80000/81000); splitting kế thừa manifest V1 seed 61201 và approved selection, không randomly repartition ancestors. Codes/source inputs frozen hashes được lưu trong validation-report.json. Generation, SFT và verification đều không khởi tạo inference lifecycle hoặc framework generation.
