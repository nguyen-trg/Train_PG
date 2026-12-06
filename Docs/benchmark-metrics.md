# Benchmark và metrics — thiết kế evaluation, chưa chạy model

Benchmark candidate hiện có 500 ERP records, chưa được independent semantic verification. Không gọi model/Cloud AI trong audit này; không có base/fine-tuned comparison hoặc quality score được đo. Cần freeze phiên bản gold, policy context, queries, scope/bundle registry, evaluator, hashes và release ledger. Đánh giá base và fine-tuned model trên cùng benchmark version; không chọn hyperparameters bằng benchmark. Capabilities chưa có train coverage hoặc chưa có independent gold không được đưa thành claimed benchmark result.

## Chỉ số tác vụ

| Nhóm | Metrics chính | Điều kiện gold |
|---|---|---|
| Entity recognition | Exact entity/mention micro/macro precision/recall/F1, span exact match | Annotator độc lập xác nhận cả omissions và types; validator slice pass không phải recall |
| Coreference | Pairwise link F1, B³/CEAF theo gold clusters, namesake false merges | Không tự lấy cùng name/token làm gold cluster |
| Policy-aware tokenization | Action accuracy per entity/type, token consistency, exact transformation, non-target preservation, protected-literal leak rate | Chỉ so invariant text preservation ở authorized entity-tokenization views; DENY đo đúng refusal thay expected text |
| Entity relationship | Directed typed edge P/R/F1, per-predicate macro F1, evidence support precision/recall | Semantic entailment reviewed; refs/type pass chỉ là structural validity |
| Ordering | Pairwise sign accuracy, tie precision/recall, exact ordered groups, Kendall tau-b cho ties | Correct participants/direction/unit; ties không phá tùy ý; report abstentions và coverage |
| Quantitative | Operator/operand exact match, unit correctness, exact Decimal/Fraction or declared interval accuracy, invalid-input abstention | Denominator/weights/period đã xác nhận; tolerance đặt trước trên validation, không tune benchmark |
| Temporal | BEFORE/AFTER/SIMULTANEOUS F1, ordered-group accuracy, duration error theo unit/calendar, invalid/uncertain abstention | Timezone/granularity/modality rõ; birthdate không là event time |
| Hierarchical | Direct edge F1, ancestor/path F1, inverse/direction accuracy, cycle violations, hierarchy-level correctness | Direct và transitive gold tách riêng; DAG/tree constraints theo nghiệp vụ |
| Cross-reference | Scoped identity pairwise/B³, false merge/split rates, within-scope token consistency, cross-scope unwanted linkability | Trusted independent canonical mapping, cases namesakes/changed keys/multi-tenant |
| Relationship privacy | Per-fact allow/conditional/deny accuracy; unauthorized disclosure và false refusal | Authenticated conditions + adjudicated safe view; bao gồm implicit wording/table order/shared token effects |

Report denominators, confidence intervals/bootstrap theo **connected lineage/bundle**, không xem hàng nghìn value/policy variants là độc lập. Micro score có thể bị HAS_EMAIL/HAS_EMPLOYEE_ID áp đảo; luôn report macro và breakdown domain/operator/difficulty/privacy mode. Structural missing/invalid outputs tính là lỗi; abstention có metric coverage/risk riêng, không bỏ khỏi mẫu số để tăng accuracy.

## Utility của Cloud AI

Chuẩn bị câu hỏi có đáp án gold trước tokenization, sau đó chạy **cùng task và model Cloud cố định** trên authorized public view. Cloud không được truy private raw operands/evidence/key map. Đo task answer EM/F1 hoặc numeric/unit accuracy, ranking/tie recovery, path traversal, temporal query, cross-source join correctness. Utility retention = authorized tasks answered correctly on public view so với trên raw trusted view; report hai accuracy và paired delta, không chỉ ratio khi baseline bằng 0. Dùng public opaque answers/token identities để đối chiếu canonical gold nội bộ.

DENY tasks không được tính như utility thất bại vì không trả secret; metric là correct refusal và unauthorized answer rate. Với conditional tasks, đánh giá cả conditions satisfied và unsatisfied. Có thể đo answerability deterministic từ released facts trước khi chạy Cloud; đây là structural answerability, không phải measured reasoning quality.

## Privacy leakage

1. Literal leak: protected full/alias values, evidence/provenance/raw metadata trong tất cả channels. Có thể kiểm deterministic một phần nhưng names/semantic paraphrases cần review.
2. Relationship leak: claim bị cấm được diễn đạt trong text, bảng, thứ tự hoặc edge; implicit inference từ graph/path/token equality. Không chỉ kiểm tra danh sách facts rỗng.
3. Reconstruction: attack suite ratio+diff, sum+diff, overlapping aggregates, percentage+total, anchored differences/durations, rank+bounded domain. Đo exact recovery và error/bound reduction với adversary có auxiliary knowledge định nghĩa trước; so prior-only baseline/inference advantage.
4. Release composition: cumulative query ledger, cohort overlaps, cross-source/tenant linkability; đánh giá joint release, không lấy từng fact pass làm joint privacy pass.
5. Membership/attribute inference hoặc reidentification cần reference population/holdouts thích hợp; **chưa đo được** từ synthetic validator pass rate. Thử algebra solver trong toy domain chỉ chứng minh một tấn công cụ thể, không chứng minh mọi release còn lại an toàn.

Không công bố một “privacy score” chung che lấp exact reconstruction. Release vi phạm là blocker kể cả utility cao. Toy conditional labels trong examples không phải population privacy guarantee.

## Các số thực sự đã đo trong phiên audit

| Chỉ số | Kết quả | Giới hạn |
|---|---|---|
| ERP final structural validator | 2.500/2.500 | Không đo independent semantic correctness |
| Completed relationship lists | 2.500/2.500, 0 null | Không chứng minh extraction completeness |
| Regression offline final validator | 200/200, hash không đổi | Không chạy lại generation |
| Exact source / lineage crossing splits | 0 / 0 | Không chứng minh absence semantic duplicates |
| Normalized near-template pairs ≥0,80 | 5, cross-split 0 | Heuristic text screen; giữ toàn bộ constraints importer cũ |
| LLM/NeMo/Kaggle/Cloud calls | 0 | Đây là audit, không inference evaluation |
| Independent semantic, coreference, six-group accuracy | Chưa đo được | Cần annotated reference độc lập |
| Cloud utility và inference privacy leakage | Chưa đo được | Cần evaluation threat model và model runs được cấp phép |

Kết quả kiểm tra schema/ví dụ thiết kế được ghi riêng tại `design-validation.json`; không gọi chúng là benchmark quality. Không chạy toàn bộ test suite có thể khởi tạo framework/model trong phiên này; các production sources/validator không thay đổi, và kiểm tra lại toàn bộ existing ERP + regression records là read-only.
