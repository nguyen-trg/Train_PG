# Relationship Preservation Taxonomy — thiết kế v0.1

Đây là lớp biểu diễn tác vụ trên Entity Taxonomy 20 types và Token Schema hiện hành, không phải thay thế 27 predicates bằng một danh sách phình to. Private fact thuộc một nhóm chính; policy có thể áp dụng đồng thời nhiều nhóm theo nghĩa của fact. Typed refs luôn có document_id + entity_id; không so sánh hai local entity IDs giữa các documents.

| Nhóm | Biểu diễn | Định nghĩa và ràng buộc |
|---|---|---|
| Entity | `subject/predicate/object` | Giữ nguyên 27 directed predicates trong `gendata/relationships.py`, evidence source; 21 có mặt ở ERP |
| Ordering | GREATER_THAN, LESS_THAN, EQUAL_TO | So sánh **measure** cùng dimension/unit/kỳ; hướng subject là owner của operand đầu; không so sánh token ordinal |
| Ordering | RANKING + ASC/DESC + ordered_groups | Mỗi nhóm là tie; nhóm theo thứ tự yêu cầu; khai báo dense/competition, đủ participant không lặp |
| Quantitative | DIFFERENCE, RATIO, SUM, AVERAGE, PERCENTAGE | Typed operands, result, unit, definition và provenance; không thêm các phép tính thành entity edges |
| Temporal | BEFORE, AFTER, SIMULTANEOUS, DURATION, TEMPORAL_ORDER | Typed time measures/event refs ở phiên bản tương lai; calendar, granularity, timezone khi có thời điểm; asserted vs planned phải phân biệt |
| Hierarchical | DIRECT_SUPERIOR/SUBORDINATE, ANCESTOR/DESCENDANT, PARENT/CHILD | Có hierarchy_id, direction, direct flag và path; cha/con là nút trong hierarchy được đặt tên, không tự nhận là họ hàng |
| Cross-reference | SAME_ENTITY + members + authorized scope | Trusted canonical mapping riêng tư; tokens thống nhất **chỉ trong scope được cấp phép**, không phải global pseudonyms |

## Predicates legacy và type compatibility

Không đổi nghĩa nhãn cũ. WORKS_FOR/PARTICIPATES_IN là legacy, không tự sửa mọi record thành EMPLOYED_BY/WORKS_ON. MEMBER_OF cần DEPARTMENT, không thuộc 20 types nên không dùng cho mẫu mới. HAS_ATTRIBUTE rộng không phải giấy phép gán quan hệ không được văn bản chứng minh. Type matrix chuẩn vẫn là `gendata/relationships.py`; JSON Schema chỉ kiểm tra enum, kiểm tra matrix cần Python.

MANAGES(P1,P2) hiện là quản lý trực tiếp trong ngữ cảnh biên soạn. Sidecar có thể thêm DIRECT_SUPERIOR và inverse; policy phải xét cả `entity` lẫn `hierarchical`. MANAGES không ngầm là project manager, ownership, cấp bậc lương hoặc tổ chức mẹ/con. EMPLOYED_BY + PROJECT_OF không đủ chứng minh hierarchy. Ancestor chỉ suy ra từ path hợp lệ, không có cycle; DAG được phép nếu nghiệp vụ khai báo đa quản lý, không ép single-parent toàn cục.

## Định lượng và thứ tự

DIFFERENCE(a,b)=a-b, có dấu. RATIO(a,b)=a/b, mẫu khác 0. SUM dùng các thành phần không trùng phạm vi; AVERAGE phải định nghĩa trọng số, mẫu số, missing values. PERCENTAGE trong fixtures là `100*numerator/sum(denominator_members)`; operand đầu là tử, các operand còn lại tạo mẫu. Một entity có thể xuất hiện cả tử và thành phần mẫu có chủ ý, khác với cộng trùng dữ liệu ngoài ý muốn.

Chỉ so sánh cùng tiền tệ, kỳ và đơn vị sau chuẩn hóa được xác nhận. Dùng Decimal/Fraction cho gold, không float equality; ratio/percentage dimensionless, difference/sum/average cùng unit với nguồn. Không chia 0, không dựng ratio của phép đo không có meaningful zero. Giá trị thiếu/không hợp lệ → abstain và issue, không bịa số. Ranking ties cần equality/tolerance định nghĩa trước; ASC/DESC đảo thứ tự nhóm, không phá tie. Không suy chức vụ từ lương cao.

## Thời gian

BEFORE/AFTER là thứ tự thời điểm, không phải nguyên nhân. SIMULTANEOUS chỉ cùng mốc tại granularity đã chọn, không nhất thiết cùng instant. DURATION có chiều from→to, ngày lịch khác 24 giờ quanh DST; không dùng year≈365 hoặc month≈30 mặc định. Fixtures dùng DOB ngày lịch Gregorian, không có giờ hoặc múi giờ bị ngầm bịa; 1990-01-01→1992-01-01 là 730 ngày. Chưa hỗ trợ event timestamps ở production và schema v0.1 này chỉ chấp nhận birth_date measures.

“Kiểm tra trước khi thanh toán” có thể là rule/planned workflow, không phải hai event đã diễn ra. Semantic annotation phải xác định modality, actor, event, evidence; phép tính deterministic chỉ thực hiện sau khi mapping ấy đã xác nhận.

## Cross-reference và phạm vi

Identity resolution cần tenant + nguồn + khóa ERP được kiểm chứng + version/time validity; names/emails giống nhau chỉ là bằng chứng hỗ trợ, không đủ làm GT. Khác tên/alias có thể cùng người; tên giống có thể khác người. Record-local `PERSON_1`, số thứ tự token, template lineage hay factory seed **không phải khóa cross-source**.

Registry mới (chỉ thiết kế) cấp token theo lần xuất hiện đầu trong authorized bundle, giữ syntax `[TYPE_N]`. Không sửa legacy tokenized_text để ép thành xuyên nguồn. Output mới có public bindings riêng, tuyệt đối không gửi canonical ID/trusted key map lên Cloud. Khi scope khác hoặc cross-reference DENY, không chia sẻ registry; nếu view còn tiết lộ link bị cấm mà không thể bảo đảm loại bỏ, withhold view.

## Giới hạn 20 types và ERP tương lai

Pha đầu đủ để nghiên cứu lương, ngày sinh, quản lý giữa PERSON và liên kết hồ sơ nhân viên/y tế. Không đủ để tuyên bố phủ đầy đủ hóa đơn, đơn hàng, sự kiện, ngày giao hàng, tồn kho hoặc cây bộ phận. Có thể cần **đề xuất riêng** DATE_TIME (event time), MONETARY_AMOUNT (tiền nghiệp vụ ngoài SALARY), QUANTITY (đo lường có đơn vị), ERP_RECORD_ID (khóa chứng từ), DEPARTMENT (cây đơn vị). Mỗi bổ sung phải có định nghĩa, token binding/span coverage, negative cases và taxonomy version được duyệt; chưa bổ sung type nào ở gói này. Auxiliary business nodes không được biến thành kênh làm lộ untyped literals.
