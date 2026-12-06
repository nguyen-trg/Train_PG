# Relationship Privacy Policy — đề xuất, chưa có evaluator production

Entity policy trả lời giá trị nào KEEP/TOKENIZE. Relationship policy trả lời claim/derived result/link nào được phép đưa ra khỏi Gateway. Đây là hai lớp khác nhau; TOKENIZE tất cả không đồng nghĩa được công bố đồ thị. Model không tự cấp quyền hoặc tự khẳng định consent.

## Quyết định

- **ALLOW**: công bố đúng fact/biểu diễn trong scope, với điều kiện tổng quát về thẩm quyền, toàn bộ channels và ledger đã được kiểm tra. Không có “ALLOW toàn bộ vì đã pseudonymize”.
- **CONDITIONAL**: cần đủ scope tenant/purpose/recipient/request/time, auxiliary-knowledge assumptions, composition check, mức làm tròn/nhóm hoặc trusted identity link theo rule. Không xác minh được điều kiện → DENY, không chuyển thành ALLOW bằng self-review.
- **DENY**: không xuất fact, literal evidence, tham chiếu ẩn, canonical mapping hoặc wording/ordering/token reuse cho phép suy lại claim bị cấm. Default DENY. Quy tắc DENY thắng ALLOW; các nhóm chồng nghĩa áp dụng giao của quyền. Ví dụ cấm hierarchy chặn cả MANAGES trong entity triple lẫn câu nguồn.

Policy schema dùng rules theo groups/operations, scope đặt ở model_input, conditions là identifiers. JSON Schema không thực thi authorization hoặc giải toán suy ngược. Production cần evaluator có context được xác thực và ledger server-side, không tin điều kiện do requester/model tự khai. Ví dụ chỉ đặt điều kiện giả định để minh họa nhãn, không phải chứng nhận an toàn.

## Rủi ro theo nhóm

| Thông tin | Có thể bảo toàn gì | Tấn công cần kiểm tra |
|---|---|---|
| Entity edge | Loại liên hệ giữa tokens trong scope | Cạnh diagnosis/employment có thể nhạy cảm dù mọi giá trị bị che; graph reidentification |
| Rank/tie | So sánh/ranking chỉ khi được phép | Miền lương hẹp, top-1 duy nhất, external salary anchor, nhiều truy vấn cắt nhóm có thể xác định giá trị/người |
| Difference | Hiệu có đơn vị khi được phép | Có một mốc thì suy mức còn lại; nhiều hiệu và một anchor giải cả thành phần liên thông |
| Ratio | Tỷ lệ khi được phép | Một anchor cố định scale; ratio + difference đủ xác định cả hai |
| Sum/average | Thống kê được phép cho cohort cụ thể | Nhóm nhỏ, nhóm chồng lấn, query differencing; sum và cardinality làm lộ average và ngược lại |
| Percentage | Tỷ lệ có định nghĩa mẫu số rõ | Biết denominator suy numerator; cộng tỷ trọng với total/anchor suy từng khoản |
| Temporal | Thứ tự/gap/bucket được phép | Gap + một ngày sinh/mốc ngoài hệ thống suy ngày còn lại; ca làm/timeline hiếm có thể nhận diện người |
| Hierarchy | Paths/direct edges được phép | Vai trò duy nhất, degree và team nhỏ làm tái nhận diện, transitive inference tiết lộ manager bị cấm |
| Cross-reference | Tokens nhất quán trong authorized scope | Ghép HRM–y tế–lương, tokens ổn định toàn cục, scope/tenant confusion, same-name false merge |

Không có một ngưỡng cohort size hoặc rounding chung nào chứng minh an toàn cho mọi dữ liệu. K-anonymity theo một thuộc tính cũng không giải quyết mọi auxiliary information. Nếu sau này dùng DP phải có cơ chế, sensitivity, budget và evaluation riêng; gói này không triển khai DP.

## Ví dụ suy ngược và composition

Với `r=a/b` và `d=a-b`, nếu r≠1 thì `b=d/(r-1)`, `a=r*b`. a=20, b=30 triệu: r=2/3 và d=-10 triệu suy đúng cả hai. Với `s=a+b`, `d=a-b`: `a=(s+d)/2`, `b=(s-d)/2`. Chỉ phát hành một đại lượng có thể chưa xác định duy nhất trong một mô hình đe dọa, nhưng phát hành cả hai thì có. r=1,d=0 còn vô số nghiệm nếu không biết scale; không được đánh dấu mọi tổ hợp là xác định duy nhất.

Sum ba người và sum hai người suy lương người còn lại; average×count tạo sum; percentage×total tạo khoản. Ranking cộng domain hữu hạn/factory công khai cũng có thể thu hẹp đến một nghiệm. Solver phải xét units, bounds, inequalities, rounding intervals, known anchors và lịch sử release, không chỉ đếm số equations. “Còn nhiều nghiệm” là kiểm tra hạn chế trong threat model, không phải privacy proof trước mọi thông tin ngoài.

## Tất cả kênh công bố phải cùng policy

Cloud public view gồm text, entity refs/tokens, facts, order của bảng/danh sách, format, explanation, metadata và lịch sử. Không gửi raw source/evidence, offsets kèm raw values, entity factory seed, canonical keys hoặc private values map chỉ vì chúng nằm ngoài trường `relationships`.

Existing renderer chỉ thay entity spans, giữ nguyên ngoài spans. Nếu source nói “A cao hơn B” hoặc “A quản lý B”, tokenized_text vẫn tiết lộ claim đó. Trong thiết kế tương thích này, **DENY toàn public view** cho những trường hợp không thể công bố mà vẫn bảo toàn invariant của legacy renderer. Không làm rỗng `released_facts` rồi trả nguyên text. Các phép tính chỉ có trong private derived labels có thể bị chặn nhưng text đã che giá trị vẫn được công bố nếu các quan hệ còn lại được cấp phép; examples quantitative DENY minh họa PARTIAL.

Một safe redaction/generalization layer cho relationship words cần thiết kế và phê duyệt riêng; chưa có trong production. Nếu KEEP cho một amount nhưng relationship policy cấm suy luận có thể tính trực tiếp từ amount đó, policy conflict phải block hoặc yêu cầu policy khác, không tuyên bố DENY thành công vì edge bị bỏ.

## Cross-reference

Chỉ dùng scoped registry khi cross-source linking được phép; registry nội bộ không gửi Cloud. Không dùng hash công khai của ERP ID làm token thay vì `[TYPE_N]`. Deny link phải kiểm tra cả token equality, shared row IDs, stable metadata và narrative. Không tự tách token mà bỏ qua các cues liên kết còn lại. Fail closed nếu chưa chứng minh public view đáp ứng policy.

## Trạng thái ví dụ

22 cases trong `example-records.jsonl` độc lập, không cộng các đầu ra ALLOW/CONDITIONAL của chúng thành cùng một ledger. Conditional labels do tác giả đặt trên giả định không có anchors/factory/domain hẹp; chưa xác minh an toàn ERP thật. Hai composition cases DENY minh họa giải được salary gốc. Nhãn không thay thế human threat-model review hoặc đánh giá inference attacks độc lập.
