# ERP Relationship Preservation V2 — candidate

Dataset tổng hợp tiếng Việt, chỉ dùng trong nghiên cứu. Envelopes chứa giá trị giả lập gốc và ground truth riêng tư: không chuyển nguyên dòng JSONL lên Cloud. Chỉ expected_model_output là public view đã qua kiểm soát trong mô hình đe dọa của fixtures.

Có 2968 case bundles và 3076 document instances. Bổ sung 468 cases / 576 documents; reject 0 cases. Các records legacy được sao chép không đổi nội dung trường; file V1 giữ byte-identical. Bổ sung numerical sidecars cho 22 records và direct hierarchy sidecars cho 61 records đủ rõ.

Hai proposals 28/473 nói quản lý nhưng chưa đủ rõ trực tiếp hay gián tiếp: giữ entity relationship legacy, thêm issue AMBIGUOUS_MANAGEMENT_SCOPE; không tạo direct/path gold cho 15 records đó. Các descendants giữ đúng hướng quản lý của ancestor, không dựa vào thứ tự slots.

Toàn bộ cases qua validator legacy và typed validator V2. Independent semantic review: **chưa thực hiện**. Benchmark giữ trạng thái **candidate**; chưa sẵn sàng công bố điểm baseline chính thức. Structural pass không đo entity completeness, semantic entailment hoặc chất lượng suy luận Cloud AI.

SFT dùng messages theo chat template Qwen2.5-Instruct. Chỉ train là optimizer samples; validation chỉ phục vụ model selection. Cả hai là candidate chưa kiểm định độc lập, export yêu cầu opt-in rõ. Không xuất SFT test/benchmark. Không thực hiện inference, framework generation, benchmark hoặc fine-tuning. Chưa đo token lengths bằng tokenizer Qwen; length-report.json báo characters/UTF-8 bytes, không tự suy context length chính xác.

Giữ 20 entity types: temporal examples dùng ngày sinh, không giả lập event timestamp; SALARY là lương công việc, không phải invoice amount. Privacy kiểm tra equations exact, ties, duration, anchors và cumulative ledger trong mô hình được khai báo; không chứng minh an toàn trước mọi domain bound, factory knowledge, population linkage hoặc thông tin bên ngoài. CONDITIONAL được xác minh theo trusted fixture context, không phải chứng nhận authorization thực tế ở ERP.

Public projection chặn toàn view nếu denied relationships còn lộ trong text, bundle sai scope/tenant hoặc có KEEP raw values. Master legacy tokenization không bị sửa. Denied derived facts có thể cho PARTIAL. Server-only execution context/ledger không đi vào prompt hay public output, model không được tự cấp quyền. Authorization status trong input là tín hiệu được server xác minh, không phải gold identity map.

Python chỉ xây dựng/kiểm tra gold trong chuẩn bị dataset và thực thi privacy controls bắt buộc; model sau fine-tune vẫn phải nhận diện entities/coreference, hiểu policy, token hóa và biểu diễn quan hệ từ văn bản tự nhiên.

Kết quả cuối: 298 tests pass; post-build verification pass. Có 104 connected lineage groups, 99 negative-task cases và 4.068 SFT samples (3.434 optimizer train + 634 validation-only). Public views: {'DENY': 1960, 'ALLOW': 801, 'PARTIAL': 207}. Xem `docs/relationship-preservation-v2.md` để biết coverage theo operation, các hạn chế và độ sẵn sàng baseline.
